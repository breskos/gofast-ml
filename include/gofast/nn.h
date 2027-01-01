/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_NN_H
#define GOFAST_NN_H
#include "gofast/gofast.h"
#include "gofast/parallel.h"
#include "gofast/random.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef enum { GF_SIGMOID, GF_TANH, GF_RELU, GF_LINEAR, GF_SOFTMAX } gf_activation;
typedef enum { GF_INIT_AUTO, GF_GLOROT_UNIFORM, GF_GLOROT_NORMAL,
               GF_HE_UNIFORM, GF_HE_NORMAL } gf_initializer;
typedef struct {
    size_t inputs, outputs;
    double *weights; /* outputs by inputs, row major */
    double *biases;  /* outputs entries */
    gf_activation activation;
    /* Both NULL disables layer normalization. Otherwise both arrays have
     * outputs entries. Normalization is supported on hidden layers only. */
    double *gain, *shift;
} gf_dense_layer;
typedef struct { gf_dense_layer *layers; size_t count; } gf_dense_network;
typedef struct { const char *data; size_t length; } gf_label;
typedef enum { GF_OPT_SGD, GF_OPT_MOMENTUM, GF_OPT_ADAM } gf_optimizer_kind;
typedef struct {
    gf_optimizer_kind kind;
    size_t parameters;
    uint64_t step;
    double beta1, beta2, epsilon;
    double clip_norm, weight_decay; /* zero disables each option */
    double *first, *second;
} gf_optimizer;

/* One optimizer per network. Arrays have parameters entries and must remain
 * writable and distinct from all other data. SGD needs no arrays, momentum
 * needs first, Adam needs both. The arrays are zeroed. parameters is the
 * difference between train_doubles and twice predict_doubles. */
gf_status gf_optimizer_init(gf_optimizer *optimizer, gf_optimizer_kind kind,
                            size_t parameters, double *first, double *second);

/* No allocation. The caller owns all arrays. Layers and parameters must stay
 * valid and non-overlapping for the duration of a call. */
gf_status gf_dense_requirements(const gf_dense_network *net, size_t *predict_doubles,
                                size_t *train_doubles);
/* Initialize existing caller-owned parameters, resetting biases to zero.
 * AUTO selects He uniform for ReLU and Glorot uniform otherwise. The weights
 * come from the stream of gf_random_init. */
gf_status gf_dense_initialize(gf_dense_network *net, gf_initializer initializer, uint64_t seed);
/* The same with the stream of the caller, which goes on from there. */
gf_status gf_dense_initialize_random(gf_dense_network *net, gf_initializer initializer, gf_random *random);
/* Polyak average destination parameters with source: destination becomes
 * (1-tau)*destination + tau*source. Shapes and normalization must match;
 * activations need not. Storage must be identical or entirely distinct.
 * All updates are checked before any parameters are changed. */
gf_status gf_dense_blend(gf_dense_network *destination, const gf_dense_network *source, double tau);
/* Export a dense network in the GLN1 float32 format. Labels are
 * optional; if supplied, label_count must equal the number of outputs. The
 * output bytes cannot alias model or label storage. Non-finite or out-of-range
 * coefficients fail. */
gf_status gf_dense_export32_size(const gf_dense_network *net, const gf_label *labels,
                                 size_t label_count, size_t *bytes);
gf_status gf_dense_export32(const gf_dense_network *net, const gf_label *labels,
                            size_t label_count, void *output, size_t capacity,
                            size_t *bytes_written);
gf_status gf_dense_predict(const gf_dense_network *net, const double *input, size_t input_count,
                           double *output, size_t output_count, double *scratch, size_t scratch_count);
/* Vector-Jacobian product of the network output with an arbitrary upstream
 * vector, including hidden layer normalization and output softmax. This is
 * inference mode: dropout is disabled and the model is unchanged. Scratch
 * needs 2*predict_doubles; all arrays must be distinct. */
gf_status gf_dense_input_vjp(const gf_dense_network *net, const double *input, size_t input_count,
                              const double *upstream, size_t upstream_count,
                              double *input_gradient, size_t gradient_count,
                              double *scratch, size_t scratch_count);
/* Parameter vector-Jacobian product. Gradients are laid out layer by layer:
 * row-major weights, biases, then gain and shift for normalized layers.
 * gradient_count must equal train_doubles-2*predict_doubles. */
gf_status gf_dense_parameter_vjp(const gf_dense_network *net, const double *input, size_t input_count,
                                  const double *upstream, size_t upstream_count,
                                  double *parameter_gradient, size_t gradient_count,
                                  double *scratch, size_t scratch_count);
/* Apply externally computed output gradients to a batch without updating the
 * model. When upstream_logits is nonzero, upstream is with respect to the
 * pre-activation output logits; otherwise it is with respect to activated
 * outputs. Parameter gradients are per-row in the layout above; either
 * gradient output may be NULL with a count of zero. This uses inference mode
 * without dropout or batch normalization; scratch needs 2*predict_doubles.
 * All storage must be distinct; outputs may be partially written on error. */
gf_status gf_dense_batch_vjp(const gf_dense_network *net, const double *inputs, size_t input_values,
                              const double *upstream, size_t upstream_values, size_t batch, int upstream_logits,
                              double *input_gradients, size_t input_gradient_values,
                              double *parameter_gradients, size_t parameter_gradient_values,
                              double *scratch, size_t scratch_count);
/* Custom loss callback receives activated output and writes its gradient with
 * respect to the output logits into a zero-initialized array. sample_loss is
 * the loss for that row. The callback must not retain or modify output. */
typedef gf_status (*gf_dense_loss_gradient)(size_t row, const double *output, size_t output_count,
                                             double *logit_gradient, void *user, double *sample_loss);
gf_status gf_dense_custom_workspace(const gf_dense_network *net, size_t *scratch_doubles);
/* Batch gradients and loss are averaged. SGD, momentum and Adam, clipping and
 * weight decay work as in gf_dense_train_with. This implementation uses
 * inference mode without dropout or batch normalization. Model and optimizer
 * updates are atomic on numeric errors; callbacks may have side effects. */
gf_status gf_dense_train_custom(gf_dense_network *net, const double *inputs, size_t input_values,
                                 size_t batch, double learning_rate, gf_optimizer *optimizer,
                                 gf_dense_loss_gradient callback, void *user, double *loss,
                                 double *scratch, size_t scratch_count);
/* A batch callback receives all activated outputs in row-major order and
 * fills zero-initialized logit gradients of the same shape. It returns the
 * sum of row losses. Callbacks must not mutate the network or optimizer. */
typedef gf_status (*gf_dense_batch_loss_gradient)(const double *outputs, size_t rows, size_t outputs_per_row,
                                                   double *logit_gradients, void *user, double *total_loss);
/* Ready-to-use callback for squared error or softmax cross-entropy. If weights
 * is non-NULL it has one nonnegative finite weight per row; the training
 * function divides the weighted sum by rows. */
typedef struct {
    gf_activation output_activation;
    const double *targets; size_t target_count;
    const double *weights; size_t weight_count;
} gf_dense_builtin_loss;
gf_status gf_dense_builtin_batch_gradient(const double *outputs, size_t rows, size_t outputs_per_row,
                                           double *logit_gradients, void *user, double *total_loss);
gf_status gf_dense_custom_batch_workspace(const gf_dense_network *net, size_t batch, size_t *scratch_doubles);
gf_status gf_dense_train_custom_batch(gf_dense_network *net, const double *inputs, size_t input_values,
                                       size_t batch, double learning_rate, gf_optimizer *optimizer,
                                       gf_dense_batch_loss_gradient callback, void *user, double *mean_loss,
                                       double *scratch, size_t scratch_count);
/* Mean loss over a row-major batch without updating the model. Scratch needs
 * predict_doubles entries. Softmax targets are assumed to be probability
 * distributions; only their finiteness is checked. */
gf_status gf_dense_loss(const gf_dense_network *net, const double *inputs, size_t input_values,
                        const double *targets, size_t target_values, size_t batch,
                        double *loss, double *scratch, size_t scratch_count);
/* Weighted mean loss; all-zero weights fall back to the unweighted mean. */
gf_status gf_dense_loss_weighted(const gf_dense_network *net, const double *inputs, size_t input_values,
                                 const double *targets, size_t target_values, const double *weights,
                                 size_t weight_count, size_t batch, double *loss,
                                 double *scratch, size_t scratch_count);
/* Plain mini-batch SGD: half squared error for non-softmax outputs, or
 * cross-entropy for softmax. Softmax targets are assumed to be probability
 * distributions; only their finiteness is checked. Inputs and targets are row-major. The network is
 * changed only when the entire loss, gradients and proposed update are finite.
 * Scratch must not overlap input, targets, loss, network or parameter arrays. */
gf_status gf_dense_train(gf_dense_network *net, const double *inputs, size_t input_values,
                         const double *targets, size_t target_values, size_t batch,
                         double learning_rate, double *loss, double *scratch, size_t scratch_count);
/* As above, with SGD, momentum or Adam. Optimizer state and model are unchanged
 * if an update fails. Optimizer state and scratch must not overlap. */
gf_status gf_dense_train_with(gf_dense_network *net, const double *inputs, size_t input_values,
                              const double *targets, size_t target_values, size_t batch,
                              double learning_rate, gf_optimizer *optimizer, double *loss,
                              double *scratch, size_t scratch_count);
/* As above with nonnegative finite per-row weights. Loss and gradients are
 * divided by batch size, not the sum of weights, matching TrainBatchWeighted. */
gf_status gf_dense_train_weighted(gf_dense_network *net, const double *inputs, size_t input_values,
                                  const double *targets, size_t target_values,
                                  const double *sample_weights, size_t weight_count, size_t batch,
                                  double learning_rate, gf_optimizer *optimizer, double *loss,
                                  double *scratch, size_t scratch_count);
/* Inverted dropout on all hidden layers, with an explicit caller-owned random
 * state. drop must be in [0,1); scratch needs train_doubles+predict_doubles.
 * Masks are drawn layer by layer for the whole batch.
 * Random state and model are unchanged if the update fails. This operation
 * does not take sample weights. */
gf_status gf_dense_train_dropout(gf_dense_network *net, const double *inputs, size_t input_values,
                                 const double *targets, size_t target_values, size_t batch,
                                 double learning_rate, double drop, gf_random *random,
                                 gf_optimizer *optimizer, double *loss, double *scratch, size_t scratch_count);
gf_status gf_dense_train_weighted_dropout(gf_dense_network *net, const double *inputs, size_t input_values,
                                          const double *targets, size_t target_values, const double *weights,
                                          size_t weight_count, size_t batch, double learning_rate,
                                          double drop, gf_random *random, gf_optimizer *optimizer,
                                          double *loss, double *scratch, size_t scratch_count);

/* As the functions above with the same bits, shared by the workers of
 * parallel; NULL is one. weights, random without dropout and optimizer may be
 * NULL. Small steps run in the calling thread, as starting others would take
 * longer. scratch keeps every row of the batch. */
gf_status gf_dense_train_parallel_workspace(const gf_dense_network *net, size_t batch, size_t *scratch_doubles);
gf_status gf_dense_train_parallel(gf_dense_network *net, const double *inputs, size_t input_values,
                                  const double *targets, size_t target_values, const double *weights,
                                  size_t batch, double learning_rate, double dropout, gf_random *random,
                                  gf_optimizer *optimizer, const gf_parallel *parallel, double *loss,
                                  double *scratch, size_t scratch_count);

typedef enum { GF_RATE_CONSTANT, GF_RATE_STEP, GF_RATE_COSINE } gf_rate_schedule;
/* DIVERGED: the loss stopped being finite after at least one good epoch; the
 * best validation weights are restored as usual. In the first epoch this is
 * the error GF_OVERFLOW instead. */
typedef enum { GF_FIT_EPOCHS, GF_FIT_PATIENCE, GF_FIT_CALLBACK, GF_FIT_DIVERGED } gf_fit_stop;
typedef struct {
    size_t epochs, batch_size, patience, step_every;
    double learning_rate, min_delta, step_factor;
    gf_rate_schedule schedule;
    uint64_t seed;
    double dropout; /* hidden layers; zero disables */
    /* Optional: workers that share every step and the validation, with the same
     * result. Scratch is then that of gf_fit_workspace; the batches of
     * gf_batch_network_fit need no more than without. */
    const gf_parallel *parallel;
} gf_fit_config;
typedef struct {
    size_t epochs_completed, best_epoch; /* best_epoch is zero-based */
    double best_loss, last_train_loss, last_validation_loss, last_learning_rate;
    int has_validation;
    gf_fit_stop stop;
} gf_fit_report;
typedef struct {
    /* Return 0 to stop after the completed epoch, or nonzero to continue. */
    int (*on_epoch)(const gf_fit_report *report, void *user);
    /* Return nonzero to cancel before the next batch. */
    int (*cancelled)(void *user);
    void *user;
} gf_fit_hooks;
/* Fixed-size scratch for fit, including space for dropout masks: indices must have rows entries. The seed starts
 * the stream of gf_random_init, which orders the rows of every epoch and then
 * draws its dropout masks. */
gf_status gf_dense_fit_workspace(const gf_dense_network *net, size_t rows,
                                 size_t batch_size, size_t *scratch_doubles);
/* Scratch of gf_dense_fit and its variants with config->parallel, and of
 * gf_regression_fit in any case. targets_per_row is the number of outputs, or
 * that of the loss. */
gf_status gf_fit_workspace(const gf_dense_network *net, size_t rows, size_t batch_size, size_t targets_per_row,
                           const gf_parallel *parallel, size_t *scratch_doubles);
/* Row-major data. Validation pointers may be NULL only if validation_rows=0;
 * patience requires validation data. Each data array must hold rows times its
 * network dimension. All buffers must be distinct. Model updates from earlier
 * batches remain if an error occurs; optimizer state is not rewound when best
 * validation weights are restored. No allocation. */
gf_status gf_dense_fit(gf_dense_network *net, const double *inputs, const double *targets,
                       size_t rows, const double *validation_inputs,
                       const double *validation_targets, size_t validation_rows,
                       const gf_fit_config *config, gf_optimizer *optimizer,
                       gf_fit_report *report, double *scratch, size_t scratch_count,
                       size_t *indices, size_t index_count);
/* Optional per-epoch callback and pre-batch cancellation. On cancellation,
 * GF_CANCELLED is returned and report contains completed epochs; updates from
 * any partial epoch remain. A callback stop returns GF_OK and restores the
 * best validation weights as usual. */
gf_status gf_dense_fit_with_hooks(gf_dense_network *net, const double *inputs, const double *targets,
                                  size_t rows, const double *validation_inputs,
                                  const double *validation_targets, size_t validation_rows,
                                  const gf_fit_config *config, gf_optimizer *optimizer,
                                  const gf_fit_hooks *hooks, gf_fit_report *report,
                                  double *scratch, size_t scratch_count, size_t *indices, size_t index_count);
/* As above, with random numbers from the stream of the caller, which goes on
 * from there; config->seed is not used. */
gf_status gf_dense_fit_random(gf_dense_network *net, const double *inputs, const double *targets,
                              size_t rows, const double *validation_inputs,
                              const double *validation_targets, size_t validation_rows,
                              const gf_fit_config *config, gf_optimizer *optimizer,
                              const gf_fit_hooks *hooks, gf_random *random, gf_fit_report *report,
                              double *scratch, size_t scratch_count, size_t *indices, size_t index_count);
/* As above with weights as in gf_dense_fit_weighted, either of which may be NULL. */
gf_status gf_dense_fit_weighted_random(gf_dense_network *net, const double *inputs, const double *targets,
                                       const double *weights, size_t rows, const double *validation_inputs,
                                       const double *validation_targets, const double *validation_weights, size_t validation_rows,
                                       const gf_fit_config *config, gf_optimizer *optimizer, const gf_fit_hooks *hooks,
                                       gf_random *random, gf_fit_report *report, double *scratch, size_t scratch_count,
                                       size_t *indices, size_t index_count, double *batch_weights, size_t batch_weight_count);
/* Weighted fit scales training weights to mean one; validation weights are
 * optional and use a weighted mean (all-zero validation weights fall back to
 * the unweighted mean). batch_weights holds at least min(rows,batch_size)
 * doubles and must not alias any other storage. */
gf_status gf_dense_fit_weighted(gf_dense_network *net, const double *inputs, const double *targets,
                                const double *weights, size_t weight_count, size_t rows,
                                const double *validation_inputs, const double *validation_targets,
                                const double *validation_weights, size_t validation_weight_count,
                                size_t validation_rows, const gf_fit_config *config, gf_optimizer *optimizer,
                                const gf_fit_hooks *hooks, gf_fit_report *report, double *scratch,
                                size_t scratch_count, size_t *indices, size_t index_count,
                                double *batch_weights, size_t batch_weight_count);
#ifdef __cplusplus
}
#endif
#endif
