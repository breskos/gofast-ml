/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_BATCH_NETWORK_H
#define GOFAST_BATCH_NETWORK_H
#include "gofast/batchnorm.h"
#include "gofast/loss.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    gf_batchnorm *state; /* NULL disables normalization for this layer */
    int normalize_inputs; /* otherwise normalize affine output before activation */
    double dropout; /* hidden outputs only, [0,1) */
} gf_batch_layer;
typedef struct {
    gf_dense_network *network;
    const gf_batch_layer *layers;
    size_t count;
    gf_random random; /* seeded by caller, updated after successful training */
} gf_batch_network;
/* Inference uses running statistics and does not change model state. Scratch
 * needs the number of doubles returned by the workspace query. All buffers
 * must be distinct; output can be partially written on error. */
gf_status gf_batch_network_predict_workspace(const gf_batch_network *network, size_t *scratch_doubles);
gf_status gf_batch_network_predict(const gf_batch_network *network, const double *input, size_t input_count,
                                    double *output, size_t output_count, double *scratch, size_t scratch_count);
/* Create a separate inference-only dense network by folding running batch
 * statistics into weights/biases and discarding dropout. Layer and parameter
 * storage are caller-owned, distinct from the original, and may be changed
 * on failure. The resulting network can be exported using gf_dense_export32. */
gf_status gf_batch_network_fold_workspace(const gf_batch_network *network,
                                           size_t *layer_count, size_t *parameter_doubles);
gf_status gf_batch_network_fold(const gf_batch_network *network, gf_dense_network *output,
                                 gf_dense_layer *layers, size_t layer_capacity,
                                 double *parameters, size_t parameter_capacity);
/* A bounded training path with true batch-coupled gradients and optional
 * batch renormalization and inverted hidden-layer dropout. Layer normalization
 * is not supported in this path. Dropout draws from random
 * layer by layer.
 * Output-layer normalization is allowed only on its inputs. All arrays and
 * objects are caller-owned, non-overlapping and remain alive for the call.
 * The callback must not mutate network, normalization state or scratch.
 * Gradient loss is averaged over rows. Model and running statistics are
 * changed only after every proposed update has been checked for finiteness. */
gf_status gf_batch_network_workspace(const gf_batch_network *network, size_t rows,
                                      size_t *scratch_doubles, size_t *offset_count,
                                      size_t *cache_count);
/* Parameter order per layer: weights, biases, batch gain, batch shift. */
gf_status gf_batch_network_parameter_count(const gf_batch_network *network, size_t *parameters);
gf_status gf_batch_network_train(gf_batch_network *network, const double *inputs, size_t input_values,
                                  size_t rows, double learning_rate,
                                  gf_dense_batch_loss_gradient callback, void *user, double *mean_loss,
                                  double *scratch, size_t scratch_count, size_t *offsets, size_t offset_count,
                                  gf_batchnorm_cache *caches, size_t cache_count);
/* As above with SGD, momentum or Adam, optional clipping and weight decay.
 * Initialize optimizer with gf_batch_network_parameter_count parameters. */
gf_status gf_batch_network_train_with(gf_batch_network *network, const double *inputs, size_t input_values,
                                       size_t rows, double learning_rate, gf_optimizer *optimizer,
                                       gf_dense_batch_loss_gradient callback, void *user, double *mean_loss,
                                       double *scratch, size_t scratch_count, size_t *offsets, size_t offset_count,
                                       gf_batchnorm_cache *caches, size_t cache_count);
/* Epoch training: shuffled mini-batches, learning rate schedule, weights,
 * validation, early stopping and hooks as in gf_dense_fit_weighted. loss NULL
 * selects cross-entropy for softmax and half squared error otherwise, with one
 * target per output. A batch needs two rows, so a last single row joins the
 * batch before it. config.dropout must be zero: dropout belongs to the layers.
 * config.seed restarts network->random, which orders the rows and drives
 * dropout. The weights and statistics of the best validation epoch are kept.
 * weights and validation_weights may be NULL. Errors may leave earlier updates. */
typedef struct { size_t doubles, indices, offsets, caches; } gf_batch_fit_sizes;
typedef struct {
    double *doubles; size_t double_count;
    size_t *indices; size_t index_count;  /* one per row */
    size_t *offsets; size_t offset_count;
    gf_batchnorm_cache *caches; size_t cache_count;
} gf_batch_fit_workspace;
gf_status gf_batch_network_fit_sizes(const gf_batch_network *network, size_t rows, size_t batch_size,
                                      size_t targets_per_row, gf_batch_fit_sizes *sizes);
gf_status gf_batch_network_fit(gf_batch_network *network, const gf_regression_loss_config *loss,
                                const double *inputs, const double *targets, const double *weights,
                                size_t rows, size_t targets_per_row,
                                const double *validation_inputs, const double *validation_targets,
                                const double *validation_weights, size_t validation_rows,
                                const gf_fit_config *config, gf_optimizer *optimizer,
                                const gf_fit_hooks *hooks, gf_fit_report *report,
                                const gf_batch_fit_workspace *workspace);
#ifdef __cplusplus
}
#endif
#endif
