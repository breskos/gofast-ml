/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_LOSS_H
#define GOFAST_LOSS_H
#include "gofast/nn.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Regression losses use per-sample definitions. Gaussian
 * uses pairs of mean and log-variance outputs; interval loss uses one point
 * prediction and two quantile bounds against a single target. */
typedef enum {
    GF_LOSS_SQUARED, GF_LOSS_ABSOLUTE, GF_LOSS_HUBER,
    GF_LOSS_QUANTILE, GF_LOSS_GAUSSIAN,
    GF_LOSS_INTERVAL_SQUARED, GF_LOSS_INTERVAL_ABSOLUTE, GF_LOSS_INTERVAL_HUBER /* by the loss of the point */
} gf_regression_loss_kind;
typedef struct {
    gf_regression_loss_kind kind;
    double delta; /* Huber: zero selects 1 */
    double beta;  /* Gaussian: [0,1] */
    const double *levels; size_t level_count; /* quantile or interval */
} gf_regression_loss_config;
/* Calculate the sample loss and gradient with respect to activated outputs.
 * For quantiles, levels may have 0 (median), 1, or output_count entries.
 * Interval requires exactly two levels in ascending order. Gaussian requires
 * an even output count and half as many targets. Input/output buffers must be
 * distinct; gradient may be partially written on error. */
gf_status gf_regression_loss_evaluate(const gf_regression_loss_config *config,
                                       const double *output, size_t output_count,
                                       const double *target, size_t target_count,
                                       double *gradient, size_t gradient_count, double *loss);
/* Adapter for gf_dense_train_custom and gf_dense_train_custom_batch. Targets
 * are row-major; weights are optional and have rows entries. The activation
 * must match the network's output layer. The caller retains all storage. */
typedef struct {
    gf_regression_loss_config loss;
    gf_activation activation;
    const double *targets; size_t rows, targets_per_row;
    const double *weights; size_t weight_count;
} gf_regression_loss_context;
gf_status gf_regression_loss_gradient(size_t row, const double *output, size_t output_count,
                                       double *logit_gradient, void *user, double *sample_loss);
gf_status gf_regression_loss_batch_gradient(const double *outputs, size_t rows, size_t output_count,
                                             double *logit_gradients, void *user, double *total_loss);
/* Epoch training for these regression losses. Supports shuffled minibatches,
 * learning-rate schedules, weights, validation, early stopping and hooks.
 * Dropout and layer normalization are supported, and with config->parallel
 * several threads; scratch is then that of gf_fit_workspace. Targets have the
 * width required by the loss, which may differ from network outputs. Best
 * validation weights are restored, but optimizer state is not rewound. All
 * arrays are caller-owned and distinct; errors may leave earlier updates. */
gf_status gf_regression_fit_workspace(const gf_dense_network *network, size_t rows,
                                       size_t batch_size, size_t targets_per_row,
                                       size_t *scratch_doubles);
gf_status gf_regression_fit(gf_dense_network *network, const gf_regression_loss_config *loss_config,
                             const double *inputs, const double *targets, const double *weights,
                             size_t rows, size_t targets_per_row,
                             const double *validation_inputs, const double *validation_targets,
                             const double *validation_weights, size_t validation_rows,
                             const gf_fit_config *config, gf_optimizer *optimizer,
                             const gf_fit_hooks *hooks, gf_fit_report *report,
                             double *scratch, size_t scratch_count, size_t *indices, size_t index_count);
#ifdef __cplusplus
}
#endif
#endif
