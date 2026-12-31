/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_INTERVAL_H
#define GOFAST_INTERVAL_H
#include "gofast/nn.h"
#include "gofast/gbdt.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct { double value, low, high; } gf_prediction_interval;
/* Interpret three network outputs as point, low quantile and high quantile.
 * Optionally reverse a target transform (v-offset)*factor using one offset
 * and factor for all three outputs. Pass offset=0, factor=1 to disable it.
 * Bounds are sorted after inverse scaling because quantiles may cross.
 * Scratch and inputs must not overlap model storage or output. */
gf_status gf_dense_interval_predict(const gf_dense_network *network, const double *input, size_t input_count,
                                     double offset, double factor, gf_prediction_interval *output,
                                     double *scratch, size_t scratch_count);
/* Regression GBDT point and two quantile models. Each model must already have
 * passed gf_gbdt_validate and have the same input dimension. Bounds may cross
 * and are sorted. Output changes only on success. */
gf_status gf_gbdt_interval_predict(const gf_gbdt *point, const gf_gbdt *low, const gf_gbdt *high,
                                     const double *input, size_t input_count, gf_prediction_interval *output);
typedef struct { gf_gbdt point, low, high; double low_level, high_level; } gf_gbdt_interval_model;
typedef struct {
    double *base;
    gf_tree *trees; size_t tree_capacity;
    gf_tree_node *nodes; size_t node_capacity;
    int32_t *categories; size_t category_capacity;
} gf_gbdt_interval_storage;
/* Train a point model and two quantile models sequentially with the same
 * configuration and caller-owned reusable workspaces. storage has three
 * independent model stores in point/low/high order; its category arrays
 * override config.category_storage for each fit. config.loss must be squared
 * error and config.quantile_alpha must be zero. Validation scratch is reused.
 * Models and their arrays must not overlap. On failure storage and workspaces
 * may change; output model changes only on success. */
gf_status gf_gbdt_interval_train(gf_gbdt_interval_model *model,
                                   const double *data, const double *targets, const double *weights,
                                   size_t rows, size_t features, double low_level, double high_level,
                                   const gf_gbdt_train_config *config, gf_gbdt_interval_storage storage[3],
                                   double *scratch, size_t scratch_count, size_t *indices, size_t index_count,
                                   gf_gbdt_train_frame *frames, size_t frame_count);
gf_status gf_gbdt_interval_model_predict(const gf_gbdt_interval_model *model, const double *input,
                                           size_t input_count, gf_prediction_interval *output);
#ifdef __cplusplus
}
#endif
#endif
