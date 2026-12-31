/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_SERIES_H
#define GOFAST_SERIES_H
#include "gofast/gofast.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef enum {
    GF_SERIES_LAG, GF_SERIES_DIFFERENCE, GF_SERIES_MEAN,
    GF_SERIES_MIN, GF_SERIES_MAX, GF_SERIES_STD
} gf_series_kind;
typedef struct {
    size_t source;
    gf_series_kind kind;
    size_t steps; /* lag/difference, or number of rows for a window */
    double distance; /* numeric time window; zero uses steps */
} gf_series_feature;
/* Stable ordering of finite numeric times. output has rows entries and must
 * not overlap times; equal times retain their original order. */
gf_status gf_series_order(const double *times, size_t rows, size_t *output, size_t output_count);
/* Compute one entity's features from time-sorted history. Values are
 * row-major; NaN denotes a missing observation. Only rows of entity with time
 * strictly less than target_time contribute. entities=NULL means one entity.
 * Window statistics ignore missing observations; insufficient history is
 * returned as NaN. Distance windows cover [target_time-distance,target_time)
 * and need history reaching the beginning of that range. Scratch has rows
 * indices; output has feature_count doubles. All buffers must be distinct. */
gf_status gf_series_compute(const double *times, const size_t *entities,
                             const double *values, size_t rows, size_t columns,
                             size_t entity, double target_time,
                             const gf_series_feature *features, size_t feature_count,
                             double *output, size_t output_count,
                             size_t *scratch, size_t scratch_count);
/* A bounded chronological history for one entity. Times must be appended in
 * nondecreasing order; adding beyond capacity overwrites the oldest row.
 * Storage is borrowed and all arrays must remain distinct. */
typedef struct {
    size_t capacity, columns, length, next;
    double *times, *values;
} gf_series_history;
gf_status gf_series_history_init(gf_series_history *history, size_t capacity, size_t columns,
                                  double *times, size_t time_capacity,
                                  double *values, size_t value_capacity);
gf_status gf_series_history_add(gf_series_history *history, double time,
                                 const double *values, size_t value_count);
/* Scratch holds capacity*(columns+1) doubles and capacity indices. */
gf_status gf_series_history_workspace(const gf_series_history *history,
                                       size_t *scratch_doubles, size_t *scratch_indices);
gf_status gf_series_history_compute(const gf_series_history *history, double target_time,
                                     const gf_series_feature *features, size_t feature_count,
                                     double *output, size_t output_count,
                                     double *scratch, size_t scratch_count,
                                     size_t *indices, size_t index_count);
typedef gf_status (*gf_series_forecast_predictor)(const double *known_values, size_t columns,
                                                   const double *derived, size_t derived_count,
                                                   void *user, double *prediction);
typedef struct {
    double *history_times; size_t history_time_capacity;
    double *history_values; size_t history_value_capacity;
    double *series_scratch; size_t series_scratch_count;
    size_t *history_indices; size_t history_index_count;
    size_t *future_order; size_t future_order_count;
    double *row; size_t row_count;
    double *derived; size_t derived_count;
} gf_forecast_storage;
/* Forecast one numeric entity in chronological order, feeding each predicted
 * value back into target_column. The original history is unchanged; future
 * rows may be unordered and results use their original order. Future times
 * must not precede the latest retained history time. The callback receives
 * caller-provided known values and the derived series features; missing values
 * are NaN. All inputs, outputs and workspace arrays must be distinct. Partial
 * outputs and scratch can remain on error. */
gf_status gf_series_forecast_regression(const gf_series_history *history,
                                         const double *future_times, const double *future_values,
                                         size_t future_rows, size_t target_column,
                                         const gf_series_feature *features, size_t feature_count,
                                         gf_series_forecast_predictor predict, void *user,
                                         double *output, size_t output_count, gf_forecast_storage *storage);
/* Classification forecasts feed predicted zero-based class codes back into
 * the target column. The caller maps application labels to numeric codes;
 * class codes must be exactly representable in double. The predictor returns
 * a code in [0, classes). predicted_codes is temporary storage with at least
 * future_rows doubles. Storage and aliasing rules match regression forecasts;
 * output is written only after all predictions succeed. */
typedef gf_status (*gf_series_class_predictor)(const double *known_values, size_t columns,
                                                const double *derived, size_t derived_count,
                                                void *user, size_t *class_index);
gf_status gf_series_forecast_classification(const gf_series_history *history,
                                             const double *future_times, const double *future_values,
                                             size_t future_rows, size_t target_column,
                                             const gf_series_feature *features, size_t feature_count,
                                             size_t classes, gf_series_class_predictor predict, void *user,
                                             size_t *output, size_t output_count,
                                             double *predicted_codes, size_t code_count,
                                             gf_forecast_storage *storage);
#ifdef __cplusplus
}
#endif
#endif
