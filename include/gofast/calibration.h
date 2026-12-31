/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_CALIBRATION_H
#define GOFAST_CALIBRATION_H
#include "gofast/gofast.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct { double score; size_t index; unsigned char positive; } gf_calibration_item;
/* Binary one-vs-rest calibration. Scores must be finite and targets contain
 * only 0 or 1. Platt fitting uses smoothed targets and Newton iterations. */
gf_status gf_platt_fit(const double *scores, const unsigned char *targets, size_t count,
                        double *slope, double *intercept);
gf_status gf_platt_apply(double score, double slope, double intercept, double *probability);
/* Pool-adjacent-violators isotonic calibration, with linear interpolation.
 * Each output and scratch array has at least count entries and is distinct;
 * nsteps changes only on success. Scores may be outside [0,1]. */
gf_status gf_isotonic_fit(const double *scores, const unsigned char *targets, size_t count,
                           double *x, double *y, size_t *nsteps,
                           gf_calibration_item *items, size_t *block_sizes);
gf_status gf_isotonic_apply(const double *x, const double *y, size_t count,
                             double score, double *probability);
typedef enum { GF_CALIBRATION_PLATT, GF_CALIBRATION_ISOTONIC } gf_calibration_kind;
typedef struct {
    gf_calibration_kind kind;
    size_t classes;
    const double *slope, *intercept;
    const size_t *offsets; /* calibrated classes + 1 entries */
    const double *x, *y;
    size_t step_count;
} gf_calibration;
/* Fit from row-major out-of-fold class scores and class indices. Binary models
 * calibrate class 1 only; multiclass models fit one-vs-rest. All arrays are
 * caller-owned and distinct; model changes only on success. */
gf_status gf_calibration_fit_platt(gf_calibration *model, const double *scores, const size_t *targets,
                                    size_t rows, size_t classes, double *slope, double *intercept,
                                    size_t parameter_capacity, double *score_scratch,
                                    unsigned char *target_scratch, size_t scratch_rows);
/* offsets has at least calibrated_classes+1 entries; x and y each need
 * calibrated_classes*rows doubles; item and block scratch need rows entries. */
gf_status gf_calibration_fit_isotonic(gf_calibration *model, const double *scores, const size_t *targets,
                                       size_t rows, size_t classes, size_t *offsets, size_t offset_capacity,
                                       double *x, double *y, size_t step_capacity, double *score_scratch,
                                       unsigned char *target_scratch, gf_calibration_item *items,
                                       size_t *block_sizes, size_t scratch_rows);
/* Output may be the input buffer. keep_label preserves original_class;
 * otherwise selected_class receives the largest calibrated probability. */
gf_status gf_calibration_apply(const gf_calibration *model, const double *scores, size_t score_count,
                                double *output, size_t output_count, int keep_label,
                                size_t original_class, size_t *selected_class);
typedef enum {
    GF_THRESHOLD_F1, GF_THRESHOLD_BALANCED_ACCURACY, GF_THRESHOLD_MIN_PRECISION,
    GF_THRESHOLD_MAX_FPR, GF_THRESHOLD_MIN_COST
} gf_threshold_objective;
typedef struct {
    gf_threshold_objective objective;
    double value, false_positive_cost, false_negative_cost;
} gf_threshold_goal;
typedef struct {
    double value, precision, recall, false_positive_rate, f1, balanced_accuracy;
} gf_threshold_result;
/* Select a threshold from out-of-fold binary scores. Scores must be finite,
 * targets must contain both classes, and items has count entries. A positive
 * prediction means score >= result.value. An unattainable minimum precision
 * returns GF_INVALID_ARGUMENT. */
gf_status gf_threshold_choose(const double *scores, const unsigned char *targets, size_t count,
                               const gf_threshold_goal *goal, gf_threshold_result *result,
                               gf_calibration_item *items);
#ifdef __cplusplus
}
#endif
#endif
