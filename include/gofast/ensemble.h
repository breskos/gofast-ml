/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_ENSEMBLE_H
#define GOFAST_ENSEMBLE_H
#include "gofast/linear.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef enum { GF_ENSEMBLE_VOTING, GF_ENSEMBLE_STACKING } gf_ensemble_method;
typedef struct {
    gf_ensemble_method method;
    size_t members, classes; /* classes=0 for regression; >=2 for classification */
    const double *weights; /* voting: members weights, NULL means equal */
    const double *meta_weights, *meta_biases; /* stacking: linear or class-major logistic */
} gf_ensemble;
/* Combine one row of member predictions: one number per regression member,
 * or class probabilities in the same class order for every member. Voting
 * weights are nonnegative and normalized by their sum. Stacking uses linear
 * regression or multinomial logistic coefficients. Outputs may be partially
 * written on failure; all arrays must be distinct. class_index is optional. */
gf_status gf_ensemble_combine(const gf_ensemble *ensemble, const double *predictions,
                               size_t prediction_count, double *output, size_t output_count,
                               size_t *class_index);
/* A callback receives the shared record and writes the member's output.
 * Callbacks own their own model/workspace; class ordering must match. */
typedef gf_status (*gf_ensemble_predictor)(const void *record, void *user, double *output, size_t output_count);
typedef struct { gf_ensemble_predictor predict; void *user; } gf_ensemble_member;
/* predictions is workspace with members*(classes or 1) doubles. */
gf_status gf_ensemble_predict(const gf_ensemble *ensemble, const gf_ensemble_member *members,
                               size_t member_count, const void *record,
                               double *predictions, size_t prediction_capacity,
                               double *output, size_t output_count, size_t *class_index);
/* Fit a stacking meta model from out-of-fold predictions in row-major,
 * member-major, class-major order. Coefficient arrays remain caller-owned.
 * Use gf_linear_fit_workspace(members) or
 * gf_logistic_fit_workspace(members*classes,classes) to size scratch. */
gf_status gf_ensemble_stack_regression(gf_ensemble *ensemble, const double *predictions,
                                         const double *targets, const double *sample_weights,
                                         size_t rows, size_t members, double l2,
                                         double *meta_weights, double *meta_bias,
                                         double *scratch, size_t scratch_count);
gf_status gf_ensemble_stack_classification(gf_ensemble *ensemble, const double *predictions,
                                             const size_t *targets, const double *sample_weights,
                                             size_t rows, size_t members, size_t classes,
                                             const gf_logistic_config *config,
                                             double *meta_weights, double *meta_biases,
                                             gf_logistic_report *report, double *scratch, size_t scratch_count);
#ifdef __cplusplus
}
#endif
#endif
