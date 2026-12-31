/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_LINEAR_H
#define GOFAST_LINEAR_H
#include "gofast/gofast.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Inference for coefficients in original feature units, as in gopher-learn.
 * Arrays are caller-owned, must have the stated sizes, and must not overlap
 * outputs. All coefficients and inputs must be finite. */
gf_status gf_linear_predict(const double *weights, size_t features, double bias,
                            const double *input, size_t input_count, double *result);

/* weights has classes * features elements in class-major order, biases has
 * classes elements, and probabilities has classes elements. No allocation.
 * On an error probabilities may have been partially overwritten. */
gf_status gf_logistic_probabilities(const double *weights, const double *biases,
    size_t classes, size_t features, const double *input, size_t input_count,
    double *probabilities, size_t probability_count);

typedef struct { double l2, tolerance; size_t max_iterations; } gf_logistic_config;
typedef struct { double loss; size_t iterations; int converged; } gf_logistic_report;
/* Softmax regression trained with L-BFGS and standardized features. Zero l2
 * selects 1e-4; a negative l2 disables regularization. Zero tolerance and
 * max_iterations select 1e-6 and 500. Sample weights may be NULL; a zero
 * weight means one, matching gopher-learn. Coefficients are returned in
 * original feature units. Arrays are caller-owned, distinct and sized for
 * rows*features inputs, rows class indices, classes*features weights and
 * classes biases. Outputs may be modified on failure. */
gf_status gf_logistic_fit_workspace(size_t features, size_t classes, size_t *scratch_doubles);
gf_status gf_logistic_fit(const double *data, const size_t *targets, const double *sample_weights,
                           size_t rows, size_t features, size_t classes,
                           const gf_logistic_config *config, double *weights, double *biases,
                           gf_logistic_report *report, double *scratch, size_t scratch_count);

/* Ordinary or ridge regression, using population feature standardization and
 * Cholesky normal equations as in gopher-learn. Unweighted samples only.
 * Data is row-major, targets has rows values; weights has features values.
 * All storage is caller-owned; none of these arrays may overlap. On failure
 * weights and bias are unchanged, scratch may be overwritten. */
gf_status gf_linear_fit_workspace(size_t features, size_t *scratch_doubles);
gf_status gf_linear_fit(const double *data, size_t data_count,
                        const double *targets, size_t target_count,
                        size_t rows, size_t features, double l2,
                        double *weights, double *bias,
                        double *scratch, size_t scratch_count);
/* Weighted counterpart. A sample weight of zero means one; negative and
 * non-finite weights are rejected. Feature scaling remains unweighted,
 * while feature and target centering use the sample weights. */
gf_status gf_linear_fit_weighted(const double *data, size_t data_count,
                                 const double *targets, size_t target_count,
                                 const double *sample_weights, size_t weight_count,
                                 size_t rows, size_t features, double l2,
                                 double *weights, double *bias,
                                 double *scratch, size_t scratch_count);
#ifdef __cplusplus
}
#endif
#endif
