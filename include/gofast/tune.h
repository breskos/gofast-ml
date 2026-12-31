/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_TUNE_H
#define GOFAST_TUNE_H
#include "gofast/gofast.h"
#include "gofast/linear.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct { const double *values; size_t count; } gf_tune_axis;
typedef struct { double mean, standard_deviation; size_t iterations; } gf_tune_trial;
typedef gf_status (*gf_tune_evaluate)(const double *candidate, size_t dimensions,
                                      const size_t *fold_assignment, size_t rows,
                                      size_t validation_fold, void *user,
                                      double *score, size_t *iterations);
/* Generate the Cartesian product of finite axis values in row-major order.
 * Count may be queried separately; the last axis changes fastest. Inputs and
 * outputs must be distinct. */
gf_status gf_tune_grid_count(const gf_tune_axis *axes, size_t dimensions, size_t *count);
gf_status gf_tune_grid(const gf_tune_axis *axes, size_t dimensions,
                        double *candidates, size_t capacity, size_t *count);
/* Seeded sample without replacement. workspace has total entries; output
 * has selected entries and must not overlap workspace. The seed starts
 * the stream of gf_random_init. Selecting everything keeps the order. */
gf_status gf_tune_sample(size_t total, size_t selected, uint64_t seed,
                          size_t *output, size_t *workspace);
/* Evaluate every candidate on the same fold assignments. The callback owns
 * training and must fit preprocessing only on the training fold to avoid
 * leakage. Assignments contain values in [0,folds), all folds must be nonempty.
 * scores has candidate_count*folds entries, trials has candidate_count.
 * maximize=0 minimizes and maximize=1 maximizes. Ties keep the first candidate.
 * Trial iterations are the sum across folds; the deviation uses folds-1.
 * All storage arrays must be distinct.
 * Callback errors are returned immediately; prior results remain written and
 * best_index is changed only on success. No allocation or parallelism. */
gf_status gf_tune_search(const double *candidates, size_t candidate_count, size_t dimensions,
                          const size_t *fold_assignment, size_t rows, size_t folds,
                          int maximize, gf_tune_evaluate evaluate, void *user,
                          double *scores, size_t score_capacity,
                          gf_tune_trial *trials, size_t trial_capacity, size_t *best_index);
typedef enum { GF_TUNE_RMSE, GF_TUNE_MAE, GF_TUNE_R2 } gf_regression_metric;
typedef enum { GF_TUNE_ACCURACY, GF_TUNE_LOG_LOSS } gf_classification_metric;
/* Model-specific cross-validation. Scaling is fitted independently on each
 * training fold. penalties contains one L2 value per candidate; fold_scores
 * and trials use the layout documented for gf_tune_search. */
gf_status gf_tune_regression_workspace(size_t rows, size_t features, size_t *scratch_doubles);
gf_status gf_tune_regression(const double *data, const double *targets, size_t rows, size_t features,
                              const double *penalties, size_t candidate_count,
                              const size_t *fold_assignment, size_t folds, gf_regression_metric metric,
                              double *fold_scores, size_t score_capacity,
                              gf_tune_trial *trials, size_t trial_capacity, size_t *best_index,
                              double *scratch, size_t scratch_count);
gf_status gf_tune_logistic_workspace(size_t rows, size_t features, size_t classes,
                                      size_t *scratch_doubles, size_t *scratch_indices);
gf_status gf_tune_logistic(const double *data, const size_t *targets, size_t rows,
                            size_t features, size_t classes, const double *penalties, size_t candidate_count,
                            const size_t *fold_assignment, size_t folds, gf_classification_metric metric,
                            const gf_logistic_config *config, double *fold_scores, size_t score_capacity,
                            gf_tune_trial *trials, size_t trial_capacity, size_t *best_index,
                            double *scratch, size_t scratch_count, size_t *indices, size_t index_count);
#ifdef __cplusplus
}
#endif
#endif
