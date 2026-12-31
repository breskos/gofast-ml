/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_AUTO_H
#define GOFAST_AUTO_H
#include "gofast/gofast.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef enum { GF_AUTO_BALANCED, GF_AUTO_ACCURACY, GF_AUTO_SPEED, GF_AUTO_SIZE } gf_auto_goal;
typedef enum {
    GF_AUTO_NOT_COMPARED, GF_AUTO_ELIGIBLE, GF_AUTO_CHOSEN, GF_AUTO_TOO_LARGE,
    GF_AUTO_TOO_SLOW, GF_AUTO_TRAIN_TOO_SLOW, GF_AUTO_INVALID_SCORE
} gf_auto_status;
typedef struct {
    double mean, standard_deviation, latency_seconds, training_seconds;
    size_t model_bytes, rows, rank;
    int available;
} gf_auto_candidate;
typedef struct {
    gf_auto_goal goal;
    double tolerance, max_latency_seconds, max_training_seconds;
    size_t max_model_bytes;
    int maximize;
} gf_auto_choice_config;
typedef struct { gf_auto_status status; int pareto; } gf_auto_candidate_report;
typedef struct { size_t winner, best, compared_rows; } gf_auto_choice;
/* Choose among available, already-evaluated candidates on the largest number
 * of rows. Balanced uses one standard deviation; speed and size use relative
 * tolerance (zero selects .01). Speed treats latencies within 1.5x as tied.
 * Rank orders simplicity; ties of rank retain input order. Hard limits of
 * zero are disabled. Pareto marks are computed among all candidates compared,
 * including those excluded by limits. A NaN mean marks an invalid score;
 * other measurements must be finite and nonnegative. On no eligible model,
 * winner and best are SIZE_MAX and the function still succeeds. The caller
 * supplies reports[count]; all arrays are distinct. This is the choice policy,
 * not the full automatic training and evaluation workflow. */
gf_status gf_auto_choose(const gf_auto_candidate *candidates, size_t count,
                           const gf_auto_choice_config *config, gf_auto_candidate_report *reports,
                           size_t report_count, gf_auto_choice *choice);
typedef enum { GF_AUTO_METRIC_ACCURACY, GF_AUTO_METRIC_BALANCED_ACCURACY, GF_AUTO_METRIC_RMSE } gf_auto_metric;
typedef struct {
    size_t classes, rarest_count;
    double balance;
    int imbalanced;
    gf_auto_metric suggested_metric;
} gf_auto_class_profile;
/* Profile class indices; every class must occur. counts has classes entries.
 * The result uses the reference's balance and 0.5 imbalance cutoff. */
gf_status gf_auto_profile_classification(const size_t *targets, size_t rows, size_t classes,
                                          size_t *counts, size_t count_capacity, gf_auto_class_profile *profile);
typedef struct {
    double mean, standard_deviation, median, robust_standard_deviation;
    double outlier_share, huber_delta_scaled;
    int has_outliers;
    gf_auto_metric suggested_metric;
} gf_auto_regression_profile;
/* Profile finite regression targets using median absolute deviation. scratch
 * has rows doubles and must not overlap targets. A zero robust scale or zero
 * variance yields zero outlier share and Huber delta. */
gf_status gf_auto_profile_regression(const double *targets, size_t rows, double *scratch,
                                      size_t scratch_count, gf_auto_regression_profile *profile);
/* Successive-halving pruning: keep the best third and candidates within the
 * reference's tolerance/deviation band. finished holds distinct candidate
 * indices. Ties in score retain finished order during ranking; returned
 * indices are sorted numerically. scratch and output each need finished_count
 * entries; all arrays must be distinct. NaN scores rank last. */
gf_status gf_auto_prune(const gf_auto_candidate *candidates, size_t candidate_count,
                          const size_t *finished, size_t finished_count, int maximize, double tolerance,
                          size_t *output, size_t output_capacity, size_t *scratch, size_t scratch_capacity,
                          size_t *output_count);
typedef gf_status (*gf_auto_evaluate_candidate)(size_t candidate_index, size_t rows,
                                                 void *user, gf_auto_candidate *result);
typedef struct { size_t rows, started, finished; } gf_auto_rung;
typedef struct { gf_auto_choice choice; size_t rung_count, evaluations; int stopped; } gf_auto_search_report;
typedef struct {
    gf_auto_evaluate_candidate evaluate;
    int (*should_stop)(void *user); /* optional budget/cancellation check */
    void *user;
} gf_auto_search_hooks;
/* Callback-driven successive halving on strictly increasing data sizes. On
 * entry candidate.available selects the initial candidates and rank defines
 * simplicity; callbacks supply measured scores, size and timings. Returned
 * candidates retain their latest completed evaluation; pruned candidates
 * are marked unavailable. A stop callback or GF_CANCELLED from evaluate stops the search and chooses from evaluations
 * on the most rows completed so far. Other callback errors return immediately.
 * active, finished, order and kept each need count entries, rungs need
 * rung_count entries, reports need count entries. All arrays are caller-owned
 * and distinct. This orchestrates callbacks; model fitting, fold-local
 * preprocessing and timing are the caller's responsibility. */
gf_status gf_auto_halving(gf_auto_candidate *candidates, size_t count,
                            const size_t *rung_rows, size_t rung_count,
                            const gf_auto_choice_config *config, const gf_auto_search_hooks *hooks,
                            size_t *active, size_t *finished, size_t *order, size_t *kept, size_t workspace_count,
                            gf_auto_rung *rungs, size_t rung_capacity,
                            gf_auto_candidate_report *reports, size_t report_count,
                            gf_auto_search_report *result);
#ifdef __cplusplus
}
#endif
#endif
