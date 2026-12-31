/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_AUTO_FIT_H
#define GOFAST_AUTO_FIT_H
#include "gofast/auto.h"
#include "gofast/calibration.h"
#include "gofast/ensemble.h"
#include "gofast/gbdt.h"
#include "gofast/nn.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Automatic model choice for a table of numbers. Linear models, boosted trees
 * and networks of several sizes, and votes and stacks of the best of them,
 * compete on the same folds, with missing values filled, categories encoded
 * and features scaled inside each fold. Successive halving drops weak
 * candidates on part of a large table. For a rare class every candidate
 * competes a second time with balanced class weights. The winner is trained
 * on all rows; its probabilities are calibrated and a decision threshold is
 * chosen on out-of-fold predictions. */
typedef struct {
    const double *inputs;             /* rows x features; NaN is missing */
    size_t rows, features;
    const double *targets;            /* class index or value */
    size_t classes;                   /* 0 for regression */
    const unsigned char *categorical; /* optional flags: codes 0 to 254 */
    const double *weights;            /* optional, nonnegative */
    const double *times;              /* optional: folds train on the past only */
    double gap;                       /* time left out before every test part */
} gf_auto_data;
typedef enum { GF_AUTO_LINEAR, GF_AUTO_TREES, GF_AUTO_NETWORK, GF_AUTO_COMBINED } gf_auto_learner;
/* DEFAULT is accuracy, balanced accuracy for a rare class, RMSE for values and
 * MAE for values with outliers. */
typedef enum { GF_AUTO_SCORE_DEFAULT, GF_AUTO_SCORE_ACCURACY, GF_AUTO_SCORE_BALANCED_ACCURACY, GF_AUTO_SCORE_LOG_LOSS,
               GF_AUTO_SCORE_RMSE, GF_AUTO_SCORE_MAE, GF_AUTO_SCORE_R2 } gf_auto_score;
/* Zero values select the defaults. */
typedef struct {
    gf_auto_goal goal;
    gf_auto_score score;
    double tolerance;                 /* for speed and size (0.01) */
    size_t max_model_bytes;
    double max_latency_seconds;
    size_t folds;                     /* (5) */
    uint64_t seed;
    int without_linear, without_trees, without_networks, without_ensembles, without_calibration;
    const gf_threshold_goal *threshold; /* optional, two classes, for class 1 */
    /* Optional clock in seconds. Without it the latency is estimated from the
     * number of operations, and equal seeds give equal choices. */
    double (*clock)(void *user);
    int (*should_stop)(void *user);   /* optional budget; keeps what is complete */
    void *user;
} gf_auto_config;
#define GF_AUTO_MAX_RESULTS 16
#define GF_AUTO_MAX_MEMBERS 3
typedef struct {
    const char *name, *description;
    gf_auto_learner learner;
    int weighted;                     /* trained with balanced class weights */
    gf_auto_candidate measured;       /* score, latency, size and rows used */
    gf_auto_status status;
    int pareto, pruned, failed;
} gf_auto_result;
typedef struct {
    gf_auto_result results[GF_AUTO_MAX_RESULTS]; size_t count;
    size_t winner, best;              /* SIZE_MAX without a winner */
    size_t folds, rungs;
    gf_auto_score score; int maximize, imbalanced, stopped;
    double loss_before, loss_platt, loss_isotonic; /* calibration, NaN if unused */
    int calibrated, has_threshold; gf_threshold_result threshold;
} gf_auto_fit_report;
typedef struct {
    gf_auto_learner learner; int native; size_t width;
    const double *fill, *mean, *factor; const size_t *codes; const unsigned char *indicator;
    const double *weights, *biases;
    gf_gbdt trees; gf_dense_network network;
    double target_mean, target_scale;
} gf_auto_member;
/* The model points into the memory given to gf_auto_fit. Do not modify it. */
typedef struct {
    size_t features, classes, member_count;
    gf_auto_member members[GF_AUTO_MAX_MEMBERS];
    gf_ensemble ensemble;             /* with more than one member */
    int calibrated; gf_calibration calibration;
    int has_threshold; double threshold;
    size_t scratch_doubles, bytes;    /* prediction scratch, memory used */
} gf_auto_model;
/* An upper bound of the memory gf_auto_fit needs for the data. */
gf_status gf_auto_fit_memory(const gf_auto_data *data, const gf_auto_config *config, size_t *bytes);
/* memory must be aligned for double and size_t. After success the first
 * model->bytes of it belong to the model, the rest is free again. config may
 * be NULL. GF_END: no candidate meets the limits, the report says why.
 * GF_CANCELLED: stopped before any candidate was complete. */
gf_status gf_auto_fit(const gf_auto_data *data, const gf_auto_config *config, void *memory, size_t bytes,
                      gf_auto_model *model, gf_auto_fit_report *report);
/* scores receives the class probabilities (classes entries) and label the
 * class; for regression scores receives the value and label may be NULL. */
gf_status gf_auto_predict(const gf_auto_model *model, const double *input, size_t input_count,
                          double *scores, size_t score_count, size_t *label, double *scratch, size_t scratch_count);
#ifdef __cplusplus
}
#endif
#endif
