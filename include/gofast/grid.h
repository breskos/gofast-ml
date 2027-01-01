/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_GRID_H
#define GOFAST_GRID_H
#include "gofast/auto_fit.h"
#include "gofast/parallel.h"
#include "gofast/tune.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Cross-validated search over settings of trees, networks and linear models.
 * Unlike gf_auto_fit it trains every candidate on every fold and leaves the
 * choice to the caller. Folds, trainings and scores equal those of the
 * reference for the same seed.
 *
 * The values to try; an axis without values keeps the default. Fields of other
 * learners are ignored. */
typedef struct {
    gf_auto_learner learner;
    gf_tune_axis rounds, depth, learning_rate, min_leaf, l2, subsample; /* trees; l2 linear, learning_rate networks too */
    const size_t (*hidden)[GF_AUTO_MAX_LAYERS]; size_t hidden_count; /* networks */
    gf_tune_axis activation, batch_size, dropout, weight_decay, layer_norm; /* activation: gf_auto_activation */
} gf_grid_space;
/* Number of combinations, and the one at an index. The first axis changes
 * fastest, in the order above and for networks hidden, activation,
 * learning_rate, batch_size, dropout, weight_decay, layer_norm. For a random
 * part of a large space take indices from gf_tune_sample. */
gf_status gf_grid_size(const gf_grid_space *space, size_t *count);
gf_status gf_grid_candidate(const gf_grid_space *space, size_t index, gf_auto_settings *settings);
/* Zero values select the defaults in brackets. */
typedef struct {
    size_t folds;                     /* (5) */
    int ordered; size_t gap;          /* rows in time order: folds train on the past, gap rows are left out */
    gf_auto_score score;              /* (accuracy, RMSE) */
    size_t epochs;                    /* networks (100), unless a candidate has its own */
    int without_early_stopping; size_t patience; /* networks (10) */
    double validation_ratio;          /* held out for early stopping (0.1) */
    int without_scaling;              /* networks get standardized inputs */
    uint64_t seed;                    /* (1) */
    const gf_parallel *parallel;      /* optional */
} gf_grid_config;
typedef struct {
    const double *inputs, *targets;   /* rows x features; class index or value */
    size_t rows, features, classes;   /* 0 classes for values */
    /* Optional, one per row: how much it counts in training and for early
     * stopping, relative to the others; 0 counts as 1. Scores count every row
     * alike. */
    const double *weights;
} gf_grid_data;
/* Trees here take the defaults of gbdt.h where settings are zero (depth 6, 20
 * rows per leaf). The settings loss, balanced, gaps_in_trees,
 * categories_in_trees and column_sample belong to gf_auto_fit and have to be
 * zero; inputs are finite. */
gf_status gf_grid_memory(const gf_grid_data *data, const gf_auto_settings *candidates, size_t count, const gf_grid_config *config, size_t *bytes);
/* scores has count x folds entries and trials one per candidate, with the sum
 * of the epochs of a network in iterations. memory is aligned for double and
 * size_t. best is the first of the best candidates. */
gf_status gf_grid_search(const gf_grid_data *data, const gf_auto_settings *candidates, size_t count, const gf_grid_config *config,
                         void *memory, size_t bytes, double *scores, size_t score_count, gf_tune_trial *trials, size_t trial_count, size_t *best);
#ifdef __cplusplus
}
#endif
#endif
