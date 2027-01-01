/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_AUTO_FIT_H
#define GOFAST_AUTO_FIT_H
#include "gofast/auto.h"
#include "gofast/calibration.h"
#include "gofast/ensemble.h"
#include "gofast/gbdt.h"
#include "gofast/hoeffding.h"
#include "gofast/interval.h"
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
 * chosen on out-of-fold predictions. Before that, settings around the winner
 * are tried, and one is adopted if it is more than one standard deviation
 * better. Values get an interval from the errors on the test parts. */
typedef struct {
    const double *inputs;             /* rows x features; NaN is missing */
    size_t rows, features;
    const double *targets;            /* class index or value */
    size_t classes;                   /* 0 for regression */
    const unsigned char *categorical; /* optional flags: codes 0 to 254 */
    const double *weights;            /* optional, nonnegative */
    const double *times;              /* optional: folds train on the past only */
    double gap;                       /* time left out before every test part */
    /* 0: every candidate uses all columns. Otherwise the columns from this one
     * on, such as lags of the target, belong to linear-lags and trees-lags. */
    size_t base_features;
    const double *class_weights;      /* optional, one per class: times the weight of a row */
    /* Optional, one per feature: 1 if a value or the probability of class 1
     * never falls when the feature grows, -1 if it never rises, 0 for free
     * ones. Numbers only, and not for more than two classes. Only trees keep to
     * it, so no other learner competes then. */
    const signed char *monotone;
} gf_auto_data;
typedef enum { GF_AUTO_LINEAR, GF_AUTO_TREES, GF_AUTO_NETWORK, GF_AUTO_COMBINED, GF_AUTO_FOREST } gf_auto_learner;
/* DEFAULT is accuracy, balanced accuracy for a rare class, RMSE for values and
 * MAE for values with outliers. */
typedef enum { GF_AUTO_SCORE_DEFAULT, GF_AUTO_SCORE_ACCURACY, GF_AUTO_SCORE_BALANCED_ACCURACY, GF_AUTO_SCORE_MACRO_F1,
               GF_AUTO_SCORE_MACRO_AUC, GF_AUTO_SCORE_LOG_LOSS, GF_AUTO_SCORE_BRIER,
               GF_AUTO_SCORE_RMSE, GF_AUTO_SCORE_MAE, GF_AUTO_SCORE_R2 } gf_auto_score;
/* "macro-f1" and the like; NULL for DEFAULT and unknown scores. */
const char *gf_auto_score_name(gf_auto_score score);
int gf_auto_score_maximize(gf_auto_score score);
/* Of values: the mean with SQUARED, the median with ABSOLUTE. HUBER is squared
 * up to huber_delta standard deviations of the target and linear beyond, which
 * outliers move less. Trees have the first two, linear models the first. */
typedef enum { GF_AUTO_LOSS_SQUARED, GF_AUTO_LOSS_ABSOLUTE, GF_AUTO_LOSS_HUBER } gf_auto_loss;
typedef enum { GF_AUTO_TANH, GF_AUTO_RELU, GF_AUTO_SIGMOID } gf_auto_activation;
/* Of the inputs of a network: mean 0 and variance 1, the range 0 to 1, or the
 * numbers as they are. Linear models always get the first, trees need none. */
typedef enum { GF_AUTO_STANDARDIZE, GF_AUTO_MIN_MAX, GF_AUTO_UNSCALED } gf_auto_scaling;
#define GF_AUTO_MAX_LAYERS 4
#define GF_AUTO_MAX_CANDIDATES 12
#define GF_AUTO_MAX_MEMBERS 8
/* One candidate with settings of the caller; zero values select the defaults
 * in brackets. Fields of other learners are ignored. */
typedef struct {
    gf_auto_learner learner;          /* LINEAR, TREES or NETWORK */
    const char *name;                 /* in the report (the learner) */
    double learning_rate;             /* trees (0.1), networks (0.01) */
    double l2;                        /* linear models and leaves of trees */
    size_t rounds, depth, min_leaf;   /* trees: at most (200), (5), (by the rows) */
    double subsample, column_sample;  /* trees: shares per tree (1) */
    int gaps_in_trees;                /* missing values go to the trees, not the median */
    int categories_in_trees;          /* split by sets, not one feature per category */
    size_t hidden[GF_AUTO_MAX_LAYERS]; /* networks: sizes of the hidden layers (32) */
    size_t epochs, batch_size;        /* at most (200), (32) */
    gf_auto_activation activation;    /* of the hidden layers */
    int layer_norm; double dropout, weight_decay;
    gf_auto_loss loss; double huber_delta; /* (1) */
    int balanced;                     /* balanced class weights */
    double vote;                      /* weight in an ensemble by vote; all 0 is equal */
    gf_auto_scaling scaling;          /* networks */
    /* Trees and networks stop early when the error on rows held out stops
     * falling: the share of the rows (0.15, and none below 40 rows), by class or
     * the latest in time, and the rounds (20) or epochs (10) without progress. */
    double validation_ratio; size_t patience;
    int without_early_stopping;       /* all rows train, all rounds or epochs */
} gf_auto_settings;
/* Where the interval of a value comes from. ERRORS: quantiles of the errors on
 * the test parts, equally wide everywhere. LEARNED: trees get two more models
 * for the quantiles and networks two more outputs, so the interval is wide where
 * the data is uncertain. Linear models and ensembles keep to the errors, and so
 * does a model whose learned interval holds a share of the targets that is more
 * than 0.1 off, breaks a limit, or costs a network more than one standard
 * deviation of its score. */
typedef enum { GF_AUTO_INTERVAL_ERRORS, GF_AUTO_INTERVAL_LEARNED } gf_auto_interval;
/* AUTO lets a vote and a stack of the best of every learner compete. The
 * others make an ensemble of all candidates given, 2 to GF_AUTO_MAX_MEMBERS. */
typedef enum { GF_AUTO_ENSEMBLE_AUTO, GF_AUTO_ENSEMBLE_VOTING, GF_AUTO_ENSEMBLE_STACKING } gf_auto_ensemble;
/* BEST keeps the one that lowers the log loss more, or none; the others are
 * taken in any case. */
typedef enum { GF_AUTO_CALIBRATION_BEST, GF_AUTO_CALIBRATION_PLATT, GF_AUTO_CALIBRATION_ISOTONIC } gf_auto_calibration;
/* One epoch of a network of the final model; validation_loss is NaN if no rows
 * are held out. */
typedef struct { size_t member, epoch; double training_loss, validation_loss; } gf_auto_epoch;
/* Zero values select the defaults. */
typedef struct {
    gf_auto_goal goal;
    gf_auto_score score;
    double tolerance;                 /* for speed and size (0.01) */
    size_t max_model_bytes;
    double max_latency_seconds;
    double max_training_seconds;      /* on all rows, needs clock */
    size_t folds;                     /* (5) */
    uint64_t seed;
    int without_linear, without_trees, without_networks, without_ensembles, without_calibration;
    const gf_threshold_goal *threshold; /* optional, two classes, for class 1 */
    gf_auto_calibration calibration;
    /* Candidates of the caller in place of the built-in list, at most
     * GF_AUTO_MAX_CANDIDATES, simplest first. Without tuning and ensembles one
     * candidate is a model with just these settings. */
    const gf_auto_settings *candidates; size_t candidate_count;
    gf_auto_ensemble ensemble;
    size_t trials;                    /* settings tried around the winner (12, at most 32) */
    int without_tuning, without_intervals;
    double interval_low, interval_high; /* quantiles of the interval (0.1, 0.9) */
    gf_auto_interval interval;
    int probe;                        /* only the linear model and the small trees */
    int compare_only;                 /* stop after the choice, without a model */
    /* When set, no candidates compete: an adaptive random forest learns the rows
     * once, in time order or else in the order given, and goes on learning with
     * gf_auto_learn. Task, features and classes are filled in, as are zero
     * values; max_leaves is then 200. Every row is predicted before it is
     * learned; the report has the score of these predictions in folds blocks
     * after the first one. Calibration and intervals are left out. */
    const gf_hoeffding_forest_config *forest;
    /* Optional clock in seconds. Without it the latency is estimated from the
     * number of operations, and equal seeds give equal choices. */
    double (*clock)(void *user);
    int (*should_stop)(void *user);   /* optional budget; keeps what is complete */
    /* Optional: folds are trained at the same time, and the trees of the final
     * model and its networks by several threads; the choice is the same as without. should_stop
     * is then called from all of them. With a clock the folds follow one
     * another, as times would depend on each other. Every worker up to the
     * number of folds needs memory of its own. */
    const gf_parallel *parallel;
    void (*on_epoch)(const gf_auto_epoch *epoch, void *user); /* optional */
    void *user;
} gf_auto_config;
#define GF_AUTO_MAX_RESULTS 16
typedef struct {
    const char *name, *description;
    gf_auto_learner learner;
    int weighted;                     /* trained with balanced class weights */
    gf_auto_candidate measured;       /* score, latency, size and rows used */
    gf_auto_status status;
    int pareto, pruned, failed;
} gf_auto_result;
typedef struct {
    size_t trials;                    /* settings compared, 0 if none */
    int accepted;
    gf_auto_candidate before, after;  /* the winner and the best setting */
    /* the best setting; fields of other learners are zero */
    double learning_rate, l2, subsample, dropout, weight_decay;
    size_t rounds, depth, min_leaf, hidden[GF_AUTO_MAX_LAYERS];
} gf_auto_tuning;
typedef struct {
    gf_auto_result results[GF_AUTO_MAX_RESULTS]; size_t count;
    size_t winner, best;              /* SIZE_MAX without a winner */
    size_t folds, rungs;
    gf_auto_score score; int maximize, imbalanced, stopped;
    double loss_before, loss_platt, loss_isotonic; /* calibration, NaN if unused */
    int calibrated, has_threshold; gf_threshold_result threshold;
    gf_auto_tuning tuning;
    /* Share of targets inside the interval, measured with the errors of the
     * other folds. It is adopted if the share is within 0.1 of the wanted one. */
    int has_interval; double interval_coverage, interval_width;
    int interval_learned;             /* by the model, see gf_auto_interval */
    double learned_coverage, learned_width; /* of a learned one, also if it is not used; else 0 */
} gf_auto_fit_report;
typedef struct {
    gf_auto_learner learner; int native; size_t inputs, width;
    const double *fill, *mean, *factor; const size_t *codes; const unsigned char *indicator;
    const double *average; /* of the encoded features, for explanations */
    const double *weights, *biases;
    gf_gbdt trees; gf_dense_network network;
    gf_hoeffding_forest *forest;      /* changed by gf_auto_learn only */
    double target_mean, target_scale;
    gf_gbdt low, high;                /* of trees with a learned interval */
} gf_auto_member;
/* The model points into the memory given to gf_auto_fit. Do not modify it. */
typedef struct {
    size_t features, classes, member_count;
    gf_auto_member members[GF_AUTO_MAX_MEMBERS];
    gf_ensemble ensemble;             /* with more than one member */
    int calibrated; gf_calibration calibration;
    int has_threshold; double threshold;
    int has_interval; double interval_low, interval_high; /* added to a value */
    int interval_learned;             /* by the member, instead of the two */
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
/* The value with its interval; without one low and high are the value. */
gf_status gf_auto_predict_interval(const gf_auto_model *model, const double *input, size_t input_count,
                                   gf_prediction_interval *result, double *scratch, size_t scratch_count);
/* One more record for a model with a forest: predicts as gf_auto_predict does,
 * then learns the target, a class index or value. weight is positive. replaced
 * may be NULL and receives the number of trees replaced after a drift.
 * GF_INVALID_ARGUMENT for models without a forest. */
gf_status gf_auto_learn(gf_auto_model *model, const double *input, size_t input_count, double target, double weight,
                        double *scores, size_t score_count, size_t *label, size_t *replaced, double *scratch, size_t scratch_count);
/* Shapley values of groups of columns for one prediction: the share of every
 * group in the difference to the base, the prediction with every column at its
 * average. The scale is the value, or the probability of class label.
 * groups has one group index per input column. Exact for up to 10 groups,
 * otherwise from 64 random orders; the sum is exact either way. scratch needs
 * gf_auto_explain_scratch doubles. */
typedef struct { double base, value; int exact; } gf_auto_explanation;
gf_status gf_auto_explain_scratch(const gf_auto_model *model, size_t group_count, size_t *doubles);
gf_status gf_auto_explain(const gf_auto_model *model, const double *input, size_t input_count, size_t label,
                          const size_t *groups, size_t group_count, gf_auto_explanation *result, double *contributions,
                          double *scratch, size_t scratch_count);
/* A model as a file: little-endian, version 1, with a checksum; described in
 * docs/auto-model.md. Reading checks everything and puts the model into memory,
 * aligned as for gf_auto_fit. gf_auto_model_open reports the memory it needs. */
gf_status gf_auto_model_size(const gf_auto_model *model, size_t *bytes);
gf_status gf_auto_model_write(const gf_auto_model *model, void *output, size_t capacity, size_t *written);
gf_status gf_auto_model_open(const void *input, size_t length, size_t *memory_bytes);
gf_status gf_auto_model_read(const void *input, size_t length, void *memory, size_t bytes, gf_auto_model *model);
#ifdef __cplusplus
}
#endif
#endif
