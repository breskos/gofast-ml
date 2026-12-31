/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_HOEFFDING_H
#define GOFAST_HOEFFDING_H
#include "gofast/gofast.h"
#include "gofast/drift.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Bounded histogram primitives for streaming Hoeffding trees. These are not
 * a complete tree or forest. All arrays are caller-owned and distinct. */
typedef enum { GF_HOEFFDING_CLASSIFICATION, GF_HOEFFDING_REGRESSION } gf_hoeffding_task;
typedef struct {
    gf_hoeffding_task task;
    size_t classes, edge_count;
    const double *edges;
    double *counts;
} gf_hoeffding_histogram;
typedef struct { size_t cut; double threshold, merit; } gf_hoeffding_split;
/* Select at most bins-1 quantile edges using finite input values. scratch
 * needs rows doubles, edges needs bins-1 doubles. Input and outputs cannot
 * overlap. discrete is true if the number of unique values fits into bins. */
gf_status gf_hoeffding_quantile_edges(const double *values, size_t rows, size_t bins,
                                       double *scratch, size_t scratch_count,
                                       double *edges, size_t edge_capacity,
                                       size_t *edge_count, int *discrete);
/* Counts needs (edge_count+1)*classes doubles for classification and three
 * doubles per bin for regression. Initialized to zero. Edges are strictly
 * increasing; bin b covers edges[b-1] < value <= edges[b]. */
gf_status gf_hoeffding_histogram_init(gf_hoeffding_histogram *histogram,
                                       gf_hoeffding_task task, size_t classes,
                                       const double *edges, size_t edge_count,
                                       double *counts, size_t count_capacity);
gf_status gf_hoeffding_histogram_add(gf_hoeffding_histogram *histogram, double feature,
                                      size_t class_index, double target, double weight);
/* Find the best information-gain or variance-reduction candidate. scratch
 * needs 2*classes doubles for classification and is unused for regression.
 * found=0 when there is no eligible split. min_branch is in (0,0.5). */
gf_status gf_hoeffding_histogram_best(const gf_hoeffding_histogram *histogram,
                                       double min_branch, double *scratch, size_t scratch_count,
                                       gf_hoeffding_split *split, int *found);
/* Decision for a candidate versus the second-best merit (including no split).
 * sample_count is the leaf sample count, not the summed sample weights. */
gf_status gf_hoeffding_should_split(gf_hoeffding_task task, size_t classes,
                                     size_t sample_count, double delta, double tie,
                                     double best, double second, int *split);
/* Fixed-edge, mean-leaf streaming tree. This bounded subset uses a shared
 * set of precomputed edges per feature; it does not yet implement adaptive
 * regression model leaves, dynamic child edges, or reference persistence. Split feature
 * subsets are chosen deterministically per node from feature_seed; this is
 * not gopher-learn’s Go random stream. */
typedef enum { GF_HOEFFDING_MEAN, GF_HOEFFDING_BAYES, GF_HOEFFDING_ADAPTIVE } gf_hoeffding_leaf_mode;
typedef struct {
    size_t left, right, feature, depth, count, since_split;
    double threshold, mean_error, model_error;
} gf_hoeffding_node;
typedef struct {
    gf_hoeffding_task task;
    size_t features, classes, edges_per_feature, max_nodes, max_depth, grace;
    size_t split_features; /* zero means all */
    uint64_t feature_seed;
    gf_hoeffding_leaf_mode leaf_mode; /* Bayes/adaptive classification only */
    double delta, tie, min_branch;
} gf_hoeffding_tree_config;
typedef struct {
    gf_hoeffding_tree_config config;
    gf_hoeffding_node *nodes;
    const double *edges;
    const size_t *feature_edge_counts; /* NULL means all slots are used */
    double *counts, *totals;
    size_t node_count;
} gf_hoeffding_tree;
/* Reports array sizes for exactly max_nodes nodes. Counts are indexed by
 * node, feature, bin and class/statistic; totals by node and class/statistic. */
gf_status gf_hoeffding_tree_requirements(const gf_hoeffding_tree_config *config,
                                         size_t *edges, size_t *counts, size_t *totals,
                                         size_t *scratch);
gf_status gf_hoeffding_tree_init(gf_hoeffding_tree *tree, const gf_hoeffding_tree_config *config,
                                 gf_hoeffding_node *nodes, size_t node_capacity,
                                 const double *edges, size_t edge_count,
                                 double *counts, size_t count_capacity,
                                 double *totals, size_t total_capacity);
/* Variant with an edge count per feature, each at most edges_per_feature.
 * Edges occupy fixed-size feature slots; unused values are ignored. The count
 * array is borrowed and must remain immutable and alive with the tree. */
gf_status gf_hoeffding_tree_init_variable(gf_hoeffding_tree *tree, const gf_hoeffding_tree_config *config,
                                           gf_hoeffding_node *nodes, size_t node_capacity,
                                           const double *edges, size_t edge_count,
                                           const size_t *feature_edge_counts, size_t feature_count,
                                           double *counts, size_t count_capacity,
                                           double *totals, size_t total_capacity);
/* Fit fixed-capacity quantile edge slots from a row-major feature matrix.
 * scratch needs 2*rows doubles; discrete and feature_edge_counts need one
 * entry per feature. Each edge slot has bins-1 doubles. */
gf_status gf_hoeffding_quantile_matrix(const double *values, size_t rows, size_t features, size_t bins,
                                        double *scratch, size_t scratch_count,
                                        double *edges, size_t edge_capacity,
                                        size_t *feature_edge_counts, int *discrete, size_t feature_capacity);
/* Learn a single weighted sample, evaluating a split every grace samples.
 * Mutation is in place; an error can leave partial changes. Scratch must have
 * the capacity reported by requirements. Inputs and storage must not alias. */
gf_status gf_hoeffding_tree_learn(gf_hoeffding_tree *tree, const double *input, size_t input_count,
                                  size_t class_index, double target, double weight,
                                  double *scratch, size_t scratch_count);
/* Classification uses the configured mean, Bayes or adaptive leaf. Regression
 * returns a mean. An empty mean leaf predicts uniformly or zero. */
gf_status gf_hoeffding_tree_predict(const gf_hoeffding_tree *tree, const double *input,
                                    size_t input_count, double *output, size_t output_count);
/* Classification leaf probabilities from histogram Naive Bayes with Laplace
 * smoothing. This is separate from the mean-leaf prediction and does not
 * enable automatic adaptive-leaf selection. */
gf_status gf_hoeffding_tree_predict_bayes(const gf_hoeffding_tree *tree, const double *input,
                                          size_t input_count, double *output, size_t output_count);
/* Online-bagging ensemble of caller-initialized fixed-edge trees. Member
 * state and trees are caller-owned. This subset does not yet include drift
 * detectors, background trees or automatic replacement. */
typedef struct { gf_hoeffding_tree *tree; uint64_t seen; double error; } gf_hoeffding_member;
typedef struct {
    gf_hoeffding_member *members;
    size_t count;
    double lambda;
    uint64_t random_state;
} gf_hoeffding_forest;
gf_status gf_hoeffding_forest_init(gf_hoeffding_forest *forest, gf_hoeffding_member *members,
                                   size_t count, double lambda, uint64_t seed);
/* scratch needs classes doubles for classification or one for regression. */
gf_status gf_hoeffding_forest_predict(const gf_hoeffding_forest *forest, const double *input,
                                      size_t input_count, double *output, size_t output_count,
                                      double *scratch, size_t scratch_count);
/* Returns the ensemble prediction before training. scratch needs output_count
 * plus the largest tree scratch requirement. Each member observes the sample
 * before receiving a seeded Poisson-weighted training update. Mutation may be
 * partial on failure. The random stream differs from gopher-learn. */
gf_status gf_hoeffding_forest_learn(gf_hoeffding_forest *forest, const double *input,
                                    size_t input_count, size_t class_index, double target, double weight,
                                    double *output, size_t output_count,
                                    double *scratch, size_t scratch_count);
/* Optional adaptive layer. Each member needs a distinct, already-initialized
 * background tree with the same task and dimensions, plus initialized ADWIN
 * warning and optional drift detectors. A warning starts the background;
 * confirmed rising drift promotes it once its error is lower over at least
 * grace samples, or discards it after 20*grace. All objects are caller-owned. */
typedef struct {
    gf_hoeffding_tree *background;
    gf_adwin *warning, *drift;
    size_t background_seen;
    double background_error, active_error;
    int active, pending;
} gf_hoeffding_adaptive_member;
typedef struct {
    gf_hoeffding_forest *forest;
    gf_hoeffding_adaptive_member *members;
} gf_hoeffding_adaptive_forest;
gf_status gf_hoeffding_adaptive_init(gf_hoeffding_adaptive_forest *adaptive,
                                      gf_hoeffding_forest *forest,
                                      gf_hoeffding_adaptive_member *members, size_t count);
/* Same workspace and partial-failure rules as gf_hoeffding_forest_learn.
 * replaced receives the number of promoted trees on success. */
gf_status gf_hoeffding_adaptive_learn(gf_hoeffding_adaptive_forest *adaptive,
                                       const double *input, size_t input_count,
                                       size_t class_index, double target, double weight,
                                       double *output, size_t output_count, size_t *replaced,
                                       double *scratch, size_t scratch_count);
#ifdef __cplusplus
}
#endif
#endif
