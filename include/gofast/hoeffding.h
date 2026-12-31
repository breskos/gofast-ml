/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_HOEFFDING_H
#define GOFAST_HOEFFDING_H
#include "gofast/drift.h"
#include "gofast/random.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Decision trees that learn from a stream, one sample at a time, in bounded
 * memory. A leaf splits once the Hoeffding bound shows that its best split
 * would also be the best on infinite data. The split candidates come from the
 * first grace samples and are spread anew over the values of every child.
 * Equal settings, seeds and samples give the trees of gopher-learn. */
typedef enum { GF_HOEFFDING_CLASSIFICATION, GF_HOEFFDING_REGRESSION } gf_hoeffding_task;
/* What a leaf predicts: ADAPTIVE uses the leaf model (Naive Bayes, or a linear
 * model for regression) while it makes fewer errors than the class
 * distribution or mean; MEAN and MODEL always use one of them. */
typedef enum { GF_HOEFFDING_ADAPTIVE, GF_HOEFFDING_MEAN, GF_HOEFFDING_MODEL } gf_hoeffding_leaf_mode;
/* Zero selects the default in parentheses. */
typedef struct {
    gf_hoeffding_task task;
    size_t features, classes;  /* classes is 0 for regression */
    size_t grace;              /* samples between two attempts to split (200) */
    size_t bins;               /* bins per feature and leaf, 2 to 4096 (32) */
    size_t max_depth;          /* 1 to 1000 (20) */
    size_t max_leaves;         /* bounds the memory (1000) */
    double delta;              /* confidence of a split is 1-delta (1e-7) */
    double tie;                /* split close candidates below this bound (0.05) */
    double min_branch;         /* least share of the weight per side (0.01) */
    double learning_rate;      /* of the linear leaf models (0.1) */
    gf_hoeffding_leaf_mode leaf_mode;
    size_t split_features;     /* random features per leaf; 0 means all */
    uint64_t seed;
} gf_hoeffding_config;

typedef struct { double weight, mean, m2; } gf_hoeffding_moments;
typedef struct {
    size_t feature, edge_count;
    int discrete;              /* every value has a bin of its own */
    double min, max;           /* infinite while no value was seen */
    double *edges, *counts, *totals;
} gf_hoeffding_histogram;
typedef struct {
    size_t count, since_split, histogram_count;
    double mean_error, model_error, bias;
    double *stats;             /* weight per class, or weight, sum, sum of squares */
    double *weights;           /* linear model of a regression leaf */
    gf_hoeffding_histogram *histograms;
} gf_hoeffding_leaf;
#define GF_HOEFFDING_SPLIT SIZE_MAX
typedef struct {
    size_t left, right, feature, depth;
    size_t leaf;               /* index into leaves, or GF_HOEFFDING_SPLIT */
    double threshold;
} gf_hoeffding_node;
/* Memory of a tree or forest. The requirement functions fill in the counts;
 * the caller provides distinct arrays of at least these sizes, which must stay
 * alive and unmoved as long as the tree or forest. */
typedef struct {
    gf_hoeffding_node *nodes; size_t node_count;
    gf_hoeffding_leaf *leaves; size_t leaf_count;
    gf_hoeffding_histogram *histograms; size_t histogram_count;
    double *doubles; size_t double_count;
    size_t *indices; size_t index_count;
} gf_hoeffding_storage;
/* Read-only for callers. Do not copy a tree: it points into its storage. */
typedef struct {
    gf_hoeffding_config config;
    gf_hoeffding_node *nodes; size_t node_count;
    gf_hoeffding_leaf *leaves; size_t leaf_count, spare_leaf;
    gf_hoeffding_moments *inputs, target;
    double *edges; size_t *edge_counts, *discrete; int has_edges;
    double *buffer; size_t buffer_count;
    uint64_t samples;
    gf_random random;
    double *work; size_t *order;
} gf_hoeffding_tree;
/* Fills in the defaults and checks the values. */
gf_status gf_hoeffding_config_defaults(gf_hoeffding_config *config);
gf_status gf_hoeffding_tree_requirements(const gf_hoeffding_config *config, gf_hoeffding_storage *counts);
gf_status gf_hoeffding_tree_init(gf_hoeffding_tree *tree, const gf_hoeffding_config *config,
                                 const gf_hoeffding_storage *storage);
/* Learns a sample as if it came weight times. class_index is used for
 * classification, target for regression. Invalid input changes nothing. */
gf_status gf_hoeffding_tree_learn(gf_hoeffding_tree *tree, const double *input, size_t input_count,
                                  size_t class_index, double target, double weight);
/* Writes the class probabilities, or one value. Does not change the tree. */
gf_status gf_hoeffding_tree_predict(const gf_hoeffding_tree *tree, const double *input,
                                    size_t input_count, double *output, size_t output_count);
size_t gf_hoeffding_tree_leaves(const gf_hoeffding_tree *tree);
size_t gf_hoeffding_tree_depth(const gf_hoeffding_tree *tree);
/* Copies the state into a tree with storage of its own for the same
 * configuration; both learn on independently. */
gf_status gf_hoeffding_tree_copy(gf_hoeffding_tree *destination, const gf_hoeffding_tree *source);

/* Adaptive random forest: trees that see the stream with Poisson weights and
 * choose splits from random features per leaf. A rising error starts a
 * background tree, which replaces its tree once the rise is confirmed and it
 * made fewer errors over at least grace samples. */
typedef struct {
    gf_hoeffding_config tree;  /* split_features 0 selects the rounded-up root */
    size_t trees;              /* 1 to 1000 (10) */
    double lambda;             /* mean Poisson weight, at most 100 (6) */
    double warning, drift;     /* confidences (0.01, 0.001); negative drift: off */
    uint64_t clock;            /* values between two drift checks (1) */
    uint64_t seed;
} gf_hoeffding_forest_config;
typedef struct {
    gf_hoeffding_tree tree, background;
    gf_adwin warning, drift;
    double error, background_error, tree_error;
    uint64_t seen, background_seen;
    int has_background, pending;
} gf_hoeffding_member;
typedef struct {
    gf_hoeffding_forest_config config;
    gf_hoeffding_member *members; size_t count;
    uint64_t samples, replaced;
    gf_random random;
    double *work;
} gf_hoeffding_forest;
gf_status gf_hoeffding_forest_defaults(gf_hoeffding_forest_config *config);
/* members receives the number of gf_hoeffding_member entries. */
gf_status gf_hoeffding_forest_requirements(const gf_hoeffding_forest_config *config,
                                           size_t *members, gf_hoeffding_storage *counts);
gf_status gf_hoeffding_forest_init(gf_hoeffding_forest *forest, const gf_hoeffding_forest_config *config,
                                   gf_hoeffding_member *members, size_t member_count,
                                   const gf_hoeffding_storage *storage);
/* Test then train: output receives the prediction before learning and may be
 * NULL with a count of 0, as may replaced, the number of trees replaced. */
gf_status gf_hoeffding_forest_learn(gf_hoeffding_forest *forest, const double *input, size_t input_count,
                                    size_t class_index, double target, double weight,
                                    double *output, size_t output_count, size_t *replaced);
/* scratch needs one value per class, or one for regression. */
gf_status gf_hoeffding_forest_predict(const gf_hoeffding_forest *forest, const double *input,
                                      size_t input_count, double *output, size_t output_count,
                                      double *scratch, size_t scratch_count);
size_t gf_hoeffding_forest_leaves(const gf_hoeffding_forest *forest);
gf_status gf_hoeffding_forest_copy(gf_hoeffding_forest *destination, const gf_hoeffding_forest *source);
#ifdef __cplusplus
}
#endif
#endif
