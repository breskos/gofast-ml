/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_GBDT_H
#define GOFAST_GBDT_H
#include "gofast/gofast.h"
#include "gofast/parallel.h"
#ifdef __cplusplus
extern "C" {
#endif
#define GF_TREE_LEAF UINT32_MAX
typedef struct {
    uint32_t feature, left, right;
    unsigned char missing_left, categorical; /* 0 or 1 */
    double threshold, value;                 /* prediction reads up to here */
    double gain, cover;
    uint32_t category_offset, category_count;
} gf_tree_node;
typedef struct {
    const gf_tree_node *nodes;
    size_t node_count;
    const int32_t *categories;
    size_t category_count;
} gf_tree;
typedef enum { GF_GBDT_SQUARED_ERROR, GF_GBDT_QUANTILE } gf_gbdt_loss;
typedef struct {
    size_t inputs, outputs, classes;
    const double *base;
    const gf_tree *trees;
    size_t tree_count;
    gf_gbdt_loss loss;
    double quantile_alpha;
    double best_loss; /* validation loss, or zero without validation */
} gf_gbdt;
typedef struct { size_t node; unsigned char stage; } gf_tree_frame;
/* Trees use local zero-based child indices and GF_TREE_LEAF for a leaf.
 * Categories are sorted signed codes; NaN follows missing_left. Binary
 * classifiers have classes=2 and outputs=1; multiclass uses one output per
 * class, regression uses classes=0 and outputs=1. Trees are interleaved by
 * output and their leaf values include the learning rate. Model storage is
 * borrowed. Validation checks all nodes for cycles, including unreachable
 * nodes. colors and stack have at least the largest tree's node_count entries
 * and must not alias each other or the model. The model must stay unchanged
 * after successful validation. */
gf_status gf_gbdt_validate(const gf_gbdt *model, unsigned char *colors,
                            gf_tree_frame *stack, size_t workspace_count);
/* Model must have passed validation. Model, input and output cannot overlap. */
gf_status gf_gbdt_scores(const gf_gbdt *model, const double *input, size_t input_count,
                          double *output, size_t output_count);
gf_status gf_gbdt_probabilities(const gf_gbdt *model, const double *input, size_t input_count,
                                 double *output, size_t output_count);
typedef struct { size_t feature; double gain, share; } gf_gbdt_feature_gain;
/* Sum split gains by feature, sorted in decreasing gain. Gains supplied by a
 * manually constructed tree may be zero; cover is not needed for prediction. */
gf_status gf_gbdt_importance(const gf_gbdt *model, gf_gbdt_feature_gain *output, size_t output_count);
/* TreeSHAP workspace, explicitly caller-owned so inference does not recurse
 * on the C stack. A feature value SIZE_MAX represents the root sentinel. */
typedef struct { size_t feature; double zero, one, weight; } gf_gbdt_shap_path;
typedef struct {
    size_t node, depth, feature, hot, cold;
    double zero, one, probability, incoming_zero, incoming_one;
    unsigned stage;
} gf_gbdt_shap_frame;
/* Query storage for the chosen maximum number of edges from root to leaf.
 * Path storage is triangular in depth; frames is linear. */
gf_status gf_gbdt_shap_workspace(size_t depth_limit, size_t *path_elements, size_t *frames);
/* Determine the maximum depth and exact TreeSHAP workspace for one output.
 * colors and stack need at least the largest tree's node_count entries.
 * The validated model must contain strict rooted trees with no shared or
 * unreachable nodes. Output values change only on success. */
gf_status gf_gbdt_shap_model_workspace(const gf_gbdt *model, size_t output_index,
                                         unsigned char *colors, gf_tree_frame *stack, size_t workspace_count,
                                         size_t *depth_limit, size_t *path_elements, size_t *frames);
/* Explain one raw model output using path-dependent TreeSHAP. base plus the
 * contributions equals the score for models with consistent positive cover.
 * The model must already have passed gf_gbdt_validate and have positive cover
 * on every reachable node. depth_limit must cover every traversed tree depth.
 * NaNs follow the model's missing-value branches. All output and workspaces
 * are caller-owned and distinct; contributions may change on error, but base
 * changes only on success. */
gf_status gf_gbdt_contributions(const gf_gbdt *model, const double *input, size_t input_count,
                                  size_t output_index, double *base, double *contributions,
                                  size_t contribution_count, size_t depth_limit,
                                  gf_gbdt_shap_path *paths, size_t path_capacity,
                                  gf_gbdt_shap_frame *frames, size_t frame_capacity);
/* Recompute one writable tree's cover from background data. The tree must
 * have a strict rooted structure (every node reachable exactly once), and
 * nodes/category values must otherwise have been validated. weights may be
 * NULL or have rows nonnegative finite entries, with positive total. Unseen
 * leaves get 1e-9 times total weight. cover_scratch, colors and stack need
 * node_count entries each and must not overlap any data. Node covers are
 * changed only on success. NaNs follow the configured missing branch. */
gf_status gf_gbdt_tree_set_cover(gf_tree_node *nodes, size_t node_count,
                                  const int32_t *categories, size_t category_count,
                                  size_t features, const double *data, size_t rows, const double *weights,
                                  double *cover_scratch, unsigned char *colors, gf_tree_frame *stack,
                                  size_t workspace_count);
/* Copy an ensemble and recalculate covers from background data. The copy
 * borrows the original base and category arrays, while tree/node descriptors
 * are caller-owned. Query the required storage first; cover_scratch, colors
 * and stack each need workspace_nodes entries. Source and destination storage
 * must be distinct. Output arrays can change on error; model changes only on
 * success. The source must have strict rooted trees and be validated. */
gf_status gf_gbdt_cover_workspace(const gf_gbdt *model, size_t *trees,
                                    size_t *total_nodes, size_t *workspace_nodes);
gf_status gf_gbdt_copy_with_cover(const gf_gbdt *source, gf_gbdt *model,
                                   const double *data, size_t rows, const double *weights,
                                   gf_tree *trees, size_t tree_capacity,
                                   gf_tree_node *nodes, size_t node_capacity,
                                   double *cover_scratch, unsigned char *colors, gf_tree_frame *stack,
                                   size_t workspace_count);
typedef struct {
    const double *data, *targets, *weights;
    size_t rows, patience; /* zero patience selects 20 */
    double *scores; size_t score_capacity; /* rows * model outputs */
} gf_gbdt_validation;
typedef struct {
    const double *edges; /* feature-major, edge_stride slots per feature */
    const size_t *counts; /* one count per feature */
    const unsigned char *has_missing; /* optional; one flag per feature */
    const uint8_t *binned; /* optional feature-major cached bins */
    size_t binned_rows, binned_count;
    size_t features, edge_stride;
} gf_gbdt_bin_map;
/* Fit global quantile bin edges from evenly sampled rows.
 * At most 50,000 rows are sampled. edges needs features*(bins-1) doubles,
 * counts needs features entries, scratch needs sample_capacity doubles.
 * Optional has_missing has features entries and speeds up missing routing.
 * Categorical flags may be NULL; their features receive zero edges. NaNs are
 * missing, infinities fail. The map, categorical flags and optional missing
 * flags must match the same training data used by the trainer. The output borrows the
 * arrays; all inputs and workspaces must be distinct. Arrays may change on
 * failure. */
gf_status gf_gbdt_quantile_sample_capacity(size_t rows, size_t *sample_capacity);
gf_status gf_gbdt_quantile_bins_fit(gf_gbdt_bin_map *map, const double *data, size_t rows,
                                      size_t features, size_t bins, const unsigned char *categorical,
                                      double *edges, size_t edge_capacity,
                                      size_t *counts, size_t count_capacity,
                                      unsigned char *has_missing, size_t missing_capacity,
                                      double *scratch, size_t scratch_capacity);
/* Precompute one byte per sample/feature in feature-major order. Missing
 * values use 255; therefore numeric features with missing values must have at
 * most 254 edges. categorical may be NULL or one flag per feature. The result
 * copies map and borrows output; all storage is caller-owned and distinct.
 * Supply the returned map to training on these exact data and rows. */
gf_status gf_gbdt_bin_map_encode(const gf_gbdt_bin_map *map, const double *data, size_t rows,
                                  size_t features, const unsigned char *categorical,
                                  uint8_t *output, size_t capacity, gf_gbdt_bin_map *with_bins);
typedef struct {
    size_t rounds, max_depth, min_leaf, bins;
    double learning_rate, l2, min_hessian, min_gain;
    double subsample, column_sample; /* zero selects 1 */
    uint64_t seed;
    const int8_t *monotone; /* -1, 0 or 1 per feature; NULL disables */
    size_t monotone_count;
    const unsigned char *categorical; /* one 0/1 flag per feature, or NULL */
    size_t categorical_count;
    int32_t *category_storage; /* output category codes, caller-owned */
    size_t category_capacity;
    gf_gbdt_loss loss;
    double quantile_alpha; /* zero selects .5 for quantile loss */
    const gf_gbdt_validation *validation;
    const gf_gbdt_bin_map *bin_map; /* NULL keeps equal-width bins */
    /* Optional: gf_gbdt_histogram_workspace doubles make training several
     * times faster, by computing one of two children from its parent. Needs a
     * bin_map with binned and has_missing. Results differ in rounding only. */
    double *histograms; size_t histogram_count;
    /* Optional, with histograms: features and rows are shared out among the
     * threads of the caller. The trees are the same for every number of them. */
    const gf_parallel *parallel;
} gf_gbdt_train_config;
typedef struct { size_t node, begin, end, depth, histogram; double lower_bound, upper_bound; } gf_gbdt_train_frame;
/* Histogram training for squared-error or
 * quantile
 * regression (classes=0) or classification (classes>=2). Classification
 * targets are integer class indices. Multiclass training needs one tree per
 * class per round and one base value per class.
 * Numeric and categorical features, row/column sampling, learned NaN routing
 * and monotonic constraints for one-output models are supported, along with
 * validation early stopping. By default bins are equal-width; supply a fitted
 * bin_map for global quantile bins. Use a bin_map from
 * gf_gbdt_quantile_bins_fit for the best quality. Zero config fields select defaults
 * (200 rounds, depth 6, 20 min leaf, 256 bins, rate .1, l2 1, min hessian
 * 1e-3). Targets have rows entries. Sample
 * weights may be NULL; zero is interpreted as one. Model and all storage are
 * borrowed and must be distinct. Categorical codes are integers 0..254 or NaN;
 * use gf_gbdt_train_workspace_categorical for categorical input and supply
 * category_storage with enough codes. A constrained feature cannot be
 * categorical. For column_sample<1 use an extended workspace query below.
 * Sampling is reproducible for a seed.
 * Validation score storage is scratch and may contain scores for rounds after
 * the best one; the returned model retains only the best round's trees.
 * Model metadata changes only on success,
 * but model storage and workspaces may change on failure. */
gf_status gf_gbdt_train_workspace(size_t rows, size_t bins, size_t max_depth, size_t classes,
                                   size_t *doubles, size_t *indices, size_t *frames);
gf_status gf_gbdt_train_workspace_ex(size_t rows, size_t features, size_t bins, size_t max_depth,
                                      size_t classes, size_t *doubles, size_t *indices, size_t *frames);
gf_status gf_gbdt_train_workspace_categorical(size_t rows, size_t features, size_t max_depth,
                                               size_t classes, size_t *doubles, size_t *indices, size_t *frames);
gf_status gf_gbdt_histogram_workspace(size_t rows, size_t features, size_t max_depth, size_t *doubles);
gf_status gf_gbdt_train(gf_gbdt *model, const double *data, const double *targets,
                         const double *sample_weights, size_t rows, size_t features,
                         size_t classes, const gf_gbdt_train_config *config,
                         double *base, gf_tree *trees, size_t tree_capacity,
                         gf_tree_node *nodes, size_t node_capacity,
                         double *scratch, size_t scratch_count,
                         size_t *indices, size_t index_count,
                         gf_gbdt_train_frame *frames, size_t frame_count);
#ifdef __cplusplus
}
#endif
#endif
