/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_PERSIST_H
#define GOFAST_PERSIST_H
#include "gofast/anomaly.h"
#include "gofast/hoeffding.h"
#include "gofast/scaler.h"
#include "gofast/nn.h"
#include "gofast/cluster.h"
#include "gofast/pca.h"
#include "gofast/linear.h"
#include "gofast/gbdt.h"
#include "gofast/batch_network.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Read/write versioned JSON scaler envelope (versions 2 and 3
 * for reading, version 2 for writing). Arrays are caller-owned, distinct and
 * have at least capacity entries. On read failure arrays may be modified;
 * method and dimensions change only on success. Unknown JSON fields are
 * skipped up to 32 levels; known field names are case-sensitive and duplicate
 * known fields are rejected. Numeric
 * conversion requires the C numeric locale and C library strtod/snprintf. */
gf_status gf_scaler_json_read(const char *json, size_t length, gf_scale_method *method,
                              double *offsets, double *factors, size_t capacity, size_t *dimensions);
/* Output is a JSON byte span ending in newline, without a NUL terminator.
 * size reports the necessary capacity; write changes written only on success. */
gf_status gf_scaler_json_size(gf_scale_method method, const double *offsets, const double *factors,
                              size_t dimensions, size_t *size);
gf_status gf_scaler_json_write(gf_scale_method method, const double *offsets, const double *factors,
                               size_t dimensions, char *output, size_t capacity, size_t *written);
typedef struct {
    gf_dense_layer *layers; size_t layer_capacity;
    double *parameters; size_t parameter_capacity;
    gf_label *labels; size_t label_capacity;
    char *label_bytes; size_t label_byte_capacity;
} gf_network_json_storage;
/* Read a JSON network envelope (versions 1..3) into borrowed
 * caller-owned storage. Nonzero per-layer dropout and batch normalization are
 * not represented by gf_dense_network and are rejected. Label bytes are UTF-8
 * spans, not NUL-terminated. Storage must be distinct and may be modified on
 * failure; network and label_count change only on success. The same JSON
 * nesting, field-name, duplicate-field and numeric-locale rules described
 * above for scaler envelopes apply here. */
gf_status gf_network_json_read(const char *json, size_t length, gf_network_json_storage *storage,
                               gf_dense_network *network, size_t *label_count);
/* Inference-only variant accepts per-layer dropout and batch normalization.
 * Dropout is discarded; batch normalization is folded into affine weights and
 * biases, so later training does not reproduce the original model. Storage
 * needs extra parameter capacity for the four batch-normalization arrays. */
gf_status gf_network_json_read_inference(const char *json, size_t length, gf_network_json_storage *storage,
                                         gf_dense_network *network, size_t *label_count);
/* Training-capable batch-normalized reader. The batch layer and state arrays
 * each need at least storage->layer_capacity entries. Layer normalization is
 * not supported in this path. Batch arrays are borrowed from parameter storage;
 * optimizer and random state are not stored in network JSON. */
gf_status gf_batch_network_json_read(const char *json, size_t length, gf_network_json_storage *storage,
                                      gf_batch_layer *batch_layers, gf_batchnorm *batch_states,
                                      size_t batch_capacity, uint64_t random_seed,
                                      gf_dense_network *network, gf_batch_network *batch_network,
                                      size_t *label_count);
gf_status gf_batch_network_json_size(const gf_batch_network *network, const gf_label *labels,
                                      size_t label_count, size_t *size);
gf_status gf_batch_network_json_write(const gf_batch_network *network, const gf_label *labels,
                                       size_t label_count, char *output, size_t capacity, size_t *written);
/* Native gofast-ml optimizer checkpoint, version 1. Store the network and batch-network RNG state
 * separately. On read, first and second are distinct caller-owned arrays with
 * capacity doubles; SGD needs neither, momentum needs first, Adam needs both.
 * Arrays may change on failure; optimizer changes only on success. The saved
 * flattened parameter order and count must match the network used to resume.
 * Output is a JSON byte span ending in newline, without a NUL terminator.
 * Input/output and optimizer arrays must not overlap. */
gf_status gf_optimizer_json_read(const char *json, size_t length, gf_optimizer *optimizer,
                                 double *first, double *second, size_t capacity);
gf_status gf_optimizer_json_size(const gf_optimizer *optimizer, size_t *size);
gf_status gf_optimizer_json_write(const gf_optimizer *optimizer, char *output,
                                   size_t capacity, size_t *written);
/* Write a version-2 network envelope. Labels must be valid UTF-8 byte spans.
 * Output buffers must not overlap any model or label storage. Per-layer
 * dropout and batch-normalization are not represented by this network type. */
gf_status gf_network_json_size(const gf_dense_network *network, const gf_label *labels,
                               size_t label_count, size_t *size);
gf_status gf_network_json_write(const gf_dense_network *network, const gf_label *labels,
                                size_t label_count, char *output, size_t capacity, size_t *written);
/* Version-2/3 k-means envelopes. Centroids are read row-major;
 * cluster and feature counts, and report change only on success. Storage may
 * be overwritten on errors. JSON conventions match the scaler functions. */
gf_status gf_kmeans_json_read(const char *json, size_t length, double *centroids, size_t capacity,
                               size_t *clusters, size_t *features, gf_kmeans_report *report);
gf_status gf_kmeans_json_size(const double *centroids, size_t clusters, size_t features,
                               const gf_kmeans_report *report, size_t *size);
gf_status gf_kmeans_json_write(const double *centroids, size_t clusters, size_t features,
                                const gf_kmeans_report *report, char *output, size_t capacity, size_t *written);
/* Version-2/3 PCA JSON using caller-owned distinct storage. Arrays have at
 * least feature_capacity means and scales, direction_capacity direction
 * values and variance_capacity variances. Missing scale becomes all ones.
 * Output model changes only on success; arrays may change on failure. */
gf_status gf_pca_json_read(const char *json, size_t length, gf_pca *model,
                            double *mean, double *scale, size_t feature_capacity,
                            double *directions, size_t direction_capacity,
                            double *variance, size_t variance_capacity);
gf_status gf_pca_json_size(const gf_pca *model, size_t *size);
gf_status gf_pca_json_write(const gf_pca *model, char *output, size_t capacity, size_t *written);
/* Version-2/3 linear-regression JSON. Optional feature names are ignored on
 * read and omitted on write. Arrays are borrowed; metadata changes only after
 * a successful read. */
gf_status gf_linear_json_read(const char *json, size_t length, double *weights, size_t capacity,
                               size_t *features, double *bias);
gf_status gf_linear_json_size(const double *weights, size_t features, double bias, size_t *size);
gf_status gf_linear_json_write(const double *weights, size_t features, double bias,
                                char *output, size_t capacity, size_t *written);
typedef struct {
    double *weights; size_t weight_capacity;
    double *biases; size_t bias_capacity;
    gf_label *labels; size_t label_capacity;
    char *label_bytes; size_t label_byte_capacity;
} gf_logistic_json_storage;
/* Version-2/3 logistic-regression JSON. Labels are UTF-8 byte spans; optional
 * feature names are ignored. The format does not store the loss; report.loss
 * is set to zero on read. Storage may be overwritten on errors. */
gf_status gf_logistic_json_read(const char *json, size_t length, gf_logistic_json_storage *storage,
                                 size_t *classes, size_t *features, gf_logistic_report *report);
gf_status gf_logistic_json_size(const double *weights, const double *biases, const gf_label *labels,
                                 size_t classes, size_t features, const gf_logistic_report *report, size_t *size);
gf_status gf_logistic_json_write(const double *weights, const double *biases, const gf_label *labels,
                                  size_t classes, size_t features, const gf_logistic_report *report,
                                  char *output, size_t capacity, size_t *written);
typedef struct {
    gf_tree *trees; size_t tree_capacity;
    gf_tree_node *nodes; size_t node_capacity;
    int32_t *categories; size_t category_capacity;
    double *base; size_t base_capacity;
    gf_label *labels; size_t label_capacity;
    char *label_bytes; size_t label_byte_capacity;
} gf_gbdt_json_storage;
/* Read version-2/3 GBDT JSON into distinct caller-owned arrays.
 * Feature names, training configuration and aggregate gain are not retained;
 * node gain/cover, missing directions and categorical splits are retained.
 * Tree child indices must be nonnegative even on leaves. Storage may change
 * on failure; model and label_count change only on success. */
gf_status gf_gbdt_json_read(const char *json, size_t length, gf_gbdt_json_storage *storage,
                             gf_gbdt *model, size_t *label_count);
/* Write a version-2 GBDT envelope. labels has model->classes
 * UTF-8 spans for classification and is NULL with count 0 for regression.
 * Trees must use the strict tree layout: each non-root node has one parent,
 * children follow their parent, and categorical codes lie in [0,254]. Other
 * feature names and training configuration are not included. */
gf_status gf_gbdt_json_size(const gf_gbdt *model, const gf_label *labels, size_t label_count, size_t *size);
gf_status gf_gbdt_json_write(const gf_gbdt *model, const gf_label *labels, size_t label_count,
                              char *output, size_t capacity, size_t *written);
/* Adaptive random forests (kind "forest"), with
 * the state of detectors, background trees and random numbers: a forest read
 * back learns on exactly as the saved one. labels has one entry per class.
 * To read, get the configuration, size the storage with
 * gf_hoeffding_forest_requirements, then read. The forest changes only on
 * success; storage may be overwritten on failure. */
gf_status gf_hoeffding_forest_json_size(const gf_hoeffding_forest *forest, const gf_label *labels,
                                        size_t label_count, size_t *size);
gf_status gf_hoeffding_forest_json_write(const gf_hoeffding_forest *forest, const gf_label *labels,
                                         size_t label_count, char *output, size_t capacity, size_t *written);
gf_status gf_hoeffding_forest_json_config(const char *json, size_t length,
                                          gf_hoeffding_forest_config *config, size_t *label_count);
gf_status gf_hoeffding_forest_json_read(const char *json, size_t length, gf_hoeffding_forest *forest,
                                        gf_hoeffding_member *members, size_t member_count,
                                        const gf_hoeffding_storage *storage,
                                        gf_label *labels, size_t label_capacity, char *text, size_t text_capacity);
/* Half-space tree detectors (kind "anomaly").
 * Size the storage of a reader with gf_hst_workspace from the configuration. */
gf_status gf_hst_json_size(const gf_hst *detector, size_t *size);
gf_status gf_hst_json_write(const gf_hst *detector, char *output, size_t capacity, size_t *written);
gf_status gf_hst_json_config(const char *json, size_t length, gf_hst_config *config, size_t *dimensions);
gf_status gf_hst_json_read(const char *json, size_t length, gf_hst *detector,
                           double *storage, size_t storage_count, uint32_t *dimension_storage,
                           size_t dimension_count, uint32_t *mass_storage, size_t mass_count);
#ifdef __cplusplus
}
#endif
#endif
