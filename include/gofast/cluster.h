/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_CLUSTER_H
#define GOFAST_CLUSTER_H
#include "gofast/gofast.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    size_t clusters, restarts, max_iterations;
    uint64_t seed;
} gf_kmeans_config;
typedef struct {
    double inertia;
    size_t iterations;
    int converged;
} gf_kmeans_report;
/* Row-major points and centroids. Scratch, point data, outputs and integer
 * workspaces must be distinct. The seed starts the stream of gf_random_init,
 * as rand.NewPCG(seed, seed^0x9e3779b97f4a7c15) does for gopher-learn.
 * restarts=0 and max_iterations=0 select 10
 * and 300 respectively. Outputs may be modified if fitting fails. */
gf_status gf_kmeans_workspace(size_t rows, size_t features, size_t clusters,
                               size_t *scratch_doubles, size_t *scratch_indices);
gf_status gf_kmeans_fit(const double *points, size_t rows, size_t features,
                         const gf_kmeans_config *config, double *centroids,
                         size_t centroid_count, size_t *labels, size_t label_count,
                         gf_kmeans_report *report, double *scratch, size_t scratch_count,
                         size_t *indices, size_t index_count);
gf_status gf_kmeans_predict(const double *centroids, size_t clusters, size_t features,
                             const double *point, size_t point_count,
                             size_t *label, double *squared_distance);
/* Exact O(rows^2 * features) mean silhouette. sizes and sums each have at
 * least clusters entries. Labels must be in [0, clusters). */
gf_status gf_silhouette(const double *points, size_t rows, size_t features,
                         const size_t *labels, size_t clusters, size_t *sizes,
                         double *sums, double *score);
#ifdef __cplusplus
}
#endif
#endif
