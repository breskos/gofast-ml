/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_ANOMALY_H
#define GOFAST_ANOMALY_H
#include "gofast/gofast.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    size_t trees, depth, window;
    double share;
    uint64_t seed;
} gf_hst_config;
typedef struct {
    gf_hst_config config;
    size_t dimensions, internal, nodes, current_count, current_window;
    uint64_t seen, builds;
    int ready;
    double *low, *high, *work_low, *work_high, *splits, *scores, *windows[2];
    uint32_t *dimensions_by_node, *mass;
} gf_hst;
/* Fixed-memory half-space trees. Zero config fields select the defaults;
 * equal seeds and records give equal trees and scores. Buffers must remain
 * distinct and alive, and detector fields must not be modified by callers.
 * No allocation or internal locking. score returns GF_END until one full
 * window has been learned. Learning failures can leave state modified. */
gf_status gf_hst_workspace(size_t dimensions, const gf_hst_config *config,
                            size_t *doubles, size_t *dimension_indices, size_t *masses);
gf_status gf_hst_init(gf_hst *detector, size_t dimensions, const gf_hst_config *config,
                       double *storage, size_t storage_count,
                       uint32_t *dimension_storage, size_t dimension_count,
                       uint32_t *mass_storage, size_t mass_count);
gf_status gf_hst_learn(gf_hst *detector, const double *input, size_t input_count);
gf_status gf_hst_score(const gf_hst *detector, const double *input, size_t input_count,
                        double *score);
/* For readers of saved detectors: draws the trees again for the range in low
 * and high and the number of builds, with the reference window in windows[0]. */
gf_status gf_hst_restore(gf_hst *detector, uint64_t builds);
gf_status gf_hst_threshold(const gf_hst *detector, double *threshold);
#ifdef __cplusplus
}
#endif
#endif
