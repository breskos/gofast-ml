/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_DRIFT_H
#define GOFAST_DRIFT_H
#include "gofast/gofast.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    double delta, threshold, alpha;
    uint64_t min_samples, count;
    double mean, sum, min;
} gf_page_hinkley;
/* Initialize to the gopher-learn defaults. Configuration fields can then be
 * changed before the first sample; invalid configurations are rejected. */
gf_status gf_page_hinkley_init(gf_page_hinkley *detector);
gf_status gf_page_hinkley_reset(gf_page_hinkley *detector);
gf_status gf_page_hinkley_add(gf_page_hinkley *detector, double value, int *drift);

/* Fixed-capacity ADWIN summary; no allocation. A detector occupies about
 * 14 KiB. Values must be finite; ADWIN's statistical guarantees assume
 * values in [0,1]. Configuration and internal fields must not be changed
 * after initialization; call init again to change configuration. */
#define GF_ADWIN_LEVELS 64
#define GF_ADWIN_MAX_BUCKETS 8
typedef struct { uint64_t count; double total, variance; } gf_adwin_bucket;
typedef struct {
    double delta, total, variance, change;
    uint64_t width, ticks, clock, min_window;
    size_t max_buckets, level_count;
    unsigned char lengths[GF_ADWIN_LEVELS];
    gf_adwin_bucket buckets[GF_ADWIN_LEVELS][GF_ADWIN_MAX_BUCKETS+1];
} gf_adwin;
/* delta must be in (0,1); min_window and clock positive; max_buckets 2..8.
 * gopher-learn's defaults are .002, 5, 5, 1 respectively. */
gf_status gf_adwin_init(gf_adwin *detector, double delta, uint64_t min_window,
                        size_t max_buckets, uint64_t clock);
gf_status gf_adwin_reset(gf_adwin *detector);
gf_status gf_adwin_add(gf_adwin *detector, double value, int *drift);
double gf_adwin_mean(const gf_adwin *detector);
#ifdef __cplusplus
}
#endif
#endif
