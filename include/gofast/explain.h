/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_EXPLAIN_H
#define GOFAST_EXPLAIN_H
#include "gofast/gofast.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct { size_t feature; double mean, standard_deviation; } gf_importance;
/* Baseline uses feature=SIZE_MAX and order=NULL. Otherwise row i must use
 * feature's value from row order[i]. A metric callback scores that view. */
typedef gf_status (*gf_explain_score)(size_t feature, const size_t *order,
                                       size_t rows, void *user, double *score);
/* Caller owns all arrays: result has features entries, drops has
 * features*repeats doubles and order has rows entries. Drops are indexed by
 * original feature, while results are stably sorted by decreasing mean.
 * higher_is_better specifies the direction of the callback's metric. Repeats
 * zero means five; the standard deviation is the sample deviation. The seed
 * starts the stream of gf_random_init; shuffles equal those of gopher-learn. */
gf_status gf_permutation_importance(size_t features, size_t rows, size_t repeats,
                                     int higher_is_better, uint64_t seed,
                                     gf_explain_score score, void *user,
                                     gf_importance *result, size_t result_capacity,
                                     double *drops, size_t drop_capacity,
                                     size_t *order, size_t order_capacity);
#ifdef __cplusplus
}
#endif
#endif
