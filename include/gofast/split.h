/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_SPLIT_H
#define GOFAST_SPLIT_H
#include "gofast/gofast.h"
#include "gofast/random.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Both functions assign each row a partition number and allocate nothing.
 * classes contains IDs in [0,class_count). Output and row_scratch each hold
 * rows size_t values; class_scratch holds 2*class_count values. All arrays
 * must be distinct. The seed starts the stream of gf_random_init; partitions
 * hold the same rows. On failure scratch
 * may change; output is not written until all class IDs have been validated. */
gf_status gf_stratified_kfold(const size_t *classes, size_t rows, size_t class_count,
                              size_t folds, uint64_t seed, size_t *output, size_t output_count,
                              size_t *row_scratch, size_t row_count,
                              size_t *class_scratch, size_t class_scratch_count);
/* Partition 0 receives approximately ratio of each class; for classes with
 * at least two rows each partition receives at least one row. */
gf_status gf_stratified_split(const size_t *classes, size_t rows, size_t class_count,
                              double ratio, uint64_t seed, size_t *output, size_t output_count,
                              size_t *row_scratch, size_t row_count,
                              size_t *class_scratch, size_t class_scratch_count);
/* The rows of the first part and then those of the second, each in random order
 * across the classes, with the stream of the caller, which goes on from there.
 * classes may be NULL for one group. order has rows entries, class_scratch
 * class_count+1, and first_count receives the size of the first part. */
gf_status gf_stratified_order(const size_t *classes, size_t rows, size_t class_count, double ratio, gf_random *random,
                              size_t *output, size_t *first_count, size_t *order, size_t row_count,
                              size_t *class_scratch, size_t class_scratch_count);
/* Seeded unstratified assignments; output and scratch each have rows entries
 * and must be distinct. Partition 0 receives the requested split ratio,
 * but neither partition of a split is empty. */
gf_status gf_random_kfold(size_t rows, size_t folds, uint64_t seed,
                           size_t *output, size_t output_count, size_t *scratch, size_t scratch_count);
gf_status gf_random_split(size_t rows, double ratio, uint64_t seed,
                           size_t *output, size_t output_count, size_t *scratch, size_t scratch_count);
/* Expanding time-ordered folds; returns half-open training [0,train_end) and
 * validation [validation_begin,validation_end), leaving gap rows unused. */
gf_status gf_time_fold(size_t rows, size_t folds, size_t gap, size_t fold,
                        size_t *train_end, size_t *validation_begin, size_t *validation_end);
/* Expanding temporal folds over the most recent selected_rows of a stable
 * time order. times contains rows finite timestamps; order is a permutation
 * of [0,rows) sorted by time, with ties in original order. Training uses rows
 * before the validation block whose time is strictly less than the first
 * validation time minus gap_seconds. Outputs are half-open ranges in order.
 * A large gap may leave an empty training range. No allocation. */
gf_status gf_time_fold_seconds(const double *times, const size_t *order, size_t rows,
                                 size_t selected_rows, size_t folds, double gap_seconds, size_t fold,
                                 size_t *train_begin, size_t *train_end,
                                 size_t *validation_begin, size_t *validation_end);
#ifdef __cplusplus
}
#endif
#endif
