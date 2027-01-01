/* SPDX-License-Identifier: Apache-2.0 */
/* Shared by automatic model choice for numbers and for raw records. */
#ifndef GOFAST_AUTO_INTERNAL_H
#define GOFAST_AUTO_INTERNAL_H
#include "gofast/auto_fit.h"
#include "gofast/evaluation.h"
/* Memory from both ends of one block: models grow from the low end, the state
 * of a search lies at the high end. */
typedef struct { unsigned char *base; size_t low, high; } arena;
typedef union { double d; size_t s; void *p; uint64_t u; } unit;
static inline size_t rounded(size_t bytes) { return (bytes+sizeof(unit)-1)/sizeof(unit)*sizeof(unit); }
static inline void *take(arena *a, size_t count, size_t size, int top) {
    size_t bytes;
    if (count > (SIZE_MAX-sizeof(unit))/size) return NULL;
    bytes = rounded(count*size); if (bytes > a->high-a->low) return NULL;
    if (top) { a->high -= bytes; return a->base+a->high; }
    a->low += bytes; return a->base+a->low-bytes;
}
#define NEW(pointer, count) do { (pointer) = take(a, (count), sizeof *(pointer), 0); if (!(pointer)) return GF_BUFFER_TOO_SMALL; } while (0)
#define TOP(pointer, count) do { (pointer) = take(a, (count), sizeof *(pointer), 1); if (!(pointer)) return GF_BUFFER_TOO_SMALL; } while (0)
#define TRY(call) do { status = (call); if (status != GF_OK) return status; } while (0)
/* A score over some rows; items has n entries for the area under the curve. */
double gf_auto_score_rows(const double *targets, size_t classes, const double *predictions, const size_t *rows, size_t n, gf_auto_score score, gf_score_item *items);
/* An upper bound of the memory of a search; outputs is 1 for values. */
gf_status gf_auto_memory_bound(size_t rows, size_t width, size_t outputs, int categorical, int timed, const gf_auto_config *config, size_t *bytes);
gf_status gf_auto_settings_bound(size_t rows, size_t width, size_t classes, const gf_auto_config *config, size_t *bytes);
/* Folds that are trained at the same time. */
size_t gf_auto_workers(const gf_auto_config *config);
/* The memory of a forest at the low end of an arena, and its size. */
gf_status gf_auto_forest_bytes(const gf_hoeffding_forest_config *config, size_t *bytes);
gf_status gf_auto_forest_new(arena *a, const gf_hoeffding_forest_config *config, gf_hoeffding_forest **forest);
/* As gf_auto_memory_bound, for a configuration with a forest. */
gf_status gf_auto_forest_bound(size_t rows, size_t width, size_t classes, const gf_hoeffding_forest_config *config, size_t *bytes);
/* One walk over the parts of a model serves three purposes: counting the bytes
 * and writing them, and reading them back into the caller's memory. Without
 * memory, reading only checks the file and counts the memory. */
typedef struct {
    int reading;
    const unsigned char *in; unsigned char *out; size_t size, at;
    unsigned char *memory; size_t capacity, used;
    gf_status status;
} gf_archive;
void gf_archive_u32(gf_archive *a, uint32_t *value);
void gf_archive_u64(gf_archive *a, uint64_t *value);
void gf_archive_size(gf_archive *a, size_t *value, size_t limit); /* fails above limit */
void gf_archive_int(gf_archive *a, int *value, int limit);        /* 0 to limit */
void gf_archive_double(gf_archive *a, double *value);
/* Arrays: reading allocates count elements and stores the pointer. */
void gf_archive_doubles(gf_archive *a, const double **values, size_t count, int missing); /* missing allows NaN */
void gf_archive_sizes(gf_archive *a, const size_t **values, size_t count, size_t limit);
void gf_archive_bytes(gf_archive *a, const unsigned char **values, size_t count);
/* count*element bytes of the caller's memory while reading, else NULL. */
void *gf_archive_take(gf_archive *a, size_t count, size_t element);
/* Fails if the rest of a file cannot hold count elements. */
int gf_archive_fits(gf_archive *a, size_t count, size_t least_bytes);
void gf_archive_fail(gf_archive *a, gf_status status);
/* The layers and weights of a network, whose number of outputs is returned;
 * largest receives its scratch. outputs 0 stands for one value, or three with
 * an interval. */
size_t gf_archive_network(gf_archive *a, gf_dense_network *network, size_t width, size_t outputs, size_t *largest);
void gf_archive_trees(gf_archive *a, gf_gbdt *model, size_t width, size_t classes);
void gf_archive_calibration(gf_archive *a, gf_calibration *calibration, size_t classes);
void gf_archive_tree(gf_archive *a, gf_hoeffding_tree **tree, size_t features, size_t classes);
void gf_archive_random(gf_archive *a, gf_random *random);
void gf_archive_adwin(gf_archive *a, gf_adwin *detector); /* configuration set before */
/* The complete state of a forest, see gf_auto_model_walk. */
void gf_auto_forest_walk(gf_archive *a, gf_hoeffding_forest **forest, size_t features, size_t classes);
size_t gf_auto_member_scratch(const gf_auto_member *member);
void gf_auto_model_walk(gf_archive *a, gf_auto_model *model);
/* 8 bytes magic, the content, and 4 bytes CRC-32 of both. */
gf_status gf_archive_begin(gf_archive *a, const char magic[8]);
gf_status gf_archive_end(gf_archive *a, size_t *bytes);
#endif
