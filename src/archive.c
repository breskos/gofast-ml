/* SPDX-License-Identifier: Apache-2.0 */
#include "auto_internal.h"
#include <math.h>
#include <string.h>
void gf_archive_fail(gf_archive *a, gf_status status) { if (a->status == GF_OK) a->status = status; }
static void raw(gf_archive *a, unsigned char *bytes, size_t count) {
    if (a->status != GF_OK) return;
    if (a->reading) { if (count > a->size-a->at) { gf_archive_fail(a, GF_INVALID_FORMAT); return; } memcpy(bytes, a->in+a->at, count); }
    else { if (count > SIZE_MAX-a->at) { gf_archive_fail(a, GF_OVERFLOW); return; } if (a->out) { if (count > a->size-a->at) { gf_archive_fail(a, GF_BUFFER_TOO_SMALL); return; } memcpy(a->out+a->at, bytes, count); } }
    a->at += count;
}
static void number(gf_archive *a, uint64_t *value, size_t bytes) {
    unsigned char b[8] = {0}; size_t i; uint64_t v = 0;
    if (!a->reading) for (i = 0; i < bytes; ++i) b[i] = (unsigned char)(*value >> 8*i);
    raw(a, b, bytes); if (!a->reading) return;
    if (a->status == GF_OK) for (i = 0; i < bytes; ++i) v |= (uint64_t)b[i] << 8*i;
    *value = v;
}
void gf_archive_u64(gf_archive *a, uint64_t *value) { number(a, value, 8); }
void gf_archive_u32(gf_archive *a, uint32_t *value) { uint64_t v = a->reading ? 0 : *value; number(a, &v, 4); *value = (uint32_t)v; }
void gf_archive_size(gf_archive *a, size_t *value, size_t limit) {
    uint64_t v = a->reading ? 0 : (uint64_t)*value; number(a, &v, 8);
    if (v > limit) { gf_archive_fail(a, GF_INVALID_FORMAT); v = 0; }
    *value = (size_t)v;
}
void gf_archive_int(gf_archive *a, int *value, int limit) {
    uint64_t v = a->reading ? 0 : (uint64_t)*value; number(a, &v, 1);
    if (v > (uint64_t)limit) { gf_archive_fail(a, GF_INVALID_FORMAT); v = 0; }
    *value = (int)v;
}
static void value(gf_archive *a, double *v, int missing) {
    uint64_t u = 0; if (!a->reading) { if (missing ? isinf(*v) : !isfinite(*v)) gf_archive_fail(a, GF_INVALID_ARGUMENT); memcpy(&u, v, sizeof u); }
    number(a, &u, 8); if (!a->reading) return;
    memcpy(v, &u, sizeof u); if (missing ? isinf(*v) : !isfinite(*v)) { gf_archive_fail(a, GF_INVALID_FORMAT); *v = 0; }
}
void gf_archive_double(gf_archive *a, double *v) { value(a, v, 0); }
int gf_archive_fits(gf_archive *a, size_t count, size_t least) {
    if (a->status == GF_OK && a->reading && count > (a->size-a->at)/least) gf_archive_fail(a, GF_INVALID_FORMAT);
    return a->status == GF_OK;
}
void *gf_archive_take(gf_archive *a, size_t count, size_t element) {
    size_t bytes; void *result;
    if (a->status != GF_OK) return NULL;
    if (count > (SIZE_MAX/2-sizeof(unit))/element) { gf_archive_fail(a, GF_OVERFLOW); return NULL; }
    bytes = (count*element+sizeof(unit)-1)/sizeof(unit)*sizeof(unit);
    if (bytes > SIZE_MAX/2-a->used) { gf_archive_fail(a, GF_OVERFLOW); return NULL; }
    if (a->memory && bytes > a->capacity-a->used) { gf_archive_fail(a, GF_BUFFER_TOO_SMALL); return NULL; }
    result = a->memory ? a->memory+a->used : NULL; a->used += bytes; if (result) memset(result, 0, bytes);
    return result;
}
void gf_archive_doubles(gf_archive *a, const double **values, size_t count, int missing) {
    size_t i; double *to = NULL, v;
    if (a->reading) { *values = NULL; if (!gf_archive_fits(a, count, 8)) return; to = gf_archive_take(a, count, sizeof v); *values = to; }
    for (i = 0; i < count && a->status == GF_OK; ++i) { v = a->reading ? 0 : (*values)[i]; value(a, &v, missing); if (to) to[i] = v; }
}
void gf_archive_sizes(gf_archive *a, const size_t **values, size_t count, size_t limit) {
    size_t i, *to = NULL, v;
    if (a->reading) { *values = NULL; if (!gf_archive_fits(a, count, 8)) return; to = gf_archive_take(a, count, sizeof v); *values = to; }
    for (i = 0; i < count && a->status == GF_OK; ++i) { v = a->reading ? 0 : (*values)[i]; gf_archive_size(a, &v, limit); if (to) to[i] = v; }
}
void gf_archive_bytes(gf_archive *a, const unsigned char **values, size_t count) {
    unsigned char *to;
    if (!a->reading) { raw(a, (unsigned char *)*values, count); return; }
    *values = NULL; if (!gf_archive_fits(a, count, 1)) return;
    to = gf_archive_take(a, count, 1); *values = to; if (to) raw(a, to, count); else a->at += count;
}
static uint32_t crc32(const unsigned char *data, size_t count) {
    uint32_t crc = UINT32_C(0xffffffff); size_t i; int bit;
    for (i = 0; i < count; ++i) { crc ^= data[i]; for (bit = 0; bit < 8; ++bit) crc = crc >> 1 ^ (crc & 1 ? UINT32_C(0xedb88320) : 0); }
    return ~crc;
}
gf_status gf_archive_begin(gf_archive *a, const char magic[8]) {
    unsigned char bytes[8]; memcpy(bytes, magic, 8);
    if (a->reading) {
        uint32_t sum; if (!a->in) return GF_INVALID_ARGUMENT;
        if (a->size < 12) return GF_INVALID_FORMAT;
        a->size -= 4; sum = crc32(a->in, a->size);
        if ((uint32_t)a->in[a->size] != (sum & 255) || a->in[a->size+1] != (sum >> 8 & 255) || a->in[a->size+2] != (sum >> 16 & 255) || a->in[a->size+3] != sum >> 24) return GF_INVALID_FORMAT;
        raw(a, bytes, 8); if (memcmp(bytes, magic, 8)) gf_archive_fail(a, GF_INVALID_FORMAT);
    } else raw(a, bytes, 8);
    return a->status;
}
gf_status gf_archive_end(gf_archive *a, size_t *bytes) {
    if (a->status != GF_OK) return a->status;
    if (a->reading) return a->at == a->size ? GF_OK : GF_INVALID_FORMAT;
    { uint64_t sum = a->out ? crc32(a->out, a->at) : 0; number(a, &sum, 4); }
    if (a->status == GF_OK && bytes) *bytes = a->at;
    return a->status;
}
