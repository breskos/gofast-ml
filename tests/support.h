/* SPDX-License-Identifier: Apache-2.0 */
/* Shared helpers of the test programs: assertions and a reader for the
 * reference data in tests/fixtures. See tests/fixtures/README.md. */
#ifndef GOFAST_TEST_SUPPORT_H
#define GOFAST_TEST_SUPPORT_H
#include "gofast/gofast.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__GNUC__) || defined(__clang__)
#define TEST_UNUSED __attribute__((unused))
#else
#define TEST_UNUSED
#endif

#define CHECK(x) do { if (!(x)) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)
#define CHECK_STATUS(call, want) do { gf_status got_ = (call); if (got_ != (want)) { \
    fprintf(stderr, "%s:%d: %s: got %s, want %s\n", __FILE__, __LINE__, #call, \
            gf_status_string(got_), gf_status_string(want)); exit(1); } } while (0)
#define CHECK_OK(call) CHECK_STATUS(call, GF_OK)
#define CHECK_BAD(call) CHECK_STATUS(call, GF_INVALID_ARGUMENT)
#define CHECK_NEAR(got, want, tol) check_near(__FILE__, __LINE__, #got, got, want, tol)
#define CHECK_ALL_NEAR(got, want, n, tol) do { size_t i_; for (i_ = 0; i_ < (n); ++i_) \
    check_near(__FILE__, __LINE__, #got, (got)[i_], (want)[i_], tol); } while (0)

/* Relative tolerance for large values, absolute for values below one. */
static TEST_UNUSED void check_near(const char *file, int line, const char *what,
                                   double got, double want, double tol) {
    double size = fabs(want) > 1 ? fabs(want) : 1;
    if (got == want || (isnan(got) && isnan(want)) || fabs(got - want) <= tol * size) return;
    fprintf(stderr, "%s:%d: %s = %.17g, want %.17g (tolerance %g)\n", file, line, what, got, want, tol);
    exit(1);
}

typedef struct { char *name; double *values; size_t count; } fixture_entry;
typedef struct { const char *path; fixture_entry *entries; size_t count; } fixture;

static TEST_UNUSED char *read_file(const char *path, size_t *size) {
    FILE *f = fopen(path, "rb"); long n; char *data;
    if (!f) { fprintf(stderr, "cannot open %s; run tests from the repository root\n", path); exit(1); }
    CHECK(fseek(f, 0, SEEK_END) == 0); n = ftell(f); CHECK(n >= 0); rewind(f);
    data = (char *)malloc((size_t)n + 1); CHECK(data);
    CHECK(fread(data, 1, (size_t)n, f) == (size_t)n);
    fclose(f); data[n] = 0; if (size) *size = (size_t)n; return data;
}
/* One entry per line: name, value count, values. '#' starts a comment line. */
static TEST_UNUSED fixture fixture_open(const char *path) {
    fixture result; char *text = read_file(path, NULL), *at = text; size_t capacity = 0;
    result.path = path; result.entries = NULL; result.count = 0;
    while (*at) {
        char *eol = strchr(at, '\n'), *name = at, *end; size_t i, n; fixture_entry *e;
        if (eol) *eol = 0;
        if (*at && *at != '#') {
            if (result.count == capacity) {
                capacity = capacity ? 2 * capacity : 32;
                result.entries = (fixture_entry *)realloc(result.entries, capacity * sizeof(*result.entries));
                CHECK(result.entries);
            }
            e = &result.entries[result.count++];
            at += strcspn(at, " "); CHECK(*at == ' '); *at++ = 0;
            e->name = (char *)malloc(strlen(name) + 1); CHECK(e->name); strcpy(e->name, name);
            n = (size_t)strtoul(at, &end, 10); CHECK(end != at); at = end;
            e->values = (double *)malloc((n ? n : 1) * sizeof(double)); CHECK(e->values); e->count = n;
            for (i = 0; i < n; ++i) { e->values[i] = strtod(at, &end); CHECK(end != at); at = end; }
            CHECK(*at == 0 || *at == '\r');
        }
        if (!eol) break;
        at = eol + 1;
    }
    free(text); return result;
}
/* count == SIZE_MAX accepts any length. */
static TEST_UNUSED double *fixture_get(const fixture *f, const char *name, size_t count) {
    size_t i;
    for (i = 0; i < f->count; ++i) if (!strcmp(f->entries[i].name, name)) {
        if (count != SIZE_MAX && f->entries[i].count != count) {
            fprintf(stderr, "%s: %s has %lu values, want %lu\n", f->path, name,
                    (unsigned long)f->entries[i].count, (unsigned long)count); exit(1);
        }
        return f->entries[i].values;
    }
    fprintf(stderr, "%s: no entry %s\n", f->path, name); exit(1);
}
static TEST_UNUSED size_t fixture_count(const fixture *f, const char *name) {
    size_t i;
    for (i = 0; i < f->count; ++i) if (!strcmp(f->entries[i].name, name)) return f->entries[i].count;
    fprintf(stderr, "%s: no entry %s\n", f->path, name); exit(1);
}
/* Copies index values such as labels; the caller frees the result. */
static TEST_UNUSED size_t *fixture_indices(const fixture *f, const char *name, size_t count) {
    double *v = fixture_get(f, name, count); size_t i, n = fixture_count(f, name);
    size_t *out = (size_t *)malloc((n ? n : 1) * sizeof(size_t)); CHECK(out);
    for (i = 0; i < n; ++i) { CHECK(v[i] >= 0); out[i] = (size_t)v[i]; }
    return out;
}
static TEST_UNUSED void fixture_close(fixture *f) {
    size_t i;
    for (i = 0; i < f->count; ++i) { free(f->entries[i].name); free(f->entries[i].values); }
    free(f->entries); f->entries = NULL; f->count = 0;
}
#endif
