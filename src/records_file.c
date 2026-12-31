/* SPDX-License-Identifier: Apache-2.0 */
/* Files for models on raw records. */
#include "records_internal.h"
#include <string.h>
#define LIMIT ((size_t)1 << 28)
#define NONE SIZE_MAX
/* SIZE_MAX is stored as the limit. */
static void optional(gf_archive *a, size_t *value, size_t limit) { size_t v = *value == NONE ? limit : *value; gf_archive_size(a, &v, limit); *value = v == limit ? NONE : v; }
static void text(gf_archive *a, const char **data, size_t *length) {
    const unsigned char *bytes = (const unsigned char *)*data; gf_archive_size(a, length, LIMIT); gf_archive_bytes(a, &bytes, *length); *data = (const char *)bytes;
}
static void spans(gf_archive *a, const gf_label **values, size_t count) {
    gf_label *v = (gf_label *)(uintptr_t)*values; size_t i;
    if (a->reading) { *values = NULL; if (!gf_archive_fits(a, count, 8)) return; v = gf_archive_take(a, count, sizeof *v); *values = v; }
    for (i = 0; i < count && a->status == GF_OK; ++i) { gf_label l = {NULL, 0}; if (!a->reading) l = v[i]; text(a, &l.data, &l.length); if (a->reading && v) v[i] = l; }
}
static void dictionary(gf_archive *a, gf_dictionary *d) {
    int tokens = d->mode == GF_DICTIONARY_TOKENS; size_t i; gf_dictionary_entry *e = (gf_dictionary_entry *)(uintptr_t)d->entries;
    gf_archive_int(a, &tokens, 1); d->mode = tokens ? GF_DICTIONARY_TOKENS : GF_DICTIONARY_WHOLE; gf_archive_size(a, &d->count, LIMIT); text(a, &d->text, &d->text_length);
    if (a->reading) { if (!gf_archive_fits(a, d->count, 16)) return; e = d->count ? gf_archive_take(a, d->count, sizeof *e) : NULL; d->entries = e; }
    for (i = 0; i < d->count && a->status == GF_OK; ++i) { gf_dictionary_entry v = {0, 0}; if (!a->reading) v = e[i]; gf_archive_size(a, &v.offset, d->text_length); gf_archive_size(a, &v.length, d->text_length-v.offset); if (a->reading && e) e[i] = v; }
}
static void terms(gf_archive *a, const gf_tfidf_term **values, size_t *count, const char **data, size_t *length) {
    gf_tfidf_term *t = (gf_tfidf_term *)(uintptr_t)*values; size_t i; gf_archive_size(a, count, LIMIT); text(a, data, length);
    if (a->reading) { *values = NULL; if (!gf_archive_fits(a, *count, 32)) return; t = gf_archive_take(a, *count, sizeof *t); *values = t; }
    for (i = 0; i < *count && a->status == GF_OK; ++i) { gf_tfidf_term v; memset(&v, 0, sizeof v); if (!a->reading) v = t[i]; gf_archive_size(a, &v.offset, *length); gf_archive_size(a, &v.length, *length-v.offset); gf_archive_size(a, &v.document_frequency, SIZE_MAX); gf_archive_double(a, &v.idf); if (a->reading && t) t[i] = v; }
}
static void dates(gf_archive *a, gf_pipeline_datetime *d) { int format = (int)d->format; gf_archive_int(a, &format, GF_DATE_UNIX_MILLISECONDS); d->format = (gf_datetime_format)format; gf_archive_int(a, &d->include_date, 1); gf_archive_int(a, &d->include_time, 1); gf_archive_double(a, &d->origin); }
static void schema(gf_archive *a, gf_schema_column *s) {
    int kind = (int)s->kind; gf_archive_int(a, &kind, GF_SCHEMA_POSTAL); s->kind = (gf_schema_kind)kind;
    if (s->kind == GF_SCHEMA_DATETIME) dates(a, &s->datetime);
    else if (s->kind == GF_SCHEMA_FORMATTED_NUMBER) { int comma = s->number.decimal == ',', family = (int)s->number.family, unit = s->number.unit != NULL; gf_archive_int(a, &comma, 1); gf_archive_int(a, &family, GF_UNIT_SPEED); gf_archive_int(a, &unit, 1); s->number.decimal = comma ? ',' : '.'; s->number.family = (gf_unit_family)family; if (unit) text(a, &s->number.unit, &s->number.unit_length); }
    else if (s->kind == GF_SCHEMA_VECTOR) gf_archive_size(a, &s->vector.size, LIMIT);
    else if (s->kind == GF_SCHEMA_ORDINAL) { /* the spans have the same layout */
        gf_text_span *v = (gf_text_span *)(uintptr_t)s->ordinal.levels; size_t i; gf_archive_size(a, &s->ordinal.count, LIMIT); if (a->reading) { if (!gf_archive_fits(a, s->ordinal.count, 8)) return; v = gf_archive_take(a, s->ordinal.count, sizeof *v); s->ordinal.levels = v; }
        for (i = 0; i < s->ordinal.count && a->status == GF_OK; ++i) { gf_text_span l = {NULL, 0}; if (!a->reading) l = v[i]; text(a, &l.data, &l.length); if (a->reading && v) v[i] = l; } }
}
static void input(gf_archive *a, gf_records_input *in, size_t fields, size_t *at, size_t *groups, size_t features, size_t group) {
    int encoding = (int)in->encoding; size_t i, parts = 0, bound = in->width; gf_archive_size(a, &in->field, fields-1); gf_archive_int(a, &encoding, GF_ENCODING_TAGS); in->encoding = (gf_records_encoding)encoding; gf_archive_size(a, &bound, LIMIT); if (!bound) gf_archive_fail(a, GF_INVALID_FORMAT); schema(a, &in->schema);
    switch (in->encoding) {
    case GF_ENCODING_CATEGORIES: case GF_ENCODING_WORDS: parts = 1; break;
    case GF_ENCODING_FORMAT: parts = in->schema.kind == GF_SCHEMA_IP ? 1 : in->schema.kind == GF_SCHEMA_EMAIL || in->schema.kind == GF_SCHEMA_PHONE ? 2 : in->schema.kind == GF_SCHEMA_URL || in->schema.kind == GF_SCHEMA_POSTAL ? 3 : 0; break;
    case GF_ENCODING_TFIDF: terms(a, &in->tfidf.terms, &in->tfidf.count, &in->tfidf.text, &in->tfidf.text_length); break;
    case GF_ENCODING_NGRAMS: gf_archive_size(a, &in->ngrams.gram_size, 64); terms(a, &in->ngrams.grams, &in->ngrams.count, &in->ngrams.text, &in->ngrams.text_length); break;
    case GF_ENCODING_TAGS: { int c = in->tags.separator; gf_archive_int(a, &c, 127); in->tags.separator = (char)c; dictionary(a, &in->tags.dictionary); break; }
    default: break;
    }
    for (i = 0; i < parts; ++i) dictionary(a, &in->parts[i]);
    if (!a->reading) return;
    if (in->schema.kind == GF_SCHEMA_VECTOR) { if (!gf_archive_fits(a, in->schema.vector.size, 1)) return; in->zeros = gf_archive_take(a, in->schema.vector.size, sizeof *in->zeros); }
    in->at = *at; in->width = bound; if (bound > features-*at) { gf_archive_fail(a, GF_INVALID_FORMAT); return; } *at += bound;
    if (a->memory && a->status == GF_OK) { if (gf_records_bind(in) != GF_OK || in->width != bound) gf_archive_fail(a, GF_INVALID_FORMAT); else for (i = 0; i < bound; ++i) groups[in->at+i] = group; }
}
static void walk(gf_archive *a, gf_records_model *m) {
    size_t i, at = 0, features, *groups; gf_records_input *inputs = (gf_records_input *)(uintptr_t)m->inputs; int timed = m->time != NONE;
    if (a->reading) memset(m, 0, sizeof *m);
    features = m->model.features; gf_archive_size(a, &m->field_count, LIMIT); if (m->field_count < 2) gf_archive_fail(a, GF_INVALID_FORMAT); if (a->status != GF_OK) return;
    gf_archive_size(a, &m->target, m->field_count-1); optional(a, &m->time, m->field_count); optional(a, &m->entity, m->field_count); if (a->reading) timed = m->time != NONE; if (timed) schema(a, &m->time_schema);
    spans(a, &m->names, m->field_count); gf_archive_size(a, &m->label_count, LIMIT); spans(a, &m->labels, m->label_count); gf_archive_size(a, &m->input_count, m->field_count); gf_archive_size(a, &features, LIMIT); if (!m->input_count || !features) gf_archive_fail(a, GF_INVALID_FORMAT);
    gf_archive_size(a, &m->lag_count, 64); gf_archive_size(a, &m->window, LIMIT); gf_archive_sizes(a, &m->lags, m->lag_count, LIMIT); if (a->status != GF_OK) return;
    if (a->reading) { if (m->window && !m->lag_count) gf_archive_fail(a, GF_INVALID_FORMAT); for (i = 0; i < m->lag_count && m->lags; ++i) if (!m->lags[i]) gf_archive_fail(a, GF_INVALID_FORMAT);
        inputs = gf_archive_take(a, m->input_count, sizeof *inputs); if (!gf_archive_fits(a, features, 1)) return; groups = gf_archive_take(a, features, sizeof *groups); m->inputs = inputs; m->groups = groups; } else groups = NULL;
    for (i = 0; i < m->input_count && a->status == GF_OK; ++i) { gf_records_input local, *in = &local; if (a->reading && inputs) in = &inputs[i]; memset(&local, 0, sizeof local); if (!a->reading) local = inputs[i];
        input(a, in, m->field_count, &at, groups, features, i); }
    if (a->reading && a->status == GF_OK) { size_t lags = m->lag_count+(m->window > 1); if (at+lags != features) gf_archive_fail(a, GF_INVALID_FORMAT); m->group_count = m->input_count+lags; if (groups && a->status == GF_OK) for (i = at; i < features; ++i) groups[i] = m->input_count+i-at; }
    gf_auto_model_walk(a, &m->model); if (a->status == GF_OK && a->reading && (m->model.features != features || m->model.classes != m->label_count)) gf_archive_fail(a, GF_INVALID_FORMAT);
    if (a->reading) m->scratch_doubles = features+256+m->model.scratch_doubles;
}
static const char magic[] = "GFRECS1\n";
static gf_status store(const gf_records_model *model, void *output, size_t capacity, size_t *written) {
    gf_archive a; gf_records_model m = *model; memset(&a, 0, sizeof a); a.out = (unsigned char *)output; a.size = capacity;
    if (gf_archive_begin(&a, magic) != GF_OK) return a.status;
    walk(&a, &m); return gf_archive_end(&a, written);
}
gf_status gf_records_size(const gf_records_model *m, size_t *bytes) { return m && m->input_count && bytes ? store(m, NULL, 0, bytes) : GF_INVALID_ARGUMENT; }
gf_status gf_records_write(const gf_records_model *m, void *output, size_t capacity, size_t *written) { return m && m->input_count && output && written ? store(m, output, capacity, written) : GF_INVALID_ARGUMENT; }
static gf_status load(const void *input, size_t length, void *memory, size_t bytes, gf_records_model *m, size_t *used) {
    gf_archive a; gf_status status; memset(&a, 0, sizeof a); a.reading = 1; a.in = (const unsigned char *)input; a.size = length; a.memory = (unsigned char *)memory; a.capacity = bytes;
    TRY(gf_archive_begin(&a, magic)); walk(&a, m); TRY(gf_archive_end(&a, NULL)); *used = a.used; return GF_OK;
}
gf_status gf_records_open(const void *input, size_t length, size_t *bytes) { gf_records_model m; return input && bytes ? load(input, length, NULL, 0, &m, bytes) : GF_INVALID_ARGUMENT; }
gf_status gf_records_read(const void *input, size_t length, void *memory, size_t bytes, gf_records_model *model) {
    gf_records_model m; size_t used; gf_status status; if (!input || !memory || !model) return GF_INVALID_ARGUMENT;
    TRY(load(input, length, memory, bytes, &m, &used)); m.bytes = used; *model = m; return GF_OK;
}
