/* SPDX-License-Identifier: Apache-2.0 */
#include "records_internal.h"
#include "gofast/parse.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
#define NONE SIZE_MAX
#define PROBE_ROWS 3000
#define MAX_CATEGORIES 200
#define MAX_WORDS 500
#define MAX_PARTS 100
#define MAX_CODES 30
#define MAX_LAGS 4
#define WIDE 256
const char *gf_records_encoding_name(gf_records_encoding e) {
    static const char *const names[] = {"auto", "format", "number", "vector", "categories", "words", "tf-idf", "hashing", "n-grams", "tags"};
    return e >= GF_ENCODING_AUTO && e <= GF_ENCODING_TAGS ? names[e] : "unknown";
}
const char *gf_schema_kind_name(gf_schema_kind k) {
    static const char *const names[] = {"text", "number", "boolean", "date", "duration", "number with format", "vector", "coordinates", "ordinal", "IP address", "email", "URL", "phone", "postal code"};
    return k >= GF_SCHEMA_TEXT && k <= GF_SCHEMA_POSTAL ? names[k] : "unknown";
}
static int blank(char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }
static gf_text_span trim(gf_text_span s) { while (s.length && blank(*s.data)) { ++s.data; --s.length; } while (s.length && blank(s.data[s.length-1])) --s.length; return s; }
static int span_order(gf_text_span a, gf_text_span b) { size_t n = a.length < b.length ? a.length : b.length; int c = n ? memcmp(a.data, b.data, n) : 0; return c ? c : a.length < b.length ? -1 : a.length > b.length; }
static void span_sort(gf_text_span *v, size_t n) {
    size_t i; for (i = n+n/2; i > 0; --i) {
        size_t root, end; gf_text_span tmp; if (i > n) { root = i-n-1; end = n; } else { tmp = v[0]; v[0] = v[i-1]; v[i-1] = tmp; root = 0; end = i-1; }
        while (root < end/2) { size_t child = 2*root+1; if (child+1 < end && span_order(v[child+1], v[child]) > 0) ++child; if (span_order(v[root], v[child]) >= 0) break; tmp = v[root]; v[root] = v[child]; v[child] = tmp; root = child; }
    }
}
static size_t span_unique(gf_text_span *v, size_t n) { size_t i, k = 0; span_sort(v, n); for (i = 0; i < n; ++i) if (!k || span_order(v[k-1], v[i])) v[k++] = v[i]; return k; }
static uint64_t span_hash(gf_text_span s) { uint64_t h = UINT64_C(14695981039346656037); size_t i; for (i = 0; i < s.length; ++i) h = (h ^ (unsigned char)s.data[i])*UINT64_C(1099511628211); return h; }
static int structured(gf_schema_kind k) { return k >= GF_SCHEMA_IP; }

/* Pointers inside an input lead to its own encoders. */
gf_status gf_records_bind(gf_records_input *in) {
    gf_schema_column *s = &in->schema; int impute = 0; gf_status status; gf_dictionary *p = in->parts;
    switch (in->encoding) {
    case GF_ENCODING_FORMAT:
        if (s->kind == GF_SCHEMA_IP) s->ip.network = p; else if (s->kind == GF_SCHEMA_EMAIL) { s->email.domain = p; s->email.tld = p+1; }
        else if (s->kind == GF_SCHEMA_URL) { s->url.host = p; s->url.tld = p+1; s->url.path = p+2; } else if (s->kind == GF_SCHEMA_PHONE) { s->phone.country = p; s->phone.prefix = p+1; }
        else if (s->kind == GF_SCHEMA_POSTAL) { s->postal.code = p; s->postal.region = p+1; s->postal.area = p+2; } else if (s->kind == GF_SCHEMA_TEXT) return GF_INVALID_ARGUMENT; else impute = 1;
        s->vector.fills = in->zeros; break;
    case GF_ENCODING_NUMBER: s->kind = GF_SCHEMA_NUMBER; impute = 1; break;
    case GF_ENCODING_VECTOR: s->kind = GF_SCHEMA_VECTOR; s->vector.fills = in->zeros; impute = 1; break;
    case GF_ENCODING_CATEGORIES: case GF_ENCODING_WORDS: s->kind = GF_SCHEMA_TEXT; s->text_kind = GF_COLUMN_DICTIONARY_UTF8; s->text_encoder = p; s->text_width = p->count; break;
    case GF_ENCODING_TFIDF: s->kind = GF_SCHEMA_TEXT; s->text_kind = GF_COLUMN_TFIDF_UTF8; s->text_encoder = &in->tfidf; s->text_width = in->tfidf.count; break;
    case GF_ENCODING_HASHING: s->kind = GF_SCHEMA_TEXT; s->text_kind = GF_COLUMN_HASH_UTF8; s->text_encoder = NULL; s->text_width = in->width; break;
    case GF_ENCODING_NGRAMS: s->kind = GF_SCHEMA_TEXT; s->text_kind = GF_COLUMN_NGRAMS_UTF8; s->text_encoder = &in->ngrams; s->text_width = in->ngrams.count; break;
    case GF_ENCODING_TAGS: s->kind = GF_SCHEMA_TEXT; s->text_kind = GF_COLUMN_TAGS_UTF8; s->text_encoder = &in->tags; s->text_width = in->tags.dictionary.count; break;
    default: return GF_INVALID_ARGUMENT;
    }
    if (s->kind == GF_SCHEMA_TEXT && !s->text_width) return GF_INVALID_ARGUMENT;
    TRY(gf_schema_pipeline_column(s, in->field, impute, 0, &in->column));
    { gf_pipeline one; memset(&one, 0, sizeof one); one.columns = &in->column; one.column_count = 1; one.feature_count = in->column.width; TRY(gf_pipeline_validate(&one)); }
    in->width = in->encoding == GF_ENCODING_CATEGORIES ? 1 : in->column.width; return in->encoding == GF_ENCODING_CATEGORIES && in->column.width > 255 ? GF_INVALID_ARGUMENT : GF_OK;
}
/* Missing cells become NaN, as do unknown categories and levels. */
static gf_status encode_input(const gf_records_input *in, const gf_text_span *cells, size_t count, double *out, double *wide, char *text, size_t nt) {
    gf_pipeline one; int missing; size_t i; gf_status status;
    memset(&one, 0, sizeof one); one.columns = &in->column; one.column_count = 1; one.feature_count = in->column.width;
    if (in->column.impute_missing) { TRY(gf_text_is_missing_utf8(cells[in->field].data, cells[in->field].length, &missing)); if (missing) { for (i = 0; i < in->width; ++i) out[i] = NAN; return GF_OK; } }
    if (in->encoding == GF_ENCODING_CATEGORIES) { TRY(gf_pipeline_encode(&one, cells, count, wide, in->column.width, text, nt)); for (i = 0; i < in->column.width && wide[i] == 0; ++i) {} *out = i < in->column.width ? (double)i : NAN; return GF_OK; }
    status = gf_pipeline_encode(&one, cells, count, out, in->width, text, nt);
    if (status != GF_OK && status != GF_BUFFER_TOO_SMALL && in->schema.kind == GF_SCHEMA_ORDINAL) { *out = NAN; return GF_OK; }
    return status;
}

/* What the profile of a column says about it. */
typedef struct { gf_schema_column schema; size_t bytes, longest; int integers, spaces, tags, plain_number, plain_vector, input, fixed; double low, high; gf_records_encoding options[GF_RECORDS_MAX_TRIALS]; size_t option_count; } profile;
typedef struct {
    const gf_records *d; const gf_records_config *c; gf_records_report *r; arena *a;
    profile *profiles; size_t target, weight, time, entity, dimensions; size_t *all;
    double *targets, *weights, *times; size_t classes; gf_series_feature *derived; size_t derived_count, history_rows; gf_records_input *sources; size_t source_count; double *past; /* rows x derived */ double *class_weights; size_t bytes;
} state;
static const gf_text_span *row_of(const state *s, size_t row) { return s->d->cells+row*s->d->fields; }
static size_t field_named(const gf_records *d, const char *name) { size_t i, n = strlen(name); for (i = 0; i < d->fields; ++i) if (d->names[i].length == n && !memcmp(d->names[i].data, name, n)) return i; return NONE; }
static const gf_records_rule *rule_of(const state *s, size_t field) { size_t i; for (i = 0; i < s->c->rule_count; ++i) if (field_named(s->d, s->c->rules[i].column) == field) return &s->c->rules[i]; return NULL; }
static gf_status cell_error(state *s, size_t row, size_t field) { s->r->error_row = row; s->r->error_field = field; return GF_INVALID_FORMAT; }
static size_t temporary(size_t rows, size_t bytes) { return rows*160+bytes*72+16384; }

static void set_options(profile *p, const gf_records_column *r) {
    gf_records_encoding *o = p->options; size_t n = 0;
    if (p->schema.kind == GF_SCHEMA_TEXT) {
        if (p->tags) o[n++] = GF_ENCODING_TAGS;
        if (r->distinct <= MAX_CATEGORIES) o[n++] = GF_ENCODING_CATEGORIES;
        if (r->max_tokens > 1 && r->tokens <= MAX_WORDS) o[n++] = GF_ENCODING_WORDS;
        if (r->max_tokens > 1) o[n++] = GF_ENCODING_TFIDF;
        if (r->max_tokens > 1 || r->distinct > MAX_CATEGORIES) o[n++] = GF_ENCODING_HASHING;
        o[n++] = GF_ENCODING_NGRAMS;
    } else if (p->schema.kind == GF_SCHEMA_NUMBER) { o[n++] = GF_ENCODING_NUMBER; if (p->integers && r->distinct >= 3 && r->distinct <= MAX_CODES) o[n++] = GF_ENCODING_CATEGORIES; }
    else {
        o[n++] = GF_ENCODING_FORMAT; if (p->plain_number) o[n++] = GF_ENCODING_NUMBER;
        if (p->plain_vector) o[n++] = GF_ENCODING_VECTOR;
        if (structured(p->schema.kind)) o[n++] = r->distinct <= MAX_CATEGORIES ? GF_ENCODING_CATEGORIES : GF_ENCODING_HASHING;
        if (p->schema.kind == GF_SCHEMA_ORDINAL) o[n++] = GF_ENCODING_CATEGORIES;
    }
    p->option_count = n;
}
static size_t option_width(const state *s, const profile *p, const gf_records_column *r, gf_records_encoding e) {
    size_t dims = s->dimensions;
    switch (e) {
    case GF_ENCODING_NUMBER: return 2; case GF_ENCODING_VECTOR: return 4;
    case GF_ENCODING_CATEGORIES: return r->distinct+1; case GF_ENCODING_WORDS: return r->tokens; case GF_ENCODING_TFIDF: return r->tokens < dims ? r->tokens : dims;
    case GF_ENCODING_HASHING: return dims; case GF_ENCODING_NGRAMS: return 100; case GF_ENCODING_TAGS: return p->bytes/2+1 < r->tokens*4 ? p->bytes/2+1 : r->tokens*4;
    default: return structured(p->schema.kind) ? 3*(r->distinct < MAX_PARTS ? r->distinct : MAX_PARTS)+2 : p->schema.kind == GF_SCHEMA_VECTOR ? 2*p->schema.vector.size : p->schema.kind == GF_SCHEMA_DATETIME ? 24 : p->schema.kind == GF_SCHEMA_COORDINATES ? 10 : 2;
    }
}
static const char *useless(const profile *p, const gf_records_column *r, size_t rows) {
    size_t n = rows-r->missing;
    if (!r->distinct) return "no values";
    if (r->distinct == 1) return "a single value";
    if (n < 20) return NULL;
    if (p->schema.kind == GF_SCHEMA_TEXT && !p->spaces && (double)r->distinct >= .99*(double)n) return "every value is different, like an ID";
    if (p->schema.kind == GF_SCHEMA_NUMBER && p->integers && r->distinct == n && p->high-p->low+1 <= 1.1*(double)n) return "a running number, like an ID";
    return NULL;
}
/* Kinds whose first encoding is one number that grows with the value. */
static int one_number(gf_schema_kind k) { return k == GF_SCHEMA_NUMBER || k == GF_SCHEMA_FORMATTED_NUMBER || k == GF_SCHEMA_DURATION || k == GF_SCHEMA_BOOLEAN || k == GF_SCHEMA_ORDINAL; }
static gf_status describe(state *s, size_t field) {
    arena *a = s->a; const gf_records *d = s->d; profile *p = &s->profiles[field]; gf_records_column *r = &s->r->columns[field]; size_t high = a->high, i, j, n = 0, words = 0, *lengths; const char **pointers; gf_text_span *values, *distinct, *tokens; char *text, *scratch; size_t used = 0; const gf_records_rule *rule = rule_of(s, field); gf_status status;
    p->bytes = p->longest = 0; for (i = 0; i < d->rows; ++i) { size_t length = row_of(s, i)[field].length; if (!row_of(s, i)[field].data && length) return cell_error(s, i, field); p->bytes += length; if (length > p->longest) p->longest = length; }
    TOP(values, d->rows); TOP(pointers, d->rows); TOP(lengths, d->rows); TOP(scratch, 2*p->longest+64); TOP(distinct, d->rows); TOP(text, 2*p->bytes+64); TOP(tokens, p->bytes+1);
    for (i = 0; i < d->rows; ++i) { values[i] = row_of(s, i)[field]; if (!values[i].data) values[i].data = ""; }
    if (rule && rule->level_count) { gf_text_span *levels; char *store; size_t total = 0; for (i = 0; i < rule->level_count; ++i) total += 2*rule->levels[i].length+8; NEW(levels, rule->level_count); NEW(store, total); memset(&p->schema, 0, sizeof p->schema); p->schema.kind = GF_SCHEMA_ORDINAL; p->schema.ordinal.levels = levels; p->schema.ordinal.count = rule->level_count;
        for (i = 0, total = 0; i < rule->level_count; ++i) { size_t length; TRY(gf_normalize_utf8(rule->levels[i].data, rule->levels[i].length, store+total, 2*rule->levels[i].length+8, &length)); levels[i].data = store+total; levels[i].length = length; total += 2*rule->levels[i].length+8; } }
    else TRY(gf_schema_detect_named(d->names[field].data, d->names[field].length, values, d->rows, 1, &p->schema, pointers, lengths, d->rows, scratch, 2*p->longest+64));
    if (rule && rule->encoding == GF_ENCODING_NUMBER) p->schema.kind = GF_SCHEMA_NUMBER; else if (rule && rule->encoding >= GF_ENCODING_CATEGORIES) p->schema.kind = GF_SCHEMA_TEXT;
    r->kind = p->schema.kind; p->integers = 1; p->low = INFINITY; p->high = -INFINITY; p->plain_number = p->schema.kind == GF_SCHEMA_PHONE || p->schema.kind == GF_SCHEMA_POSTAL || p->schema.kind == GF_SCHEMA_DATETIME; p->plain_vector = p->schema.kind == GF_SCHEMA_COORDINATES;
    for (i = 0; i < d->rows; ++i) {
        gf_text_span v = trim(values[i]); int missing; double number; TRY(gf_text_is_missing_utf8(v.data, v.length, &missing));
        if (p->schema.kind == GF_SCHEMA_TEXT ? !v.length : missing) { ++r->missing; continue; }
        if (p->plain_number || p->schema.kind == GF_SCHEMA_NUMBER) { if (gf_parse_float(v.data, v.length, &number) != GF_OK) { if (p->schema.kind == GF_SCHEMA_NUMBER) return cell_error(s, i, field); p->plain_number = 0; } else { if (number != floor(number)) p->integers = 0; if (number < p->low) p->low = number; if (number > p->high) p->high = number; } }
        if (p->plain_vector) { double xy[2]; size_t size; if (gf_parse_vector(v.data, v.length, xy, 2, &size) != GF_OK || size != 2) p->plain_vector = 0; }
        if (p->schema.kind == GF_SCHEMA_TEXT) {
            size_t length, own = 0, begin; for (j = 0; j < v.length; ++j) p->spaces = p->spaces || blank(v.data[j]);
            TRY(gf_normalize_utf8(v.data, v.length, text+used, 2*p->bytes+64-used, &length)); v.data = text+used; v.length = length; used += length; if (!length) continue;
            for (begin = j = 0; j <= length; ++j) if (j == length || v.data[j] == ' ') { if (words <= p->bytes) { tokens[words].data = v.data+begin; tokens[words++].length = j-begin; } ++own; begin = j+1; }
            if (own > r->max_tokens) r->max_tokens = own;
        }
        distinct[n++] = v;
    }
    r->distinct = span_unique(distinct, n); r->tokens = span_unique(tokens, words);
    if (p->schema.kind == GF_SCHEMA_TEXT && r->distinct && r->max_tokens) {
        gf_text_scan_storage t; memset(&t, 0, sizeof t); t.entry_capacity = words+d->rows+1; t.text_capacity = 4*p->bytes+64; t.scratch_capacity = t.combination_capacity = 2*p->longest+64;
        TOP(t.entries, t.entry_capacity); TOP(t.text, t.text_capacity); TOP(t.scratch, t.scratch_capacity); TOP(t.combination, t.combination_capacity);
        if (gf_tags_look_like_utf8(values, d->rows, &t, &p->tags) != GF_OK) p->tags = 0;
    }
    if (rule && rule->encoding) { p->fixed = 1; p->options[0] = rule->encoding; p->option_count = 1; if (rule->encoding == GF_ENCODING_VECTOR && !p->plain_vector && p->schema.kind != GF_SCHEMA_VECTOR) return GF_INVALID_ARGUMENT; } else set_options(p, r);
    if (rule && (rule->level_count || rule->monotone)) { p->fixed = 1; p->option_count = 1; }
    if (rule && rule->monotone && (rule->encoding > GF_ENCODING_NUMBER || !one_number(p->schema.kind))) return GF_INVALID_ARGUMENT;
    if (!p->fixed) r->ignored = useless(p, r, d->rows); else if (!r->distinct) r->ignored = "no values";
    p->input = !r->ignored; a->high = high; return GF_OK;
}
static gf_status keep_dictionary(arena *a, const gf_dictionary *from, gf_dictionary *to) {
    gf_dictionary_entry *entries; char *text; *to = *from; if (!from->count) return GF_OK;
    NEW(entries, from->count); NEW(text, from->text_length+1); memcpy(entries, from->entries, from->count*sizeof *entries); memcpy(text, from->text, from->text_length); to->entries = entries; to->text = text; return GF_OK;
}
static gf_status keep_terms(arena *a, const gf_tfidf_term *from, size_t count, const char *source, size_t length, const gf_tfidf_term **terms, const char **text) {
    gf_tfidf_term *t; char *c; NEW(t, count); NEW(c, length+1); memcpy(t, from, count*sizeof *t); memcpy(c, source, length); *terms = t; *text = c; return GF_OK;
}
/* Fits an encoder on some rows and leaves it at the low end. */
static gf_status fit_input(state *s, size_t field, gf_records_encoding e, const size_t *rows, size_t n, gf_records_input *in) {
    arena *a = s->a; const profile *p = &s->profiles[field]; const gf_records *d = s->d; size_t high = a->high, bytes = 0, i; gf_text_span *documents; gf_status status;
    memset(in, 0, sizeof *in); in->field = field; in->encoding = e; in->schema = p->schema; for (i = 0; i < n; ++i) bytes += row_of(s, rows[i])[field].length;
    if (e == GF_ENCODING_VECTOR && p->schema.kind != GF_SCHEMA_VECTOR) in->schema.vector.size = 2;
    if (e == GF_ENCODING_VECTOR || (e == GF_ENCODING_FORMAT && in->schema.kind == GF_SCHEMA_VECTOR)) { double *zeros; NEW(zeros, in->schema.vector.size); memset(zeros, 0, in->schema.vector.size*sizeof *zeros); in->zeros = zeros; }
    if (in->schema.kind == GF_SCHEMA_FORMATTED_NUMBER && in->schema.number.unit) { char *unit; NEW(unit, in->schema.number.unit_length+1); memcpy(unit, in->schema.number.unit, in->schema.number.unit_length); in->schema.number.unit = unit; }
    if (e == GF_ENCODING_HASHING) in->width = s->dimensions;
    TOP(documents, n);
    if (e == GF_ENCODING_FORMAT && structured(in->schema.kind)) {
        gf_dictionary models[3]; gf_structured_dictionary_storage t[3]; size_t area = 2*bytes+80*n+64; memset(models, 0, sizeof models); memset(t, 0, sizeof t);
        TOP(t[0].documents, n); TOP(t[0].selected, n); TOP(t[0].arena, area); TOP(t[0].frequencies, n); TOP(t[0].normalization, 2*p->longest+256); t[0].document_capacity = t[0].frequency_capacity = n; t[0].arena_capacity = area; t[0].normalization_capacity = 2*p->longest+256;
        for (i = 0; i < 3; ++i) { t[i] = t[0]; t[i].entry_capacity = MAX_PARTS+1; t[i].dictionary_text_capacity = (MAX_PARTS+1)*(2*p->longest+64); TOP(t[i].entries, MAX_PARTS+1); TOP(t[i].dictionary_text, t[i].dictionary_text_capacity); }
        TRY(gf_schema_fit_structured(&in->schema, field, d->cells, d->rows, d->fields, rows, n, MAX_PARTS, models, 3, t, 3, documents, n));
        for (i = 0; i < 3; ++i) TRY(keep_dictionary(a, &models[i], &in->parts[i]));
    } else if (e >= GF_ENCODING_CATEGORIES && e != GF_ENCODING_HASHING) {
        static const gf_text_encoder_type types[] = {GF_TEXT_DICTIONARY, GF_TEXT_SPLIT_DICTIONARY, GF_TEXT_TFIDF, GF_TEXT_HASHING, GF_TEXT_NGRAMS, GF_TEXT_TAGS};
        gf_schema_text_config c; gf_schema_text_storage t; gf_text_encoder_type chosen; gf_schema_column text; memset(&t, 0, sizeof t); memset(&text, 0, sizeof text); TRY(gf_schema_text_config_default(&c));
        c.auto_select = 0; c.type = types[e-GF_ENCODING_CATEGORIES]; c.tfidf_max_terms = s->dimensions; t.text_capacity = 3*bytes+64; t.scratch_capacity = t.combination_capacity = 2*p->longest+64;
        TOP(t.text, t.text_capacity); TOP(t.scratch, t.scratch_capacity); TOP(t.combination, t.combination_capacity);
        if (e == GF_ENCODING_TFIDF || e == GF_ENCODING_NGRAMS) { t.term_capacity = e == GF_ENCODING_TFIDF ? bytes/2+n+1 : bytes+1; TOP(t.terms, t.term_capacity); } else { t.entry_capacity = bytes/2+n+1; TOP(t.entries, t.entry_capacity); }
        TRY(gf_schema_fit_text(&text, field, d->cells, d->rows, d->fields, rows, n, &c, &t, documents, n, &chosen));
        if (e == GF_ENCODING_TFIDF) { in->tfidf = t.tfidf; TRY(keep_terms(a, t.tfidf.terms, t.tfidf.count, t.tfidf.text, t.tfidf.text_length, &in->tfidf.terms, &in->tfidf.text)); }
        else if (e == GF_ENCODING_NGRAMS) { in->ngrams = t.ngrams; TRY(keep_terms(a, t.ngrams.grams, t.ngrams.count, t.ngrams.text, t.ngrams.text_length, &in->ngrams.grams, &in->ngrams.text)); }
        else if (e == GF_ENCODING_TAGS) { in->tags = t.tags; TRY(keep_dictionary(a, &t.tags.dictionary, &in->tags.dictionary)); } else TRY(keep_dictionary(a, &t.dictionary, &in->parts[0]));
    }
    a->high = high; return gf_records_bind(in);
}
/* Fits the encoders of all inputs on the rows and encodes them; the matrix is
 * at the high end. */
static gf_status encode_rows(state *s, const gf_records_encoding *chosen, const size_t *rows, size_t n, gf_records_input *inputs, size_t *count, size_t *base, size_t *width, double **matrix, unsigned char **codes) {
    arena *a = s->a; size_t f, i, j, k = 0, longest = 0, nt; double *x, *wide; char *text; unsigned char *flags; gf_status status; *width = 0;
    for (f = 0; f < s->d->fields; ++f) { if (!s->profiles[f].input) continue; status = fit_input(s, f, chosen[f], rows, n, &inputs[k]); if (status != GF_OK) { s->r->error_field = f; return status; } inputs[k].at = *width; *width += inputs[k++].width; if (s->profiles[f].longest > longest) longest = s->profiles[f].longest; }
    *base = *width; *width += s->derived_count; if (n > SIZE_MAX/sizeof(double)/(*width+1)) return GF_OVERFLOW;
    TOP(x, n**width); TOP(flags, *width); memset(flags, 0, *width); for (j = 0; j < k; ++j) flags[inputs[j].at] = inputs[j].encoding == GF_ENCODING_CATEGORIES;
    { size_t high = a->high; nt = 3*longest+256; TOP(wide, WIDE); TOP(text, nt);
      for (i = 0; i < n; ++i) {
        for (j = 0; j < k; ++j) { status = encode_input(&inputs[j], row_of(s, rows[i]), s->d->fields, x+i**width+inputs[j].at, wide, text, nt); if (status == GF_INVALID_FORMAT || status == GF_INVALID_ARGUMENT) return cell_error(s, rows[i], inputs[j].field); if (status != GF_OK) return status; }
        for (j = *base; j < *width; ++j) x[i**width+j] = s->past[rows[i]*(*width-*base)+j-*base];
      }
      a->high = high; }
    *count = k; *matrix = x; *codes = flags; return GF_OK;
}
/* constraints has room for every feature. */
static void table(const state *s, gf_auto_data *t, const double *x, size_t n, size_t base, size_t width, const unsigned char *codes, const gf_records_input *inputs, size_t count, signed char *constraints, const double *y, const double *w, const double *times) {
    memset(t, 0, sizeof *t); t->inputs = x; t->rows = n; t->features = width; t->targets = y; t->classes = s->classes; t->categorical = codes; t->weights = w; t->times = times; t->gap = s->c->gap; t->base_features = width > base && !s->c->series_count ? base : 0; t->class_weights = s->class_weights;
    { size_t i; int any = 0; memset(constraints, 0, width); for (i = 0; i < count; ++i) { const gf_records_rule *rule = rule_of(s, inputs[i].field); if (rule && rule->monotone) { constraints[inputs[i].at] = (signed char)rule->monotone; any = 1; } } t->monotone = any ? constraints : NULL; }
}
/* Compares the encodings of every column that has a choice, one by one. */
static gf_status choose_encodings(state *s, gf_records_encoding *chosen, gf_records_input *inputs) {
    arena *a = s->a; size_t rows = s->d->rows, n = 0, i, f, o, *pick, *quota, low, high, pass; double *y, *w = NULL, *t = NULL; gf_auto_config c = s->c->search; gf_status status;
    TOP(pick, rows < PROBE_ROWS ? rows : PROBE_ROWS+2*(s->classes ? s->classes : 1));
    if (rows <= PROBE_ROWS || s->times) { /* everything, or the latest */
        size_t from = rows <= PROBE_ROWS ? 0 : rows-PROBE_ROWS; for (i = from; i < rows; ++i) pick[n++] = s->all[i];
    } else {
        size_t *order; gf_random g; size_t k = s->classes ? s->classes : 1; high = a->high; TOP(order, rows); TOP(quota, k); memset(quota, 0, k*sizeof *quota); gf_random_init(&g, c.seed ? c.seed : 1); gf_random_permutation(&g, order, rows);
        for (i = 0; i < rows; ++i) ++quota[s->classes ? (size_t)s->targets[i] : 0];
        for (i = 0; i < k; ++i) { double part = floor((double)quota[i]*PROBE_ROWS/(double)rows+.5); quota[i] = part < 2 ? 2 : (size_t)part; }
        for (i = 0; i < rows; ++i) { size_t *left = &quota[s->classes ? (size_t)s->targets[order[i]] : 0]; if (*left && n < PROBE_ROWS+2*k) { --*left; pick[n++] = order[i]; } }
        a->high = high;
    }
    TOP(y, n); for (i = 0; i < n; ++i) y[i] = s->targets[pick[i]];
    if (s->weights) { TOP(w, n); for (i = 0; i < n; ++i) w[i] = s->weights[pick[i]]; }
    if (s->times) { TOP(t, n); for (i = 0; i < n; ++i) t[i] = s->times[pick[i]]; }
    c.probe = c.compare_only = 1; c.without_networks = c.without_ensembles = 1; c.without_linear = c.without_trees = 0; c.threshold = NULL; c.forest = NULL; c.max_model_bytes = 0; c.max_latency_seconds = c.max_training_seconds = 0; c.clock = NULL; c.candidates = NULL; c.candidate_count = 0; c.ensemble = GF_AUTO_ENSEMBLE_AUTO;
    low = a->low; high = a->high;
    for (pass = 0; pass < 2; ++pass) for (f = 0; f < s->d->fields; ++f) { /* numbers last */
        profile *p = &s->profiles[f]; gf_records_column *r = &s->r->columns[f]; size_t best = NONE, narrow; double band; int maximize = 0;
        if (!p->input || p->fixed || p->option_count < 2 || (p->schema.kind == GF_SCHEMA_NUMBER) != (pass == 1)) continue;
        for (o = 0; o < p->option_count; ++o) {
            size_t count, base, width; double *x; unsigned char *codes; gf_auto_data d; gf_auto_model m; gf_auto_fit_report report; gf_records_trial *trial = &r->trials[r->trial_count++];
            if (c.should_stop && c.should_stop(c.user)) { --r->trial_count; break; }
            trial->encoding = chosen[f] = p->options[o]; trial->failed = 1; trial->mean = NAN; status = encode_rows(s, chosen, pick, n, inputs, &count, &base, &width, &x, &codes);
            if (status == GF_OK) {
                for (i = 0; i < count; ++i) if (inputs[i].field == f) trial->width = inputs[i].column.width;
                { signed char *constraints; TOP(constraints, width); table(s, &d, x, n, base, width, codes, inputs, count, constraints, y, w, t); } status = gf_auto_fit(&d, &c, a->base+a->low, a->high-a->low, &m, &report);
                if (status == GF_OK && report.best != NONE) { const gf_auto_candidate *b = &report.results[report.best].measured; trial->failed = 0; trial->mean = b->mean; trial->standard_deviation = b->standard_deviation; maximize = report.maximize; if (best == NONE || (maximize ? b->mean > r->trials[best].mean : b->mean < r->trials[best].mean)) best = r->trial_count-1; }
            }
            a->low = low; a->high = high; s->r->error_row = s->r->error_field = NONE; if (status == GF_BUFFER_TOO_SMALL) return status;
        }
        if (best == NONE) { chosen[f] = p->options[0]; continue; }
        band = r->trials[best].standard_deviation; for (narrow = best, o = 0; o < r->trial_count; ++o) if (!r->trials[o].failed && fabs(r->trials[o].mean-r->trials[best].mean) <= band && r->trials[o].width < r->trials[narrow].width) narrow = o;
        chosen[f] = r->trials[narrow].encoding;
    }
    return GF_OK;
}
gf_status gf_records_time(const gf_schema_column *schema, gf_text_span cell, double *time) {
    gf_text_span v = trim(cell); if (schema->kind == GF_SCHEMA_DATETIME) { gf_datetime t; gf_status status = gf_datetime_parse(v.data, v.length, schema->datetime.format, &t); if (status == GF_OK) *time = t.unix_seconds; return status; }
    return gf_parse_float(v.data, v.length, time);
}
typedef struct { const double *t; const uint64_t *key; } sequence;
static int after(const sequence *q, size_t a, size_t b) { if (q->key && q->key[a] != q->key[b]) return q->key[a] > q->key[b]; return q->t[a] != q->t[b] ? q->t[a] > q->t[b] : a > b; }
static void order_rows(const sequence *q, size_t *v, size_t n) {
    size_t i; for (i = 0; i < n; ++i) v[i] = i;
    for (i = n+n/2; i > 0; --i) { size_t root, end, tmp; if (i > n) { root = i-n-1; end = n; } else { tmp = v[0]; v[0] = v[i-1]; v[i-1] = tmp; root = 0; end = i-1; }
        while (root < end/2) { size_t child = 2*root+1; if (child+1 < end && after(q, v[child+1], v[child])) ++child; if (!after(q, v[child], v[root])) break; tmp = v[root]; v[root] = v[child]; v[child] = tmp; root = child; } }
}
static int number_after(double *v, size_t a, size_t b) { return v[a] > v[b]; }
static double middle(double *v, size_t n) { /* heap sort, then the middle */
    size_t i; for (i = n+n/2; i > 0; --i) { size_t root, end; double tmp; if (i > n) { root = i-n-1; end = n; } else { tmp = v[0]; v[0] = v[i-1]; v[i-1] = tmp; root = 0; end = i-1; }
        while (root < end/2) { size_t child = 2*root+1; if (child+1 < end && number_after(v, child+1, child)) ++child; if (!number_after(v, child, root)) break; tmp = v[root]; v[root] = v[child]; v[child] = tmp; root = child; } }
    return v[n/2];
}
/* Rows of one entity in time order, in a ring of rows places from first on. */
typedef struct { const double *times, *values; size_t rows, first, count, sources; } past_rows;
static double derived_value(const past_rows *p, size_t n, const gf_series_feature *f, double t) { /* from the first n rows, which are before t */
    size_t from, j, count = 0; double mean = 0, square = 0, low = INFINITY, high = -INFINITY;
#define AT(i) ((p->first+(i))%p->rows)
#define VALUE(i) p->values[AT(i)*p->sources+f->source]
    if (f->kind == GF_SERIES_LAG) return n < f->steps ? NAN : VALUE(n-f->steps);
    if (f->kind == GF_SERIES_DIFFERENCE) return n <= f->steps ? NAN : VALUE(n-1)-VALUE(n-1-f->steps);
    if (f->steps) { if (n < f->steps) return NAN; from = n-f->steps; }
    else { double start = t-f->distance; if (!n || p->times[AT(0)] > start) return NAN; /* the past is shorter than the period */
        for (from = n; from && p->times[AT(from-1)] >= start; --from) {} }
    for (j = from; j < n; ++j) { double x = VALUE(j), delta; if (isnan(x)) continue; ++count; if (x < low) low = x; if (x > high) high = x; delta = x-mean; mean += delta/(double)count; square += delta*(x-mean); }
#undef VALUE
#undef AT
    if (!count || (f->kind == GF_SERIES_STD && count < 2)) return NAN;
    return f->kind == GF_SERIES_MEAN ? mean : f->kind == GF_SERIES_MIN ? low : f->kind == GF_SERIES_MAX ? high : sqrt(fmax(square, 0)/(double)(count-1));
}
/* Lags of the target that fit the step of the times. */
static gf_status season(state *s, const sequence *q, const size_t *order) {
    static const struct { double step; size_t lags[MAX_LAGS], window; } seasons[] = {{60, {1,60,1440,0}, 60}, {900, {1,4,96,672}, 4}, {3600, {1,24,168,0}, 24}, {86400, {1,7,364,0}, 7}, {604800, {1,4,52,0}, 4}, {2592000, {1,3,12,0}, 3}};
    arena *a = s->a; size_t rows = s->d->rows, i, j, k = 0, series = 1, high = a->high; double *steps, step; TOP(steps, rows);
    for (i = 1; i < rows; ++i) { if (q->key && q->key[order[i]] != q->key[order[i-1]]) { ++series; continue; } if (q->t[order[i]] > q->t[order[i-1]]) steps[k++] = q->t[order[i]]-q->t[order[i-1]]; }
    step = k ? middle(steps, k) : 0; a->high = high; if (s->profiles[s->time].schema.kind == GF_SCHEMA_NUMBER) step = step == 1 ? 3600 : 0; /* a counter counts hours */
    for (i = 0; i < sizeof seasons/sizeof *seasons; ++i) if ((step >= .9*seasons[i].step && step <= 1.1*seasons[i].step) || (i == 5 && step >= 28*86400. && step <= 31*86400.)) {
        size_t most = rows/series/4, window; for (j = 0; j < MAX_LAGS && seasons[i].lags[j]; ++j) if (seasons[i].lags[j] <= most) s->derived[s->derived_count++].steps = seasons[i].lags[j];
        window = seasons[i].window < most ? seasons[i].window : most; if (s->derived_count && window > 1) { s->derived[s->derived_count].kind = GF_SERIES_MEAN; s->derived[s->derived_count++].steps = window; }
        break;
    }
    return GF_OK;
}
static gf_status source_of(state *s, size_t field, size_t *index) { /* a column read as one number */
    gf_records_input *in; gf_schema_kind kind; for (*index = 0; *index < s->source_count; ++*index) if (s->sources[*index].field == field) return GF_OK;
    in = &s->sources[s->source_count++]; if (field == s->target) { memset(in, 0, sizeof *in); in->field = field; in->encoding = GF_ENCODING_NUMBER; return gf_records_bind(in); }
    kind = s->profiles[field].schema.kind; if (field == s->weight || !one_number(kind)) return GF_INVALID_ARGUMENT;
    return fit_input(s, field, kind == GF_SCHEMA_NUMBER ? GF_ENCODING_NUMBER : GF_ENCODING_FORMAT, s->all, s->d->rows, in);
}
/* The features from the past, in columns beside the inputs. */
static gf_status derive(state *s) {
    arena *a = s->a; size_t rows = s->d->rows, *order, i, j, k, high, longest = 0; uint64_t *keys = NULL; sequence q; double *times, *values, *wide; char *text; past_rows p; gf_status status; int periods = 0;
    if (s->c->series_count && !s->times) return GF_INVALID_ARGUMENT;
    if (!s->times || (s->classes && !s->c->series_count)) return GF_OK;
    NEW(s->derived, s->c->series_count ? s->c->series_count : MAX_LAGS+1); memset(s->derived, 0, (s->c->series_count ? s->c->series_count : MAX_LAGS+1)*sizeof *s->derived); NEW(s->sources, s->c->series_count ? s->c->series_count : 1);
    TOP(s->past, rows*(s->c->series_count ? s->c->series_count : MAX_LAGS+1)); high = a->high; TOP(order, rows); if (s->entity != NONE) { TOP(keys, rows); for (i = 0; i < rows; ++i) keys[i] = span_hash(trim(row_of(s, i)[s->entity])); }
    q.t = s->times; q.key = keys; order_rows(&q, order, rows);
    for (i = 0; i < s->c->series_count; ++i) {
        const gf_records_series *c = &s->c->series[i]; gf_series_feature *f = &s->derived[s->derived_count++]; size_t field = field_named(s->d, c->column); int window = c->kind >= GF_SERIES_MEAN;
        if (field == NONE || c->steps > 100000 || (window ? (c->steps == 0) == (c->period == 0) : !c->steps || c->period != 0)) return GF_INVALID_ARGUMENT;
        TRY(source_of(s, field, &f->source)); f->kind = c->kind; f->steps = c->steps; f->distance = c->period; if (c->period > 0) periods = 1;
        for (j = 0; j < i; ++j) if (!memcmp(&s->derived[j].source, &f->source, sizeof f->source) && s->derived[j].kind == f->kind && s->derived[j].steps == f->steps && s->derived[j].distance == f->distance) return GF_INVALID_ARGUMENT; /* twice */
    }
    if (!s->c->series_count) { TRY(season(s, &q, order)); if (s->derived_count) TRY(source_of(s, s->target, &k)); }
    if (!s->derived_count) { a->high = high; return GF_OK; }
    for (j = 0; j < s->source_count; ++j) if (s->sources[j].field != s->target && s->profiles[s->sources[j].field].longest > longest) longest = s->profiles[s->sources[j].field].longest;
    TOP(times, rows); TOP(values, rows*s->source_count); TOP(wide, WIDE); TOP(text, 3*longest+256);
    for (i = 0; i < rows; ++i) { times[i] = s->times[order[i]]; for (j = 0; j < s->source_count; ++j) { double *to = &values[i*s->source_count+j]; if (s->sources[j].field == s->target) { *to = s->targets[order[i]]; continue; } status = encode_input(&s->sources[j], row_of(s, order[i]), s->d->fields, to, wide, text, 3*longest+256); if (status == GF_INVALID_FORMAT || status == GF_INVALID_ARGUMENT) return cell_error(s, order[i], s->sources[j].field); if (status != GF_OK) return status; } }
    for (j = 0; j < s->derived_count; ++j) { const gf_series_feature *f = &s->derived[j]; size_t rows_ = f->steps+(f->kind == GF_SERIES_DIFFERENCE); if (rows_ > s->history_rows) s->history_rows = rows_; }
    p.times = times; p.values = values; p.rows = rows; p.sources = s->source_count; p.first = 0;
    for (i = k = 0; i < rows; ++i) { /* k rows of the entity are before the time of row i */
        if (i && keys && keys[order[i]] != keys[order[i-1]]) { p.first = i; k = 0; } while (times[p.first+k] < times[i]) ++k;
        for (j = 0; j < s->derived_count; ++j) { const gf_series_feature *f = &s->derived[j]; s->past[order[i]*s->derived_count+j] = derived_value(&p, k, f, times[i]); }
        if (periods) for (j = 0; j < s->derived_count; ++j) if (s->derived[j].distance > 0) { size_t inside = 0; while (inside < k && times[p.first+k-1-inside] >= times[i]-s->derived[j].distance) ++inside; if (2*inside+8 > s->history_rows) s->history_rows = 2*inside+8; }
    }
    a->high = high; return GF_OK;
}
static gf_status read_targets(state *s, const gf_label **labels) {
    arena *a = s->a; const gf_records *d = s->d; size_t i, k, high, rarest = 0, *counts; int numbers = 1; gf_text_span *v; gf_label *l; char *text; size_t total = 0;
    TOP(s->targets, d->rows); high = a->high; TOP(v, d->rows); *labels = NULL;
    for (i = 0; i < d->rows; ++i) { v[i] = trim(row_of(s, i)[s->target]); if (!v[i].length) return cell_error(s, i, s->target); if (numbers && gf_parse_float(v[i].data, v[i].length, &s->targets[i]) != GF_OK) { if (s->c->task == GF_RECORDS_REGRESSION) return cell_error(s, i, s->target); numbers = 0; } }
    k = span_unique(v, d->rows); if (s->c->task == GF_RECORDS_REGRESSION || (s->c->task == GF_RECORDS_DETECT && numbers && k > 20)) { a->high = high; return GF_OK; }
    if (k < 2) return GF_NO_LABELS;
    for (i = 0; i < k; ++i) total += v[i].length;
    NEW(l, k); NEW(text, total); TOP(counts, k); memset(counts, 0, k*sizeof *counts); for (i = 0, total = 0; i < k; ++i) { memcpy(text+total, v[i].data, v[i].length); l[i].data = text+total; l[i].length = v[i].length; total += v[i].length; }
    for (i = 0; i < d->rows; ++i) { gf_text_span x = trim(row_of(s, i)[s->target]); size_t lo = 0, hi = k; while (lo < hi) { size_t mid = lo+(hi-lo)/2; if (span_order(v[mid], x) < 0) lo = mid+1; else hi = mid; } s->targets[i] = (double)lo; ++counts[lo]; }
    for (i = 1; i < k; ++i) if (counts[i] < counts[rarest]) rarest = i;
    if (s->c->search.threshold) { /* the class to find is class 1 */
        size_t found = s->c->positive ? NONE : rarest; if (k != 2) return GF_INVALID_ARGUMENT;
        if (s->c->positive) for (i = 0; i < k; ++i) if (l[i].length == strlen(s->c->positive) && !memcmp(l[i].data, s->c->positive, l[i].length)) found = i;
        if (found == NONE) return GF_INVALID_ARGUMENT;
        if (!found) { gf_label tmp = l[0]; l[0] = l[1]; l[1] = tmp; for (i = 0; i < d->rows; ++i) s->targets[i] = 1-s->targets[i]; }
    }
    s->classes = k; *labels = l; a->high = high; return GF_OK;
}
static gf_status fit(state *s, gf_records_model *m) {
    arena *a = s->a; const gf_records *d = s->d; gf_records_report *r = s->r; size_t f, i, total = 0, largest = 0, width = 0, need, dates = 0, k, base, full, *groups, bound, count; gf_records_encoding *chosen; gf_records_input *inputs; gf_label *names; char *text; double *x; unsigned char *codes; gf_auto_data t; gf_status status;
    for (f = 0; f < d->fields; ++f) { size_t bytes = 0; for (i = 0; i < d->rows; ++i) bytes += row_of(s, i)[f].length; total += bytes; if (bytes > largest) largest = bytes; }
    for (f = 0, k = 0; f < d->fields; ++f) k += d->names[f].length;
    need = d->fields*(sizeof(profile)+sizeof(gf_records_input)+sizeof(gf_label)+64)+k+s->c->series_count*(sizeof(gf_records_input)+sizeof(gf_series_feature))+d->rows*(5+MAX_LAGS+7+2*s->c->series_count)*8+temporary(d->rows, largest)+total/4+65536; if (a->high-a->low < need) { r->needed = need; return GF_BUFFER_TOO_SMALL; }
    NEW(names, d->fields); NEW(text, k); for (f = 0, k = 0; f < d->fields; ++f) { memcpy(text+k, d->names[f].data, d->names[f].length); names[f].data = text+k; names[f].length = d->names[f].length; k += names[f].length; }
    m->names = names; m->field_count = d->fields; m->target = s->target; TRY(read_targets(s, &m->labels)); m->label_count = r->classes = s->classes;
    TOP(s->profiles, d->fields); memset(s->profiles, 0, d->fields*sizeof *s->profiles); TOP(chosen, d->fields); memset(chosen, 0, d->fields*sizeof *chosen);
    for (f = 0; f < d->fields; ++f) { size_t j; if (f == s->target) { r->columns[f].ignored = "the target"; continue; } if (f == s->weight) { r->columns[f].ignored = "the weight"; continue; }
        TRY(describe(s, f)); if (s->profiles[f].schema.kind == GF_SCHEMA_DATETIME && s->profiles[f].schema.datetime.include_date && !r->columns[f].missing && !s->c->time) { ++dates; s->time = f; }
        for (j = 0; j < s->c->ignore_count; ++j) if (field_named(d, s->c->ignore[j]) == f) { s->profiles[f].input = 0; r->columns[f].ignored = "left out by the caller"; } }
    if (dates > 1) s->time = NONE;
    if (s->time != NONE) { const gf_schema_column *schema = &s->profiles[s->time].schema; if (schema->kind != GF_SCHEMA_DATETIME && schema->kind != GF_SCHEMA_NUMBER) return GF_INVALID_ARGUMENT; TOP(s->times, d->rows); for (i = 0; i < d->rows; ++i) if (gf_records_time(schema, row_of(s, i)[s->time], &s->times[i]) != GF_OK) return cell_error(s, i, s->time); }
    if (s->weight != NONE) { TOP(s->weights, d->rows); for (i = 0; i < d->rows; ++i) { gf_text_span v = trim(row_of(s, i)[s->weight]); if (gf_parse_float(v.data, v.length, &s->weights[i]) != GF_OK || s->weights[i] < 0) return cell_error(s, i, s->weight); } }
    TOP(s->all, d->rows); for (i = 0; i < d->rows; ++i) s->all[i] = i;
    if (s->times) { sequence q; q.t = s->times; q.key = NULL; order_rows(&q, s->all, d->rows); }
    TRY(derive(s)); r->time_field = s->time;
    if (s->c->class_weight_count) { size_t j; if (!s->classes) return GF_INVALID_ARGUMENT; TOP(s->class_weights, s->classes); for (i = 0; i < s->classes; ++i) s->class_weights[i] = 1; for (j = 0; j < s->c->class_weight_count; ++j) { const gf_records_class_weight *w = &s->c->class_weights[j]; for (i = 0; i < s->classes && !(w->label && m->labels[i].length == strlen(w->label) && !memcmp(m->labels[i].data, w->label, m->labels[i].length)); ++i) {} if (i == s->classes) return GF_INVALID_ARGUMENT; s->class_weights[i] = w->weight; } }
    for (f = 0; f < d->fields; ++f) { const profile *p = &s->profiles[f]; size_t o, widest = 0; if (!p->input) continue; ++r->inputs; chosen[f] = p->options[0]; for (o = 0; o < p->option_count; ++o) { size_t w = option_width(s, p, &r->columns[f], p->options[o]); if (w > widest) widest = w; } width += widest; }
    if (!r->inputs) return GF_DIMENSION_MISMATCH;
    width += 2*(s->derived_count+1); if (s->c->search.forest) TRY(gf_auto_forest_bound(d->rows, width, s->classes, s->c->search.forest, &bound)); else bound = 0;
    if (!s->c->search.forest || !s->c->without_encoding_search) { size_t search; TRY(gf_auto_memory_bound(d->rows, width, s->classes ? s->classes : 1, 1, s->times != NULL, &s->c->search, &search)); if (search > bound) bound = search; TRY(gf_auto_settings_bound(d->rows, width, s->classes, &s->c->search, &search)); bound += search; }
    need = bound+d->rows*(width+8)*8+width+temporary(d->rows, largest)+4*total+65536; /* on top of what is in use */
    if (a->high-a->low < need) { r->needed = s->bytes-(a->high-a->low)+need; return GF_BUFFER_TOO_SMALL; }
    NEW(inputs, d->fields); if (!s->c->without_encoding_search) TRY(choose_encodings(s, chosen, inputs));
    TRY(encode_rows(s, chosen, s->all, d->rows, inputs, &count, &base, &full, &x, &codes));
    for (f = 0; f < d->fields; ++f) if (s->profiles[f].input) r->columns[f].encoding = chosen[f];
    m->inputs = inputs; m->input_count = count; m->time = s->time; m->entity = s->entity; m->group_count = count; if (s->time != NONE) { m->time_schema.kind = s->profiles[s->time].schema.kind; m->time_schema.datetime = s->profiles[s->time].schema.datetime; }
    NEW(groups, full); for (k = 0; k < count; ++k) for (i = 0; i < inputs[k].width; ++i) groups[inputs[k].at+i] = k;
    for (i = base; i < full; ++i) groups[i] = m->group_count++;
    if (s->derived_count) { m->sources = s->sources; m->source_count = s->source_count; m->derived = s->derived; m->derived_count = s->derived_count; m->history_rows = s->history_rows; }
    m->groups = groups; r->features = full;
    { double *y, *w = NULL, *times = NULL; signed char *constraints; TOP(constraints, full); TOP(y, d->rows); for (i = 0; i < d->rows; ++i) y[i] = s->targets[s->all[i]]; if (s->weights) { TOP(w, d->rows); for (i = 0; i < d->rows; ++i) w[i] = s->weights[s->all[i]]; } if (s->times) { TOP(times, d->rows); for (i = 0; i < d->rows; ++i) times[i] = s->times[s->all[i]]; }
      table(s, &t, x, d->rows, base, full, codes, inputs, count, constraints, y, w, times); TRY(gf_auto_fit(&t, &s->c->search, a->base+a->low, a->high-a->low, &m->model, &r->search)); }
    a->low += m->model.bytes; m->bytes = a->low; m->scratch_doubles = full+WIDE+m->model.scratch_doubles; return GF_OK;
}
gf_status gf_records_fit(const gf_records *d, const gf_records_config *c, void *memory, size_t bytes, gf_records_model *model, gf_records_report *report) {
    state s; arena a; gf_records_model m; gf_records_report r; gf_records_column *columns; size_t i; gf_status status;
    if (!d || !d->cells || !d->names || d->fields < 2 || d->rows < 10 || !c || !c->target || !memory || !model || !report || !report->columns || (c->ignore_count && !c->ignore) || (c->rule_count && !c->rules) || (c->series_count && !c->series) || c->series_count > GF_RECORDS_MAX_SERIES || (c->class_weight_count && !c->class_weights) || c->gap < 0 || isnan(c->gap)) return GF_INVALID_ARGUMENT;
    if (d->rows > SIZE_MAX/sizeof(gf_text_span)/d->fields) return GF_OVERFLOW;
    memset(&s, 0, sizeof s); memset(&m, 0, sizeof m); columns = report->columns; memset(&r, 0, sizeof r); memset(columns, 0, d->fields*sizeof *columns); r.columns = columns; r.error_row = r.error_field = r.time_field = NONE; r.search.winner = r.search.best = NONE;
    s.d = d; s.c = c; s.r = &r; s.a = &a; s.bytes = bytes; a.base = (unsigned char *)memory; a.low = 0; a.high = bytes/sizeof(unit)*sizeof(unit); s.dimensions = c->text_dimensions ? c->text_dimensions : 256; m.time = m.entity = NONE;
    s.target = field_named(d, c->target); s.weight = c->weight ? field_named(d, c->weight) : NONE; s.time = c->time && strcmp(c->time, "-") ? field_named(d, c->time) : NONE; s.entity = c->entity ? field_named(d, c->entity) : NONE;
    for (i = 0; i < c->series_count; ++i) if (!c->series[i].column || c->series[i].kind < GF_SERIES_LAG || c->series[i].kind > GF_SERIES_STD || !(c->series[i].period >= 0 && isfinite(c->series[i].period))) return GF_INVALID_ARGUMENT;
    if (s.target == NONE || (c->weight && s.weight == NONE) || (c->entity && s.entity == NONE) || (c->time && strcmp(c->time, "-") && s.time == NONE) || s.dimensions > 4096) return GF_INVALID_ARGUMENT;
    for (i = 0; i < c->ignore_count; ++i) if (field_named(d, c->ignore[i]) == NONE) return GF_INVALID_ARGUMENT;
    for (i = 0; i < c->rule_count; ++i) if (!c->rules[i].column || c->rules[i].monotone < -1 || c->rules[i].monotone > 1 || field_named(d, c->rules[i].column) == NONE || c->rules[i].encoding < GF_ENCODING_AUTO || c->rules[i].encoding > GF_ENCODING_TAGS) return GF_INVALID_ARGUMENT;
    status = fit(&s, &m); if (status == GF_OK) *model = m;
    if (status == GF_BUFFER_TOO_SMALL && r.needed <= bytes) r.needed = bytes < SIZE_MAX/2 ? bytes*2 : SIZE_MAX;
    *report = r; return status;
}
/* ---- use of a model ---- */
size_t gf_records_text_scratch(const gf_text_span *cells, size_t count) { size_t i, longest = 0; for (i = 0; i < count; ++i) if (cells[i].length > longest) longest = cells[i].length; return 3*longest+256; }
gf_status gf_records_history_memory(const gf_records_model *m, size_t entities, size_t *bytes) {
    size_t each; if (!m || !entities || !bytes) return GF_INVALID_ARGUMENT;
    if (m->source_count >= SIZE_MAX/64/(m->history_rows+1) || entities > SIZE_MAX/64/((m->source_count+1)*m->history_rows+4)) return GF_OVERFLOW;
    each = (m->source_count+1)*m->history_rows*8+8+2*sizeof(unit); *bytes = entities*each+5*sizeof(unit); return GF_OK;
}
gf_status gf_records_history_init(gf_records_history *h, const gf_records_model *m, size_t entities, void *memory, size_t bytes) {
    arena block, *a = &block; size_t need; gf_records_history n; gf_status status; if (!h || !memory) return GF_INVALID_ARGUMENT;
    TRY(gf_records_history_memory(m, entities, &need)); if (bytes < need) return GF_BUFFER_TOO_SMALL;
    a->base = (unsigned char *)memory; a->low = 0; a->high = bytes/sizeof(unit)*sizeof(unit); n.entities = entities; n.used = 0; n.rows = m->derived_count ? m->history_rows : 0; n.sources = m->source_count; NEW(n.keys, entities); NEW(n.counts, entities); NEW(n.first, entities); NEW(n.times, entities*n.rows); NEW(n.values, entities*n.rows*n.sources); *h = n; return GF_OK;
}
static size_t series_of(const gf_records_history *h, const gf_records_model *m, const gf_text_span *cells, uint64_t *key) { size_t i; *key = m->entity == NONE ? 0 : span_hash(trim(cells[m->entity])); for (i = 0; i < h->used && h->keys[i] != *key; ++i) {} return i; }
static int time_of(const gf_records_model *m, const gf_text_span *cells, double *t) { return m->time != NONE && cells[m->time].data && gf_records_time(&m->time_schema, cells[m->time], t) == GF_OK && isfinite(*t); }
gf_status gf_records_history_add(gf_records_history *h, const gf_records_model *m, const gf_text_span *cells, size_t count, double value) {
    uint64_t key; size_t i, j, at, n; double t, row[GF_RECORDS_MAX_SERIES], wide[WIDE], *times, *values; char text[1024]; gf_status status; if (!h || !m || !cells || !isfinite(value)) return GF_INVALID_ARGUMENT;
    if (count != m->field_count) return GF_DIMENSION_MISMATCH;
    if (!h->rows) return GF_OK;
    if (h->sources != m->source_count || h->sources > GF_RECORDS_MAX_SERIES) return GF_DIMENSION_MISMATCH;
    if (!time_of(m, cells, &t)) return GF_INVALID_FORMAT;
    for (j = 0; j < h->sources; ++j) { const gf_records_input *in = &m->sources[j]; if (in->field == m->target) { row[j] = value; continue; } if (!cells[in->field].data) return GF_INVALID_ARGUMENT; if (3*cells[in->field].length+256 > sizeof text) return GF_INVALID_FORMAT; TRY(encode_input(in, cells, count, &row[j], wide, text, sizeof text)); }
    i = series_of(h, m, cells, &key); if (i == h->used) { if (i == h->entities) return GF_BUFFER_TOO_SMALL; h->keys[i] = key; h->counts[i] = h->first[i] = 0; ++h->used; }
    times = h->times+i*h->rows; values = h->values+i*h->rows*h->sources; n = h->counts[i];
#define AT(k) ((h->first[i]+(k))%h->rows)
    if (n == h->rows) { if (times[AT(0)] > t) return GF_OK; /* older than all that is kept */ h->first[i] = AT(1); --n; }
    for (at = n; at && times[AT(at-1)] > t; --at) { times[AT(at)] = times[AT(at-1)]; memcpy(values+AT(at)*h->sources, values+AT(at-1)*h->sources, h->sources*sizeof *values); }
    times[AT(at)] = t; memcpy(values+AT(at)*h->sources, row, h->sources*sizeof *row); h->counts[i] = n+1; return GF_OK;
}
static gf_status features_of(const gf_records_model *m, const gf_records_history *h, const gf_text_span *cells, size_t count, double *x, double *wide, char *text, size_t nt) {
    size_t i, at = 0; gf_status status; if (count != m->field_count) return GF_DIMENSION_MISMATCH;
    if (nt < gf_records_text_scratch(cells, count)) return GF_BUFFER_TOO_SMALL;
    for (i = 0; i < count; ++i) if (!cells[i].data) return GF_INVALID_ARGUMENT;
    for (i = 0; i < m->input_count; ++i) { TRY(encode_input(&m->inputs[i], cells, count, x+m->inputs[i].at, wide, text, nt)); at = m->inputs[i].at+m->inputs[i].width; }
    if (m->derived_count) {
        past_rows p; size_t n = 0; uint64_t key; double t = 0; memset(&p, 0, sizeof p);
        if (h && h->rows && h->sources == m->source_count && time_of(m, cells, &t)) { i = series_of(h, m, cells, &key); if (i < h->used) { size_t lo = 0, hi = h->counts[i]; p.times = h->times+i*h->rows; p.values = h->values+i*h->rows*h->sources; p.rows = h->rows; p.first = h->first[i]; p.count = hi; p.sources = h->sources; while (lo < hi) { size_t mid = lo+(hi-lo)/2; if (p.times[(p.first+mid)%p.rows] < t) lo = mid+1; else hi = mid; } n = lo; } }
        for (i = 0; i < m->derived_count; ++i) x[at++] = n ? derived_value(&p, n, &m->derived[i], t) : NAN;
    }
    return GF_OK;
}
#undef AT
gf_status gf_records_features(const gf_records_model *m, const gf_records_history *h, const gf_text_span *cells, size_t count, double *x, size_t nx, double *scratch, size_t n, char *text, size_t nt) {
    if (!m || !cells || !x || !scratch || !text) return GF_INVALID_ARGUMENT;
    if (nx != m->model.features) return GF_DIMENSION_MISMATCH;
    return n < WIDE ? GF_BUFFER_TOO_SMALL : features_of(m, h, cells, count, x, scratch, text, nt);
}
static gf_records_prediction described(const gf_records_model *m, const double *scores, size_t label) {
    gf_records_prediction p; memset(&p, 0, sizeof p); p.value = p.low = p.high = scores[label]; p.class_index = label; if (m->label_count) p.label = m->labels[label]; return p;
}
gf_status gf_records_predict(const gf_records_model *m, const gf_records_history *h, const gf_text_span *cells, size_t count, double *scores, size_t ns, gf_records_prediction *out, double *scratch, size_t n, char *text, size_t nt) {
    size_t label = 0; gf_status status; if (!m || !cells || !scores || !out || !scratch || !text) return GF_INVALID_ARGUMENT;
    if (n < m->scratch_doubles) return GF_BUFFER_TOO_SMALL;
    TRY(features_of(m, h, cells, count, scratch, scratch+m->model.features, text, nt));
    if (!m->label_count) {
        gf_prediction_interval v; gf_records_prediction p; if (ns != 1) return GF_DIMENSION_MISMATCH;
        TRY(gf_auto_predict_interval(&m->model, scratch, m->model.features, &v, scratch+m->model.features+WIDE, n-m->model.features-WIDE));
        memset(&p, 0, sizeof p); p.value = *scores = v.value; p.low = v.low; p.high = v.high; p.has_interval = m->model.has_interval; *out = p; return GF_OK;
    }
    TRY(gf_auto_predict(&m->model, scratch, m->model.features, scores, ns, &label, scratch+m->model.features+WIDE, n-m->model.features-WIDE));
    *out = described(m, scores, label); return GF_OK;
}
gf_status gf_records_learn(gf_records_model *m, const gf_records_history *h, const gf_text_span *cells, size_t count, double weight, double *scores, size_t ns, gf_records_prediction *out, size_t *replaced, double *scratch, size_t n, char *text, size_t nt) {
    size_t label = 0; double y; gf_status status; if (!m || !cells || !scores || !out || !scratch || !text) return GF_INVALID_ARGUMENT;
    if (n < m->scratch_doubles) return GF_BUFFER_TOO_SMALL;
    TRY(gf_records_target(m, cells, count, &y)); TRY(features_of(m, h, cells, count, scratch, scratch+m->model.features, text, nt));
    TRY(gf_auto_learn(&m->model, scratch, m->model.features, y, weight, scores, ns, &label, replaced, scratch+m->model.features+WIDE, n-m->model.features-WIDE));
    *out = described(m, scores, label); return GF_OK;
}
gf_status gf_records_explain_scratch(const gf_records_model *m, size_t *doubles) { size_t n; gf_status status; if (!m || !doubles) return GF_INVALID_ARGUMENT; TRY(gf_auto_explain_scratch(&m->model, m->group_count, &n)); *doubles = n+m->model.features+WIDE; return GF_OK; }
gf_status gf_records_explain(const gf_records_model *m, const gf_records_history *h, const gf_text_span *cells, size_t count, size_t label, gf_auto_explanation *out, double *phi, size_t np, double *scratch, size_t n, char *text, size_t nt) {
    size_t need; gf_status status; if (!m || !cells || !out || !phi || !scratch || !text) return GF_INVALID_ARGUMENT;
    if (np != m->group_count) return GF_DIMENSION_MISMATCH;
    TRY(gf_records_explain_scratch(m, &need)); if (n < need) return GF_BUFFER_TOO_SMALL;
    TRY(features_of(m, h, cells, count, scratch, scratch+m->model.features, text, nt));
    return gf_auto_explain(&m->model, scratch, m->model.features, label, m->groups, m->group_count, out, phi, scratch+m->model.features+WIDE, n-m->model.features-WIDE);
}
gf_status gf_records_group(const gf_records_model *m, size_t g, size_t *field, const gf_series_feature **derived) {
    if (!m || !field || !derived || g >= m->group_count) return GF_INVALID_ARGUMENT;
    *derived = NULL; if (g < m->input_count) { *field = m->inputs[g].field; return GF_OK; }
    *derived = &m->derived[g-m->input_count]; *field = m->sources[(*derived)->source].field; return GF_OK;
}
size_t gf_records_group_name(const gf_records_model *m, size_t g, char *out, size_t capacity) {
    static const char *const kinds[] = {"lag", "change", "mean", "min", "max", "std"}, *const units[] = {"d", "h", "m", "s"}; static const double seconds[] = {86400, 3600, 60, 1}; const gf_series_feature *f; size_t field, i = 0, length, used; char tail[64]; int n = 0;
    if (gf_records_group(m, g, &field, &f) != GF_OK || (!out && capacity)) return 0;
    if (f) { if (f->steps) n = snprintf(tail, sizeof tail, " %s %lu", kinds[f->kind], (unsigned long)f->steps); else if (m->time_schema.kind == GF_SCHEMA_NUMBER) n = snprintf(tail, sizeof tail, " %s %.6gt", kinds[f->kind], f->distance); else { while (i < 3 && fmod(f->distance, seconds[i]) != 0) ++i; n = snprintf(tail, sizeof tail, " %s %.6g%s", kinds[f->kind], f->distance/seconds[i], units[i]); } }
    length = m->names[field].length; used = length < capacity ? length : capacity ? capacity-1 : 0; if (used) memcpy(out, m->names[field].data, used);
    for (i = 0; i < (size_t)n; ++i) if (used+1 < capacity) out[used++] = tail[i];
    if (capacity) out[used] = '\0';
    return length+(size_t)n;
}
gf_status gf_records_target(const gf_records_model *m, const gf_text_span *cells, size_t count, double *value) {
    gf_text_span v; size_t i; if (!m || !cells || !value) return GF_INVALID_ARGUMENT;
    if (count != m->field_count) return GF_DIMENSION_MISMATCH;
    v = trim(cells[m->target]); if (!m->label_count) return gf_parse_float(v.data, v.length, value);
    for (i = 0; i < m->label_count; ++i) if (m->labels[i].length == v.length && !memcmp(m->labels[i].data, v.data, v.length)) { *value = (double)i; return GF_OK; }
    return GF_INVALID_FORMAT;
}
typedef struct { const gf_records_model *m; const gf_records *d; gf_text_span *row; double *scratch; size_t n; char *text; size_t nt; } importance_run;
static gf_status importance_score(size_t feature, const size_t *order, size_t rows, void *user, double *score) {
    importance_run *u = (importance_run *)user; const gf_records_model *m = u->m; size_t i, k = m->label_count ? m->label_count : 1; double sum = 0; gf_status status;
    for (i = 0; i < rows; ++i) { double y; gf_records_prediction p; memcpy(u->row, u->d->cells+i*u->d->fields, u->d->fields*sizeof *u->row); TRY(gf_records_target(m, u->row, u->d->fields, &y)); if (order) { size_t f = m->inputs[feature].field; u->row[f] = u->d->cells[order[i]*u->d->fields+f]; }
        TRY(gf_records_predict(m, NULL, u->row, u->d->fields, u->scratch, k, &p, u->scratch+k, u->n-k, u->text, u->nt)); sum += m->label_count ? (double)p.class_index == y : (p.value-y)*(p.value-y); }
    *score = m->label_count ? sum/(double)rows : sqrt(sum/(double)rows); return GF_OK;
}
gf_status gf_records_importance(const gf_records_model *m, const gf_records *d, size_t repeats, uint64_t seed, gf_importance *result, double *drops, size_t *indices, gf_text_span *row, double *scratch, size_t n, char *text, size_t nt) {
    importance_run u; if (!m || !d || !d->cells || !d->rows || !result || !drops || !indices || !row || !scratch || !text) return GF_INVALID_ARGUMENT;
    if (d->fields != m->field_count) return GF_DIMENSION_MISMATCH;
    if (n < m->scratch_doubles+(m->label_count ? m->label_count : 1)) return GF_BUFFER_TOO_SMALL;
    u.m = m; u.d = d; u.row = row; u.scratch = scratch; u.n = n; u.text = text; u.nt = nt; if (!repeats) repeats = 5;
    return gf_permutation_importance(m->input_count, d->rows, repeats, m->label_count > 0, seed, importance_score, &u, result, m->input_count, drops, m->input_count*repeats, indices, d->rows);
}
/* ---- ONNX ---- */
static gf_status counted_name(arena *a, const char *prefix, size_t index, gf_label *to) { char *text; int n; NEW(text, 32); n = snprintf(text, 32, "%s%lu", prefix, (unsigned long)index); to->data = text; to->length = (size_t)n; return GF_OK; }
static gf_status copied(arena *a, gf_label from, gf_label *to) { char *text; NEW(text, from.length+1); if (from.length) memcpy(text, from.data, from.length); to->data = text; to->length = from.length; return GF_OK; }
gf_status gf_records_onnx_write(const gf_records_model *m, void *memory, size_t bytes, void *output, size_t capacity, size_t *written) {
    arena block, *a = &block; gf_label *features; gf_onnx_categories *categories; gf_onnx_names names; size_t i, j, n; if (!m || !memory || !written) return GF_INVALID_ARGUMENT;
    a->base = (unsigned char *)memory; a->low = 0; a->high = bytes/sizeof(unit)*sizeof(unit); n = m->model.features; memset(&names, 0, sizeof names);
    for (i = 0; i < m->input_count; ++i) { const gf_records_input *in = &m->inputs[i]; if (in->width != 1 || (in->encoding != GF_ENCODING_CATEGORIES && in->schema.kind != GF_SCHEMA_NUMBER && in->schema.kind != GF_SCHEMA_FORMATTED_NUMBER)) return GF_INVALID_FORMAT; }
    NEW(features, n); NEW(categories, n); memset(categories, 0, n*sizeof *categories);
    for (i = 0; i < m->input_count; ++i) { const gf_records_input *in = &m->inputs[i]; features[i] = m->names[in->field]; if (in->encoding == GF_ENCODING_CATEGORIES) { const gf_dictionary *d = &in->parts[0]; gf_label *values; NEW(values, d->count); for (j = 0; j < d->count; ++j) { values[j].data = d->text+d->entries[j].offset; values[j].length = d->entries[j].length; } categories[i].values = values; categories[i].count = d->count; } }
    for (; i < n; ++i) { size_t length = gf_records_group_name(m, m->groups[i], NULL, 0); char *text; NEW(text, length+1); gf_records_group_name(m, m->groups[i], text, length+1); features[i].data = text; features[i].length = length; }
    names.features = features; names.feature_count = n; names.labels = m->labels; names.label_count = m->label_count; names.target = m->names[m->target]; names.categories = categories; return gf_onnx_auto_write(&m->model, &names, output, capacity, written);
}
/* Codes are the positions in the dictionary of an input. */
static gf_status import_categories(arena *a, const gf_onnx_categories *from, gf_records_input *in) {
    gf_dictionary *d = &in->parts[0]; gf_dictionary_entry *entries; char *text; size_t i, total = 0; if (from->count > WIDE-1) return GF_INVALID_FORMAT;
    for (i = 0; i < from->count; ++i) total += from->values[i].length;
    NEW(entries, from->count); NEW(text, total+1); for (i = total = 0; i < from->count; ++i) { memcpy(text+total, from->values[i].data, from->values[i].length); entries[i].offset = total; entries[i].length = from->values[i].length; total += from->values[i].length; }
    memset(d, 0, sizeof *d); d->mode = GF_DICTIONARY_WHOLE; d->entries = entries; d->text = text; d->count = from->count; d->text_length = total; in->encoding = GF_ENCODING_CATEGORIES; return GF_OK;
}
gf_status gf_records_import(const gf_onnx_model *o, const gf_label *names, const gf_records *background, void *memory, size_t bytes, gf_records_model *result) {
    static const gf_label target = {"target", 6}; arena block, *a = &block; gf_records_model m; gf_auto_member *member; gf_records_input *inputs; gf_label *own, *labels; size_t n, i, j, *groups, *codes; double *fill, *mean, *factor, *average; unsigned char *indicator; gf_status status;
    if (!o || !o->inputs || !memory || !result || (background && (!background->cells || !background->rows))) return GF_INVALID_ARGUMENT;
    n = o->inputs; if (background && background->fields != n+1) return GF_DIMENSION_MISMATCH;
    if (o->kind == GF_ONNX_NETWORK && ((!o->classes && o->outputs != 1) || o->categories)) return GF_INVALID_FORMAT; /* several values, or codes as numbers */
    a->base = (unsigned char *)memory; a->low = 0; a->high = bytes/sizeof(unit)*sizeof(unit); memset(&m, 0, sizeof m);
    NEW(own, n+1);
    for (i = 0; i <= n; ++i) {
        if (names) TRY(copied(a, names[i], &own[i])); else if (i == n) TRY(copied(a, o->target.length ? o->target : target, &own[i])); else if (o->features) TRY(copied(a, o->features[i], &own[i])); else TRY(counted_name(a, "x", i, &own[i]));
        if (!own[i].length) return GF_INVALID_ARGUMENT;
        for (j = 0; j < i; ++j) if (own[j].length == own[i].length && !memcmp(own[j].data, own[i].data, own[i].length)) return GF_INVALID_ARGUMENT; }
    if (o->classes) { NEW(labels, o->classes); for (i = 0; i < o->classes; ++i) if (o->labels) TRY(copied(a, o->labels[i], &labels[i])); else TRY(counted_name(a, "", i, &labels[i])); m.labels = labels; m.label_count = o->classes; }
    NEW(inputs, n); memset(inputs, 0, n*sizeof *inputs); NEW(groups, n); for (i = 0; i < n; ++i) { inputs[i].field = inputs[i].at = groups[i] = i; inputs[i].encoding = GF_ENCODING_NUMBER; if (o->categories && o->categories[i].count) TRY(import_categories(a, &o->categories[i], &inputs[i])); TRY(gf_records_bind(&inputs[i])); }
    m.names = own; m.field_count = n+1; m.target = n; m.time = m.entity = NONE; m.inputs = inputs; m.input_count = m.group_count = n; m.groups = groups;
    NEW(fill, n); NEW(mean, n); NEW(factor, n); NEW(codes, n); NEW(indicator, n); NEW(average, n); memset(fill, 0, n*sizeof *fill); memset(mean, 0, n*sizeof *mean); memset(codes, 0, n*sizeof *codes); memset(indicator, 0, n); for (i = 0; i < n; ++i) { factor[i] = 1; average[i] = inputs[i].encoding == GF_ENCODING_CATEGORIES ? NAN : 0; }
    member = m.model.members; m.model.features = n; m.model.classes = o->classes; m.model.member_count = 1; member->inputs = member->width = n; member->fill = fill; member->mean = mean; member->factor = factor; member->codes = codes; member->indicator = indicator; member->average = average; member->target_scale = 1;
    if (o->kind == GF_ONNX_TREES) { member->learner = GF_AUTO_TREES; member->native = 1; member->trees = o->trees; } else { member->learner = GF_AUTO_NETWORK; member->network = o->network; }
    m.model.calibrated = o->calibrated; m.model.calibration = o->calibration; m.model.has_threshold = o->has_threshold; m.model.threshold = o->threshold;
    m.model.scratch_doubles = gf_auto_member_scratch(member)+2*(o->classes ? o->classes : 1); m.scratch_doubles = n+WIDE+m.model.scratch_doubles;
    if (background) for (j = 0; j < n; ++j) { size_t seen = 0; double sum = 0, v; if (isnan(average[j])) continue; for (i = 0; i < background->rows; ++i) { gf_text_span c = trim(background->cells[i*(n+1)+j]); int missing; TRY(gf_text_is_missing_utf8(c.data, c.length, &missing)); if (missing) continue; TRY(gf_parse_float(c.data, c.length, &v)); sum += (v-sum)/(double)++seen; } average[j] = fill[j] = sum; }
    m.model.bytes = m.bytes = a->low; *result = m; return GF_OK;
}
