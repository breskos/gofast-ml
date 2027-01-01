/* SPDX-License-Identifier: Apache-2.0 */
/* Files, CSV, JSON records, options and predictions of the gofast command. */
#define _POSIX_C_SOURCE 200809L
#include "cli.h"
#include "gofast/csv.h"
#include "gofast/datetime.h"
#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <time.h>
void *need(size_t count, size_t size) { void *p = calloc(count ? count : 1, size ? size : 1); if (!p) { fputs("gofast: out of memory\n", stderr); exit(2); } return p; }
int fail(const char *format, ...) { va_list v; va_start(v, format); fputs("gofast: ", stderr); vfprintf(stderr, format, v); fputc('\n', stderr); va_end(v); return 2; }
double seconds(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec+1e-9*(double)t.tv_nsec; }
char *read_all(const char *path, size_t *size) {
    FILE *f = strcmp(path, "-") ? fopen(path, "rb") : stdin; size_t n = 0, capacity = 65536, got; char *data;
    if (!f) { fail("%s: %s", path, strerror(errno)); return NULL; }
    data = need(capacity+1, 1); while ((got = fread(data+n, 1, capacity-n, f)) > 0) { n += got; if (n == capacity) { char *more = realloc(data, 2*capacity+1); if (!more) { free(data); fail("%s: out of memory", path); if (f != stdin) fclose(f); return NULL; } data = more; capacity *= 2; } }
    if (ferror(f)) { fail("%s: %s", path, strerror(errno)); free(data); data = NULL; } else data[n] = 0;
    if (f != stdin) fclose(f);
    *size = n; return data;
}
int write_all(const char *path, const void *data, size_t size) {
    size_t n = strlen(path); char *temporary = need(n+5, 1); FILE *f; int ok; memcpy(temporary, path, n); memcpy(temporary+n, ".tmp", 5);
    f = fopen(temporary, "wb"); if (!f) { free(temporary); return fail("%s: %s", path, strerror(errno)); }
    ok = fwrite(data, 1, size, f) == size; ok = fclose(f) == 0 && ok; ok = ok && rename(temporary, path) == 0; if (!ok) { remove(temporary); free(temporary); return fail("%s: %s", path, strerror(errno)); }
    free(temporary); return 0;
}
gf_text_span span(const char *text) { gf_text_span s; s.data = text; s.length = strlen(text); return s; }
int same_span(gf_text_span a, gf_text_span b) { return a.length == b.length && (!a.length || !memcmp(a.data, b.data, a.length)); }
size_t column(const csv_table *t, const char *name) { size_t i; for (i = 0; i < t->fields; ++i) if (same_span(t->names[i], span(name))) return i; return SIZE_MAX; }
void free_table(csv_table *t) { free(t->cells); free(t->names); free(t->lines); free(t->text); memset(t, 0, sizeof *t); }
int read_csv(const char *path, char comma, csv_table *t) {
    size_t size, at = 0, used = 0, capacity = 1024, n, i, line = 1, seen = 0; char *data = read_all(path, &size), *start; gf_csv_field fields[4096]; gf_status status; memset(t, 0, sizeof *t); if (!data) return 2;
    start = data; if (size >= 3 && !memcmp(data, "\xef\xbb\xbf", 3)) at = seen = 3; /* byte order mark */
    t->text = need(size+1, 1);
    for (;;) {
        size_t before = at; status = gf_csv_next(start, size, &at, comma, t->text+used, size-used, fields, 4096, &n); for (; seen < before; ++seen) line += start[seen] == '\n';
        while (seen < size && (start[seen] == '\n' || start[seen] == '\r')) { line += start[seen] == '\n'; ++seen; }
        if (status == GF_END) break;
        if (status != GF_OK) { free(data); free_table(t); return fail("%s: line %zu: %s", path, line, status == GF_INVALID_FORMAT ? "a quote is not closed or in the wrong place" : gf_status_string(status)); }
        if (!t->names) { t->fields = n; t->names = need(n, sizeof *t->names); t->cells = need(capacity*n, sizeof *t->cells); t->lines = need(capacity, sizeof *t->lines); }
        else { if (n != t->fields) { size_t want = t->fields; free(data); free_table(t); return fail("%s: line %zu has %zu fields, the header has %zu", path, line, n, want); }
            if (t->rows == capacity) { void *cells = realloc(t->cells, 2*capacity*n*sizeof *t->cells), *lines; if (cells) t->cells = cells; lines = realloc(t->lines, 2*capacity*sizeof *t->lines); if (lines) t->lines = lines; if (!cells || !lines) { free(data); free_table(t); return fail("%s: out of memory", path); } capacity *= 2; } }
        for (i = 0; i < n; ++i) { gf_text_span s; s.data = t->text+used+fields[i].offset; s.length = fields[i].length; if (!t->rows && !t->lines[0]) { while (s.length && (*s.data == ' ' || *s.data == '\t')) { ++s.data; --s.length; } while (s.length && s.data[s.length-1] == ' ') --s.length; t->names[i] = s; } else t->cells[t->rows*n+i] = s; }
        if (t->lines[0]) { t->lines[t->rows++] = line; if (t->rows < capacity) t->lines[t->rows] = 1; } else t->lines[0] = 1;
        used += fields[n-1].offset+fields[n-1].length;
    }
    free(data); if (!t->fields) { free_table(t); return fail("%s: the file is empty", path); }
    for (i = 0; i < t->fields; ++i) for (n = 0; n < i; ++n) if (same_span(t->names[i], t->names[n])) { int length = (int)t->names[i].length; fail("%s: the column \"%.*s\" occurs twice", path, length, t->names[i].data); free_table(t); return 2; }
    return 0;
}
int read_model(const char *path, model_file *f) {
    size_t size, bytes; char *data = read_all(path, &size); gf_status status; memset(f, 0, sizeof *f); if (!data) return 2;
    status = gf_records_open(data, size, &bytes); if (status == GF_OK) { f->memory = need(bytes, 1); status = gf_records_read(data, size, f->memory, bytes, &f->model); }
    free(data); f->file_bytes = size; if (status != GF_OK) { free(f->memory); return fail("%s is not a model file of gofast, or it is damaged", path); } return 0;
}
int write_model(const char *path, const gf_records_model *m, size_t *bytes) {
    size_t n; void *data; int result; if (gf_records_size(m, &n) != GF_OK) return fail("the model cannot be saved");
    data = need(n, 1); if (gf_records_write(m, data, n, &n) != GF_OK) { free(data); return fail("the model cannot be saved"); }
    result = write_all(path, data, n); free(data); if (bytes) *bytes = n; return result;
}
int align_table(const csv_table *t, const gf_records_model *m, int target, gf_text_span **out) {
    size_t *from = need(m->field_count, sizeof *from), f, i, k; gf_text_span *cells;
    for (f = 0; f < m->field_count; ++f) { int wanted = f == m->target ? target : m->entity == f || (m->derived_count && m->time == f); for (k = 0; k < m->input_count; ++k) wanted = wanted || m->inputs[k].field == f;
        for (i = 0; i < t->fields; ++i) if (t->names[i].length == m->names[f].length && !memcmp(t->names[i].data, m->names[f].data, m->names[f].length)) break;
        if (i == t->fields) { if (wanted) { free(from); return fail("the data has no column \"%.*s\", which the model needs", (int)m->names[f].length, m->names[f].data); } from[f] = SIZE_MAX; } else from[f] = i; }
    cells = need(t->rows*m->field_count, sizeof *cells); for (i = 0; i < t->rows; ++i) for (f = 0; f < m->field_count; ++f) cells[i*m->field_count+f] = from[f] == SIZE_MAX ? span("") : t->cells[i*t->fields+from[f]];
    free(from); *out = cells; return 0;
}
/* ---- JSON ---- */
typedef struct { const char *s; size_t n, at; } json;
static void skip(json *j) { while (j->at < j->n && strchr(" \t\r\n", j->s[j->at]) && j->s[j->at]) ++j->at; }
static int eat(json *j, char c) { skip(j); if (j->at < j->n && j->s[j->at] == c) { ++j->at; return 1; } return 0; }
static int hex4(json *j, unsigned *v) { int i; *v = 0; if (j->n-j->at < 4) return 0; for (i = 0; i < 4; ++i) { char c = j->s[j->at++]; int d = c >= '0' && c <= '9' ? c-'0' : c >= 'a' && c <= 'f' ? c-'a'+10 : c >= 'A' && c <= 'F' ? c-'A'+10 : -1; if (d < 0) return 0; *v = *v*16+(unsigned)d; } return 1; }
static size_t utf8(unsigned c, char *o) { if (c < 128) { o[0] = (char)c; return 1; } if (c < 2048) { o[0] = (char)(192|c>>6); o[1] = (char)(128|(c&63)); return 2; } if (c < 65536) { o[0] = (char)(224|c>>12); o[1] = (char)(128|(c>>6&63)); o[2] = (char)(128|(c&63)); return 3; } o[0] = (char)(240|c>>18); o[1] = (char)(128|(c>>12&63)); o[2] = (char)(128|(c>>6&63)); o[3] = (char)(128|(c&63)); return 4; }
/* Decodes a string to out, which has room for the source text. */
static int text_of(json *j, char *out, size_t *length) {
    size_t n = 0; if (!eat(j, '"')) return 0;
    while (j->at < j->n) { char c = j->s[j->at++]; if (c == '"') { *length = n; return 1; } if ((unsigned char)c < 32) return 0;
        if (c == '\\') { unsigned v, w; if (j->at == j->n) return 0; c = j->s[j->at++]; if (c == 'u') { if (!hex4(j, &v)) return 0; if (v >= 0xd800 && v < 0xdc00) { if (j->n-j->at < 6 || j->s[j->at] != '\\' || j->s[j->at+1] != 'u') return 0; j->at += 2; if (!hex4(j, &w) || w < 0xdc00 || w > 0xdfff) return 0; v = 65536+((v-0xd800)<<10)+(w-0xdc00); } else if (v >= 0xdc00 && v < 0xe000) return 0; n += utf8(v, out+n); continue; }
            { const char *from = "\"\\/bfnrt", *at = strchr(from, c); if (!c || !at) return 0; c = "\"\\/\b\f\n\r\t"[at-from]; } }
        out[n++] = c; }
    return 0;
}
/* A value as text: strings decoded, everything else as written, null empty. */
static int value_of(json *j, char *out, size_t *length) {
    size_t start; int depth = 0; skip(j); if (j->at < j->n && j->s[j->at] == '"') return text_of(j, out, length);
    for (start = j->at; j->at < j->n; ++j->at) { char c = j->s[j->at]; if (c == '"') { size_t n; char *waste = need(j->n-j->at+4, 1); int ok = text_of(j, waste, &n); free(waste); if (!ok) return 0; --j->at; continue; } if (c == '[' || c == '{') { if (++depth > 32) return 0; } else if (c == ']' || c == '}') { if (!depth) break; --depth; } else if (c == ',' && !depth) break; }
    *length = j->at-start; while (*length && strchr(" \t\r\n", j->s[start+*length-1])) --*length;
    if (!*length || depth) return 0;
    if (*length == 4 && !memcmp(j->s+start, "null", 4)) { *length = 0; return 1; }
    memcpy(out, j->s+start, *length); return 1;
}
static int object_of(json *j, const gf_records_model *m, gf_text_span *cells, char **store, char *error, size_t ne) {
    size_t f, n; if (!eat(j, '{')) { snprintf(error, ne, "a record has to be a JSON object"); return 0; }
    for (f = 0; f < m->field_count; ++f) cells[f] = span("");
    if (eat(j, '}')) return 1;
    do { char *key = *store; if (!text_of(j, key, &n) || !eat(j, ':')) { snprintf(error, ne, "damaged JSON near byte %zu", j->at); return 0; }
        for (f = 0; f < m->field_count; ++f) if (m->names[f].length == n && !memcmp(m->names[f].data, key, n)) break;
        if (!value_of(j, *store, &n)) { snprintf(error, ne, "damaged JSON near byte %zu", j->at); return 0; }
        if (f < m->field_count) { cells[f].data = *store; cells[f].length = n; *store += n; } } while (eat(j, ','));
    if (!eat(j, '}')) { snprintf(error, ne, "damaged JSON near byte %zu", j->at); return 0; }
    return 1;
}
int parse_records(const char *text, size_t size, const gf_records_model *m, json_records *r) {
    json j; char *store; size_t capacity = 16; int array = 0, wrapped = 0; memset(r, 0, sizeof *r); j.s = text; j.n = size; j.at = 0; store = r->text = need(2*size+16, 1); r->cells = need(capacity*m->field_count, sizeof *r->cells);
    { json look = j; size_t n; if (eat(&look, '{') && text_of(&look, store, &n) && n == 7 && !memcmp(store, "records", 7) && eat(&look, ':') && eat(&look, '[')) { array = wrapped = 1; j = look; } else array = eat(&j, '['); }
    r->batch = array; if (array && eat(&j, ']')) { snprintf(r->error, sizeof r->error, "no records"); return 0; }
    do { if (r->rows == capacity) { void *more = realloc(r->cells, 2*capacity*m->field_count*sizeof *r->cells); if (!more) { snprintf(r->error, sizeof r->error, "out of memory"); return 0; } r->cells = more; capacity *= 2; }
        if (!object_of(&j, m, r->cells+r->rows*m->field_count, &store, r->error, sizeof r->error)) return 0;
        ++r->rows; } while (array && eat(&j, ','));
    if ((array && !eat(&j, ']')) || (wrapped && !eat(&j, '}'))) { snprintf(r->error, sizeof r->error, "damaged JSON near byte %zu", j.at); return 0; }
    skip(&j); if (j.at != j.n) { snprintf(r->error, sizeof r->error, "more text after the JSON"); return 0; }
    return 1;
}
int json_value(const char *text, size_t size, const char *key, char *out, size_t capacity) {
    json j; char *store = need(size+16, 1); size_t n; int found = 0; j.s = text; j.n = size; j.at = 0;
    if (eat(&j, '{')) do { int match; if (!text_of(&j, store, &n)) break; match = n == strlen(key) && !memcmp(store, key, n); if (!eat(&j, ':') || !value_of(&j, store, &n)) break; if (match && n < capacity) { memcpy(out, store, n); out[n] = 0; found = 1; } } while (eat(&j, ','));
    free(store); return found;
}
/* ---- predictions ---- */
double *scratch_for(const gf_records_model *m, size_t *count) { size_t n; if (gf_records_explain_scratch(m, &n) != GF_OK || n < m->scratch_doubles) n = m->scratch_doubles; *count = n; return need(n, sizeof(double)); }
void free_predictions(prediction_set *s) { free(s->p); free(s->scores); free(s->truth); memset(s, 0, sizeof *s); }
typedef struct { double time; size_t row; } moment;
static int by_time(const void *a, const void *b) { const moment *x = a, *y = b; return x->time < y->time ? -1 : x->time > y->time ? 1 : x->row < y->row ? -1 : x->row > y->row; }
static int time_of(const gf_records_model *m, const gf_text_span *row, double *t) {
    gf_text_span c = row[m->time]; while (c.length && *c.data == ' ') { ++c.data; --c.length; } while (c.length && c.data[c.length-1] == ' ') --c.length;
    if (m->time_schema.kind == GF_SCHEMA_DATETIME) { gf_datetime d; if (gf_datetime_parse(c.data, c.length, m->time_schema.datetime.format, &d) != GF_OK) return 0; *t = d.unix_seconds; return 1; }
    return gf_parse_float(c.data, c.length, t) == GF_OK;
}
int predict_all(const gf_records_model *m, const gf_text_span *cells, size_t rows, const gf_text_span *past, size_t past_rows, int truth, prediction_set *s) {
    size_t i, n, nt = 0, total = past_rows+rows, room, entities = m->entity == SIZE_MAX ? 1 : total < 100000 ? total : 100000; double *scratch = scratch_for(m, &n); char *text; moment *order = need(total, sizeof *order); gf_records_history h; void *memory = NULL; int bad = 0; memset(s, 0, sizeof *s); memset(&h, 0, sizeof h);
    s->rows = rows; s->outputs = m->label_count ? m->label_count : 1; s->p = need(rows, sizeof *s->p); s->scores = need(rows*s->outputs, sizeof(double)); s->truth = need(rows, sizeof(double));
#define ROW(i) ((i) < past_rows ? past+(i)*m->field_count : cells+((i)-past_rows)*m->field_count)
    for (i = 0; i < total; ++i) { size_t k = gf_records_text_scratch(ROW(i), m->field_count); if (k > nt) nt = k; order[i].row = i; if (m->derived_count && !time_of(m, ROW(i), &order[i].time)) { bad = fail("row %zu: the time \"%.*s\" cannot be read", i+1, (int)ROW(i)[m->time].length, ROW(i)[m->time].data); break; } }
    text = need(nt, 1); if (!bad && m->derived_count) { qsort(order, total, sizeof *order, by_time); if (gf_records_history_memory(m, entities, &room) != GF_OK) bad = fail("too many series"); else { memory = need(room, 1); gf_records_history_init(&h, m, entities, memory, room); } }
    for (i = 0; !bad && i < total; ++i) { size_t row = order[i].row; const gf_text_span *c = ROW(row); double y = NAN; int known = gf_records_target(m, c, m->field_count, &y) == GF_OK && isfinite(y); gf_status status;
        if (row >= past_rows) { size_t k = row-past_rows; status = gf_records_predict(m, m->derived_count ? &h : NULL, c, m->field_count, s->scores+k*s->outputs, s->outputs, &s->p[k], scratch, n, text, nt); if (status != GF_OK) { bad = fail("record %zu does not fit the model: %s", k+1, status == GF_INVALID_FORMAT ? "a value does not have the kind its column had in training" : gf_status_string(status)); break; } s->truth[k] = known ? y : NAN; if (truth && !known) { bad = fail("record %zu has no valid value for the target \"%.*s\"", k+1, (int)m->names[m->target].length, m->names[m->target].data); break; } if (!known) y = m->label_count ? (double)s->p[k].class_index : s->p[k].value; }
        if (m->derived_count && isfinite(y) && gf_records_history_add(&h, m, c, m->field_count, y) != GF_OK) bad = fail("row %zu cannot become the past of others: too many series, or a value that is no number", row+1); }
#undef ROW
    free(order); free(scratch); free(text); free(memory); if (bad) free_predictions(s);
    return bad;
}
/* ---- options ---- */
int parse_args(int argc, char **argv, const option *o, size_t count, const char *usage, const char **positional, int wanted) {
    int i, found = 0; size_t k;
    for (i = 0; i < argc; ++i) { const char *a = argv[i], *value = NULL; char name[64]; size_t n;
        if (a[0] != '-' || !a[1]) { if (found == wanted) { fail("unexpected argument \"%s\"\nusage: gofast %s", a, usage); return -1; } positional[found++] = a; continue; }
        a += a[1] == '-' ? 2 : 1; value = strchr(a, '='); n = value ? (size_t)(value-a) : strlen(a); if (n >= sizeof name) n = sizeof name-1; memcpy(name, a, n); name[n] = 0; if (value) ++value;
        if (!strcmp(name, "h") || !strcmp(name, "help")) { printf("usage: gofast %s\n", usage); for (k = 0; k < count; ++k) printf("  -%-14s %s\n", o[k].name, o[k].help); return -2; }
        for (k = 0; k < count && strcmp(o[k].name, name); ++k) {}
        if (k == count) { fail("unknown option -%s; \"gofast %.*s -h\" lists them", name, (int)strcspn(usage, " "), usage); return -1; }
        if (o[k].kind == 'b') { *(int *)o[k].to = !value || !strcmp(value, "true") || !strcmp(value, "1"); continue; }
        if (!value) { if (i+1 == argc) { fail("option -%s needs a value", name); return -1; } value = argv[++i]; }
        if (o[k].kind == 's') *(const char **)o[k].to = value; else if (o[k].kind == 'l') { list *l = o[k].to; char *copy = need(strlen(value)+1, 1), *part; strcpy(copy, value); for (part = strtok(copy, ","); part; part = strtok(NULL, ",")) { if (l->count == 64) { fail("option -%s has too many values", name); return -1; } l->items[l->count++] = part; } }
        else { char *end; double v = strtod(value, &end); if (end == value || *end || !isfinite(v) || (o[k].kind == 'z' && (v < 0 || v != floor(v) || v > 1e15))) { fail("option -%s needs a number, not \"%s\"", name, value); return -1; } if (o[k].kind == 'z') *(size_t *)o[k].to = (size_t)v; else *(double *)o[k].to = v; } }
    if (found < wanted) { fail("usage: gofast %s", usage); return -1; }
    return 0;
}
