/* SPDX-License-Identifier: Apache-2.0 */
/* Files for the models of model.h and their pipelines. */
#include "gofast/model.h"
#include "records_internal.h"
#include <math.h>
#include <string.h>
#define LIMIT ((size_t)1 << 28)

static void part(gf_archive *a, const gf_dictionary **d) { /* optional */
    int has = *d != NULL; gf_dictionary v; gf_dictionary *own = NULL;
    gf_archive_int(a, &has, 1); if (!has) { *d = NULL; return; }
    memset(&v, 0, sizeof v); if (a->reading) own = gf_archive_take(a, 1, sizeof v); else v = **d;
    gf_archive_dictionary(a, &v); if (a->reading) { if (own) *own = v; *d = own; }
}
static void categories(gf_archive *a, gf_float_categories *c) {
    size_t i; gf_archive_size(a, &c->dimensions, LIMIT-1); gf_archive_size(a, &c->value_count, LIMIT);
    gf_archive_sizes(a, &c->offsets, c->dimensions+1, c->value_count); gf_archive_doubles(a, &c->values, c->value_count, 0);
    if (a->status != GF_OK || !a->reading || !c->offsets) return;
    for (i = 0; i < c->dimensions; ++i) if (c->offsets[i] > c->offsets[i+1]) gf_archive_fail(a, GF_INVALID_FORMAT);
    if (c->offsets[0] || c->offsets[c->dimensions] != c->value_count) gf_archive_fail(a, GF_INVALID_FORMAT);
}
static void number_format(gf_archive *a, gf_number_format *f) {
    int comma = f->decimal == ',', family = (int)f->family, unit = f->unit != NULL;
    gf_archive_int(a, &comma, 1); gf_archive_int(a, &family, GF_UNIT_SPEED); gf_archive_int(a, &unit, 1); f->decimal = comma ? ',' : '.'; f->family = (gf_unit_family)family;
    if (unit) gf_archive_text(a, &f->unit, &f->unit_length);
}
static void encoder(gf_archive *a, gf_pipeline_column *c) {
    union {
        gf_dictionary dictionary; gf_tfidf tfidf; gf_ngrams ngrams; gf_float_categories categories; gf_tags tags; gf_pipeline_datetime datetime; gf_number_format format;
        gf_pipeline_vector vector; gf_pipeline_coordinates coordinates; gf_ordinal ordinal; gf_pipeline_ip ip; gf_pipeline_email email; gf_pipeline_url url; gf_pipeline_phone phone; gf_pipeline_postal postal;
    } v;
    size_t size; void *own = NULL; int has = c->encoder != NULL;
    switch (c->kind) {
    case GF_COLUMN_DICTIONARY: case GF_COLUMN_DICTIONARY_UTF8: size = sizeof v.dictionary; break;
    case GF_COLUMN_TFIDF: case GF_COLUMN_TFIDF_UTF8: size = sizeof v.tfidf; break;
    case GF_COLUMN_NGRAMS: case GF_COLUMN_NGRAMS_UTF8: size = sizeof v.ngrams; break;
    case GF_COLUMN_FLOAT_CATEGORY: size = sizeof v.categories; break;
    case GF_COLUMN_TAGS_UTF8: size = sizeof v.tags; break;
    case GF_COLUMN_DATETIME: size = sizeof v.datetime; break;
    case GF_COLUMN_FORMATTED_NUMBER: size = sizeof v.format; break;
    case GF_COLUMN_VECTOR: size = sizeof v.vector; break;
    case GF_COLUMN_COORDINATES: size = sizeof v.coordinates; break;
    case GF_COLUMN_ORDINAL: size = sizeof v.ordinal; break;
    case GF_COLUMN_IP: size = sizeof v.ip; break;
    case GF_COLUMN_EMAIL: size = sizeof v.email; break;
    case GF_COLUMN_URL: size = sizeof v.url; break;
    case GF_COLUMN_PHONE: size = sizeof v.phone; break;
    case GF_COLUMN_POSTAL: size = sizeof v.postal; break;
    default: c->encoder = NULL; return; /* numbers and hashing need none */
    }
    gf_archive_int(a, &has, 1); if (!has) { c->encoder = NULL; return; }
    memset(&v, 0, sizeof v); if (a->reading) own = gf_archive_take(a, 1, size); else memcpy(&v, c->encoder, size);
    switch (c->kind) {
    case GF_COLUMN_DICTIONARY: case GF_COLUMN_DICTIONARY_UTF8: gf_archive_dictionary(a, &v.dictionary); break;
    case GF_COLUMN_TFIDF: case GF_COLUMN_TFIDF_UTF8: gf_archive_terms(a, &v.tfidf.terms, &v.tfidf.count, &v.tfidf.text, &v.tfidf.text_length); break;
    case GF_COLUMN_NGRAMS: case GF_COLUMN_NGRAMS_UTF8: gf_archive_size(a, &v.ngrams.gram_size, LIMIT); if (!v.ngrams.gram_size) gf_archive_fail(a, GF_INVALID_FORMAT); gf_archive_terms(a, &v.ngrams.grams, &v.ngrams.count, &v.ngrams.text, &v.ngrams.text_length); break;
    case GF_COLUMN_FLOAT_CATEGORY: categories(a, &v.categories); break;
    case GF_COLUMN_TAGS_UTF8: { int separator = v.tags.separator; gf_archive_int(a, &separator, 127); v.tags.separator = (char)separator; gf_archive_dictionary(a, &v.tags.dictionary); break; }
    case GF_COLUMN_DATETIME: gf_archive_datetime(a, &v.datetime); break;
    case GF_COLUMN_FORMATTED_NUMBER: number_format(a, &v.format); break;
    case GF_COLUMN_VECTOR: { int fills = v.vector.fills != NULL; gf_archive_size(a, &v.vector.size, LIMIT); gf_archive_int(a, &fills, 1); if (fills) gf_archive_doubles(a, &v.vector.fills, v.vector.size, 0); break; }
    case GF_COLUMN_COORDINATES: gf_archive_double(a, &v.coordinates.latitude); gf_archive_double(a, &v.coordinates.longitude); break;
    case GF_COLUMN_ORDINAL: { /* the spans have the same layout */
        const gf_label *levels = (const gf_label *)(const void *)v.ordinal.levels; gf_archive_size(a, &v.ordinal.count, LIMIT); gf_archive_labels(a, &levels, v.ordinal.count); v.ordinal.levels = (const gf_text_span *)(const void *)levels; break; }
    case GF_COLUMN_IP: part(a, &v.ip.network); break;
    case GF_COLUMN_EMAIL: part(a, &v.email.domain); part(a, &v.email.tld); break;
    case GF_COLUMN_URL: part(a, &v.url.host); part(a, &v.url.tld); part(a, &v.url.path); break;
    case GF_COLUMN_PHONE: part(a, &v.phone.country); part(a, &v.phone.prefix); break;
    default: part(a, &v.postal.code); part(a, &v.postal.region); part(a, &v.postal.area); break;
    }
    if (a->reading) { if (own) memcpy(own, &v, size); c->encoder = own; }
}
static void pipeline(gf_archive *a, gf_pipeline *p) {
    size_t i; gf_pipeline_column *columns = (gf_pipeline_column *)(uintptr_t)p->columns; int scaled = p->offsets != NULL;
    gf_archive_size(a, &p->column_count, LIMIT); gf_archive_size(a, &p->feature_count, LIMIT); if (!p->column_count || !p->feature_count) gf_archive_fail(a, GF_INVALID_FORMAT);
    if (a->reading) { if (!gf_archive_fits(a, p->column_count, 27)) return; columns = gf_archive_take(a, p->column_count, sizeof *columns); p->columns = columns; }
    for (i = 0; i < p->column_count && a->status == GF_OK; ++i) {
        gf_pipeline_column c; int kind; memset(&c, 0, sizeof c); if (!a->reading) c = columns[i];
        kind = (int)c.kind; gf_archive_size(a, &c.input_column, LIMIT); gf_archive_int(a, &kind, GF_COLUMN_POSTAL); c.kind = (gf_column_kind)kind; gf_archive_size(a, &c.width, LIMIT); gf_archive_int(a, &c.impute_empty, 1); gf_archive_int(a, &c.impute_missing, 1);
        if (!a->reading && !isfinite(c.imputed_value)) c.imputed_value = 0; /* unused, as the pipeline is valid */
        gf_archive_double(a, &c.imputed_value); encoder(a, &c); if (a->reading && columns) columns[i] = c;
    }
    gf_archive_int(a, &scaled, 1); if (scaled) { gf_archive_doubles(a, &p->offsets, p->feature_count, 0); gf_archive_doubles(a, &p->factors, p->feature_count, 0); }
}
static void batch_network(gf_archive *a, const gf_batch_network **model, size_t width, size_t outputs) {
    gf_batch_network b; gf_dense_network net; gf_dense_network *own_net = NULL; gf_batch_network *own = NULL; gf_batch_layer *layers = NULL; size_t i, scratch;
    memset(&b, 0, sizeof b); memset(&net, 0, sizeof net); if (a->reading) { own = gf_archive_take(a, 1, sizeof b); own_net = gf_archive_take(a, 1, sizeof net); } else { b = **model; net = *b.network; layers = (gf_batch_layer *)(uintptr_t)b.layers; }
    gf_archive_network(a, &net, width, outputs, &scratch); gf_archive_random(a, &b.random); b.count = net.count; if (a->reading) layers = gf_archive_take(a, b.count, sizeof *layers);
    for (i = 0; i < b.count && a->status == GF_OK; ++i) {
        gf_batch_layer l; gf_batchnorm s; gf_batchnorm *state = NULL; int has; memset(&l, 0, sizeof l); memset(&s, 0, sizeof s); if (!a->reading) { l = layers[i]; if (l.state) s = *l.state; }
        has = l.state != NULL; gf_archive_int(a, &has, 1); gf_archive_int(a, &l.normalize_inputs, 1); gf_archive_double(a, &l.dropout); l.state = NULL;
        if (has) {
            const double *v[4]; size_t j; v[0] = s.gain; v[1] = s.shift; v[2] = s.mean; v[3] = s.variance;
            if (a->reading) state = gf_archive_take(a, 1, sizeof s);
            gf_archive_size(a, &s.dimensions, LIMIT); gf_archive_double(a, &s.config.momentum); gf_archive_double(a, &s.config.epsilon); gf_archive_double(a, &s.config.r_max); gf_archive_double(a, &s.config.d_max); gf_archive_u64(a, &s.config.warmup); gf_archive_u64(a, &s.steps);
            for (j = 0; j < 4; ++j) gf_archive_doubles(a, &v[j], s.dimensions, 0);
            if (state) { s.gain = (double *)(uintptr_t)v[0]; s.shift = (double *)(uintptr_t)v[1]; s.mean = (double *)(uintptr_t)v[2]; s.variance = (double *)(uintptr_t)v[3]; *state = s; l.state = state; if (a->status == GF_OK && gf_batchnorm_validate(state) != GF_OK) gf_archive_fail(a, GF_INVALID_FORMAT); }
        }
        if (a->reading && layers) layers[i] = l;
    }
    if (a->reading) { if (own && own_net) { *own_net = net; b.network = own_net; b.layers = layers; *own = b; } *model = own; }
}
static void predictor(gf_archive *a, gf_raw_model *m, size_t width, size_t classes) {
    size_t k = classes ? classes : 1, scratch;
    switch (m->kind) {
    case GF_MODEL_DENSE: { gf_dense_network net, *own = NULL; memset(&net, 0, sizeof net); if (a->reading) own = gf_archive_take(a, 1, sizeof net); else net = *m->predictor.dense; gf_archive_network(a, &net, width, k, &scratch); if (own) *own = net; if (a->reading) m->predictor.dense = own; break; }
    case GF_MODEL_BATCH_NETWORK: batch_network(a, &m->predictor.batch, width, k); break;
    case GF_MODEL_LINEAR: { gf_model_linear *l = &m->predictor.linear; if (a->reading) memset(l, 0, sizeof *l); l->features = width; gf_archive_doubles(a, &l->weights, width, 0); gf_archive_double(a, &l->bias); break; }
    case GF_MODEL_LOGISTIC: { gf_model_logistic *l = &m->predictor.logistic; if (a->reading) memset(l, 0, sizeof *l); l->features = width; l->classes = classes; if (width > SIZE_MAX/8/k) { gf_archive_fail(a, GF_INVALID_FORMAT); return; } gf_archive_doubles(a, &l->weights, width*k, 0); gf_archive_doubles(a, &l->biases, k, 0); break; }
    case GF_MODEL_GBDT: { gf_gbdt g, *own = NULL; memset(&g, 0, sizeof g); if (a->reading) own = gf_archive_take(a, 1, sizeof g); else g = *m->predictor.gbdt; gf_archive_trees(a, &g, width, classes); if (own) *own = g; if (a->reading) m->predictor.gbdt = own; break; }
    case GF_MODEL_HOEFFDING_TREE: { gf_hoeffding_tree *t = a->reading ? NULL : (gf_hoeffding_tree *)(uintptr_t)m->predictor.tree; gf_archive_tree(a, &t, width, classes); m->predictor.tree = t; break; }
    case GF_MODEL_HOEFFDING_FOREST: { gf_hoeffding_forest *f = a->reading ? NULL : (gf_hoeffding_forest *)(uintptr_t)m->predictor.forest; gf_auto_forest_walk(a, &f, width, classes); m->predictor.forest = f; break; }
    }
}
static void walk(gf_archive *a, gf_raw_model *m, const gf_label **names, size_t *name_count) {
    gf_pipeline p, *own = NULL; gf_calibration calibration, *fitted = NULL; int task, kind, flag; size_t f;
    if (a->reading) { memset(m, 0, sizeof *m); memset(&p, 0, sizeof p); own = gf_archive_take(a, 1, sizeof p); } else p = *m->pipeline;
    task = (int)m->task; kind = (int)m->kind; gf_archive_int(a, &task, 1); gf_archive_int(a, &kind, GF_MODEL_HOEFFDING_FOREST); m->task = (gf_model_task)task; m->kind = (gf_model_kind)kind;
    pipeline(a, &p); if (own) *own = p; if (a->reading) m->pipeline = own;
    f = p.feature_count; flag = m->feature_order != NULL; gf_archive_int(a, &flag, 1); if (flag) { m->feature_order_count = f; if (a->status == GF_OK) gf_archive_sizes(a, &m->feature_order, f, f-1); }
    gf_archive_size(a, &m->label_count, m->task == GF_MODEL_CLASSIFICATION ? LIMIT : 0); if (m->task == GF_MODEL_CLASSIFICATION) { if (m->label_count < 2) gf_archive_fail(a, GF_INVALID_FORMAT); gf_archive_labels(a, &m->labels, m->label_count); }
    if (a->status == GF_OK) predictor(a, m, f, m->label_count);
    flag = m->calibration != NULL; gf_archive_int(a, &flag, m->task == GF_MODEL_CLASSIFICATION);
    if (flag && a->status == GF_OK) { memset(&calibration, 0, sizeof calibration); if (a->reading) fitted = gf_archive_take(a, 1, sizeof calibration); else calibration = *m->calibration; gf_archive_calibration(a, &calibration, m->label_count); if (fitted) *fitted = calibration; if (a->reading) m->calibration = fitted; }
    gf_archive_int(a, &m->keep_calibrated_label, 1); gf_archive_int(a, &m->has_threshold, 1); gf_archive_double(a, &m->threshold); gf_archive_int(a, &m->has_target_scaler, 1); gf_archive_double(a, &m->target_offset); gf_archive_double(a, &m->target_factor);
    gf_archive_size(a, name_count, LIMIT); gf_archive_labels(a, names, *name_count);
}
static const char magic[] = "GFRAWM1\n", pipeline_magic[] = "GFPIPE1\n";
static gf_status store(const gf_raw_model *model, const gf_label *names, size_t count, void *output, size_t capacity, size_t *written) {
    gf_archive a; gf_raw_model m; size_t i; gf_status status; TRY(gf_raw_model_validate(model)); if (count && !names) return GF_INVALID_ARGUMENT;
    for (i = 0; i < count; ++i) if (!names[i].data && names[i].length) return GF_INVALID_ARGUMENT;
    memset(&a, 0, sizeof a); a.out = (unsigned char *)output; a.size = capacity; m = *model; if (!m.has_threshold) m.threshold = 0;
    if (!m.has_target_scaler) m.target_offset = m.target_factor = 0;
    TRY(gf_archive_begin(&a, magic)); walk(&a, &m, &names, &count); return gf_archive_end(&a, written);
}
gf_status gf_raw_model_size(const gf_raw_model *m, const gf_label *names, size_t count, size_t *bytes) { return bytes ? store(m, names, count, NULL, 0, bytes) : GF_INVALID_ARGUMENT; }
gf_status gf_raw_model_write(const gf_raw_model *m, const gf_label *names, size_t count, void *output, size_t capacity, size_t *written) { return output && written ? store(m, names, count, output, capacity, written) : GF_INVALID_ARGUMENT; }
static void reader(gf_archive *a, const void *input, size_t length, void *memory, size_t bytes) { memset(a, 0, sizeof *a); a->reading = 1; a->in = (const unsigned char *)input; a->size = length; a->memory = (unsigned char *)memory; a->capacity = bytes; }
gf_status gf_raw_model_open(const void *input, size_t length, size_t *bytes) {
    gf_archive a; gf_raw_model m; const gf_label *names = NULL; size_t count = 0; gf_status status; if (!input || !bytes) return GF_INVALID_ARGUMENT;
    reader(&a, input, length, NULL, 0); TRY(gf_archive_begin(&a, magic)); walk(&a, &m, &names, &count); TRY(gf_archive_end(&a, NULL)); *bytes = a.used; return GF_OK;
}
gf_status gf_raw_model_read(const void *input, size_t length, void *memory, size_t bytes, gf_raw_model *model, const gf_label **names, size_t *name_count) {
    gf_archive a; gf_raw_model m; const gf_label *list = NULL; size_t count = 0; gf_status status; if (!input || !memory || !model) return GF_INVALID_ARGUMENT;
    reader(&a, input, length, memory, bytes); TRY(gf_archive_begin(&a, magic)); walk(&a, &m, &list, &count); TRY(gf_archive_end(&a, NULL)); if (gf_raw_model_validate(&m) != GF_OK) return GF_INVALID_FORMAT;
    *model = m; if (names) *names = list; if (name_count) *name_count = count;
    return GF_OK;
}
static gf_status store_pipeline(const gf_pipeline *p, void *output, size_t capacity, size_t *written) {
    gf_archive a; gf_pipeline v; gf_status status; TRY(gf_pipeline_validate(p)); memset(&a, 0, sizeof a); a.out = (unsigned char *)output; a.size = capacity; v = *p; TRY(gf_archive_begin(&a, pipeline_magic)); pipeline(&a, &v); return gf_archive_end(&a, written);
}
gf_status gf_pipeline_size(const gf_pipeline *p, size_t *bytes) { return bytes ? store_pipeline(p, NULL, 0, bytes) : GF_INVALID_ARGUMENT; }
gf_status gf_pipeline_write(const gf_pipeline *p, void *output, size_t capacity, size_t *written) { return output && written ? store_pipeline(p, output, capacity, written) : GF_INVALID_ARGUMENT; }
gf_status gf_pipeline_open(const void *input, size_t length, size_t *bytes) {
    gf_archive a; gf_pipeline p; gf_status status; if (!input || !bytes) return GF_INVALID_ARGUMENT;
    memset(&p, 0, sizeof p); reader(&a, input, length, NULL, 0); TRY(gf_archive_begin(&a, pipeline_magic)); pipeline(&a, &p); TRY(gf_archive_end(&a, NULL)); *bytes = a.used; return GF_OK;
}
gf_status gf_pipeline_read(const void *input, size_t length, void *memory, size_t bytes, gf_pipeline *out) {
    gf_archive a; gf_pipeline p; gf_status status; if (!input || !memory || !out) return GF_INVALID_ARGUMENT;
    memset(&p, 0, sizeof p); reader(&a, input, length, memory, bytes); TRY(gf_archive_begin(&a, pipeline_magic)); pipeline(&a, &p); TRY(gf_archive_end(&a, NULL)); if (gf_pipeline_validate(&p) != GF_OK) return GF_INVALID_FORMAT;
    *out = p; return GF_OK;
}
