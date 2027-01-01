/* SPDX-License-Identifier: Apache-2.0 */
/* Writer of ONNX files for single learners, without dependencies. */
#include "onnx_internal.h"
#include <float.h>
#include <math.h>
#include <string.h>

typedef char gf_onnx_binary32[(sizeof(float)==4 && FLT_RADIX==2 && FLT_MANT_DIG==24 && FLT_MAX_EXP==128)?1:-1];
enum { FLOAT = 1, INT64 = 7, UINT8 = 2 };
/* ---- protocol buffers ---- */
static void fail(gf_onnx_writer *w, gf_status status) { if (w->status == GF_OK) w->status = status; }
static void raw(gf_onnx_writer *w, const void *data, size_t n) {
    if (w->status != GF_OK) return;
    if (n > SIZE_MAX-16-w->length) { fail(w, GF_OVERFLOW); return; }
    if (w->data && !w->full) { if (w->length+n > w->capacity) w->full = 1; else if (n) memcpy(w->data+w->length, data, n); }
    w->length += n;
}
static size_t digits_of(uint64_t v, unsigned char out[10]) { size_t n = 0; do { out[n] = (unsigned char)(v & 127); v >>= 7; if (v) out[n] |= 128; ++n; } while (v); return n; }
static void vint(gf_onnx_writer *w, uint64_t v) { unsigned char b[10]; size_t n = digits_of(v, b); raw(w, b, n); }
static void key(gf_onnx_writer *w, unsigned field, unsigned wire) { vint(w, (uint64_t)field << 3 | wire); }
static void number(gf_onnx_writer *w, unsigned field, uint64_t v) { key(w, field, 0); vint(w, v); }
static void bytes(gf_onnx_writer *w, unsigned field, const void *data, size_t n) { key(w, field, 2); vint(w, n); raw(w, data, n); }
static void string(gf_onnx_writer *w, unsigned field, const char *s) { bytes(w, field, s, strlen(s)); }
/* A nested message; its length is put in front when it ends. */
static void open(gf_onnx_writer *w, unsigned field) { key(w, field, 2); w->begun[w->depth++] = w->length; }
static void close(gf_onnx_writer *w) {
    size_t start = w->begun[--w->depth], n = w->length-start, k; unsigned char head[10]; if (w->status != GF_OK) return;
    k = digits_of(n, head); if (w->data && !w->full) { if (w->length+k > w->capacity) w->full = 1; else { memmove(w->data+start+k, w->data+start, n); memcpy(w->data+start, head, k); } }
    w->length += k;
}
static void real(gf_onnx_writer *w, double v, int missing) {
    float f; uint32_t u; unsigned char le[4]; int i; if (isnan(v) ? !missing : fabs(v) > FLT_MAX) { fail(w, GF_INVALID_ARGUMENT); return; }
    f = (float)v; memcpy(&u, &f, 4); for (i = 0; i < 4; ++i) le[i] = (unsigned char)(u >> 8*i); raw(w, le, 4);
}
static gf_onnx_name named(const char *prefix, size_t index, int numbered) {
    gf_onnx_name name; char digits[24]; size_t n = 0, at = strlen(prefix); memset(&name, 0, sizeof name); memcpy(name.text, prefix, at); if (!numbered) return name;
    do { digits[n++] = (char)('0'+index%10); index /= 10; } while (index && n < 20);
    name.text[at++] = '_'; while (n) name.text[at++] = digits[--n];
    return name;
}
/* ---- JSON in the metadata ---- */
static size_t utf8_length(const unsigned char *s, size_t n) { /* 0 for bytes that are no UTF-8 */
    size_t k = *s < 0x80 ? 1 : *s >= 0xc2 && *s < 0xe0 ? 2 : (*s & 0xf0) == 0xe0 ? 3 : *s >= 0xf0 && *s < 0xf5 ? 4 : 0, i; if (!k || k > n) return 0;
    for (i = 1; i < k; ++i) if ((s[i] & 0xc0) != 0x80) return 0;
    if ((*s == 0xe0 && s[1] < 0xa0) || (*s == 0xed && s[1] > 0x9f) || (*s == 0xf0 && s[1] < 0x90) || (*s == 0xf4 && s[1] > 0x8f)) return 0;
    return k;
}
static void text(gf_onnx_writer *w, gf_label l, int quoted) { /* other bytes are taken as Latin-1 */
    static const char hex[] = "0123456789abcdef"; const unsigned char *s = (const unsigned char *)l.data; size_t i = 0, k;
    if (quoted) raw(w, "\"", 1);
    while (i < l.length) {
        unsigned char c = s[i]; k = utf8_length(s+i, l.length-i);
        if (quoted && (c == '"' || c == '\\')) { raw(w, "\\", 1); raw(w, s+i, 1); k = 1; }
        else if (quoted && c < 0x20) { char u[6] = {'\\','u','0','0',0,0}; u[4] = hex[c >> 4]; u[5] = hex[c & 15]; raw(w, u, 6); }
        else if (k) raw(w, s+i, k);
        else { unsigned char two[2]; two[0] = (unsigned char)(0xc0 | c >> 6); two[1] = (unsigned char)(0x80 | (c & 0x3f)); raw(w, two, 2); k = 1; }
        i += k;
    }
    if (quoted) raw(w, "\"", 1);
}
static void list(gf_onnx_writer *w, const gf_label *v, size_t n) { size_t i; raw(w, "[", 1); for (i = 0; i < n; ++i) { if (i) raw(w, ",", 1); text(w, v[i], 1); } raw(w, "]", 1); }
static void metadata(gf_onnx_writer *w, const char *name) { open(w, 14); string(w, 1, name); open(w, 2); }
static void metadata_end(gf_onnx_writer *w) { close(w); close(w); }
static void note(gf_onnx_writer *w, const char *name, const char *value) { metadata(w, name); raw(w, value, strlen(value)); metadata_end(w); }
/* ---- graphs ---- */
static void tensor_type(gf_onnx_writer *w, unsigned field, const char *name, int element, size_t width) {
    open(w, field); string(w, 1, name); open(w, 2); open(w, 1); number(w, 1, (uint64_t)element); open(w, 2); open(w, 1); string(w, 2, "N"); close(w);
    if (width) { open(w, 1); number(w, 1, width); close(w); }
    close(w); close(w); close(w); close(w);
}
static void operators_of(gf_onnx_writer *w, const char *domain, uint64_t version) { open(w, 8); string(w, 1, domain); number(w, 2, version); close(w); }
void gf_onnx_begin(gf_onnx_writer *w, void *output, size_t capacity, const char *graph, gf_onnx_operators operators, size_t inputs) {
    memset(w, 0, sizeof *w); w->data = (unsigned char *)output; w->capacity = capacity; w->status = GF_OK; if ((uint64_t)inputs > INT64_MAX) fail(w, GF_OVERFLOW);
    number(w, 1, operators == GF_ONNX_ML5 ? 10 : 8); string(w, 2, "gofast-ml"); operators_of(w, "", 17); if (operators != GF_ONNX_STANDARD) operators_of(w, "ai.onnx.ml", operators == GF_ONNX_ML5 ? 5 : 3);
    open(w, 7); string(w, 2, graph); tensor_type(w, 11, "input", FLOAT, inputs);
}
gf_status gf_onnx_end(gf_onnx_writer *w, const char *kind, size_t inputs, size_t classes, const gf_onnx_names *names, const gf_onnx_attribute *notes, const char *scores, size_t *written) {
    size_t i, some = 0; close(w); note(w, "gofast-ml", kind);
    if (names) {
        if ((names->feature_count && (names->feature_count != inputs || !names->features)) || (names->label_count && (names->label_count != classes || !names->labels))) return GF_DIMENSION_MISMATCH;
        if (names->feature_count) { metadata(w, "features"); list(w, names->features, inputs); metadata_end(w); }
        if (names->label_count) { metadata(w, "labels"); list(w, names->labels, classes); metadata_end(w); }
        if (names->target.length) { metadata(w, "target"); text(w, names->target, 0); metadata_end(w); }
        if (names->categories) for (i = 0; i < inputs; ++i) some += names->categories[i].count > 0;
        if (some) { /* one list per input, empty for numbers */
            metadata(w, "categories"); raw(w, "[", 1); for (i = 0; i < inputs; ++i) { if (i) raw(w, ",", 1); list(w, names->categories[i].values, names->categories[i].count); } raw(w, "]", 1); metadata_end(w); }
    }
    for (; notes && notes->name; ++notes) note(w, notes->name, notes->value ? "isotonic" : "platt");
    if (scores) note(w, "scores", scores);
    if (w->status != GF_OK) return w->status;
    *written = w->length; return w->full || !w->data ? GF_BUFFER_TOO_SMALL : GF_OK;
}
gf_onnx_name gf_onnx_constant_begin(gf_onnx_writer *w, const char *name, int numbered, size_t rows, size_t columns) {
    gf_onnx_name n = named(name, w->count++, numbered); open(w, 5); if (rows) number(w, 1, rows);
    if (columns) number(w, 1, columns);
    number(w, 2, FLOAT); open(w, 9); return n;
}
void gf_onnx_number(gf_onnx_writer *w, double v) { real(w, v, 0); }
void gf_onnx_constant_end(gf_onnx_writer *w, const char *name) { close(w); string(w, 8, name); close(w); }
gf_onnx_name gf_onnx_constant(gf_onnx_writer *w, const char *name, int numbered, const double *v, size_t rows, size_t columns) {
    gf_onnx_name n = gf_onnx_constant_begin(w, name, numbered, rows, columns); size_t i, total = (rows ? rows : 1)*(columns ? columns : 1);
    for (i = 0; i < total; ++i) gf_onnx_number(w, v[i]);
    gf_onnx_constant_end(w, n.text); return n;
}
static void int_attribute(gf_onnx_writer *w, const char *name, int v) { open(w, 5); string(w, 1, name); number(w, 3, (uint64_t)(int64_t)v); number(w, 20, 2); close(w); }
gf_onnx_name gf_onnx_node(gf_onnx_writer *w, const char *operation, const char *output, const char *a, const char *b, const char *c, const gf_onnx_attribute *attributes, size_t count) {
    gf_onnx_name n = output ? named(output, 0, 0) : named(operation, w->count++, 1); size_t i;
    open(w, 1); string(w, 1, a); if (b) string(w, 1, b);
    if (c) string(w, 1, c);
    string(w, 2, n.text); string(w, 3, n.text); string(w, 4, operation); for (i = 0; i < count; ++i) int_attribute(w, attributes[i].name, attributes[i].value);
    close(w); return n;
}
void gf_onnx_output(gf_onnx_writer *w, const char *name, int element, size_t width) { tensor_type(w, 12, name, element, width); }
void gf_onnx_classes(gf_onnx_writer *w, const char *probabilities, const char *decide, size_t classes) {
    static const gf_onnx_attribute most[] = {{"axis", 1}, {"keepdims", 0}};
    gf_onnx_node(w, "Identity", "probabilities", probabilities, NULL, NULL, NULL, 0); gf_onnx_output(w, "probabilities", FLOAT, classes);
    if (decide) gf_onnx_node(w, "ArgMax", "label", decide, NULL, NULL, most, 2);
    gf_onnx_output(w, "label", INT64, 0);
}
/* ---- networks ---- */
gf_onnx_name gf_onnx_layers(gf_onnx_writer *w, const gf_dense_network *net, const gf_onnx_scaling *in, double mean, double scale) {
    static const char *const activations[] = {"Sigmoid", "Tanh", "Relu", NULL, "Softmax"}; static const gf_onnx_attribute transposed[] = {{"transB", 1}}, axis[] = {{"axis", 1}}; size_t i, j, o; gf_onnx_name x = named("input", 0, 0);
    for (i = 0; i < net->count; ++i) {
        const gf_dense_layer *l = &net->layers[i]; const gf_onnx_scaling none = {NULL, NULL}, *s = i || !in ? &none : in; double last = i+1 == net->count ? scale : 1, shift = i+1 == net->count ? mean : 0; gf_onnx_name v, b;
#define WEIGHT(o, j) (l->weights[(o)*l->inputs+(j)]*(s->factor ? s->factor[j] : 1))
        v = gf_onnx_constant_begin(w, "weights", 1, l->outputs, l->inputs); for (o = 0; o < l->outputs; ++o) for (j = 0; j < l->inputs; ++j) gf_onnx_number(w, WEIGHT(o, j)*last);
        gf_onnx_constant_end(w, v.text); b = gf_onnx_constant_begin(w, "biases", 1, l->outputs, 0);
        for (o = 0; o < l->outputs; ++o) { double bias = l->biases[o]; if (s->mean) for (j = 0; j < l->inputs; ++j) bias -= WEIGHT(o, j)*s->mean[j]; gf_onnx_number(w, bias*last+shift); }
#undef WEIGHT
        gf_onnx_constant_end(w, b.text); x = gf_onnx_node(w, "Gemm", NULL, x.text, v.text, b.text, transposed, 1);
        if (l->gain) { v = gf_onnx_constant(w, "gain", 1, l->gain, l->outputs, 0); b = gf_onnx_constant(w, "shift", 1, l->shift, l->outputs, 0); x = gf_onnx_node(w, "LayerNormalization", NULL, x.text, v.text, b.text, NULL, 0); }
        if (activations[l->activation]) x = gf_onnx_node(w, activations[l->activation], NULL, x.text, NULL, NULL, axis, l->activation == GF_SOFTMAX);
    }
    return x;
}
static gf_status write_network(const gf_dense_network *net, const char *kind, const gf_onnx_names *names, void *out, size_t capacity, size_t *written) {
    gf_onnx_writer w; gf_onnx_name x; size_t a, b, inputs, outputs; int regression = !strcmp(kind, "linear"), classes; gf_status status; if (!written) return GF_INVALID_ARGUMENT;
    status = gf_dense_requirements(net, &a, &b); if (status != GF_OK) return status;
    inputs = net->layers[0].inputs; outputs = net->layers[net->count-1].outputs; classes = !strcmp(kind, "logistic") || (names && names->label_count);
    if (classes && net->layers[net->count-1].activation != GF_SOFTMAX) return GF_INVALID_ARGUMENT; /* no probabilities to name */
    gf_onnx_begin(&w, out, capacity, kind, GF_ONNX_STANDARD, inputs); x = gf_onnx_layers(&w, net, NULL, 0, 1);
    if (classes) gf_onnx_classes(&w, x.text, x.text, outputs); else { const char *name = regression ? "value" : "output"; gf_onnx_node(&w, "Identity", name, x.text, NULL, NULL, NULL, 0); gf_onnx_output(&w, name, FLOAT, outputs); }
    return gf_onnx_end(&w, kind, inputs, outputs, names, NULL, NULL, written);
}
/* The sizes of the files: every writer counts when it has no output. */
static gf_status counted(gf_status status) { return status == GF_BUFFER_TOO_SMALL ? GF_OK : status; }
gf_status gf_onnx_dense_write(const gf_dense_network *net, const gf_onnx_names *names, void *out, size_t capacity, size_t *written) { return out ? write_network(net, "network", names, out, capacity, written) : GF_INVALID_ARGUMENT; }
gf_status gf_onnx_dense_size(const gf_dense_network *net, const gf_onnx_names *names, size_t *size) { return counted(write_network(net, "network", names, NULL, 0, size)); }
static gf_dense_network one_layer(gf_dense_layer *l, const double *weights, const double *biases, size_t inputs, size_t outputs, gf_activation activation) {
    gf_dense_network n; memset(l, 0, sizeof *l); l->inputs = inputs; l->outputs = outputs; l->weights = (double *)(uintptr_t)weights; l->biases = (double *)(uintptr_t)biases; l->activation = activation; n.layers = l; n.count = 1; return n; /* only read */
}
static gf_status write_linear(const double *weights, size_t features, double bias, const gf_onnx_names *names, void *out, size_t capacity, size_t *written) { gf_dense_layer l; gf_dense_network n = one_layer(&l, weights, &bias, features, 1, GF_LINEAR); return names && names->label_count ? GF_INVALID_ARGUMENT : write_network(&n, "linear", names, out, capacity, written); }
static gf_status write_logistic(const double *weights, const double *biases, size_t classes, size_t features, const gf_onnx_names *names, void *out, size_t capacity, size_t *written) { gf_dense_layer l; gf_dense_network n = one_layer(&l, weights, biases, features, classes, GF_SOFTMAX); return classes < 2 ? GF_INVALID_ARGUMENT : write_network(&n, "logistic", names, out, capacity, written); }
gf_status gf_onnx_linear_write(const double *weights, size_t features, double bias, const gf_onnx_names *names, void *out, size_t capacity, size_t *written) { return out ? write_linear(weights, features, bias, names, out, capacity, written) : GF_INVALID_ARGUMENT; }
gf_status gf_onnx_linear_size(const double *weights, size_t features, double bias, const gf_onnx_names *names, size_t *size) { return counted(write_linear(weights, features, bias, names, NULL, 0, size)); }
gf_status gf_onnx_logistic_write(const double *weights, const double *biases, size_t classes, size_t features, const gf_onnx_names *names, void *out, size_t capacity, size_t *written) { return out ? write_logistic(weights, biases, classes, features, names, out, capacity, written) : GF_INVALID_ARGUMENT; }
gf_status gf_onnx_logistic_size(const double *weights, const double *biases, size_t classes, size_t features, const gf_onnx_names *names, size_t *size) { return counted(write_logistic(weights, biases, classes, features, names, NULL, 0, size)); }
gf_status gf_onnx_batch_network_size(const gf_batch_network *net, const gf_onnx_names *names, gf_dense_layer *layers, size_t layer_capacity, double *parameters, size_t parameter_capacity, size_t *size) {
    gf_dense_network folded; gf_status status = gf_batch_network_fold(net, &folded, layers, layer_capacity, parameters, parameter_capacity); return status == GF_OK ? gf_onnx_dense_size(&folded, names, size) : status;
}
gf_status gf_onnx_batch_network_write(const gf_batch_network *net, const gf_onnx_names *names, gf_dense_layer *layers, size_t layer_capacity, double *parameters, size_t parameter_capacity, void *out, size_t capacity, size_t *written) {
    gf_dense_network folded; gf_status status = gf_batch_network_fold(net, &folded, layers, layer_capacity, parameters, parameter_capacity); return status == GF_OK ? gf_onnx_dense_write(&folded, names, out, capacity, written) : status;
}
/* ---- trees ---- */
gf_onnx_operators gf_onnx_tree_operators(const gf_gbdt *g) { size_t t, i; for (t = 0; t < g->tree_count; ++t) for (i = 0; i < g->trees[t].node_count; ++i) if (g->trees[t].nodes[i].feature != GF_TREE_LEAF && g->trees[t].nodes[i].categorical) return GF_ONNX_ML5; return GF_ONNX_ML3; }
gf_status gf_onnx_check_trees(const gf_gbdt *g) {
    size_t i, j, c;
    if (!g || !g->inputs || !g->outputs || !g->base || !g->tree_count || !g->trees || g->tree_count%g->outputs || g->classes == 1 || g->outputs != (g->classes > 2 ? g->classes : 1)) return GF_INVALID_ARGUMENT;
    for (i = 0; i < g->outputs; ++i) if (!(fabs(g->base[i]) <= FLT_MAX)) return GF_INVALID_ARGUMENT;
    for (i = 0; i < g->tree_count; ++i) { const gf_tree *t = &g->trees[i]; if (!t->nodes || !t->node_count) return GF_INVALID_FORMAT;
        for (j = 0; j < t->node_count; ++j) { const gf_tree_node *v = &t->nodes[j]; if (v->feature == GF_TREE_LEAF) { if (!(fabs(v->value) <= FLT_MAX)) return GF_INVALID_FORMAT; continue; }
            if (v->feature >= g->inputs || v->left >= t->node_count || v->right >= t->node_count || v->missing_left > 1 || v->categorical > 1) return GF_INVALID_FORMAT;
            if (!v->categorical) { if (v->category_count || !(fabs(v->threshold) <= FLT_MAX)) return GF_INVALID_FORMAT; continue; }
            if (!v->category_count || !t->categories || v->category_offset > t->category_count || v->category_count > t->category_count-v->category_offset) return GF_INVALID_FORMAT;
            for (c = 0; c < v->category_count; ++c) { double code = t->categories[v->category_offset+c]; if (fabs(code) > 16777216) return GF_INVALID_FORMAT; } } } /* 32-bit numbers hold no others */
    return GF_OK;
}
typedef enum { TREE, NODE, FEATURE, MODE, SPLIT, YES, NO, MISSING, YES_LEAF, NO_LEAF, LEAF_TREE, LEAF_NODE, LEAF_TARGET, LEAF_WEIGHT, MEMBERS } tree_list;
static void attribute(gf_onnx_writer *w, const char *name) { open(w, 5); string(w, 1, name); }
static void attribute_end(gf_onnx_writer *w, unsigned type) { number(w, 20, type); close(w); }
static double split_of(const gf_tree_node *v, const gf_onnx_scaling *in) { return !in || !in->factor ? v->threshold : v->threshold/in->factor[v->feature]+in->mean[v->feature]; }
/* Operator set 3: one entry per node, then one per leaf. */
static void tree_attribute(gf_onnx_writer *w, const gf_gbdt *g, const gf_onnx_scaling *in, const char *name, tree_list list) {
    size_t t, i; attribute(w, name);
    for (t = 0; t < g->tree_count; ++t) for (i = 0; i < g->trees[t].node_count; ++i) {
        const gf_tree_node *v = &g->trees[t].nodes[i]; int leaf = v->feature == GF_TREE_LEAF; uint64_t n = 0; if (list >= LEAF_TREE && !leaf) continue;
        if (list == MODE) { string(w, 9, leaf ? "LEAF" : "BRANCH_LEQ"); continue; }
        if (list == SPLIT || list == LEAF_WEIGHT) { key(w, 7, 5); real(w, list == LEAF_WEIGHT ? v->value : leaf ? 0 : split_of(v, in), 0); continue; }
        if (list == TREE || list == LEAF_TREE) n = t; else if (list == NODE || list == LEAF_NODE) n = i; else if (list == LEAF_TARGET) n = t%g->outputs; else if (!leaf) n = list == FEATURE ? v->feature : list == YES ? v->left : list == NO ? v->right : v->missing_left;
        number(w, 8, n);
    }
    attribute_end(w, list == MODE ? 8 : list == SPLIT || list == LEAF_WEIGHT ? 6 : 7);
}
static void tree_node(gf_onnx_writer *w, const gf_gbdt *g, const gf_onnx_scaling *in, const char *output) {
    static const struct { const char *name; tree_list list; } lists[] = {{"nodes_treeids", TREE}, {"nodes_nodeids", NODE}, {"nodes_featureids", FEATURE}, {"nodes_modes", MODE}, {"nodes_values", SPLIT}, {"nodes_truenodeids", YES}, {"nodes_falsenodeids", NO}, {"nodes_missing_value_tracks_true", MISSING}, {"target_treeids", LEAF_TREE}, {"target_nodeids", LEAF_NODE}, {"target_ids", LEAF_TARGET}, {"target_weights", LEAF_WEIGHT}}; size_t i;
    open(w, 1); string(w, 1, "input"); string(w, 2, output); string(w, 3, output); string(w, 4, "TreeEnsembleRegressor"); for (i = 0; i < sizeof lists/sizeof *lists; ++i) tree_attribute(w, g, in, lists[i].name, lists[i].list);
    int_attribute(w, "n_targets", (int)g->outputs); attribute(w, "base_values"); for (i = 0; i < g->outputs; ++i) { key(w, 7, 5); real(w, g->base[i], 0); } attribute_end(w, 6);
    attribute(w, "aggregate_function"); string(w, 4, "SUM"); attribute_end(w, 3); attribute(w, "post_transform"); string(w, 4, "NONE"); attribute_end(w, 3); string(w, 7, "ai.onnx.ml"); close(w);
}
/* Operator set 5: nodes that split and leaves are counted apart, over all
 * trees. rank counts the splits of a tree before a node; it starts from the
 * node asked for last, as children mostly follow each other. */
typedef struct { const gf_tree *tree; size_t at, splits; } rank_cursor;
static size_t rank(rank_cursor *c, size_t node) {
    while (c->at < node) c->splits += c->tree->nodes[c->at++].feature != GF_TREE_LEAF;
    while (c->at > node) c->splits -= c->tree->nodes[--c->at].feature != GF_TREE_LEAF;
    return c->splits;
}
/* A tree without splits gets one whose sides both end at its leaf. */
static size_t splits_of(const gf_tree *t) { rank_cursor c = {NULL, 0, 0}; size_t n; c.tree = t; n = rank(&c, t->node_count); return n ? n : 1; }
static void ensemble_entry(gf_onnx_writer *w, const gf_gbdt *g, const gf_onnx_scaling *in, tree_list list, size_t t, size_t splits, size_t leaves) {
    const gf_tree *tree = &g->trees[t]; rank_cursor a; size_t i, c; a.tree = tree; a.at = a.splits = 0;
    for (i = 0; i < tree->node_count; ++i) {
        const gf_tree_node *v = &tree->nodes[i]; int leaf = v->feature == GF_TREE_LEAF, side = list == NO || list == NO_LEAF; uint64_t n = 0;
        if (list >= LEAF_TREE && list <= LEAF_WEIGHT) { if (!leaf) continue; if (list == LEAF_WEIGHT) { real(w, v->value, 0); continue; } number(w, 8, t%g->outputs); continue; }
        if (leaf) { if (tree->node_count > 1) continue; /* the only node */
            if (list == SPLIT) real(w, 0, 0); else if (list == MODE) raw(w, "", 1); else if (list != MEMBERS) number(w, 8, list == YES || list == NO ? leaves : list == YES_LEAF || list == NO_LEAF);
            continue; }
        if (list == SPLIT) { real(w, v->categorical ? 0 : split_of(v, in), 0); continue; }
        if (list == MODE) { raw(w, v->categorical ? "\6" : "", 1); continue; }
        if (list == MEMBERS) { if (v->categorical) { for (c = 0; c < v->category_count; ++c) real(w, tree->categories[v->category_offset+c], 0); real(w, NAN, 1); } continue; }
        if (list == FEATURE) n = v->feature; else if (list == MISSING) n = v->missing_left;
        else { size_t child = side ? v->right : v->left; int ends = tree->nodes[child].feature == GF_TREE_LEAF; if (list == YES_LEAF || list == NO_LEAF) n = (uint64_t)ends; else { size_t r = rank(&a, child); n = ends ? leaves+child-r : splits+r; } }
        number(w, 8, n);
    }
}
static gf_onnx_name ensemble_node(gf_onnx_writer *w, const gf_gbdt *g, const gf_onnx_scaling *in, const char *output) {
    static const struct { const char *name; tree_list list; int element; } lists[] = {{"nodes_featureids", FEATURE, 0}, {"nodes_modes", MODE, UINT8}, {"nodes_splits", SPLIT, FLOAT}, {"nodes_truenodeids", YES, 0}, {"nodes_trueleafs", YES_LEAF, 0}, {"nodes_falsenodeids", NO, 0}, {"nodes_falseleafs", NO_LEAF, 0}, {"nodes_missing_value_tracks_true", MISSING, 0}, {"membership_values", MEMBERS, FLOAT}, {"leaf_targetids", LEAF_TARGET, 0}, {"leaf_weights", LEAF_WEIGHT, FLOAT}};
    size_t i, j, t, splits, leaves, all_splits = 0, all_leaves = 0, members = 0; gf_onnx_name base;
    for (t = 0; t < g->tree_count; ++t) { const gf_tree *tree = &g->trees[t]; size_t own = 0; for (j = 0; j < tree->node_count; ++j) { if (tree->nodes[j].feature == GF_TREE_LEAF) ++all_leaves; else { ++own; if (tree->nodes[j].categorical) members += tree->nodes[j].category_count+1; } } if (!own && tree->node_count > 1) fail(w, GF_INVALID_FORMAT); all_splits += own ? own : 1; }
    open(w, 1); string(w, 1, "input"); string(w, 2, "tree_sum"); string(w, 3, "tree_sum"); string(w, 4, "TreeEnsemble");
    attribute(w, "tree_roots"); for (t = 0, splits = 0; t < g->tree_count; ++t) { rank_cursor c = {NULL, 0, 0}; c.tree = &g->trees[t]; if (c.tree->node_count > 1 && c.tree->nodes[0].feature == GF_TREE_LEAF) fail(w, GF_INVALID_FORMAT); number(w, 8, splits); splits += splits_of(c.tree); } attribute_end(w, 7);
    for (i = 0; i < sizeof lists/sizeof *lists; ++i) {
        int element = lists[i].element; attribute(w, lists[i].name); if (element) { open(w, 5); number(w, 1, lists[i].list == MEMBERS ? members : lists[i].list == LEAF_WEIGHT ? all_leaves : all_splits); number(w, 2, (uint64_t)element); open(w, 9); }
        for (t = splits = leaves = 0; t < g->tree_count; ++t) { size_t own = splits_of(&g->trees[t]), n = g->trees[t].node_count; ensemble_entry(w, g, in, lists[i].list, t, splits, leaves); splits += own; leaves += n > 1 ? n-own : 1; }
        if (element) { close(w); string(w, 8, lists[i].name); close(w); }
        attribute_end(w, element ? 4 : 7);
    }
    int_attribute(w, "n_targets", (int)g->outputs); int_attribute(w, "aggregate_function", 1); int_attribute(w, "post_transform", 0); string(w, 7, "ai.onnx.ml"); close(w);
    base = gf_onnx_constant(w, "base", 1, g->base, g->outputs, 0); return gf_onnx_node(w, "Add", output, "tree_sum", base.text, NULL, NULL, 0); /* the operator has no base values */
}
gf_onnx_name gf_onnx_trees(gf_onnx_writer *w, const gf_gbdt *g, const gf_onnx_scaling *in, const char *output) {
    if (g->outputs > INT32_MAX) { fail(w, GF_OVERFLOW); return named(output, 0, 0); }
    if (gf_onnx_tree_operators(g) == GF_ONNX_ML5) return ensemble_node(w, g, in, output);
    tree_node(w, g, in, output); return named(output, 0, 0);
}
gf_onnx_name gf_onnx_tree_probabilities(gf_onnx_writer *w, const gf_gbdt *g, const gf_onnx_scaling *in) {
    static const gf_onnx_attribute axis[] = {{"axis", 1}}; const double one = 1; gf_onnx_name s = gf_onnx_trees(w, g, in, "tree_scores"), p, q; if (g->outputs > 1) return gf_onnx_node(w, "Softmax", NULL, s.text, NULL, NULL, axis, 1);
    p = gf_onnx_node(w, "Sigmoid", NULL, s.text, NULL, NULL, NULL, 0); q = gf_onnx_constant(w, "one", 1, &one, 1, 0); q = gf_onnx_node(w, "Sub", NULL, q.text, p.text, NULL, NULL, 0); return gf_onnx_node(w, "Concat", NULL, q.text, p.text, NULL, axis, 1);
}
static gf_status write_trees(const gf_gbdt *g, int classes, const gf_onnx_names *names, void *out, size_t capacity, size_t *written) {
    gf_onnx_writer w; gf_status status; if (!written || (classes && g && g->classes < 2)) return GF_INVALID_ARGUMENT;
    status = gf_onnx_check_trees(g); if (status != GF_OK) return status;
    gf_onnx_begin(&w, out, capacity, "trees", gf_onnx_tree_operators(g), g->inputs);
    if (classes) { gf_onnx_name p = gf_onnx_tree_probabilities(&w, g, NULL); gf_onnx_classes(&w, p.text, p.text, g->classes); }
    else { const char *name = g->classes ? "scores" : "value"; gf_onnx_trees(&w, g, NULL, name); gf_onnx_output(&w, name, FLOAT, g->outputs); }
    return gf_onnx_end(&w, "trees", g->inputs, g->classes, names, NULL, NULL, written);
}
gf_status gf_onnx_gbdt_write(const gf_gbdt *g, const gf_onnx_names *names, void *out, size_t capacity, size_t *written) { return out ? write_trees(g, 0, names, out, capacity, written) : GF_INVALID_ARGUMENT; }
gf_status gf_onnx_gbdt_size(const gf_gbdt *g, const gf_onnx_names *names, size_t *size) { return counted(write_trees(g, 0, names, NULL, 0, size)); }
gf_status gf_onnx_gbdt_probabilities_write(const gf_gbdt *g, const gf_onnx_names *names, void *out, size_t capacity, size_t *written) { return out ? write_trees(g, 1, names, out, capacity, written) : GF_INVALID_ARGUMENT; }
gf_status gf_onnx_gbdt_probabilities_size(const gf_gbdt *g, const gf_onnx_names *names, size_t *size) { return counted(write_trees(g, 1, names, NULL, 0, size)); }
