/* SPDX-License-Identifier: Apache-2.0 */
/* Reader for tabular ONNX models, with its own protocol buffer decoder. */
#include "gofast/onnx.h"
#include "auto_internal.h"
#include <math.h>
#include <string.h>
#define MAX_STEPS 256
typedef struct { const unsigned char *p; size_t n; } bytes_t;
typedef struct { bytes_t in; size_t at; unsigned field, wire; uint64_t number; bytes_t data; } reader;
typedef struct { bytes_t node; size_t output; } step;
typedef struct {
    arena a; bytes_t file, graph; gf_onnx_report *report; size_t width;
    double *scale, *shift; int scaled;           /* pending on the inputs of the next learner */
    gf_dense_layer *layers; size_t count; int activated;
    int trees, link, binary, probabilities;      /* link: 0 none, 1 sigmoid, 2 softmax */
    gf_gbdt model; gf_label *labels; size_t label_count;
} context;
static int is(bytes_t b, const char *s) { size_t n = strlen(s); return b.n == n && !memcmp(b.p, s, n); }
static int same(bytes_t a, bytes_t b) { return a.n == b.n && (!a.n || !memcmp(a.p, b.p, a.n)); }
static gf_status refuse(context *c, const char *reason, bytes_t op) { if (c->report) { c->report->reason = reason; c->report->operation.data = (const char *)op.p; c->report->operation.length = op.n; } return GF_INVALID_FORMAT; }
static int varint(const bytes_t *b, size_t *at, uint64_t *v) { unsigned shift = 0; *v = 0; while (*at < b->n && shift < 64) { unsigned char x = b->p[(*at)++]; *v |= (uint64_t)(x & 127) << shift; if (!(x & 128)) return 1; shift += 7; } return 0; }
static reader open(bytes_t b) { reader r; memset(&r, 0, sizeof r); r.in = b; return r; }
/* 1 with a field, 0 at the end, -1 for a damaged message. */
static int next(reader *r) {
    uint64_t v; if (r->at == r->in.n) return 0;
    if (!varint(&r->in, &r->at, &v) || v >> 3 == 0 || v >> 3 > 536870911) return -1;
    r->field = (unsigned)(v >> 3); r->wire = (unsigned)(v & 7); r->data.p = NULL; r->data.n = 0; r->number = 0;
    if (r->wire == 0) return varint(&r->in, &r->at, &r->number) ? 1 : -1;
    if (r->wire == 1 || r->wire == 5) v = r->wire == 1 ? 8 : 4; else if (r->wire != 2 || !varint(&r->in, &r->at, &v)) return -1;
    if (v > r->in.n-r->at) return -1;
    r->data.p = r->in.p+r->at; r->data.n = (size_t)v; r->at += (size_t)v; return 1;
}
/* The index-th field with this number; 0 if there is none. */
static int find(bytes_t message, unsigned field, size_t index, bytes_t *out) { reader r = open(message); while (next(&r) == 1) if (r.field == field && r.wire == 2 && !index--) { *out = r.data; return 1; } return 0; }
static size_t occurrences(bytes_t message, unsigned field) { reader r = open(message); size_t n = 0; while (next(&r) == 1) n += r.field == field; return n; }
static uint64_t number(bytes_t message, unsigned field, uint64_t otherwise) { reader r = open(message); while (next(&r) == 1) if (r.field == field && r.wire == 0) otherwise = r.number; return otherwise; }
static int well_formed(bytes_t message) { reader r = open(message); int s; while ((s = next(&r)) == 1) {} return s == 0; }
static double little(const unsigned char *p, size_t size) { uint64_t u = 0; size_t i; for (i = 0; i < size; ++i) u |= (uint64_t)p[i] << 8*i; if (size == 8) { double d; memcpy(&d, &u, 8); return d; } { uint32_t w = (uint32_t)u; float f; memcpy(&f, &w, 4); return f; } }
static bytes_t op_of(bytes_t node) { bytes_t op = {NULL, 0}; find(node, 4, 0, &op); return op; }
static int attribute(bytes_t node, const char *name, bytes_t *out) { size_t i; bytes_t n; for (i = 0; find(node, 5, i, out); ++i) if (find(*out, 1, 0, &n) && is(n, name)) return 1; return 0; }
static uint64_t int_attribute(bytes_t node, const char *name, uint64_t otherwise) { bytes_t a; return attribute(node, name, &a) ? number(a, 3, 0) : otherwise; }
static double float_attribute(bytes_t node, const char *name, double otherwise) { bytes_t a; if (attribute(node, name, &a)) { reader r = open(a); while (next(&r) == 1) if (r.field == 2 && r.wire == 5) otherwise = little(r.data.p, 4); } return otherwise; }
static bytes_t text_attribute(bytes_t node, const char *name, const char *otherwise) { bytes_t a, s; if (attribute(node, name, &a) && find(a, 4, 0, &s)) return s; s.p = (const unsigned char *)otherwise; s.n = strlen(otherwise); return s; }
/* Repeated numbers, packed or not, as doubles or integers. */
static size_t numbers(bytes_t message, unsigned field, size_t size, double *floats, int64_t *ints) {
    reader r = open(message); size_t n = 0;
    while (next(&r) == 1) if (r.field == field) {
        if (ints || !size) { if (r.wire == 0) { if (ints) ints[n] = (int64_t)r.number; ++n; } else { size_t at = 0; uint64_t v; while (at < r.data.n && varint(&r.data, &at, &v)) { if (ints) ints[n] = (int64_t)v; ++n; } } }
        else { size_t at; for (at = 0; r.data.n-at >= size && at < r.data.n; at += size) { if (floats) floats[n] = little(r.data.p+at, size); ++n; } }
    }
    return n;
}
static gf_status floats_of(context *c, bytes_t node, const char *name, double **out, size_t *count) { bytes_t t; arena *a = &c->a; *count = 0; *out = NULL; if (!attribute(node, name, &t)) return GF_OK; *count = numbers(t, 7, 4, NULL, NULL); if (*count) { size_t i; TOP(*out, *count); numbers(t, 7, 4, *out, NULL); for (i = 0; i < *count; ++i) if (!isfinite((*out)[i])) return refuse(c, "a number is not finite", op_of(node)); } return GF_OK; }
static gf_status ints_of(context *c, bytes_t node, const char *name, int64_t **out, size_t *count) { bytes_t t; arena *a = &c->a; *count = 0; *out = NULL; if (!attribute(node, name, &t)) return GF_OK; *count = numbers(t, 8, 0, NULL, NULL); if (*count) { TOP(*out, *count); numbers(t, 8, 0, NULL, *out); } return GF_OK; }

static int input_name(bytes_t node, size_t i, bytes_t *name) { return find(node, 1, i, name) && name->n; }
static int producer(const context *c, bytes_t name, bytes_t *node, size_t *output) {
    reader g = open(c->graph); bytes_t o; size_t i; while (next(&g) == 1) if (g.field == 1 && g.wire == 2) for (i = 0; find(g.data, 2, i, &o); ++i) if (o.n && same(o, name)) { *node = g.data; *output = i; return 1; }
    return 0;
}
/* A constant tensor: an initializer or the output of a Constant node. */
static int constant(const context *c, bytes_t name, bytes_t *tensor) {
    int hops; bytes_t node, n; size_t o;
    for (hops = 0; hops < 16; ++hops) { /* through Identity nodes, which may form a cycle */
        reader g = open(c->graph); while (next(&g) == 1) if (g.field == 5 && g.wire == 2 && find(g.data, 8, 0, &n) && same(n, name)) { *tensor = g.data; return 1; }
        if (!producer(c, name, &node, &o)) return 0;
        if (is(op_of(node), "Constant")) { bytes_t a; return attribute(node, "value", &a) && find(a, 5, 0, tensor); }
        if (!is(op_of(node), "Identity") || !find(node, 1, 0, &name)) return 0;
    }
    return 0;
}
/* The numbers of a tensor; its last two dimensions are in dims. */
static gf_status tensor_values(context *c, bytes_t t, bytes_t op, int missing, double **values, size_t *count, size_t dims[2]) {
    arena *a = &c->a; bytes_t rawdata; int64_t d[8]; size_t n, i, total = 1, elements, size; uint64_t type;
    n = numbers(t, 1, 0, NULL, NULL); if (n > 8) return refuse(c, "a constant has too many dimensions", op);
    numbers(t, 1, 0, NULL, d); dims[0] = dims[1] = 1;
    for (i = 0; i < n; ++i) { if (d[i] < 1 || (uint64_t)d[i] > SIZE_MAX/16/total) return refuse(c, "a constant has an invalid shape", op); total *= (size_t)d[i]; if (d[i] > 1 || i+2 >= n) { if (i+2 == n) dims[0] = (size_t)d[i]; else if (i+1 == n) dims[1] = (size_t)d[i]; else if (d[i] > 1) return refuse(c, "a constant has more than two dimensions", op); } }
    type = number(t, 2, 0); if (type != 1 && type != 11) return refuse(c, "a constant is not float or double", op);
    if (number(t, 14, 0)) return refuse(c, "the weights are in another file", op);
    size = type == 1 ? 4 : 8; if (find(t, 9, 0, &rawdata)) { elements = rawdata.n/size; if (elements != total || rawdata.n%size) return refuse(c, "a constant has the wrong size", op); TOP(*values, total); for (i = 0; i < total; ++i) (*values)[i] = little(rawdata.p+i*size, size); }
    else { elements = numbers(t, type == 1 ? 4 : 10, size, NULL, NULL); if (elements != total) return refuse(c, "a constant has the wrong size", op); TOP(*values, total); numbers(t, type == 1 ? 4 : 10, size, *values, NULL); }
    for (i = 0; i < total; ++i) if (!isfinite((*values)[i]) && !(missing && isnan((*values)[i]))) return refuse(c, "a weight is not finite", op);
    *count = total; return GF_OK;
}
static gf_status tensor(context *c, bytes_t node, size_t index, double **values, size_t *count, size_t dims[2]) {
    bytes_t name, t; if (!input_name(node, index, &name) || !constant(c, name, &t)) return refuse(c, "an input has to be a constant", op_of(node));
    return tensor_values(c, t, op_of(node), 0, values, count, dims);
}
/* x becomes scale*x + shift: in the last layer, in the trees, or, before a
 * learner and after an activation, in the inputs of the next layer. */
static gf_status affine(context *c, const double *scale, size_t ns, const double *shift, size_t nt, bytes_t op) {
    size_t i, j, n = c->trees ? c->model.outputs : c->count ? c->layers[c->count-1].outputs : c->width; const double one = 1, zero = 0; if (!scale) { scale = &one; ns = 1; } if (!shift) { shift = &zero; nt = 1; }
    if ((ns != 1 && ns != n) || (nt != 1 && nt != n)) return refuse(c, "a scaling has the wrong size", op);
#define S(i) scale[ns == 1 ? 0 : (i)]
#define T(i) shift[nt == 1 ? 0 : (i)]
    if (c->trees) {
        if (c->link || c->probabilities) return refuse(c, "probabilities are scaled", op);
        for (i = 0; i < n; ++i) ((double *)(uintptr_t)c->model.base)[i] = c->model.base[i]*S(i)+T(i);
        for (i = 0; i < c->model.tree_count; ++i) { gf_tree_node *v = (gf_tree_node *)(uintptr_t)c->model.trees[i].nodes; for (j = 0; j < c->model.trees[i].node_count; ++j) v[j].value *= S(i%n); }
    } else if (c->count && !c->activated) {
        gf_dense_layer *l = &c->layers[c->count-1];
        for (i = 0; i < n; ++i) { if (l->gain) { l->gain[i] *= S(i); l->shift[i] = l->shift[i]*S(i)+T(i); } else { for (j = 0; j < l->inputs; ++j) l->weights[i*l->inputs+j] *= S(i); l->biases[i] = l->biases[i]*S(i)+T(i); } }
    } else {
        arena *a = &c->a; if (!c->scaled) { TOP(c->scale, n); TOP(c->shift, n); for (i = 0; i < n; ++i) { c->scale[i] = 1; c->shift[i] = 0; } c->scaled = 1; }
        for (i = 0; i < n; ++i) { c->scale[i] *= S(i); c->shift[i] = c->shift[i]*S(i)+T(i); }
    }
#undef S
#undef T
    return GF_OK;
}
static gf_status add_layer(context *c, size_t in, size_t out, gf_dense_layer **layer, bytes_t op) {
    arena *a = &c->a; gf_dense_layer *l; size_t have = c->count ? c->layers[c->count-1].outputs : c->width;
    if (c->trees) return refuse(c, "a second learner follows the trees", op);
    if (in != have) return refuse(c, "a layer does not fit the one before", op);
    if (c->count && !c->activated) c->layers[c->count-1].activation = GF_LINEAR;
    if (c->count >= 64) return refuse(c, "more than 64 layers", op);
    l = &c->layers[c->count++]; memset(l, 0, sizeof *l); l->inputs = in; l->outputs = out; l->activation = GF_LINEAR; if (in > SIZE_MAX/sizeof(double)/out) return GF_OVERFLOW;
    NEW(l->weights, in*out); NEW(l->biases, out); memset(l->biases, 0, out*sizeof(double)); c->activated = 0; *layer = l; return GF_OK;
}
static void fold_inputs(context *c, gf_dense_layer *l) { size_t i, j; if (!c->scaled) return; for (i = 0; i < l->outputs; ++i) for (j = 0; j < l->inputs; ++j) { double *w = &l->weights[i*l->inputs+j]; l->biases[i] += *w*c->shift[j]; *w *= c->scale[j]; } c->scaled = 0; }
static gf_status dense(context *c, bytes_t node, bytes_t op) {
    int gemm = is(op, "Gemm"), transposed = gemm && int_attribute(node, "transB", 0); size_t dims[2], n, i, j, in, out; double *w, *b, alpha = gemm ? float_attribute(node, "alpha", 1) : 1, beta = gemm ? float_attribute(node, "beta", 1) : 1; gf_dense_layer *l; bytes_t name; gf_status status;
    if (gemm && int_attribute(node, "transA", 0)) return refuse(c, "Gemm with transA", op);
    TRY(tensor(c, node, 1, &w, &n, dims)); out = transposed ? dims[0] : dims[1]; in = transposed ? dims[1] : dims[0]; TRY(add_layer(c, in, out, &l, op));
    for (i = 0; i < out; ++i) for (j = 0; j < in; ++j) l->weights[i*in+j] = alpha*(transposed ? w[i*in+j] : w[j*out+i]);
    if (gemm && input_name(node, 2, &name)) { TRY(tensor(c, node, 2, &b, &n, dims)); if (n != out && n != 1) return refuse(c, "a bias has the wrong size", op); for (i = 0; i < out; ++i) l->biases[i] = beta*b[n == 1 ? 0 : i]; }
    fold_inputs(c, l); return GF_OK;
}
static gf_status class_labels(context *c, bytes_t node, bytes_t op) {
    arena *a = &c->a; bytes_t t, s; size_t i, n = 0; int64_t *ints; gf_status status;
    if (attribute(node, "classlabels_strings", &t) || attribute(node, "classlabels_int64s", &t)) n = occurrences(t, 9);
    if (n) { NEW(c->labels, n); for (i = 0; i < n; ++i) { char *text; if (!find(t, 9, i, &s)) return refuse(c, "damaged class names", op); NEW(text, s.n+1); memcpy(text, s.p, s.n); c->labels[i].data = text; c->labels[i].length = s.n; } }
    else { TRY(ints_of(c, node, "classlabels_int64s", &ints, &n)); if (!n) TRY(ints_of(c, node, "classlabels_ints", &ints, &n)); if (n) NEW(c->labels, n);
        for (i = 0; i < n; ++i) { char *text, digits[24]; size_t k = 0, j; uint64_t v = ints[i] < 0 ? 0-(uint64_t)ints[i] : (uint64_t)ints[i]; do { digits[k++] = (char)('0'+v%10); v /= 10; } while (v); if (ints[i] < 0) digits[k++] = '-'; NEW(text, k+1); for (j = 0; j < k; ++j) text[j] = digits[k-1-j]; c->labels[i].data = text; c->labels[i].length = k; } }
    if (n < 2) return refuse(c, "a classifier needs at least two classes", op);
    c->label_count = n; return GF_OK;
}
static gf_status linear(context *c, bytes_t node, size_t output, bytes_t op) {
    double *w, *b; size_t nw, nb, rows, i, in; gf_dense_layer *l; bytes_t post = text_attribute(node, "post_transform", "NONE"); int classifier = is(op, "LinearClassifier"); gf_status status;
    TRY(floats_of(c, node, "coefficients", &w, &nw)); TRY(floats_of(c, node, "intercepts", &b, &nb));
    if (classifier) { if (output != 1) return refuse(c, "the output has to be the scores, not the label", op); TRY(class_labels(c, node, op)); rows = nb ? nb : c->label_count; } else { rows = (size_t)int_attribute(node, "targets", 1); if (!is(post, "NONE")) return refuse(c, "post_transform of a regression", op); }
    if (!rows || !nw || nw%rows || (nb && nb != rows)) return refuse(c, "coefficients and intercepts do not match", op);
    in = nw/rows; TRY(add_layer(c, in, rows, &l, op)); memcpy(l->weights, w, nw*sizeof *w); if (nb) memcpy(l->biases, b, nb*sizeof *b); fold_inputs(c, l); if (!classifier) return GF_OK;
    if (is(post, "SOFTMAX") && rows == c->label_count) { l->activation = GF_SOFTMAX; c->activated = c->probabilities = 1; return GF_OK; }
    if (is(post, "LOGISTIC") && c->label_count == 2 && rows == 2) { /* sigmoid(s) and sigmoid(-s) */
        for (i = 0; i < in; ++i) if (l->weights[i] != -l->weights[in+i]) return refuse(c, "one-vs-rest probabilities; train a softmax model", op);
        if (l->biases[0] != -l->biases[1]) return refuse(c, "one-vs-rest probabilities; train a softmax model", op);
        memmove(l->weights, l->weights+in, in*sizeof(double)); l->biases[0] = l->biases[1]; l->outputs = rows = 1;
    }
    if (is(post, "LOGISTIC") && c->label_count == 2 && rows == 1) { l->activation = GF_SIGMOID; c->activated = c->binary = c->probabilities = 1; return GF_OK; }
    return refuse(c, "scores or one-vs-rest probabilities; train a softmax model", op);
}
/* The largest double that rounds to t as a float, so that x <= t holds for
 * doubles as it does for the float32 input of a runtime. */
static double float_threshold(double t) {
    float f = (float)t, up = nextafterf(f, INFINITY); double middle; uint32_t bits; if (!isfinite(up)) return f;
    middle = f+((double)up-f)/2; memcpy(&bits, &f, 4); return bits & 1 ? nextafter(middle, -INFINITY) : middle;
}
static gf_status trees(context *c, bytes_t node, size_t output, bytes_t op) {
    arena *a = &c->a; int classifier = is(op, "TreeEnsembleClassifier"); int64_t *tree, *id, *feature, *yes, *no, *missing, *leaf_tree, *leaf_node, *leaf_target; double *value, *weight, *base, *bases; size_t n, k, i, j, t, nm, nb, tree_count = 0, targets, rounds = 0, *start, *uses, *place, total; bytes_t modes, post = text_attribute(node, "post_transform", "NONE"), aggregate = text_attribute(node, "aggregate_function", "SUM"); unsigned char *swapped, *leaf; double *leaf_value, factor = 1; gf_tree *out; gf_status status;
    static const char *const names[2][4] = {{"target_treeids","target_nodeids","target_ids","target_weights"},{"class_treeids","class_nodeids","class_ids","class_weights"}};
    if (c->count || c->trees) return refuse(c, "trees after another learner", op);
#define SAME(call) do { TRY(call); if (k != n) return refuse(c, "tree lists of different lengths", op); } while (0)
    TRY(ints_of(c, node, "nodes_treeids", &tree, &n)); if (!n) return refuse(c, "no tree nodes", op);
    SAME(ints_of(c, node, "nodes_nodeids", &id, &k)); SAME(ints_of(c, node, "nodes_featureids", &feature, &k)); SAME(ints_of(c, node, "nodes_truenodeids", &yes, &k)); SAME(ints_of(c, node, "nodes_falsenodeids", &no, &k)); SAME(floats_of(c, node, "nodes_values", &value, &k));
    TRY(ints_of(c, node, "nodes_missing_value_tracks_true", &missing, &nm)); if (nm && nm != n) return refuse(c, "tree lists of different lengths", op);
    if (!attribute(node, "nodes_modes", &modes) || occurrences(modes, 9) != n) return refuse(c, "tree lists of different lengths", op);
    TRY(ints_of(c, node, names[classifier][0], &leaf_tree, &nb)); { size_t all = n; n = nb; SAME(ints_of(c, node, names[classifier][1], &leaf_node, &k)); SAME(ints_of(c, node, names[classifier][2], &leaf_target, &k)); SAME(floats_of(c, node, names[classifier][3], &weight, &k)); n = all; k = nb; }
#undef SAME
    { size_t leaves = k; TRY(floats_of(c, node, "base_values", &base, &nb));
      if (classifier) { if (output != 1) return refuse(c, "the output has to be the scores, not the label", op); TRY(class_labels(c, node, op)); targets = c->label_count; } else { targets = (size_t)int_attribute(node, "n_targets", 1); if (!is(post, "NONE")) return refuse(c, "post_transform of a regression", op); }
      if (!targets || targets > 65536 || (nb && nb != targets && nb != 1)) return refuse(c, "base values do not match the targets", op);
      for (i = 0; i < n; ++i) if (!i || tree[i] != tree[i-1]) ++tree_count;
      TOP(start, tree_count+1); for (t = 0, i = 0; i < n; ++i) if (!i || tree[i] != tree[i-1]) start[t++] = i;
      start[t] = n; for (t = 1; t < tree_count; ++t) if (tree[start[t]] <= tree[start[t-1]]) return refuse(c, "trees are not in order", op);
      TOP(swapped, n); TOP(leaf, n); if (targets > SIZE_MAX/sizeof(double)/n) return GF_OVERFLOW;
      TOP(leaf_value, n*targets); memset(leaf_value, 0, n*targets*sizeof *leaf_value); TOP(uses, targets); memset(uses, 0, targets*sizeof *uses);
      { reader r = open(modes); for (i = 0; next(&r) == 1;) if (r.field == 9 && r.wire == 2) { bytes_t m = r.data; int lt = is(m, "BRANCH_LT") || is(m, "BRANCH_GTE"), gt = is(m, "BRANCH_GTE") || is(m, "BRANCH_GT"); leaf[i] = is(m, "LEAF"); swapped[i] = (unsigned char)gt; if (!leaf[i] && !lt && !gt && !is(m, "BRANCH_LEQ")) return refuse(c, "trees may compare with <=, <, >= and > only", op); if (!leaf[i]) value[i] = float_threshold(lt ? nextafterf((float)value[i], -INFINITY) : value[i]); ++i; } }
      for (t = 0, i = 0; i < leaves; ++i) { size_t lo = 0, hi = tree_count; while (lo < hi) { size_t mid = lo+(hi-lo)/2; if (tree[start[mid]] < leaf_tree[i]) lo = mid+1; else hi = mid; }
          if (lo == tree_count || tree[start[lo]] != leaf_tree[i] || leaf_target[i] < 0 || (uint64_t)leaf_target[i] >= targets) return refuse(c, "a leaf value without a leaf", op);
          for (j = leaf_node[i] >= 0 && (uint64_t)leaf_node[i] < start[lo+1]-start[lo] && id[start[lo]+(size_t)leaf_node[i]] == leaf_node[i] ? start[lo]+(size_t)leaf_node[i] : start[lo]; j < start[lo+1] && id[j] != leaf_node[i]; ++j) {}
          if (j == start[lo+1] || !leaf[j]) return refuse(c, "a leaf value without a leaf", op);
          leaf_value[j*targets+(size_t)leaf_target[i]] += weight[i]; } }
    if (is(aggregate, "AVERAGE")) factor = 1/(double)tree_count; else if (!is(aggregate, "SUM")) return refuse(c, "trees may be summed or averaged only", op);
    NEW(bases, targets); for (i = 0; i < targets; ++i) bases[i] = nb ? base[nb == 1 ? 0 : i] : 0;
    if (classifier) {
        if (is(post, "LOGISTIC") && targets == 2) { /* one score, for the second class, under either index */
            int first = 0, second = 0; for (i = 0; i < n; ++i) { first |= leaf_value[2*i] != 0; second |= leaf_value[2*i+1] != 0; } if (first && second) return refuse(c, "one-vs-rest probabilities; train a softmax model", op);
            for (i = 0; i < n; ++i) leaf_value[i] = leaf_value[2*i]+leaf_value[2*i+1];
            bases[0] = nb == 1 ? base[0] : bases[0]+bases[1]; targets = 1; c->link = 1;
        } else if (is(post, "SOFTMAX")) { c->link = 2; if (targets == 2) { for (i = 0; i < n; ++i) leaf_value[i] = leaf_value[2*i+1]-leaf_value[2*i]; bases[0] = bases[1]-bases[0]; targets = 1; } }
        else return refuse(c, "scores instead of probabilities (post_transform)", op);
        c->probabilities = 1;
    }
    /* a tree per target it has values for */
    TOP(place, tree_count*targets); for (t = 0; t < tree_count; ++t) for (j = 0; j < targets; ++j) { int used = targets == 1; for (i = start[t]; i < start[t+1]; ++i) used |= leaf_value[i*targets+j] != 0; place[t*targets+j] = used ? uses[j]++ : SIZE_MAX; }
    for (j = 0; j < targets; ++j) if (uses[j] > rounds) rounds = uses[j];
    if (!rounds) rounds = 1;
    if (rounds > SIZE_MAX/targets/sizeof *out) return GF_OVERFLOW;
    total = rounds*targets; NEW(out, total); memset(out, 0, total*sizeof *out);
    for (t = 0; t < tree_count; ++t) for (j = 0; j < targets; ++j) if (place[t*targets+j] != SIZE_MAX) {
        size_t size = start[t+1]-start[t], from = start[t]; gf_tree_node *v; if (size >= GF_TREE_LEAF) return GF_OVERFLOW;
        NEW(v, size); memset(v, 0, size*sizeof *v); out[place[t*targets+j]*targets+j].nodes = v; out[place[t*targets+j]*targets+j].node_count = size;
        for (i = 0; i < size; ++i) {
            size_t side, child[2], x = from+i; if (leaf[x]) { v[i].feature = GF_TREE_LEAF; v[i].left = v[i].right = GF_TREE_LEAF; v[i].value = leaf_value[x*targets+j]*factor; continue; }
            for (side = 0; side < 2; ++side) { int64_t want = side ? no[x] : yes[x]; size_t p = want >= 0 && (uint64_t)want < size && id[from+(size_t)want] == want ? (size_t)want : 0; while (p < size && id[from+p] != want) ++p; if (p == size) return refuse(c, "a tree node without its child", op); child[side] = p; }
            if (feature[x] < 0 || (uint64_t)feature[x] >= c->width) return refuse(c, "a tree uses a feature the input does not have", op);
            v[i].feature = (uint32_t)feature[x]; v[i].threshold = value[x]; v[i].missing_left = (nm && missing[x]) != swapped[x]; v[i].left = (uint32_t)child[swapped[x]]; v[i].right = (uint32_t)child[!swapped[x]];
            if (c->scaled) { double s = c->scale[v[i].feature]; if (!(s > 0)) return refuse(c, "trees on inputs scaled by zero or less", op); v[i].threshold = (v[i].threshold-c->shift[v[i].feature])/s; }
        }
    }
    for (i = 0; i < total; ++i) if (!out[i].nodes) { gf_tree_node *v; NEW(v, 1); memset(v, 0, sizeof *v); v->feature = v->left = v->right = GF_TREE_LEAF; out[i].nodes = v; out[i].node_count = 1; }
    memset(&c->model, 0, sizeof c->model); c->model.inputs = c->width; c->model.outputs = targets; c->model.classes = targets > 1 ? targets : c->link ? 2 : 0; c->model.base = bases; c->model.trees = out; c->model.tree_count = total; c->trees = 1; c->scaled = 0; return GF_OK;
}
/* TreeEnsemble of ai.onnx.ml 5: nodes that split and leaves are counted apart,
 * over all trees. Equality and sets become sets of categories. */
typedef struct { size_t id, child; int leaf; } visit;
static gf_status tensor_attribute(context *c, bytes_t node, const char *name, bytes_t op, int missing, double **v, size_t *n) { bytes_t t; size_t dims[2]; *n = 0; *v = NULL; return attribute(node, name, &t) && find(t, 5, 0, &t) ? tensor_values(c, t, op, missing, v, n, dims) : GF_OK; }
static gf_status ensemble(context *c, bytes_t node, bytes_t op) {
    arena *a = &c->a; int64_t *feature, *yes, *no, *yes_leaf, *no_leaf, *missing, *roots, *target; double *split, *weight, *member, *bases, factor = 1; size_t n, k, i, j, t, nm, members, leaves, tree_count, targets, rounds = 0, *uses, *from, *size, total; unsigned char *mode, *used; bytes_t m, data; visit *queue; gf_tree *out = NULL; int pass; uint64_t post = int_attribute(node, "post_transform", 0), aggregate = int_attribute(node, "aggregate_function", 1); gf_status status;
    if (c->count || c->trees) return refuse(c, "trees after another learner", op);
#define SAME(call) do { TRY(call); if (k != n) return refuse(c, "tree lists of different lengths", op); } while (0)
    TRY(ints_of(c, node, "nodes_featureids", &feature, &n)); if (!n) return refuse(c, "no tree nodes", op);
    SAME(ints_of(c, node, "nodes_truenodeids", &yes, &k)); SAME(ints_of(c, node, "nodes_falsenodeids", &no, &k)); SAME(ints_of(c, node, "nodes_trueleafs", &yes_leaf, &k)); SAME(ints_of(c, node, "nodes_falseleafs", &no_leaf, &k)); SAME(tensor_attribute(c, node, "nodes_splits", op, 1, &split, &k));
    TRY(ints_of(c, node, "nodes_missing_value_tracks_true", &missing, &nm)); if (nm && nm != n) return refuse(c, "tree lists of different lengths", op);
    TOP(mode, n); if (!attribute(node, "nodes_modes", &m) || !find(m, 5, 0, &m)) return refuse(c, "tree lists of different lengths", op);
    if (find(m, 9, 0, &data)) { if (data.n != n) return refuse(c, "tree lists of different lengths", op); memcpy(mode, data.p, n); }
    else { int64_t *v; if (numbers(m, 5, 0, NULL, NULL) != n) return refuse(c, "tree lists of different lengths", op); TOP(v, n); numbers(m, 5, 0, NULL, v); for (i = 0; i < n; ++i) mode[i] = v[i] < 0 || v[i] > 6 ? 7 : (unsigned char)v[i]; }
    TRY(tensor_attribute(c, node, "membership_values", op, 1, &member, &members)); TRY(tensor_attribute(c, node, "leaf_weights", op, 0, &weight, &leaves)); { size_t all = n; n = leaves; SAME(ints_of(c, node, "leaf_targetids", &target, &k)); n = all; }
#undef SAME
    TRY(ints_of(c, node, "tree_roots", &roots, &tree_count)); if (!tree_count || !leaves) return refuse(c, "no tree nodes", op);
    targets = (size_t)int_attribute(node, "n_targets", 1); if (!targets || targets > 65536) return refuse(c, "base values do not match the targets", op);
    if (aggregate > 1) return refuse(c, "trees may be summed or averaged only", op);
    if (!aggregate) factor = 1/(double)tree_count;
    if (post && !(post == 1 && targets > 1) && !(post == 2 && targets == 1)) return refuse(c, "post_transform of a regression", op);
    for (i = 0; i < leaves; ++i) if (target[i] < 0 || (uint64_t)target[i] >= targets) return refuse(c, "a leaf value without a leaf", op);
    TOP(from, n); TOP(size, n);
    for (i = 0, k = 0; i < n; ++i) { int64_t f = feature[i]; from[i] = k; size[i] = 1;
        if (mode[i] > 6) return refuse(c, "an unknown comparison in trees", op);
        if (f < 0 || (uint64_t)f >= c->width) return refuse(c, "a tree uses a feature the input does not have", op);
        if (mode[i] == 6) { while (k < members && !isnan(member[k])) ++k; size[i] = k-from[i]; if (!size[i]) return refuse(c, "a set without values in trees", op); ++k; for (j = from[i]; j+1 < from[i]+size[i]; ++j) { size_t at = j+1; double v = member[at]; while (at > from[i] && member[at-1] > v) { member[at] = member[at-1]; --at; } member[at] = v; } for (j = from[i]; j < from[i]+size[i]; ++j) if (member[j] != floor(member[j]) || fabs(member[j]) > INT32_MAX || (j > from[i] && member[j] == member[j-1])) return refuse(c, "a set with other values than whole numbers in trees", op); }
        else if (isnan(split[i])) return refuse(c, "a number is not finite", op);
        else if (mode[i] >= 4 && (split[i] != floor(split[i]) || fabs(split[i]) > INT32_MAX)) return refuse(c, "a set with other values than whole numbers in trees", op);
        if (mode[i] >= 4 && c->scaled) return refuse(c, "sets on scaled inputs in trees", op); }
    NEW(bases, targets); memset(bases, 0, targets*sizeof *bases); TOP(uses, targets); TOP(used, targets); if (n > (SIZE_MAX/sizeof *queue-1)/2) return GF_OVERFLOW;
    TOP(queue, 2*n+1);
    for (pass = 0; pass < 2; ++pass) { /* count the trees of every target, then store them */
        memset(uses, 0, targets*sizeof *uses);
        for (t = 0; t < tree_count; ++t) {
            size_t head, tail = 1, codes = 0; int32_t *code = NULL; memset(used, 0, targets); queue[0].id = (size_t)roots[t]; queue[0].leaf = 0; if (roots[t] < 0 || (uint64_t)roots[t] >= n) return refuse(c, "a tree node without its child", op);
            for (head = 0; head < tail; ++head) { visit *v = &queue[head]; int side, swapped; if (v->leaf) { used[target[v->id]] = 1; continue; } i = v->id; if (mode[i] >= 4) codes += size[i];
                v->child = tail; if (tail+2 > 2*n+1) return refuse(c, "damaged trees", op); /* a cycle */
                swapped = mode[i] == 2 || mode[i] == 3 || mode[i] == 5;
                for (side = 0; side < 2; ++side) { int second = side != swapped; int64_t to = second ? no[i] : yes[i]; int leaf = (second ? no_leaf[i] : yes_leaf[i]) != 0; if (to < 0 || (uint64_t)to >= (leaf ? leaves : n)) return refuse(c, "a tree node without its child", op); queue[tail].leaf = leaf; queue[tail++].id = (size_t)to; } }
            if (tail >= GF_TREE_LEAF) return GF_OVERFLOW;
            if (pass && codes) NEW(code, codes);
            for (j = 0; j < targets; ++j) if (used[j] || targets == 1) {
                gf_tree *tree; gf_tree_node *v; size_t at = 0, x; if (!pass) { if (++uses[j] > rounds) rounds = uses[j]; continue; }
                tree = &out[uses[j]++*targets+j]; NEW(v, tail); memset(v, 0, tail*sizeof *v); tree->nodes = v; tree->node_count = tail; tree->categories = code; tree->category_count = codes;
                for (x = 0; x < tail; ++x) { int swapped; i = queue[x].id; if (queue[x].leaf) { v[x].feature = v[x].left = v[x].right = GF_TREE_LEAF; v[x].value = (size_t)target[i] == j ? weight[i]*factor : 0; continue; }
                    swapped = mode[i] == 2 || mode[i] == 3 || mode[i] == 5; v[x].feature = (uint32_t)feature[i]; v[x].left = (uint32_t)queue[x].child; v[x].right = v[x].left+1; v[x].missing_left = (nm && missing[i]) != swapped;
                    if (mode[i] >= 4) { size_t q; v[x].categorical = 1; v[x].category_offset = (uint32_t)at; v[x].category_count = (uint32_t)size[i]; for (q = 0; q < size[i]; ++q) code[at++] = (int32_t)(mode[i] == 6 ? member[from[i]+q] : split[i]); continue; }
                    v[x].threshold = float_threshold(mode[i] == 1 || mode[i] == 2 ? nextafterf((float)split[i], -INFINITY) : split[i]); if (c->scaled) { double s = c->scale[v[x].feature]; if (!(s > 0)) return refuse(c, "trees on inputs scaled by zero or less", op); v[x].threshold = (v[x].threshold-c->shift[v[x].feature])/s; } }
            }
        }
        if (!pass) { if (rounds > SIZE_MAX/targets/sizeof *out) return GF_OVERFLOW; NEW(out, rounds*targets); memset(out, 0, rounds*targets*sizeof *out); }
    }
    total = rounds*targets; for (i = 0; i < total; ++i) if (!out[i].nodes) { gf_tree_node *v; NEW(v, 1); memset(v, 0, sizeof *v); v->feature = v->left = v->right = GF_TREE_LEAF; out[i].nodes = v; out[i].node_count = 1; }
    c->link = post == 1 ? 2 : post == 2; c->probabilities = post == 1;
    memset(&c->model, 0, sizeof c->model); c->model.inputs = c->width; c->model.outputs = targets; c->model.classes = targets > 1 ? targets : c->link ? 2 : 0; c->model.base = bases; c->model.trees = out; c->model.tree_count = total; c->trees = 1; c->scaled = 0; return GF_OK;
}
static gf_status apply(context *c, const step *s) {
    bytes_t node = s->node, op = op_of(node), name, t; double *v, *w, *m, *r; size_t n, k, i, dims[2]; arena *a = &c->a; gf_dense_layer *l = c->count ? &c->layers[c->count-1] : NULL; gf_status status;
    if (find(node, 7, 0, &t) && t.n && !is(t, "ai.onnx") && !is(t, "ai.onnx.ml")) return refuse(c, "operator of an unknown domain", op);
    if (is(op, "Identity") || is(op, "ZipMap") || is(op, "Dropout") || is(op, "Flatten")) return GF_OK;
    if (is(op, "Cast")) return int_attribute(node, "to", 1) == 1 || int_attribute(node, "to", 1) == 11 ? GF_OK : refuse(c, "a cast to another type than float", op);
    if (is(op, "Concat")) { if (!(c->trees ? c->link == 1 && c->model.outputs == 1 : l && c->activated && l->activation == GF_SIGMOID && l->outputs == 1)) return refuse(c, "Concat is read only for the two classes of one sigmoid", op); c->binary = c->probabilities = 1; return GF_OK; }
    if (is(op, "Gemm") || is(op, "MatMul")) return dense(c, node, op);
    if (is(op, "LinearRegressor") || is(op, "LinearClassifier")) return linear(c, node, s->output, op);
    if (is(op, "TreeEnsembleRegressor") || is(op, "TreeEnsembleClassifier")) return trees(c, node, s->output, op);
    if (is(op, "TreeEnsemble")) return ensemble(c, node, op);
    if (is(op, "Scaler")) { size_t no; double *offset; TRY(floats_of(c, node, "offset", &offset, &no)); TRY(floats_of(c, node, "scale", &v, &n)); if (no) { for (i = 0; i < no; ++i) offset[i] = -offset[i]; TRY(affine(c, NULL, 0, offset, no, op)); } return n ? affine(c, v, n, NULL, 0, op) : GF_OK; }
    if (is(op, "Add") || is(op, "Sub") || is(op, "Mul") || is(op, "Div")) {
        size_t at = 0; int first; if (!input_name(node, 0, &name)) return refuse(c, "an operator without inputs", op);
        first = constant(c, name, &t); at = first ? 0 : 1; TRY(tensor(c, node, at, &v, &n, dims));
        if (dims[0] != 1) { if (dims[1] != 1 || n != 1) return refuse(c, "a scaling has to be one number per feature", op); }
        if (is(op, "Add")) return affine(c, NULL, 0, v, n, op);
        if (is(op, "Mul")) return affine(c, v, n, NULL, 0, op);
        if (is(op, "Sub")) { double minus = -1; if (first) return affine(c, &minus, 1, v, n, op); for (i = 0; i < n; ++i) v[i] = -v[i]; return affine(c, NULL, 0, v, n, op); }
        if (first) return refuse(c, "a constant divided by the input", op);
        for (i = 0; i < n; ++i) { if (v[i] == 0) return refuse(c, "a division by zero", op); v[i] = 1/v[i]; } return affine(c, v, n, NULL, 0, op);
    }
    if (is(op, "BatchNormalization")) {
        double epsilon = float_attribute(node, "epsilon", 1e-5); if (int_attribute(node, "training_mode", 0)) return refuse(c, "batch normalization in training mode", op);
        TRY(tensor(c, node, 1, &v, &n, dims)); TRY(tensor(c, node, 2, &w, &k, dims)); if (k != n) return refuse(c, "a scaling has the wrong size", op);
        TRY(tensor(c, node, 3, &m, &k, dims)); if (k != n) return refuse(c, "a scaling has the wrong size", op);
        TRY(tensor(c, node, 4, &r, &k, dims)); if (k != n) return refuse(c, "a scaling has the wrong size", op);
        for (i = 0; i < n; ++i) { if (!(r[i]+epsilon > 0)) return refuse(c, "a variance is not positive", op); v[i] /= sqrt(r[i]+epsilon); w[i] -= m[i]*v[i]; } return affine(c, v, n, w, n, op);
    }
    if (is(op, "LayerNormalization")) {
        if (!l || c->activated || l->gain || c->trees) return refuse(c, "layer normalization has to follow a dense layer", op);
        if (fabs(float_attribute(node, "epsilon", 1e-5)-1e-5) > 1e-9 || ((int64_t)int_attribute(node, "axis", UINT64_MAX) != -1 && int_attribute(node, "axis", UINT64_MAX) != 1)) return refuse(c, "layer normalization needs epsilon 1e-5 and the last axis", op);
        TRY(tensor(c, node, 1, &v, &n, dims)); if (n != l->outputs) return refuse(c, "a normalization has the wrong size", op);
        NEW(l->gain, n); NEW(l->shift, n); memcpy(l->gain, v, n*sizeof *v); memset(l->shift, 0, n*sizeof *v); if (input_name(node, 2, &name)) { TRY(tensor(c, node, 2, &v, &k, dims)); if (k != n) return refuse(c, "a normalization has the wrong size", op); memcpy(l->shift, v, n*sizeof *v); } return GF_OK;
    }
    if (is(op, "Relu") || is(op, "Tanh") || is(op, "Sigmoid") || is(op, "Softmax")) {
        int softmax = is(op, "Softmax"); if (softmax) { int64_t axis = (int64_t)int_attribute(node, "axis", UINT64_MAX); if (axis != -1 && axis != 1) return refuse(c, "softmax over another axis", op); }
        if (c->trees) { if (c->link || !(softmax ? c->model.outputs > 1 : is(op, "Sigmoid") && c->model.outputs == 1)) return refuse(c, "an activation after trees", op); c->link = softmax ? 2 : 1; c->model.classes = softmax ? c->model.outputs : 2; c->probabilities |= softmax; return GF_OK; }
        if (!l || c->activated) return refuse(c, "an activation without a dense layer before it", op);
        l->activation = softmax ? GF_SOFTMAX : is(op, "Relu") ? GF_RELU : is(op, "Tanh") ? GF_TANH : GF_SIGMOID; c->activated = 1; c->probabilities = softmax; return GF_OK;
    }
    return refuse(c, "unknown operator", op);
}
/* ---- metadata ---- */
static int metadata(const context *c, const char *name, bytes_t *value) { size_t i; bytes_t entry, n; for (i = 0; find(c->file, 14, i, &entry); ++i) if (find(entry, 1, 0, &n) && is(n, name)) { value->p = NULL; value->n = 0; find(entry, 2, 0, value); return 1; } return 0; }
typedef struct { bytes_t in; size_t at; } json;
static int mark(json *j, char want) { while (j->at < j->in.n && (j->in.p[j->at] == ' ' || (j->in.p[j->at] >= 9 && j->in.p[j->at] <= 13))) ++j->at; if (j->at < j->in.n && j->in.p[j->at] == (unsigned char)want) { ++j->at; return 1; } return 0; }
static int hex4(json *j, uint32_t *v) { int i; *v = 0; for (i = 0; i < 4; ++i) { int c = j->at < j->in.n ? j->in.p[j->at++] : 0; *v = *v*16+(uint32_t)(c >= '0' && c <= '9' ? c-'0' : c >= 'a' && c <= 'f' ? c-'a'+10 : c >= 'A' && c <= 'F' ? c-'A'+10 : 1 << 20); } return *v < 65536; }
/* The text of a string; without out only its length. */
static int json_text(json *j, char *out, size_t *length) {
    size_t n = 0; static const char from[] = "\"\\/bfnrt", to[] = "\"\\/\b\f\n\r\t"; if (!mark(j, '"')) return 0;
#define PUT(byte) do { if (out) out[n] = (char)(byte); ++n; } while (0)
    while (j->at < j->in.n) {
        unsigned char c = j->in.p[j->at++]; const char *e; uint32_t u, low; if (c == '"') { *length = n; return 1; }
        if (c != '\\') { PUT(c); continue; }
        c = j->at < j->in.n ? j->in.p[j->at++] : 0; if (c == 'u') {
            if (!hex4(j, &u)) return 0;
            if (u >= 0xd800 && u < 0xdc00 && j->in.n-j->at >= 6 && j->in.p[j->at] == '\\' && j->in.p[j->at+1] == 'u') { j->at += 2; if (!hex4(j, &low) || low < 0xdc00 || low > 0xdfff) return 0; u = 0x10000+((u-0xd800) << 10)+(low-0xdc00); }
            if (u < 0x80) PUT(u); else if (u < 0x800) { PUT(0xc0 | u >> 6); PUT(0x80 | (u & 63)); } else if (u < 0x10000) { PUT(0xe0 | u >> 12); PUT(0x80 | (u >> 6 & 63)); PUT(0x80 | (u & 63)); } else { PUT(0xf0 | u >> 18); PUT(0x80 | (u >> 12 & 63)); PUT(0x80 | (u >> 6 & 63)); PUT(0x80 | (u & 63)); }
            continue; }
        e = c ? strchr(from, c) : NULL; if (!e) return 0;
        PUT(to[e-from]); }
#undef PUT
    return 0;
}
/* A list of strings; count is SIZE_MAX if the text is something else. */
static gf_status json_list(context *c, json *j, const gf_label **out, size_t *count) {
    arena *a = &c->a; json start = *j; size_t n = 0, i, length; gf_label *l; *count = SIZE_MAX; *out = NULL; if (!mark(j, '[')) return GF_OK;
    if (!mark(j, ']')) do { if (!json_text(j, NULL, &length)) return GF_OK; ++n; } while (mark(j, ',')); else { *count = 0; return GF_OK; }
    if (!mark(j, ']')) return GF_OK;
    *j = start; mark(j, '['); NEW(l, n); for (i = 0; i < n; ++i) { char *text; json again = *j; json_text(&again, NULL, &length); NEW(text, length+1); json_text(j, text, &length); l[i].data = text; l[i].length = length; mark(j, i+1 < n ? ',' : ']'); }
    *count = n; *out = l; return GF_OK;
}
/* Names count if their number fits; text of other tools is left alone. */
static gf_status read_names(context *c, gf_onnx_model *m) {
    arena *a = &c->a; json j; const gf_label *l; size_t n, i, low = a->low; bytes_t v; gf_status status; j.at = 0;
    if (metadata(c, "features", &j.in)) { TRY(json_list(c, &j, &l, &n)); if (n == m->inputs) m->features = l; else a->low = low; }
    low = a->low; j.at = 0; if (m->classes && metadata(c, "labels", &j.in)) { TRY(json_list(c, &j, &l, &n)); if (n == m->classes) m->labels = l; else a->low = low; }
    if (metadata(c, "target", &v) && v.n) { char *text; NEW(text, v.n); memcpy(text, v.p, v.n); m->target.data = text; m->target.length = v.n; }
    low = a->low; j.at = 0; if (metadata(c, "categories", &j.in) && mark(&j, '[')) { gf_onnx_categories *all; NEW(all, m->inputs); for (i = 0; i < m->inputs; ++i) { TRY(json_list(c, &j, &all[i].values, &all[i].count)); if (all[i].count == SIZE_MAX || !mark(&j, i+1 < m->inputs ? ',' : ']')) break; } if (i == m->inputs) m->categories = all; else a->low = low; }
    return GF_OK;
}
static gf_status constant_named(context *c, const char *prefix, size_t index, int numbered, const double **v, size_t *n) { /* kept in the model */
    arena *a = &c->a; char name[40], digits[24]; size_t k = 0, at = strlen(prefix), dims[2], high = a->high; bytes_t b, t, none = {NULL, 0}; double *from, *to; gf_status status; memcpy(name, prefix, at); if (numbered) { do { digits[k++] = (char)('0'+index%10); index /= 10; } while (index); while (k) name[at++] = digits[--k]; }
    b.p = (const unsigned char *)name; b.n = at; if (!constant(c, b, &t)) return refuse(c, "a damaged calibration", none);
    TRY(tensor_values(c, t, none, 0, &from, n, dims)); NEW(to, *n); memcpy(to, from, *n*sizeof *to); a->high = high; *v = to; return GF_OK;
}
/* Calibration and threshold of a file of gf_onnx_auto_write. */
static gf_status read_calibration(context *c, gf_onnx_model *m) {
    arena *a = &c->a; bytes_t v, b, t, none = {NULL, 0}; gf_calibration *cal = &m->calibration; size_t k = m->classes == 2 ? 1 : m->classes, n, j, high = a->high; gf_status status; if (!m->classes || !metadata(c, "gofast-ml", &v)) return GF_OK;
    if (metadata(c, "calibration", &v)) {
        cal->classes = m->classes; m->calibrated = 1;
        if (is(v, "platt")) { cal->kind = GF_CALIBRATION_PLATT; TRY(constant_named(c, "platt_a", 0, 0, &cal->slope, &n)); if (n != k) return refuse(c, "a damaged calibration", none); TRY(constant_named(c, "platt_b", 0, 0, &cal->intercept, &n)); if (n != k) return refuse(c, "a damaged calibration", none); }
        else if (is(v, "isotonic")) { size_t *offsets; double *x, *y; cal->kind = GF_CALIBRATION_ISOTONIC; NEW(offsets, k+1); offsets[0] = 0; for (j = 0; j < k; ++j) { const double *p; size_t low = a->low; TRY(constant_named(c, "iso_x", j, 1, &p, &n)); a->low = low; offsets[j+1] = offsets[j]+n; }
            NEW(x, offsets[k]); NEW(y, offsets[k]); for (j = 0; j < k; ++j) { const double *p; size_t low = a->low; TRY(constant_named(c, "iso_x", j, 1, &p, &n)); memcpy(x+offsets[j], p, n*sizeof *x); a->low = low; TRY(constant_named(c, "iso_y", j, 1, &p, &n)); a->low = low; if (n != offsets[j+1]-offsets[j]) return refuse(c, "a damaged calibration", none); memcpy(y+offsets[j], p, n*sizeof *y); }
            cal->offsets = offsets; cal->x = x; cal->y = y; cal->step_count = offsets[k]; }
        else return refuse(c, "an unknown calibration", none);
        { double *p; TOP(p, m->classes); for (j = 0; j < m->classes; ++j) p[j] = 1/(double)m->classes; if (gf_calibration_apply(cal, p, m->classes, p, m->classes, 0, 0, &n) != GF_OK) return refuse(c, "a damaged calibration", none); a->high = high; }
    }
    b.p = (const unsigned char *)"threshold"; b.n = 9; if (m->classes == 2 && constant(c, b, &t)) { double *p; size_t dims[2]; TRY(tensor_values(c, t, none, 0, &p, &n, dims)); a->high = high; m->has_threshold = 1; m->threshold = nextafterf((float)*p, INFINITY); }
    return GF_OK;
}
/* The output to read: a named one, or the only one that is no label. */
static gf_status choose_output(context *c, bytes_t *name) {
    size_t i, found = 0; bytes_t v, n, node, none = {NULL, 0}; size_t o;
    if (metadata(c, "gofast-ml", &v) && metadata(c, "scores", name) && producer(c, *name, &node, &o)) return GF_OK; /* before the calibration */
    for (i = 0; find(c->graph, 12, i, &v); ++i) {
        bytes_t type, tensor_type; uint64_t element = 1; if (!find(v, 1, 0, &n)) continue;
        if (find(v, 2, 0, &type) && find(type, 1, 0, &tensor_type)) element = number(tensor_type, 1, 1);
        if ((element != 1 && element != 11) || !producer(c, n, &node, &o) || is(op_of(node), "ArgMax")) continue;
        if (is(n, "probabilities") || is(n, "value") || is(n, "output")) { *name = n; return GF_OK; }
        *name = n; ++found;
    }
    return found == 1 ? GF_OK : refuse(c, found ? "several outputs; name one probabilities, value or output" : "no float output", none);
}
static size_t input_width(bytes_t value) { bytes_t type, t, shape, dim; if (find(value, 2, 0, &type) && find(type, 1, 0, &t) && find(t, 2, 0, &shape) && find(shape, 1, 1, &dim)) return (size_t)number(dim, 1, 0); return 0; }
static gf_status learner_width(context *c, const step *s, size_t *width) { /* without a width in the input */
    bytes_t op = op_of(s->node); size_t n, dims[2], high = c->a.high; double *v; int64_t *f; gf_status status = GF_OK; *width = 0;
    if (is(op, "Gemm") || is(op, "MatMul")) { status = tensor(c, s->node, 1, &v, &n, dims); if (status == GF_OK) *width = is(op, "Gemm") && int_attribute(s->node, "transB", 0) ? dims[1] : dims[0]; }
    else if (is(op, "LinearRegressor") || is(op, "LinearClassifier")) { size_t rows; status = floats_of(c, s->node, "coefficients", &v, &n); if (status == GF_OK) { *width = n; status = floats_of(c, s->node, "intercepts", &v, &rows); if (rows) *width = n/rows; } }
    else if (is(op, "TreeEnsembleRegressor") || is(op, "TreeEnsembleClassifier") || is(op, "TreeEnsemble")) { size_t i; status = ints_of(c, s->node, "nodes_featureids", &f, &n); for (i = 0; status == GF_OK && i < n; ++i) if (f[i] >= 0 && (uint64_t)f[i] < UINT32_MAX && (size_t)f[i]+1 > *width) *width = (size_t)f[i]+1; }
    c->a.high = high; return status;
}
static gf_status read_graph(context *c, gf_onnx_model *m) {
    arena *a = &c->a; step *steps; size_t count = 0, i, o; bytes_t want, value, input = {NULL, 0}, node, none = {NULL, 0}, t; gf_status status;
    for (i = 0; find(c->graph, 11, i, &value); ++i) { bytes_t name; if (!find(value, 1, 0, &name) || constant(c, name, &t)) continue; if (input.p) return refuse(c, "more than one input", none); input = name; c->width = input_width(value); }
    if (!input.p) return refuse(c, "no input", none);
    TRY(choose_output(c, &want)); TOP(steps, MAX_STEPS);
    while (!same(want, input)) {
        size_t dynamic = 0; bytes_t name, from = none, op; if (count == MAX_STEPS) return refuse(c, "too many operators", none);
        if (!producer(c, want, &node, &o)) return refuse(c, "the output does not depend on the input", none);
        op = op_of(node); if (!well_formed(node)) return refuse(c, "a damaged operator", none);
        steps[count].node = node; steps[count++].output = o;
        if (is(op, "Concat")) { /* 1-p and p */
            bytes_t p, sub, other, one; double *v; size_t n, dims[2], high = a->high; if (occurrences(node, 1) != 2 || !find(node, 1, 0, &other) || !find(node, 1, 1, &p) || !producer(c, other, &sub, &o) || !is(op_of(sub), "Sub") || !find(sub, 1, 1, &one) || !same(one, p)) return refuse(c, "Concat is read only for the two classes of one sigmoid", op);
            TRY(tensor(c, sub, 0, &v, &n, dims)); if (n != 1 || *v != 1) return refuse(c, "Concat is read only for the two classes of one sigmoid", op); a->high = high; want = p; continue;
        }
        for (i = 0; find(node, 1, i, &name); ++i) if (name.n && !constant(c, name, &t)) { if (!dynamic++) from = name; }
        if (dynamic != 1 && !(dynamic > 1 && (is(op, "Reshape") || is(op, "Dropout")))) return refuse(c, dynamic ? "a graph with branches" : "the output does not depend on the input", op);
        want = from;
    }
    if (!c->width) { for (i = count; i > 0 && !c->width; --i) TRY(learner_width(c, &steps[i-1], &c->width)); }
    if (!c->width || c->width > SIZE_MAX/64) return refuse(c, "the number of features is unknown", none);
    NEW(c->layers, 64); for (i = count; i > 0; --i) { size_t high = a->high; int pending = c->scaled; TRY(apply(c, &steps[i-1])); if (!c->scaled || pending) a->high = high; }
    if (c->scaled) return refuse(c, c->count ? "the result is scaled after an activation" : "no learner", none);
    if (!c->count && !c->trees) return refuse(c, "no learner", none);
    memset(m, 0, sizeof *m); m->inputs = c->width;
    if (c->trees) {
        size_t largest = 1; unsigned char *colors; gf_tree_frame *stack; if (c->link == 1 && !c->probabilities) return refuse(c, "a single sigmoid output is a probability only with Concat(1-p, p)", none);
        for (i = 0; i < c->model.tree_count; ++i) if (c->model.trees[i].node_count > largest) largest = c->model.trees[i].node_count;
        TOP(colors, largest); TOP(stack, largest); if (gf_gbdt_validate(&c->model, colors, stack, largest) != GF_OK) return refuse(c, "damaged trees", none);
        if (c->model.outputs > 1 && !c->link) return refuse(c, "trees with several values", none);
        m->kind = GF_ONNX_TREES; m->trees = c->model; m->classes = c->model.classes; m->outputs = m->classes ? m->classes : 1; m->scratch_doubles = 1;
    } else {
        gf_dense_layer *l = &c->layers[c->count-1]; size_t train; if (l->gain) return refuse(c, "layer normalization of the output", none);
        for (i = 0; i+1 < c->count; ++i) if (c->layers[i].activation == GF_SOFTMAX) return refuse(c, "softmax before the last layer", none);
        if (c->binary) { double *w, *b; NEW(w, 2*l->inputs); NEW(b, 2); memset(w, 0, l->inputs*sizeof *w); memcpy(w+l->inputs, l->weights, l->inputs*sizeof *w); b[0] = 0; b[1] = l->biases[0]; l->weights = w; l->biases = b; l->outputs = 2; l->activation = GF_SOFTMAX; }
        m->kind = GF_ONNX_NETWORK; m->network.layers = c->layers; m->network.count = c->count; m->outputs = l->outputs; m->classes = c->probabilities ? l->outputs : 0;
        if (gf_dense_requirements(&m->network, &m->scratch_doubles, &train) != GF_OK) return refuse(c, "an unsupported network", none);
    }
    m->labels = c->label_count == m->classes ? c->labels : NULL; TRY(read_names(c, m)); TRY(read_calibration(c, m)); m->bytes = a->low; return GF_OK;
}
gf_status gf_onnx_read(const void *file, size_t length, void *memory, size_t bytes, gf_onnx_model *model, gf_onnx_report *report) {
    context c; bytes_t all, none = {NULL, 0}; gf_onnx_model m; gf_status status; size_t i; bytes_t part; if (!file || !memory || !model) return GF_INVALID_ARGUMENT;
    memset(&c, 0, sizeof c); if (report) memset(report, 0, sizeof *report);
    c.report = report; all.p = (const unsigned char *)file; all.n = length; c.file = all; c.a.base = (unsigned char *)memory; c.a.high = bytes/sizeof(unit)*sizeof(unit);
    if (!well_formed(all) || !find(all, 7, 0, &c.graph) || !well_formed(c.graph)) return refuse(&c, "not an ONNX file", none);
    for (i = 0; find(c.graph, 1, i, &part) && i < 100000; ++i) if (!well_formed(part)) return refuse(&c, "a damaged operator", none);
    status = read_graph(&c, &m); if (status == GF_OK) *model = m;
    return status;
}
gf_status gf_onnx_predict(const gf_onnx_model *m, const double *x, size_t nx, double *out, size_t no, double *scratch, size_t ns) {
    if (!m || !m->inputs || !x || !out || !scratch) return GF_INVALID_ARGUMENT;
    if (nx != m->inputs || no != m->outputs) return GF_DIMENSION_MISMATCH;
    if (ns < m->scratch_doubles) return GF_BUFFER_TOO_SMALL;
    { size_t label; gf_status status = m->kind == GF_ONNX_NETWORK ? gf_dense_predict(&m->network, x, nx, out, no, scratch, ns) : m->classes ? gf_gbdt_probabilities(&m->trees, x, nx, out, no) : gf_gbdt_scores(&m->trees, x, nx, out, no);
      return status == GF_OK && m->calibrated ? gf_calibration_apply(&m->calibration, out, no, out, no, 1, 0, &label) : status; }
}
