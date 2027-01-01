/* SPDX-License-Identifier: Apache-2.0 */
/* ONNX files of chosen models, with their calibration and threshold. */
#include "auto_internal.h"
#include "onnx_internal.h"
#include <float.h>
#include <math.h>
#include <string.h>
static const gf_onnx_attribute transposed[] = {{"transB", 1}}, axis[] = {{"axis", 1}}, axis0[] = {{"axis", 0}}, to_float[] = {{"to", 1}}, to_int[] = {{"to", 7}}, most[] = {{"axis", 1}, {"keepdims", 0}};
#define OP(operation, a, b) gf_onnx_node(w, operation, NULL, a, b, NULL, NULL, 0)
static gf_onnx_name scalar(gf_onnx_writer *w, const char *name, double v) { return gf_onnx_constant(w, name, 1, &v, 0, 0); }
/* The k columns of x weighted and summed: one column, or the sum of all. */
static gf_onnx_name column(gf_onnx_writer *w, const char *x, size_t j, size_t k) {
    gf_onnx_name v = gf_onnx_constant_begin(w, "select", 1, 1, k), b; const double none = 0; size_t i; for (i = 0; i < k; ++i) gf_onnx_number(w, j == SIZE_MAX || i == j);
    gf_onnx_constant_end(w, v.text); b = gf_onnx_constant(w, "zero", 1, &none, 1, 0); return gf_onnx_node(w, "Gemm", NULL, x, v.text, b.text, transposed, 1);
}
static gf_onnx_name both(gf_onnx_writer *w, gf_onnx_name q) { gf_onnx_name one = scalar(w, "one", 1), rest = OP("Sub", one.text, q.text); return gf_onnx_node(w, "Concat", NULL, rest.text, q.text, NULL, axis, 1); }
/* Divided by the sum, or 1/k each if the sum is 0. */
static gf_onnx_name normalized(gf_onnx_writer *w, gf_onnx_name q, size_t k) {
    gf_onnx_name sum = column(w, q.text, SIZE_MAX, k), zero = scalar(w, "zero", 0), some = OP("Greater", sum.text, zero.text), share = OP("Div", q.text, sum.text), same = scalar(w, "uniform", 1/(double)k); return gf_onnx_node(w, "Where", NULL, some.text, share.text, same.text, NULL, 0);
}
static gf_onnx_name platt(gf_onnx_writer *w, const gf_calibration *c, const char *p) { /* sigmoid(a*logit(p)+b) */
    size_t k = c->classes == 2 ? 1 : c->classes; gf_onnx_name x, low, high, a, b, one, rest; if (k == 1) x = column(w, p, 1, 2); else x = gf_onnx_node(w, "Identity", NULL, p, NULL, NULL, NULL, 0);
    low = scalar(w, "low", 1e-12); high = scalar(w, "high", 1-FLT_EPSILON/2); x = gf_onnx_node(w, "Clip", NULL, x.text, low.text, high.text, NULL, 0); one = scalar(w, "one", 1); rest = OP("Sub", one.text, x.text); x = OP("Log", x.text, NULL); rest = OP("Log", rest.text, NULL); x = OP("Sub", x.text, rest.text);
    a = gf_onnx_constant(w, "platt_a", 0, c->slope, k, 0); b = gf_onnx_constant(w, "platt_b", 0, c->intercept, k, 0); x = OP("Mul", x.text, a.text); x = OP("Add", x.text, b.text); return OP("Sigmoid", x.text, NULL);
}
static gf_onnx_name isotonic_name(const char *prefix, size_t j) { gf_onnx_name n; char digits[24]; size_t at = strlen(prefix), k = 0; memset(&n, 0, sizeof n); memcpy(n.text, prefix, at); do { digits[k++] = (char)('0'+j%10); j /= 10; } while (j); while (k) n.text[at++] = digits[--k]; return n; }
/* A line between two points: the number of points below the score finds the
 * piece; before the first and after the last point the slope is 0. */
static gf_onnx_name steps(gf_onnx_writer *w, const gf_calibration *c, size_t j, gf_onnx_name p) {
    const double *x = c->x+c->offsets[j], *y = c->y+c->offsets[j]; size_t n = c->offsets[j+1]-c->offsets[j], i; gf_onnx_name xs = isotonic_name("iso_x", j), ys = isotonic_name("iso_y", j), slopes, starts, heights, at, rise;
    gf_onnx_constant(w, xs.text, 0, x, n, 0); gf_onnx_constant(w, ys.text, 0, y, n, 0); at = OP("Less", xs.text, p.text); at = gf_onnx_node(w, "Cast", NULL, at.text, NULL, NULL, to_float, 1); at = column(w, at.text, SIZE_MAX, n);
    slopes = gf_onnx_constant_begin(w, "slopes", 1, n+1, 0); for (i = 0; i <= n; ++i) { double d = i && i < n ? (double)(float)x[i]-(double)(float)x[i-1] : 0; gf_onnx_number(w, d > 0 ? fmin((y[i]-y[i-1])/d, FLT_MAX) : 0); } gf_onnx_constant_end(w, slopes.text);
    { gf_onnx_name index = gf_onnx_node(w, "Cast", NULL, at.text, NULL, NULL, to_int, 1), one = scalar(w, "one", 1), zero = scalar(w, "zero", 0), before = OP("Sub", at.text, one.text); before = OP("Max", before.text, zero.text); before = gf_onnx_node(w, "Cast", NULL, before.text, NULL, NULL, to_int, 1);
      slopes = gf_onnx_node(w, "Gather", NULL, slopes.text, index.text, NULL, axis0, 1); starts = gf_onnx_node(w, "Gather", NULL, xs.text, before.text, NULL, axis0, 1); heights = gf_onnx_node(w, "Gather", NULL, ys.text, before.text, NULL, axis0, 1); }
    rise = OP("Sub", p.text, starts.text); rise = OP("Mul", slopes.text, rise.text); return OP("Add", heights.text, rise.text);
}
static gf_onnx_name calibrated(gf_onnx_writer *w, const gf_calibration *c, const char *p) {
    size_t j, k = c->classes; gf_onnx_name q, all; if (c->kind == GF_CALIBRATION_PLATT) { q = platt(w, c, p); return k == 2 ? both(w, q) : normalized(w, q, k); }
    if (k == 2) return both(w, steps(w, c, 0, column(w, p, 1, 2)));
    all = steps(w, c, 0, column(w, p, 0, k)); for (j = 1; j < k; ++j) { q = steps(w, c, j, column(w, p, j, k)); all = gf_onnx_node(w, "Concat", NULL, all.text, q.text, NULL, axis, 1); }
    return normalized(w, all, k);
}
gf_status gf_onnx_auto_write(const gf_auto_model *model, const gf_onnx_names *names, void *output, size_t capacity, size_t *written) {
    const gf_auto_member *m; gf_onnx_writer writer, *w = &writer; gf_onnx_scaling in; gf_onnx_name x; gf_onnx_attribute notes[2] = {{NULL, 0}, {NULL, 0}}; size_t i, a, b, k; gf_status status;
    if (!model || !written || !model->member_count) return GF_INVALID_ARGUMENT;
    m = model->members; k = model->classes; if (model->member_count > 1 || m->learner > GF_AUTO_NETWORK || m->inputs != model->features) return GF_INVALID_FORMAT; /* no operators for ensembles and online forests */
    if (!m->native) for (i = 0; i < m->inputs; ++i) if (m->codes[i] || m->indicator[i]) return GF_INVALID_FORMAT;
    in.mean = m->native ? NULL : m->mean; in.factor = m->native ? NULL : m->factor;
    if (m->learner == GF_AUTO_TREES) {
        TRY(gf_onnx_check_trees(&m->trees)); gf_onnx_begin(w, output, capacity, "model", gf_onnx_tree_operators(&m->trees), model->features); if (k) x = gf_onnx_tree_probabilities(w, &m->trees, &in); else x = gf_onnx_trees(w, &m->trees, &in, "tree_scores");
    } else {
        gf_dense_layer one, some[GF_AUTO_MAX_LAYERS+1]; gf_dense_network net = m->network; if (m->learner == GF_AUTO_LINEAR) { memset(&one, 0, sizeof one); one.inputs = m->width; one.outputs = k ? k : 1; one.activation = k ? GF_SOFTMAX : GF_LINEAR; one.weights = (double *)(uintptr_t)m->weights; one.biases = (double *)(uintptr_t)m->biases; net.layers = &one; net.count = 1; } /* only read */
        if (model->interval_learned && net.count <= GF_AUTO_MAX_LAYERS+1) { memcpy(some, net.layers, net.count*sizeof *some); some[net.count-1].outputs = 1; net.layers = some; } /* the value, without the quantiles */
        TRY(gf_dense_requirements(&net, &a, &b)); if (!k && net.layers[net.count-1].activation != GF_LINEAR) return GF_INVALID_FORMAT;
        gf_onnx_begin(w, output, capacity, "model", GF_ONNX_STANDARD, model->features); x = gf_onnx_layers(w, &net, &in, k ? 0 : m->target_mean, k ? 1 : m->target_scale);
    }
    if (!k) { gf_onnx_node(w, "Identity", "value", x.text, NULL, NULL, NULL, 0); gf_onnx_output(w, "value", 1, 1); }
    else {
        gf_onnx_name p = x; if (model->calibrated) { p = calibrated(w, &model->calibration, x.text); notes[0].name = "calibration"; notes[0].value = model->calibration.kind == GF_CALIBRATION_ISOTONIC; }
        gf_onnx_classes(w, p.text, model->has_threshold ? NULL : x.text, k);
        if (model->has_threshold) { /* class 1 from the threshold on, rounded up: the larger of (-d, d) with d above the number before it */
            float v = (float)model->threshold; double before; gf_onnx_name d, minus; if ((double)v < model->threshold) v = nextafterf(v, INFINITY);
            before = nextafterf(v, -INFINITY); d = column(w, "probabilities", 1, k); minus = gf_onnx_constant(w, "threshold", 0, &before, 1, 0); d = OP("Sub", d.text, minus.text); minus = OP("Neg", d.text, NULL); d = gf_onnx_node(w, "Concat", NULL, minus.text, d.text, NULL, axis, 1); gf_onnx_node(w, "ArgMax", "label", d.text, NULL, NULL, most, 2); }
    }
    return gf_onnx_end(w, "model", model->features, k, names, notes, model->calibrated ? x.text : NULL, written);
}
