/* SPDX-License-Identifier: Apache-2.0 */
/* ONNX import: own exports, and files built here byte by byte in the form
 * that scikit-learn, PyTorch, LightGBM and XGBoost converters write. */
#include "support.h"
#include "gofast/onnx.h"
#include "gofast/random.h"
#include "gofast/linear.h"
#include <stdarg.h>
typedef struct { unsigned char b[60000]; size_t n; } buf;
static void byte(buf *b, unsigned v) { CHECK(b->n < sizeof b->b); b->b[b->n++] = (unsigned char)v; }
static void vint(buf *b, uint64_t v) { do { byte(b, (unsigned)(v & 127) | (v > 127 ? 128 : 0)); v >>= 7; } while (v); }
static void num(buf *b, unsigned f, uint64_t v) { vint(b, f << 3); vint(b, v); }
static void blob(buf *b, unsigned f, const void *p, size_t n) { size_t i; vint(b, f << 3 | 2); vint(b, n); for (i = 0; i < n; ++i) byte(b, ((const unsigned char *)p)[i]); }
static void str(buf *b, unsigned f, const char *s) { blob(b, f, s, strlen(s)); }
static void sub(buf *b, unsigned f, const buf *m) { blob(b, f, m->b, m->n); }
static void f32(buf *b, double v) { float f = (float)v; uint32_t u; int i; memcpy(&u, &f, 4); for (i = 0; i < 4; ++i) byte(b, u >> 8*i & 255); }
static buf node(const char *domain, const char *op, const char *in, const char *out) { /* names separated by commas */
    static buf b; const char *end; b.n = 0; while (*in) { end = strchr(in, ','); blob(&b, 1, in, end ? (size_t)(end-in) : strlen(in)); in = end ? end+1 : ""; } while (*out) { end = strchr(out, ','); blob(&b, 2, out, end ? (size_t)(end-out) : strlen(out)); out = end ? end+1 : ""; }
    str(&b, 4, op); if (*domain) str(&b, 7, domain); return b;
}
static void attr_s(buf *n, const char *name, const char *v) { static buf a; a.n = 0; str(&a, 1, name); str(&a, 4, v); num(&a, 20, 3); sub(n, 5, &a); }
static void attr_i(buf *n, const char *name, uint64_t v) { static buf a; a.n = 0; str(&a, 1, name); num(&a, 3, v); num(&a, 20, 2); sub(n, 5, &a); }
static void attr_is(buf *n, const char *name, int count, ...) { static buf a, p; va_list v; int i; a.n = p.n = 0; str(&a, 1, name); va_start(v, count); for (i = 0; i < count; ++i) vint(&p, (uint64_t)va_arg(v, int)); va_end(v); sub(&a, 8, &p); num(&a, 20, 7); sub(n, 5, &a); }
static void attr_fs(buf *n, const char *name, int count, ...) { static buf a, p; va_list v; int i; a.n = p.n = 0; str(&a, 1, name); va_start(v, count); for (i = 0; i < count; ++i) f32(&p, va_arg(v, double)); va_end(v); sub(&a, 7, &p); num(&a, 20, 6); sub(n, 5, &a); }
static void attr_ss(buf *n, const char *name, int count, ...) { static buf a; va_list v; int i; a.n = 0; str(&a, 1, name); va_start(v, count); for (i = 0; i < count; ++i) str(&a, 9, va_arg(v, const char *)); va_end(v); num(&a, 20, 8); sub(n, 5, &a); }
static void weights(buf *g, const char *name, int rows, int cols, int raw, ...) { static buf t, p; va_list v; int i, n = (rows ? rows : 1)*cols; t.n = p.n = 0; if (rows) num(&t, 1, (uint64_t)rows); num(&t, 1, (uint64_t)cols); num(&t, 2, 1); va_start(v, raw); for (i = 0; i < n; ++i) f32(&p, va_arg(v, double)); va_end(v); sub(&t, raw ? 9 : 4, &p); str(&t, 8, name); sub(g, 5, &t); }
static void value(buf *g, unsigned f, const char *name, int element, int width) { static buf v, t, tt, s, d; v.n = t.n = tt.n = s.n = d.n = 0; str(&d, 2, "N"); sub(&s, 1, &d); if (width) { d.n = 0; num(&d, 1, (uint64_t)width); sub(&s, 1, &d); } num(&tt, 1, (uint64_t)element); sub(&tt, 2, &s); sub(&t, 1, &tt); str(&v, 1, name); sub(&v, 2, &t); sub(g, f, &v); }
static void add(buf *g, buf n) { static buf copy; copy = n; sub(g, 1, &copy); }
static double memory[200000], scratch[1000];
static gf_status load(const buf *graph, gf_onnx_model *m, gf_onnx_report *r) { static buf f; f.n = 0; num(&f, 1, 8); sub(&f, 7, graph); return gf_onnx_read(f.b, f.n, memory, sizeof memory, m, r); }
static const double *run(const gf_onnx_model *m, const double *x) { static double out[8]; CHECK_OK(gf_onnx_predict(m, x, m->inputs, out, m->outputs, scratch, 1000)); return out; }
static void refused(const buf *g, const char *why) { gf_onnx_model m; gf_onnx_report r; CHECK_STATUS(load(g, &m, &r), GF_INVALID_FORMAT); if (!r.reason || !strstr(r.reason, why)) { fprintf(stderr, "reason: %s, want %s\n", r.reason, why); exit(1); } }
static double sig(double x) { return 1/(1+exp(-x)); }
/* Damage never crashes and is never read outside the file. */
static void fuzz(const unsigned char *file, size_t n) { gf_random g; int k; gf_onnx_model m; gf_onnx_report r; gf_random_init(&g, 3); for (k = 0; k < 3000; ++k) { size_t len = k%3 ? n : (size_t)gf_random_below(&g, n); unsigned char *copy = malloc(len+1); int i; CHECK(copy); memcpy(copy, file, len); for (i = 0; i < 1+k%4 && len; ++i) copy[gf_random_below(&g, len)] = (unsigned char)gf_random_below(&g, 256); if (gf_onnx_read(copy, len, memory, sizeof memory, &m, &r) == GF_OK && m.inputs <= 8 && m.outputs <= 8 && m.scratch_doubles <= 1000) { double x[8] = {0}; double out[8]; (void)gf_onnx_predict(&m, x, m.inputs, out, m.outputs, scratch, 1000); } free(copy); } }
static void own(void) {
    static unsigned char file[200000]; gf_onnx_model m; gf_onnx_report r; gf_random g; size_t n, i, j; double w1[12], b1[4], gain[4], shift[4], w2[12], b2[3], x[3], out[3]; gf_dense_layer l[2]; gf_dense_network net; gf_random_init(&g, 2);
    for (i = 0; i < 12; ++i) { w1[i] = (float)gf_random_normal(&g); w2[i] = (float)gf_random_normal(&g); } for (i = 0; i < 4; ++i) { b1[i] = (float)gf_random_normal(&g); gain[i] = (float)(1+.1*(double)i); shift[i] = .5; } for (i = 0; i < 3; ++i) b2[i] = (float)gf_random_normal(&g);
    memset(l, 0, sizeof l); l[0].inputs = 3; l[0].outputs = 4; l[0].weights = w1; l[0].biases = b1; l[0].gain = gain; l[0].shift = shift; l[0].activation = GF_TANH; l[1].inputs = 4; l[1].outputs = 3; l[1].weights = w2; l[1].biases = b2; l[1].activation = GF_SOFTMAX; net.layers = l; net.count = 2;
    CHECK_OK(gf_onnx_dense_write(&net, NULL, file, sizeof file, &n)); CHECK_OK(gf_onnx_read(file, n, memory, sizeof memory, &m, &r)); CHECK(m.kind == GF_ONNX_NETWORK && m.classes == 3 && m.network.count == 2);
    for (i = 0; i < 50; ++i) { for (j = 0; j < 3; ++j) x[j] = gf_random_normal(&g); CHECK_OK(gf_dense_predict(&net, x, 3, out, 3, scratch, 1000)); CHECK_ALL_NEAR(run(&m, x), out, 3, 1e-14); } CHECK_STATUS(gf_onnx_read(file, n, memory, 500, &m, &r), GF_BUFFER_TOO_SMALL); fuzz(file, n);
    { enum { R = 400 }; static double data[R*3], y[R], base[3], scores[200000]; static gf_tree trees[60]; static gf_tree_node nodes[5000]; static size_t index[20000]; static gf_gbdt_train_frame frames[100]; int classes; gf_gbdt t;
      for (classes = 0; classes <= 3; ++classes) { gf_gbdt_train_config c; size_t nd, ni, nf; if (classes == 1) continue; for (i = 0; i < R; ++i) { double s; for (j = 0; j < 3; ++j) { data[i*3+j] = (float)gf_random_normal(&g); if (gf_random_uniform(&g) < .1) data[i*3+j] = NAN; } s = (isnan(data[i*3]) ? 1 : data[i*3])+data[i*3+1]*data[i*3+1]; if (isnan(s)) s = 0; y[i] = classes ? (double)(size_t)fmin(fmax(floor(s+.5), 0), classes-1) : s; }
        memset(&c, 0, sizeof c); c.rounds = 20; c.max_depth = 3; CHECK_OK(gf_gbdt_train_workspace(R, 256, 3, (size_t)classes, &nd, &ni, &nf)); CHECK(nd <= 200000 && ni <= 20000 && nf <= 100); CHECK_OK(gf_gbdt_train(&t, data, y, NULL, R, 3, (size_t)classes, &c, base, trees, 60, nodes, 5000, scores, nd, index, ni, frames, nf));
        if (classes) CHECK_OK(gf_onnx_gbdt_probabilities_write(&t, NULL, file, sizeof file, &n)); else CHECK_OK(gf_onnx_gbdt_write(&t, NULL, file, sizeof file, &n));
        CHECK_OK(gf_onnx_read(file, n, memory, sizeof memory, &m, &r)); CHECK(m.kind == GF_ONNX_TREES && m.classes == (size_t)classes && m.outputs == (classes ? (size_t)classes : 1));
        for (i = 0; i < R; ++i) { if (classes) CHECK_OK(gf_gbdt_probabilities(&t, data+i*3, 3, out, (size_t)classes)); else CHECK_OK(gf_gbdt_scores(&t, data+i*3, 3, out, 1)); CHECK_ALL_NEAR(run(&m, data+i*3), out, m.outputs, 1e-5); } fuzz(file, n); } }
}
int main(void) {
    static buf g, n; gf_onnx_model m; gf_onnx_report r; double x[3] = {1.5, -2, .25}; const double *p;
    own();
    /* scikit-learn: StandardScaler and LogisticRegression, probabilities in a ZipMap */
    g.n = 0; n = node("ai.onnx.ml", "Scaler", "X", "scaled"); attr_fs(&n, "offset", 2, 1., 2.); attr_fs(&n, "scale", 2, .5, 2.); add(&g, n);
    n = node("ai.onnx.ml", "LinearClassifier", "scaled", "label,raw"); attr_fs(&n, "coefficients", 4, -1., -2., 1., 2.); attr_fs(&n, "intercepts", 2, -.5, .5); attr_ss(&n, "classlabels_strings", 2, "no", "yes"); attr_s(&n, "post_transform", "LOGISTIC"); add(&g, n);
    add(&g, node("ai.onnx.ml", "Normalizer", "raw", "unused")); add(&g, node("", "Identity", "raw", "probabilities")); value(&g, 11, "X", 1, 2); value(&g, 12, "label", 8, 0); value(&g, 12, "probabilities", 1, 2);
    CHECK_OK(load(&g, &m, &r)); CHECK(m.classes == 2 && m.labels && m.labels[1].length == 3 && !memcmp(m.labels[1].data, "yes", 3)); p = run(&m, x); CHECK_NEAR(p[1], sig((1.5-1)*.5*1+(-2-2)*2*2+.5), 1e-9); CHECK_NEAR(p[0]+p[1], 1, 1e-12);
    /* PyTorch: MatMul and Add, a constant divided, batch normalization, a scaled result, raw data, no input width */
    g.n = 0; weights(&g, "mean", 0, 2, 1, 1., -1.); weights(&g, "w1", 2, 3, 1, 1., 2., 3., -1., .5, 0.); weights(&g, "b1", 0, 3, 0, .1, .2, .3); weights(&g, "one", 0, 3, 0, 1., 2., 1.); weights(&g, "zero", 0, 3, 0, 0., 1., 0.); weights(&g, "var", 0, 3, 0, 4., 1., 1.); weights(&g, "w2", 1, 3, 1, 1., -1., 2.); weights(&g, "b2", 0, 1, 0, .5); weights(&g, "ten", 1, 1, 0, 10.);
    add(&g, node("", "Sub", "x,mean", "c")); add(&g, node("", "MatMul", "c,w1", "h")); add(&g, node("", "Add", "b1,h", "h1")); n = node("", "BatchNormalization", "h1,one,b1,zero,var", "h2"); { static buf a; a.n = 0; str(&a, 1, "epsilon"); vint(&a, 2 << 3 | 5); f32(&a, 0); num(&a, 20, 1); sub(&n, 5, &a); } add(&g, n); add(&g, node("", "Relu", "h2", "h3")); n = node("", "Gemm", "h3,w2,b2", "o"); attr_i(&n, "transB", 1); add(&g, n); add(&g, node("", "Mul", "o,ten", "o2")); add(&g, node("", "Add", "o2,ten", "value")); value(&g, 11, "x", 1, 0); value(&g, 12, "value", 1, 1);
    CHECK_OK(load(&g, &m, &r)); { double c0 = x[0]-1, c1 = x[1]+1, h0 = c0-c1+(float).1, h1 = 2*c0+.5*c1+(float).2, h2 = 3*c0+(float).3; h0 = h0/2+(float).1; h1 = 2*(h1-1)+(float).2; h2 = h2+(float).3; CHECK(m.inputs == 2 && !m.classes); CHECK_NEAR(run(&m, x)[0], 10*(fmax(h0,0)-fmax(h1,0)+2*fmax(h2,0)+.5)+10, 1e-7); }
    add(&g, node("", "Exp", "value", "e")); value(&g, 12, "output", 1, 1); CHECK_OK(load(&g, &m, &r)); g.n = 0; add(&g, node("", "Exp", "x", "value")); value(&g, 11, "x", 1, 1); value(&g, 12, "value", 1, 1); refused(&g, "unknown operator");
    /* LightGBM: a classifier with one score, thresholds in float; XGBoost: strict comparison */
    g.n = 0; n = node("ai.onnx.ml", "TreeEnsembleClassifier", "input", "label,probs");
    attr_is(&n, "nodes_treeids", 6, 0,0,0,1,1,1); attr_is(&n, "nodes_nodeids", 6, 0,1,2,0,1,2); attr_is(&n, "nodes_featureids", 6, 0,0,0,1,0,0); attr_is(&n, "nodes_truenodeids", 6, 1,0,0,1,0,0); attr_is(&n, "nodes_falsenodeids", 6, 2,0,0,2,0,0); attr_ss(&n, "nodes_modes", 6, "BRANCH_LEQ","LEAF","LEAF","BRANCH_LT","LEAF","LEAF"); attr_fs(&n, "nodes_values", 6, .1,0.,0.,2.,0.,0.); attr_is(&n, "nodes_missing_value_tracks_true", 6, 1,0,0,0,0,0);
    attr_is(&n, "class_treeids", 4, 0,0,1,1); attr_is(&n, "class_nodeids", 4, 1,2,1,2); attr_is(&n, "class_ids", 4, 0,0,0,0); attr_fs(&n, "class_weights", 4, 1.,-1.,.5,-.25); attr_is(&n, "classlabels_int64s", 2, 0,1); attr_s(&n, "post_transform", "LOGISTIC"); add(&g, n); add(&g, node("ai.onnx.ml", "ZipMap", "probs", "probabilities")); value(&g, 11, "input", 1, 2); value(&g, 12, "label", 7, 0); value(&g, 12, "probabilities", 1, 0);
    CHECK_OK(load(&g, &m, &r)); CHECK(m.classes == 2 && m.labels[1].data[0] == '1'); { double at[2] = {.1, 2}, above[2], gap[2] = {NAN, NAN}; CHECK_NEAR(run(&m, at)[1], sig(1-.25), 1e-12); above[0] = .1+1e-7; above[1] = 2-1e-6; CHECK_NEAR(run(&m, above)[1], sig(-1+.5), 1e-12); CHECK_NEAR(run(&m, gap)[1], sig(1-.25), 1e-12); }
    { static buf f; f.n = 0; sub(&f, 7, &g); fuzz(f.b, f.n); }
    /* refusals name the reason */
    g.n = 0; add(&g, node("", "Tanh", "x", "output")); value(&g, 11, "x", 1, 2); value(&g, 12, "output", 1, 2); refused(&g, "activation without");
    g.n = 0; add(&g, node("", "Add", "x,x", "output")); value(&g, 11, "x", 1, 2); value(&g, 12, "output", 1, 2); refused(&g, "branches"); g.n = 0; add(&g, node("", "Identity", "x", "a")); add(&g, node("", "Identity", "x", "b")); value(&g, 11, "x", 1, 2); value(&g, 12, "a", 1, 2); value(&g, 12, "b", 1, 2); refused(&g, "several outputs"); g.n = 0; add(&g, node("", "Identity", "y", "output")); add(&g, node("", "Identity", "output", "y")); value(&g, 11, "x", 1, 2); value(&g, 12, "output", 1, 2); refused(&g, "too many");
    CHECK_STATUS(gf_onnx_read("hello", 5, memory, sizeof memory, &m, &r), GF_INVALID_FORMAT); puts("ONNX import tests passed"); return 0;
}
