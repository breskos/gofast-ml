/* SPDX-License-Identifier: Apache-2.0 */
/* ONNX files with names, calibration, thresholds and categories, and the
 * TreeEnsemble operator, which is compared with an evaluation of its lists. */
#include "support.h"
#include "gofast/records.h"
#include "gofast/random.h"
#include <float.h>
typedef struct { unsigned char b[200000]; size_t n; } buf;
static void byte(buf *b, unsigned v) { CHECK(b->n < sizeof b->b); b->b[b->n++] = (unsigned char)v; }
static void vint(buf *b, uint64_t v) { do { byte(b, (unsigned)(v & 127) | (v > 127 ? 128 : 0)); v >>= 7; } while (v); }
static void num(buf *b, unsigned f, uint64_t v) { vint(b, f << 3); vint(b, v); }
static void blob(buf *b, unsigned f, const void *p, size_t n) { size_t i; vint(b, f << 3 | 2); vint(b, n); for (i = 0; i < n; ++i) byte(b, ((const unsigned char *)p)[i]); }
static void str(buf *b, unsigned f, const char *s) { blob(b, f, s, strlen(s)); }
static void f32(buf *b, double v) { float f = (float)v; uint32_t u; int i; memcpy(&u, &f, 4); for (i = 0; i < 4; ++i) byte(b, u >> 8*i & 255); }
static double memory[400000], work[4000]; static unsigned char file[400000]; static buf f;
static void value(buf *g, unsigned field, const char *name, int width) { static buf v, t, tt, s, d; v.n = t.n = tt.n = s.n = d.n = 0; str(&d, 2, "N"); blob(&s, 1, d.b, d.n); d.n = 0; num(&d, 1, (uint64_t)width); blob(&s, 1, d.b, d.n); num(&tt, 1, 1); blob(&tt, 2, s.b, s.n); blob(&t, 1, tt.b, tt.n); str(&v, 1, name); blob(&v, 2, t.b, t.n); blob(g, field, v.b, v.n); }
static gf_status load(size_t n, gf_onnx_model *m, gf_onnx_report *r) { return gf_onnx_read(file, n, memory, sizeof memory, m, r); }

/* ---- TreeEnsemble ---- */
enum { NODES = 60, LEAVES = 80, TREES = 5, W = 3 };
typedef struct { int feature[NODES], mode[NODES], yes[NODES], no[NODES], yes_leaf[NODES], no_leaf[NODES], missing[NODES], sets[NODES][4], set_size[NODES], target[LEAVES], roots[TREES], nodes, leaves, trees, targets, post, average, raw; double split[NODES], weight[LEAVES]; } forest;
static int grow(forest *t, gf_random *g, int depth) {
    int i = t->nodes++, side, j; t->feature[i] = (int)gf_random_below(g, W); t->mode[i] = t->feature[i] == 0 ? 4+(int)gf_random_below(g, 3) : (int)gf_random_below(g, 4); t->missing[i] = (int)gf_random_below(g, 2); t->split[i] = t->feature[i] == 0 ? (double)gf_random_below(g, 5) : (double)(float)gf_random_normal(g);
    t->set_size[i] = 1+(int)gf_random_below(g, 3); for (j = 0; j < t->set_size[i]; ++j) t->sets[i][j] = 4-2*j+(int)gf_random_below(g, 2); /* falling */
    for (side = 0; side < 2; ++side) { int leaf = depth == 0 || gf_random_below(g, 4) == 0, to = leaf ? t->leaves++ : grow(t, g, depth-1); if (leaf) { t->target[to] = (int)gf_random_below(g, (uint32_t)t->targets); t->weight[to] = (double)(float)gf_random_normal(g); } if (side) { t->no[i] = to; t->no_leaf[i] = leaf; } else { t->yes[i] = to; t->yes_leaf[i] = leaf; } }
    return i;
}
static void evaluate(const forest *t, const double *x, double *y) {
    int k, j; for (k = 0; k < t->targets; ++k) y[k] = 0;
    for (k = 0; k < t->trees; ++k) { int i = t->roots[k], leaf = 0; while (!leaf) { float v = (float)x[t->feature[i]], s = (float)t->split[i]; int yes = 0; switch (t->mode[i]) { case 0: yes = v <= s; break; case 1: yes = v < s; break; case 2: yes = v >= s; break; case 3: yes = v > s; break; case 4: yes = v == s; break; case 5: yes = v != s && !isnan(v); break; default: for (j = 0; j < t->set_size[i]; ++j) yes |= v == (float)t->sets[i][j]; } if (isnan(v)) yes = t->missing[i]; leaf = yes ? t->yes_leaf[i] : t->no_leaf[i]; i = yes ? t->yes[i] : t->no[i]; } y[t->target[i]] += t->average ? t->weight[i]/t->trees : t->weight[i]; }
    if (t->post == 1) { double sum = 0; for (k = 0; k < t->targets; ++k) sum += y[k] = exp(y[k]); for (k = 0; k < t->targets; ++k) y[k] /= sum; }
}
static void ints(buf *n, const char *name, const int *v, int count) { static buf a; int i; a.n = 0; str(&a, 1, name); for (i = 0; i < count; ++i) num(&a, 8, (uint64_t)(int64_t)v[i]); num(&a, 20, 7); blob(n, 5, a.b, a.n); }
static void one(buf *n, const char *name, int v) { static buf a; a.n = 0; str(&a, 1, name); num(&a, 3, (uint64_t)v); num(&a, 20, 2); blob(n, 5, a.b, a.n); }
static void floats(buf *n, const char *name, const double *v, size_t count) { static buf a, t, d; size_t i; a.n = t.n = d.n = 0; num(&t, 1, count); num(&t, 2, 1); for (i = 0; i < count; ++i) f32(&d, v[i]); blob(&t, 9, d.b, d.n); str(&a, 1, name); blob(&a, 5, t.b, t.n); num(&a, 20, 4); blob(n, 5, a.b, a.n); }
static size_t ensemble(const forest *t, const char *skip) {
    static buf g, n, a, d; double members[NODES*4]; size_t count = 0; int i, j; g.n = n.n = f.n = 0; str(&n, 1, "x"); str(&n, 2, "output"); str(&n, 4, "TreeEnsemble"); str(&n, 7, "ai.onnx.ml");
#define HAVE(name) (!skip || strcmp(skip, name))
    if (HAVE("nodes_featureids")) ints(&n, "nodes_featureids", t->feature, t->nodes);
    if (HAVE("nodes_truenodeids")) ints(&n, "nodes_truenodeids", t->yes, t->nodes);
    ints(&n, "nodes_falsenodeids", t->no, t->nodes); ints(&n, "nodes_trueleafs", t->yes_leaf, t->nodes); ints(&n, "nodes_falseleafs", t->no_leaf, t->nodes); ints(&n, "nodes_missing_value_tracks_true", t->missing, t->nodes);
    if (HAVE("tree_roots")) ints(&n, "tree_roots", t->roots, t->trees);
    if (HAVE("leaf_targetids")) ints(&n, "leaf_targetids", t->target, t->leaves);
    floats(&n, "nodes_splits", t->split, (size_t)t->nodes); floats(&n, "leaf_weights", t->weight, (size_t)t->leaves);
    for (i = 0; i < t->nodes; ++i) if (t->mode[i] == 6) { for (j = 0; j < t->set_size[i]; ++j) members[count++] = t->sets[i][j]; members[count++] = NAN; }
    if (count) floats(&n, "membership_values", members, count);
    a.n = d.n = 0; { static buf v; v.n = 0; num(&v, 1, (uint64_t)t->nodes); num(&v, 2, 2); for (i = 0; i < t->nodes; ++i) if (t->raw) byte(&d, (unsigned)t->mode[i]); else num(&v, 5, (uint64_t)t->mode[i]); if (t->raw) blob(&v, 9, d.b, d.n); str(&a, 1, "nodes_modes"); blob(&a, 5, v.b, v.n); if (HAVE("nodes_modes")) blob(&n, 5, a.b, a.n); }
#undef HAVE
    one(&n, "n_targets", t->targets); one(&n, "aggregate_function", !t->average); one(&n, "post_transform", t->post);
    blob(&g, 1, n.b, n.n); value(&g, 11, "x", W); value(&g, 12, "output", t->targets); num(&f, 1, 10); blob(&f, 7, g.b, g.n); memcpy(file, f.b, f.n); return f.n;
}
static forest random_forest(gf_random *g, int targets) { forest t; int i; memset(&t, 0, sizeof t); t.targets = targets; t.trees = TREES; for (i = 0; i < TREES; ++i) t.roots[i] = grow(&t, g, 2); return t; }
static void fuzz(size_t n) { gf_random g; int k; gf_onnx_model m; gf_onnx_report r; gf_random_init(&g, 9); for (k = 0; k < 4000; ++k) { size_t len = k%5 ? n : (size_t)gf_random_below(&g, (uint32_t)n); unsigned char *copy = malloc(len+1); int i; CHECK(copy); memcpy(copy, file, len); for (i = 0; i < 1+k%3 && len; ++i) copy[gf_random_below(&g, (uint32_t)len)] = (unsigned char)gf_random_below(&g, 256); if (gf_onnx_read(copy, len, memory, sizeof memory, &m, &r) == GF_OK && m.inputs <= 8 && m.outputs <= 8 && m.scratch_doubles <= 1000) { double x[8] = {0}, out[8]; (void)gf_onnx_predict(&m, x, m.inputs, out, m.outputs, work, 1000); } free(copy); } }
static void refused(forest t, const char *skip, const char *why) { gf_onnx_model m; gf_onnx_report r; CHECK_STATUS(load(ensemble(&t, skip), &m, &r), GF_INVALID_FORMAT); if (!r.reason || !strstr(r.reason, why)) { fprintf(stderr, "reason: %s, want %s\n", r.reason, why); exit(1); } }
static void ensembles(void) {
    gf_random g; int k, i; size_t n = 0; gf_onnx_model m; gf_onnx_report r; forest t; gf_random_init(&g, 5);
    for (k = 0; k < 60; ++k) { int targets = k%3 == 2 ? 3 : 1; t = random_forest(&g, targets); t.post = targets == 3; t.average = k%2; t.raw = k%4 < 2; n = ensemble(&t, NULL); if (load(n, &m, &r) != GF_OK) { fprintf(stderr, "%s\n", r.reason); exit(1); } CHECK(m.kind == GF_ONNX_TREES && m.inputs == W && m.outputs == (size_t)targets);
        for (i = 0; i < 200; ++i) { double x[W], want[3], got[3]; x[0] = (double)gf_random_below(&g, 7); x[1] = gf_random_normal(&g); x[2] = i%3 ? gf_random_normal(&g) : t.split[gf_random_below(&g, (uint32_t)t.nodes)]; if (i%7 == 0) x[i%W] = NAN; evaluate(&t, x, want); CHECK_OK(gf_onnx_predict(&m, x, W, got, (size_t)targets, work, 4000)); CHECK_ALL_NEAR(got, want, (size_t)targets, 1e-12); } }
    fuzz(n); CHECK_STATUS(gf_onnx_read(file, n, memory, 2000, &m, &r), GF_BUFFER_TOO_SMALL);
    { static const char *const skips[] = {"nodes_featureids", "nodes_truenodeids", "nodes_modes", "leaf_targetids", "tree_roots"}, *const why[] = {"no tree nodes", "different lengths", "different lengths", "different lengths", "no tree nodes"}; for (i = 0; i < 5; ++i) refused(t, skips[i], why[i]); }
    { forest b = t; b.feature[0] = W; refused(b, NULL, "feature"); b = t; b.mode[1] = 9; refused(b, NULL, "comparison"); b = t; b.raw = 0; b.mode[1] = 9; refused(b, NULL, "comparison"); b = t; b.yes[0] = NODES; refused(b, NULL, "child"); b = t; b.yes[0] = 0; b.yes_leaf[0] = 0; refused(b, NULL, "damaged"); b = t; b.roots[0] = -1; refused(b, NULL, "child"); b = t; b.target[0] = 7; refused(b, NULL, "leaf"); b = t; b.post = 4; refused(b, NULL, "post_transform"); b = t; b.mode[0] = 4; b.split[0] = .5; refused(b, NULL, "whole"); b = t; b.mode[0] = 6; b.set_size[0] = 2; b.sets[0][0] = b.sets[0][1] = 3; refused(b, NULL, "whole"); b = t; b.mode[0] = 6; b.set_size[0] = 0; refused(b, NULL, "without values"); b = t; b.mode[0] = 0; b.split[0] = NAN; refused(b, NULL, "finite"); }
}

/* ---- names ---- */
static const gf_label features[] = {{"a \"b\"\\",6}, {"tab\there\1",9}, {"\xc3\xa4 \xe2\x82\xac \xf0\x9f\x98\x80",11}}, latin[] = {{"Stra\xdf" "e",6}, {"\xe4",1}, {"ok",2}}, labels[] = {{"no",2}, {"yes",3}};
static int same(gf_label l, const char *s) { return l.length == strlen(s) && !memcmp(l.data, s, l.length); }
static size_t with_metadata(size_t n, const char *key, const char *text) { static buf e; e.n = 0; str(&e, 1, key); str(&e, 2, text); f.n = 0; blob(&f, 14, e.b, e.n); memcpy(file+n, f.b, f.n); return n+f.n; }
static void named(void) {
    static const double w[] = {1,-1,.5, -1,2,.25}, b[] = {.5,-.5}; gf_onnx_names n; gf_onnx_model m; gf_onnx_report r; size_t size, bytes, i; memset(&n, 0, sizeof n); n.features = features; n.feature_count = 3; n.labels = labels; n.label_count = 2; n.target.data = "Ziel"; n.target.length = 4;
    CHECK_OK(gf_onnx_logistic_size(w, b, 2, 3, &n, &size)); CHECK_STATUS(gf_onnx_logistic_write(w, b, 2, 3, &n, file, size-1, &bytes), GF_BUFFER_TOO_SMALL); CHECK(bytes == size); CHECK_OK(gf_onnx_logistic_write(w, b, 2, 3, &n, file, size, &bytes)); CHECK(bytes == size);
    CHECK_OK(load(size, &m, &r)); CHECK(m.features && m.labels && !m.categories && same(m.target, "Ziel") && same(m.labels[0], "no") && same(m.labels[1], "yes")); for (i = 0; i < 3; ++i) CHECK(m.features[i].length == features[i].length && !memcmp(m.features[i].data, features[i].data, features[i].length)); fuzz(size);
    n.feature_count = 2; CHECK_STATUS(gf_onnx_logistic_size(w, b, 2, 3, &n, &size), GF_DIMENSION_MISMATCH); n.feature_count = 3; n.label_count = 1; CHECK_STATUS(gf_onnx_logistic_size(w, b, 2, 3, &n, &size), GF_DIMENSION_MISMATCH); n.label_count = 2; CHECK_BAD(gf_onnx_linear_size(w, 3, 1, &n, &size));
    n.label_count = 0; n.features = latin; CHECK_OK(gf_onnx_linear_write(w, 3, 1, &n, file, sizeof file, &bytes)); CHECK_OK(load(bytes, &m, &r)); CHECK(!m.labels && same(m.features[0], "Stra\xc3\x9f" "e") && same(m.features[1], "\xc3\xa4"));
    /* text of other tools: escapes are read, anything else is left alone */
    CHECK_OK(gf_onnx_linear_write(w, 3, 1, NULL, file, sizeof file, &bytes)); CHECK_OK(load(bytes, &m, &r)); CHECK(!m.features && !m.target.length);
    CHECK_OK(load(with_metadata(bytes, "features", " [ \"\\u00e4\\/\\n\" , \"\\ud83d\\ude00\", \"\\u20AC\\t\" ]"), &m, &r)); CHECK(m.features && same(m.features[0], "\xc3\xa4/\n") && same(m.features[1], "\xf0\x9f\x98\x80") && same(m.features[2], "\xe2\x82\xac\t"));
    { static const char *const other[] = {"x,y,z", "[\"a\",\"b\"]", "[]", "[1,2,3]", "[\"a\",\"b\",\"c\"", "[\"a\",\"b\",\"\\q\"]", "[\"a\",\"b\",\"\\u12g4\"]", "[\"a\",\"b\",\"\\ud83d\\u0041\"]", "[\"a\",\"b\",\"c", ""}; for (i = 0; i < sizeof other/sizeof *other; ++i) { CHECK_OK(load(with_metadata(bytes, "features", other[i]), &m, &r)); CHECK(!m.features); } }
    CHECK_OK(load(with_metadata(bytes, "categories", "[[\"r\",\"g\"],[]]"), &m, &r)); CHECK(!m.categories); CHECK_OK(load(with_metadata(bytes, "categories", "[[\"r\",\"g\"],[],[]]"), &m, &r)); CHECK(m.categories && m.categories[0].count == 2 && !m.categories[2].count); { gf_records_model back; static double room[8000]; CHECK_STATUS(gf_records_import(&m, NULL, NULL, room, sizeof room, &back), GF_INVALID_FORMAT); } /* codes for a network */
    /* a network gets probabilities and a label only with names for its classes */
    { double v[9] = {1,2,3,4,5,6,0,1,0}; gf_dense_layer l; gf_dense_network net; memset(&l, 0, sizeof l); l.inputs = 3; l.outputs = 2; l.weights = v; l.biases = v+6; l.activation = GF_LINEAR; net.layers = &l; net.count = 1; n.features = features; n.labels = labels; n.label_count = 2; CHECK_BAD(gf_onnx_dense_write(&net, &n, file, sizeof file, &bytes)); l.activation = GF_SOFTMAX; CHECK_OK(gf_onnx_dense_write(&net, &n, file, sizeof file, &bytes)); CHECK_OK(load(bytes, &m, &r)); CHECK(m.labels && m.classes == 2); l.weights[0] = 1e39; CHECK_BAD(gf_onnx_dense_size(&net, NULL, &bytes)); CHECK_BAD(gf_onnx_dense_write(&net, NULL, NULL, 0, &bytes)); CHECK_BAD(gf_onnx_dense_size(&net, NULL, NULL)); }
}
/* ---- trees with sets, one leaf, and refusals ---- */
static void trees(void) {
    static int32_t codes[] = {1,3,0}; gf_tree_node v[6]; gf_tree t[3]; gf_gbdt g; double base[3] = {.5,-.25,1}, x[2], a[3], b[3]; size_t n, i; gf_onnx_model m; gf_onnx_report r; memset(v, 0, sizeof v); memset(t, 0, sizeof t); memset(&g, 0, sizeof g);
    v[0].categorical = 1; v[0].left = 1; v[0].right = 2; v[0].category_count = 2; v[0].missing_left = 1; v[1].feature = 1; v[1].left = 3; v[1].right = 4; v[1].threshold = .75; for (i = 2; i < 6; ++i) { v[i].feature = v[i].left = v[i].right = GF_TREE_LEAF; v[i].value = (double)i/4; }
    t[0].nodes = v; t[0].node_count = 5; t[0].categories = codes; t[0].category_count = 3; t[1].nodes = v+5; t[1].node_count = 1; t[2] = t[0]; g.inputs = 2; g.outputs = g.classes = g.tree_count = 3; g.base = base; g.trees = t;
    CHECK_OK(gf_onnx_gbdt_probabilities_write(&g, NULL, file, sizeof file, &n)); CHECK_OK(load(n, &m, &r)); CHECK(m.classes == 3); for (i = 0; i < 24; ++i) { x[0] = i%6 == 5 ? NAN : (double)(i%6); x[1] = i/6 == 3 ? NAN : (double)(i/6)/2; CHECK_OK(gf_gbdt_probabilities(&g, x, 2, a, 3)); CHECK_OK(gf_onnx_predict(&m, x, 2, b, 3, work, 4000)); CHECK_ALL_NEAR(b, a, 3, 1e-7); } fuzz(n);
    CHECK_OK(gf_onnx_gbdt_probabilities_size(&g, NULL, &i)); CHECK(i == n); CHECK_STATUS(gf_onnx_gbdt_probabilities_write(&g, NULL, file, n/2, &i), GF_BUFFER_TOO_SMALL); CHECK(i == n); CHECK_OK(gf_onnx_gbdt_size(&g, NULL, &i));
    codes[1] = 1 << 25; CHECK_STATUS(gf_onnx_gbdt_size(&g, NULL, &i), GF_INVALID_FORMAT); codes[1] = 3; v[0].category_count = 0; CHECK_STATUS(gf_onnx_gbdt_size(&g, NULL, &i), GF_INVALID_FORMAT); v[0].category_count = 2; t[0].node_count = 0; CHECK_STATUS(gf_onnx_gbdt_size(&g, NULL, &i), GF_INVALID_FORMAT); t[0].node_count = 5; v[2].value = NAN; CHECK_STATUS(gf_onnx_gbdt_size(&g, NULL, &i), GF_INVALID_FORMAT); v[2].value = 1; v[1].threshold = DBL_MAX; CHECK_STATUS(gf_onnx_gbdt_size(&g, NULL, &i), GF_INVALID_FORMAT); v[1].threshold = 1; v[1].left = 9; CHECK_STATUS(gf_onnx_gbdt_size(&g, NULL, &i), GF_INVALID_FORMAT); v[1].left = 3; base[0] = NAN; CHECK_BAD(gf_onnx_gbdt_size(&g, NULL, &i)); base[0] = 0; CHECK_BAD(gf_onnx_gbdt_size(NULL, NULL, &i));
    t[0].nodes = v+1; t[0].node_count = 4; v[1].left = 2; v[1].right = 3; t[1].nodes = v+2; t[1].node_count = 2; CHECK_STATUS(gf_onnx_gbdt_size(&g, NULL, &i), GF_INVALID_FORMAT); /* a leaf with nodes after it */
}
/* ---- calibration and threshold ---- */
static void chosen(void) {
    static const double slope[] = {1.5,.7,2}, intercept[] = {-.3,.2,.5}, px[] = {.1,.3,.3,.8, .2,.6, .05,.5,.9}, py[] = {0,.25,.5,1, .1,.9, .2,.2,.95}; static const size_t offsets[] = {0,4,6,9}; static const gf_label three[] = {{"x",1},{"y",1},{"z",1}};
    double w[9] = {1,-1,.5, -1,2,.25, .3,.2,.1}, bias[3] = {.1,.2,.3}, mean[3] = {1,2,3}, factor[3] = {.5,2,1}, fill[3] = {0,0,0}; size_t codes[3] = {0,0,0}; unsigned char indicator[3] = {0,0,0}; gf_random g; int kind; size_t classes, n, i, label; gf_auto_model a; gf_onnx_model m; gf_onnx_report r; gf_onnx_names names; static double room[20000], again[20000];
    memset(&a, 0, sizeof a); gf_random_init(&g, 8); a.features = 3; a.member_count = 1; a.members[0].inputs = a.members[0].width = 3; a.members[0].fill = fill; a.members[0].mean = mean; a.members[0].factor = factor; a.members[0].codes = codes; a.members[0].indicator = indicator; a.members[0].weights = w; a.members[0].biases = bias; a.members[0].target_scale = 1; a.scratch_doubles = 20;
    memset(&names, 0, sizeof names); names.features = features; names.feature_count = 3;
    for (classes = 2; classes < 4; ++classes) for (kind = 0; kind < 2; ++kind) {
        gf_records_model back; size_t low = 0; a.classes = classes; a.calibrated = 1; a.calibration.classes = classes; a.calibration.kind = (gf_calibration_kind)kind; a.calibration.slope = slope; a.calibration.intercept = intercept; a.calibration.offsets = offsets; a.calibration.x = px; a.calibration.y = py; a.calibration.step_count = classes == 2 ? 4 : 9; a.has_threshold = classes == 2; a.threshold = .61; names.labels = three; names.label_count = classes;
        CHECK_STATUS(gf_onnx_auto_write(&a, &names, NULL, 0, &n), GF_BUFFER_TOO_SMALL); CHECK_OK(gf_onnx_auto_write(&a, &names, file, n, &n)); CHECK_OK(load(n, &m, &r)); CHECK(m.calibrated && m.calibration.kind == a.calibration.kind && m.has_threshold == (classes == 2)); if (classes == 2) CHECK(m.threshold >= .61 && m.threshold < .6100001);
        CHECK_OK(gf_records_import(&m, NULL, NULL, room, sizeof room, &back)); CHECK_OK(gf_records_size(&back, &i)); CHECK_OK(gf_records_write(&back, again, sizeof again, &i));
        for (i = 0; i < 300; ++i) { double x[3], want[3], got[3], third[3]; size_t other, j; for (j = 0; j < 3; ++j) x[j] = mean[j]+gf_random_normal(&g)/factor[j]; CHECK_OK(gf_auto_predict(&a, x, 3, want, classes, &label, work, 4000)); CHECK_OK(gf_onnx_predict(&m, x, 3, got, classes, work, 4000)); CHECK_ALL_NEAR(got, want, classes, 1e-5); CHECK_OK(gf_auto_predict(&back.model, x, 3, third, classes, &other, work, 4000)); CHECK_ALL_NEAR(third, got, classes, 0); if (classes == 3 || fabs(want[1]-.61) > 1e-5) CHECK(other == label); low += label == 0; }
        CHECK(low > 0 && low < 300); fuzz(n); }
    a.members[0].codes = offsets+1; CHECK_STATUS(gf_onnx_auto_write(&a, NULL, file, sizeof file, &n), GF_INVALID_FORMAT); a.members[0].codes = codes; a.member_count = 2; CHECK_STATUS(gf_onnx_auto_write(&a, NULL, file, sizeof file, &n), GF_INVALID_FORMAT); CHECK_BAD(gf_onnx_auto_write(NULL, NULL, file, 9, &n));
}
/* ---- records ---- */
static void records(void) {
    enum { ROWS = 400, F = 4 }; static char text[ROWS][F][32]; static gf_text_span cells[ROWS*F]; static const gf_text_span names[F] = {{"day",3},{"shop",4},{"sun",3},{"sales",5}}; static const char *const shops[] = {"north","south","east","west","hill","lake","old town","park","mill","port","mall","site"}; gf_records d; gf_records_config c; gf_records_model m, back; gf_records_report r; gf_records_column columns[F]; size_t bytes = 1 << 20, i, n, j; void *block = NULL; gf_status s; gf_random g; static double names_room[4000], room[20000], scratch[20000]; gf_onnx_model o; gf_onnx_report why; int pass;
    for (pass = 0; pass < 2; ++pass) {
        gf_random_init(&g, 2); for (i = 0; i < ROWS; ++i) { size_t shop = (size_t)gf_random_below(&g, 12); double sun = gf_random_uniform(&g); snprintf(text[i][0], 32, "%lu", 86400*(unsigned long)i); strcpy(text[i][1], shops[shop]); snprintf(text[i][2], 32, "%.3f", sun); snprintf(text[i][3], 32, "%.3f", (shop%2 ? 50 : 10)+sun+10*(double)(i%7)); for (j = 0; j < F; ++j) { cells[i*F+j].data = text[i][j]; cells[i*F+j].length = strlen(text[i][j]); } }
        memset(&c, 0, sizeof c); memset(&d, 0, sizeof d); d.cells = cells; d.rows = ROWS; d.fields = F; d.names = names; c.target = "sales"; c.without_encoding_search = 1; c.time = pass ? NULL : "-"; c.search.without_linear = c.search.without_networks = c.search.without_ensembles = c.search.without_tuning = 1; c.search.goal = GF_AUTO_ACCURACY; c.search.folds = 3; r.columns = columns;
        { static const char *const ignored[] = {"day"}; c.ignore = ignored; c.ignore_count = pass ? 0 : 1; if (pass) { c.time = "day"; } }
        for (;;) { block = realloc(block, bytes); CHECK(block); s = gf_records_fit(&d, &c, block, bytes, &m, &r); if (s == GF_OK && !pass && !m.model.members[0].native && c.search.seed < 30) { ++c.search.seed; continue; } if (s != GF_BUFFER_TOO_SMALL) break; bytes = r.needed; } CHECK_OK(s);
        s = gf_records_onnx_write(&m, names_room, sizeof names_room, NULL, 0, &n);
        if (!m.model.members[0].native) { printf("  pass %d: %s has no sets\n", pass, r.search.results[r.search.winner].name); CHECK_STATUS(s, GF_INVALID_FORMAT); CHECK(pass); continue; }
        CHECK_STATUS(s, GF_BUFFER_TOO_SMALL); CHECK(n < sizeof file); CHECK_OK(gf_records_onnx_write(&m, names_room, sizeof names_room, file, sizeof file, &n)); CHECK_STATUS(gf_records_onnx_write(&m, names_room, 8, file, sizeof file, &n), GF_BUFFER_TOO_SMALL); CHECK_OK(load(n, &o, &why)); CHECK(o.features && same(o.target, "sales")); for (i = 0; i < o.inputs; ++i) printf("  input %.*s\n", (int)o.features[i].length, o.features[i].data);
        CHECK(o.categories); CHECK_OK(gf_records_import(&o, NULL, NULL, room, sizeof room, &back)); CHECK(back.field_count == o.inputs+1);
        if (!pass) for (i = 0; i < ROWS; ++i) { gf_records_prediction p, q; double score; char t[400]; gf_text_span row[3]; row[0] = cells[i*F+1]; row[1] = cells[i*F+2]; row[2] = cells[i*F+3]; if (i%9 == 0) { row[0].data = "nowhere"; row[0].length = 7; } CHECK_OK(gf_records_predict(&back, NULL, row, 3, &score, 1, &q, scratch, 20000, t, sizeof t)); { gf_text_span full[F]; full[0] = cells[i*F]; full[1] = row[0]; full[2] = row[1]; full[3] = row[2]; CHECK_OK(gf_records_predict(&m, NULL, full, F, &score, 1, &p, scratch, 20000, t, sizeof t)); } CHECK_NEAR(q.value, p.value, 1e-5); }
    }
    free(block);
}
int main(void) { ensembles(); named(); trees(); chosen(); records(); puts("ONNX names tests passed"); return 0; }
