/* SPDX-License-Identifier: Apache-2.0 */
/* Writes one ONNX file per kind of model, and next to it inputs with the
 * outputs of this library, for check.py: models <folder> */
#include "gofast/linear.h"
#include "gofast/onnx.h"
#include "gofast/random.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define TRY(call) do { gf_status s_ = (call); if (s_ != GF_OK) { fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #call, gf_status_string(s_)); exit(1); } } while (0)
enum { ROWS = 400, D = 4, SHOWN = 60 };
typedef void (*predictor)(const void *model, const double *x, double *y);
static const char *folder; static unsigned char file[4000000]; static double x[ROWS*D], gaps[ROWS*D], codes[ROWS*D], work[200000]; static unsigned char memory[8000000]; static size_t written;
static void *room(size_t n, size_t size) { void *p = calloc(n, size); if (!p) exit(1); return p; }
static size_t decided; /* the label of run_auto */
static void run_auto(const void *m, const double *in, double *y) { const gf_auto_model *a = (const gf_auto_model *)m; TRY(gf_auto_predict(a, in, D, y, a->classes ? a->classes : 1, &decided, work, 200000)); }
/* output is the name of the tensor to compare; with labels the decision too. */
static void save(const char *name, const char *output, const void *model, predictor predict, size_t outputs, const double *inputs) {
    int labels = predict == run_auto && !strcmp(output, "probabilities"); char path[600]; FILE *f; size_t i, j; double y[8];
    snprintf(path, sizeof path, "%s/%s.onnx", folder, name); f = fopen(path, "wb"); if (!f || fwrite(file, 1, written, f) != written || fclose(f)) { perror(path); exit(1); }
    snprintf(path, sizeof path, "%s/%s.txt", folder, name); f = fopen(path, "w"); if (!f) { perror(path); exit(1); }
    fprintf(f, "%s %d %lu%s\n", output, D, (unsigned long)outputs, labels ? " label" : "");
    for (i = 0; i < SHOWN; ++i) { predict(model, inputs+i*D, y); for (j = 0; j < D; ++j) { if (isnan(inputs[i*D+j])) fprintf(f, "nan "); else fprintf(f, "%.9g ", inputs[i*D+j]); } for (j = 0; j < outputs; ++j) fprintf(f, "%.17g ", y[j]); if (labels) fprintf(f, "%lu", (unsigned long)decided); fprintf(f, "\n"); }
    fclose(f); printf("%s (%lu bytes)\n", name, (unsigned long)written);
}
static void run_dense(const void *m, const double *in, double *y) { const gf_dense_network *n = (const gf_dense_network *)m; TRY(gf_dense_predict(n, in, D, y, n->layers[n->count-1].outputs, work, 200000)); }
static void run_batch(const void *m, const double *in, double *y) { const gf_batch_network *n = (const gf_batch_network *)m; TRY(gf_batch_network_predict(n, in, D, y, 3, work, 200000)); }
typedef struct { const double *w, *b; } coefficients;
static void run_linear(const void *m, const double *in, double *y) { const coefficients *c = (const coefficients *)m; TRY(gf_linear_predict(c->w, D, c->b[0], in, D, y)); }
static void run_logistic(const void *m, const double *in, double *y) { const coefficients *c = (const coefficients *)m; TRY(gf_logistic_probabilities(c->w, c->b, 3, D, in, D, y, 3)); }
static void run_scores(const void *m, const double *in, double *y) { const gf_gbdt *g = (const gf_gbdt *)m; TRY(gf_gbdt_scores(g, in, D, y, g->outputs)); }
static void run_probabilities(const void *m, const double *in, double *y) { const gf_gbdt *g = (const gf_gbdt *)m; TRY(gf_gbdt_probabilities(g, in, D, y, g->classes)); }
static void networks(void) {
    static const gf_activation hidden[] = {GF_TANH, GF_RELU, GF_SIGMOID}, last[] = {GF_SOFTMAX, GF_LINEAR, GF_SIGMOID}; static const char *const names[] = {"network-softmax-norm", "network-values", "network-sigmoid"}; size_t i;
    for (i = 0; i < 3; ++i) {
        double v[200]; gf_dense_layer l[2]; gf_dense_network net; memset(l, 0, sizeof l); l[0].inputs = D; l[0].outputs = l[1].inputs = 8; l[1].outputs = 3; l[0].weights = v; l[0].biases = v+32; l[1].weights = v+40; l[1].biases = v+64; l[0].activation = hidden[i]; l[1].activation = last[i]; if (!i) { l[0].gain = v+70; l[0].shift = v+80; } net.layers = l; net.count = 2; TRY(gf_dense_initialize(&net, GF_INIT_AUTO, i+1)); if (!i) { v[71] = 1.5; v[82] = -.5; } v[33] = .3; v[65] = -.2;
        TRY(gf_onnx_dense_write(&net, NULL, file, sizeof file, &written)); save(names[i], "output", &net, run_dense, 3, x);
        if (i == 1) { gf_batch_layer b[2]; gf_batchnorm s; gf_batchnorm_config c; gf_batch_network m; gf_dense_layer folded[2]; double n[16], p[200]; size_t k; memset(b, 0, sizeof b); memset(&c, 0, sizeof c); TRY(gf_batchnorm_init(&s, D, &c, n, n+D, n+2*D, n+3*D)); for (k = 0; k < D; ++k) { n[2*D+k] = .2*(double)k; n[3*D+k] = 1+(double)k; } b[0].state = &s; b[0].normalize_inputs = 1; l[1].activation = GF_SOFTMAX; m.network = &net; m.layers = b; m.count = 2; gf_random_init(&m.random, 1); TRY(gf_onnx_batch_network_write(&m, NULL, folded, 2, p, 200, file, sizeof file, &written)); save("batch-normalization", "output", &m, run_batch, 3, x); }
    }
    { static const double w[] = {.5,-1,2,.25, 1,0,-.5,3, -2,1,.1,.7}, b[] = {.3,-.4,0}; coefficients c; c.w = w; c.b = b; TRY(gf_onnx_linear_write(w, D, b[0], NULL, file, sizeof file, &written)); save("linear", "value", &c, run_linear, 1, x); TRY(gf_onnx_logistic_write(w, b, 3, D, NULL, file, sizeof file, &written)); save("logistic", "probabilities", &c, run_logistic, 3, x); }
}
static void trees(void) {
    size_t k, classes, i, nd, ni, nf, sample; double y[ROWS], base[3], *edges = room(D*255, sizeof *edges), *s, *values; size_t counts[D], *indices; unsigned char missing[D]; gf_tree *t = room(120, sizeof *t); gf_tree_node *nodes = room(120*31, sizeof *nodes); gf_gbdt_train_frame *frames; gf_gbdt_bin_map map;
    for (k = 0; k < 3; ++k) { static const char *const names[] = {"trees-values", "trees-two-classes", "trees-three-classes"}; gf_gbdt g; gf_gbdt_train_config c; char name[60]; classes = k ? k+1 : 0; memset(&c, 0, sizeof c); c.rounds = 40; c.max_depth = 4; c.min_leaf = 5; for (i = 0; i < ROWS; ++i) { double a = gaps[i*D], v = (isnan(a) ? 1 : a)*2-x[i*D+1]*x[i*D+2]; y[i] = k == 0 ? v : k == 1 ? v > 0 : v > 1 ? 2 : v > -.5; }
        TRY(gf_gbdt_train_workspace(ROWS, 256, 4, classes, &nd, &ni, &nf)); TRY(gf_gbdt_quantile_sample_capacity(ROWS, &sample)); s = room(nd, sizeof *s); indices = room(ni, sizeof *indices); frames = room(nf, sizeof *frames); values = room(sample, sizeof *values); TRY(gf_gbdt_quantile_bins_fit(&map, gaps, ROWS, D, 256, NULL, edges, D*255, counts, D, missing, D, values, sample)); c.bin_map = &map; TRY(gf_gbdt_train(&g, gaps, y, NULL, ROWS, D, classes, &c, base, t, 120, nodes, 120*31, s, nd, indices, ni, frames, nf));
        TRY(gf_onnx_gbdt_write(&g, NULL, file, sizeof file, &written)); snprintf(name, sizeof name, "%s-scores", names[k]); save(name, classes ? "scores" : "value", &g, run_scores, g.outputs, gaps); if (classes) { TRY(gf_onnx_gbdt_probabilities_write(&g, NULL, file, sizeof file, &written)); save(names[k], "probabilities", &g, run_probabilities, classes, gaps); } free(s); free(indices); free(frames); free(values); }
    free(edges); free(t); free(nodes);
}
static const gf_label columns[] = {{"gr\xc3\xb6\xc3\x9f" "e",7}, {"say \"x\"",7}, {"a\\b\tc",5}, {"Stra\xdf" "e",6}}, classes_[] = {{"low",3}, {"mid",3}, {"high",4}}; /* the last column is Latin-1 */
static void save_chosen(const char *name, const gf_auto_model *m, const gf_onnx_categories *categories, const double *inputs) {
    gf_onnx_names n; gf_onnx_model back; gf_onnx_report why; size_t i, j, k = m->classes ? m->classes : 1; double a[8], b[8]; memset(&n, 0, sizeof n); n.features = columns; n.feature_count = D; n.labels = classes_; n.label_count = m->classes; n.target.data = "target"; n.target.length = 6; n.categories = categories;
    TRY(gf_onnx_auto_write(m, &n, file, sizeof file, &written)); TRY(gf_onnx_read(file, written, memory, sizeof memory, &back, &why));
    for (i = 0; i < SHOWN; ++i) { run_auto(m, inputs+i*D, a); TRY(gf_onnx_predict(&back, inputs+i*D, D, b, k, work, 200000)); for (j = 0; j < k; ++j) if (!(fabs(a[j]-b[j]) <= 1e-4*fmax(1, fabs(a[j])))) { fprintf(stderr, "%s: read back with other predictions\n", name); exit(1); } }
    save(name, m->classes ? "probabilities" : "value", m, run_auto, k, inputs);
}
static void chosen(void) { /* models of the automatic choice, which scale their inputs; the last learns categories */
    static const char *const names[] = {"auto-linear","auto-trees","auto-network","auto-categories"}; static const double slope[] = {1.5,.7,2}, intercept[] = {-.3,.2,.5}, px[] = {.1,.3,.3,.8, .2,.6, .05,.5,.9}, py[] = {0,.25,.5,1, .1,.9, .2,.2,.95}; static const size_t offsets[] = {0,4,6,9}; static const gf_label colors[] = {{"red",3},{"green",5},{"blue",4},{"black",5},{"white",5},{"pink",4}}; static const gf_onnx_categories categories[D] = {{colors,6},{NULL,0},{NULL,0},{NULL,0}}; static const unsigned char flags[D] = {1,0,0,0};
    size_t k, classes, i, bytes; double y[ROWS]; char name[60];
    for (k = 0; k < 4; ++k) for (classes = 0; classes < 4; classes += classes ? 1 : 2) { gf_auto_data d; gf_auto_config c; gf_auto_model m; gf_auto_fit_report r; void *block; const char *kind = classes ? classes == 2 ? "two-classes" : "three-classes" : "values"; const double *in = k == 3 ? codes : x; memset(&d, 0, sizeof d); memset(&c, 0, sizeof c);
        for (i = 0; i < ROWS; ++i) { double v = k == 3 ? (codes[i*D] == 1 || codes[i*D] == 4 ? 15 : -5)+4*x[i*D+1] : 20*x[i*D]-5*x[i*D+1]; y[i] = classes == 2 ? v > 2 : classes ? v > 8 ? 2 : v > -8 : v+100; } d.inputs = in; d.rows = ROWS; d.features = D; d.targets = y; d.classes = classes; if (k == 3) { d.categorical = flags; c.goal = GF_AUTO_ACCURACY; } c.folds = 2; c.without_linear = k != 0; c.without_trees = k != 1 && k != 3; c.without_networks = k != 2; c.without_ensembles = c.without_calibration = c.without_tuning = c.without_intervals = 1;
        TRY(gf_auto_fit_memory(&d, &c, &bytes)); block = room(bytes, 1); do { ++c.seed; TRY(gf_auto_fit(&d, &c, block, bytes, &m, &r)); } while (k == 3 && !m.members[0].native && c.seed < 40); if (k == 3 && !m.members[0].native) { fprintf(stderr, "the trees have no sets of categories\n"); exit(1); }
        snprintf(name, sizeof name, "%s-%s", names[k], kind); save_chosen(name, &m, k == 3 ? categories : NULL, in);
        if (k == 2 && !classes) { /* the file of a network that learned an interval has the value alone */
            free(block); c.interval = GF_AUTO_INTERVAL_LEARNED; c.without_intervals = 0; TRY(gf_auto_fit_memory(&d, &c, &bytes)); block = room(bytes, 1); TRY(gf_auto_fit(&d, &c, block, bytes, &m, &r)); if (!m.interval_learned) { fprintf(stderr, "the network has no interval\n"); exit(1); } save_chosen("auto-network-interval", &m, NULL, in); }
        if (!classes || k == 1) { free(block); continue; }
        m.calibrated = 1; m.calibration.classes = classes; m.calibration.kind = GF_CALIBRATION_PLATT; m.calibration.slope = slope; m.calibration.intercept = intercept; snprintf(name, sizeof name, "%s-%s-platt", names[k], kind); save_chosen(name, &m, k == 3 ? categories : NULL, in);
        m.calibration.kind = GF_CALIBRATION_ISOTONIC; m.calibration.offsets = offsets; m.calibration.x = px; m.calibration.y = py; m.calibration.step_count = classes == 2 ? 4 : 9; snprintf(name, sizeof name, "%s-%s-isotonic", names[k], kind); save_chosen(name, &m, k == 3 ? categories : NULL, in);
        if (classes == 2) { m.has_threshold = 1; m.threshold = .7123; snprintf(name, sizeof name, "%s-%s-threshold", names[k], kind); save_chosen(name, &m, k == 3 ? categories : NULL, in); } free(block); }
}
int main(int argc, char **argv) {
    gf_random g; size_t i; if (argc != 2) { fprintf(stderr, "usage: models <folder>\n"); return 2; }
    folder = argv[1]; gf_random_init(&g, 7); for (i = 0; i < ROWS*D; ++i) { x[i] = (double)(float)gf_random_normal(&g); gaps[i] = i%9 == 4 ? NAN : x[i]; codes[i] = i%D ? gaps[i] : i%11 == 3 ? NAN : (double)gf_random_below(&g, 6); } networks(); trees(); chosen(); return 0;
}
