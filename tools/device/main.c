/* SPDX-License-Identifier: Apache-2.0 */
/* Trains and runs models with the embedded profile and prints the results, so
 * that a microcontroller can be compared with a computer: run.sh. Everything
 * lies in static memory. */
#include "gofast/anomaly.h"
#include "gofast/auto_fit.h"
#include "gofast/online_learner.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
#define TRY(call) do { gf_status s_ = (call); if (s_ != GF_OK) { printf("FAILED line %d: %s\n", __LINE__, gf_status_string(s_)); return 1; } } while (0)
enum { ROWS = 240, D = 3 };
static double x[ROWS*D], y[ROWS], classes[ROWS];
static union { double d; void *p; unsigned char bytes[3500000]; } memory; /* fits into the 4 MB of the emulated board */
static void show(const char *name, double value) { printf("%s %.12g\n", name, value); }
static int small_network(void) { /* a network of 32-bit numbers, as it would be flashed */
    static double v[70]; static unsigned char file[1000]; gf_dense_layer l[2]; gf_dense_network net; gf_network32 small; size_t n, i; float in[D], out[2], scratch[40]; memset(l, 0, sizeof l); l[0].inputs = D; l[0].outputs = l[1].inputs = 10; l[1].outputs = 2; l[0].weights = v; l[0].biases = v+30; l[1].weights = v+40; l[1].biases = v+60; l[0].activation = GF_TANH; l[1].activation = GF_SOFTMAX; net.layers = l; net.count = 2;
    TRY(gf_dense_initialize(&net, GF_INIT_AUTO, 3)); TRY(gf_dense_export32(&net, NULL, 0, file, sizeof file, &n)); TRY(gf_network32_open(&small, file, n)); show("network32.bytes", (double)n);
    for (i = 0; i < 3; ++i) { size_t j; for (j = 0; j < D; ++j) in[j] = (float)x[i*D+j]; TRY(gf_network32_predict(&small, in, D, out, 2, scratch, 40)); show("network32.output", (double)out[0]); }
    return 0;
}
static int online_network(void) {
    gf_online_config c; gf_online_learner l; gf_online_iteration it; gf_online_result r; size_t bytes, i, hidden = 6; double out[2], sum = 0; TRY(gf_online_config_default(&c)); c.seed = 5; c.memory_size = 150; c.prequential_window = 60; c.min_epochs = 2; c.max_epochs = 4; c.hidden_activation = GF_TANH; c.output_activation = GF_SOFTMAX; c.hot_shot_rate = .05; c.min_learning_rate = .05; c.max_learning_rate = .1;
    TRY(gf_online_learner_memory(&c, D, &hidden, 1, 2, &bytes)); if (bytes > sizeof memory) return 1; TRY(gf_online_learner_init(&l, &c, D, &hidden, 1, 2, memory.bytes, bytes)); for (i = 0; i < ROWS; ++i) { TRY(gf_online_learner_learn(&l, x+i*D, D, classes[i], out, 2, &r)); sum += r.error; } TRY(gf_online_learner_iterate(&l, &it)); show("online.errors", sum); show("online.score", it.score); show("online.epochs", (double)it.epochs); TRY(gf_online_learner_predict(&l, x, D, out, 2)); show("online.output", out[0]); return 0;
}
static int forest(void) { /* learns, is written and read, and goes on */
    static unsigned char file[120000]; gf_hoeffding_forest_config f; gf_auto_data d; gf_auto_config c; gf_auto_model m, back; gf_auto_fit_report r; size_t i, n, need, label, half, replaced; double out[2], work[16], sum = 0; memset(&f, 0, sizeof f); memset(&d, 0, sizeof d); memset(&c, 0, sizeof c); f.trees = 3; f.tree.grace = 20; f.tree.max_leaves = 12; f.tree.bins = 16; d.inputs = x; d.rows = ROWS; d.features = D; d.targets = classes; d.classes = 2; c.forest = &f; c.folds = 3; half = sizeof memory/2;
    TRY(gf_auto_fit(&d, &c, memory.bytes, half, &m, &r)); show("forest.score", r.results[0].measured.mean); TRY(gf_auto_model_write(&m, file, sizeof file, &n)); show("forest.file", (double)n); TRY(gf_auto_model_open(file, n, &need)); if (need > half) return 1; TRY(gf_auto_model_read(file, n, memory.bytes+half, half, &back));
    for (i = 0; i < 60; ++i) { TRY(gf_auto_learn(&back, x+i*D, D, classes[i], 1, out, 2, &label, &replaced, work, 16)); sum += out[1]; } show("forest.sum", sum); return 0;
}
static int choice(void) { /* the automatic choice between a linear model and small trees */
    gf_auto_data d; gf_auto_config c; gf_auto_model m; gf_auto_fit_report r; size_t i, label = 0, rows = 120; double out, work[64], sum = 0; memset(&d, 0, sizeof d); memset(&c, 0, sizeof c); d.inputs = x; d.rows = rows; d.features = D; d.targets = y; c.probe = 1; c.folds = 2; c.without_ensembles = c.without_tuning = c.without_networks = 1; TRY(gf_auto_fit(&d, &c, memory.bytes, sizeof memory, &m, &r)); show("choice.winner", (double)r.winner); show("choice.rmse", r.results[r.winner].measured.mean); if (m.scratch_doubles > 64) return 1; for (i = rows; i < ROWS; ++i) { TRY(gf_auto_predict(&m, x+i*D, D, &out, 1, &label, work, 64)); sum += fabs(out-y[i]); } show("choice.error", sum/(double)(ROWS-rows)); return 0;
}
static int anomaly(void) {
    gf_hst h; gf_hst_config c; size_t a, b, e, i, at; double score, limit; memset(&c, 0, sizeof c); c.trees = 10; c.depth = 6; c.window = 64; TRY(gf_hst_workspace(D, &c, &a, &b, &e)); at = a*sizeof(double); if (at+(b+e)*sizeof(uint32_t) > sizeof memory) return 1; TRY(gf_hst_init(&h, D, &c, (double *)(void *)memory.bytes, a, (uint32_t *)(void *)(memory.bytes+at), b, (uint32_t *)(void *)(memory.bytes+at+b*sizeof(uint32_t)), e)); for (i = 0; i < ROWS; ++i) TRY(gf_hst_learn(&h, x+i*D, D)); TRY(gf_hst_score(&h, x, D, &score)); TRY(gf_hst_threshold(&h, &limit)); show("anomaly.score", score); show("anomaly.limit", limit); return 0;
}
int main(void) {
    gf_random g; size_t i; gf_random_init(&g, 9); for (i = 0; i < ROWS; ++i) { double *r = x+i*D; r[0] = gf_random_normal(&g); r[1] = gf_random_uniform(&g)*4-2; r[2] = (double)gf_random_below(&g, 5); y[i] = 2*r[0]-r[1]+.5*r[2]+.1*gf_random_normal(&g); classes[i] = y[i] > 1; } show("random", x[ROWS*D-3]);
    if (small_network() || online_network() || forest() || choice() || anomaly()) { printf("FAILED\n"); return 1; } printf("finished\n"); return 0;
}
