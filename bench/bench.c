/* SPDX-License-Identifier: Apache-2.0 */
/* Times of the main operations on generated data: make bench */
#define _POSIX_C_SOURCE 200809L
#include "gofast/gbdt.h"
#include "gofast/hoeffding.h"
#include "gofast/linear.h"
#include "gofast/nn.h"
#include "gofast/random.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
enum { ROWS = 10000, FEATURES = 20 };
static double x[ROWS*FEATURES], y[ROWS], one_hot[ROWS*2]; static size_t classes[ROWS];
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec+1e-9*(double)t.tv_nsec; }
static void *room(size_t n, size_t size) { void *p = calloc(n, size); if (!p) exit(1); return p; }
static void must(gf_status s) { if (s != GF_OK) { fprintf(stderr, "bench: %s\n", gf_status_string(s)); exit(1); } }
static volatile double sink;
/* The best of five runs of the statement, divided by count. */
#define TIME(name, unit, scale, count, statement) do { double best = 1e9; int run_; for (run_ = 0; run_ < 5; ++run_) { double begin = now(), spent; statement; spent = now()-begin; if (spent < best) best = spent; } printf("%-44s %10.3f %s\n", name, best*(scale)/(double)(count), unit); } while (0)
static gf_dense_network network(const size_t *sizes, size_t count, gf_activation last) { gf_dense_network n; size_t i; n.count = count; n.layers = room(count, sizeof *n.layers); for (i = 0; i < count; ++i) { gf_dense_layer *l = &n.layers[i]; l->inputs = sizes[i]; l->outputs = sizes[i+1]; l->weights = room(l->inputs*l->outputs, sizeof(double)); l->biases = room(l->outputs, sizeof(double)); l->activation = i+1 < count ? GF_TANH : last; } must(gf_dense_initialize(&n, GF_INIT_AUTO, 1)); return n; }
int main(void) {
    gf_random g; size_t i, j; gf_random_init(&g, 1);
    for (i = 0; i < ROWS; ++i) { double *v = x+i*FEATURES; for (j = 0; j < FEATURES; ++j) v[j] = gf_random_normal(&g); y[i] = v[0]*v[1]+v[2]+.1*gf_random_normal(&g); classes[i] = y[i] > 0; one_hot[2*i+classes[i]] = 1; }
    { static const size_t sizes[] = {FEATURES, 64, 32, 2}; gf_dense_network n = network(sizes, 3, GF_SOFTMAX); size_t p, t; double *s, out[2]; must(gf_dense_requirements(&n, &p, &t)); s = room(p, sizeof *s);
      TIME("network 20-64-32-2, prediction", "us", 1e6, ROWS, for (i = 0; i < ROWS; ++i) { must(gf_dense_predict(&n, x+i*FEATURES, FEATURES, out, 2, s, p)); sink = out[0]; }); }
    { static const size_t sizes[] = {FEATURES, 64, 2}; gf_dense_network n = network(sizes, 2, GF_SOFTMAX); size_t p, t, w, *index = room(ROWS, sizeof *index); double *s, *a, *b; gf_fit_config c; gf_optimizer o; gf_fit_report r; must(gf_dense_requirements(&n, &p, &t)); must(gf_dense_fit_workspace(&n, ROWS, 32, &w)); s = room(w, sizeof *s); a = room(t, sizeof *a); b = room(t, sizeof *b); memset(&c, 0, sizeof c); c.epochs = 5; c.batch_size = 32; c.learning_rate = .01; c.seed = 1;
      TIME("network 20-64-2, epoch of 10000 rows, Adam", "ms", 1e3, 5, must(gf_dense_initialize(&n, GF_INIT_AUTO, 1)); must(gf_optimizer_init(&o, GF_OPT_ADAM, t-2*p, a, b)); must(gf_dense_fit(&n, x, one_hot, ROWS, NULL, NULL, 0, &c, &o, &r, s, w, index, ROWS))); }
    { gf_gbdt m; gf_gbdt_train_config c; gf_gbdt_bin_map map; size_t nd, ni, nf, sample, nodes = 100*127; double *edges = room(FEATURES*255, 8), *values, *s, base[1], out[1]; size_t counts[FEATURES], *index; unsigned char missing[FEATURES]; gf_gbdt_train_frame *frames; gf_tree *trees = room(100, sizeof *trees); gf_tree_node *store = room(nodes, sizeof *store); uint8_t *bins = room(ROWS*FEATURES, 1); gf_gbdt_bin_map ready;
      must(gf_gbdt_quantile_sample_capacity(ROWS, &sample)); values = room(sample, 8); must(gf_gbdt_train_workspace(ROWS, 256, 6, 0, &nd, &ni, &nf)); s = room(nd, 8); index = room(ni, sizeof *index); frames = room(nf, sizeof *frames); memset(&c, 0, sizeof c); c.rounds = 100; c.max_depth = 6; c.bin_map = &ready; must(gf_gbdt_histogram_workspace(ROWS, FEATURES, 6, &c.histogram_count)); c.histograms = room(c.histogram_count, 8);
      TIME("trees, training on 10000 x 20, 100 rounds", "ms", 1e3, 1, must(gf_gbdt_quantile_bins_fit(&map, x, ROWS, FEATURES, 256, NULL, edges, FEATURES*255, counts, FEATURES, missing, FEATURES, values, sample)); must(gf_gbdt_bin_map_encode(&map, x, ROWS, FEATURES, NULL, bins, ROWS*FEATURES, &ready)); must(gf_gbdt_train(&m, x, y, NULL, ROWS, FEATURES, 0, &c, base, trees, 100, store, nodes, s, nd, index, ni, frames, nf)));
      TIME("trees, 100 of depth 6, prediction", "us", 1e6, ROWS, for (i = 0; i < ROWS; ++i) { must(gf_gbdt_scores(&m, x+i*FEATURES, FEATURES, out, 1)); sink = out[0]; }); }
    { double w[2*FEATURES], b[2], *s; size_t n; gf_logistic_config c = {0, 0, 0}; gf_logistic_report r; must(gf_logistic_fit_workspace(FEATURES, 2, &n)); s = room(n, 8); TIME("logistic regression on 10000 x 20", "ms", 1e3, 1, must(gf_logistic_fit(x, classes, NULL, ROWS, FEATURES, 2, &c, w, b, &r, s, n))); }
    { gf_hoeffding_forest f; gf_hoeffding_forest_config c; gf_hoeffding_storage s; size_t n; gf_hoeffding_member *m; double out[2]; size_t gone; memset(&c, 0, sizeof c); memset(&s, 0, sizeof s); c.tree.features = FEATURES; c.tree.classes = 2; c.tree.max_leaves = 100; c.seed = 1; must(gf_hoeffding_forest_requirements(&c, &n, &s)); m = room(n, sizeof *m); s.nodes = room(s.node_count, sizeof *s.nodes); s.leaves = room(s.leaf_count, sizeof *s.leaves); s.histograms = room(s.histogram_count, sizeof *s.histograms); s.doubles = room(s.double_count, sizeof(double)); s.indices = room(s.index_count, sizeof(size_t));
      TIME("online forest of 10 trees, one record", "us", 1e6, ROWS, must(gf_hoeffding_forest_init(&f, &c, m, n, &s)); for (i = 0; i < ROWS; ++i) must(gf_hoeffding_forest_learn(&f, x+i*FEATURES, FEATURES, classes[i], 0, 1, out, 2, &gone))); }
    return 0; /* the process ends, so nothing is freed */
}
