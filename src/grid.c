/* SPDX-License-Identifier: Apache-2.0 */
/* Cross-validated search over settings of the caller. */
#include "gofast/grid.h"
#include "gofast/random.h"
#include "gofast/scaler.h"
#include "auto_internal.h"
#include <math.h>
#include <string.h>
#define GOLDEN UINT64_C(0x9e3779b97f4a7c15)
/* ---- spaces ---- */
enum { AXES = 7 };
static size_t axis_count(const gf_tune_axis *a) { return a->count ? a->count : 1; }
static double axis_value(const gf_tune_axis *a, size_t i) { return a->count ? a->values[i] : 0; }
static size_t axes_of(const gf_grid_space *s, const gf_tune_axis *axes[AXES]) { /* the hidden layers are counted apart */
    if (s->learner == GF_AUTO_LINEAR) { axes[0] = &s->l2; return 1; }
    if (s->learner == GF_AUTO_TREES) { axes[0] = &s->rounds; axes[1] = &s->depth; axes[2] = &s->learning_rate; axes[3] = &s->min_leaf; axes[4] = &s->l2; axes[5] = &s->subsample; return 6; }
    axes[0] = &s->activation; axes[1] = &s->learning_rate; axes[2] = &s->batch_size; axes[3] = &s->dropout; axes[4] = &s->weight_decay; axes[5] = &s->layer_norm; return 6;
}
gf_status gf_grid_size(const gf_grid_space *s, size_t *count) {
    const gf_tune_axis *axes[AXES]; size_t i, j, n, total = 1; if (!s || !count || s->learner > GF_AUTO_NETWORK) return GF_INVALID_ARGUMENT;
    if (s->learner == GF_AUTO_NETWORK && s->hidden_count) { if (!s->hidden) return GF_INVALID_ARGUMENT; total = s->hidden_count; }
    n = axes_of(s, axes); for (i = 0; i < n; ++i) { if (axes[i]->count && !axes[i]->values) return GF_INVALID_ARGUMENT; for (j = 0; j < axes[i]->count; ++j) if (!(axes[i]->values[j] >= 0 && axes[i]->values[j] <= 1e9)) return GF_INVALID_ARGUMENT; if (axis_count(axes[i]) > SIZE_MAX/total) return GF_OVERFLOW; total *= axis_count(axes[i]); }
    *count = total; return GF_OK;
}
gf_status gf_grid_candidate(const gf_grid_space *s, size_t index, gf_auto_settings *out) {
    const gf_tune_axis *axes[AXES]; double v[AXES]; size_t i, n, total; gf_auto_settings c; gf_status status; if (!out) return GF_INVALID_ARGUMENT;
    TRY(gf_grid_size(s, &total)); if (index >= total) return GF_INVALID_ARGUMENT;
    memset(&c, 0, sizeof c); c.learner = s->learner; if (s->learner == GF_AUTO_NETWORK && s->hidden_count) { memcpy(c.hidden, s->hidden[index%s->hidden_count], sizeof c.hidden); index /= s->hidden_count; }
    n = axes_of(s, axes); for (i = 0; i < n; ++i) { v[i] = axis_value(axes[i], index%axis_count(axes[i])); index /= axis_count(axes[i]); }
    if (s->learner == GF_AUTO_LINEAR) c.l2 = v[0];
    else if (s->learner == GF_AUTO_TREES) { c.rounds = (size_t)v[0]; c.depth = (size_t)v[1]; c.learning_rate = v[2]; c.min_leaf = (size_t)v[3]; c.l2 = v[4]; c.subsample = v[5]; }
    else { if (v[0] > GF_AUTO_SIGMOID) return GF_INVALID_ARGUMENT; c.activation = (gf_auto_activation)v[0]; c.learning_rate = v[1]; c.batch_size = (size_t)v[2]; c.dropout = v[3]; c.weight_decay = v[4]; c.layer_norm = v[5] != 0; }
    *out = c; return GF_OK;
}
/* ---- folds ---- */
typedef struct { const gf_grid_data *d; gf_grid_config c; size_t outputs; size_t *train, *trained, *held, *test, *tested; } plan; /* rows per fold; the last held of the trained rows validate */
static gf_status check(const gf_grid_data *d, const gf_auto_settings *s, size_t count, const gf_grid_config *in, gf_grid_config *c) {
    size_t i, j; if (!d || !d->inputs || !d->targets || !d->rows || !d->features || d->classes == 1 || !s || !count) return GF_INVALID_ARGUMENT;
    if (d->rows > SIZE_MAX/64/d->features || d->classes > d->rows) return GF_OVERFLOW;
    memset(c, 0, sizeof *c); if (in) *c = *in;
    if (!c->folds) c->folds = 5;
    if (!c->epochs) c->epochs = 100;
    if (!c->patience) c->patience = 10;
    if (!c->seed) c->seed = 1;
    if (!(c->validation_ratio > 0)) c->validation_ratio = .1;
    if (!c->score) c->score = d->classes ? GF_AUTO_SCORE_ACCURACY : GF_AUTO_SCORE_RMSE;
    if (c->folds < 2 || c->folds > d->rows || c->validation_ratio >= 1 || c->score > GF_AUTO_SCORE_R2 || (c->score < GF_AUTO_SCORE_RMSE) != (d->classes > 0) || count > SIZE_MAX/64/c->folds || d->rows > SIZE_MAX/64/(c->folds+1) || (c->ordered && d->rows/(c->folds+1) <= c->gap)) return GF_INVALID_ARGUMENT;
    for (i = 0; i < d->rows; ++i) { double y = d->targets[i]; if (!isfinite(y) || (d->weights && !(d->weights[i] >= 0 && isfinite(d->weights[i]))) || (d->classes && !(y >= 0 && y < (double)d->classes && y == floor(y)))) return GF_INVALID_ARGUMENT; for (j = 0; j < d->features; ++j) if (!isfinite(d->inputs[i*d->features+j])) return GF_INVALID_ARGUMENT; }
    for (i = 0; i < count; ++i) { const gf_auto_settings *e = &s[i]; if (e->learner > GF_AUTO_NETWORK || e->activation > GF_AUTO_SIGMOID || e->loss || e->balanced || e->gaps_in_trees || e->categories_in_trees || e->column_sample != 0 || e->depth > 24 || e->batch_size > d->rows || !(e->learning_rate >= 0) || !(e->dropout >= 0 && e->dropout < 1) || !(e->weight_decay >= 0) || !(e->l2 >= 0) || !(e->subsample >= 0 && e->subsample <= 1)) return GF_INVALID_ARGUMENT; for (j = 1; j < GF_AUTO_MAX_LAYERS; ++j) if (e->hidden[j] && !e->hidden[j-1]) return GF_INVALID_ARGUMENT; }
    return GF_OK;
}
/* Rows of every class in random order, one class after the other. */
static void grouped(const plan *p, const size_t *rows, size_t n, gf_random *g, size_t *order, size_t *out, size_t *starts) {
    size_t i, k = p->outputs; gf_random_permutation(g, order, n); memset(starts, 0, (k+1)*sizeof *starts);
    for (i = 0; i < n; ++i) ++starts[1+(p->d->classes ? (size_t)p->d->targets[rows ? rows[i] : i] : 0)];
    for (i = 0; i < k; ++i) starts[i+1] += starts[i];
    for (i = 0; i < n; ++i) { size_t row = rows ? rows[order[i]] : order[i]; out[starts[p->d->classes ? (size_t)p->d->targets[row] : 0]++] = row; }
    for (i = k; i > 0; --i) starts[i] = starts[i-1];
    starts[0] = 0;
}
static size_t cut_of(size_t n, double ratio) { size_t cut = (size_t)round(ratio*(double)n); if (n >= 2) { if (!cut) cut = 1; if (cut > n-1) cut = n-1; } return cut; }
static gf_status make_folds(plan *p, arena *a, int early) {
    const gf_grid_data *d = p->d; size_t n = d->rows, k = p->c.folds, f, i, c, *order, *rows, *starts, high; gf_random g;
    TOP(p->train, n*k); TOP(p->trained, k); TOP(p->held, k); TOP(p->test, n*k); TOP(p->tested, k); high = a->high; TOP(order, n); TOP(rows, n); TOP(starts, p->outputs+1); memset(p->trained, 0, k*sizeof *p->trained); memset(p->held, 0, k*sizeof *p->held); memset(p->tested, 0, k*sizeof *p->tested); gf_random_seed(&g, p->c.seed, p->c.seed+1);
    if (p->c.ordered) for (f = 0; f < k; ++f) { size_t lo = (f+1)*n/(k+1), hi = (f+2)*n/(k+1); for (i = 0; i < lo-p->c.gap; ++i) p->train[f*n+p->trained[f]++] = i; for (i = lo; i < hi; ++i) p->test[f*n+p->tested[f]++] = i; }
    else { grouped(p, NULL, n, &g, order, rows, starts); for (i = 0; i < n; ++i) { f = i%k; p->test[f*n+p->tested[f]++] = rows[i]; }
        for (f = 0; f < k; ++f) { for (c = 0; c < k; ++c) if (c != f) { memcpy(p->train+f*n+p->trained[f], p->test+c*n, p->tested[c]*sizeof *rows); p->trained[f] += p->tested[c]; } gf_random_shuffle(&g, p->train+f*n, p->trained[f]); } }
    for (f = 0; early && f < k; ++f) { size_t *t = p->train+f*n, m = p->trained[f]; if (m < 4) continue;
        if (p->c.ordered) { size_t cut = (size_t)round((double)m*(1-p->c.validation_ratio)); if (cut < 1 || cut >= m) return GF_INVALID_ARGUMENT; p->held[f] = m-cut; continue; }
        if (!d->classes) { gf_random_permutation(&g, order, m); memcpy(rows, t, m*sizeof *t); for (i = 0; i < m; ++i) t[i] = rows[order[i]]; p->held[f] = m-cut_of(m, 1-p->c.validation_ratio); continue; }
        { size_t first = 0, rest = 0, all = 0; grouped(p, t, m, &g, order, rows, starts); for (c = 0; c < p->outputs; ++c) all += starts[c+1] > starts[c] ? cut_of(starts[c+1]-starts[c], 1-p->c.validation_ratio) : 0;
          for (c = 0; c < p->outputs; ++c) { size_t size = starts[c+1]-starts[c], cut = size ? cut_of(size, 1-p->c.validation_ratio) : 0; memcpy(t+first, rows+starts[c], cut*sizeof *t); memcpy(t+all+rest, rows+starts[c]+cut, (size-cut)*sizeof *t); first += cut; rest += size-cut; }
          gf_random_shuffle(&g, t, first); gf_random_shuffle(&g, t+all, rest); p->held[f] = rest; } }
    a->high = high; return GF_OK;
}
/* ---- training ---- */
static gf_status network_of(const gf_auto_settings *s, size_t in, size_t outputs, int classes, arena *a, gf_dense_network *net) {
    static const gf_activation activations[] = {GF_TANH, GF_RELU, GF_SIGMOID}; size_t i, layers = 1; gf_dense_layer *l; while (layers <= GF_AUTO_MAX_LAYERS && s->hidden[layers-1]) ++layers;
    if (layers == 1) layers = 2;
    NEW(l, layers); memset(l, 0, layers*sizeof *l); net->layers = l; net->count = layers;
    for (i = 0; i < layers; ++i) { int last = i+1 == layers; l[i].inputs = in; in = l[i].outputs = last ? outputs : s->hidden[i] ? s->hidden[i] : 32; l[i].activation = !last ? activations[s->activation] : classes ? GF_SOFTMAX : GF_LINEAR; if (l[i].inputs > SIZE_MAX/64/in) return GF_OVERFLOW; NEW(l[i].weights, l[i].inputs*in); NEW(l[i].biases, in); if (s->layer_norm && !last) { NEW(l[i].gain, in); NEW(l[i].shift, in); } }
    return GF_OK;
}
typedef struct { double *x, *y, *out, *w; } matrices; /* w is NULL without weights */
/* Weights that are all 1 change nothing, but the last bits of a mean. */
static const double *weights_of(const matrices *m, size_t from, size_t n) { size_t i; for (i = 0; m->w && i < n; ++i) if (m->w[from+i] != 1) return m->w+from; return NULL; }
static gf_status run_network(const plan *p, const gf_auto_settings *s, size_t f, size_t n, size_t held, uint64_t seed, const matrices *m, size_t *epochs, arena *a) {
    const gf_grid_data *d = p->d; size_t i, k = p->outputs, w = d->features, pred, train, work, *order, tested = p->tested[f]; double *offset, *factor, *first, *second, *scratch, *batch; gf_dense_network net; gf_optimizer o; gf_fit_config c; gf_fit_report r; gf_random g; gf_status status;
    NEW(offset, w); NEW(factor, w); if (!p->c.without_scaling) { TRY(gf_scaler_fit(m->x, n+held, w, GF_STANDARDIZE, offset, factor)); for (i = 0; i < n+held+tested; ++i) TRY(gf_scaler_apply(offset, factor, m->x+i*w, m->x+i*w, w, 0)); }
    TRY(network_of(s, w, k, d->classes > 0, a, &net)); TRY(gf_dense_requirements(&net, &pred, &train)); gf_random_init(&g, seed); TRY(gf_dense_initialize_random(&net, GF_INIT_AUTO, &g));
    memset(&c, 0, sizeof c); c.epochs = s->epochs ? s->epochs : p->c.epochs; c.batch_size = s->batch_size ? s->batch_size : 32; c.learning_rate = s->learning_rate > 0 ? s->learning_rate : .01; c.dropout = s->dropout; c.patience = held ? p->c.patience : 0;
    NEW(first, train-2*pred); NEW(second, train-2*pred); TRY(gf_optimizer_init(&o, GF_OPT_ADAM, train-2*pred, first, second)); o.weight_decay = s->weight_decay; TRY(gf_dense_fit_workspace(&net, n, c.batch_size, &work)); NEW(scratch, work); NEW(order, n); NEW(batch, c.batch_size);
    TRY(gf_dense_fit_weighted_random(&net, m->x, m->y, weights_of(m, 0, n), n, held ? m->x+n*w : NULL, held ? m->y+n*k : NULL, held ? weights_of(m, n, held) : NULL, held, &c, &o, NULL, &g, &r, scratch, work, order, n, batch, c.batch_size)); *epochs = r.epochs_completed;
    for (i = 0; i < tested; ++i) TRY(gf_dense_predict(&net, m->x+(n+held+i)*w, w, m->out+i*k, k, scratch, work));
    return GF_OK;
}
static gf_status run_trees(const plan *p, const gf_auto_settings *s, size_t f, size_t n, size_t held, uint64_t seed, const matrices *m, arena *a) {
    const gf_grid_data *d = p->d; size_t i, k = p->outputs, w = d->features, sample, cells, nd, ni, nf, boosted = d->classes > 2 ? d->classes : 1, rounds = s->rounds ? s->rounds : 200, depth = s->depth ? s->depth : 6, least = s->min_leaf ? s->min_leaf : 20, leaves = (size_t)1 << depth, nodes, *counts, *indices; double *edges, *values, *scratch, *base; unsigned char *missing; uint8_t *bins; gf_gbdt_bin_map map; gf_gbdt_validation v; gf_gbdt_train_config c; gf_gbdt_train_frame *frames; gf_tree *trees; gf_tree_node *store; gf_gbdt g; gf_status status;
    memset(&c, 0, sizeof c); TRY(gf_gbdt_quantile_sample_capacity(n, &sample)); NEW(edges, w*255); NEW(counts, w); NEW(missing, w); NEW(values, sample); TRY(gf_gbdt_quantile_bins_fit(&map, m->x, n, w, 256, NULL, edges, w*255, counts, w, missing, w, values, sample)); NEW(bins, n*w); TRY(gf_gbdt_bin_map_encode(&map, m->x, n, w, NULL, bins, n*w, &map)); TRY(gf_gbdt_histogram_workspace(n, w, depth, &cells)); NEW(c.histograms, cells); c.histogram_count = cells;
    c.rounds = rounds; c.max_depth = depth; c.min_leaf = least; c.learning_rate = s->learning_rate; c.l2 = s->l2; c.subsample = s->subsample; c.seed = seed; c.bin_map = &map; if (held) { memset(&v, 0, sizeof v); v.data = m->x+n*w; v.targets = m->y+n; v.weights = m->w ? m->w+n : NULL; v.rows = held; NEW(v.scores, held*boosted); v.score_capacity = held*boosted; c.validation = &v; }
    if (n/least+1 < leaves) leaves = n/least+1;
    if (rounds > SIZE_MAX/256/boosted/(2*leaves)) return GF_OVERFLOW;
    nodes = rounds*boosted*(2*leaves-1); TRY(gf_gbdt_train_workspace_ex(n, w, 256, depth, d->classes, &nd, &ni, &nf)); NEW(scratch, nd); NEW(indices, ni); NEW(frames, nf); NEW(base, boosted); NEW(trees, rounds*boosted); NEW(store, nodes);
    TRY(gf_gbdt_train(&g, m->x, m->y, m->w, n, w, d->classes, &c, base, trees, rounds*boosted, store, nodes, scratch, nd, indices, ni, frames, nf));
    for (i = 0; i < p->tested[f]; ++i) { const double *x = m->x+(n+held+i)*w; TRY(d->classes ? gf_gbdt_probabilities(&g, x, w, m->out+i*k, k) : gf_gbdt_scores(&g, x, w, m->out+i, 1)); }
    return GF_OK;
}
static gf_status run_linear(const plan *p, const gf_auto_settings *s, size_t f, size_t n, const matrices *m, arena *a) {
    const gf_grid_data *d = p->d; size_t i, k = p->outputs, w = d->features, work, *classes; double *weights, *biases, *scratch; gf_status status; NEW(weights, k*w); NEW(biases, k);
    if (!d->classes) { TRY(gf_linear_fit_workspace(w, &work)); NEW(scratch, work); TRY(m->w ? gf_linear_fit_weighted(m->x, n*w, m->y, n, m->w, n, n, w, s->l2, weights, biases, scratch, work) : gf_linear_fit(m->x, n*w, m->y, n, n, w, s->l2, weights, biases, scratch, work)); }
    else { gf_logistic_config c = {0, 0, 0}; gf_logistic_report r; c.l2 = s->l2; NEW(classes, n); for (i = 0; i < n; ++i) classes[i] = (size_t)m->y[i]; TRY(gf_logistic_fit_workspace(w, k, &work)); NEW(scratch, work); TRY(gf_logistic_fit(m->x, classes, m->w, n, w, k, &c, weights, biases, &r, scratch, work)); }
    for (i = 0; i < p->tested[f]; ++i) { const double *x = m->x+(n+i)*w; TRY(d->classes ? gf_logistic_probabilities(weights, biases, k, w, x, w, m->out+i*k, k) : gf_linear_predict(weights, w, *biases, x, w, m->out+i)); }
    return GF_OK;
}
static gf_status train_and_score(const plan *p, const gf_auto_settings *s, size_t index, size_t f, arena *a, double *score, size_t *epochs) {
    const gf_grid_data *d = p->d; size_t i, j, k = p->outputs, w = d->features, n = p->trained[f]-p->held[f], held = p->held[f], tested = p->tested[f], *places; const size_t *train = p->train+f*d->rows, *test = p->test+f*d->rows; matrices m; double *truth; gf_score_item *items; uint64_t seed = p->c.seed ^ (uint64_t)index << 20 ^ (uint64_t)(f+1)*GOLDEN; int wide = s->learner == GF_AUTO_NETWORK; gf_status status;
    if (s->learner == GF_AUTO_LINEAR) { n += held; held = 0; } /* nothing to stop early */
    m.w = NULL; if (d->weights) { NEW(m.w, n+held); for (i = 0; i < n+held; ++i) m.w[i] = d->weights[train[i]] > 0 ? d->weights[train[i]] : 1; }
    *epochs = 0; NEW(m.x, (n+held+tested)*w); NEW(m.y, (n+held)*(wide ? k : 1)); NEW(m.out, tested*k); NEW(truth, tested); NEW(places, tested); NEW(items, tested);
    for (i = 0; i < n+held; ++i) { double y = d->targets[train[i]]; memcpy(m.x+i*w, d->inputs+train[i]*w, w*sizeof(double)); if (wide && d->classes) for (j = 0; j < k; ++j) m.y[i*k+j] = (double)j == y; else m.y[i] = y; }
    for (i = 0; i < tested; ++i) { memcpy(m.x+(n+held+i)*w, d->inputs+test[i]*w, w*sizeof(double)); truth[i] = d->targets[test[i]]; places[i] = i; }
    TRY(wide ? run_network(p, s, f, n, held, seed, &m, epochs, a) : s->learner == GF_AUTO_TREES ? run_trees(p, s, f, n, held, seed, &m, a) : run_linear(p, s, f, n, &m, a));
    *score = gf_auto_score_rows(truth, d->classes, m.out, places, tested, p->c.score, items); return GF_OK;
}
/* ---- search ---- */
typedef struct { const plan *p; const gf_auto_settings *s; unsigned char *memory; size_t each; double *scores; size_t *epochs; gf_status *states; } job;
static void work(void *context, size_t index, size_t worker) { const job *j = (const job *)context; size_t k = j->p->c.folds; arena a; a.base = j->memory+worker*j->each; a.low = 0; a.high = j->each; j->states[index] = train_and_score(j->p, &j->s[index/k], index/k, index%k, &a, &j->scores[index], &j->epochs[index]); }
static gf_status needed(const gf_grid_data *d, const gf_auto_settings *s, size_t count, const gf_grid_config *c, size_t *shared, size_t *each) {
    double n = (double)d->rows, w = (double)d->features, k = d->classes ? (double)d->classes : 1, most = 0, folds = (double)c->folds, all; size_t i, j; gf_status status;
    for (i = 0; i < count; ++i) {
        double own = 0; const gf_auto_settings *e = &s[i]; size_t x, y, z;
        if (e->learner == GF_AUTO_LINEAR) { TRY(d->classes ? gf_logistic_fit_workspace(d->features, d->classes, &x) : gf_linear_fit_workspace(d->features, &x)); own = 8*((double)x+n+k*w+k); }
        else if (e->learner == GF_AUTO_TREES) { size_t depth = e->depth ? e->depth : 6; double boosted = k > 2 ? k : 1, rounds = e->rounds ? (double)e->rounds : 200, leaves = fmin(ldexp(1, (int)depth), n/(e->min_leaf ? (double)e->min_leaf : 20)+1); TRY(gf_gbdt_histogram_workspace(d->rows, d->features, depth, &x)); own = 8*(double)x; TRY(gf_gbdt_train_workspace_ex(d->rows, d->features, 256, depth, d->classes, &x, &y, &z)); own += 8*((double)x+(double)y)+(double)z*(double)sizeof(gf_gbdt_train_frame)+8*(w*257+n+50000+n*boosted)+n*w+rounds*boosted*(2*leaves*(double)sizeof(gf_tree_node)+(double)sizeof(gf_tree)); }
        else { double in = w, units = w, weights = 0; for (j = 0; j < GF_AUTO_MAX_LAYERS && (!j || e->hidden[j]); ++j) { double h = e->hidden[j] ? (double)e->hidden[j] : 32; weights += (in+3)*h; in = h; units += h; } weights += (in+3)*k; units += k; own = 8*(12*weights+16*units+2*w+(e->batch_size ? (double)e->batch_size : 32)*(w+k+8*units+3)+n); }
        if (own > most) most = own;
    }
    most = (most+8*((n+1)*w*2+n*(3*k+7)))*1.05+4096; all = 8*(2*n*folds+3*folds+2*n+k+1+2*(double)count*folds)+4096; if (!(most < (double)(SIZE_MAX/4)) || !(all < (double)(SIZE_MAX/4))) return GF_OVERFLOW;
    *each = rounded((size_t)most); *shared = rounded((size_t)all); return GF_OK;
}
gf_status gf_grid_memory(const gf_grid_data *d, const gf_auto_settings *s, size_t count, const gf_grid_config *config, size_t *bytes) {
    gf_grid_config c; size_t shared, each, workers; gf_status status; if (!bytes) return GF_INVALID_ARGUMENT;
    TRY(check(d, s, count, config, &c)); TRY(needed(d, s, count, &c, &shared, &each)); workers = gf_parallel_workers(c.parallel); if (each > (SIZE_MAX/2-shared)/workers) return GF_OVERFLOW;
    *bytes = shared+workers*each; return GF_OK;
}
gf_status gf_grid_search(const gf_grid_data *d, const gf_auto_settings *s, size_t count, const gf_grid_config *config, void *memory, size_t bytes, double *scores, size_t score_count, gf_tune_trial *trials, size_t trial_count, size_t *best) {
    plan p; job j; arena block, *a = &block; size_t i, f, k, need, shared, top = 0; int early = 0, maximize; gf_status status; if (!memory || !scores || !trials || !best) return GF_INVALID_ARGUMENT;
    memset(&p, 0, sizeof p); TRY(check(d, s, count, config, &p.c)); TRY(gf_grid_memory(d, s, count, config, &need)); k = p.c.folds; if (bytes < need || score_count < count*k || trial_count < count) return GF_BUFFER_TOO_SMALL;
    TRY(needed(d, s, count, &p.c, &shared, &j.each)); a->base = (unsigned char *)memory; a->low = 0; a->high = shared; p.d = d; p.outputs = d->classes ? d->classes : 1; for (i = 0; i < count; ++i) early = early || s[i].learner != GF_AUTO_LINEAR;
    TRY(make_folds(&p, a, early && !p.c.without_early_stopping)); TOP(j.epochs, count*k); TOP(j.states, count*k); j.p = &p; j.s = s; j.memory = (unsigned char *)memory+shared; j.scores = scores; gf_parallel_run(p.c.parallel, count*k, work, &j);
    for (i = 0; i < count*k; ++i) if (j.states[i] != GF_OK) return j.states[i];
    maximize = gf_auto_score_maximize(p.c.score);
    for (i = 0; i < count; ++i) { double mean = 0, square = 0; trials[i].iterations = 0; for (f = 0; f < k; ++f) { mean += scores[i*k+f]; trials[i].iterations += j.epochs[i*k+f]; } mean /= (double)k; for (f = 0; f < k; ++f) square += (scores[i*k+f]-mean)*(scores[i*k+f]-mean); trials[i].mean = mean; trials[i].standard_deviation = sqrt(square/(double)(k-1)); if (isnan(mean)) continue; if (isnan(trials[top].mean) || (maximize ? mean > trials[top].mean : mean < trials[top].mean)) top = i; }
    *best = top; return GF_OK;
}
