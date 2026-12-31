/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/auto_fit.h"
#include "gofast/split.h"
#include <math.h>
#include <string.h>
#define TRY(call) do { status = (call); if (status != GF_OK) return status; } while (0)
#define NONE SIZE_MAX
#define RUNGS 4
#define RUNG_ROWS 500

/* Memory from both ends of one block: models grow from the low end, the state
 * of the search lies at the high end. */
typedef struct { unsigned char *base; size_t low, high; } arena;
typedef union { double d; size_t s; void *p; uint64_t u; } unit;
static size_t rounded(size_t bytes) { return (bytes+sizeof(unit)-1)/sizeof(unit)*sizeof(unit); }
static void *take(arena *a, size_t count, size_t size, int top) {
    size_t bytes;
    if (count > (SIZE_MAX-sizeof(unit))/size) return NULL;
    bytes = rounded(count*size); if (bytes > a->high-a->low) return NULL;
    if (top) { a->high -= bytes; return a->base+a->high; }
    a->low += bytes; return a->base+a->low-bytes;
}
#define NEW(pointer, count) do { (pointer) = take(a, (count), sizeof *(pointer), 0); if (!(pointer)) return GF_BUFFER_TOO_SMALL; } while (0)
#define TOP(pointer, count) do { (pointer) = take(a, (count), sizeof *(pointer), 1); if (!(pointer)) return GF_BUFFER_TOO_SMALL; } while (0)

typedef struct { const char *name, *description; gf_auto_learner learner; size_t rounds, depth, hidden[2], least; double rate; int native; size_t rank; } recipe;
static const recipe recipes[] = {
    {"linear", "linear or logistic regression", GF_AUTO_LINEAR, 0, 0, {0,0}, 0, 0, 0, 0},
    {"trees-s", "up to 50 trees of depth 3", GF_AUTO_TREES, 50, 3, {0,0}, 0, .1, 0, 1},
    {"trees-m", "up to 200 trees of depth 5", GF_AUTO_TREES, 200, 5, {0,0}, 0, .1, 0, 2},
    {"trees-native", "up to 200 trees of depth 5 that split missing values and sets of categories", GF_AUTO_TREES, 200, 5, {0,0}, 0, .1, 1, 2},
    {"network-s", "network with a hidden layer of 16", GF_AUTO_NETWORK, 0, 0, {16,0}, 0, .01, 0, 3},
    {"network-l", "network with hidden layers of 64 and 32", GF_AUTO_NETWORK, 0, 0, {64,32}, 1000, .01, 0, 4},
    {"trees-l", "up to 800 trees of depth 8", GF_AUTO_TREES, 800, 8, {0,0}, 300, .05, 0, 5}};
#define RECIPES (sizeof recipes/sizeof *recipes)

typedef struct {
    const gf_auto_data *d; gf_auto_config c; size_t outputs; arena *a;
    size_t *order, *starts; size_t groups;       /* rows by class in random order, or by time */
    size_t *train, *test; double *oof;           /* results x rows x outputs */
    size_t *fold_of;                             /* fold that tests a row, or NONE */
    const double *balance;
    const recipe *use[GF_AUTO_MAX_RESULTS]; int weighted[GF_AUTO_MAX_RESULTS];
} search;

static void sift(double *v, size_t root, size_t n) {
    while (root < n/2) {
        size_t child = 2*root+1; double tmp; if (child+1 < n && v[child+1] > v[child]) ++child;
        if (v[root] >= v[child]) return;
        tmp = v[root]; v[root] = v[child]; v[child] = tmp; root = child;
    }
}
static void sort(double *v, size_t n) {
    size_t i; for (i = n/2; i > 0; --i) sift(v, i-1, n);
    for (i = n; i > 1; --i) { double tmp = v[0]; v[0] = v[i-1]; v[i-1] = tmp; sift(v, 0, i-1); }
}
static int later(const double *t, size_t a, size_t b) { return t[a] > t[b] || (t[a] == t[b] && a > b); }
static void sort_rows(const double *t, size_t *v, size_t n) {
    size_t i, end;
    for (i = n/2+n; i > 0; --i) { /* build the heap, then take the latest */
        size_t root, tmp;
        if (i > n) { root = i-n-1; end = n; } else { tmp = v[0]; v[0] = v[i-1]; v[i-1] = tmp; root = 0; end = i-1; }
        while (root < end/2) { size_t child = 2*root+1; if (child+1 < end && later(t, v[child+1], v[child])) ++child; if (!later(t, v[child], v[root])) break; tmp = v[root]; v[root] = v[child]; v[child] = tmp; root = child; }
    }
}
/* Fills, encoding and scaling are learned from the training rows only. */
static gf_status fit_encoder(arena *a, const gf_auto_data *d, const size_t *rows, size_t n, int native, gf_auto_member *m) {
    double *fill, *mean, *factor, *values; size_t *codes, i, f, mark; unsigned char *indicator;
    m->native = native; m->width = d->features; if (native) return GF_OK;
    NEW(fill, d->features); NEW(mean, d->features); NEW(factor, d->features); NEW(codes, d->features); NEW(indicator, d->features);
    mark = a->low; NEW(values, n); m->width = 0;
    for (f = 0; f < d->features; ++f) {
        size_t count = 0, top = 0; double sum = 0, square = 0;
        fill[f] = mean[f] = 0; factor[f] = 1; codes[f] = 0; indicator[f] = 0;
        for (i = 0; i < n; ++i) { double x = d->inputs[rows[i]*d->features+f]; if (isnan(x)) continue; values[count++] = x; if (x >= (double)top) top = d->categorical && d->categorical[f] ? (size_t)x+1 : 0; }
        if (d->categorical && d->categorical[f]) { codes[f] = top ? top : 1; m->width += codes[f]; continue; }
        indicator[f] = count > 0 && count < n; m->width += 1+(size_t)indicator[f]; if (!count) continue;
        sort(values, count); fill[f] = count%2 ? values[count/2] : values[count/2-1]/2+values[count/2]/2;
        for (i = 0; i < n; ++i) { double x = d->inputs[rows[i]*d->features+f], delta; if (isnan(x)) x = fill[f]; delta = x-sum; sum += delta/(double)(i+1); square += delta*(x-sum); }
        if (!isfinite(sum) || !isfinite(square)) return GF_OVERFLOW;
        mean[f] = sum; if (square > 0) factor[f] = 1/sqrt(square/(double)n);
    }
    a->low = mark; m->fill = fill; m->mean = mean; m->factor = factor; m->codes = codes; m->indicator = indicator; return GF_OK;
}
static void encode(const gf_auto_member *m, size_t features, const double *x, double *out) {
    size_t f, c;
    if (m->native) { memcpy(out, x, features*sizeof(double)); return; }
    for (f = 0; f < features; ++f) {
        if (m->codes[f]) { for (c = 0; c < m->codes[f]; ++c) *out++ = x[f] == (double)c; continue; }
        *out++ = ((isnan(x[f]) ? m->fill[f] : x[f])-m->mean[f])*m->factor[f]; if (m->indicator[f]) *out++ = isnan(x[f]);
    }
}
static size_t member_scratch(const gf_auto_member *m) {
    size_t i, n = m->width; if (m->learner == GF_AUTO_NETWORK) for (i = 0; i < m->network.count; ++i) n += m->network.layers[i].outputs;
    return n;
}
static gf_status run_member(const gf_auto_member *m, size_t features, size_t classes, const double *x, double *out, double *scratch) {
    size_t outputs = classes ? classes : 1; gf_status status;
    encode(m, features, x, scratch);
    if (m->learner == GF_AUTO_LINEAR) return classes ? gf_logistic_probabilities(m->weights, m->biases, classes, m->width, scratch, m->width, out, classes) : gf_linear_predict(m->weights, m->width, m->biases[0], scratch, m->width, out);
    if (m->learner == GF_AUTO_TREES) return classes ? gf_gbdt_probabilities(&m->trees, scratch, m->width, out, classes) : gf_gbdt_scores(&m->trees, scratch, m->width, out, 1);
    TRY(gf_dense_predict(&m->network, scratch, m->width, out, outputs, scratch+m->width, member_scratch(m)-m->width));
    if (!classes) { out[0] = out[0]*m->target_scale+m->target_mean; if (!isfinite(out[0])) return GF_OVERFLOW; }
    return GF_OK;
}
static double row_weight(const search *s, size_t row, int weighted) {
    double w = s->d->weights ? s->d->weights[row] : 1; if (weighted) w *= s->balance[(size_t)s->d->targets[row]];
    return w > 0 ? w : 1e-300; /* zero would mean one to the learners */
}
/* The rows after the first *n validate; time order keeps the latest there. */
static gf_status hold_out(search *s, arena *a, size_t *rows, size_t n, uint64_t seed, size_t *train) {
    size_t mark = a->low, *part, *work, *classes = NULL, *counts = NULL, *copy, i, k = 0, at; gf_status status;
    *train = n; if (n < 40) return GF_OK;
    if (s->d->times) { *train = n-n*15/100; return GF_OK; }
    NEW(part, n); NEW(work, n); NEW(copy, n);
    if (s->d->classes) {
        NEW(classes, n); NEW(counts, 2*s->d->classes); for (i = 0; i < n; ++i) classes[i] = (size_t)s->d->targets[rows[i]];
        TRY(gf_stratified_split(classes, n, s->d->classes, .85, seed, part, n, work, n, counts, 2*s->d->classes));
    } else TRY(gf_random_split(n, .85, seed, part, n, work, n));
    memcpy(copy, rows, n*sizeof *rows); for (i = 0; i < n; ++i) k += !part[i];
    *train = k; at = 0; for (i = 0; i < n; ++i) if (part[i]) rows[k++] = copy[i]; else rows[at++] = copy[i];
    a->low = mark; return GF_OK;
}
static int network_goes_on(void *user) { const search *s = (const search *)user; return s->c.should_stop ? s->c.should_stop(s->c.user) : 0; }
static gf_status fit_network(search *s, const recipe *r, double *x, double *y, double *w, size_t n, size_t held, uint64_t seed, gf_auto_member *m, arena *a) {
    size_t in = m->width, work, pred, train, *order; gf_optimizer o; double *first, *second, *scratch, *batch; gf_fit_config c; gf_fit_hooks h; gf_fit_report rep; gf_status status;
    TRY(gf_dense_requirements(&m->network, &pred, &train));
    TRY(gf_dense_initialize(&m->network, GF_INIT_AUTO, seed)); NEW(first, train-2*pred); NEW(second, train-2*pred); TRY(gf_optimizer_init(&o, GF_OPT_ADAM, train-2*pred, first, second));
    memset(&c, 0, sizeof c); c.epochs = held ? 200 : 60; c.batch_size = 32; c.patience = held ? 10 : 0; c.learning_rate = r->rate; c.seed = seed+1;
    TRY(gf_dense_fit_workspace(&m->network, n, 32, &work)); NEW(scratch, work); NEW(order, n); NEW(batch, 32); h.on_epoch = NULL; h.cancelled = network_goes_on; h.user = s;
    return gf_dense_fit_weighted(&m->network, x, y, w, n, n, held ? x+n*in : NULL, held ? y+n*s->outputs : NULL, held ? w+n : NULL, held, held, &c, &o, &h, &rep, scratch, work, order, n, batch, 32);
}
static gf_status fit_trees(search *s, const recipe *r, double *x, double *y, double *w, size_t n, size_t held, uint64_t seed, gf_auto_member *m, gf_tree *trees, gf_tree_node *nodes, size_t node_count, int32_t *codes, size_t code_count, double *base, size_t least, arena *a) {
    gf_gbdt_train_config c; gf_gbdt_validation v; gf_gbdt_bin_map map; size_t nd, ni, nf, sample, *counts, *indices; double *edges, *scratch, *values; unsigned char *missing; gf_gbdt_train_frame *frames; const unsigned char *categorical = m->native ? s->d->categorical : NULL; gf_status status;
    TRY(gf_gbdt_quantile_sample_capacity(n, &sample)); NEW(edges, m->width*255); NEW(counts, m->width); NEW(missing, m->width); NEW(values, sample);
    TRY(gf_gbdt_quantile_bins_fit(&map, x, n, m->width, 256, categorical, edges, m->width*255, counts, m->width, missing, m->width, values, sample));
    memset(&c, 0, sizeof c); c.rounds = r->rounds; c.max_depth = r->depth; c.min_leaf = least; c.learning_rate = r->rate; c.seed = seed; c.bin_map = &map;
    if (categorical) { c.categorical = categorical; c.categorical_count = m->width; c.category_storage = codes; c.category_capacity = code_count; }
    if (held) { memset(&v, 0, sizeof v); v.data = x+n*m->width; v.targets = y+n; v.weights = w+n; v.rows = held; NEW(v.scores, held*s->outputs); v.score_capacity = held*s->outputs; c.validation = &v; }
    TRY(categorical ? gf_gbdt_train_workspace_categorical(n, m->width, r->depth, s->d->classes, &nd, &ni, &nf) : gf_gbdt_train_workspace(n, 256, r->depth, s->d->classes, &nd, &ni, &nf));
    NEW(scratch, nd); NEW(indices, ni); NEW(frames, nf);
    return gf_gbdt_train(&m->trees, x, y, w, n, m->width, s->d->classes, &c, base, trees, r->rounds*(s->d->classes > 2 ? s->d->classes : 1), nodes, node_count, scratch, nd, indices, ni, frames, nf);
}
/* Trains a recipe on the rows, which may be reordered. The model stays at the
 * low end of the arena, everything else is released. */
static gf_status fit_member(search *s, const recipe *r, int weighted, size_t *rows, size_t n, uint64_t seed, gf_auto_member *m) {
    arena *a = s->a; const gf_auto_data *d = s->d; size_t i, j, train = n, mark, k = s->outputs; double *x, *y, *w; gf_status status;
    memset(m, 0, sizeof *m); m->learner = r->learner; m->target_scale = 1;
    if (r->learner != GF_AUTO_LINEAR) TRY(hold_out(s, a, rows, n, seed, &train));
    TRY(fit_encoder(a, d, rows, train, r->native, m));
#define MATRICES(targets) do { NEW(x, n*m->width); NEW(y, n*(targets)); NEW(w, n); \
        for (i = 0; i < n; ++i) { encode(m, d->features, d->inputs+rows[i]*d->features, x+i*m->width); w[i] = row_weight(s, rows[i], weighted); } } while (0)
    if (r->learner == GF_AUTO_LINEAR) {
        double *weights, *biases, *scratch; size_t work;
        NEW(weights, m->width*k); NEW(biases, k); mark = a->low; MATRICES(1);
        if (d->classes) {
            size_t *classes; gf_logistic_config c = {0, 0, 0}; gf_logistic_report rep; NEW(classes, n); for (i = 0; i < n; ++i) classes[i] = (size_t)d->targets[rows[i]];
            TRY(gf_logistic_fit_workspace(m->width, k, &work)); NEW(scratch, work); TRY(gf_logistic_fit(x, classes, w, n, m->width, k, &c, weights, biases, &rep, scratch, work));
        } else {
            for (i = 0; i < n; ++i) y[i] = d->targets[rows[i]];
            TRY(gf_linear_fit_workspace(m->width, &work)); NEW(scratch, work); TRY(gf_linear_fit_weighted(x, n*m->width, y, n, w, n, n, m->width, 1e-6, weights, biases, scratch, work));
        }
        m->weights = weights; m->biases = biases;
    } else if (r->learner == GF_AUTO_NETWORK) {
        size_t layers = r->hidden[1] ? 3 : 2, in = m->width; gf_dense_layer *l; double mean = 0, square = 0;
        NEW(l, layers); memset(l, 0, layers*sizeof *l);
        for (i = 0; i < layers; ++i) { l[i].inputs = in; in = l[i].outputs = i+1 < layers ? r->hidden[i] : k; l[i].activation = i+1 < layers ? GF_TANH : d->classes ? GF_SOFTMAX : GF_LINEAR; NEW(l[i].weights, l[i].inputs*l[i].outputs); NEW(l[i].biases, l[i].outputs); }
        m->network.layers = l; m->network.count = layers; mark = a->low; MATRICES(k);
        if (!d->classes) { /* networks learn the standardized target */
            for (i = 0; i < train; ++i) { double t = d->targets[rows[i]], delta = t-mean; mean += delta/(double)(i+1); square += delta*(t-mean); }
            if (!isfinite(square)) return GF_OVERFLOW;
            m->target_mean = mean; m->target_scale = square > 0 ? sqrt(square/(double)train) : 1;
        }
        for (i = 0; i < n; ++i) if (d->classes) for (j = 0; j < k; ++j) y[i*k+j] = (double)j == d->targets[rows[i]]; else y[i] = (d->targets[rows[i]]-m->target_mean)/m->target_scale;
        TRY(fit_network(s, r, x, y, w, train, n-train, seed, m, a));
    } else {
        size_t trees_wanted = r->rounds*(d->classes > 2 ? d->classes : 1), least = train >= 200 ? 20 : train/10 > 3 ? train/10 : 3, leaves = train/least+1, cap = (size_t)1 << r->depth, node_count, code_count = 0, used = 0, codes_used = 0; gf_tree *trees; gf_tree_node *nodes, *moved; int32_t *codes = NULL; double *base;
        if (leaves < cap) cap = leaves;
        node_count = trees_wanted*(2*cap-1); if (r->native && d->categorical) code_count = trees_wanted*(cap-1)*32+1;
        NEW(base, k); NEW(trees, trees_wanted); if (code_count) NEW(codes, code_count); NEW(nodes, node_count); mark = a->low; MATRICES(1); for (i = 0; i < n; ++i) y[i] = d->targets[rows[i]];
        TRY(fit_trees(s, r, x, y, w, train, n-train, seed, m, trees, nodes, node_count, codes, code_count, base, least, a));
        /* close the gap between used categories and nodes */
        for (i = 0; i < m->trees.tree_count; ++i) { used += trees[i].node_count; codes_used += trees[i].category_count; }
        moved = codes ? (gf_tree_node *)(void *)((unsigned char *)codes+rounded(codes_used*sizeof *codes)) : nodes;
        for (i = 0; i < m->trees.tree_count; ++i) trees[i].nodes = moved+(trees[i].nodes-nodes);
        memmove(moved, nodes, used*sizeof *nodes); mark = (size_t)((unsigned char *)moved-a->base)+rounded(used*sizeof *nodes);
    }
#undef MATRICES
    a->low = mark; return GF_OK;
}
/* Training and test rows of a fold among the size rows of this rung. */
static void fold_rows(const search *s, size_t fold, size_t size, size_t *train, size_t *test) {
    const gf_auto_data *d = s->d; size_t i, g; *train = *test = 0;
    if (d->times) {
        const size_t *o = s->order+d->rows-size; size_t k = s->c.folds+1, lo = (fold+1)*size/k, hi = (fold+2)*size/k; double start = d->times[o[lo]]-d->gap;
        for (i = 0; i < lo; ++i) if (d->times[o[i]] < start) s->train[(*train)++] = o[i];
        for (i = lo; i < hi; ++i) s->test[(*test)++] = o[i];
        return;
    }
    { size_t next = 0;
      for (g = 0; g < s->groups; ++g) {
        size_t n = s->starts[g+1]-s->starts[g], k = n;
        if (size < d->rows) { k = (size_t)floor((double)n*(double)size/(double)d->rows+.5); if (k < s->c.folds) k = s->c.folds; if (k > n) k = n; }
        for (i = 0; i < k; ++i) { size_t row = s->order[s->starts[g]+i]; if (next == fold) s->test[(*test)++] = row; else s->train[(*train)++] = row; next = (next+1)%s->c.folds; }
      } }
}
static double score_rows(const search *s, const double *predictions, const size_t *rows, size_t n, gf_auto_score score) {
    const gf_auto_data *d = s->d; size_t i, c, k = s->outputs; double sum = 0, square = 0, mean = 0, spread = 0;
    if (!n) return NAN;
    if (!d->classes) {
        for (i = 0; i < n; ++i) { double t = d->targets[rows[i]], e = predictions[rows[i]]-t, delta = t-mean; sum += fabs(e); square += e*e; mean += delta/(double)(i+1); spread += delta*(t-mean); }
        if (score == GF_AUTO_SCORE_MAE) return sum/(double)n;
        if (score == GF_AUTO_SCORE_R2) return spread > 0 ? 1-square/spread : 0;
        return sqrt(square/(double)n);
    }
    if (score == GF_AUTO_SCORE_BALANCED_ACCURACY) { /* mean recall of the classes that occur */
        size_t present = 0;
        for (c = 0; c < k; ++c) { size_t all = 0, right = 0; for (i = 0; i < n; ++i) if (d->targets[rows[i]] == (double)c) { const double *p = predictions+rows[i]*k; size_t j, best = 0; for (j = 1; j < k; ++j) if (p[j] > p[best]) best = j; ++all; right += best == c; } if (all) { sum += (double)right/(double)all; ++present; } }
        return sum/(double)present;
    }
    for (i = 0; i < n; ++i) { const double *p = predictions+rows[i]*k; size_t j, best = 0, t = (size_t)d->targets[rows[i]]; if (score == GF_AUTO_SCORE_LOG_LOSS) { sum -= log(fmax(p[t], 1e-15)); continue; } for (j = 1; j < k; ++j) if (p[j] > p[best]) best = j; sum += best == t; }
    return sum/(double)n;
}
static void summarize(const double *v, size_t n, double *mean, double *sd) {
    size_t i; double m = 0, q = 0; for (i = 0; i < n; ++i) m += v[i]/(double)n; for (i = 0; i < n; ++i) q += (v[i]-m)*(v[i]-m);
    *mean = m; *sd = n > 1 ? sqrt(q/(double)(n-1)) : 0;
}
static void measure(const search *s, const gf_auto_member *m, size_t bytes, gf_auto_candidate *c) {
    double operations = (double)s->d->features+(double)m->width; size_t i, j;
    if (m->learner == GF_AUTO_LINEAR) operations += (double)(m->width*s->outputs);
    else if (m->learner == GF_AUTO_NETWORK) for (i = 0; i < m->network.count; ++i) operations += (double)(m->network.layers[i].inputs*m->network.layers[i].outputs)+10*(double)m->network.layers[i].outputs;
    else for (i = 0; i < m->trees.tree_count; ++i) { double depth = 1; for (j = m->trees.trees[i].node_count; j > 1; j /= 2) depth += 1; operations += 4*depth; }
    c->latency_seconds = operations*1e-9; c->model_bytes = bytes;
}
static uint64_t seed_for(const search *s, size_t rung, size_t candidate, size_t fold) {
    return s->c.seed ^ (uint64_t)(rung+2) << 48 ^ (uint64_t)(candidate+1) << 32 ^ (uint64_t)(fold+1)*UINT64_C(0x2545f4914f6cdd1d);
}
static int stopped(const search *s) { return s->c.should_stop && s->c.should_stop(s->c.user); }
/* Cross-validates one candidate and keeps its out-of-fold predictions. */
static gf_status evaluate(search *s, size_t index, size_t rung, size_t size, double *scores, gf_auto_result *out) {
    arena *a = s->a; size_t f, i, mark = a->low, used = 0; double latency = 0, begin = 0, seconds = 0; double *oof = s->oof+index*s->d->rows*s->outputs; gf_status status;
    for (f = 0; f < s->c.folds; ++f) {
        gf_auto_member m; size_t train, test; double *scratch;
        if (stopped(s)) return GF_CANCELLED;
        fold_rows(s, f, size, &train, &test); if (train < 2 || !test) return GF_INVALID_ARGUMENT;
        if (s->c.clock) begin = s->c.clock(s->c.user);
        TRY(fit_member(s, s->use[index], s->weighted[index], s->train, train, seed_for(s, rung, index, f), &m));
        if (s->c.clock) seconds += s->c.clock(s->c.user)-begin;
        if (!f) measure(s, &m, a->low-mark, &out->measured);
        NEW(scratch, member_scratch(&m)); if (s->c.clock) begin = s->c.clock(s->c.user);
        for (i = 0; i < test; ++i) TRY(run_member(&m, s->d->features, s->d->classes, s->d->inputs+s->test[i]*s->d->features, oof+s->test[i]*s->outputs, scratch));
        if (s->c.clock) latency += (s->c.clock(s->c.user)-begin)/(double)test;
        scores[f] = score_rows(s, oof, s->test, test, s->c.score); used += test; a->low = mark;
    }
    summarize(scores, s->c.folds, &out->measured.mean, &out->measured.standard_deviation); out->measured.rows = s->d->times ? size : used; out->measured.available = 1;
    if (s->c.clock) { out->measured.latency_seconds = fmax(latency/(double)s->c.folds, 0); out->measured.training_seconds = fmax(seconds/(double)s->c.folds, 0); }
    return GF_OK;
}
static size_t tested_rows(const search *s, size_t *rows) {
    size_t i, n = 0; for (i = 0; i < s->d->rows; ++i) if (s->fold_of[i] != NONE) rows[n++] = i;
    return n;
}
/* A vote or stack of up to three learners from their out-of-fold predictions.
 * A stack is scored with a combination fitted on the other folds. */
static gf_status combine(search *s, const size_t *members, size_t count, const double *votes, gf_ensemble_method method, const size_t *rows, size_t n, size_t skip, gf_ensemble *e, double *meta, double *biases) {
    arena *a = s->a; size_t i, j, k = s->outputs, mark = a->low, m = 0, work, *classes; double *x, *y, *w, *scratch; gf_status status;
    memset(e, 0, sizeof *e); e->method = method; e->members = count; e->classes = s->d->classes;
    if (method == GF_ENSEMBLE_VOTING) { e->weights = votes; return GF_OK; }
    NEW(x, n*count*k); NEW(y, n); NEW(classes, n); NEW(w, n);
    for (i = 0; i < n; ++i) if (skip == NONE || s->fold_of[rows[i]] != skip) { for (j = 0; j < count; ++j) memcpy(x+(m*count+j)*k, s->oof+(members[j]*s->d->rows+rows[i])*k, k*sizeof(double)); y[m] = s->d->targets[rows[i]]; classes[m] = s->d->classes ? (size_t)y[m] : 0; w[m] = row_weight(s, rows[i], 0); ++m; }
    if (s->d->classes) { gf_logistic_config c = {0, 0, 0}; gf_logistic_report rep; TRY(gf_logistic_fit_workspace(count*k, k, &work)); NEW(scratch, work); TRY(gf_ensemble_stack_classification(e, x, classes, w, m, count, k, &c, meta, biases, &rep, scratch, work)); }
    else { TRY(gf_linear_fit_workspace(count, &work)); NEW(scratch, work); TRY(gf_ensemble_stack_regression(e, x, y, w, m, count, 1e-6, meta, biases, scratch, work)); }
    a->low = mark; return GF_OK;
}
static gf_status ensembles(search *s, gf_auto_fit_report *r, size_t full, size_t members[GF_AUTO_MAX_MEMBERS], size_t *member_count, double *votes, double *scores) {
    arena *a = s->a; size_t i, j, best[3], count = 0, n, k = s->outputs, mark = a->low, *rows, f; int method; double *joined, *meta, *biases; gf_status status;
    for (i = 0; i < 3; ++i) best[i] = NONE;
    for (i = 0; i < r->count; ++i) { const gf_auto_candidate *c = &r->results[i].measured; size_t *b = &best[r->results[i].learner]; if (!c->available || c->rows != full || isnan(c->mean)) continue; if (*b == NONE || (r->maximize ? c->mean > r->results[*b].measured.mean : c->mean < r->results[*b].measured.mean)) *b = i; }
    for (i = 0; i < 3; ++i) if (best[i] != NONE) { double mean = r->results[best[i]].measured.mean; for (j = count++; j && (r->maximize ? mean > r->results[members[j-1]].measured.mean : mean < r->results[members[j-1]].measured.mean); --j) members[j] = members[j-1]; members[j] = best[i]; }
    *member_count = count; if (count < 2 || s->c.without_ensembles) return GF_OK;
    for (i = 0, j = 1; i < count; ++i) j = j && r->results[members[i]].measured.mean > 0;
    for (i = 0; i < count; ++i) votes[i] = !j ? 1 : r->maximize ? r->results[members[i]].measured.mean : 1/r->results[members[i]].measured.mean;
    NEW(rows, s->d->rows); NEW(joined, count*k); NEW(meta, count*k*k); NEW(biases, k); n = tested_rows(s, rows);
    for (method = 0; method < (s->d->times ? 1 : 2); ++method) {
        gf_auto_result *out = &r->results[r->count]; double *oof = s->oof+r->count*s->d->rows*k; gf_ensemble e; size_t *fold_rows_; NEW(fold_rows_, n);
        memset(out, 0, sizeof *out); out->name = method ? "stacking" : "voting"; out->description = method ? "regression on the predictions of the best of every learner" : "weighted vote of the best of every learner"; out->learner = GF_AUTO_COMBINED; out->measured.rank = 100+(size_t)method;
        for (i = 0; i < count; ++i) { const gf_auto_candidate *c = &r->results[members[i]].measured; out->measured.model_bytes += c->model_bytes; out->measured.latency_seconds += c->latency_seconds; out->measured.training_seconds += c->training_seconds; }
        for (f = 0; f < s->c.folds; ++f) {
            size_t m = 0; status = combine(s, members, count, votes, (gf_ensemble_method)method, rows, n, f, &e, meta, biases); if (status != GF_OK) break;
            for (i = 0; i < n; ++i) if (s->fold_of[rows[i]] == f) { for (j = 0; j < count; ++j) memcpy(joined+j*k, s->oof+(members[j]*s->d->rows+rows[i])*k, k*sizeof(double)); status = gf_ensemble_combine(&e, joined, count*k, oof+rows[i]*k, k, NULL); if (status != GF_OK) break; fold_rows_[m++] = rows[i]; }
            if (status != GF_OK) break;
            scores[f] = score_rows(s, oof, fold_rows_, m, s->c.score);
        }
        if (status == GF_BUFFER_TOO_SMALL) return status;
        if (status == GF_OK) { summarize(scores, s->c.folds, &out->measured.mean, &out->measured.standard_deviation); out->measured.rows = full; out->measured.available = 1; } else out->failed = 1;
        ++r->count;
    }
    a->low = mark; return GF_OK;
}
static gf_status fit_calibration(search *s, const double *oof, const size_t *rows, size_t n, size_t skip, gf_calibration_kind kind, gf_calibration *out) {
    arena *a = s->a; size_t i, m = 0, k = s->outputs, cal = k == 2 ? 1 : k, *targets, *offsets, *blocks; double *x, *slope, *intercept, *sx, *sy, *work; unsigned char *flags; gf_calibration_item *items; gf_status status;
    NEW(slope, cal); NEW(intercept, cal); NEW(offsets, cal+1); NEW(sx, cal*n); NEW(sy, cal*n); NEW(x, n*k); NEW(targets, n); NEW(work, n); NEW(flags, n); NEW(items, n); NEW(blocks, n);
    for (i = 0; i < n; ++i) if (skip == NONE || s->fold_of[rows[i]] != skip) { if (skip != NONE && s->d->times && s->fold_of[rows[i]] > skip) continue; memcpy(x+m*k, oof+rows[i]*k, k*sizeof(double)); targets[m++] = (size_t)s->d->targets[rows[i]]; }
    if (!m) return GF_END;
    if (kind == GF_CALIBRATION_PLATT) TRY(gf_calibration_fit_platt(out, x, targets, m, k, slope, intercept, cal, work, flags, n)); else TRY(gf_calibration_fit_isotonic(out, x, targets, m, k, offsets, cal+1, sx, sy, cal*n, work, flags, items, blocks, n));
    return GF_OK;
}
/* Keeps a calibration that lowers the cross-fitted log loss by over 1 %. */
static gf_status calibrate(search *s, size_t winner, gf_auto_fit_report *r, gf_calibration *chosen, double **oof_out) {
    arena *a = s->a; size_t i, f, n, mark = a->low, k = s->outputs, *rows, *used, m = 0, label; const double *oof = s->oof+winner*s->d->rows*k; double *fitted[2], best; int kind, pick = -1; gf_status status;
    r->loss_before = r->loss_platt = r->loss_isotonic = NAN; *oof_out = (double *)oof; if (!s->d->classes || s->c.without_calibration) return GF_OK;
    TOP(fitted[0], s->d->rows*k); TOP(fitted[1], s->d->rows*k); NEW(rows, s->d->rows); NEW(used, s->d->rows); n = tested_rows(s, rows);
    for (i = 0; i < n; ++i) if (!s->d->times || s->fold_of[rows[i]]) used[m++] = rows[i];
    if (!m) { a->low = mark; return GF_OK; }
    r->loss_before = best = score_rows(s, oof, used, m, GF_AUTO_SCORE_LOG_LOSS); best *= .99;
    for (kind = 0; kind < 2; ++kind) {
        double loss;
        for (f = 0; f < s->c.folds; ++f) { size_t inner = a->low; gf_calibration c; status = fit_calibration(s, oof, rows, n, f, (gf_calibration_kind)kind, &c); if (status == GF_END) { a->low = inner; continue; } if (status != GF_OK) return status;
            for (i = 0; i < n; ++i) if (s->fold_of[rows[i]] == f) TRY(gf_calibration_apply(&c, oof+rows[i]*k, k, fitted[kind]+rows[i]*k, k, 0, 0, &label)); a->low = inner; }
        loss = score_rows(s, fitted[kind], used, m, GF_AUTO_SCORE_LOG_LOSS); if (kind) r->loss_isotonic = loss; else r->loss_platt = loss;
        if (loss < best) { best = loss; pick = kind; }
    }
    if (pick < 0) { a->low = mark; return GF_OK; }
    { gf_calibration c; double *slope, *intercept, *x, *y; size_t *offsets, cal = k == 2 ? 1 : k; TRY(fit_calibration(s, oof, rows, n, NONE, (gf_calibration_kind)pick, &c)); *chosen = c; /* move it to the high end */
      if (pick == GF_CALIBRATION_PLATT) { TOP(slope, cal); TOP(intercept, cal); memcpy(slope, c.slope, cal*sizeof(double)); memcpy(intercept, c.intercept, cal*sizeof(double)); chosen->slope = slope; chosen->intercept = intercept; }
      else { TOP(offsets, cal+1); TOP(x, c.step_count); TOP(y, c.step_count); memcpy(offsets, c.offsets, (cal+1)*sizeof *offsets); memcpy(x, c.x, c.step_count*sizeof(double)); memcpy(y, c.y, c.step_count*sizeof(double)); chosen->offsets = offsets; chosen->x = x; chosen->y = y; } }
    r->calibrated = 1; *oof_out = fitted[pick]; a->low = mark; return GF_OK;
}
static gf_status check(const gf_auto_data *d, const gf_auto_config *in, gf_auto_config *c) {
    size_t i, f; if (!d || !d->inputs || !d->targets || !d->features || d->rows < 10 || d->classes == 1) return GF_INVALID_ARGUMENT;
    if (d->rows > SIZE_MAX/sizeof(double)/d->features || d->classes > d->rows) return GF_OVERFLOW;
    memset(c, 0, sizeof *c); if (in) *c = *in;
    if (!c->folds) c->folds = 5;
    if (!c->seed) c->seed = 1;
    if (c->folds < 2 || c->folds+1 > d->rows || !(c->tolerance >= 0 && c->tolerance < 1) || c->score < GF_AUTO_SCORE_DEFAULT || c->score > GF_AUTO_SCORE_R2 || (c->score && (c->score <= GF_AUTO_SCORE_LOG_LOSS) != (d->classes > 0)) ||
        (c->threshold && d->classes != 2) || (d->times && !(d->gap >= 0))) return GF_INVALID_ARGUMENT;
    for (i = 0; i < d->rows; ++i) {
        double t = d->targets[i]; if (!isfinite(t) || (d->classes && (t < 0 || t >= (double)d->classes || t != floor(t))) || (d->weights && (!isfinite(d->weights[i]) || d->weights[i] < 0)) || (d->times && !isfinite(d->times[i]))) return GF_INVALID_ARGUMENT;
        for (f = 0; f < d->features; ++f) { double x = d->inputs[i*d->features+f]; if (isinf(x) || (d->categorical && d->categorical[f] && !isnan(x) && (x < 0 || x > 254 || x != floor(x)))) return GF_INVALID_ARGUMENT; }
    }
    return GF_OK;
}
gf_status gf_auto_fit_memory(const gf_auto_data *d, const gf_auto_config *config, size_t *bytes) {
    gf_auto_config c; size_t i, f, width = 0, k; double total, n; gf_status status;
    if (!bytes) return GF_INVALID_ARGUMENT;
    TRY(check(d, config, &c)); k = d->classes ? d->classes : 1; n = (double)d->rows;
    for (f = 0; f < d->features; ++f) { size_t top = 1; if (d->categorical && d->categorical[f]) { for (i = 0; i < d->rows; ++i) { double x = d->inputs[i*d->features+f]; if (x >= (double)top) top = (size_t)x+1; } } width += top+1; }
    { double w = (double)width, o = (double)k, boosted = o > 2 ? o : 1, leaves = n/20+34 < 256 ? n/20+34 : 256, small = leaves < 32 ? leaves : 32, big = d->rows >= 300 ? 800*leaves : 0, nodes, meta = 3*o, one;
      nodes = boosted*2*(big > 200*small ? big : 200*small)*(double)sizeof(gf_tree_node)+boosted*800*(double)sizeof(gf_tree)+(d->categorical ? boosted*200*small*32*4 : 0);
      one = nodes+8*(3*n*w+n*(4+2*o)+w*300+w*1300+(64+w)*o*40+w*w*4+70000)+w*o*8*30;               /* one member while it trains */
      total = nodes*2+one+8*(GF_AUTO_MAX_RESULTS*n*o+8*n+4*o+2*n*o)+8*n*(8*o+12)+meta*meta*200+8*n*3*o; /* two finished members, search state, calibration and stacking */
      if (d->times || k > 2) total += 8*n*o*4; }
    total = total*1.05+65536; if (total > (double)(SIZE_MAX/2)) return GF_OVERFLOW;
    *bytes = rounded((size_t)total); return GF_OK;
}
gf_status gf_auto_fit(const gf_auto_data *d, const gf_auto_config *config, void *memory, size_t bytes, gf_auto_model *model, gf_auto_fit_report *report) {
    arena block, *a = &block; search s; gf_auto_config c; gf_auto_fit_report r; gf_auto_model m; gf_calibration calibration; gf_auto_candidate *cands; gf_auto_candidate_report *marks; gf_auto_choice choice; gf_auto_choice_config rule;
    size_t i, f, rung, sizes[RUNGS], rungs, *alive, *finished, *kept, *work, alive_count = 0, members[GF_AUTO_MAX_MEMBERS] = {0, 0, 0}, member_count = 0, full = 0, train, test, *counts; double *scores, *oof = NULL, *balance = NULL, votes[GF_AUTO_MAX_MEMBERS] = {1, 1, 1}; int native = 0, pass; gf_status status;
    if (!memory || !model || !report) return GF_INVALID_ARGUMENT;
    TRY(check(d, config, &c)); memset(&r, 0, sizeof r); memset(&s, 0, sizeof s); memset(&m, 0, sizeof m); memset(&calibration, 0, sizeof calibration);
    r.winner = r.best = NONE; r.folds = c.folds; r.loss_before = r.loss_platt = r.loss_isotonic = NAN; block.base = (unsigned char *)memory; block.low = 0; block.high = bytes/sizeof(unit)*sizeof(unit);
    s.d = d; s.a = a; s.outputs = d->classes ? d->classes : 1;
    TOP(s.oof, GF_AUTO_MAX_RESULTS*d->rows*s.outputs); TOP(s.order, d->rows); TOP(s.train, d->rows); TOP(s.test, d->rows); TOP(s.fold_of, d->rows); TOP(s.starts, s.outputs+1); TOP(scores, c.folds); TOP(counts, s.outputs); TOP(balance, s.outputs);
    TOP(cands, GF_AUTO_MAX_RESULTS); TOP(marks, GF_AUTO_MAX_RESULTS); TOP(alive, GF_AUTO_MAX_RESULTS); TOP(finished, GF_AUTO_MAX_RESULTS); TOP(kept, GF_AUTO_MAX_RESULTS); TOP(work, GF_AUTO_MAX_RESULTS);
    if (d->classes) { gf_auto_class_profile p; size_t *ids = s.train; for (i = 0; i < d->rows; ++i) ids[i] = (size_t)d->targets[i]; TRY(gf_auto_profile_classification(ids, d->rows, d->classes, counts, d->classes, &p)); r.imbalanced = p.imbalanced; for (i = 0; i < d->classes; ++i) balance[i] = (double)d->rows/((double)d->classes*(double)counts[i]); if (!c.score) c.score = p.imbalanced ? GF_AUTO_SCORE_BALANCED_ACCURACY : GF_AUTO_SCORE_ACCURACY; }
    else if (!c.score) { gf_auto_regression_profile p; double *values; size_t mark = a->low; NEW(values, d->rows); TRY(gf_auto_profile_regression(d->targets, d->rows, values, d->rows, &p)); c.score = p.has_outliers ? GF_AUTO_SCORE_MAE : GF_AUTO_SCORE_RMSE; a->low = mark; }
    s.c = c; s.balance = balance; r.score = c.score; r.maximize = c.score == GF_AUTO_SCORE_ACCURACY || c.score == GF_AUTO_SCORE_BALANCED_ACCURACY || c.score == GF_AUTO_SCORE_R2;
    if (d->times) { for (i = 0; i < d->rows; ++i) s.order[i] = i; sort_rows(d->times, s.order, d->rows); }
    else { /* rows by class, each class in random order */
        gf_random random; size_t *at = counts; gf_random_init(&random, c.seed); gf_random_permutation(&random, s.train, d->rows); s.groups = s.outputs; memset(s.starts, 0, (s.outputs+1)*sizeof *s.starts);
        for (i = 0; i < d->rows; ++i) ++s.starts[1+(d->classes ? (size_t)d->targets[i] : 0)];
        for (i = 0; i < s.groups; ++i) { s.starts[i+1] += s.starts[i]; at[i] = s.starts[i]; }
        for (i = 0; i < d->rows; ++i) { size_t row = s.train[i]; s.order[at[d->classes ? (size_t)d->targets[row] : 0]++] = row; }
    }
    for (i = 0; i < d->rows*d->features && !native; ++i) native = isnan(d->inputs[i]);
    if (d->categorical) for (f = 0; f < d->features; ++f) native = native || d->categorical[f];
    for (pass = 0; pass < (r.imbalanced ? 2 : 1); ++pass) for (i = 0; i < RECIPES; ++i) {
        const recipe *p = &recipes[i]; gf_auto_result *out = &r.results[r.count];
        if ((p->native && !native) || (p->learner == GF_AUTO_LINEAR && c.without_linear) || (p->learner == GF_AUTO_TREES && c.without_trees) || (p->learner == GF_AUTO_NETWORK && c.without_networks) || d->rows < p->least || r.count+2 >= GF_AUTO_MAX_RESULTS) continue;
        out->name = p->name; out->description = p->description; out->learner = p->learner; out->weighted = pass; out->measured.rank = p->rank; s.use[r.count] = p; s.weighted[r.count] = pass; alive[alive_count++] = r.count++;
    }
    if (!alive_count) return GF_INVALID_ARGUMENT;
    sizes[0] = d->rows; rungs = 1; for (i = d->rows/3; alive_count > 1 && i >= RUNG_ROWS && rungs < RUNGS; i /= 3) sizes[rungs++] = i;
    for (rung = 0; rung < rungs && !r.stopped; ++rung) {
        size_t size = sizes[rungs-1-rung], done = 0, left; ++r.rungs;
        for (i = 0; i < alive_count; ++i) {
            gf_auto_result *out = &r.results[alive[i]]; gf_auto_candidate before = out->measured; status = evaluate(&s, alive[i], rung, size, scores, out);
            if (status == GF_CANCELLED) { r.stopped = 1; out->measured = before; break; }
            if (status == GF_BUFFER_TOO_SMALL) return status;
            if (status != GF_OK) { a->low = 0; out->failed = 1; out->measured.available = 0; continue; }
            finished[done++] = alive[i]; if (out->measured.rows > full) full = out->measured.rows;
        }
        if (r.stopped || rung+1 == rungs || !done) break;
        for (i = 0; i < r.count; ++i) cands[i] = r.results[i].measured;
        TRY(gf_auto_prune(cands, r.count, finished, done, r.maximize, c.tolerance, kept, GF_AUTO_MAX_RESULTS, work, GF_AUTO_MAX_RESULTS, &left));
        for (i = 0; i < done; ++i) { size_t j; for (j = 0; j < left && kept[j] != finished[i]; ++j) {} if (j == left) { r.results[finished[i]].pruned = 1; r.results[finished[i]].measured.available = 0; } }
        memcpy(alive, kept, left*sizeof *alive); alive_count = left;
    }
    if (!full) { *report = r; return r.stopped ? GF_CANCELLED : GF_END; }
    for (i = 0; i < d->rows; ++i) s.fold_of[i] = NONE;
    { size_t size = full; /* the rung that was completed */
      for (i = 0; i < rungs; ++i) if (!d->times) { for (f = 0, size = 0; f < c.folds; ++f) { fold_rows(&s, f, sizes[i], &train, &test); size += test; } if (size == full) { size = sizes[i]; break; } }
      for (f = 0; f < c.folds; ++f) { fold_rows(&s, f, size, &train, &test); for (i = 0; i < test; ++i) s.fold_of[s.test[i]] = f; } }
    TRY(ensembles(&s, &r, full, members, &member_count, votes, scores));
    for (i = 0; i < r.count; ++i) cands[i] = r.results[i].measured;
    memset(&rule, 0, sizeof rule); rule.goal = c.goal; rule.tolerance = c.tolerance; rule.max_latency_seconds = c.max_latency_seconds; rule.max_model_bytes = c.max_model_bytes; rule.maximize = r.maximize;
    TRY(gf_auto_choose(cands, r.count, &rule, marks, GF_AUTO_MAX_RESULTS, &choice)); r.winner = choice.winner; r.best = choice.best; for (i = 0; i < r.count; ++i) { r.results[i].status = marks[i].status; r.results[i].pareto = marks[i].pareto; }
    if (r.winner == NONE) { *report = r; return GF_END; }
    TRY(calibrate(&s, r.winner, &r, &calibration, &oof));
    if (c.threshold) {
        size_t n, count = 0, mark = a->low, *rows; double *p; unsigned char *t; gf_calibration_item *items; NEW(rows, d->rows); NEW(p, d->rows); NEW(t, d->rows); NEW(items, d->rows); n = tested_rows(&s, rows);
        for (i = 0; i < n; ++i) if (!(r.calibrated && d->times && !s.fold_of[rows[i]])) { p[count] = oof[2*rows[i]+1]; t[count++] = d->targets[rows[i]] == 1; }
        status = gf_threshold_choose(p, t, count, c.threshold, &r.threshold, items); if (status == GF_OK) r.has_threshold = 1; else if (status != GF_INVALID_ARGUMENT) return status;
        a->low = mark;
    }
    /* the winner learns from all rows, whatever is left of the budget */
    s.c.should_stop = NULL;
    m.features = d->features; m.classes = d->classes; { size_t list[GF_AUTO_MAX_MEMBERS], n = 1, k = s.outputs, *rows; double *meta, *biases, *own; int combined = r.results[r.winner].learner == GF_AUTO_COMBINED;
      list[0] = r.winner; if (combined) { n = member_count; memcpy(list, members, sizeof list); }
      TOP(rows, d->rows);
      for (i = 0; i < n; ++i) { size_t j, need; for (j = 0; j < d->rows; ++j) rows[j] = d->times ? s.order[j] : j; TRY(fit_member(&s, s.use[list[i]], s.weighted[list[i]], rows, d->rows, seed_for(&s, RUNGS, list[i], 0), &m.members[i])); need = member_scratch(&m.members[i]); if (need > m.scratch_doubles) m.scratch_doubles = need; }
      m.member_count = n; m.scratch_doubles += n*k+k;
      if (combined) { size_t *tested; gf_ensemble_method method = r.results[r.winner].name[0] == 's' ? GF_ENSEMBLE_STACKING : GF_ENSEMBLE_VOTING; NEW(own, n); memcpy(own, votes, n*sizeof(double)); NEW(meta, n*k*k); NEW(biases, k); TOP(tested, d->rows); TRY(combine(&s, members, n, own, method, tested, tested_rows(&s, tested), NONE, &m.ensemble, meta, biases)); }
      if (r.calibrated) { size_t cal = k == 2 ? 1 : k, *offsets; double *x, *y; m.calibrated = 1; m.calibration = calibration;
        if (calibration.kind == GF_CALIBRATION_PLATT) { NEW(x, cal); NEW(y, cal); memcpy(x, calibration.slope, cal*sizeof(double)); memcpy(y, calibration.intercept, cal*sizeof(double)); m.calibration.slope = x; m.calibration.intercept = y; }
        else { NEW(offsets, cal+1); NEW(x, calibration.step_count); NEW(y, calibration.step_count); memmove(offsets, calibration.offsets, (cal+1)*sizeof *offsets); memmove(x, calibration.x, calibration.step_count*sizeof(double)); memmove(y, calibration.y, calibration.step_count*sizeof(double)); m.calibration.offsets = offsets; m.calibration.x = x; m.calibration.y = y; } }
    }
    m.has_threshold = r.has_threshold; m.threshold = r.threshold.value; m.bytes = a->low; *model = m; *report = r; return GF_OK;
}
gf_status gf_auto_predict(const gf_auto_model *m, const double *x, size_t n, double *scores, size_t count, size_t *label, double *scratch, size_t ns) {
    size_t i, k, best = 0; double *joined, *work; gf_status status;
    if (!m || !m->member_count || !x || !scores || !scratch || (m->classes && !label)) return GF_INVALID_ARGUMENT;
    k = m->classes ? m->classes : 1; if (n != m->features || count != k) return GF_DIMENSION_MISMATCH;
    if (ns < m->scratch_doubles) return GF_BUFFER_TOO_SMALL;
    for (i = 0; i < n; ++i) if (isinf(x[i])) return GF_INVALID_ARGUMENT;
    joined = scratch; work = scratch+m->member_count*k;
    for (i = 0; i < m->member_count; ++i) TRY(run_member(&m->members[i], n, m->classes, x, joined+i*k, work));
    if (m->member_count > 1) TRY(gf_ensemble_combine(&m->ensemble, joined, m->member_count*k, scores, k, NULL)); else memcpy(scores, joined, k*sizeof(double));
    if (!m->classes) return GF_OK;
    for (i = 1; i < k; ++i) if (scores[i] > scores[best]) best = i;
    if (m->calibrated) { memcpy(work, scores, k*sizeof(double)); TRY(gf_calibration_apply(&m->calibration, work, k, scores, k, 1, best, &best)); }
    if (m->has_threshold) best = scores[1] >= m->threshold;
    *label = best; return GF_OK;
}
