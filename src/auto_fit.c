/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/auto_fit.h"
#include "gofast/evaluation.h"
#include "gofast/loss.h"
#include "gofast/split.h"
#include "auto_internal.h"
#include "nn_internal.h"
#include <math.h>
#include <string.h>
#define NONE SIZE_MAX
#define RUNGS 4
#define RUNG_ROWS 500
#define SLOTS (GF_AUTO_MAX_RESULTS+2)
#define MAX_TRIALS 32

/* A candidate: settings, filled in, and when it competes. */
typedef struct { const char *name, *description; gf_auto_settings s; size_t least, rank; int lags; } recipe;
#define TREES_(n, d, r, sets) {.learner = GF_AUTO_TREES, .rounds = n, .depth = d, .learning_rate = r, .gaps_in_trees = sets, .categories_in_trees = sets}
#define NETWORK_(a, b) {.learner = GF_AUTO_NETWORK, .hidden = {a, b}, .learning_rate = .01, .epochs = 200, .batch_size = 32}
static const recipe recipes[] = {
    {.name = "linear", .description = "linear or logistic regression", .s = {.learner = GF_AUTO_LINEAR}},
    {.name = "trees-s", .description = "up to 50 trees of depth 3", .s = TREES_(50, 3, .1, 0), .rank = 1},
    {.name = "trees-m", .description = "up to 200 trees of depth 5", .s = TREES_(200, 5, .1, 0), .rank = 2},
    {.name = "trees-native", .description = "up to 200 trees of depth 5 that split missing values and sets of categories", .s = TREES_(200, 5, .1, 1), .rank = 2},
    {.name = "network-s", .description = "network with a hidden layer of 16", .s = NETWORK_(16, 0), .rank = 3},
    {.name = "network-l", .description = "network with hidden layers of 64 and 32", .s = NETWORK_(64, 32), .least = 1000, .rank = 4},
    {.name = "trees-l", .description = "up to 800 trees of depth 8", .s = TREES_(800, 8, .05, 0), .least = 300, .rank = 5},
    {.name = "linear-lags", .description = "linear regression with earlier values", .s = {.learner = GF_AUTO_LINEAR}, .rank = 1, .lags = 1},
    {.name = "trees-lags", .description = "up to 200 trees of depth 5 with earlier values", .s = TREES_(200, 5, .1, 0), .rank = 3, .lags = 1}};
#define RECIPES (sizeof recipes/sizeof *recipes)

typedef struct {
    const gf_auto_data *d; gf_auto_config c; size_t outputs; arena *a;
    size_t *order, *starts; size_t groups;       /* rows by class in random order, or by time */
    size_t *train, *test; double *oof;           /* results x rows x outputs */
    size_t *fold_of;                             /* fold that tests a row, or NONE */
    const double *balance; gf_score_item *items; /* for the area under the curve */
    int nested;                                  /* inside a task, which starts no others */
    int bounds; double *low, *high;              /* members learn an interval; it per row on the test parts */
    recipe own[GF_AUTO_MAX_CANDIDATES]; size_t member; /* of the final model, NONE before */
    const recipe *use[SLOTS]; int weighted[SLOTS]; recipe tuned; /* two more places for tuning */
} search;

static const struct { const char *name; int maximize; } scores_[] = {{NULL, 0}, {"accuracy", 1}, {"balanced-accuracy", 1}, {"macro-f1", 1}, {"macro-auc", 1}, {"log-loss", 0}, {"brier", 0}, {"rmse", 0}, {"mae", 0}, {"r2", 1}};
const char *gf_auto_score_name(gf_auto_score s) { return s > GF_AUTO_SCORE_DEFAULT && s <= GF_AUTO_SCORE_R2 ? scores_[s].name : NULL; }
int gf_auto_score_maximize(gf_auto_score s) { return gf_auto_score_name(s) && scores_[s].maximize; }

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
static int is_category(const gf_auto_data *d, size_t f) { return d->categorical && d->categorical[f]; }
/* Fills, encoding and scaling are learned from the training rows only. Columns
 * that trees take as they are have NaN as their fill, so that gaps remain. */
static gf_status fit_encoder(arena *a, const gf_auto_data *d, const size_t *rows, size_t n, const gf_auto_settings *s, size_t inputs, gf_auto_member *m) {
    double *fill, *mean, *factor, *values; size_t *codes, i, f, mark; unsigned char *indicator; int gaps = s->learner == GF_AUTO_TREES && s->gaps_in_trees, sets = s->learner == GF_AUTO_TREES && s->categories_in_trees;
    m->native = gaps && sets; m->inputs = m->width = inputs; if (m->native) return GF_OK;
    NEW(fill, inputs); NEW(mean, inputs); NEW(factor, inputs); NEW(codes, inputs); NEW(indicator, inputs);
    mark = a->low; NEW(values, n); m->width = 0;
    for (f = 0; f < inputs; ++f) {
        size_t count = 0, top = 0; double sum = 0, square = 0; int category = is_category(d, f);
        fill[f] = mean[f] = 0; factor[f] = 1; codes[f] = 0; indicator[f] = 0; if (category ? sets : gaps) { fill[f] = NAN; ++m->width; continue; }
        for (i = 0; i < n; ++i) { double x = d->inputs[rows[i]*d->features+f]; if (isnan(x)) continue; values[count++] = x; if (x >= (double)top) top = category ? (size_t)x+1 : 0; }
        if (category) { codes[f] = top ? top : 1; m->width += codes[f]; continue; }
        indicator[f] = count > 0 && count < n; m->width += 1+(size_t)indicator[f]; if (!count) continue;
        sort(values, count); fill[f] = count%2 ? values[count/2] : values[count/2-1]/2+values[count/2]/2;
        if (s->learner == GF_AUTO_NETWORK && s->scaling) { double spread = values[count-1]-values[0]; if (s->scaling == GF_AUTO_UNSCALED) continue; if (!isfinite(spread)) return GF_OVERFLOW; mean[f] = values[0]; if (spread > 0) factor[f] = 1/spread; continue; }
        for (i = 0; i < n; ++i) { double x = d->inputs[rows[i]*d->features+f], delta; if (isnan(x)) x = fill[f]; delta = x-sum; sum += delta/(double)(i+1); square += delta*(x-sum); }
        if (!isfinite(sum) || !isfinite(square)) return GF_OVERFLOW;
        mean[f] = sum; if (square > 0) factor[f] = 1/sqrt(square/(double)n);
    }
    a->low = mark; m->fill = fill; m->mean = mean; m->factor = factor; m->codes = codes; m->indicator = indicator; return GF_OK;
}
/* Which encoded columns hold codes of categories, and the constraints on
 * them; returns whether any does. */
static int describe_columns(const gf_auto_data *d, const gf_auto_member *m, unsigned char *sets, int8_t *monotone) {
    size_t f, c, at = 0; int any = 0;
    for (f = 0; f < m->inputs; ++f) { size_t width = m->native ? 1 : m->codes[f] ? m->codes[f] : 1+(size_t)m->indicator[f]; int set = is_category(d, f) && (m->native || !m->codes[f]); any |= set; for (c = 0; c < width; ++c) { sets[at+c] = (unsigned char)set; monotone[at+c] = (int8_t)(!c && d->monotone ? d->monotone[f] : 0); } at += width; }
    return any;
}
static void encode(const gf_auto_member *m, const double *x, double *out) {
    size_t f, c, features = m->inputs;
    if (m->native) { memcpy(out, x, features*sizeof(double)); return; }
    for (f = 0; f < features; ++f) {
        if (m->codes[f]) { for (c = 0; c < m->codes[f]; ++c) *out++ = x[f] == (double)c; continue; }
        *out++ = ((isnan(x[f]) ? m->fill[f] : x[f])-m->mean[f])*m->factor[f]; if (m->indicator[f]) *out++ = isnan(x[f]);
    }
}
gf_status gf_auto_member_encode(const gf_auto_member *m, const double *x, size_t n, double *out, size_t count) {
    if (!m || !x || !out) return GF_INVALID_ARGUMENT;
    if (n < m->inputs || count != m->width) return GF_DIMENSION_MISMATCH;
    encode(m, x, out); return GF_OK;
}
size_t gf_auto_member_scratch(const gf_auto_member *m) {
    size_t i, n = m->width; if (m->learner == GF_AUTO_NETWORK) for (i = 0; i < m->network.count; ++i) n += m->network.layers[i].outputs;
    if (m->learner == GF_AUTO_FOREST) n += m->forest->config.tree.task == GF_HOEFFDING_CLASSIFICATION ? m->forest->config.tree.classes : 1;
    return n;
}
/* The value, and with a learned interval the quantiles. */
static gf_status network_values(const gf_auto_member *m, double v[3], double *scratch) {
    size_t i, n = m->network.layers[m->network.count-1].outputs; gf_status status; TRY(gf_dense_predict(&m->network, scratch, m->width, v, n, scratch+m->width, gf_auto_member_scratch(m)-m->width));
    for (i = 0; i < n; ++i) { v[i] = v[i]*m->target_scale+m->target_mean; if (!isfinite(v[i])) return GF_OVERFLOW; }
    return GF_OK;
}
/* The encoded features are at the start of scratch. */
static gf_status run_encoded(const gf_auto_member *m, size_t classes, double *out, double *scratch) {
    size_t outputs = classes ? classes : 1; gf_status status;
    if (m->learner == GF_AUTO_LINEAR) return classes ? gf_logistic_probabilities(m->weights, m->biases, classes, m->width, scratch, m->width, out, classes) : gf_linear_predict(m->weights, m->width, m->biases[0], scratch, m->width, out);
    if (m->learner == GF_AUTO_TREES) return classes ? gf_gbdt_probabilities(&m->trees, scratch, m->width, out, classes) : gf_gbdt_scores(&m->trees, scratch, m->width, out, 1);
    if (m->learner == GF_AUTO_FOREST) return gf_hoeffding_forest_predict(m->forest, scratch, m->width, out, outputs, scratch+m->width, outputs);
    if (!classes) { double v[3]; TRY(network_values(m, v, scratch)); *out = *v; return GF_OK; }
    return gf_dense_predict(&m->network, scratch, m->width, out, outputs, scratch+m->width, gf_auto_member_scratch(m)-m->width);
}
static gf_status run_member(const gf_auto_member *m, size_t classes, const double *x, double *out, double *scratch) { encode(m, x, scratch); return run_encoded(m, classes, out, scratch); }
static gf_status member_interval(const gf_auto_member *m, const double *x, gf_prediction_interval *out, double *scratch) {
    double v[3]; gf_status status; encode(m, x, scratch);
    if (m->learner == GF_AUTO_NETWORK) TRY(network_values(m, v, scratch)); else { TRY(gf_gbdt_scores(&m->trees, scratch, m->width, v, 1)); TRY(gf_gbdt_scores(&m->low, scratch, m->width, v+1, 1)); TRY(gf_gbdt_scores(&m->high, scratch, m->width, v+2, 1)); }
    out->value = v[0]; out->low = fmin(v[1], v[2]); out->high = fmax(v[1], v[2]); return GF_OK;
}
static double row_weight(const search *s, size_t row, int weighted) {
    double w = s->d->weights ? s->d->weights[row] : 1; if (s->d->class_weights) w *= s->d->class_weights[(size_t)s->d->targets[row]];
    if (weighted) w *= s->balance[(size_t)s->d->targets[row]];
    return w > 0 ? w : 1e-300; /* zero would mean one to the learners */
}
/* The rows after the first *n validate; time order keeps the latest there. */
static gf_status hold_out(search *s, arena *a, const gf_auto_settings *r, size_t *rows, size_t n, uint64_t seed, size_t *train) {
    size_t mark = a->low, *part, *work, *classes = NULL, *counts = NULL, *copy, i, k = 0, at; int given = r->validation_ratio > 0; double ratio = given ? r->validation_ratio : .15; gf_status status;
    *train = n; if (r->without_early_stopping || n < (given ? 4 : 40)) return GF_OK;
    if (s->d->times) { size_t held = given ? (size_t)(ratio*(double)n+.5) : n*15/100; if (!held) held = 1; if (held > n-2) held = n-2; *train = n-held; return GF_OK; }
    NEW(part, n); NEW(work, n); NEW(copy, n);
    if (s->d->classes) {
        NEW(classes, n); NEW(counts, 2*s->d->classes); for (i = 0; i < n; ++i) classes[i] = (size_t)s->d->targets[rows[i]];
        TRY(gf_stratified_split(classes, n, s->d->classes, 1-ratio, seed, part, n, work, n, counts, 2*s->d->classes));
    } else TRY(gf_random_split(n, 1-ratio, seed, part, n, work, n));
    memcpy(copy, rows, n*sizeof *rows); for (i = 0; i < n; ++i) k += !part[i];
    *train = k; at = 0; for (i = 0; i < n; ++i) if (part[i]) rows[k++] = copy[i]; else rows[at++] = copy[i];
    a->low = mark; return GF_OK;
}
static int network_goes_on(void *user) { const search *s = (const search *)user; return s->c.should_stop ? s->c.should_stop(s->c.user) : 0; }
static int network_epoch(const gf_fit_report *r, void *user) {
    const search *s = (const search *)user; gf_auto_epoch e; if (s->member == NONE || !s->c.on_epoch) return 1;
    e.member = s->member; e.epoch = r->epochs_completed; e.training_loss = r->last_train_loss; e.validation_loss = r->has_validation ? r->last_validation_loss : NAN; s->c.on_epoch(&e, s->c.user); return 1;
}
static gf_status fit_network(search *s, const gf_auto_settings *r, double *x, double *y, double *w, size_t n, size_t held, uint64_t seed, gf_auto_member *m, arena *a) {
    size_t in = m->width, work, pred, train, *order; gf_optimizer o; double *first, *second, *scratch, *batch; gf_fit_config c; gf_fit_hooks h; gf_fit_report rep; gf_status status;
    TRY(gf_dense_requirements(&m->network, &pred, &train));
    TRY(gf_dense_initialize(&m->network, GF_INIT_AUTO, seed)); NEW(first, train-2*pred); NEW(second, train-2*pred); TRY(gf_optimizer_init(&o, GF_OPT_ADAM, train-2*pred, first, second));
    memset(&c, 0, sizeof c); c.epochs = held || r->epochs < 60 || r->without_early_stopping ? r->epochs : 60; c.batch_size = r->batch_size; c.patience = !held ? 0 : r->patience ? r->patience : 10; c.parallel = s->nested ? NULL : s->c.parallel; c.learning_rate = r->learning_rate; c.dropout = r->dropout; o.weight_decay = r->weight_decay; c.seed = seed+1;
    NEW(order, n); h.on_epoch = network_epoch; h.cancelled = network_goes_on; h.user = s;
    if (r->loss || s->bounds) {
        static const gf_regression_loss_kind kinds[2][3] = {{GF_LOSS_SQUARED, GF_LOSS_ABSOLUTE, GF_LOSS_HUBER}, {GF_LOSS_INTERVAL_SQUARED, GF_LOSS_INTERVAL_ABSOLUTE, GF_LOSS_INTERVAL_HUBER}};
        gf_regression_loss_config loss; double levels[2]; memset(&loss, 0, sizeof loss); loss.kind = kinds[s->bounds != 0][r->loss]; loss.delta = r->huber_delta; levels[0] = s->c.interval_low; levels[1] = s->c.interval_high; if (s->bounds) { loss.levels = levels; loss.level_count = 2; }
        TRY(gf_fit_workspace(&m->network, n, r->batch_size, 1, c.parallel, &work)); NEW(scratch, work);
        return gf_regression_fit(&m->network, &loss, x, y, w, n, 1, held ? x+n*in : NULL, held ? y+n : NULL, held ? w+n : NULL, held, &c, &o, &h, &rep, scratch, work, order, n);
    }
    TRY(gf_parallel_workers(c.parallel) > 1 ? gf_fit_workspace(&m->network, n, r->batch_size, s->outputs, c.parallel, &work) : gf_dense_fit_workspace(&m->network, n, r->batch_size, &work)); NEW(scratch, work); NEW(batch, r->batch_size);
    return gf_dense_fit_weighted(&m->network, x, y, w, n, n, held ? x+n*in : NULL, held ? y+n*s->outputs : NULL, held ? w+n : NULL, held, held, &c, &o, &h, &rep, scratch, work, order, n, batch, r->batch_size);
}
static gf_status fit_trees(search *s, const gf_auto_settings *r, double level, gf_gbdt *out, double *x, double *y, double *w, size_t n, size_t held, uint64_t seed, gf_auto_member *m, const unsigned char *categorical, const int8_t *monotone, gf_tree *trees, gf_tree_node *nodes, size_t node_count, int32_t *codes, size_t code_count, double *base, size_t least, arena *a) {
    gf_gbdt_train_config c; gf_gbdt_validation v; gf_gbdt_bin_map map; size_t nd, ni, nf, sample, *counts, *indices; double *edges, *scratch, *values; unsigned char *missing; gf_gbdt_train_frame *frames; gf_status status; memset(&c, 0, sizeof c);
    TRY(gf_gbdt_quantile_sample_capacity(n, &sample)); NEW(edges, m->width*255); NEW(counts, m->width); NEW(missing, m->width); NEW(values, sample);
    TRY(gf_gbdt_quantile_bins_fit(&map, x, n, m->width, 256, categorical, edges, m->width*255, counts, m->width, missing, m->width, values, sample));
    if (n <= SIZE_MAX/m->width) { uint8_t *bins; size_t cells; NEW(bins, n*m->width); TRY(gf_gbdt_bin_map_encode(&map, x, n, m->width, categorical, bins, n*m->width, &map)); TRY(gf_gbdt_histogram_workspace(n, m->width, r->depth, &cells)); NEW(c.histograms, cells); c.histogram_count = cells; }
    c.rounds = r->rounds; c.max_depth = r->depth; c.min_leaf = least; c.learning_rate = r->learning_rate; c.l2 = r->l2; c.subsample = r->subsample; c.column_sample = r->column_sample; c.seed = seed; c.bin_map = &map;
    c.parallel = s->nested ? NULL : s->c.parallel; if (level > 0 || r->loss) { c.loss = GF_GBDT_QUANTILE; c.quantile_alpha = level > 0 ? level : .5; }
    if (s->d->monotone) { c.monotone = monotone; c.monotone_count = m->width; }
    if (categorical) { c.categorical = categorical; c.categorical_count = m->width; c.category_storage = codes; c.category_capacity = code_count; }
    if (held) { memset(&v, 0, sizeof v); v.data = x+n*m->width; v.targets = y+n; v.weights = w+n; v.rows = held; v.patience = r->patience; NEW(v.scores, held*s->outputs); v.score_capacity = held*s->outputs; c.validation = &v; }
    TRY(categorical ? gf_gbdt_train_workspace_categorical(n, m->width, r->depth, s->d->classes, &nd, &ni, &nf) : gf_gbdt_train_workspace_ex(n, m->width, 256, r->depth, s->d->classes, &nd, &ni, &nf));
    NEW(scratch, nd); NEW(indices, ni); NEW(frames, nf);
    return gf_gbdt_train(out, x, y, w, n, m->width, s->d->classes, &c, base, trees, r->rounds*(s->d->classes > 2 ? s->d->classes : 1), nodes, node_count, scratch, nd, indices, ni, frames, nf);
}
/* Trains a recipe on the rows, which may be reordered. The model stays at the
 * low end of the arena, everything else is released. */
static gf_status fit_member(search *s, const recipe *recipe_, int weighted, size_t *rows, size_t n, uint64_t seed, gf_auto_member *m) {
    arena *a = s->a; const gf_auto_data *d = s->d; const gf_auto_settings *r = &recipe_->s; size_t i, j, train = n, mark, k = s->outputs; double *x, *y, *w, *average; unsigned char *sets; int8_t *monotone; int any; gf_status status;
    memset(m, 0, sizeof *m); m->learner = r->learner; m->target_scale = 1;
    if (r->learner != GF_AUTO_LINEAR) TRY(hold_out(s, a, r, rows, n, seed, &train));
    TRY(fit_encoder(a, d, rows, train, r, recipe_->lags || !d->base_features ? d->features : d->base_features, m)); NEW(average, m->width);
#define MATRICES(targets) do { NEW(sets, m->width); NEW(monotone, m->width); any = describe_columns(d, m, sets, monotone); NEW(x, n*m->width); NEW(y, n*(targets)); NEW(w, n); \
        for (i = 0; i < n; ++i) { encode(m, d->inputs+rows[i]*d->features, x+i*m->width); w[i] = row_weight(s, rows[i], weighted); } \
        for (j = 0; j < m->width; ++j) { size_t seen = 0; double mean = 0; for (i = 0; i < n; ++i) { double v = x[i*m->width+j]; if (!isnan(v)) mean += (v-mean)/(double)++seen; } average[j] = sets[j] || !seen ? NAN : mean; } m->average = average; } while (0)
    if (r->learner == GF_AUTO_LINEAR) {
        double *weights, *biases, *scratch; size_t work;
        NEW(weights, m->width*k); NEW(biases, k); mark = a->low; MATRICES(1);
        if (d->classes) {
            size_t *classes; gf_logistic_config c = {0, 0, 0}; gf_logistic_report rep; c.l2 = r->l2; NEW(classes, n); for (i = 0; i < n; ++i) classes[i] = (size_t)d->targets[rows[i]];
            TRY(gf_logistic_fit_workspace(m->width, k, &work)); NEW(scratch, work); TRY(gf_logistic_fit(x, classes, w, n, m->width, k, &c, weights, biases, &rep, scratch, work));
        } else {
            for (i = 0; i < n; ++i) y[i] = d->targets[rows[i]];
            TRY(gf_linear_fit_workspace(m->width, &work)); NEW(scratch, work); TRY(gf_linear_fit_weighted(x, n*m->width, y, n, w, n, n, m->width, r->l2 > 0 ? r->l2 : 1e-6, weights, biases, scratch, work));
        }
        m->weights = weights; m->biases = biases;
    } else if (r->learner == GF_AUTO_NETWORK) {
        static const gf_activation activations[] = {GF_TANH, GF_RELU, GF_SIGMOID}; size_t layers = 1, in = m->width; gf_dense_layer *l; double mean = 0, square = 0; while (layers <= GF_AUTO_MAX_LAYERS && r->hidden[layers-1]) ++layers;
        NEW(l, layers); memset(l, 0, layers*sizeof *l);
        for (i = 0; i < layers; ++i) { l[i].inputs = in; in = l[i].outputs = i+1 < layers ? r->hidden[i] : s->bounds ? 3 : k; l[i].activation = i+1 < layers ? activations[r->activation] : d->classes ? GF_SOFTMAX : GF_LINEAR; if (r->layer_norm && i+1 < layers) { NEW(l[i].gain, l[i].outputs); NEW(l[i].shift, l[i].outputs); } NEW(l[i].weights, l[i].inputs*l[i].outputs); NEW(l[i].biases, l[i].outputs); }
        m->network.layers = l; m->network.count = layers; mark = a->low; MATRICES(k);
        if (!d->classes) { /* networks learn the standardized target */
            for (i = 0; i < train; ++i) { double t = d->targets[rows[i]], delta = t-mean; mean += delta/(double)(i+1); square += delta*(t-mean); }
            if (!isfinite(square)) return GF_OVERFLOW;
            m->target_mean = mean; m->target_scale = square > 0 ? sqrt(square/(double)train) : 1;
        }
        for (i = 0; i < n; ++i) if (d->classes) for (j = 0; j < k; ++j) y[i*k+j] = (double)j == d->targets[rows[i]]; else y[i] = (d->targets[rows[i]]-m->target_mean)/m->target_scale;
        TRY(fit_network(s, r, x, y, w, train, n-train, seed, m, a));
    } else {
        size_t trees_wanted = r->rounds*(d->classes > 2 ? d->classes : 1), least = train >= 200 ? 20 : train/10 > 3 ? train/10 : 3, leaves = train/least+1, cap = (size_t)1 << r->depth, node_count, code_count = 0, part; const double levels[3] = {0, s->c.interval_low, s->c.interval_high}; gf_gbdt *out[3]; out[0] = &m->trees; out[1] = &m->low; out[2] = &m->high;
        if (r->min_leaf && r->min_leaf < train/3) { least = r->min_leaf; leaves = train/least+1; }
        if (leaves < cap) cap = leaves;
        node_count = trees_wanted*(2*cap-1); if (r->categories_in_trees && d->categorical) code_count = trees_wanted*(cap-1)*32+1;
        for (part = 0, mark = a->low; part < (s->bounds ? 3 : 1); ++part) { /* the values, then the quantiles */
            gf_tree *trees; gf_tree_node *nodes, *moved; int32_t *codes = NULL; double *base; size_t used = 0, codes_used = 0;
            a->low = mark; NEW(base, k); NEW(trees, trees_wanted); if (code_count) NEW(codes, code_count); NEW(nodes, node_count); MATRICES(1); for (i = 0; i < n; ++i) y[i] = d->targets[rows[i]];
            TRY(fit_trees(s, r, levels[part], out[part], x, y, w, train, n-train, seed, m, any ? sets : NULL, monotone, trees, nodes, node_count, codes, code_count, base, least, a));
            /* close the gap between used categories and nodes */
            for (i = 0; i < out[part]->tree_count; ++i) { used += trees[i].node_count; codes_used += trees[i].category_count; }
            moved = codes ? (gf_tree_node *)(void *)((unsigned char *)codes+rounded(codes_used*sizeof *codes)) : nodes;
            for (i = 0; i < out[part]->tree_count; ++i) trees[i].nodes = moved+(trees[i].nodes-nodes);
            memmove(moved, nodes, used*sizeof *nodes); mark = (size_t)((unsigned char *)moved-a->base)+rounded(used*sizeof *nodes);
        }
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
static void sift_items(gf_score_item *v, size_t root, size_t n) { while (root < n/2) { size_t child = 2*root+1; gf_score_item tmp; if (child+1 < n && v[child+1].score > v[child].score) ++child; if (v[root].score >= v[child].score) return; tmp = v[root]; v[root] = v[child]; v[child] = tmp; root = child; } }
static void sort_items(gf_score_item *v, size_t n) { size_t i; for (i = n/2; i > 0; --i) sift_items(v, i-1, n); for (i = n; i > 1; --i) { gf_score_item tmp = v[0]; v[0] = v[i-1]; v[i-1] = tmp; sift_items(v, 0, i-1); } }
/* rows are positions in targets and, times the classes, in predictions. */
double gf_auto_score_rows(const double *targets, size_t classes, const double *predictions, const size_t *rows, size_t n, gf_auto_score score, gf_score_item *items) {
    size_t i, c, k = classes ? classes : 1; double sum = 0, square = 0, mean = 0, spread = 0;
    if (!n) return NAN;
    if (!classes) {
        for (i = 0; i < n; ++i) { double t = targets[rows[i]], e = predictions[rows[i]]-t, delta = t-mean; sum += fabs(e); square += e*e; mean += delta/(double)(i+1); spread += delta*(t-mean); }
        if (score == GF_AUTO_SCORE_MAE) return sum/(double)n;
        if (score == GF_AUTO_SCORE_R2) return spread > 0 ? 1-square/spread : 0;
        return sqrt(square/(double)n);
    }
    if (score == GF_AUTO_SCORE_BALANCED_ACCURACY) { /* the mean of recall and specificity of every class */
        for (c = 0; c < k; ++c) { size_t all = 0, hits = 0, alarms = 0; for (i = 0; i < n; ++i) { const double *p = predictions+rows[i]*k; size_t j, best = 0; int is = targets[rows[i]] == (double)c; for (j = 1; j < k; ++j) if (p[j] > p[best]) best = j; all += (size_t)is; hits += is && best == c; alarms += !is && best == c; }
            sum += ((all ? (double)hits/(double)all : 0)+(all < n ? (double)(n-all-alarms)/(double)(n-all) : 0))/2; }
        return sum/(double)k;
    }
    if (score == GF_AUTO_SCORE_MACRO_F1 || score == GF_AUTO_SCORE_MACRO_AUC) { size_t used = 0;
        for (c = 0; c < k; ++c) {
            size_t all = 0, hits = 0, chosen = 0, j; double area = 0, rank = 0;
            for (i = 0; i < n; ++i) { const double *p = predictions+rows[i]*k; int is = targets[rows[i]] == (double)c; all += (size_t)is; if (score == GF_AUTO_SCORE_MACRO_AUC) { items[i].score = p[c]; items[i].positive = is; continue; } { size_t best = 0; for (j = 1; j < k; ++j) if (p[j] > p[best]) best = j; chosen += best == c; hits += best == c && is; } }
            if (score == GF_AUTO_SCORE_MACRO_F1) { sum += all+chosen ? 2*(double)hits/(double)(all+chosen) : 0; ++used; continue; }
            if (!all || all == n) continue;
            sort_items(items, n); for (i = 0; i < n; i = j) { size_t own = 0; for (j = i; j < n && items[j].score == items[i].score; ++j) own += items[j].positive != 0; rank += (double)own*((double)(i+j-1)/2+1); } /* ties share their rank */
            area = (rank-(double)all*((double)all+1)/2)/((double)all*(double)(n-all)); if (area > 0) { sum += area; ++used; } }
        return used ? sum/(double)used : 0; }
    for (i = 0; i < n; ++i) { const double *p = predictions+rows[i]*k; size_t j, best = 0, t = (size_t)targets[rows[i]]; if (score == GF_AUTO_SCORE_LOG_LOSS) { sum -= log(fmax(p[t], 1e-15)); continue; } if (score == GF_AUTO_SCORE_BRIER) { for (j = 0; j < k; ++j) { double e = p[j]-(j == t); sum += e*e; } continue; } for (j = 1; j < k; ++j) if (p[j] > p[best]) best = j; sum += best == t; }
    return sum/(double)n;
}
static double score_rows(const search *s, const double *predictions, const size_t *rows, size_t n, gf_auto_score score) { return gf_auto_score_rows(s->d->targets, s->d->classes, predictions, rows, n, score, s->items); }
static void summarize(const double *v, size_t n, double *mean, double *sd) {
    size_t i; double m = 0, q = 0; for (i = 0; i < n; ++i) m += v[i]/(double)n; for (i = 0; i < n; ++i) q += (v[i]-m)*(v[i]-m);
    *mean = m; *sd = n > 1 ? sqrt(q/(double)(n-1)) : 0;
}
static void measure(const search *s, const gf_auto_member *m, size_t bytes, gf_auto_candidate *c) {
    double operations = (double)m->inputs+(double)m->width; size_t i, j;
    if (m->learner == GF_AUTO_LINEAR) operations += (double)(m->width*s->outputs);
    else if (m->learner == GF_AUTO_NETWORK) for (i = 0; i < m->network.count; ++i) operations += (double)(m->network.layers[i].inputs*m->network.layers[i].outputs)+10*(double)m->network.layers[i].outputs;
    else if (m->learner == GF_AUTO_FOREST) operations += (double)m->forest->count*(40+(double)s->outputs*8*(double)m->forest->config.tree.split_features);
    else { const gf_gbdt *all[3]; size_t part; all[0] = &m->trees; all[1] = &m->low; all[2] = &m->high; for (part = 0; part < 3; ++part) for (i = 0; i < all[part]->tree_count; ++i) { double depth = 1; for (j = all[part]->trees[i].node_count; j > 1; j /= 2) depth += 1; operations += 4*depth; } }
    c->latency_seconds = operations*1e-9; c->model_bytes = bytes;
}
static void choose_threshold_inputs(const search *s, const size_t *rows, size_t n, double *p, unsigned char *t) { size_t i; for (i = 0; i < n; ++i) { p[i] = s->oof[2*rows[i]+1]; t[i] = s->d->targets[rows[i]] == 1; } }
/* The model with a forest: no search, one pass over the rows. */
static gf_status fit_forest(search *s, gf_auto_fit_report *r, gf_auto_model *model) {
    arena *a = s->a; const gf_auto_data *d = s->d; gf_auto_member *m = &model->members[0]; gf_hoeffding_forest_config c = *s->c.forest; gf_auto_result *out = &r->results[0];
    size_t i, j, n = d->rows, k = s->outputs, blocks = s->c.folds, first = n/(blocks+1), *rows; double *average, *x, *scores; gf_status status;
    TOP(rows, n); TOP(scores, blocks); for (i = 0; i < n; ++i) rows[i] = d->times ? s->order[i] : i;
    m->learner = GF_AUTO_FOREST; m->target_scale = 1; { gf_auto_settings plain; memset(&plain, 0, sizeof plain); TRY(fit_encoder(a, d, rows, n, &plain, d->features, m)); } NEW(average, m->width); TOP(x, m->width); memset(average, 0, m->width*sizeof *average);
    c.tree.task = d->classes ? GF_HOEFFDING_CLASSIFICATION : GF_HOEFFDING_REGRESSION; c.tree.features = m->width; c.tree.classes = d->classes; if (!c.tree.max_leaves) c.tree.max_leaves = 200;
    if (!c.seed) c.seed = s->c.seed;
    TRY(gf_auto_forest_new(a, &c, &m->forest));
    for (i = 0; i < n; ++i) {
        size_t row = rows[i]; double y = d->targets[row], *p = s->oof+row*k; encode(m, d->inputs+row*d->features, x); for (j = 0; j < m->width; ++j) average[j] += (x[j]-average[j])/(double)(i+1);
        if (d->weights && d->weights[row] <= 0) { TRY(gf_hoeffding_forest_predict(m->forest, x, m->width, p, k, scores, blocks)); continue; }
        TRY(gf_hoeffding_forest_learn(m->forest, x, m->width, d->classes ? (size_t)y : 0, y, d->weights ? d->weights[row] : 1, p, k, NULL));
    }
    m->average = average; for (i = 0; i < blocks; ++i) { size_t lo = (i+1)*n/(blocks+1), hi = (i+2)*n/(blocks+1); scores[i] = score_rows(s, s->oof, rows+lo, hi-lo, s->c.score); }
    out->name = "forest"; out->description = "adaptive random forest that goes on learning"; out->learner = GF_AUTO_FOREST; out->status = GF_AUTO_CHOSEN; out->pareto = 1; measure(s, m, a->low, &out->measured);
    summarize(scores, blocks, &out->measured.mean, &out->measured.standard_deviation); out->measured.rows = n-first; out->measured.available = 1; r->count = r->rungs = 1; r->winner = r->best = 0;
    if (s->c.threshold) {
        double *p; unsigned char *t; gf_calibration_item *items; TOP(p, n); TOP(t, n); TOP(items, n); choose_threshold_inputs(s, rows+first, n-first, p, t);
        status = gf_threshold_choose(p, t, n-first, s->c.threshold, &r->threshold, items); if (status == GF_OK) r->has_threshold = 1; else if (status != GF_INVALID_ARGUMENT) return status;
    }
    model->features = d->features; model->classes = d->classes; model->member_count = 1; model->scratch_doubles = gf_auto_member_scratch(m)+2*k; model->has_threshold = r->has_threshold; model->threshold = r->threshold.value; model->bytes = a->low; return GF_OK;
}
static uint64_t seed_for(const search *s, size_t rung, size_t candidate, size_t fold) {
    return s->c.seed ^ (uint64_t)(rung+2) << 48 ^ (uint64_t)(candidate+1) << 32 ^ (uint64_t)(fold+1)*UINT64_C(0x2545f4914f6cdd1d);
}
static int stopped(const search *s) { return s->c.should_stop && s->c.should_stop(s->c.user); }
typedef struct { search *s; size_t index, rung, size; double *scores, *oof; size_t *trained, *tested; gf_auto_candidate first; double seconds, latency; unsigned char *memory; size_t each; gf_status *states; } fold_job;
/* Trains and tests one fold in the arena of s. */
static gf_status run_fold(search *s, fold_job *j, size_t f) {
    arena *a = s->a; gf_auto_member m; size_t train, test, i, mark = a->low; double *scratch, begin = 0; gf_status status;
    if (stopped(s)) return GF_CANCELLED;
    fold_rows(s, f, j->size, &train, &test); if (train < 2 || !test) return GF_INVALID_ARGUMENT;
    if (s->c.clock) begin = s->c.clock(s->c.user);
    TRY(fit_member(s, s->use[j->index], s->weighted[j->index], s->train, train, seed_for(s, j->rung, j->index, f), &m));
    if (s->c.clock) j->seconds += s->c.clock(s->c.user)-begin;
    j->trained[f] = train; j->tested[f] = test; if (!f) measure(s, &m, a->low-mark, &j->first);
    NEW(scratch, gf_auto_member_scratch(&m)); if (s->c.clock) begin = s->c.clock(s->c.user);
    for (i = 0; i < test; ++i) {
        size_t row = s->test[i]; const double *x = s->d->inputs+row*s->d->features; gf_prediction_interval v; if (!s->bounds) { TRY(run_member(&m, s->d->classes, x, j->oof+row*s->outputs, scratch)); continue; }
        TRY(member_interval(&m, x, &v, scratch)); j->oof[row] = v.value; s->low[row] = v.low; s->high[row] = v.high;
    }
    if (s->c.clock) j->latency += (s->c.clock(s->c.user)-begin)/(double)test;
    j->scores[f] = score_rows(s, j->oof, s->test, test, s->c.score); a->low = mark; return GF_OK;
}
static void fold_task(void *context, size_t f, size_t worker) { /* with rows and memory of its own */
    fold_job *j = (fold_job *)context; search s = *j->s; arena block, *a = &block; size_t n = s.d->rows; if (gf_parallel_workers(s.c.parallel) > s.c.folds) worker = f; /* a place per fold, if that is less */
    a->base = j->memory+worker*j->each; a->low = 0; a->high = j->each; s.a = a; s.nested = 1;
    s.train = take(a, n, sizeof *s.train, 1); s.test = take(a, n, sizeof *s.test, 1); s.items = take(a, s.c.score == GF_AUTO_SCORE_MACRO_AUC ? n : 1, sizeof *s.items, 1);
    j->states[f] = s.train && s.test && s.items ? run_fold(&s, j, f) : GF_BUFFER_TOO_SMALL;
}
/* Cross-validates one candidate and keeps its out-of-fold predictions. */
static gf_status evaluate(search *s, size_t index, size_t rung, size_t size, double *scores, gf_auto_result *out) {
    arena *a = s->a; fold_job j; size_t f, k = s->c.folds, mark = a->low, high = a->high, workers = gf_auto_workers(&s->c), used = 0; double trained = 0; gf_status status = GF_OK;
    memset(&j, 0, sizeof j); j.s = s; j.index = index; j.rung = rung; j.size = size; j.scores = scores; j.oof = s->oof+index*s->d->rows*s->outputs; j.first = out->measured; TOP(j.trained, k); TOP(j.tested, k); TOP(j.states, k);
    if (stopped(s)) { a->high = high; return GF_CANCELLED; }
    if (workers > 1) {
        j.each = (a->high-a->low)/workers/sizeof(unit)*sizeof(unit); j.memory = a->base+a->low; gf_parallel_run(s->c.parallel, k, fold_task, &j);
        for (f = k; f > 0; --f) if (j.states[f-1] != GF_OK) status = j.states[f-1];
        if (status == GF_BUFFER_TOO_SMALL) workers = 1; /* one after the other needs less */
    }
    if (workers < 2) for (status = GF_OK, f = 0; f < k && status == GF_OK; ++f) status = run_fold(s, &j, f);
    if (status != GF_OK) { a->low = mark; a->high = high; return status; }
    for (f = 0; f < k; ++f) { used += j.tested[f]; trained += (double)j.trained[f]; }
    out->measured.latency_seconds = j.first.latency_seconds; out->measured.model_bytes = j.first.model_bytes;
    summarize(scores, k, &out->measured.mean, &out->measured.standard_deviation); out->measured.rows = s->d->times ? size : used; out->measured.available = 1;
    if (s->c.clock) { out->measured.latency_seconds = fmax(j.latency/(double)k, 0); out->measured.training_seconds = fmax(j.seconds/trained*(double)s->d->rows, 0); } /* in proportion to the rows */
    a->high = high; return GF_OK;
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
    arena *a = s->a; size_t i, j, best[3], count = 0, n, given = s->c.ensemble ? s->c.candidate_count : 0, k = s->outputs, mark = a->low, *rows, f; int method; double *joined, *meta, *biases; gf_status status = GF_OK;
    for (i = 0; i < 3; ++i) best[i] = NONE;
    for (i = 0; i < r->count; ++i) { const gf_auto_candidate *c = &r->results[i].measured; size_t *b = &best[r->results[i].learner]; if (!c->available || c->rows != full || isnan(c->mean)) continue; if (*b == NONE || (r->maximize ? c->mean > r->results[*b].measured.mean : c->mean < r->results[*b].measured.mean)) *b = i; }
    for (i = 0; i < given; ++i) { members[i] = i; if (!r->results[i].measured.available) return GF_OK; } /* one of them failed */
    for (i = 0; i < 3 && !given; ++i) if (best[i] != NONE) { double mean = r->results[best[i]].measured.mean; for (j = count++; j && (r->maximize ? mean > r->results[members[j-1]].measured.mean : mean < r->results[members[j-1]].measured.mean); --j) members[j] = members[j-1]; members[j] = best[i]; }
    if (given) count = given;
    *member_count = count; if (count < 2 || (s->c.without_ensembles && !given)) return GF_OK;
    for (i = 0, j = 1; i < count; ++i) j = j && r->results[members[i]].measured.mean > 0;
    for (i = 0; i < count; ++i) votes[i] = !j ? 1 : r->maximize ? r->results[members[i]].measured.mean : 1/r->results[members[i]].measured.mean;
    if (given) { for (i = 0, j = 0; i < count; ++i) j = j || s->own[i].s.vote > 0; for (i = 0; i < count; ++i) votes[i] = j ? s->own[i].s.vote : 1; }
    NEW(rows, s->d->rows); NEW(joined, count*k); NEW(meta, count*k*k); NEW(biases, k); n = tested_rows(s, rows);
    for (method = given ? (int)s->c.ensemble-1 : 0; method < (given ? (int)s->c.ensemble : s->d->times ? 1 : 2); ++method) {
        gf_auto_result *out = &r->results[r->count]; double *oof = s->oof+r->count*s->d->rows*k; gf_ensemble e; size_t *fold_rows_; NEW(fold_rows_, n);
        memset(out, 0, sizeof *out); out->name = method ? "stacking" : "voting"; out->description = method ? given ? "regression on the predictions of the candidates given" : "regression on the predictions of the best of every learner" : given ? "weighted vote of the candidates given" : "weighted vote of the best of every learner"; out->learner = GF_AUTO_COMBINED; out->measured.rank = 100+(size_t)method;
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
    r->loss_before = best = score_rows(s, oof, used, m, GF_AUTO_SCORE_LOG_LOSS); best *= .99; if (s->c.calibration) best = INFINITY;
    for (kind = 0; kind < 2; ++kind) {
        double loss; if (s->c.calibration && kind != (int)s->c.calibration-1) continue;
        for (f = 0; f < s->c.folds; ++f) { size_t inner = a->low; gf_calibration c; status = fit_calibration(s, oof, rows, n, f, (gf_calibration_kind)kind, &c); if (status == GF_END) { a->low = inner; continue; } if (status != GF_OK) return status;
            for (i = 0; i < n; ++i) if (s->fold_of[rows[i]] == f) TRY(gf_calibration_apply(&c, oof+rows[i]*k, k, fitted[kind]+rows[i]*k, k, 0, 0, &label));
            a->low = inner; }
        loss = score_rows(s, fitted[kind], used, m, GF_AUTO_SCORE_LOG_LOSS); if (kind) r->loss_isotonic = loss; else r->loss_platt = loss;
        if (loss < best) { best = loss; pick = kind; }
    }
    if (pick < 0) { a->low = mark; return GF_OK; }
    { gf_calibration c; double *slope, *intercept, *x, *y; size_t *offsets, cal = k == 2 ? 1 : k; TRY(fit_calibration(s, oof, rows, n, NONE, (gf_calibration_kind)pick, &c)); *chosen = c; /* move it to the high end */
      if (pick == GF_CALIBRATION_PLATT) { TOP(slope, cal); TOP(intercept, cal); memcpy(slope, c.slope, cal*sizeof(double)); memcpy(intercept, c.intercept, cal*sizeof(double)); chosen->slope = slope; chosen->intercept = intercept; }
      else { TOP(offsets, cal+1); TOP(x, c.step_count); TOP(y, c.step_count); memcpy(offsets, c.offsets, (cal+1)*sizeof *offsets); memcpy(x, c.x, c.step_count*sizeof(double)); memcpy(y, c.y, c.step_count*sizeof(double)); chosen->offsets = offsets; chosen->x = x; chosen->y = y; } }
    r->calibrated = 1; *oof_out = fitted[pick]; a->low = mark; return GF_OK;
}
static size_t leaf_limit(size_t rows) { return rows/20+34 < 256 ? rows/20+34 : 256; }
#define PICK(list) (list)[gf_random_below(&g, (uint32_t)(sizeof (list)/sizeof *(list)))]
/* Settings around a recipe, the same number for every seed. */
static size_t settings(const recipe *base, size_t rows, uint64_t seed, recipe *out, size_t count) {
    static const double rates[] = {.03, .06, .1, .2}, l2[] = {.1, 1, 10}, samples[] = {.7, .85, 1}, steps[] = {.003, .01, .03}, drops[] = {0, .1, .2}, decays[] = {0, 1e-4, 1e-3}, scales[] = {.5, 1, 2}, penalties[] = {1e-3, .01, .1, 1, 10}; static const size_t leaves[] = {10, 20, 40};
    size_t n = 0, tries, i, limit = rows >= 300 ? 800*leaf_limit(rows) : 200*(leaf_limit(rows) < 32 ? leaf_limit(rows) : 32); gf_random g; gf_random_init(&g, seed);
    if (base->s.learner == GF_AUTO_LINEAR) { for (; n < count && n < 5; ++n) { out[n] = *base; out[n].s.l2 = penalties[n]; } return n; }
    for (tries = 0; tries < 50*count && n < count; ++tries) {
        recipe r = *base;
        if (r.s.learner == GF_AUTO_TREES) {
            double rounds; r.s.depth = (r.s.depth > 1 ? r.s.depth-1 : 1)+(size_t)gf_random_below(&g, 3); r.s.learning_rate = PICK(rates); r.s.min_leaf = PICK(leaves); r.s.l2 = PICK(l2); r.s.subsample = PICK(samples);
            rounds = floor((double)base->s.rounds*.1/r.s.learning_rate+.5); if (rounds > (double)base->s.rounds && base->s.rounds < 800) r.s.rounds = rounds < 800 ? (size_t)rounds : 800;
            { size_t cap = (size_t)1 << r.s.depth, most = rows/r.s.min_leaf+1; if (r.s.rounds*(most < cap ? most : cap) > limit) continue; }
        } else { double scale = PICK(scales); r.s.learning_rate = PICK(steps); r.s.dropout = PICK(drops); r.s.weight_decay = PICK(decays); for (i = 0; i < GF_AUTO_MAX_LAYERS; ++i) if (r.s.hidden[i]) r.s.hidden[i] = (size_t)((double)r.s.hidden[i]*scale); }
        for (i = 0; i < n; ++i) if (out[i].s.depth == r.s.depth && out[i].s.learning_rate == r.s.learning_rate && out[i].s.min_leaf == r.s.min_leaf && out[i].s.l2 == r.s.l2 && out[i].s.subsample == r.s.subsample && out[i].s.dropout == r.s.dropout && out[i].s.weight_decay == r.s.weight_decay && out[i].s.hidden[0] == r.s.hidden[0]) break;
        if (i == n) out[n++] = r;
    }
    return n;
}
static int better(const gf_auto_fit_report *r, double a, double b) { return r->maximize ? a > b : a < b; }
/* Successive halving over settings around the winner, on its folds. */
static gf_status tune(search *s, gf_auto_fit_report *r, size_t size, double *scores) {
    recipe trial[MAX_TRIALS]; double means[MAX_TRIALS]; size_t alive[MAX_TRIALS], count, left, i, j, rung, sizes[3], rungs = 1, w = r->winner, slot = GF_AUTO_MAX_RESULTS, kept = slot+1, best = NONE; gf_auto_result one, top; gf_auto_tuning *t = &r->tuning; gf_auto_candidate *won = &r->results[w].measured; gf_status status;
    if (r->results[w].learner == GF_AUTO_COMBINED || s->c.without_tuning || s->c.compare_only) return GF_OK;
    memset(&top, 0, sizeof top); left = count = settings(s->use[w], s->d->rows, seed_for(s, 15, w, 0), trial, s->c.trials); t->before = t->after = *won; for (i = 0; i < count; ++i) alive[i] = i;
    sizes[0] = size; for (i = size/3; count > 1 && i >= RUNG_ROWS && rungs < 3; i /= 3) sizes[rungs++] = i;
    for (rung = 0; rung < rungs && left; ++rung) {
        size_t done = 0; int last = rung+1 == rungs;
        for (i = 0; i < left; ++i) {
            memset(&one, 0, sizeof one); s->use[slot] = &trial[alive[i]]; s->weighted[slot] = s->weighted[w];
            status = evaluate(s, slot, 16+rung, sizes[rungs-1-rung], scores, &one); if (status == GF_CANCELLED) { r->stopped = 1; return GF_OK; }
            if (status != GF_OK) { s->a->low = 0; continue; }
            if (last && (best == NONE || better(r, one.measured.mean, top.measured.mean))) { size_t tmp = slot; best = alive[i]; top = one; slot = kept; kept = tmp; }
            for (j = done++; j && better(r, one.measured.mean, means[j-1]); --j) { means[j] = means[j-1]; alive[j] = alive[j-1]; }
            means[j] = one.measured.mean; alive[j] = alive[i];
        }
        left = last ? done : done < 2 ? done : (done+2)/3;
    }
    if (best == NONE) return GF_OK;
    { const gf_auto_settings *p = &trial[best].s; t->trials = count; t->after = top.measured; t->l2 = p->l2; t->learning_rate = p->learning_rate; t->rounds = p->rounds; t->depth = p->depth; t->min_leaf = p->min_leaf; t->subsample = p->subsample; t->dropout = p->dropout; t->weight_decay = p->weight_decay; memcpy(t->hidden, p->hidden, sizeof t->hidden); }
    if (!better(r, top.measured.mean, won->mean) || fabs(top.measured.mean-won->mean) <= top.measured.standard_deviation || (s->c.max_model_bytes && top.measured.model_bytes > s->c.max_model_bytes) || (s->c.max_latency_seconds > 0 && top.measured.latency_seconds > s->c.max_latency_seconds) || (s->c.max_training_seconds > 0 && top.measured.training_seconds > s->c.max_training_seconds) || (s->c.goal == GF_AUTO_SIZE && top.measured.model_bytes > won->model_bytes) || (s->c.goal == GF_AUTO_SPEED && top.measured.latency_seconds > 1.1*won->latency_seconds)) return GF_OK;
    t->accepted = 1; s->tuned = trial[best]; s->use[w] = &s->tuned; top.measured.rank = won->rank; *won = top.measured; memcpy(s->oof+w*s->d->rows*s->outputs, s->oof+kept*s->d->rows*s->outputs, s->d->rows*s->outputs*sizeof(double)); return GF_OK;
}
static double quantile(const double *v, size_t n, double q) { double at = q*(double)(n-1); size_t i = (size_t)at; return i+1 < n ? v[i]+(at-(double)i)*(v[i+1]-v[i]) : v[n-1]; }
/* Quantiles of the out-of-fold errors, checked fold by fold with the others. */
static gf_status intervals(search *s, size_t winner, gf_auto_fit_report *r, gf_auto_model *m) {
    arena *a = s->a; size_t mark = a->low, *rows, n, i, f, used = 0, inside = 0; double *errors; const double *oof = s->oof+winner*s->d->rows, wanted = s->c.interval_high-s->c.interval_low; double width = 0;
    if (s->d->classes || s->c.without_intervals) return GF_OK;
    NEW(rows, s->d->rows); NEW(errors, s->d->rows); n = tested_rows(s, rows);
    for (f = 0; f <= s->c.folds; ++f) { /* the last pass takes all errors */
        size_t k = 0; double low, high;
        for (i = 0; i < n; ++i) if (f == s->c.folds || (s->d->times ? s->fold_of[rows[i]] < f : s->fold_of[rows[i]] != f)) errors[k++] = s->d->targets[rows[i]]-oof[rows[i]];
        if (k < 10) continue;
        sort(errors, k); low = quantile(errors, k, s->c.interval_low); high = quantile(errors, k, s->c.interval_high);
        if (f == s->c.folds) { m->interval_low = low; m->interval_high = high; break; }
        for (i = 0; i < n; ++i) if (s->fold_of[rows[i]] == f) { double e = s->d->targets[rows[i]]-oof[rows[i]]; ++used; inside += e >= low && e <= high; width += high-low; }
    }
    if (used) { r->interval_coverage = (double)inside/(double)used; r->interval_width = width/(double)used; r->has_interval = m->has_interval = fabs(r->interval_coverage-wanted) <= .1; }
    a->low = mark; return GF_OK;
}
/* The winner once more with an interval of its own on the same folds. */
static gf_status learn_interval(search *s, gf_auto_fit_report *r, size_t size, double *scores) {
    arena *a = s->a; size_t w = r->winner, slot = GF_AUTO_MAX_RESULTS, high = a->high, *rows, n, i, inside = 0; double width = 0, held; gf_auto_result one; gf_auto_candidate *won = &r->results[w].measured; const gf_auto_config *c = &s->c; gf_status status;
    if (s->d->classes || c->without_intervals || c->interval != GF_AUTO_INTERVAL_LEARNED || (r->results[w].learner != GF_AUTO_TREES && r->results[w].learner != GF_AUTO_NETWORK)) return GF_OK;
    memset(&one, 0, sizeof one); s->use[slot] = s->use[w]; s->weighted[slot] = s->weighted[w]; TOP(s->low, s->d->rows); TOP(s->high, s->d->rows); TOP(rows, s->d->rows);
    s->bounds = 1; status = evaluate(s, slot, 24, size, scores, &one); s->bounds = 0; if (status == GF_CANCELLED) r->stopped = 1;
    if (status == GF_BUFFER_TOO_SMALL) return status;
    if (status != GF_OK) { a->low = 0; a->high = high; return GF_OK; }
    n = tested_rows(s, rows); for (i = 0; i < n; ++i) { double y = s->d->targets[rows[i]], lo = s->low[rows[i]], hi = s->high[rows[i]]; inside += y >= lo && y <= hi; width += hi-lo; }
    a->high = high; held = (double)inside/(double)n; r->learned_coverage = held; r->learned_width = width/(double)n;
    if (fabs(held-(c->interval_high-c->interval_low)) > .1 || (c->max_model_bytes && one.measured.model_bytes > c->max_model_bytes) || (c->max_latency_seconds > 0 && one.measured.latency_seconds > c->max_latency_seconds) || (c->max_training_seconds > 0 && one.measured.training_seconds > c->max_training_seconds) ||
        (r->results[w].learner == GF_AUTO_NETWORK && !better(r, one.measured.mean, won->mean) && fabs(one.measured.mean-won->mean) > won->standard_deviation)) return GF_OK;
    won->model_bytes = one.measured.model_bytes; won->latency_seconds = one.measured.latency_seconds; if (c->clock) won->training_seconds = one.measured.training_seconds;
    r->interval_coverage = held; r->interval_width = r->learned_width; r->has_interval = r->interval_learned = 1; return GF_OK;
}
static int share(double v) { return v >= 0 && v <= 1; }
static int valid_settings(const gf_auto_settings *s, const gf_auto_data *d) {
    size_t i, last = 0; if (s->learner > GF_AUTO_NETWORK || s->loss > GF_AUTO_LOSS_HUBER || s->activation > GF_AUTO_SIGMOID || s->scaling > GF_AUTO_UNSCALED || !(s->validation_ratio >= 0 && s->validation_ratio < 1) || s->patience > 1000000 || (s->loss && (d->classes || s->learner == GF_AUTO_LINEAR || (s->loss == GF_AUTO_LOSS_HUBER && s->learner == GF_AUTO_TREES))) || (s->balanced && !d->classes) || (d->monotone && s->learner != GF_AUTO_TREES)) return 0;
    if (!(s->learning_rate >= 0 && isfinite(s->learning_rate)) || !(s->l2 >= 0 && isfinite(s->l2)) || !share(s->subsample) || !share(s->column_sample) || !(s->dropout >= 0 && s->dropout < 1) || !(s->weight_decay >= 0 && isfinite(s->weight_decay)) || !(s->huber_delta >= 0 && isfinite(s->huber_delta)) || !(s->vote >= 0 && isfinite(s->vote))) return 0;
    for (i = 0; i < GF_AUTO_MAX_LAYERS; ++i) { if (s->hidden[i] > 65536 || (s->hidden[i] && last < i)) return 0; if (s->hidden[i]) last = i+1; }
    return s->rounds <= 1000000 && s->depth <= 24 && s->epochs <= 1000000 && s->batch_size <= d->rows;
}
/* Settings of the caller with the defaults filled in. */
static recipe own_recipe(const gf_auto_settings *s, size_t rank) {
    static const char *const names[] = {"linear", "trees", "network"}; recipe r; memset(&r, 0, sizeof r); r.s = *s; r.name = s->name ? s->name : names[s->learner]; r.description = "settings of the caller"; r.rank = rank; r.lags = 1;
    if (!r.s.rounds) r.s.rounds = 200;
    if (!r.s.depth) r.s.depth = 5;
    if (!(r.s.learning_rate > 0)) r.s.learning_rate = s->learner == GF_AUTO_TREES ? .1 : .01;
    if (!r.s.hidden[0]) r.s.hidden[0] = 32;
    if (!r.s.epochs) r.s.epochs = 200;
    if (!r.s.batch_size) r.s.batch_size = 32;
    return r;
}
static gf_status check(const gf_auto_data *d, const gf_auto_config *in, gf_auto_config *c) {
    size_t i, f; if (!d || !d->inputs || !d->targets || !d->features || d->rows < 10 || d->classes == 1) return GF_INVALID_ARGUMENT;
    if (d->rows > SIZE_MAX/sizeof(double)/d->features || d->classes > d->rows) return GF_OVERFLOW;
    memset(c, 0, sizeof *c); if (in) *c = *in;
    if (!c->folds) c->folds = 5;
    if (!c->seed) c->seed = 1;
    if (!c->trials) c->trials = 12;
    if (c->interval_low == 0 && c->interval_high == 0) { c->interval_low = .1; c->interval_high = .9; }
    if (c->trials > MAX_TRIALS || !(c->interval_low > 0 && c->interval_low < c->interval_high && c->interval_high < 1) || d->base_features >= d->features || c->goal < GF_AUTO_BALANCED || c->goal > GF_AUTO_SIZE) return GF_INVALID_ARGUMENT;
    if (c->folds < 2 || c->folds+1 > d->rows || !(c->tolerance >= 0 && c->tolerance < 1) || c->score < GF_AUTO_SCORE_DEFAULT || c->score > GF_AUTO_SCORE_R2 || (c->score && (c->score < GF_AUTO_SCORE_RMSE) != (d->classes > 0)) ||
        (c->threshold && d->classes != 2) || (d->times && !(d->gap >= 0))) return GF_INVALID_ARGUMENT;
    if (c->calibration > GF_AUTO_CALIBRATION_ISOTONIC || c->ensemble > GF_AUTO_ENSEMBLE_STACKING || c->interval > GF_AUTO_INTERVAL_LEARNED || c->candidate_count > GF_AUTO_MAX_CANDIDATES || (c->candidate_count && !c->candidates) || !(c->max_training_seconds >= 0) ||
        (c->ensemble && (c->candidate_count < 2 || c->candidate_count > GF_AUTO_MAX_MEMBERS || (c->ensemble == GF_AUTO_ENSEMBLE_STACKING && (d->times || d->monotone)))) || (c->forest && (c->candidate_count || c->ensemble || d->monotone)) || (d->class_weights && !d->classes) || (d->monotone && d->classes > 2)) return GF_INVALID_ARGUMENT; /* a stack would learn from later rows, or turn a direction around */
    for (i = 0; i < c->candidate_count; ++i) if (!valid_settings(&c->candidates[i], d)) return GF_INVALID_ARGUMENT;
    for (i = 0; d->class_weights && i < d->classes; ++i) if (!(d->class_weights[i] >= 0 && isfinite(d->class_weights[i]))) return GF_INVALID_ARGUMENT;
    for (f = 0; d->monotone && f < d->features; ++f) if (d->monotone[f] < -1 || d->monotone[f] > 1 || (d->monotone[f] && is_category(d, f))) return GF_INVALID_ARGUMENT;
    for (i = 0; i < d->rows; ++i) {
        double t = d->targets[i]; if (!isfinite(t) || (d->classes && (t < 0 || t >= (double)d->classes || t != floor(t))) || (d->weights && (!isfinite(d->weights[i]) || d->weights[i] < 0)) || (d->times && !isfinite(d->times[i]))) return GF_INVALID_ARGUMENT;
        for (f = 0; f < d->features; ++f) { double x = d->inputs[i*d->features+f]; if (isinf(x) || (d->categorical && d->categorical[f] && !isnan(x) && (x < 0 || x > 254 || x != floor(x)))) return GF_INVALID_ARGUMENT; }
    }
    return GF_OK;
}
/* width counts every column after encoding. */
size_t gf_auto_workers(const gf_auto_config *c) { size_t n = gf_parallel_workers(c->parallel), folds = c->folds ? c->folds : 5; return c->clock ? 1 : n < folds ? n : folds; }
gf_status gf_auto_memory_bound(size_t rows, size_t width, size_t k, int categorical, int timed, const gf_auto_config *config, size_t *bytes) {
    double n = (double)rows, w = (double)width, o = (double)k, boosted = o > 2 ? o : 1, leaves = (double)leaf_limit(rows), small = leaves < 32 ? leaves : 32, big = rows >= 300 ? 800*leaves : 0, nodes, meta = 3*o, one, total;
    nodes = boosted*2*(big > 200*small ? big : 200*small)*(double)sizeof(gf_tree_node)+boosted*800*(double)sizeof(gf_tree)+(categorical ? boosted*(big > 200*small ? big : 200*small)*32*4 : 0);
    one = nodes+n*w+8*(3*n*w+11*768*w+2*n+n*(4+2*o)+w*300+w*1300+(64+w)*o*40+w*w*4+70000)+w*o*8*30;               /* one member while it trains */
    total = nodes*2+one+8*(SLOTS*n*o+8*n+4*o+2*n*o)+8*n*(8*o+12)+meta*meta*200+8*n*3*o; /* two finished members, search state, calibration and stacking */
    if (timed || k > 2) total += 8*n*o*4;
    if (config->interval && !config->without_intervals) { one += 2*nodes; total += 4*nodes+24*n; }
    if (gf_parallel_workers(config->parallel) > 1) total += 8*((double)gf_parallel_workers(config->parallel)*(100+o)+(GF_NN_OUTPUT_ROWS+2)*(o+2)); /* networks of the final model */
    total += one*(double)(gf_auto_workers(config)-1);
    total = total*1.05+65536; if (!(total < (double)(SIZE_MAX/2))) return GF_OVERFLOW;
    *bytes = rounded((size_t)total); return GF_OK;
}
/* On top of that, what the configuration asks for. */
gf_status gf_auto_settings_bound(size_t rows, size_t width, size_t classes, const gf_auto_config *c, size_t *bytes) {
    double n = (double)rows, k = classes ? (double)classes : 1, total = 16*n+1024, most = 0, members = (double)c->candidate_count*k; size_t i, j; gf_status status;
    for (i = 0; i < c->candidate_count; ++i) {
        recipe r; double model = 0, work = 0, outputs = k; size_t a, b, e; if (c->candidates[i].learner > GF_AUTO_NETWORK || c->candidates[i].depth > 24) return GF_INVALID_ARGUMENT;
        r = own_recipe(&c->candidates[i], 0);
        if (r.s.learner == GF_AUTO_TREES) {
            size_t least = r.s.min_leaf ? r.s.min_leaf : rows >= 260 ? 19 : rows/13 > 3 ? rows/13 : 3; double cap = fmin(ldexp(1, (int)r.s.depth), n/(double)least+1), trees = (double)r.s.rounds*(classes > 2 ? k : 1);
            model = trees*(2*cap*(double)sizeof(gf_tree_node)+(double)sizeof(gf_tree)+(r.s.categories_in_trees ? 128*cap : 0)); TRY(gf_gbdt_histogram_workspace(rows, width, r.s.depth, &a)); work = 8*(double)a; TRY(gf_gbdt_train_workspace_ex(rows, width, 256, r.s.depth, classes, &a, &b, &e)); work += 8*((double)a+(double)b)+(double)e*(double)sizeof(gf_gbdt_train_frame);
        } else if (r.s.learner == GF_AUTO_NETWORK) {
            double in = (double)width, units = in, weights = 0; for (j = 0; j < GF_AUTO_MAX_LAYERS && r.s.hidden[j]; ++j) { weights += (in+3)*(double)r.s.hidden[j]; in = (double)r.s.hidden[j]; units += in; } if (!classes && c->interval) outputs = 3; weights += (in+3)*outputs; units += outputs;
            model = 8*weights+1024; work = 8*(12*weights+16*units+(double)r.s.batch_size*((double)width+k+8*units+2)+(double)gf_parallel_workers(c->parallel)*units+(GF_NN_OUTPUT_ROWS+2)*outputs);
        }
        if (!classes && c->interval && r.s.learner == GF_AUTO_TREES) { total += 4*model; model *= 3; } total += 2*model; if (work+model > most) most = work+model;
    }
    if (c->ensemble) total += 8*(members*members*(k*k+8)+n*(members+k+4))+members*members*400; /* stacking */
    total = (total+most*(double)gf_auto_workers(c))*1.05; if (!(total < (double)(SIZE_MAX/4))) return GF_OVERFLOW;
    *bytes = rounded((size_t)total); return GF_OK;
}
gf_status gf_auto_fit_memory(const gf_auto_data *d, const gf_auto_config *config, size_t *bytes) {
    gf_auto_config c; size_t i, f, width = 0; gf_status status;
    if (!bytes) return GF_INVALID_ARGUMENT;
    TRY(check(d, config, &c));
    for (f = 0; f < d->features; ++f) { size_t top = 1; if (d->categorical && d->categorical[f]) { for (i = 0; i < d->rows; ++i) { double x = d->inputs[i*d->features+f]; if (x >= (double)top) top = (size_t)x+1; } } width += top+1; }
    if (c.forest) return gf_auto_forest_bound(d->rows, width, d->classes, c.forest, bytes);
    { size_t extra; TRY(gf_auto_memory_bound(d->rows, width, d->classes ? d->classes : 1, d->categorical != NULL, d->times != NULL, &c, bytes)); TRY(gf_auto_settings_bound(d->rows, width, d->classes, &c, &extra)); if (extra > SIZE_MAX-*bytes) return GF_OVERFLOW; *bytes += extra; return GF_OK; }
}
gf_status gf_auto_fit(const gf_auto_data *d, const gf_auto_config *config, void *memory, size_t bytes, gf_auto_model *model, gf_auto_fit_report *report) {
    arena block, *a = &block; search s; gf_auto_config c; gf_auto_fit_report r; gf_auto_model m; gf_calibration calibration; gf_auto_candidate *cands; gf_auto_candidate_report *marks; gf_auto_choice choice; gf_auto_choice_config rule;
    size_t i, f, rung, sizes[RUNGS], rungs, *alive, *finished, *kept, *work, alive_count = 0, members[GF_AUTO_MAX_MEMBERS] = {0}, member_count = 0, full = 0, final = 0, train, test, *counts; double *scores, *oof = NULL, *balance = NULL, votes[GF_AUTO_MAX_MEMBERS] = {1}; int native = 0, pass; gf_status status;
    if (!memory || !model || !report) return GF_INVALID_ARGUMENT;
    TRY(check(d, config, &c)); memset(&r, 0, sizeof r); memset(&s, 0, sizeof s); memset(&m, 0, sizeof m); memset(&calibration, 0, sizeof calibration);
    r.winner = r.best = NONE; r.folds = c.folds; r.loss_before = r.loss_platt = r.loss_isotonic = NAN; block.base = (unsigned char *)memory; block.low = 0; block.high = bytes/sizeof(unit)*sizeof(unit);
    s.d = d; s.a = a; s.member = NONE; s.outputs = d->classes ? d->classes : 1;
    TOP(s.oof, SLOTS*d->rows*s.outputs); TOP(s.order, d->rows); TOP(s.train, d->rows); TOP(s.test, d->rows); TOP(s.fold_of, d->rows); TOP(s.starts, s.outputs+1); TOP(scores, c.folds); TOP(counts, s.outputs); TOP(balance, s.outputs); TOP(s.items, c.score == GF_AUTO_SCORE_MACRO_AUC ? d->rows : 1);
    TOP(cands, GF_AUTO_MAX_RESULTS); TOP(marks, GF_AUTO_MAX_RESULTS); TOP(alive, GF_AUTO_MAX_RESULTS); TOP(finished, GF_AUTO_MAX_RESULTS); TOP(kept, GF_AUTO_MAX_RESULTS); TOP(work, GF_AUTO_MAX_RESULTS);
    if (d->classes) { gf_auto_class_profile p; size_t *ids = s.train; for (i = 0; i < d->rows; ++i) ids[i] = (size_t)d->targets[i]; TRY(gf_auto_profile_classification(ids, d->rows, d->classes, counts, d->classes, &p)); r.imbalanced = p.imbalanced; for (i = 0; i < d->classes; ++i) balance[i] = (double)d->rows/((double)d->classes*(double)counts[i]); if (!c.score) c.score = p.imbalanced ? GF_AUTO_SCORE_BALANCED_ACCURACY : GF_AUTO_SCORE_ACCURACY; }
    else if (!c.score) { gf_auto_regression_profile p; double *values; size_t mark = a->low; NEW(values, d->rows); TRY(gf_auto_profile_regression(d->targets, d->rows, values, d->rows, &p)); c.score = p.has_outliers ? GF_AUTO_SCORE_MAE : GF_AUTO_SCORE_RMSE; a->low = mark; }
    s.c = c; s.balance = balance; r.score = c.score; r.maximize = gf_auto_score_maximize(c.score);
    if (d->times) { for (i = 0; i < d->rows; ++i) s.order[i] = i; sort_rows(d->times, s.order, d->rows); }
    else { /* rows by class, each class in random order */
        gf_random random; size_t *at = counts; gf_random_init(&random, c.seed); gf_random_permutation(&random, s.train, d->rows); s.groups = s.outputs; memset(s.starts, 0, (s.outputs+1)*sizeof *s.starts);
        for (i = 0; i < d->rows; ++i) ++s.starts[1+(d->classes ? (size_t)d->targets[i] : 0)];
        for (i = 0; i < s.groups; ++i) { s.starts[i+1] += s.starts[i]; at[i] = s.starts[i]; }
        for (i = 0; i < d->rows; ++i) { size_t row = s.train[i]; s.order[at[d->classes ? (size_t)d->targets[row] : 0]++] = row; }
    }
    if (c.forest) { TRY(fit_forest(&s, &r, &m)); *model = m; *report = r; return GF_OK; }
    for (i = 0; i < d->rows*d->features && !native; ++i) native = isnan(d->inputs[i]);
    if (d->categorical) for (f = 0; f < d->features; ++f) native = native || d->categorical[f];
    if (d->monotone) c.without_linear = c.without_networks = s.c.without_linear = s.c.without_networks = 1;
    for (i = 0; i < c.candidate_count; ++i) { gf_auto_result *out = &r.results[r.count]; s.own[i] = own_recipe(&c.candidates[i], i); out->name = s.own[i].name; out->description = s.own[i].description; out->learner = s.own[i].s.learner; out->weighted = c.candidates[i].balanced; out->measured.rank = i; s.use[r.count] = &s.own[i]; s.weighted[r.count] = out->weighted; alive[alive_count++] = r.count++; }
    for (pass = 0; pass < (r.imbalanced && !d->class_weights ? 2 : 1) && !c.candidate_count; ++pass) for (i = 0; i < RECIPES; ++i) {
        const recipe *p = &recipes[i]; gf_auto_result *out = &r.results[r.count];
        if ((p->s.gaps_in_trees && !native) || (p->s.learner == GF_AUTO_LINEAR && c.without_linear) || (p->s.learner == GF_AUTO_TREES && c.without_trees) || (p->s.learner == GF_AUTO_NETWORK && c.without_networks) || d->rows < p->least || (p->lags && !d->base_features) || (c.probe && !p->lags && p->rank > 1) || r.count+2 >= GF_AUTO_MAX_RESULTS) continue;
        out->name = p->name; out->description = p->description; out->learner = p->s.learner; out->weighted = pass; out->measured.rank = p->rank; s.use[r.count] = p; s.weighted[r.count] = pass; alive[alive_count++] = r.count++;
    }
    if (!alive_count) return GF_INVALID_ARGUMENT;
    sizes[0] = d->rows; rungs = 1; for (i = d->rows/3; alive_count > 1 && !c.ensemble && i >= RUNG_ROWS && rungs < RUNGS; i /= 3) sizes[rungs++] = i;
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
    { size_t size = d->rows; /* the rung that was completed */
      if (d->times) for (i = 0; i < rungs; ++i) if (sizes[i] == full) size = full;
      for (i = 0; i < rungs; ++i) if (!d->times) { for (f = 0, size = 0; f < c.folds; ++f) { fold_rows(&s, f, sizes[i], &train, &test); size += test; } if (size == full) { size = sizes[i]; break; } }
      for (f = 0; f < c.folds; ++f) { fold_rows(&s, f, size, &train, &test); for (i = 0; i < test; ++i) s.fold_of[s.test[i]] = f; }
      final = size; }
    TRY(ensembles(&s, &r, full, members, &member_count, votes, scores));
    for (i = 0; i < r.count; ++i) { cands[i] = r.results[i].measured; if (c.ensemble && i < c.candidate_count) cands[i].available = 0; /* only members */ }
    memset(&rule, 0, sizeof rule); rule.goal = c.goal; rule.tolerance = c.tolerance; rule.max_latency_seconds = c.max_latency_seconds; rule.max_training_seconds = c.max_training_seconds; rule.max_model_bytes = c.max_model_bytes; rule.maximize = r.maximize;
    TRY(gf_auto_choose(cands, r.count, &rule, marks, GF_AUTO_MAX_RESULTS, &choice)); r.winner = choice.winner; r.best = choice.best; for (i = 0; i < r.count; ++i) { r.results[i].status = marks[i].status; r.results[i].pareto = marks[i].pareto; }
    if (r.winner == NONE) { *report = r; return GF_END; }
    if (c.compare_only) { *report = r; return GF_OK; }
    TRY(tune(&s, &r, final, scores)); TRY(learn_interval(&s, &r, final, scores)); if (!r.interval_learned) TRY(intervals(&s, r.winner, &r, &m));
    TRY(calibrate(&s, r.winner, &r, &calibration, &oof));
    if (c.threshold) {
        size_t n, count = 0, mark = a->low, *rows; double *p; unsigned char *t; gf_calibration_item *items; NEW(rows, d->rows); NEW(p, d->rows); NEW(t, d->rows); NEW(items, d->rows); n = tested_rows(&s, rows);
        for (i = 0; i < n; ++i) if (!(r.calibrated && d->times && !s.fold_of[rows[i]])) { p[count] = oof[2*rows[i]+1]; t[count++] = d->targets[rows[i]] == 1; }
        status = gf_threshold_choose(p, t, count, c.threshold, &r.threshold, items); if (status == GF_OK) r.has_threshold = 1; else if (status != GF_INVALID_ARGUMENT) return status;
        a->low = mark;
    }
    /* the winner learns from all rows, whatever is left of the budget */
    s.c.should_stop = NULL; s.bounds = m.interval_learned = r.interval_learned; if (s.bounds) m.has_interval = 1;
    m.features = d->features; m.classes = d->classes; { size_t list[GF_AUTO_MAX_MEMBERS], n = 1, k = s.outputs, *rows; double *meta, *biases, *own; int combined = r.results[r.winner].learner == GF_AUTO_COMBINED;
      list[0] = r.winner; if (combined) { n = member_count; memcpy(list, members, sizeof list); }
      TOP(rows, d->rows);
      for (i = 0; i < n; ++i) { size_t j, need; for (j = 0; j < d->rows; ++j) rows[j] = d->times ? s.order[j] : j; s.member = i; TRY(fit_member(&s, s.use[list[i]], s.weighted[list[i]], rows, d->rows, seed_for(&s, RUNGS, list[i], 0), &m.members[i])); need = gf_auto_member_scratch(&m.members[i]); if (need > m.scratch_doubles) m.scratch_doubles = need; }
      m.member_count = n; m.scratch_doubles += n*k+k;
      if (combined) { size_t *tested; gf_ensemble_method method = r.results[r.winner].name[0] == 's' ? GF_ENSEMBLE_STACKING : GF_ENSEMBLE_VOTING; NEW(own, n); memcpy(own, votes, n*sizeof(double)); NEW(meta, n*k*k); NEW(biases, k); TOP(tested, d->rows); TRY(combine(&s, members, n, own, method, tested, tested_rows(&s, tested), NONE, &m.ensemble, meta, biases)); }
      if (r.calibrated) { size_t cal = k == 2 ? 1 : k, *offsets; double *x, *y; m.calibrated = 1; m.calibration = calibration;
        if (calibration.kind == GF_CALIBRATION_PLATT) { NEW(x, cal); NEW(y, cal); memcpy(x, calibration.slope, cal*sizeof(double)); memcpy(y, calibration.intercept, cal*sizeof(double)); m.calibration.slope = x; m.calibration.intercept = y; }
        else { NEW(offsets, cal+1); NEW(x, calibration.step_count); NEW(y, calibration.step_count); memmove(offsets, calibration.offsets, (cal+1)*sizeof *offsets); memmove(x, calibration.x, calibration.step_count*sizeof(double)); memmove(y, calibration.y, calibration.step_count*sizeof(double)); m.calibration.offsets = offsets; m.calibration.x = x; m.calibration.y = y; } }
    }
    m.has_threshold = r.has_threshold; m.threshold = r.threshold.value; m.bytes = a->low; *model = m; *report = r; return GF_OK;
}
/* Calibration, threshold and the label of raw scores. */
static gf_status finish(const gf_auto_model *m, double *scores, size_t k, size_t *label, double *work) {
    size_t i, best = 0; gf_status status;
    for (i = 1; i < k; ++i) if (scores[i] > scores[best]) best = i;
    if (m->calibrated) { memcpy(work, scores, k*sizeof(double)); TRY(gf_calibration_apply(&m->calibration, work, k, scores, k, 1, best, &best)); }
    if (m->has_threshold) best = scores[1] >= m->threshold;
    *label = best; return GF_OK;
}
gf_status gf_auto_predict(const gf_auto_model *m, const double *x, size_t n, double *scores, size_t count, size_t *label, double *scratch, size_t ns) {
    size_t i, k; double *joined, *work; gf_status status;
    if (!m || !m->member_count || !x || !scores || !scratch || (m->classes && !label)) return GF_INVALID_ARGUMENT;
    k = m->classes ? m->classes : 1; if (n != m->features || count != k) return GF_DIMENSION_MISMATCH;
    if (ns < m->scratch_doubles) return GF_BUFFER_TOO_SMALL;
    for (i = 0; i < n; ++i) if (isinf(x[i])) return GF_INVALID_ARGUMENT;
    joined = scratch; work = scratch+m->member_count*k;
    for (i = 0; i < m->member_count; ++i) TRY(run_member(&m->members[i], m->classes, x, joined+i*k, work));
    if (m->member_count > 1) TRY(gf_ensemble_combine(&m->ensemble, joined, m->member_count*k, scores, k, NULL)); else memcpy(scores, joined, k*sizeof(double));
    return m->classes ? finish(m, scores, k, label, work) : GF_OK;
}
gf_status gf_auto_predict_interval(const gf_auto_model *m, const double *x, size_t n, gf_prediction_interval *out, double *scratch, size_t ns) {
    double value; size_t i; gf_status status; if (!m || !out || m->classes) return GF_INVALID_ARGUMENT;
    if (!m->interval_learned) { TRY(gf_auto_predict(m, x, n, &value, 1, NULL, scratch, ns)); out->value = value; out->low = value+(m->has_interval ? m->interval_low : 0); out->high = value+(m->has_interval ? m->interval_high : 0); return GF_OK; }
    if (!x || !scratch) return GF_INVALID_ARGUMENT;
    if (n != m->features) return GF_DIMENSION_MISMATCH;
    if (ns < m->scratch_doubles) return GF_BUFFER_TOO_SMALL;
    for (i = 0; i < n; ++i) if (isinf(x[i])) return GF_INVALID_ARGUMENT;
    return member_interval(&m->members[0], x, out, scratch);
}
gf_status gf_auto_learn(gf_auto_model *m, const double *x, size_t n, double target, double weight, double *scores, size_t count, size_t *label, size_t *replaced, double *scratch, size_t ns) {
    size_t i, k; const gf_auto_member *e; gf_status status;
    if (!m || m->member_count != 1 || m->members[0].learner != GF_AUTO_FOREST || !x || !scores || !scratch || (m->classes && (!label || !(target >= 0 && target < (double)m->classes) || target != floor(target)))) return GF_INVALID_ARGUMENT;
    e = &m->members[0]; k = m->classes ? m->classes : 1; if (n != m->features || count != k) return GF_DIMENSION_MISMATCH;
    if (ns < m->scratch_doubles) return GF_BUFFER_TOO_SMALL;
    for (i = 0; i < n; ++i) if (isinf(x[i])) return GF_INVALID_ARGUMENT;
    encode(e, x, scratch); TRY(gf_hoeffding_forest_learn(e->forest, scratch, e->width, m->classes ? (size_t)target : 0, target, weight, scores, k, replaced));
    return m->classes ? finish(m, scores, k, label, scratch) : GF_OK;
}
/* Encodes for one member, with every column of an unknown group at its average. */
static void masked(const gf_auto_member *m, const double *x, const size_t *groups, const unsigned char *known, double *out) {
    size_t f, c, at = 0; encode(m, x, out);
    for (f = 0; f < m->inputs; ++f) { size_t width = m->native ? 1 : m->codes[f] ? m->codes[f] : 1+(size_t)m->indicator[f]; if (!known[groups[f]]) for (c = 0; c < width; ++c) out[at+c] = m->average[at+c]; at += width; }
}
static gf_status partial(const gf_auto_model *m, const double *x, size_t label, const size_t *groups, const unsigned char *known, double *scratch, double *value) {
    size_t i, k = m->classes ? m->classes : 1, unused; double *joined = scratch, *out = joined+m->member_count*k, *work = out+k; gf_status status;
    for (i = 0; i < m->member_count; ++i) { masked(&m->members[i], x, groups, known, work); TRY(run_encoded(&m->members[i], m->classes, joined+i*k, work)); }
    if (m->member_count > 1) TRY(gf_ensemble_combine(&m->ensemble, joined, m->member_count*k, out, k, NULL)); else memcpy(out, joined, k*sizeof(double));
    if (m->calibrated) { TRY(gf_calibration_apply(&m->calibration, out, k, work, k, 1, 0, &unused)); memcpy(out, work, k*sizeof(double)); }
    *value = out[m->classes ? label : 0]; return GF_OK;
}
#define EXACT_GROUPS 10
gf_status gf_auto_explain_scratch(const gf_auto_model *m, size_t groups, size_t *doubles) {
    size_t orders; if (!m || !doubles || !groups) return GF_INVALID_ARGUMENT;
    if (groups > (SIZE_MAX/sizeof(double)-m->scratch_doubles-2048)/2) return GF_OVERFLOW;
    orders = groups <= EXACT_GROUPS ? (size_t)1 << groups : groups; *doubles = m->scratch_doubles+orders+groups+1+(m->classes ? m->classes : 1); return GF_OK;
}
gf_status gf_auto_explain(const gf_auto_model *m, const double *x, size_t nx, size_t label, const size_t *groups, size_t n, gf_auto_explanation *out, double *phi, double *scratch, size_t ns) {
    size_t i, k, need, *order; unsigned char *known; double *values, base, full; gf_auto_explanation e; gf_status status;
    if (!m || !m->member_count || !x || !groups || !n || !out || !phi || !scratch) return GF_INVALID_ARGUMENT;
    if (nx != m->features || (m->classes && label >= m->classes)) return GF_DIMENSION_MISMATCH;
    TRY(gf_auto_explain_scratch(m, n, &need)); if (ns < need) return GF_BUFFER_TOO_SMALL;
    for (i = 0; i < nx; ++i) if (isinf(x[i]) || groups[i] >= n) return GF_INVALID_ARGUMENT;
    known = (unsigned char *)scratch; values = scratch+n; scratch = values+(n <= EXACT_GROUPS ? (size_t)1 << n : n);
    memset(known, 0, n); TRY(partial(m, x, label, groups, known, scratch, &base)); memset(known, 1, n); TRY(partial(m, x, label, groups, known, scratch, &full));
    e.base = base; e.value = full; e.exact = n <= EXACT_GROUPS; for (i = 0; i < n; ++i) phi[i] = 0;
    if (e.exact) {
        size_t set, sets = (size_t)1 << n; double weight[EXACT_GROUPS];
        for (set = 0; set < sets; ++set) { for (i = 0; i < n; ++i) known[i] = (unsigned char)(set >> i & 1); TRY(partial(m, x, label, groups, known, scratch, &values[set])); }
        for (i = 0; i < n; ++i) { weight[i] = 1/(double)n; for (k = 1; k <= i; ++k) weight[i] *= (double)k/(double)(n-k); }
        for (set = 0; set < sets; ++set) { size_t size = 0; for (i = 0; i < n; ++i) size += set >> i & 1; for (i = 0; i < n; ++i) if (!(set >> i & 1)) phi[i] += weight[size]*(values[set | (size_t)1 << i]-values[set]); }
    } else {
        gf_random g; size_t t; gf_random_init(&g, 1); order = (size_t *)(void *)values; for (i = 0; i < n; ++i) order[i] = i;
        for (t = 0; t < 64; ++t) { double before = base;
            if (t%2 == 0) gf_random_shuffle(&g, order, n); else for (i = 0; i < n/2; ++i) { size_t tmp = order[i]; order[i] = order[n-1-i]; order[n-1-i] = tmp; }
            memset(known, 0, n); for (k = 0; k < n; ++k) { double now = full; known[order[k]] = 1; if (k+1 < n) TRY(partial(m, x, label, groups, known, scratch, &now)); phi[order[k]] += (now-before)/64; before = now; } }
    }
    *out = e; return GF_OK;
}
