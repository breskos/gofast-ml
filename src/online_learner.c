/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/online_learner.h"
#include "auto_internal.h"
#include <math.h>
#include <string.h>
#define MAX_LAYERS 16
#define LIMIT ((size_t)1 << 28)

gf_status gf_online_config_default(gf_online_config *c) {
    if (!c) return GF_INVALID_ARGUMENT;
    memset(c, 0, sizeof *c); c->hot_shots = 5; c->hot_shot_rate = .5; c->training_split = .7; c->minimum_samples = 10; c->min_epochs = 10; c->max_epochs = 30; c->min_learning_rate = .2; c->max_learning_rate = .5;
    c->batch_size = 1; c->target_score = .7; c->max_loops = 5; c->regression_threshold = .05; c->memory_size = 5000; c->prequential_window = 500; c->drift_cooldown = 200; return GF_OK;
}
static int positive(double v) { return isfinite(v) && v > 0; }
static gf_status check(const gf_online_config *c, size_t inputs, const size_t *hidden, size_t count, size_t classes) {
    size_t i;
    if (!c || !inputs || inputs > LIMIT || (count && !hidden) || count >= MAX_LAYERS || classes == 1 || classes > LIMIT ||
        (c->hot_shots && !positive(c->hot_shot_rate)) || !(c->training_split > 0 && c->training_split < 1) || !c->min_epochs || c->max_epochs < c->min_epochs ||
        !positive(c->min_learning_rate) || !isfinite(c->max_learning_rate) || c->max_learning_rate < c->min_learning_rate || c->minimum_samples < 2 || !c->batch_size ||
        c->optimizer < GF_OPT_SGD || c->optimizer > GF_OPT_ADAM || c->hidden_activation < GF_SIGMOID || c->hidden_activation >= GF_SOFTMAX || c->output_activation < GF_SIGMOID || c->output_activation > GF_SOFTMAX ||
        !isfinite(c->target_score) || !isfinite(c->regression_threshold) || c->regression_threshold < 0 || c->memory < GF_ONLINE_WINDOW || c->memory > GF_ONLINE_KEEP_ALL || c->memory_size < c->minimum_samples || c->memory_size > LIMIT ||
        c->detector < GF_ONLINE_ADWIN || c->detector > GF_ONLINE_NO_DETECTOR || !isfinite(c->drift_delta) || c->drift_delta < 0 || (c->detector == GF_ONLINE_ADWIN && c->drift_delta >= 1) || !c->prequential_window || c->prequential_window > LIMIT) return GF_INVALID_ARGUMENT;
    for (i = 0; i < count; ++i) if (!hidden[i] || hidden[i] > LIMIT) return GF_INVALID_ARGUMENT;
    return GF_OK;
}
/* Places every array; only then the sizes are known. Without a base the arena
 * counts. */
#define PLACE(pointer, count) do { size_t n_ = (count); if (n_ > SIZE_MAX/4/sizeof *(pointer) || rounded(n_*sizeof *(pointer)) > SIZE_MAX/2-a->low) return GF_OVERFLOW; \
        if (a->base) { NEW(pointer, n_); } else { a->low += rounded(n_*sizeof *(pointer)); (pointer) = NULL; } } while (0)
static gf_status place(arena *a, gf_online_learner *l, const size_t *hidden, size_t hidden_count) {
    gf_dense_layer shape[MAX_LAYERS], *layers; gf_dense_network net; size_t i, in = l->inputs, pred, train, params, fit, width = l->inputs+l->outputs, n = l->config.memory_size, batch = l->config.batch_size < n ? l->config.batch_size : n; double dummy; gf_status status;
    memset(shape, 0, sizeof shape); net.layers = shape; net.count = hidden_count+1;
    for (i = 0; i <= hidden_count; ++i) { shape[i].inputs = in; in = shape[i].outputs = i < hidden_count ? hidden[i] : l->outputs; shape[i].activation = i < hidden_count ? l->config.hidden_activation : l->config.output_activation; shape[i].weights = shape[i].biases = &dummy; }
    TRY(gf_dense_requirements(&net, &pred, &train)); TRY(gf_dense_fit_workspace(&net, n, batch, &fit)); params = train-2*pred;
    PLACE(layers, net.count); for (i = 0; i < net.count; ++i) { PLACE(shape[i].weights, shape[i].inputs*shape[i].outputs); PLACE(shape[i].biases, shape[i].outputs); }
    if (layers) memcpy(layers, shape, net.count*sizeof *layers);
    l->network.layers = layers; l->network.count = net.count;
    if (n > SIZE_MAX/8/sizeof(double)/width) return GF_OVERFLOW;
    PLACE(l->samples, n*width); PLACE(l->prequential.errors, l->config.prequential_window); l->prequential.window = l->config.prequential_window;
    if (l->classes) { if (l->classes > SIZE_MAX/64/l->classes) return GF_OVERFLOW; PLACE(l->prequential.classification.cells, l->classes*l->classes); PLACE(l->last_confusion.cells, l->classes*l->classes); }
    if (l->config.detector == GF_ONLINE_ADWIN) PLACE(l->adwin, 1);
    l->optimizer.first = l->optimizer.second = NULL; if (l->config.optimizer != GF_OPT_SGD) PLACE(l->optimizer.first, params); if (l->config.optimizer == GF_OPT_ADAM) PLACE(l->optimizer.second, params);
    /* the split copy of the memory, then the workspace of training, which also holds a target and an output */
    l->scratch_count = n*width+fit+2*l->outputs+train; if (l->scratch_count < n*width || l->scratch_count > SIZE_MAX/8/sizeof(double)) return GF_OVERFLOW;
    PLACE(l->scratch, l->scratch_count); PLACE(l->indices, 3*n); l->optimizer.parameters = params; l->bytes = a->low; return GF_OK;
}
static gf_status detector_init(gf_online_learner *l) {
    if (l->config.detector == GF_ONLINE_ADWIN) return gf_adwin_init(l->adwin, l->config.drift_delta > 0 ? l->config.drift_delta : .002, 5, 5, 1);
    (void)gf_page_hinkley_init(&l->page_hinkley); if (l->config.detector == GF_ONLINE_PAGE_HINKLEY && l->config.drift_delta > 0) l->page_hinkley.threshold = l->config.drift_delta;
    return GF_OK;
}
gf_status gf_online_learner_memory(const gf_online_config *c, size_t inputs, const size_t *hidden, size_t count, size_t classes, size_t *bytes) {
    arena a; gf_online_learner l; gf_status status;
    if (!bytes) return GF_INVALID_ARGUMENT;
    TRY(check(c, inputs, hidden, count, classes)); memset(&a, 0, sizeof a); memset(&l, 0, sizeof l); l.config = *c; l.inputs = inputs; l.classes = classes; l.outputs = classes ? classes : 1;
    TRY(place(&a, &l, hidden, count)); *bytes = a.low; return GF_OK;
}
static gf_status build(gf_online_learner *l, const gf_online_config *c, size_t inputs, const size_t *hidden, size_t count, size_t classes, void *memory, size_t bytes) {
    arena a; gf_status status; double *errors; uint64_t *cells;
    TRY(check(c, inputs, hidden, count, classes)); memset(l, 0, sizeof *l); l->config = *c; l->inputs = inputs; l->classes = classes; l->outputs = classes ? classes : 1;
    a.base = (unsigned char *)memory; a.low = 0; a.high = bytes/sizeof(unit)*sizeof(unit); TRY(place(&a, l, hidden, count));
    errors = l->prequential.errors; cells = l->prequential.classification.cells; TRY(gf_prequential_init(&l->prequential, errors, c->prequential_window, classes, cells, classes*classes));
    if (classes) { cells = l->last_confusion.cells; TRY(gf_confusion_init(&l->last_confusion, classes, cells, classes*classes)); }
    return detector_init(l);
}
gf_status gf_online_learner_init(gf_online_learner *learner, const gf_online_config *c, size_t inputs, const size_t *hidden, size_t count, size_t classes, void *memory, size_t bytes) {
    gf_online_learner l; gf_status status; if (!learner || !memory) return GF_INVALID_ARGUMENT;
    TRY(build(&l, c, inputs, hidden, count, classes, memory, bytes)); gf_random_init(&l.random, c->seed); TRY(gf_dense_initialize_random(&l.network, GF_INIT_AUTO, &l.random)); *learner = l; return GF_OK;
}

static double *row_at(const gf_online_learner *l, size_t i) { return l->samples+(l->first+i)%l->config.memory_size*(l->inputs+l->outputs); }
static gf_status check_sample(const gf_online_learner *l, const double *x, size_t n, double target) {
    size_t i; if (!l || !l->samples || !x) return GF_INVALID_ARGUMENT;
    if (n != l->inputs) return GF_DIMENSION_MISMATCH;
    for (i = 0; i < n; ++i) if (!isfinite(x[i])) return GF_INVALID_ARGUMENT;
    return isfinite(target) && (!l->classes || (target >= 0 && target < (double)l->classes && target == floor(target))) ? GF_OK : GF_INVALID_ARGUMENT;
}
static void store(const gf_online_learner *l, size_t i, const double *x, double target) {
    double *row = row_at(l, i), *y = row+l->inputs; size_t j; memcpy(row, x, l->inputs*sizeof *row);
    if (l->classes) for (j = 0; j < l->classes; ++j) y[j] = (double)j == target; else y[0] = target;
}
static gf_status remember(gf_online_learner *l, const double *x, double target) {
    size_t n = l->config.memory_size;
    if (l->seen == UINT64_MAX) return GF_OVERFLOW;
    if (l->length == n && l->config.memory == GF_ONLINE_KEEP_ALL) return GF_BUFFER_TOO_SMALL;
    ++l->seen;
    if (l->length < n) store(l, l->length++, x, target);
    else if (l->config.memory == GF_ONLINE_WINDOW) { store(l, 0, x, target); l->first = (l->first+1)%n; }
    else { uint64_t j = gf_random_below(&l->random, l->seen); if (j < n) store(l, (size_t)j, x, target); }
    return GF_OK;
}
static gf_status hot_shots(gf_online_learner *l, const double *x, double target) {
    size_t i, j, pred, train; double *y = l->scratch, loss; gf_status status;
    TRY(gf_dense_requirements(&l->network, &pred, &train)); if (l->classes) for (j = 0; j < l->classes; ++j) y[j] = (double)j == target; else y[0] = target;
    for (i = 0; i < l->config.hot_shots; ++i) { status = gf_dense_train(&l->network, x, l->inputs, y, l->outputs, 1, l->config.hot_shot_rate, &loss, y+l->outputs, train); if (status == GF_OVERFLOW) break; if (status != GF_OK) return status; }
    return GF_OK;
}
gf_status gf_online_learner_predict(gf_online_learner *l, const double *x, size_t n, double *out, size_t no) {
    gf_status status; TRY(check_sample(l, x, n, 0)); if (!out) return GF_INVALID_ARGUMENT;
    return gf_dense_predict(&l->network, x, n, out, no, l->scratch, l->scratch_count);
}
gf_status gf_online_learner_learn(gf_online_learner *l, const double *x, size_t n, double target, double *out, size_t no, gf_online_result *result) {
    gf_online_result r; size_t i, keep, before; int drift = 0; gf_status status;
    TRY(check_sample(l, x, n, target)); if (!out || !result) return GF_INVALID_ARGUMENT;
    if (no != l->outputs) return GF_DIMENSION_MISMATCH;
    if (l->config.memory == GF_ONLINE_KEEP_ALL && l->length == l->config.memory_size) return GF_BUFFER_TOO_SMALL;
    memset(&r, 0, sizeof r); TRY(gf_dense_predict(&l->network, x, n, out, no, l->scratch, l->scratch_count)); ++l->learned;
    if (l->classes) { for (i = 1; i < no; ++i) if (out[i] > out[r.label]) r.label = i; TRY(gf_prequential_add_class(&l->prequential, (size_t)target, r.label, &r.error)); }
    else TRY(gf_prequential_add_regression(&l->prequential, target, out[0], &r.error));
    keep = l->config.minimum_samples;
    /* only a rising error counts: a falling one means the network learns */
    if (l->config.detector == GF_ONLINE_ADWIN) { TRY(gf_adwin_add(l->adwin, r.error, &drift)); drift = drift && l->adwin->change > 0; keep = l->adwin->width > l->length ? l->length : (size_t)l->adwin->width; }
    else if (l->config.detector == GF_ONLINE_PAGE_HINKLEY) TRY(gf_page_hinkley_add(&l->page_hinkley, r.error, &drift));
    if (drift) { /* the memory follows every cut, the report only one per cooldown */
        before = l->length; if (l->config.memory == GF_ONLINE_RESERVOIR) { keep = 0; l->seen = 0; }
        if (keep > before) keep = before;
        l->first = keep ? (l->first+before-keep)%l->config.memory_size : 0; l->length = keep;
        if (!l->drifts || l->learned-l->last_drift > l->config.drift_cooldown) { r.drift = 1; r.kept = keep; r.forgotten = before-keep; ++l->drifts; l->last_drift = l->learned; if (l->config.on_drift) l->config.on_drift(l->learned, r.kept, r.forgotten, l->config.user); }
    }
    TRY(remember(l, x, target)); *result = r; return hot_shots(l, x, target);
}
gf_status gf_online_learner_inject(gf_online_learner *l, const double *x, size_t n, double target, int force) {
    size_t i; gf_status status; TRY(check_sample(l, x, n, target));
    if (!force) for (i = 0; i < l->length; ++i) if (!memcmp(row_at(l, i), x, n*sizeof *x)) return GF_END;
    TRY(remember(l, x, target)); return hot_shots(l, x, target);
}
/* The order of a stratified split: first the training part, *cut samples. */
static void split(gf_online_learner *l, size_t *order, size_t *cut) {
    size_t n = l->length, *rows = order+n, *held = order+2*n, c, i, groups = l->classes ? l->classes : 1, trained = 0, tested = 0;
    gf_random_permutation(&l->random, rows, n);
    for (c = 0; c < groups; ++c) { /* in two passes, as the size of the group decides the cut */
        size_t size = 0, part, at = 0; for (i = 0; i < n; ++i) size += !l->classes || row_at(l, rows[i])[l->inputs+c] == 1;
        part = (size_t)round(l->config.training_split*(double)size); if (size >= 2) { if (!part) part = 1; if (part > size-1) part = size-1; }
        for (i = 0; i < n; ++i) if (!l->classes || row_at(l, rows[i])[l->inputs+c] == 1) { if (at++ < part) order[trained++] = rows[i]; else held[tested++] = rows[i]; }
    }
    if (l->classes) { gf_random_shuffle(&l->random, order, trained); gf_random_shuffle(&l->random, held, tested); }
    memcpy(order+trained, held, tested*sizeof *order); *cut = trained;
}
gf_status gf_online_learner_iterate(gf_online_learner *l, gf_online_iteration *out) {
    gf_online_iteration r; gf_fit_config c; gf_fit_hooks hooks; size_t i, n, d, o, cut, right = 0, work; double *x, *y, *fit, *p; gf_class_summary s; gf_status status;
    if (!l || !l->samples || !out) return GF_INVALID_ARGUMENT;
    n = l->length; d = l->inputs; o = l->outputs; if (n < l->config.minimum_samples) return GF_END;
    memset(&r, 0, sizeof r); memset(&c, 0, sizeof c); memset(&hooks, 0, sizeof hooks); split(l, l->indices, &cut); x = l->scratch; y = x+n*d; fit = y+n*o; work = l->scratch_count-n*(d+o);
    for (i = 0; i < n; ++i) { const double *row = row_at(l, l->indices[i]); memcpy(x+i*d, row, d*sizeof *x); memcpy(y+i*o, row+d, o*sizeof *y); }
    r.learning_rate = l->config.min_learning_rate+gf_random_uniform(&l->random)*(l->config.max_learning_rate-l->config.min_learning_rate);
    r.epochs = l->config.min_epochs+(size_t)gf_random_below(&l->random, (uint64_t)(l->config.max_epochs-l->config.min_epochs)+1); r.trained = cut; r.tested = n-cut;
    c.epochs = r.epochs; c.batch_size = l->config.batch_size; c.learning_rate = r.learning_rate; hooks.cancelled = l->config.should_stop; hooks.user = l->config.user;
    { double *first = l->optimizer.first, *second = l->optimizer.second; TRY(gf_optimizer_init(&l->optimizer, l->config.optimizer, l->optimizer.parameters, first, second)); }
    TRY(gf_dense_fit_random(&l->network, x, y, cut, x+cut*d, y+cut*o, n-cut, &c, &l->optimizer, &hooks, &l->random, &r.fit, fit, work, l->indices, 3*l->config.memory_size));
    p = fit; if (l->classes) { uint64_t *cells = l->last_confusion.cells; TRY(gf_confusion_init(&l->last_confusion, o, cells, o*o)); }
    for (i = cut; i < n; ++i) {
        size_t j, best = 0, truth = 0; TRY(gf_dense_predict(&l->network, x+i*d, d, p, o, p+o, work-o));
        if (!l->classes) { right += fabs(p[0]-y[i]) < l->config.regression_threshold; continue; }
        for (j = 1; j < o; ++j) { if (p[j] > p[best]) best = j; if (y[i*o+j] == 1) truth = j; } TRY(gf_confusion_add(&l->last_confusion, truth, best));
    }
    if (l->classes) { TRY(gf_confusion_summary(&l->last_confusion, &s)); r.score = s.macro_f1; } else r.score = (double)right/(double)(n-cut);
    l->last_score = r.score; l->last_tested = n-cut; *out = r; return GF_OK;
}
gf_status gf_online_learner_settle(gf_online_learner *l, gf_online_iteration *last) {
    size_t i; gf_status status; if (!l || !last) return GF_INVALID_ARGUMENT;
    for (i = 0; !i || i < l->config.max_loops; ++i) { TRY(gf_online_learner_iterate(l, last)); if (last->score >= l->config.target_score) break; }
    return GF_OK;
}

/* ---- files ---- */
static void config_walk(gf_archive *a, gf_online_config *c) {
    int optimizer = (int)c->optimizer, hidden = (int)c->hidden_activation, output = (int)c->output_activation, memory = (int)c->memory, detector = (int)c->detector;
    gf_archive_size(a, &c->hot_shots, LIMIT); gf_archive_double(a, &c->hot_shot_rate); gf_archive_double(a, &c->training_split); gf_archive_size(a, &c->minimum_samples, LIMIT); gf_archive_size(a, &c->min_epochs, LIMIT); gf_archive_size(a, &c->max_epochs, LIMIT);
    gf_archive_double(a, &c->min_learning_rate); gf_archive_double(a, &c->max_learning_rate); gf_archive_size(a, &c->batch_size, LIMIT); gf_archive_int(a, &optimizer, GF_OPT_ADAM); gf_archive_int(a, &hidden, GF_SOFTMAX); gf_archive_int(a, &output, GF_SOFTMAX);
    gf_archive_double(a, &c->target_score); gf_archive_size(a, &c->max_loops, LIMIT); gf_archive_double(a, &c->regression_threshold); gf_archive_int(a, &memory, GF_ONLINE_KEEP_ALL); gf_archive_size(a, &c->memory_size, LIMIT); gf_archive_int(a, &detector, GF_ONLINE_NO_DETECTOR); gf_archive_double(a, &c->drift_delta);
    gf_archive_size(a, &c->prequential_window, LIMIT); gf_archive_u64(a, &c->drift_cooldown); gf_archive_u64(a, &c->seed);
    c->optimizer = (gf_optimizer_kind)optimizer; c->hidden_activation = (gf_activation)hidden; c->output_activation = (gf_activation)output; c->memory = (gf_online_memory)memory; c->detector = (gf_online_detector)detector;
}
static void doubles(gf_archive *a, double *v, size_t count) { size_t i; if (!gf_archive_fits(a, count, 8)) return; for (i = 0; i < count && a->status == GF_OK; ++i) { double x = a->reading ? 0 : v[i]; gf_archive_double(a, &x); if (a->reading && v) v[i] = x; } }
static void confusion(gf_archive *a, gf_confusion *c) { size_t i; uint64_t sum = 0; for (i = 0; i < c->classes*c->classes && a->status == GF_OK; ++i) { uint64_t v = a->reading ? 0 : c->cells[i]; gf_archive_u64(a, &v); if (v > UINT64_MAX-sum) gf_archive_fail(a, GF_INVALID_FORMAT); sum += v; if (a->reading && c->cells) c->cells[i] = v; } if (a->reading) c->count = sum; }
static void walk(gf_archive *a, gf_online_learner *l) {
    gf_online_config c; size_t hidden[MAX_LAYERS], count = 0, inputs = 0, classes = 0, i, width; gf_adwin idle;
    memset(&c, 0, sizeof c); memset(hidden, 0, sizeof hidden); if (!a->reading) { c = l->config; inputs = l->inputs; classes = l->classes; count = l->network.count-1; for (i = 0; i < count; ++i) hidden[i] = l->network.layers[i].outputs; }
    config_walk(a, &c); gf_archive_size(a, &inputs, LIMIT); gf_archive_size(a, &classes, LIMIT); gf_archive_size(a, &count, MAX_LAYERS-1); for (i = 0; i < count; ++i) gf_archive_size(a, &hidden[i], LIMIT);
    if (a->status != GF_OK) return;
    if (a->reading) {
        size_t bytes; gf_status status = gf_online_learner_memory(&c, inputs, hidden, count, classes, &bytes); if (status != GF_OK) { gf_archive_fail(a, GF_INVALID_FORMAT); return; }
        memset(l, 0, sizeof *l);
        if (a->memory) { void *memory = gf_archive_take(a, bytes, 1); if (!memory) return; status = build(l, &c, inputs, hidden, count, classes, memory, bytes); if (status != GF_OK) { gf_archive_fail(a, status); return; } }
        else { (void)gf_archive_take(a, bytes, 1); l->config = c; l->inputs = inputs; l->classes = classes; l->outputs = classes ? classes : 1; l->prequential.window = c.prequential_window; l->prequential.classification.classes = l->last_confusion.classes = classes; }
    }
    { size_t in = inputs; for (i = 0; i <= count && a->status == GF_OK; ++i) { size_t out = i < count ? hidden[i] : l->outputs; gf_dense_layer *layer = l->network.layers ? &l->network.layers[i] : NULL; if (out > SIZE_MAX/in) { gf_archive_fail(a, GF_INVALID_FORMAT); return; } doubles(a, layer ? layer->weights : NULL, in*out); doubles(a, layer ? layer->biases : NULL, out); in = out; } }
    width = l->inputs+l->outputs; gf_archive_size(a, &l->length, c.memory_size);
    for (i = 0; i < l->length && a->status == GF_OK; ++i) { /* oldest first */
        double *row = l->samples ? row_at(l, i) : NULL; doubles(a, row, l->inputs); if (!classes) { doubles(a, row ? row+l->inputs : NULL, 1); continue; }
        { size_t j, label = 0; if (!a->reading) while (label+1 < classes && row[l->inputs+label] != 1) ++label; gf_archive_size(a, &label, classes-1); if (a->reading && row) for (j = l->inputs; j < width; ++j) row[j] = j-l->inputs == label; } }
    { gf_prequential *p = &l->prequential; gf_archive_size(a, &p->length, p->window); gf_archive_size(a, &p->next, p->length == p->window ? p->window-1 : 0); doubles(a, p->errors, p->length); gf_archive_double(a, &p->sum); gf_archive_double(a, &p->sum_sq);
      if (classes) confusion(a, &p->classification); else { gf_regression_metrics *m = &p->regression; gf_archive_u64(a, &m->count); gf_archive_double(a, &m->mean_actual); gf_archive_double(a, &m->m2_actual); gf_archive_double(a, &m->sum_abs_error); gf_archive_double(a, &m->sum_sq_error); } }
    if (c.detector == GF_ONLINE_ADWIN) { (void)gf_adwin_init(&idle, .5, 5, 5, 1); gf_archive_adwin(a, l->adwin ? l->adwin : &idle); }
    else if (c.detector == GF_ONLINE_PAGE_HINKLEY) { gf_page_hinkley *p = &l->page_hinkley; gf_archive_u64(a, &p->count); gf_archive_double(a, &p->mean); gf_archive_double(a, &p->sum); gf_archive_double(a, &p->min); }
    if (classes) confusion(a, &l->last_confusion);
    gf_archive_double(a, &l->last_score); gf_archive_size(a, &l->last_tested, LIMIT); gf_archive_u64(a, &l->seen); gf_archive_u64(a, &l->learned); gf_archive_u64(a, &l->drifts); gf_archive_u64(a, &l->last_drift); gf_archive_random(a, &l->random);
    if (a->reading && (l->seen < l->length || l->last_drift > l->learned)) gf_archive_fail(a, GF_INVALID_FORMAT);
}
static const char magic[] = "GFONLN1\n";
static gf_status save(const gf_online_learner *learner, void *output, size_t capacity, size_t *written) {
    gf_archive a; gf_online_learner l = *learner; gf_status status; memset(&a, 0, sizeof a); a.out = (unsigned char *)output; a.size = capacity; TRY(gf_archive_begin(&a, magic)); walk(&a, &l); return gf_archive_end(&a, written);
}
gf_status gf_online_learner_size(const gf_online_learner *l, size_t *bytes) { return l && l->samples && bytes ? save(l, NULL, 0, bytes) : GF_INVALID_ARGUMENT; }
gf_status gf_online_learner_write(const gf_online_learner *l, void *output, size_t capacity, size_t *written) { return l && l->samples && output && written ? save(l, output, capacity, written) : GF_INVALID_ARGUMENT; }
static gf_status load(const void *input, size_t length, void *memory, size_t bytes, gf_online_learner *l, size_t *used) {
    gf_archive a; gf_status status; memset(&a, 0, sizeof a); a.reading = 1; a.in = (const unsigned char *)input; a.size = length; a.memory = (unsigned char *)memory; a.capacity = bytes; TRY(gf_archive_begin(&a, magic)); walk(&a, l); TRY(gf_archive_end(&a, NULL)); *used = a.used; return GF_OK;
}
gf_status gf_online_learner_open(const void *input, size_t length, size_t *bytes) { gf_online_learner l; return input && bytes ? load(input, length, NULL, 0, &l, bytes) : GF_INVALID_ARGUMENT; }
gf_status gf_online_learner_read(const void *input, size_t length, void *memory, size_t bytes, gf_online_learner *learner) {
    gf_online_learner l; size_t used; gf_status status; if (!input || !memory || !learner) return GF_INVALID_ARGUMENT;
    TRY(load(input, length, memory, bytes, &l, &used)); *learner = l; return GF_OK;
}
