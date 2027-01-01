/* SPDX-License-Identifier: Apache-2.0 */
/* One network training shared by several threads: every bit has to be equal. */
#include "support.h"
#include "gofast/batch_network.h"
#include "gofast/loss.h"
#include "gofast/threads.h"
enum { ROWS = 700, HELD = 650, D = 20, H = 70, G = 30, MOST = 5000 };
typedef struct { gf_dense_layer l[3]; gf_dense_network net; double values[MOST]; size_t used; } network;
static double x[(ROWS+HELD)*D], classes[(ROWS+HELD)*3], values[(ROWS+HELD)*3], weights[ROWS+HELD]; static size_t order[ROWS]; static gf_parallel pool;
static double *some(network *n, size_t count) { double *p = n->values+n->used; n->used += count; CHECK(n->used <= MOST); return p; }
static void build(network *n, int softmax, int normalized, size_t outputs) {
    static const gf_activation activations[] = {GF_TANH, GF_RELU}; size_t sizes[4], i; sizes[0] = D; sizes[1] = H; sizes[2] = G; sizes[3] = outputs; memset(n, 0, sizeof *n);
    for (i = 0; i < 3; ++i) { gf_dense_layer *l = &n->l[i]; l->inputs = sizes[i]; l->outputs = sizes[i+1]; l->activation = i < 2 ? activations[i] : softmax ? GF_SOFTMAX : GF_LINEAR; l->weights = some(n, l->inputs*l->outputs); l->biases = some(n, l->outputs); if (normalized && i < 2) { size_t j; l->gain = some(n, l->outputs); l->shift = some(n, l->outputs); for (j = 0; j < l->outputs; ++j) l->gain[j] = 1; } }
    n->net.layers = n->l; n->net.count = 3; CHECK_OK(gf_dense_initialize(&n->net, GF_INIT_AUTO, 5));
}
static size_t parameters(const network *n) { size_t a, t; CHECK_OK(gf_dense_requirements(&n->net, &a, &t)); return t-2*a; }
static gf_fit_report train(network *n, int loss, double dropout, int weighted, int held, gf_parallel *p) {
    size_t count = parameters(n), need, most; double *first = calloc(count, 8), *second = calloc(count, 8), *scratch, batch[256]; gf_optimizer o; gf_fit_config c; gf_fit_report r; memset(&c, 0, sizeof c);
    static const double levels[] = {.1, .9}; c.epochs = 3; c.batch_size = 256; c.learning_rate = .01; c.seed = 3; c.dropout = dropout; c.parallel = p; c.patience = held ? 2 : 0; CHECK_OK(gf_optimizer_init(&o, GF_OPT_ADAM, count, first, second)); o.clip_norm = .5; o.weight_decay = .01;
    CHECK_OK(gf_fit_workspace(&n->net, ROWS, 256, loss < 0 ? 3 : 1, p, &need)); CHECK_OK(gf_dense_fit_workspace(&n->net, ROWS, 256, &most)); CHECK(most <= need); scratch = malloc(need*8);
    if (loss < 0) { const double *t = n->l[2].activation == GF_SOFTMAX ? classes : values;
        if (!held) CHECK_STATUS(gf_dense_fit(&n->net, x, t, ROWS, NULL, NULL, 0, &c, &o, &r, scratch, p ? need-1 : most-1, order, ROWS), GF_BUFFER_TOO_SMALL);
        if (weighted) CHECK_OK(gf_dense_fit_weighted(&n->net, x, t, weights, ROWS, ROWS, held ? x+ROWS*D : NULL, held ? t+ROWS*3 : NULL, held ? weights+ROWS : NULL, held ? HELD : 0, held ? HELD : 0, &c, &o, NULL, &r, scratch, need, order, ROWS, batch, 256));
        else CHECK_OK(gf_dense_fit(&n->net, x, t, ROWS, held ? x+ROWS*D : NULL, held ? t+ROWS*3 : NULL, held ? HELD : 0, &c, &o, &r, scratch, need, order, ROWS));
    } else { gf_regression_loss_config l; static double one[ROWS+HELD]; size_t i; for (i = 0; i < ROWS+HELD; ++i) one[i] = values[3*i]; memset(&l, 0, sizeof l); l.kind = (gf_regression_loss_kind)loss; l.levels = levels; l.level_count = 2;
        CHECK_STATUS(gf_regression_fit(&n->net, &l, x, one, NULL, ROWS, 1, x+ROWS*D, one+ROWS, NULL, HELD, &c, &o, NULL, &r, scratch, need-1, order, ROWS), GF_BUFFER_TOO_SMALL);
        CHECK_OK(gf_regression_fit(&n->net, &l, x, one, weighted ? weights : NULL, ROWS, 1, held ? x+ROWS*D : NULL, held ? one+ROWS : NULL, held && weighted ? weights+ROWS : NULL, held ? HELD : 0, &c, &o, NULL, &r, scratch, need, order, ROWS)); }
    free(first); free(second); free(scratch); return r;
}
static void same(const network *a, const network *b, const gf_fit_report *r, const gf_fit_report *q) { CHECK(!memcmp(a->values, b->values, sizeof a->values)); CHECK(r->last_train_loss == q->last_train_loss && r->last_validation_loss == q->last_validation_loss && r->best_epoch == q->best_epoch); }
static void fits(void) {
    int softmax, normalized, drop, weighted, held, loss; static network a, b; gf_fit_report r, q;
    for (softmax = 0; softmax < 2; ++softmax) for (normalized = 0; normalized < 2; ++normalized) for (drop = 0; drop < 2; ++drop) for (weighted = 0; weighted < 2; ++weighted) for (held = 0; held < 2; ++held) {
        build(&a, softmax, normalized, 3); build(&b, softmax, normalized, 3); r = train(&a, -1, drop*.2, weighted, held, NULL); q = train(&b, -1, drop*.2, weighted, held, &pool); same(&a, &b, &r, &q); }
    for (loss = GF_LOSS_INTERVAL_SQUARED; loss <= GF_LOSS_INTERVAL_HUBER; ++loss) for (drop = 0; drop < 2; ++drop) {
        build(&a, 0, drop, 3); build(&b, 0, drop, 3); r = train(&a, loss, drop*.2, drop, 1, NULL); q = train(&b, loss, drop*.2, drop, 1, &pool); same(&a, &b, &r, &q); CHECK(r.last_train_loss < 2); }
}
static void steps(void) { /* the optimizers, one worker against the serial function, and errors */
    static network a, b; static double heavy[ROWS]; size_t need, serial, count, a_, t; double *s, *first, *second, la, lb; gf_optimizer o, q; int kind; gf_random g;
    for (kind = GF_OPT_SGD; kind <= GF_OPT_ADAM; ++kind) {
        build(&a, 1, 1, 3); build(&b, 1, 1, 3); count = parameters(&a); first = calloc(2*count, 8); second = calloc(2*count, 8); CHECK_OK(gf_optimizer_init(&o, (gf_optimizer_kind)kind, count, first, second)); CHECK_OK(gf_optimizer_init(&q, (gf_optimizer_kind)kind, count, first+count, second+count));
        CHECK_OK(gf_dense_requirements(&a.net, &a_, &serial)); CHECK_OK(gf_dense_train_parallel_workspace(&a.net, ROWS, &need)); s = malloc((need+serial)*8);
        CHECK_OK(gf_dense_train_weighted(&a.net, x, ROWS*D, classes, ROWS*3, weights, ROWS, ROWS, .1, &o, &la, s, serial)); CHECK_OK(gf_dense_train_parallel(&b.net, x, ROWS*D, classes, ROWS*3, weights, ROWS, .1, 0, NULL, &q, kind ? NULL : &pool, &lb, s, need));
        CHECK(la == lb && o.step == q.step && !memcmp(a.values, b.values, sizeof a.values) && !memcmp(first, first+count, count*8));
        gf_random_init(&g, 1);
        CHECK_STATUS(gf_dense_train_parallel(&b.net, x, ROWS*D, classes, ROWS*3, NULL, ROWS, .1, 0, NULL, &q, &pool, &lb, s, need-1), GF_BUFFER_TOO_SMALL);
        CHECK_STATUS(gf_dense_train_parallel(&b.net, x, ROWS*D-1, classes, ROWS*3, NULL, ROWS, .1, 0, NULL, &q, &pool, &lb, s, need), GF_DIMENSION_MISMATCH);
        CHECK_BAD(gf_dense_train_parallel(&b.net, x, ROWS*D, classes, ROWS*3, NULL, ROWS, .1, .5, NULL, &q, &pool, &lb, s, need)); CHECK_BAD(gf_dense_train_parallel(&b.net, x, ROWS*D, classes, ROWS*3, NULL, ROWS, 0, 0, &g, &q, &pool, &lb, s, need));
        q.parameters = 1; CHECK_BAD(gf_dense_train_parallel(&b.net, x, ROWS*D, classes, ROWS*3, NULL, ROWS, .1, 0, NULL, &q, &pool, &lb, s, need)); q.parameters = count;
        weights[3] = -1; CHECK_BAD(gf_dense_train_parallel(&b.net, x, ROWS*D, classes, ROWS*3, weights, ROWS, .1, 0, NULL, &q, &pool, &lb, s, need)); weights[3] = 1;
        classes[2000] = NAN; CHECK_BAD(gf_dense_train_parallel(&b.net, x, ROWS*D, classes, ROWS*3, NULL, ROWS, .1, 0, NULL, &q, &pool, &lb, s, need)); classes[2000] = 0;
        a = b; for (t = 0; t < 3; ++t) { a.l[t].weights = a.values+(b.l[t].weights-b.values); } /* a failed update changes nothing */
        for (t = 0; t < ROWS; ++t) heavy[t] = 1e6;
        CHECK_STATUS(gf_dense_train_parallel(&b.net, x, ROWS*D, classes, ROWS*3, heavy, ROWS, 1e308, 0, NULL, NULL, &pool, &lb, s, need), GF_OVERFLOW); CHECK(!memcmp(a.values, b.values, sizeof a.values));
        free(s); free(first); free(second); }
    CHECK_BAD(gf_dense_train_parallel_workspace(&a.net, 0, &need)); CHECK_BAD(gf_fit_workspace(&a.net, 0, 1, 1, NULL, &need)); CHECK_STATUS(gf_dense_train_parallel_workspace(&a.net, SIZE_MAX/8, &need), GF_OVERFLOW); CHECK_STATUS(gf_fit_workspace(&a.net, 5, 5, SIZE_MAX/8, NULL, &need), GF_OVERFLOW);
}
static void batches(void) { /* batch normalization */
    static network n[2]; static double state[2][2000]; gf_fit_report r[2]; int k;
    for (k = 0; k < 2; ++k) {
        gf_batchnorm norm[2]; gf_batch_layer layers[3]; gf_batch_network b; gf_batchnorm_config bc; gf_batch_fit_sizes z; gf_batch_fit_workspace w; gf_optimizer o; gf_fit_config c; size_t i, count, at = 0; double *first, *second; build(&n[k], 1, 0, 3); memset(layers, 0, sizeof layers); memset(&b, 0, sizeof b); memset(&bc, 0, sizeof bc); bc.momentum = .9; bc.epsilon = 1e-5;
        for (i = 0; i < 2; ++i) { size_t dim = i ? G : D; double *s = state[k]+at; at += 4*dim; CHECK_OK(gf_batchnorm_init(&norm[i], dim, &bc, s, s+dim, s+2*dim, s+3*dim)); layers[i].state = &norm[i]; layers[i].normalize_inputs = !i; layers[i].dropout = .1; }
        b.network = &n[k].net; b.layers = layers; b.count = 3; CHECK_OK(gf_batch_network_parameter_count(&b, &count)); first = calloc(count, 8); second = calloc(count, 8); CHECK_OK(gf_optimizer_init(&o, GF_OPT_ADAM, count, first, second));
        memset(&c, 0, sizeof c); c.epochs = 3; c.batch_size = 256; c.learning_rate = .01; c.seed = 9; c.parallel = k ? &pool : NULL; CHECK_OK(gf_batch_network_fit_sizes(&b, ROWS, 256, 3, &z));
        w.double_count = z.doubles; w.doubles = malloc(z.doubles*8); w.index_count = z.indices; w.indices = malloc(z.indices*sizeof(size_t)); w.offset_count = z.offsets; w.offsets = malloc(z.offsets*sizeof(size_t)); w.cache_count = z.caches; w.caches = malloc(z.caches*sizeof *w.caches);
        CHECK_OK(gf_batch_network_fit(&b, NULL, x, classes, weights, ROWS, 3, x+ROWS*D, classes+ROWS*3, NULL, HELD, &c, &o, NULL, &r[k], &w)); free(w.doubles); free(w.indices); free(w.offsets); free(w.caches); free(first); free(second); }
    same(&n[0], &n[1], &r[0], &r[1]); CHECK(!memcmp(state[0], state[1], sizeof state[0]));
}
int main(void) {
    size_t i, j, bytes; void *memory; gf_random g; gf_random_init(&g, 11);
    for (i = 0; i < ROWS+HELD; ++i) { double s; for (j = 0; j < D; ++j) x[i*D+j] = gf_random_normal(&g); s = x[i*D]+x[i*D+1]*x[i*D+2]; classes[i*3+(s < -.5 ? 0 : s < .5 ? 1 : 2)] = 1; for (j = 0; j < 3; ++j) values[i*3+j] = s+.1*gf_random_normal(&g)+(double)j; weights[i] = .5+gf_random_uniform(&g); }
    CHECK_OK(gf_threads_memory(4, &bytes)); memory = malloc(bytes); CHECK_OK(gf_threads_start(4, memory, bytes, &pool)); fits(); steps(); batches(); gf_threads_stop(&pool); free(memory); puts("network step tests passed"); return 0;
}
