/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/batch_network.h"
#include <math.h>
#include <string.h>

typedef struct { size_t inputs, outputs, parameters, statistics, train, predict, batch, total, offsets, caches; } fit_layout;
static gf_status layout(const gf_batch_network *net, size_t rows, size_t batch, size_t width, fit_layout *out) {
    fit_layout l; size_t i, each; gf_status status;
    if (rows < 2 || batch < 2 || !width) return GF_INVALID_ARGUMENT;
    memset(&l, 0, sizeof l);
    l.batch = batch < rows ? batch+1 : rows; /* room for a joined last row */
    status = gf_batch_network_workspace(net, l.batch, &l.train, &l.offsets, &l.caches); if (status != GF_OK) return status;
    status = gf_batch_network_parameter_count(net, &l.parameters); if (status != GF_OK) return status;
    status = gf_batch_network_predict_workspace(net, &l.predict); if (status != GF_OK) return status;
    l.inputs = net->network->layers[0].inputs; l.outputs = net->network->layers[net->count-1].outputs;
    for (i = 0; i < net->count; ++i) if (net->layers[i].state) l.statistics += 2*net->layers[i].state->dimensions;
    if (l.predict > l.train) l.train = l.predict;
    /* gradient scratch, best parameters and statistics, batch inputs, targets and weights, one output and gradient */
    if (l.inputs > SIZE_MAX-width-1) return GF_OVERFLOW;
    each = l.inputs+width+1;
    if (l.batch > SIZE_MAX/each || l.statistics > SIZE_MAX-l.parameters || l.outputs > SIZE_MAX/2 ||
        l.batch*each > SIZE_MAX-2*l.outputs || l.train > SIZE_MAX-l.batch*each-2*l.outputs ||
        l.parameters+l.statistics > SIZE_MAX-(l.train+l.batch*each+2*l.outputs)) return GF_OVERFLOW;
    l.total = l.train+l.parameters+l.statistics+l.batch*each+2*l.outputs;
    if (l.total > SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    *out = l; return GF_OK;
}
gf_status gf_batch_network_fit_sizes(const gf_batch_network *net, size_t rows, size_t batch, size_t width, gf_batch_fit_sizes *sizes) {
    fit_layout l; gf_status status;
    if (!sizes) return GF_INVALID_ARGUMENT;
    status = layout(net, rows, batch, width, &l); if (status != GF_OK) return status;
    sizes->doubles = l.total; sizes->indices = rows; sizes->offsets = l.offsets; sizes->caches = l.caches; return GF_OK;
}
static double *move(double *values, size_t n, double *store, int restore) {
    if (restore) memcpy(values, store, n*sizeof(double)); else memcpy(store, values, n*sizeof(double));
    return store+n;
}
static void checkpoint(gf_batch_network *net, double *store, int restore) {
    size_t i;
    for (i = 0; i < net->count; ++i) {
        gf_dense_layer *l = &net->network->layers[i]; gf_batchnorm *b = net->layers[i].state;
        store = move(l->weights, l->inputs*l->outputs, store, restore); store = move(l->biases, l->outputs, store, restore);
        if (b) {
            store = move(b->gain, b->dimensions, store, restore); store = move(b->shift, b->dimensions, store, restore);
            store = move(b->mean, b->dimensions, store, restore); store = move(b->variance, b->dimensions, store, restore);
        }
    }
}
static gf_status sample_loss(const gf_regression_loss_config *loss, gf_activation activation, const double *y, size_t n,
                             const double *target, size_t width, double *gradient, double *out) {
    gf_dense_builtin_loss builtin;
    if (loss) return gf_regression_loss_evaluate(loss, y, n, target, width, gradient, n, out);
    memset(&builtin, 0, sizeof builtin); builtin.output_activation = activation; builtin.targets = target; builtin.target_count = width;
    return gf_dense_builtin_batch_gradient(y, 1, n, gradient, &builtin, out);
}
static gf_status sum_weights(const double *w, size_t n, double *sum) {
    size_t i; *sum = 0;
    for (i = 0; i < n; ++i) { if (!isfinite(w[i]) || w[i] < 0) return GF_INVALID_ARGUMENT; *sum += w[i]; }
    return isfinite(*sum) ? GF_OK : GF_OVERFLOW;
}
gf_status gf_batch_network_fit(gf_batch_network *net, const gf_regression_loss_config *loss, const double *x, const double *t, const double *w,
                               size_t rows, size_t width, const double *vx, const double *vt, const double *vw, size_t vrows,
                               const gf_fit_config *cfg, gf_optimizer *opt, const gf_fit_hooks *hooks, gf_fit_report *report,
                               const gf_batch_fit_workspace *work) {
    fit_layout l; gf_fit_report r; gf_dense_builtin_loss builtin; gf_regression_loss_context custom; gf_activation activation; gf_status status;
    double *best, *bx, *bt, *bw, *y, *gradient, wsum = 0, vsum = 0, best_loss = INFINITY; size_t epoch, i, j, since = 0;
    if (!net || !x || !t || !cfg || !opt || !report || !work || !work->doubles || !work->indices || !work->offsets || !work->caches ||
        !cfg->epochs || !isfinite(cfg->learning_rate) || cfg->learning_rate <= 0 || !isfinite(cfg->min_delta) || cfg->min_delta < 0 || cfg->dropout != 0 ||
        cfg->schedule < GF_RATE_CONSTANT || cfg->schedule > GF_RATE_COSINE ||
        (cfg->schedule == GF_RATE_STEP && (!cfg->step_every || !isfinite(cfg->step_factor) || cfg->step_factor <= 0)) ||
        (vrows && (!vx || !vt)) || (cfg->patience && !vrows)) return GF_INVALID_ARGUMENT;
    status = layout(net, rows, cfg->batch_size, width, &l); if (status != GF_OK) return status;
    if (!loss && width != l.outputs) return GF_DIMENSION_MISMATCH;
    if (work->double_count < l.total || work->index_count < rows || work->offset_count < l.offsets || work->cache_count < l.caches) return GF_BUFFER_TOO_SMALL;
    if (rows > SIZE_MAX/sizeof(double)/l.inputs || rows > SIZE_MAX/sizeof(double)/width || vrows > SIZE_MAX/sizeof(double)/l.inputs || vrows > SIZE_MAX/sizeof(double)/width) return GF_OVERFLOW;
    if (w) { status = sum_weights(w, rows, &wsum); if (status != GF_OK) return status; if (wsum == 0) return GF_INVALID_ARGUMENT; }
    if (vw) { status = sum_weights(vw, vrows, &vsum); if (status != GF_OK) return status; }
    best = work->doubles+l.train; bx = best+l.parameters+l.statistics; bt = bx+l.batch*l.inputs; bw = bt+l.batch*width; y = bw+l.batch; gradient = y+l.outputs;
    activation = net->network->layers[net->count-1].activation;
    /* check the shape of the loss before anything changes */
    status = gf_batch_network_predict(net, x, l.inputs, y, l.outputs, work->doubles, l.train); if (status != GF_OK) return status;
    { double unused; status = sample_loss(loss, activation, y, l.outputs, t, width, gradient, &unused); if (status != GF_OK) return status; }
    memset(&builtin, 0, sizeof builtin); builtin.output_activation = activation; builtin.targets = bt; builtin.weights = w ? bw : NULL;
    memset(&custom, 0, sizeof custom); custom.activation = activation; custom.targets = bt; custom.targets_per_row = width; custom.weights = w ? bw : NULL;
    if (loss) custom.loss = *loss;
    memset(&r, 0, sizeof r); r.best_loss = INFINITY; r.stop = GF_FIT_EPOCHS; r.has_validation = vrows > 0; gf_random_init(&net->random, cfg->seed);
    for (epoch = 0; epoch < cfg->epochs; ++epoch) {
        double rate = cfg->learning_rate, total = 0, monitored, mean;
        if (cfg->schedule == GF_RATE_STEP) rate *= pow(cfg->step_factor, (double)(epoch/cfg->step_every));
        else if (cfg->schedule == GF_RATE_COSINE) rate *= .5*(1+cos(3.14159265358979323846*(double)epoch/(double)cfg->epochs));
        if (!isfinite(rate) || rate <= 0) return GF_OVERFLOW;
        gf_random_permutation(&net->random, work->indices, rows);
        for (i = 0; i < rows;) {
            size_t take = rows-i < cfg->batch_size ? rows-i : cfg->batch_size;
            if (rows-i == take+1) ++take;
            if (hooks && hooks->cancelled && hooks->cancelled(hooks->user)) { *report = r; return GF_CANCELLED; }
            for (j = 0; j < take; ++j) {
                size_t row = work->indices[i+j];
                memcpy(bx+j*l.inputs, x+row*l.inputs, l.inputs*sizeof(double)); memcpy(bt+j*width, t+row*width, width*sizeof(double));
                if (w) bw[j] = w[row]*((double)rows/wsum);
            }
            builtin.target_count = take*width; builtin.weight_count = custom.weight_count = w ? take : 0; custom.rows = take;
            status = gf_batch_network_train_with(net, bx, take*l.inputs, take, rate, opt, loss ? gf_regression_loss_batch_gradient : gf_dense_builtin_batch_gradient,
                loss ? (void *)&custom : (void *)&builtin, &mean, work->doubles, l.train, work->offsets, work->offset_count, work->caches, work->cache_count);
            if (status == GF_OVERFLOW && epoch) { r.stop = GF_FIT_DIVERGED; break; }
            if (status != GF_OK) return status;
            total += mean*(double)take; i += take;
        }
        if (r.stop == GF_FIT_DIVERGED) break;
        r.last_train_loss = monitored = total/(double)rows; r.last_learning_rate = rate;
        if (vrows) {
            double sum = 0;
            for (i = 0; i < vrows; ++i) {
                double one;
                status = gf_batch_network_predict(net, vx+i*l.inputs, l.inputs, y, l.outputs, work->doubles, l.train); if (status != GF_OK) return status;
                status = sample_loss(loss, activation, y, l.outputs, vt+i*width, width, gradient, &one); if (status != GF_OK) return status;
                sum += vsum > 0 ? vw[i]*one : one;
            }
            r.last_validation_loss = monitored = sum/(vsum > 0 ? vsum : (double)vrows);
        }
        if (!isfinite(monitored)) { if (!epoch) return GF_OVERFLOW; r.stop = GF_FIT_DIVERGED; break; }
        if (monitored < best_loss-cfg->min_delta) { best_loss = r.best_loss = monitored; r.best_epoch = epoch; since = 0; if (vrows) checkpoint(net, best, 0); } else ++since;
        r.epochs_completed = epoch+1;
        if (hooks && hooks->on_epoch && !hooks->on_epoch(&r, hooks->user)) { r.stop = GF_FIT_CALLBACK; break; }
        if (cfg->patience && since >= cfg->patience) { r.stop = GF_FIT_PATIENCE; break; }
    }
    if (vrows) checkpoint(net, best, 1);
    *report = r; return GF_OK;
}
