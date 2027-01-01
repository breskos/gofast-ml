/* SPDX-License-Identifier: Apache-2.0 */
/* Training steps that several threads can share. */
#include "nn_internal.h"
#include <string.h>
#define MAX_TASKS 64
#define LEAST_WORK ((size_t)1 << 16) /* weights times rows */
const gf_parallel *gf_nn_worth(const gf_dense_network *net, size_t rows, const gf_parallel *parallel) {
    size_t i, work = 0; if (gf_parallel_workers(parallel) < 2) return NULL;
    for (i = 0; i < net->count; ++i) work += net->layers[i].inputs*net->layers[i].outputs;
    return work >= LEAST_WORK/rows+1 ? parallel : NULL;
}
static size_t tasks_for(const gf_parallel *parallel, size_t count) { size_t n = gf_parallel_workers(parallel); n = n < 2 ? 1 : n > MAX_TASKS/2 ? MAX_TASKS : 2*n; return n < count ? n : count; }
/* Per row: activations, their gradients, masks, gradients of gain and of
 * shift, and the loss. */
enum { PARTS = 5 };
gf_status gf_nn_step_size(const gf_dense_network *net, size_t batch, size_t *doubles) {
    size_t a, train, each; gf_status status; if (!batch || !doubles) return GF_INVALID_ARGUMENT;
    status = gf_dense_requirements(net, &a, &train); if (status != GF_OK) return status;
    if (a > (SIZE_MAX-1)/PARTS) return GF_OVERFLOW;
    each = PARTS*a+1; if (batch > SIZE_MAX/sizeof(double)/each || train-2*a > SIZE_MAX/sizeof(double)-batch*each) return GF_OVERFLOW;
    *doubles = batch*each+train-2*a; return GF_OK;
}
typedef struct {
    const gf_nn_step *s; size_t a, d, o, each, tasks, weights; double *grad, *rows; /* parameters, then batch x each */
    double scale, c1, c2; int commit; gf_status states[MAX_TASKS];
} job;
static gf_status run_row(const job *w, size_t r) {
    const gf_nn_step *s = w->s; const gf_dense_network *net = s->net; const gf_dense_layer *last = &net->layers[net->count-1]; const double *input = s->inputs+r*w->d, *out;
    double *act = w->rows+r*w->each, *delta = act+w->a, *masks = delta+w->a, *gain = masks+w->a, *shift = gain+w->a, *loss = shift+w->a, *dz; size_t i, j, k, off = w->a; gf_nn_dropout drop; gf_status status;
    drop.masks = masks; drop.drop = s->dropout; drop.stream = s->random; drop.batch = s->batch; drop.sample = r;
    status = gf_nn_forward(net, input, act, s->dropout > 0 ? &drop : NULL); if (status != GF_OK) return status;
    out = act+w->a-w->o; dz = delta+w->a-w->o; *loss = 0;
    if (s->callback) {
        memset(dz, 0, w->o*sizeof *dz); status = s->callback(r, out, w->o, dz, s->user, loss); if (status != GF_OK) return status;
        for (j = 0; j < w->o; ++j) if (!isfinite(dz[j])) return GF_OVERFLOW;
        if (!isfinite(*loss)) return GF_OVERFLOW;
    } else {
        double weight = s->weights ? s->weights[r] : 1, sum = 0;
        for (j = 0; j < w->o; ++j) {
            double y = out[j], t = s->targets[r*w->o+j], diff = y-t; if (!isfinite(t)) return GF_INVALID_ARGUMENT;
            if (last->activation == GF_SOFTMAX) { if (t > 0) sum -= t*log(y > 1e-15 ? y : 1e-15); dz[j] = diff; } else { sum += .5*diff*diff; dz[j] = diff*gf_nn_derivative(last->activation, y); }
            dz[j] *= weight;
        }
        *loss = sum*weight;
    }
    for (i = net->count; i > 0; --i) {
        const gf_dense_layer *l = &net->layers[i-1]; const double *in; double *before; off -= l->outputs; in = i == 1 ? input : act+off-l->inputs;
        if (l->gain) {
            double mean = 0, variance = 0, inv, m1 = 0, m2 = 0, *h = gain+off, *g = delta+off;
            for (j = 0; j < l->outputs; ++j) { h[j] = l->biases[j]+gf_nn_dot(l->weights+j*l->inputs, in, l->inputs); mean += h[j]; }
            mean /= (double)l->outputs; for (j = 0; j < l->outputs; ++j) { double v = h[j]-mean; variance += v*v; }
            inv = 1/sqrt(variance/(double)l->outputs+1e-5); if (!isfinite(mean) || !isfinite(variance) || !isfinite(inv)) return GF_OVERFLOW;
            for (j = 0; j < l->outputs; ++j) { h[j] = (h[j]-mean)*inv; shift[off+j] = g[j]; g[j] *= l->gain[j]; m1 += g[j]; m2 += g[j]*h[j]; }
            m1 /= (double)l->outputs; m2 /= (double)l->outputs;
            for (j = 0; j < l->outputs; ++j) { g[j] = inv*(g[j]-m1-h[j]*m2); h[j] *= shift[off+j]; }
        }
        if (i == 1) break;
        before = delta+off-l->inputs; memset(before, 0, l->inputs*sizeof *before);
        for (j = 0; j < l->outputs; ++j) { const double *row = l->weights+j*l->inputs; double g = delta[off+j]; for (k = 0; k < l->inputs; ++k) before[k] += row[k]*g; }
        for (k = 0; k < l->inputs; ++k) { double mask = s->dropout > 0 ? masks[off-l->inputs+k] : 1; before[k] = s->dropout > 0 ? mask != 0 ? before[k]*gf_nn_derivative(net->layers[i-2].activation, in[k]/mask)*mask : 0 : before[k]*gf_nn_derivative(net->layers[i-2].activation, in[k]); }
    }
    return GF_OK;
}
static void rows_task(void *context, size_t index, size_t worker) {
    job *w = (job *)context; size_t r, lo = index*w->s->batch/w->tasks, hi = (index+1)*w->s->batch/w->tasks; (void)worker; w->states[index] = GF_OK;
    for (r = lo; r < hi && w->states[index] == GF_OK; ++r) w->states[index] = run_row(w, r);
}
/* Every task has the neurons whose first weight lies in its part of all. */
static void sum_neuron(const job *w, const gf_dense_layer *l, size_t off, size_t po, size_t j, int first) {
    size_t r, k, nw = l->inputs*l->outputs; double *row = w->grad+po+j*l->inputs, bias = 0, gain = 0, shift = 0; memset(row, 0, l->inputs*sizeof *row);
    for (r = 0; r < w->s->batch; ++r) {
        const double *act = w->rows+r*w->each, *in = first ? w->s->inputs+r*w->d : act+off-l->inputs; double g = act[w->a+off+j];
        bias += g; for (k = 0; k < l->inputs; ++k) row[k] += g*in[k];
        if (l->gain) { gain += act[3*w->a+off+j]; shift += act[4*w->a+off+j]; }
    }
    w->grad[po+nw+j] = bias; if (l->gain) { w->grad[po+nw+l->outputs+j] = gain; w->grad[po+nw+2*l->outputs+j] = shift; }
}
static gf_status change_neuron(const job *w, const gf_dense_layer *l, size_t po, size_t j) {
    gf_optimizer *o = w->s->optimizer; double rate = w->s->rate, decay = o ? o->weight_decay : 0; size_t k, at = po+j*l->inputs, bias = po+l->inputs*l->outputs+j; gf_status status;
#define CHANGE(parameter, index, decay_) do { status = gf_nn_update(parameter, w->grad[index]*w->scale, rate, decay_, o, index, w->commit, w->c1, w->c2); if (status != GF_OK) return status; } while (0)
    for (k = 0; k < l->inputs; ++k) CHANGE(&l->weights[j*l->inputs+k], at+k, decay);
    CHANGE(&l->biases[j], bias, 0); if (l->gain) { CHANGE(&l->gain[j], bias+l->outputs, 0); CHANGE(&l->shift[j], bias+2*l->outputs, 0); }
#undef CHANGE
    return GF_OK;
}
static void neurons(job *w, size_t index, int change) {
    const gf_dense_network *net = w->s->net; size_t i, off = 0, po = 0, start = 0, lo = w->weights/w->tasks*index, hi = index+1 == w->tasks ? SIZE_MAX : w->weights/w->tasks*(index+1); w->states[index] = GF_OK;
    for (i = 0; i < net->count; ++i) {
        const gf_dense_layer *l = &net->layers[i]; size_t j = start >= lo ? 0 : (lo-start+l->inputs-1)/l->inputs;
        for (; j < l->outputs && start+j*l->inputs < hi; ++j) { if (!change) sum_neuron(w, l, off, po, j, !i); else if ((w->states[index] = change_neuron(w, l, po, j)) != GF_OK) return; }
        start += l->inputs*l->outputs; off += l->outputs; po += l->inputs*l->outputs+l->outputs*(l->gain ? 3 : 1);
    }
}
static void sum_task(void *context, size_t index, size_t worker) { (void)worker; neurons((job *)context, index, 0); }
static void change_task(void *context, size_t index, size_t worker) { (void)worker; neurons((job *)context, index, 1); }
static gf_status finished(const job *w) { size_t i; for (i = 0; i < w->tasks; ++i) if (w->states[i] != GF_OK) return w->states[i]; return GF_OK; }
gf_status gf_nn_step_run(const gf_nn_step *s, double *loss, double *scratch, size_t count) {
    job w; size_t i, train, need, p; double total = 0, norm = 0; const gf_parallel *parallel; gf_status status;
    status = gf_nn_step_size(s->net, s->batch, &need); if (status != GF_OK) return status;
    if (count < need) return GF_BUFFER_TOO_SMALL;
    status = gf_dense_requirements(s->net, &w.a, &train); if (status != GF_OK) return status;
    p = train-2*w.a; status = gf_nn_check_optimizer(s->optimizer, p); if (status != GF_OK) return status;
    if (s->weights) for (i = 0; i < s->batch; ++i) if (!isfinite(s->weights[i]) || s->weights[i] < 0) return GF_INVALID_ARGUMENT;
    w.s = s; w.d = s->net->layers[0].inputs; w.o = s->net->layers[s->net->count-1].outputs; w.each = PARTS*w.a+1; w.grad = scratch; w.rows = scratch+p; w.weights = 0; w.commit = 0; w.scale = 1/(double)s->batch;
    for (i = 0; i < s->net->count; ++i) w.weights += s->net->layers[i].inputs*s->net->layers[i].outputs;
    parallel = gf_nn_worth(s->net, s->batch, s->parallel);
    w.tasks = tasks_for(parallel, s->batch); gf_parallel_run(parallel, w.tasks, rows_task, &w); status = finished(&w); if (status != GF_OK) return status;
    for (i = 0; i < s->batch; ++i) total += w.rows[(i+1)*w.each-1];
    total /= (double)s->batch; if (!isfinite(total)) return GF_OVERFLOW;
    w.tasks = tasks_for(parallel, w.a); gf_parallel_run(parallel, w.tasks, sum_task, &w);
    for (i = 0; i < p; ++i) norm += w.grad[i]*w.grad[i];
    norm = sqrt(norm)/(double)s->batch; if (!isfinite(norm)) return GF_OVERFLOW;
    if (s->optimizer && s->optimizer->clip_norm > 0 && norm > s->optimizer->clip_norm) w.scale *= s->optimizer->clip_norm/norm;
    gf_nn_adam_factors(s->optimizer, &w.c1, &w.c2);
    for (; w.commit < 2; ++w.commit) { gf_parallel_run(parallel, w.tasks, change_task, &w); status = finished(&w); if (status != GF_OK) return status; }
    if (s->optimizer) ++s->optimizer->step;
    if (s->dropout > 0) gf_random_advance(s->random, (uint64_t)(w.a-w.o)*s->batch);
    *loss = total; return GF_OK;
}
typedef struct { const gf_dense_network *net; const double *inputs; size_t rows, tasks, a; double *outputs, *scratch; gf_status states[MAX_TASKS]; } output_job;
static void output_task(void *context, size_t index, size_t worker) {
    output_job *w = (output_job *)context; size_t d = w->net->layers[0].inputs, o = w->net->layers[w->net->count-1].outputs, r, hi = (index+1)*w->rows/w->tasks; double *act = w->scratch+worker*w->a; w->states[index] = GF_OK;
    for (r = index*w->rows/w->tasks; r < hi; ++r) { w->states[index] = gf_nn_forward(w->net, w->inputs+r*d, act, NULL); if (w->states[index] != GF_OK) return; memcpy(w->outputs+r*o, act+w->a-o, o*sizeof(double)); }
}
gf_status gf_nn_outputs(const gf_dense_network *net, const double *inputs, size_t rows, const gf_parallel *parallel, double *outputs, double *scratch) {
    output_job w; size_t i, train; gf_status status = gf_dense_requirements(net, &w.a, &train); if (status != GF_OK) return status;
    w.net = net; w.inputs = inputs; w.rows = rows; w.outputs = outputs; w.scratch = scratch; parallel = gf_nn_worth(net, rows, parallel); w.tasks = tasks_for(parallel, rows);
    gf_parallel_run(parallel, w.tasks, output_task, &w); for (i = 0; i < w.tasks; ++i) if (w.states[i] != GF_OK) return w.states[i];
    return GF_OK;
}
gf_status gf_dense_train_parallel_workspace(const gf_dense_network *net, size_t batch, size_t *doubles) { return gf_nn_step_size(net, batch, doubles); }
gf_status gf_dense_train_parallel(gf_dense_network *net, const double *inputs, size_t input_values, const double *targets, size_t target_values, const double *weights, size_t batch, double rate,
                                  double dropout, gf_random *random, gf_optimizer *optimizer, const gf_parallel *parallel, double *loss, double *scratch, size_t count) {
    gf_nn_step s; size_t a, train; gf_status status; if (!inputs || !targets || !batch || !loss || !scratch || !isfinite(rate) || rate <= 0 || !(dropout >= 0 && dropout < 1) || (dropout > 0 && !random)) return GF_INVALID_ARGUMENT;
    status = gf_dense_requirements(net, &a, &train); if (status != GF_OK) return status;
    if (batch > SIZE_MAX/net->layers[0].inputs || batch > SIZE_MAX/net->layers[net->count-1].outputs) return GF_OVERFLOW;
    if (input_values != batch*net->layers[0].inputs || target_values != batch*net->layers[net->count-1].outputs) return GF_DIMENSION_MISMATCH;
    memset(&s, 0, sizeof s); s.net = net; s.inputs = inputs; s.targets = targets; s.weights = weights; s.batch = batch; s.rate = rate; s.dropout = dropout; s.random = random; s.optimizer = optimizer; s.parallel = parallel;
    return gf_nn_step_run(&s, loss, scratch, count);
}
/* Scratch of an epoch training: a step, the best parameters, a batch with its
 * weights, one output with its gradient, and outputs for the validation. */
gf_status gf_fit_workspace(const gf_dense_network *net, size_t rows, size_t batch, size_t targets, const gf_parallel *parallel, size_t *doubles) {
    size_t step, a, train, d, o, workers = gf_parallel_workers(parallel), block = workers > 1 ? GF_NN_OUTPUT_ROWS : 1; double total; gf_status status; if (!rows || !batch || !targets || !doubles) return GF_INVALID_ARGUMENT;
    if (batch > rows) batch = rows;
    status = gf_nn_step_size(net, batch, &step); if (status != GF_OK) return status;
    status = gf_dense_requirements(net, &a, &train); if (status != GF_OK) return status;
    d = net->layers[0].inputs; o = net->layers[net->count-1].outputs; total = (double)step+(double)train+(double)batch*((double)d+(double)targets+1)+((double)block+1)*(double)o+(double)workers*(double)a;
    if (total > (double)(SIZE_MAX/32)) return GF_OVERFLOW;
    *doubles = step+train-2*a+batch*(d+targets+1)+(block+1)*o+workers*a; return GF_OK;
}
