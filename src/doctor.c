/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/doctor.h"
#include "gofast/split.h"
#include <math.h>
#include <string.h>
#define TRY(call) do { status = (call); if (status != GF_OK) return status; } while (0)
#define SAMPLES 2000
const char *gf_finding_name(gf_finding_kind k) {
    static const char *const names[] = {"non-finite", "unscaled", "constant", "imbalanced", "diverged", "unstable", "stagnant", "overfitting", "not-converged", "saturated", "dead"};
    return k >= GF_FINDING_NON_FINITE && k <= GF_FINDING_DEAD ? names[k] : "unknown";
}
const char *gf_finding_hint(gf_finding_kind k) {
    static const char *const hints[] = {"fill or drop them before training", "standardize them; large inputs saturate neurons and slow training", "a feature that never changes carries no information; leave it out",
        "accuracy misleads; measure balanced accuracy or F1 and weight the classes", "lower the learning rate by 10, scale the inputs, or clip the gradients", "the learning rate is probably too high; lower it or use a schedule",
        "raise the learning rate, scale the inputs, or check that the targets depend on the inputs", "the network learns the training data by heart; dropout, a smaller network or more data help", "train for more epochs, or raise the learning rate",
        "they no longer learn; scale the inputs or lower the learning rate", "they no longer learn; lower the learning rate or use He initialization"};
    return k >= GF_FINDING_NON_FINITE && k <= GF_FINDING_DEAD ? hints[k] : "";
}
typedef struct { gf_finding *out; size_t capacity, count; } list;
static void add(list *l, gf_finding_kind kind, size_t index, size_t count, size_t total, double value, double other) {
    gf_finding f; f.kind = kind; f.index = index; f.count = count; f.total = total; f.value = value; f.other = other; if (l->count < l->capacity) l->out[l->count] = f;
    ++l->count;
}
static void check_inputs(const gf_doctor_data *d, list *l) {
    size_t i, j, bad = 0;
    for (i = 0; i < d->rows; ++i) { int finite = 1; for (j = 0; j < d->features; ++j) finite = finite && isfinite(d->inputs[i*d->features+j]); bad += !finite; }
    if (bad) add(l, GF_FINDING_NON_FINITE, 0, bad, d->rows, 0, 0);
    for (j = 0; j < d->features; ++j) {
        double mean = 0, m2 = 0, sd; size_t n = 0; for (i = 0; i < d->rows; ++i) { double v = d->inputs[i*d->features+j], delta; if (!isfinite(v)) continue; delta = v-mean; mean += delta/(double)++n; m2 += delta*(v-mean); }
        if (n < 2) continue;
        sd = sqrt(m2/(double)(n-1)); if (sd == 0) add(l, GF_FINDING_CONSTANT, j, n, d->rows, mean, 0); else if (sd > 10 || fabs(mean) > 10*fmax(sd, 1)) add(l, GF_FINDING_UNSCALED, j, n, d->rows, mean, sd);
    }
}
static void check_losses(const gf_doctor_data *d, list *l) {
    const double *e = d->train_losses, *v = d->validation_losses, *watched = v ? v : e; size_t n = d->epochs, i, ups = 0; double first = e[0], last = e[n-1], low = first, gain;
    for (i = 0; i < n; ++i) if (!isfinite(e[i])) { add(l, GF_FINDING_DIVERGED, 0, i+1, n, 0, 0); return; }
    if (n < 3) return;
    for (i = 0; i < n; ++i) low = fmin(low, e[i]);
    gain = first-low; for (i = 1; i < n; ++i) ups += e[i]-e[i-1] > .1*gain && e[i] > e[i-1]*1.05;
    if ((gain > 0 && last-low > .5*gain) || (ups >= 2 && 3*ups >= n)) add(l, GF_FINDING_UNSTABLE, 0, ups, n, last, low); else if (n >= 5 && first > 0 && (first-low)/first < .01) add(l, GF_FINDING_STAGNANT, 0, 0, n, low, first);
    if (d->best_epoch >= n) return;
    if (v && n-1-d->best_epoch >= 3) { double best = v[d->best_epoch], end = v[n-1]; if (best >= .05*first && end > 1.2*best && end-best > .25*(v[0]-best) && last < e[d->best_epoch]) add(l, GF_FINDING_OVERFITTING, d->best_epoch, 0, n, end, best); }
    if (!d->stopped_early && d->best_epoch == n-1 && n >= 5 && watched[n-5] > 0 && (watched[n-5]-watched[n-1])/watched[n-5] > .01) add(l, GF_FINDING_NOT_CONVERGED, 0, 0, n, (watched[n-5]-watched[n-1])/watched[n-5], 0);
}
/* counts holds, per hidden neuron, how often it was saturated and not zero. */
static gf_status check_neurons(const gf_doctor_data *d, list *l, double *activations, size_t na, double *counts, size_t hidden) {
    const gf_dense_network *net = d->network; size_t i, j, k, at, step = d->rows/SAMPLES > 1 ? d->rows/SAMPLES : 1, samples = 0, outputs = net->layers[net->count-1].outputs;
    memset(counts, 0, 2*hidden*sizeof *counts);
    for (i = 0; i < d->rows; i += step) {
        gf_status status = gf_dense_predict(net, d->inputs+i*d->features, d->features, activations+na, outputs, activations, na); if (status == GF_INVALID_ARGUMENT || status == GF_OVERFLOW) continue;
        if (status != GF_OK) return status;
        ++samples; for (k = at = 0; k+1 < net->count; ++k) for (j = 0; j < net->layers[k].outputs; ++j, ++at) { double a = activations[at]; gf_activation f = net->layers[k].activation; counts[2*at] += f == GF_SIGMOID ? a < .02 || a > .98 : f == GF_TANH ? fabs(a) > .98 : 0; counts[2*at+1] += a != 0; }
    }
    if (samples) for (k = at = 0; k+1 < net->count; ++k) { size_t units = net->layers[k].outputs, saturated = 0, dead = 0; for (j = 0; j < units; ++j, ++at) { saturated += counts[2*at] > .95*(double)samples; dead += net->layers[k].activation == GF_RELU && counts[2*at+1] == 0; }
        if (saturated && 4*saturated >= units) add(l, GF_FINDING_SATURATED, k, saturated, units, 0, 0);
        if (dead && 4*dead >= units) add(l, GF_FINDING_DEAD, k, dead, units, 0, 0); }
    return GF_OK;
}
gf_status gf_doctor(const gf_doctor_data *d, gf_finding *findings, size_t capacity, size_t *count, double *scratch, size_t ns) {
    list l; size_t i; gf_status status; if (!d || !count || (capacity && !findings) || (d->rows && (!d->inputs || !d->features)) || (d->epochs && !d->train_losses) || (d->classes && (d->class_count < 2 || !scratch))) return GF_INVALID_ARGUMENT;
    l.out = findings; l.capacity = capacity; l.count = 0; if (d->rows) check_inputs(d, &l);
    if (d->classes && d->rows) { size_t rare = 0; if (ns < d->class_count) return GF_BUFFER_TOO_SMALL; memset(scratch, 0, d->class_count*sizeof *scratch); for (i = 0; i < d->rows; ++i) { if (d->classes[i] >= d->class_count) return GF_INVALID_ARGUMENT; ++scratch[d->classes[i]]; } for (i = 1; i < d->class_count; ++i) if (scratch[i] < scratch[rare]) rare = i; if (scratch[rare] < (double)d->rows/(double)d->class_count/2) add(&l, GF_FINDING_IMBALANCED, rare, (size_t)scratch[rare], d->rows, 0, 0); }
    if (d->epochs) check_losses(d, &l);
    if (d->network && d->rows) { size_t p, t, hidden = 0, need; TRY(gf_dense_requirements(d->network, &p, &t)); for (i = 0; i+1 < d->network->count; ++i) hidden += d->network->layers[i].outputs;
        if (d->features != d->network->layers[0].inputs) return GF_DIMENSION_MISMATCH;
        need = p+d->network->layers[d->network->count-1].outputs+2*hidden; if (hidden) { if (!scratch) return GF_INVALID_ARGUMENT; if (ns < need) return GF_BUFFER_TOO_SMALL; TRY(check_neurons(d, &l, scratch, p, scratch+need-2*hidden, hidden)); } }
    *count = l.count; return GF_OK;
}

static gf_status restart_defaults(const gf_dense_network *net, size_t rows, const gf_restart_config *in, gf_restart_config *c) {
    if (!net || !net->count || rows < 2 || !in) return GF_INVALID_ARGUMENT;
    *c = *in; if (!c->tries) c->tries = 1;
    if (!c->epochs_per_rate) c->epochs_per_rate = 100;
    if (!c->batch_size) c->batch_size = 1;
    if (c->learning_rate == 0) c->learning_rate = .4;
    if (c->decay == 0) c->decay = .005;
    if (c->training_share == 0) c->training_share = .7;
    return c->learning_rate > 0 && isfinite(c->learning_rate) && c->decay > 0 && c->training_share > 0 && c->training_share < 1 && c->learning_rate/c->decay < 1e6 && c->best >= GF_BEST_ACCURACY && c->best <= GF_BEST_LOSS ? GF_OK : GF_INVALID_ARGUMENT;
}
gf_status gf_restart_workspace(const gf_dense_network *net, size_t rows, const gf_restart_config *config, size_t *doubles, size_t *indices) {
    gf_restart_config c; size_t p, t, w, in, out; gf_status status; if (!doubles || !indices) return GF_INVALID_ARGUMENT;
    TRY(restart_defaults(net, rows, config, &c)); TRY(gf_dense_requirements(net, &p, &t)); TRY(gf_dense_fit_workspace(net, rows, c.batch_size < rows ? c.batch_size : rows, &w)); in = net->layers[0].inputs; out = net->layers[net->count-1].outputs;
    if (rows > SIZE_MAX/64/(in+out) || w > SIZE_MAX/64 || t > SIZE_MAX/64) return GF_OVERFLOW;
    *doubles = rows*(in+out)+2*(t-2*p)+w+p+out+3*out; *indices = 4*rows+2*out; return GF_OK;
}
static gf_status score(const gf_dense_network *net, const double *x, const double *y, size_t rows, gf_best best, double *scratch, size_t p, double *out, double *tally, double *result) {
    size_t i, j, in = net->layers[0].inputs, k = net->layers[net->count-1].outputs, right = 0, present = 0; double sum = 0; gf_status status;
    if (best == GF_BEST_LOSS) { double loss; TRY(gf_dense_loss(net, x, rows*in, y, rows*k, rows, &loss, scratch, p)); *result = -loss; return GF_OK; }
    memset(tally, 0, 3*k*sizeof *tally); for (i = 0; i < rows; ++i) { size_t a = 0, b = 0; TRY(gf_dense_predict(net, x+i*in, in, out, k, scratch, p)); for (j = 1; j < k; ++j) { if (out[j] > out[a]) a = j; if (y[i*k+j] > y[i*k+b]) b = j; } right += a == b; ++tally[3*b]; ++tally[3*a+1]; tally[3*b+2] += a == b; }
    if (best == GF_BEST_ACCURACY) { *result = (double)right/(double)rows; return GF_OK; }
    for (j = 0; j < k; ++j) if (tally[3*j] > 0) { ++present; sum += best == GF_BEST_F1 ? 2*tally[3*j+2]/(tally[3*j]+tally[3*j+1]) : tally[3*j+2]/tally[3*j]; }
    *result = sum/(double)present; return GF_OK;
}
static void copy_network(const gf_dense_network *from, gf_dense_network *to) { size_t i; for (i = 0; i < from->count; ++i) { const gf_dense_layer *a = &from->layers[i]; gf_dense_layer *b = &to->layers[i]; memcpy(b->weights, a->weights, a->inputs*a->outputs*sizeof(double)); memcpy(b->biases, a->biases, a->outputs*sizeof(double)); if (a->gain) { memcpy(b->gain, a->gain, a->outputs*sizeof(double)); memcpy(b->shift, a->shift, a->outputs*sizeof(double)); } } }
gf_status gf_restart_fit(gf_dense_network *net, gf_dense_network *best, const double *inputs, const double *targets, const size_t *classes, size_t rows, const gf_restart_config *config, gf_restart_report *report, double *scratch, size_t ns, size_t *indices, size_t ni) {
    gf_restart_config c; gf_restart_report r; size_t nd, nn, p, t, w, i, j, in, k, train = 0, at, last, try_, *part, *work, *tally; double *x, *y, *first, *second, *fit, *values, *out; gf_best goal; gf_status status;
    if (!best || !inputs || (!targets && !classes) || !report || !scratch || !indices) return GF_INVALID_ARGUMENT;
    TRY(gf_restart_workspace(net, rows, config, &nd, &nn)); if (ns < nd || ni < nn) return GF_BUFFER_TOO_SMALL;
    TRY(restart_defaults(net, rows, config, &c)); TRY(gf_dense_requirements(net, &p, &t)); if (c.batch_size > rows) c.batch_size = rows;
    if (best->count != net->count || !best->layers || best->layers == net->layers) return GF_DIMENSION_MISMATCH;
    for (i = 0; i < net->count; ++i) if (best->layers[i].inputs != net->layers[i].inputs || best->layers[i].outputs != net->layers[i].outputs || (best->layers[i].gain != NULL) != (net->layers[i].gain != NULL)) return GF_DIMENSION_MISMATCH;
    in = net->layers[0].inputs; k = net->layers[net->count-1].outputs; goal = classes ? c.best : GF_BEST_LOSS; if (classes && k < 2) return GF_DIMENSION_MISMATCH;
    part = indices; work = part+rows; tally = work+rows; x = scratch; y = x+rows*in; first = y+rows*k; second = first+(t-2*p); fit = second+(t-2*p); TRY(gf_dense_fit_workspace(net, rows, c.batch_size, &w)); out = fit+w; values = out+k; /* values: p of prediction, then 3k */
    TRY(classes ? gf_stratified_split(classes, rows, k, c.training_share, c.seed, part, rows, work, rows, tally, 2*k) : gf_random_split(rows, c.training_share, c.seed, part, rows, work, rows));
    for (i = 0; i < rows; ++i) train += !part[i];
    if (train == rows || !train) return GF_INVALID_ARGUMENT;
    for (at = 0, last = train, i = 0; i < rows; ++i) { size_t to = part[i] ? last++ : at++; memcpy(x+to*in, inputs+i*in, in*sizeof *x); for (j = 0; j < k; ++j) y[to*k+j] = classes ? classes[i] == j : targets[i*k+j]; }
    memset(&r, 0, sizeof r); r.best_score = -INFINITY;
    for (try_ = 0; try_ < c.tries; ++try_) {
        gf_optimizer o; size_t round = 0; double rate; TRY(gf_dense_initialize(net, GF_INIT_AUTO, c.seed+1+try_)); TRY(gf_optimizer_init(&o, c.optimizer, t-2*p, c.optimizer == GF_OPT_SGD ? NULL : first, c.optimizer == GF_OPT_ADAM ? second : NULL)); o.weight_decay = c.weight_decay; ++r.tries;
        for (; (rate = c.learning_rate-(double)round*c.decay) > 1e-12; ++round) {
            gf_fit_config f; gf_fit_report fr; double value; if (c.should_stop && c.should_stop(c.user)) { *report = r; return GF_CANCELLED; }
            memset(&f, 0, sizeof f); f.epochs = c.epochs_per_rate; f.batch_size = c.batch_size; f.learning_rate = rate; f.dropout = c.dropout; f.seed = c.seed+1000*(try_+1)+round;
            status = gf_dense_fit(net, x, y, train, NULL, NULL, 0, &f, &o, &fr, fit, w, tally, rows); if (status == GF_OVERFLOW) break; /* diverged: the next try starts anew */
            if (status != GF_OK) return status;
            status = score(net, x+train*in, y+train*k, rows-train, goal, values, p, out, values+p, &value); if (status == GF_OVERFLOW) break;
            if (status != GF_OK) return status;
            ++r.rounds; if (value > r.best_score) { r.best_score = value; r.best_try = try_; r.best_rate = rate; copy_network(net, best); }
        }
    }
    if (goal == GF_BEST_LOSS) r.best_score = -r.best_score;
    *report = r; return r.rounds ? GF_OK : GF_OVERFLOW;
}
