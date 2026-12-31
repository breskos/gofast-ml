/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/service.h"
#include <math.h>
#include <string.h>
#define TRY(call) do { status = (call); if (status != GF_OK) return status; } while (0)

static gf_status shape(const gf_service_model *m, size_t *inputs, size_t *outputs) {
    size_t p, t; gf_status status;
    if (!!m->network == !!m->forest) return GF_INVALID_ARGUMENT;
    if (m->network) {
        TRY(gf_dense_requirements(m->network, &p, &t));
        *inputs = m->network->layers[0].inputs; *outputs = m->network->layers[m->network->count-1].outputs;
    } else {
        const gf_hoeffding_config *c = &m->forest->config.tree;
        if (!m->forest->members || !m->forest->count) return GF_INVALID_ARGUMENT;
        *inputs = c->features; *outputs = c->task == GF_HOEFFDING_CLASSIFICATION ? c->classes : 1;
    }
    return GF_OK;
}
static gf_status same_shape(const gf_service_model *a, const gf_service_model *b) {
    size_t i, p, t; gf_status status;
    if (!a->network != !b->network || !a->forest != !b->forest) return GF_DIMENSION_MISMATCH;
    if (a->forest) return a->forest == b->forest ? GF_INVALID_ARGUMENT : GF_OK; /* the copy checks the rest */
    if (a->network == b->network) return GF_INVALID_ARGUMENT;
    TRY(gf_dense_requirements(b->network, &p, &t));
    if (a->network->count != b->network->count) return GF_DIMENSION_MISMATCH;
    for (i = 0; i < a->network->count; ++i) {
        const gf_dense_layer *x = &a->network->layers[i], *y = &b->network->layers[i];
        if (x->inputs != y->inputs || x->outputs != y->outputs || x->activation != y->activation || !x->gain != !y->gain) return GF_DIMENSION_MISMATCH;
    }
    return GF_OK;
}
static gf_status copy_model(const gf_service_model *to, const gf_service_model *from) {
    size_t i;
    if (from->forest) return gf_hoeffding_forest_copy(to->forest, from->forest);
    for (i = 0; i < from->network->count; ++i) {
        const gf_dense_layer *s = &from->network->layers[i]; gf_dense_layer *d = &to->network->layers[i];
        memcpy(d->weights, s->weights, s->inputs*s->outputs*sizeof(double)); memcpy(d->biases, s->biases, s->outputs*sizeof(double));
        if (s->gain) { memcpy(d->gain, s->gain, s->outputs*sizeof(double)); memcpy(d->shift, s->shift, s->outputs*sizeof(double)); }
    }
    return GF_OK;
}
static int all_finite(const double *v, size_t n) { size_t i; for (i = 0; i < n; ++i) if (!isfinite(v[i])) return 0; return 1; }
static int model_finite(const gf_service_model *m) {
    size_t i;
    if (m->network) for (i = 0; i < m->network->count; ++i) {
        const gf_dense_layer *l = &m->network->layers[i];
        if (!all_finite(l->weights, l->inputs*l->outputs) || !all_finite(l->biases, l->outputs) ||
            (l->gain && (!all_finite(l->gain, l->outputs) || !all_finite(l->shift, l->outputs)))) return 0;
    }
    return 1;
}
/* scratch needs the workspace of the model. */
static gf_status run_model(const gf_service_model *m, const double *x, size_t n, double *y, size_t k, double *scratch, size_t count) {
    return m->forest ? gf_hoeffding_forest_predict(m->forest, x, n, y, k, scratch, count) : gf_dense_predict(m->network, x, n, y, k, scratch, count);
}
gf_status gf_service_workspace(const gf_service_config *c, const gf_service_parts *p, size_t *doubles) {
    size_t inputs, outputs, need, pred, train; gf_status status;
    if (!c || !p || !doubles || !p->replay) return GF_INVALID_ARGUMENT;
    TRY(shape(&p->live, &inputs, &outputs));
    if (p->live.network) {
        TRY(gf_event_replay_train_workspace(p->live.network, p->replay, c->replay_batch, &need)); TRY(gf_dense_requirements(p->live.network, &pred, &train));
    } else { pred = outputs; need = 0; }
    /* a scaled input, a target and an output next to the prediction */
    if (pred > SIZE_MAX-inputs || pred+inputs > SIZE_MAX-2*outputs) return GF_OVERFLOW;
    pred += inputs+2*outputs; if (need < pred) need = pred;
    if (need > SIZE_MAX/sizeof(double)-inputs-2*outputs) return GF_OVERFLOW;
    *doubles = need+inputs+2*outputs; return GF_OK;
}
static void reset_optimizer(gf_optimizer *o) {
    if (!o) return;
    if (o->kind != GF_OPT_SGD) memset(o->first, 0, o->parameters*sizeof(double));
    if (o->kind == GF_OPT_ADAM) memset(o->second, 0, o->parameters*sizeof(double));
    o->step = 0;
}
static int higher_is_better(gf_event_metric m) { return m == GF_EVENT_ACCURACY || m == GF_EVENT_R2; }
gf_status gf_service_init(gf_service *service, const gf_service_config *c, const gf_service_parts *p, double now) {
    gf_service s; gf_random random; size_t i, inputs, outputs, need, pred, train; int accepted; double z, rate; gf_event_value_stats values = {0, 0, 0}; const double *a, *b; gf_status status;
    if (!service || !c || !p || !p->pending || !p->replay || p->replay == p->holdout || !isfinite(now) || (p->page_hinkley && p->adwin) ||
        (c->task != GF_SERVICE_REGRESSION && c->task != GF_SERVICE_CLASSIFICATION) || !isfinite(c->tolerance) || c->tolerance < 0 ||
        !isfinite(c->clip_norm) || c->clip_norm < 0 || !(c->epsilon >= 0 && c->epsilon < 1) || (c->epsilon > 0 && c->task != GF_SERVICE_CLASSIFICATION) ||
        !c->input_offsets != !c->input_factors || !c->input_min != !c->input_max || (!p->history && p->history_capacity) ||
        !isfinite(c->target_offset) || !isfinite(c->target_factor) || (c->target_factor != 0 && c->task != GF_SERVICE_REGRESSION)) return GF_INVALID_ARGUMENT;
    TRY(shape(&p->live, &inputs, &outputs)); TRY(same_shape(&p->live, &p->shadow)); TRY(gf_service_workspace(c, p, &need));
    if (p->live.network) {
        if (!c->steps || !isfinite(c->learning_rate) || c->learning_rate <= 0) return GF_INVALID_ARGUMENT;
        TRY(gf_dense_requirements(p->live.network, &pred, &train));
        if (p->optimizer && p->optimizer->parameters != train-2*pred) return GF_DIMENSION_MISMATCH;
    } else if (p->optimizer || (c->task == GF_SERVICE_CLASSIFICATION) != (p->live.forest->config.tree.task == GF_HOEFFDING_CLASSIFICATION)) return GF_INVALID_ARGUMENT;
    if (c->task == GF_SERVICE_CLASSIFICATION ? outputs < 2 || c->metric != GF_EVENT_ACCURACY : outputs != 1 || c->metric < GF_EVENT_MAE || c->metric > GF_EVENT_R2) return GF_INVALID_ARGUMENT;
    if (p->pending->inputs != inputs || p->pending->outputs != outputs || p->replay->inputs != inputs || p->replay->outputs != outputs ||
        (p->holdout && (p->holdout->inputs != inputs || p->holdout->outputs != outputs)) || (p->anomaly && p->anomaly->dimensions != inputs)) return GF_DIMENSION_MISMATCH;
    status = gf_pending_get(p->pending, 0, now, &a, &b); if (status != GF_OK && status != GF_END) return status;
    if (p->holdout ? c->holdout_every < 2 || !c->minimum_holdout || c->minimum_holdout > p->holdout->capacity : c->holdout_every || c->minimum_holdout) return GF_INVALID_ARGUMENT;
    if (c->task == GF_SERVICE_REGRESSION) TRY(gf_event_value_check(&values, &c->value_filter, c->value_filter.min_value, 0, &accepted, &z));
    memset(&s, 0, sizeof s);
    if (p->page_hinkley || p->adwin) TRY(gf_event_drift_rate(&s.drift_state, &c->drift, 1, &rate));
    if (p->prequential && (!p->prequential->errors || p->prequential->classification.classes != (c->task == GF_SERVICE_CLASSIFICATION ? outputs : 0))) return GF_DIMENSION_MISMATCH;
    for (i = 0; i < inputs; ++i) if ((c->input_offsets && (!isfinite(c->input_offsets[i]) || !isfinite(c->input_factors[i]) || c->input_factors[i] == 0)) ||
        (c->input_min && !(c->input_min[i] <= c->input_max[i]))) return GF_INVALID_ARGUMENT;
    for (i = 0; i < p->history_capacity; ++i) TRY(same_shape(&p->live, &p->history[i].model));
    TRY(copy_model(&p->shadow, &p->live));
    s.config = *c; s.parts = *p; s.inputs = inputs; s.outputs = outputs; s.live.model = p->live; s.live.number = 1; s.live.score = NAN;
    gf_random_init(&random, c->seed); { uint64_t first = gf_random_next(&random); gf_random_seed(&s.explore, first, gf_random_next(&random)); }
    p->replay->random = random; if (p->optimizer) p->optimizer->clip_norm = c->clip_norm;
    *service = s; return GF_OK;
}
static int in_use(const gf_service *s, uint64_t id) {
    const double *a, *b;
    return gf_event_replay_get(s->parts.replay, id, &a, &b) == GF_OK || (s->parts.holdout && gf_event_replay_get(s->parts.holdout, id, &a, &b) == GF_OK);
}
uint64_t gf_service_next_id(gf_service *s) { return ++s->next_id; }
gf_status gf_service_predict(gf_service *s, uint64_t id, double now, const double *x, size_t n, double *out, size_t no,
                             gf_service_prediction *prediction, double *scratch, size_t ns) {
    gf_service_prediction p; const double *a, *b; double *scaled; size_t i, need, best = 0, expired; int evicted; uint64_t old; gf_status status;
    if (!s || !s->inputs || !x || !out || !prediction || !scratch) return GF_INVALID_ARGUMENT;
    if (n != s->inputs || no != s->outputs) return GF_DIMENSION_MISMATCH;
    if (!all_finite(x, n)) return GF_INVALID_ARGUMENT;
    TRY(gf_service_workspace(&s->config, &s->parts, &need)); if (ns < need) return GF_BUFFER_TOO_SMALL;
    if (s->config.input_min) for (i = 0; i < n; ++i) if (x[i] < s->config.input_min[i] || x[i] > s->config.input_max[i]) return GF_END;
    TRY(gf_pending_expire(s->parts.pending, now, &expired)); s->stats.expired += expired;
    if (in_use(s, id) || gf_pending_get(s->parts.pending, id, now, &a, &b) == GF_OK) return GF_INVALID_ARGUMENT;
    scaled = scratch;
    for (i = 0; i < n; ++i) { scaled[i] = s->config.input_offsets ? (x[i]-s->config.input_offsets[i])*s->config.input_factors[i] : x[i]; if (!isfinite(scaled[i])) return GF_OVERFLOW; }
    TRY(run_model(&s->parts.live, scaled, n, out, no, scratch+n, ns-n));
    memset(&p, 0, sizeof p); p.version = s->live.number; p.anomaly = NAN; p.value = NAN;
    if (s->parts.anomaly) {
        double score, limit; status = gf_hst_score(s->parts.anomaly, x, n, &score);
        if (status == GF_OK) { TRY(gf_hst_threshold(s->parts.anomaly, &limit)); p.anomaly = score; p.anomalous = score > limit; s->stats.anomalies += (uint64_t)p.anomalous; }
        else if (status != GF_END) return status;
        TRY(gf_hst_learn(s->parts.anomaly, x, n));
    }
    if (s->config.task == GF_SERVICE_CLASSIFICATION) {
        for (i = 1; i < no; ++i) if (out[i] > out[best]) best = i;
        p.label = best;
        if (s->config.epsilon > 0 && gf_random_uniform(&s->explore) < s->config.epsilon) {
            size_t other = (size_t)gf_random_below(&s->explore, no-1); p.label = other+(other >= best); p.explored = 1;
        }
    } else p.value = s->config.target_factor != 0 ? out[0]/s->config.target_factor+s->config.target_offset : out[0];
    TRY(gf_pending_add(s->parts.pending, id, now, scaled, n, out, no, &evicted, &old)); s->stats.evicted += (uint64_t)evicted;
    if (id > s->next_id) s->next_id = id;
    *prediction = p; return GF_OK;
}
/* The metric of a model on the holdout, in the units of the model. */
static gf_status holdout_score(const gf_service *s, const gf_service_model *m, double *scratch, size_t ns, double *score) {
    const gf_event_replay *h = s->parts.holdout; size_t i, j, right = 0, stride = s->inputs+s->outputs; gf_regression_metrics r; double *y = scratch; gf_status status;
    memset(&r, 0, sizeof r);
    for (i = 0; i < h->length; ++i) {
        const double *x = h->data+i*stride, *t = x+s->inputs; size_t a = 0, b = 0;
        TRY(run_model(m, x, s->inputs, y, s->outputs, scratch+s->outputs, ns-s->outputs));
        if (s->config.task == GF_SERVICE_REGRESSION) { TRY(gf_regression_add(&r, t[0], y[0])); continue; }
        for (j = 1; j < s->outputs; ++j) { if (t[j] > t[a]) a = j; if (y[j] > y[b]) b = j; }
        right += a == b;
    }
    switch (s->config.metric) {
    case GF_EVENT_MAE: *score = gf_regression_mae(&r); break;
    case GF_EVENT_RMSE: *score = gf_regression_rmse(&r); break;
    case GF_EVENT_R2: *score = gf_regression_r2(&r); break;
    default: *score = (double)right/(double)h->length;
    }
    return GF_OK;
}
static double model_score(const gf_service *s, const gf_service_model *m, double *scratch, size_t ns) {
    double score = NAN; gf_status status = s->reference ? s->reference(m, s->reference_user, &score) : holdout_score(s, m, scratch, ns, &score);
    return status == GF_OK ? score : NAN;
}
static gf_status guard(gf_service *s, gf_guard_result *result, double *scratch, size_t ns) {
    gf_guard_result r; size_t i; uint64_t discarded; int ok; gf_status status;
    discarded = s->updates_since_check; s->updates_since_check = 0; r.candidate_score = r.live_score = NAN; ok = model_finite(&s->parts.shadow);
    if (ok && (s->reference || (s->parts.holdout && s->parts.holdout->length >= s->config.minimum_holdout))) {
        double slack; r.candidate_score = model_score(s, &s->parts.shadow, scratch, ns); r.live_score = model_score(s, &s->parts.live, scratch, ns);
        slack = s->config.tolerance*fabs(r.live_score);
        ok = !isnan(r.candidate_score) && (isnan(r.live_score) || (higher_is_better(s->config.metric) ? r.candidate_score >= r.live_score-slack : r.candidate_score <= r.live_score+slack));
    }
    if (ok) {
        gf_service_version *v = NULL;
        if (s->parts.history_capacity) { /* keep the version that goes */
            if (s->history_length == s->parts.history_capacity) {
                gf_service_version first = s->parts.history[0]; for (i = 1; i < s->history_length; ++i) s->parts.history[i-1] = s->parts.history[i];
                s->parts.history[s->history_length-1] = first;
            } else ++s->history_length;
            v = &s->parts.history[s->history_length-1]; TRY(copy_model(&v->model, &s->parts.live)); v->number = s->live.number; v->score = s->live.score; v->updates = s->live.updates;
        }
        TRY(copy_model(&s->parts.live, &s->parts.shadow)); ++s->live.number; s->live.score = r.candidate_score; s->live.updates = s->stats.updates; ++s->stats.published;
        if (s->config.on_publish) s->config.on_publish(&s->live, s->config.user);
    } else {
        gf_service_rejection e; TRY(copy_model(&s->parts.shadow, &s->parts.live)); reset_optimizer(s->parts.optimizer); ++s->stats.rollbacks;
        e.live = s->live.number; e.discarded = discarded; e.score = r.candidate_score; e.baseline = r.live_score; if (s->config.on_rejection) s->config.on_rejection(&e, s->config.user);
    }
    r.published = ok; *result = r; return GF_OK;
}
gf_status gf_service_publish(gf_service *s, gf_guard_result *result, double *scratch, size_t ns) {
    size_t need; gf_status status;
    if (!s || !s->inputs || !result || !scratch) return GF_INVALID_ARGUMENT;
    TRY(gf_service_workspace(&s->config, &s->parts, &need)); if (ns < need) return GF_BUFFER_TOO_SMALL;
    return guard(s, result, scratch, ns);
}
gf_status gf_service_rollback(gf_service *s) {
    gf_service_version *v; gf_status status;
    if (!s || !s->inputs) return GF_INVALID_ARGUMENT;
    if (!s->history_length) return GF_END;
    v = &s->parts.history[s->history_length-1]; TRY(copy_model(&s->parts.live, &v->model)); TRY(copy_model(&s->parts.shadow, &v->model)); reset_optimizer(s->parts.optimizer);
    s->live.number = v->number; s->live.score = v->score; s->live.updates = v->updates; --s->history_length; s->updates_since_check = 0; ++s->stats.rollbacks; return GF_OK;
}
gf_status gf_service_reference(gf_service *s, gf_service_score score, void *user) {
    if (!s || !s->inputs) return GF_INVALID_ARGUMENT;
    s->reference = score; s->reference_user = score ? user : NULL; return GF_OK;
}
gf_status gf_service_learning_rate(const gf_service *s, double *rate) {
    if (!s || !rate) return GF_INVALID_ARGUMENT;
    if (!s->parts.page_hinkley && !s->parts.adwin) { *rate = s->config.learning_rate; return GF_OK; }
    return gf_event_drift_rate(&s->drift_state, &s->config.drift, s->config.learning_rate > 0 ? s->config.learning_rate : 1, rate);
}
static gf_status detect(gf_service *s, double error, gf_service_update *u) {
    int hit = 0; size_t keep = s->config.replay_batch+1; gf_status status;
    if (s->parts.page_hinkley) TRY(gf_page_hinkley_add(s->parts.page_hinkley, error, &hit));
    else if (s->parts.adwin) { TRY(gf_adwin_add(s->parts.adwin, error, &hit)); hit = hit && s->parts.adwin->change > 0; keep = s->parts.adwin->width > SIZE_MAX ? SIZE_MAX : (size_t)s->parts.adwin->width; }
    if (!hit) return GF_OK;
    TRY(gf_event_drift_detected(&s->drift_state, &s->config.drift, s->parts.replay, keep, s->stats.feedback, s->config.task == GF_SERVICE_REGRESSION ? &s->values : NULL,
        s->config.task == GF_SERVICE_REGRESSION ? &s->config.value_filter : NULL, &u->forgotten, &u->drift_reported));
    u->drift_detected = 1;
    if (u->drift_reported) {
        gf_service_drift e; ++s->stats.drifts; e.feedback = s->stats.feedback; e.kept = s->parts.replay->length; e.forgotten = u->forgotten;
        TRY(gf_service_learning_rate(s, &e.learning_rate)); if (s->config.on_drift) s->config.on_drift(&e, s->config.user);
    }
    return GF_OK;
}
static gf_status train(gf_service *s, uint64_t id, const double *x, size_t label, double target, gf_service_update *u, double *scratch, size_t ns) {
    gf_status status;
    if (s->parts.shadow.forest) TRY(gf_hoeffding_forest_learn(s->parts.shadow.forest, x, s->inputs, label, target, 1, NULL, 0, NULL));
    else {
        gf_optimizer sgd; gf_optimizer *o = s->parts.optimizer; size_t p, t;
        if (!o) { TRY(gf_dense_requirements(s->parts.shadow.network, &p, &t)); TRY(gf_optimizer_init(&sgd, GF_OPT_SGD, t-2*p, NULL, NULL)); sgd.clip_norm = s->config.clip_norm; o = &sgd; }
        TRY(gf_service_learning_rate(s, &u->learning_rate));
        status = gf_event_replay_train(s->parts.replay, id, s->parts.shadow.network, o, s->config.replay_batch, s->config.steps, u->learning_rate, &u->loss, scratch, ns);
        if (status == GF_OVERFLOW) { u->skipped = 1; ++s->stats.skipped; } else if (status != GF_OK) return status;
    }
    ++s->stats.updates; ++s->updates_since_check;
    if (s->parts.page_hinkley || s->parts.adwin) TRY(gf_event_drift_completed(&s->drift_state, &s->config.drift));
    if (s->config.publish_every && s->updates_since_check >= s->config.publish_every) {
        gf_guard_result g; TRY(guard(s, &g, scratch, ns)); u->published = g.published; u->rejected = !g.published; u->candidate_score = g.candidate_score; u->live_score = g.live_score;
    }
    return GF_OK;
}
gf_status gf_service_feedback(gf_service *s, uint64_t id, double now, size_t label, double value, gf_service_update *update, double *scratch, size_t ns) {
    gf_service_update u; const double *x, *old, *parked = NULL; double *input, *target, *work, scaled = 0; size_t need, i, expired; int in_replay, in_holdout = 0, unused, was; uint64_t gone; gf_status status;
    if (!s || !s->inputs || !update || !scratch || (s->config.task == GF_SERVICE_CLASSIFICATION ? label >= s->outputs : !isfinite(value))) return GF_INVALID_ARGUMENT;
    TRY(gf_service_workspace(&s->config, &s->parts, &need)); if (ns < need) return GF_BUFFER_TOO_SMALL;
    input = scratch; target = input+s->inputs; work = target+2*s->outputs; ns -= s->inputs+2*s->outputs;
    memset(&u, 0, sizeof u); u.version = s->live.number; u.z_score = u.candidate_score = u.live_score = NAN;
    in_replay = gf_event_replay_get(s->parts.replay, id, &x, &old) == GF_OK;
    if (!in_replay && s->parts.holdout) in_holdout = gf_event_replay_get(s->parts.holdout, id, &x, &old) == GF_OK;
    u.corrected = in_replay || in_holdout;
    if (!u.corrected) { TRY(gf_pending_expire(s->parts.pending, now, &expired)); s->stats.expired += expired; TRY(gf_pending_get(s->parts.pending, id, now, &x, &parked)); }
    memcpy(input, x, s->inputs*sizeof(double));
    if (s->config.task == GF_SERVICE_CLASSIFICATION) for (i = 0; i < s->outputs; ++i) target[i] = i == label;
    else { scaled = s->config.target_factor != 0 ? (value-s->config.target_offset)*s->config.target_factor : value; if (!isfinite(scaled)) return GF_OVERFLOW; target[0] = scaled; }
    u.accepted = 1;
    if (s->config.task == GF_SERVICE_REGRESSION) TRY(gf_event_value_check(&s->values, &s->config.value_filter, value, !u.corrected, &u.accepted, &u.z_score));
    if (u.accepted && s->config.check) u.accepted = s->config.check(input, target, s->config.user) != 0;
    if (!u.accepted) { ++s->stats.rejected; *update = u; return GF_OK; }
    if (u.corrected) {
        TRY(gf_event_replay_put(in_replay ? s->parts.replay : s->parts.holdout, id, input, s->inputs, target, s->outputs, &unused, &was, &gone)); ++s->stats.corrections; u.holdout = in_holdout;
        if (in_replay) TRY(train(s, id, input, label, scaled, &u, work, ns));
        u.version = s->live.number; *update = u; return GF_OK;
    }
    memcpy(target+s->outputs, parked, s->outputs*sizeof(double)); parked = target+s->outputs; TRY(gf_pending_remove(s->parts.pending, id, now));
    if (s->config.task == GF_SERVICE_CLASSIFICATION) {
        size_t best = 0; for (i = 1; i < s->outputs; ++i) if (parked[i] > parked[best]) best = i;
        u.error = best != label; if (s->parts.prequential) TRY(gf_prequential_add_class(s->parts.prequential, label, best, &u.error));
        ++s->stats.feedback; TRY(detect(s, u.error, &u));
    } else {
        double raw = s->config.target_factor != 0 ? parked[0]/s->config.target_factor+s->config.target_offset : parked[0];
        u.error = fabs(raw-value); if (s->parts.prequential) TRY(gf_prequential_add_regression(s->parts.prequential, value, raw, &u.error));
        ++s->stats.feedback; TRY(detect(s, fabs(scaled-parked[0]), &u));
    }
    u.holdout = s->parts.holdout && s->stats.feedback%s->config.holdout_every == 0;
    TRY(gf_event_replay_put(u.holdout ? s->parts.holdout : s->parts.replay, id, input, s->inputs, target, s->outputs, &unused, &was, &gone));
    if (!u.holdout) TRY(train(s, id, input, label, scaled, &u, work, ns));
    u.version = s->live.number; *update = u; return GF_OK;
}
/* The event format needs a holdout; without one an empty view of the replay stands in. */
static const gf_event_replay *holdout_of(const gf_service *s, gf_event_replay *empty) {
    if (s->parts.holdout) return s->parts.holdout;
    *empty = *s->parts.replay; empty->length = empty->next = 0; return empty;
}
gf_status gf_service_state_size(const gf_service *s, double now, size_t *bytes) {
    gf_event_replay empty; if (!s || !s->inputs) return GF_INVALID_ARGUMENT;
    return gf_event_state_size(s->parts.pending, s->parts.replay, holdout_of(s, &empty), s->stats.feedback, &s->values, now, bytes);
}
gf_status gf_service_state_write(const gf_service *s, double now, void *output, size_t capacity, size_t *written) {
    gf_event_replay empty; if (!s || !s->inputs) return GF_INVALID_ARGUMENT;
    return gf_event_state_write(s->parts.pending, s->parts.replay, holdout_of(s, &empty), s->stats.feedback, &s->values, now, output, capacity, written);
}
static void raise_id(gf_service *s, const gf_event_replay *r) { size_t i; for (i = 0; r && i < r->length; ++i) if (r->slots[i].id > s->next_id) s->next_id = r->slots[i].id; }
gf_status gf_service_state_read(gf_service *s, const void *input, size_t length, double now, double elapsed) {
    gf_event_replay empty; gf_event_value_stats values; uint64_t feedback; size_t i; gf_status status;
    if (!s || !s->inputs) return GF_INVALID_ARGUMENT;
    (void)holdout_of(s, &empty);
    if (!s->parts.holdout) { /* the view shares the memory of the replay: refuse holdout samples */
        if (!input || length < 56) return GF_INVALID_FORMAT;
        for (i = 48; i < 56; ++i) if (((const unsigned char *)input)[i]) return GF_DIMENSION_MISMATCH;
    }
    TRY(gf_event_state_read(input, length, now, elapsed, s->parts.pending, s->parts.replay, s->parts.holdout ? s->parts.holdout : &empty, &feedback, &values));
    s->stats.feedback = feedback; s->values = values; raise_id(s, s->parts.replay); raise_id(s, s->parts.holdout);
    for (i = 0; i < s->parts.pending->capacity; ++i) if (s->parts.pending->slots[i].active && s->parts.pending->slots[i].id > s->next_id) s->next_id = s->parts.pending->slots[i].id;
    return GF_OK;
}
