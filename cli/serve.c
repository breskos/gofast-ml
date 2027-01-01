/* SPDX-License-Identifier: Apache-2.0 */
/* Predictions over HTTP/1.1. Several threads answer requests; the model and the
 * history are read by all of them at once, and changed by one. For machines
 * that you trust: there is no encryption and no login; put a proxy in front. */
#define _POSIX_C_SOURCE 200809L
#include "cli.h"
#include "gofast/service.h"
#include <arpa/inet.h>
#include <errno.h>
#include <math.h>
#include <netinet/in.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#define MAX_BODY ((size_t)8 << 20)
#define MAX_HEAD 16384
#define KEPT 3 /* earlier versions, in memory and as snapshots */
/* A signal writes to a pipe that all threads watch, and nobody reads. */
static int wake[2]; static void on_signal(int s) { int kept = errno; (void)s; if (write(wake[1], "", 1) < 0) {} errno = kept; }
typedef struct { gf_dense_network net; gf_dense_layer *layers; double *values; gf_hoeffding_forest *forest; } copy;
typedef struct {
    model_file file; pthread_rwlock_t lock; pthread_mutex_t count; int listening; size_t n; gf_records_history history; void *history_memory; int has_history;
    int learn; gf_auto_member *member; gf_service service; gf_service_config config; copy shadow, previous[KEPT]; gf_service_version versions[KEPT]; gf_pending_events pending; gf_event_replay replay, holdout; gf_prequential prequential; gf_page_hinkley drift; gf_optimizer optimizer; size_t work_count; const char *save, *state, *snapshots; double started, saved_at;
    int anomaly; gf_hst hst; double share; size_t served;
} server;
/* What a thread needs to answer a request. */
typedef struct { server *s; pthread_t thread; double *scratch, *scores, *phi, *features, *encoded, *work; gf_records_prediction last; } answerer;
static void prepare(answerer *w, server *s) { const gf_records_model *m = &s->file.model; w->s = s; w->scratch = need(s->n, sizeof(double)); w->scores = need(m->label_count+1, sizeof(double)); w->phi = need(m->group_count, sizeof(double)); w->features = need(m->model.features, sizeof(double)); if (s->learn) { w->encoded = need(s->member->width+m->label_count+1, sizeof(double)); w->work = need(s->work_count, sizeof(double)); } }
static void discard(answerer *w) { free(w->scratch); free(w->scores); free(w->phi); free(w->features); free(w->encoded); free(w->work); }
/* Predictions that learn or look for anomalies change the server. */
static void lock_for_prediction(server *s) { if (s->learn || s->anomaly) pthread_rwlock_wrlock(&s->lock); else pthread_rwlock_rdlock(&s->lock); }
static double now_unix(void) { struct timeval t; gettimeofday(&t, NULL); return (double)t.tv_sec+1e-6*(double)t.tv_usec; }
static void clone(const gf_dense_network *from, copy *to) { size_t i, n = 0, at = 0; for (i = 0; i < from->count; ++i) n += from->layers[i].outputs*(from->layers[i].inputs+3); to->layers = need(from->count, sizeof *to->layers); to->values = need(n, sizeof(double)); to->net.layers = to->layers; to->net.count = from->count; for (i = 0; i < from->count; ++i) { const gf_dense_layer *a = &from->layers[i]; gf_dense_layer *b = &to->layers[i]; *b = *a; b->weights = to->values+at; at += a->inputs*a->outputs; b->biases = to->values+at; at += a->outputs; if (a->gain) { b->gain = to->values+at; at += a->outputs; b->shift = to->values+at; at += a->outputs; } } }
/* A forest with memory of its own and the state of another. */
static int clone_forest(const gf_hoeffding_forest *from, copy *to) {
    gf_hoeffding_member *members; gf_hoeffding_storage s; size_t n; memset(&s, 0, sizeof s); if (gf_hoeffding_forest_requirements(&from->config, &n, &s) != GF_OK) return 0;
    members = need(n, sizeof *members); s.nodes = need(s.node_count, sizeof *s.nodes); s.leaves = need(s.leaf_count, sizeof *s.leaves); s.histograms = need(s.histogram_count, sizeof *s.histograms); s.doubles = need(s.double_count, sizeof *s.doubles); s.indices = need(s.index_count, sizeof *s.indices); to->forest = need(1, sizeof *to->forest);
    return gf_hoeffding_forest_init(to->forest, &from->config, members, n, &s) == GF_OK && gf_hoeffding_forest_copy(to->forest, from) == GF_OK;
}
/* The caller holds the lock. */
static void save_state(server *s) { size_t n; void *data; if (!s->state || gf_service_state_size(&s->service, now_unix(), &n) != GF_OK) return; data = need(n, 1); if (gf_service_state_write(&s->service, now_unix(), data, n, &n) == GF_OK) write_all(s->state, data, n); free(data); s->saved_at = seconds(); }
static void published(const gf_service_version *v, void *user) { server *s = user; fprintf(stderr, "version %llu is live, score %.4g\n", (unsigned long long)v->number, v->score); if (s->save) write_model(s->save, &s->file.model, NULL);
    if (s->snapshots) { size_t n = strlen(s->snapshots)+40; char *path = need(n, 1); snprintf(path, n, "%s/model-%06llu.gf", s->snapshots, (unsigned long long)v->number); write_model(path, &s->file.model, NULL); if (v->number > KEPT) { snprintf(path, n, "%s/model-%06llu.gf", s->snapshots, (unsigned long long)(v->number-KEPT-1)); remove(path); } free(path); } }
static int start_learning(server *s, size_t holdout) {
    gf_records_model *m = &s->file.model; gf_auto_member *e = &m->model.members[0]; size_t in = e->width, out, p = 0, t = 0, i, need_count; int forest = e->learner == GF_AUTO_FOREST; gf_service_parts parts; const size_t waiting = 10000, memory = 5000;
    if (m->model.member_count != 1 || (e->learner != GF_AUTO_NETWORK && !forest)) return fail("-learn needs a network or a forest; train one with: gofast train data.csv -target ... -learner forest");
    if (m->derived_count) return fail("-learn does not support time series");
    out = m->label_count ? m->label_count : 1; if (!forest && gf_dense_requirements(&e->network, &p, &t) != GF_OK) return fail("the network cannot learn");
    s->member = e;
    if (forest) { int ok = clone_forest(e->forest, &s->shadow); for (i = 0; i < KEPT; ++i) { ok = ok && clone_forest(e->forest, &s->previous[i]); s->versions[i].model.forest = s->previous[i].forest; } if (!ok) return fail("the forest cannot be copied"); }
    else { clone(&e->network, &s->shadow); for (i = 0; i < KEPT; ++i) { clone(&e->network, &s->previous[i]); s->versions[i].model.network = &s->previous[i].net; } }
    if (gf_pending_init(&s->pending, waiting, in, out, 7*86400., need(waiting, sizeof(gf_pending_slot)), waiting, need(waiting*(in+out), sizeof(double)), waiting*(in+out)) != GF_OK || gf_event_replay_init(&s->replay, memory, in, out, need(memory, sizeof(gf_replay_slot)), memory, need(memory*(in+out), sizeof(double)), memory*(in+out), 0) != GF_OK || gf_event_replay_init(&s->holdout, holdout, in, out, need(holdout, sizeof(gf_replay_slot)), holdout, need(holdout*(in+out), sizeof(double)), holdout*(in+out), 0) != GF_OK) return fail("the event memory cannot be created");
    gf_prequential_init(&s->prequential, need(500, sizeof(double)), 500, m->label_count, m->label_count ? need(out*out, sizeof(uint64_t)) : NULL, m->label_count ? out*out : 0); gf_page_hinkley_init(&s->drift); if (!forest) gf_optimizer_init(&s->optimizer, GF_OPT_ADAM, t-2*p, need(t-2*p, sizeof(double)), need(t-2*p, sizeof(double)));
    memset(&s->config, 0, sizeof s->config); s->config.task = m->label_count ? GF_SERVICE_CLASSIFICATION : GF_SERVICE_REGRESSION; s->config.metric = m->label_count ? GF_EVENT_ACCURACY : GF_EVENT_RMSE; s->config.replay_batch = 32; s->config.steps = 1; s->config.learning_rate = .001; s->config.clip_norm = 5; s->config.publish_every = 50; s->config.tolerance = .02; s->config.holdout_every = 10; s->config.minimum_holdout = holdout < 20 ? holdout : 20; s->config.value_filter.z_limit = 8; s->config.value_filter.warmup = 100; s->config.drift.boost_updates = 500; s->config.drift.multiplier = 3; s->config.drift.cooldown = 1000; s->config.seed = 1; s->config.on_publish = published; s->config.user = s; if (!m->label_count && !forest) { s->config.target_offset = e->target_mean; s->config.target_factor = 1/e->target_scale; }
    memset(&parts, 0, sizeof parts); if (forest) { parts.live.forest = e->forest; parts.shadow.forest = s->shadow.forest; } else { parts.live.network = &e->network; parts.shadow.network = &s->shadow.net; parts.optimizer = &s->optimizer; } parts.pending = &s->pending; parts.replay = &s->replay; parts.holdout = &s->holdout; parts.prequential = &s->prequential; parts.page_hinkley = forest ? NULL : &s->drift; /* a forest finds drifts itself */ parts.history = s->versions; parts.history_capacity = KEPT;
    if (gf_service_workspace(&s->config, &parts, &need_count) != GF_OK) return fail("the service cannot be created");
    s->work_count = need_count; if (gf_service_init(&s->service, &s->config, &parts, now_unix()) != GF_OK) return fail("the service cannot be created");
    if (s->state) { FILE *f = fopen(s->state, "rb"); if (f) { size_t n; char *data; fclose(f); data = read_all(s->state, &n); if (!data || gf_service_state_read(&s->service, data, n, now_unix(), 0) != GF_OK) return fail("%s does not belong to this model, or it is damaged", s->state); free(data); fprintf(stderr, "continued with the state %s\n", s->state); } } s->saved_at = seconds(); return 0;
}
static void put_number(buffer *b, double v) { if (isfinite(v)) put(b, "%.10g", v); else put(b, "null"); }
static char *text_for(const server *s, const gf_text_span *cells, size_t *nt) { *nt = gf_records_text_scratch(cells, s->file.model.field_count); return need(*nt, 1); }
static int number_of(const char *t, uint64_t *id) { char *end; unsigned long long v; if (!*t || *t == '-') return 0; errno = 0; v = strtoull(t, &end, 10); if (*end || errno || !v) return 0; *id = v; return 1; }
static int predict_one(answerer *w, const gf_records_history *h, const gf_text_span *cells, int single, const char *body, size_t size, buffer *b) {
    server *s = w->s; gf_records_model *m = &s->file.model; gf_records_prediction p; size_t nt, i; char *text = text_for(s, cells, &nt); gf_status status = gf_records_predict(m, h, cells, m->field_count, w->scores, m->label_count ? m->label_count : 1, &p, w->scratch, s->n, text, nt); if (status != GF_OK) { put(b, "{\"error\": \"%s\"}", status == GF_INVALID_FORMAT ? "a value does not have the kind its column had in training" : gf_status_string(status)); free(text); return 0; }
    put(b, "{"); if (m->label_count) { put(b, "\"label\": "); put_json(b, p.label.data, p.label.length); put(b, ", \"scores\": {"); for (i = 0; i < m->label_count; ++i) { if (i) put(b, ", "); put_json(b, m->labels[i].data, m->labels[i].length); put(b, ": %.6g", w->scores[i]); } put(b, "}"); } else { put(b, "\"value\": "); put_number(b, p.value); if (p.has_interval) { put(b, ", \"low\": "); put_number(b, p.low); put(b, ", \"high\": "); put_number(b, p.high); } }
    if (s->learn || s->anomaly) gf_records_features(m, h, cells, m->field_count, w->features, m->model.features, w->scratch, s->n, text, nt);
    if (s->learn) { gf_service_prediction q; uint64_t id = 0; char given[32]; size_t in = s->member->width; if (!(single && json_value(body, size, "id", given, sizeof given) && number_of(given, &id))) id = gf_service_next_id(&s->service); gf_auto_member_encode(s->member, w->features, m->model.features, w->encoded, in); status = gf_service_predict(&s->service, id, now_unix(), w->encoded, in, w->encoded+in, m->label_count ? m->label_count : 1, &q, w->work, s->work_count); if (status == GF_OK) put(b, ", \"id\": \"%llu\", \"version\": %llu", (unsigned long long)id, (unsigned long long)q.version); else put(b, ", \"warning\": \"the id is in use or too many predictions wait for feedback\""); }
    if (s->anomaly) { double score, bound; for (i = 0; i < m->model.features; ++i) if (!isfinite(w->features[i])) w->features[i] = 0; if (gf_hst_score(&s->hst, w->features, m->model.features, &score) == GF_OK && gf_hst_threshold(&s->hst, &bound) == GF_OK) put(b, ", \"anomaly\": %.4g, \"anomalous\": %s", score, score > bound ? "true" : "false"); gf_hst_learn(&s->hst, w->features, m->model.features); }
    put(b, "}"); free(text); w->last = p; pthread_mutex_lock(&s->count); ++s->served; pthread_mutex_unlock(&s->count); return 1;
}
static int explain_one(answerer *w, const gf_text_span *cells, buffer *b) {
    server *s = w->s; gf_records_model *m = &s->file.model; gf_records_prediction p; gf_auto_explanation e; size_t nt, i; char *text = text_for(s, cells, &nt); const gf_records_history *h = s->has_history ? &s->history : NULL; if (gf_records_predict(m, h, cells, m->field_count, w->scores, m->label_count ? m->label_count : 1, &p, w->scratch, s->n, text, nt) != GF_OK || gf_records_explain(m, h, cells, m->field_count, p.class_index, &e, w->phi, m->group_count, w->scratch, s->n, text, nt) != GF_OK) { put(b, "{\"error\": \"a value does not have the kind its column had in training\"}"); free(text); return 0; }
    put(b, "{"); if (m->label_count) { put(b, "\"label\": "); put_json(b, p.label.data, p.label.length); put(b, ", "); } put(b, "\"scale\": \"%s\", \"base\": %.8g, \"value\": %.8g, \"exact\": %s, \"contributions\": [", m->label_count ? "probability" : "value", e.base, e.value, e.exact ? "true" : "false"); for (i = 0; i < m->group_count; ++i) { char name[200]; gf_records_group_name(m, i, name, sizeof name); put(b, "%s{\"column\": ", i ? ", " : ""); put_json(b, name, strlen(name)); put(b, ", \"value\": %.6g}", w->phi[i]); } put(b, "]}"); free(text); return 1;
}
static void describe(const server *s, buffer *b) {
    const gf_records_model *m = &s->file.model; static const char *const learners[] = {"linear","trees","network","ensemble","forest"}; size_t i; put(b, "{\"task\": \"%s\", \"target\": ", m->label_count ? "classification" : "regression"); put_json(b, m->names[m->target].data, m->names[m->target].length); put(b, ", \"learner\": \"%s\", \"labels\": [", m->model.member_count > 1 ? "ensemble" : learners[m->model.members[0].learner]); for (i = 0; i < m->label_count; ++i) { if (i) put(b, ", "); put_json(b, m->labels[i].data, m->labels[i].length); }
    put(b, "], \"columns\": ["); for (i = 0; i < m->input_count; ++i) { const gf_records_input *in = &m->inputs[i]; put(b, "%s{\"name\": ", i ? ", " : ""); put_json(b, m->names[in->field].data, m->names[in->field].length); put(b, ", \"kind\": \"%s\", \"encoding\": \"%s\"}", gf_schema_kind_name(in->schema.kind), gf_records_encoding_name(in->encoding)); } put(b, "]}");
}
static int answer(answerer *w, const char *method, const char *path, const char *body, size_t size, buffer *b) { /* the HTTP status */
    server *s = w->s; gf_records_model *m = &s->file.model; int post = !strcmp(method, "POST"); json_records r; size_t i; int status = 200, good = 1;
    static const char *const known[] = {"/predict","/explain","/observe","/forecast","/feedback"};
    if (!strcmp(path, "/health") || !strcmp(path, "/model") || !strcmp(path, "/stats")) { if (strcmp(method, "GET")) { put(b, "{\"error\": \"use GET\"}"); return 405; } if (path[1] == 'h') put(b, "{\"status\": \"ok\"}"); else if (path[1] == 'm') describe(s, b); else { pthread_rwlock_rdlock(&s->lock); pthread_mutex_lock(&s->count); put(b, "{\"served\": %zu, \"uptime_seconds\": %.0f", s->served, seconds()-s->started); pthread_mutex_unlock(&s->count); if (s->learn) { const gf_service_stats *t = &s->service.stats; put(b, ", \"version\": %llu, \"feedback\": %llu, \"corrections\": %llu, \"refused\": %llu, \"updates\": %llu, \"published\": %llu, \"drifts\": %llu, \"pending\": %zu", (unsigned long long)s->service.live.number, (unsigned long long)t->feedback, (unsigned long long)t->corrections, (unsigned long long)t->rejected, (unsigned long long)t->updates, (unsigned long long)t->published, (unsigned long long)t->drifts, s->pending.count); if (s->member->forest) put(b, ", \"trees_replaced\": %llu", (unsigned long long)s->member->forest->replaced); } pthread_rwlock_unlock(&s->lock); put(b, "}"); } return 200; }
    for (i = 0; i < 5 && strcmp(path, known[i]); ++i) {}
    if (i == 5) { put(b, "{\"error\": \"not found; try /predict, /explain, /model, /stats or /health\"}"); return 404; }
    if (!post) { put(b, "{\"error\": \"use POST\"}"); return 405; }
    if (!strcmp(path, "/feedback")) {
        char id_text[32], value[256]; uint64_t id; size_t label = 0; double y = 0; gf_service_update u; gf_status g; if (!s->learn) { put(b, "{\"error\": \"start the server with -learn\"}"); return 409; }
        if (!json_value(body, size, "id", id_text, sizeof id_text) || !number_of(id_text, &id) || !json_value(body, size, m->label_count ? "label" : "value", value, sizeof value)) { put(b, "{\"error\": \"feedback needs an id and a %s\"}", m->label_count ? "label" : "value"); return 400; }
        if (m->label_count) { for (; label < m->label_count && !(m->labels[label].length == strlen(value) && !memcmp(m->labels[label].data, value, strlen(value))); ++label) {} if (label == m->label_count) { put(b, "{\"error\": \"the model does not know this label\"}"); return 400; } } else if (gf_parse_float(value, strlen(value), &y) != GF_OK) { put(b, "{\"error\": \"the value is not a number\"}"); return 400; }
        pthread_rwlock_wrlock(&s->lock); g = gf_service_feedback(&s->service, id, now_unix(), label, y, &u, w->work, s->work_count); if (g == GF_OK && u.published) save_state(s); pthread_rwlock_unlock(&s->lock); if (g == GF_END) { put(b, "{\"error\": \"unknown or expired id\"}"); return 404; } if (g != GF_OK) { put(b, "{\"error\": \"%s\"}", gf_status_string(g)); return 400; }
        put(b, "{\"accepted\": %s, \"corrected\": %s, \"published\": %s, \"drift\": %s, \"version\": %llu}", u.accepted ? "true" : "false", u.corrected ? "true" : "false", u.published ? "true" : "false", u.drift_reported ? "true" : "false", (unsigned long long)u.version); return 200;
    }
    if (!parse_records(body, size, m, &r)) { put(b, "{\"error\": "); put_json(b, r.error, strlen(r.error)); put(b, "}"); free(r.cells); free(r.text); return 400; }
    if (!strcmp(path, "/observe") || !strcmp(path, "/forecast")) {
        if (!s->has_history) { put(b, "{\"error\": \"this model has no earlier values\"}"); status = 409; }
        else if (path[1] == 'o') { size_t added = 0, series; pthread_rwlock_wrlock(&s->lock); for (i = 0; i < r.rows; ++i) { double y; const gf_text_span *c = r.cells+i*m->field_count; if (gf_records_target(m, c, m->field_count, &y) == GF_OK && gf_records_history_add(&s->history, m, c, m->field_count, y) == GF_OK) ++added; } series = s->history.used; pthread_rwlock_unlock(&s->lock); put(b, "{\"added\": %zu, \"series\": %zu}", added, series); if (added < r.rows) status = 400; }
        else { size_t n; void *memory; gf_records_history h; gf_records_history_memory(m, s->history.entities, &n); memory = need(n, 1); gf_records_history_init(&h, m, s->history.entities, memory, n); pthread_rwlock_rdlock(&s->lock); h.used = s->history.used; memcpy(h.keys, s->history.keys, h.used*sizeof *h.keys); memcpy(h.counts, s->history.counts, h.used*sizeof *h.counts); memcpy(h.first, s->history.first, h.used*sizeof *h.first); memcpy(h.times, s->history.times, h.used*h.rows*sizeof(double)); memcpy(h.values, s->history.values, h.used*h.rows*h.sources*sizeof(double)); pthread_rwlock_unlock(&s->lock); put(b, "{\"predictions\": ["); for (i = 0; i < r.rows; ++i) { const gf_text_span *c = r.cells+i*m->field_count; if (i) put(b, ", "); { int done; lock_for_prediction(s); done = predict_one(w, &h, c, 0, body, size, b); pthread_rwlock_unlock(&s->lock); if (done) gf_records_history_add(&h, m, c, m->field_count, m->label_count ? (double)w->last.class_index : w->last.value); } } put(b, "]}"); free(memory); }
    } else { int explain = path[1] == 'e'; if (r.batch) put(b, explain ? "{\"explanations\": [" : "{\"predictions\": ["); for (i = 0; i < r.rows; ++i) { const gf_text_span *c = r.cells+i*m->field_count; if (i) put(b, ", "); if (explain) { pthread_rwlock_rdlock(&s->lock); good = explain_one(w, c, b); } else { lock_for_prediction(s); good = predict_one(w, s->has_history ? &s->history : NULL, c, !r.batch, body, size, b); } pthread_rwlock_unlock(&s->lock); } if (r.batch) put(b, "]}"); else if (!good) status = 400; }
    free(r.cells); free(r.text); return status;
}
static const char *header(const char *head, const char *name) { size_t n = strlen(name); const char *p = strstr(head, "\r\n"); while (p && p[2]) { size_t i; p += 2; for (i = 0; i < n && p[i] && (p[i] | 32) == name[i]; ++i) {} if (i == n && p[n] == ':') { p += n+1; while (*p == ' ' || *p == '\t') ++p; return p; } p = strstr(p, "\r\n"); } return NULL; }
static void send_all(int fd, const char *data, size_t n) { while (n) { ssize_t k = send(fd, data, n, 0); if (k <= 0) { if (k < 0 && errno == EINTR) continue; return; } data += k; n -= (size_t)k; } }
static void respond(int fd, int status, const buffer *b) { char head[256]; const char *reason = status == 200 ? "OK" : status == 400 ? "Bad Request" : status == 404 ? "Not Found" : status == 405 ? "Method Not Allowed" : status == 409 ? "Conflict" : status == 413 ? "Content Too Large" : "Error"; int n = snprintf(head, sizeof head, "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n", status, reason, b->length+1); send_all(fd, head, (size_t)n); send_all(fd, b->text ? b->text : "", b->length); send_all(fd, "\n", 1); }
static void handle(answerer *w, int fd) {
    char *head = need(MAX_HEAD+1, 1), *body = NULL, *end, method[8], path[256]; size_t used = 0, length = 0, have; buffer b = {NULL,0,0}; int status = 400; const char *value; double deadline = seconds()+30;
    for (;;) { ssize_t k = recv(fd, head+used, MAX_HEAD-used, 0); if (k <= 0 || seconds() > deadline) goto done; used += (size_t)k; head[used] = 0; if ((end = strstr(head, "\r\n\r\n"))) break; if (used == MAX_HEAD) { put(&b, "{\"error\": \"the header is too long\"}"); respond(fd, 400, &b); goto done; } }
    if (sscanf(head, "%7s %255s HTTP/1.", method, path) != 2) { put(&b, "{\"error\": \"not an HTTP request\"}"); respond(fd, 400, &b); goto done; }
    { char *query = strchr(path, '?'); if (query) *query = 0; } *end = 0; if ((value = header(head, "content-length"))) { char *stop; unsigned long long v = strtoull(value, &stop, 10); if (stop == value || v > MAX_BODY) { put(&b, "{\"error\": \"the request is too large\"}"); respond(fd, 413, &b); goto done; } length = (size_t)v; } else if (header(head, "transfer-encoding")) { put(&b, "{\"error\": \"send a Content-Length\"}"); respond(fd, 400, &b); goto done; }
    if ((value = header(head, "expect")) && !strncmp(value, "100", 3)) send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n", 25);
    end += 4; have = used-(size_t)(end-head); if (have > length) have = length; body = need(length+1, 1); memcpy(body, end, have); while (have < length) { ssize_t k = recv(fd, body+have, length-have, 0); if (k <= 0 || seconds() > deadline) goto done; have += (size_t)k; }
    status = answer(w, method, path, body, length, &b); respond(fd, status, &b); done: free(head); free(body); free(b.text);
}
static void *answer_all(void *argument) {
    answerer *w = argument; server *s = w->s;
    for (;;) {
        struct timeval wait = {5, 0}; fd_set ready; int client, found; FD_ZERO(&ready); FD_SET(s->listening, &ready); FD_SET(wake[0], &ready); found = select((s->listening > wake[0] ? s->listening : wake[0])+1, &ready, NULL, NULL, &wait); if (found > 0 && FD_ISSET(wake[0], &ready)) return NULL;
        if (found > 0 && (client = accept(s->listening, NULL, NULL)) >= 0) {
            int flags = fcntl(client, F_GETFL); if (flags >= 0) fcntl(client, F_SETFL, flags & ~O_NONBLOCK); /* some systems hand it down */
            wait.tv_sec = 10; wait.tv_usec = 0; setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, &wait, sizeof wait); setsockopt(client, SOL_SOCKET, SO_SNDTIMEO, &wait, sizeof wait); handle(w, client); close(client); }
        if (s->state) { pthread_rwlock_wrlock(&s->lock); if (seconds()-s->saved_at > 30) save_state(s); pthread_rwlock_unlock(&s->lock); } }
}
int command_serve(int argc, char **argv) {
    const char *path, *addr = "127.0.0.1:8080", *history = NULL, *comma = ","; static server s; size_t holdout = 500, threads = 8, running = 0, i; answerer *workers; const option o[] = {{"addr",'s',&addr,"address to listen on (127.0.0.1:8080)"},{"learn",'b',&s.learn,"keep learning from POST /feedback; needs a network or a forest"},{"holdout",'z',&holdout,"with -learn: samples that guard every new version (500)"},{"save",'s',&s.save,"with -learn: write every new version to this model file"},{"snapshots",'s',&s.snapshots,"with -learn: folder for a file per version; the last four stay"},{"state",'s',&s.state,"with -learn: keep pending predictions and the replay buffer in this file"},{"anomaly",'d',&s.share,"flag about this share of the records as unusual, e.g. 0.01"},{"history",'s',&history,"time series: CSV file with the latest known rows"},{"threads",'z',&threads,"requests answered at the same time (8)"},{"comma",'s',&comma,"field delimiter of that file"}};
    struct sockaddr_in a; struct sigaction action; int fd, yes = 1, status = parse_args(argc, argv, o, sizeof o/sizeof *o, "serve <model.gf> [options]", &path, 1); char host[64]; const char *colon; long port; gf_records_model *m = &s.file.model;
    if (status) return status == -2 ? 0 : 2;
    colon = strrchr(addr, ':'); if (!colon || (size_t)(colon-addr) >= sizeof host || (port = strtol(colon+1, NULL, 10)) < 0 || port > 65535) return fail("-addr needs host:port");
    memcpy(host, addr, (size_t)(colon-addr)); host[colon-addr] = 0; if (read_model(path, &s.file)) return 2;
    if (!threads || threads > 256) return fail("-threads has to be 1 to 256");
    free(scratch_for(m, &s.n)); s.started = seconds(); if (pthread_rwlock_init(&s.lock, NULL) || pthread_mutex_init(&s.count, NULL)) return fail("the system has no locks left");
    if (m->derived_count) { size_t n; gf_records_history_memory(m, 10000, &n); s.history_memory = need(n, 1); gf_records_history_init(&s.history, m, 10000, s.history_memory, n); s.has_history = 1; if (history) { csv_table t; gf_text_span *cells; double y; if (read_csv(history, *comma, &t) || align_table(&t, m, 1, &cells)) return 2; for (i = 0; i < t.rows; ++i) if (gf_records_target(m, cells+i*m->field_count, m->field_count, &y) != GF_OK || gf_records_history_add(&s.history, m, cells+i*m->field_count, m->field_count, y) != GF_OK) return fail("%s: line %zu cannot be used", history, t.lines[i]); free(cells); free_table(&t); } }
    if (s.learn && (!holdout || start_learning(&s, holdout))) return holdout ? 2 : fail("-holdout has to be positive");
    if (s.share != 0) { gf_hst_config c; size_t d, k, u; memset(&c, 0, sizeof c); c.share = s.share; if (gf_hst_workspace(m->model.features, &c, &d, &k, &u) != GF_OK || gf_hst_init(&s.hst, m->model.features, &c, need(d, sizeof(double)), d, need(k, sizeof(uint32_t)), k, need(u, sizeof(uint32_t)), u) != GF_OK) return fail("-anomaly needs a share between 0 and 1"); s.anomaly = 1; }
    memset(&a, 0, sizeof a); a.sin_family = AF_INET; a.sin_port = htons((uint16_t)port); if (!host[0]) a.sin_addr.s_addr = htonl(INADDR_ANY); else if (inet_pton(AF_INET, !strcmp(host, "localhost") ? "127.0.0.1" : host, &a.sin_addr) != 1) return fail("\"%s\" is not an IPv4 address", host);
    fd = socket(AF_INET, SOCK_STREAM, 0); if (fd < 0) return fail("socket: %s", strerror(errno)); setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof yes); if (bind(fd, (struct sockaddr *)&a, sizeof a) || listen(fd, 64)) return fail("%s: %s", addr, strerror(errno));
    if (pipe(wake)) return fail("pipe: %s", strerror(errno));
    memset(&action, 0, sizeof action); action.sa_handler = on_signal; sigaction(SIGINT, &action, NULL); sigaction(SIGTERM, &action, NULL); action.sa_handler = SIG_IGN; sigaction(SIGPIPE, &action, NULL);
    { struct sockaddr_in real; socklen_t n = sizeof real; if (!getsockname(fd, (struct sockaddr *)&real, &n)) port = ntohs(real.sin_port); } { buffer line_ = {NULL,0,0}; put(&line_, "serving %s on http://%s:%ld\n", path, host[0] ? host : "0.0.0.0", port); fwrite(line_.text, 1, line_.length, stderr); free(line_.text); } /* in one piece, for scripts that wait for it */
    s.listening = fd; fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) | O_NONBLOCK); /* another thread may take the connection first */
    workers = need(threads, sizeof *workers); for (i = 0; i < threads; ++i) prepare(&workers[i], &s);
    for (i = 1; i < threads; ++i) { if (pthread_create(&workers[i].thread, NULL, answer_all, &workers[i])) break; ++running; }
    answer_all(&workers[0]); for (i = 1; i <= running; ++i) pthread_join(workers[i].thread, NULL);
    for (i = 0; i < threads; ++i) discard(&workers[i]);
    free(workers);
    close(fd); save_state(&s); fprintf(stderr, "stopped after %zu predictions\n", s.served); return 0;
}
