/* SPDX-License-Identifier: Apache-2.0 */
/* The online service with networks and forests against reference runs. */
#include "support.h"
#include "gofast/service.h"
#define N 900
typedef struct { gf_dense_layer layers[3]; gf_dense_network net; double values[128]; } network;
static void build(network *n, size_t outputs) {
    size_t sizes[4] = {3,5,4,0}, i; double *at = n->values; sizes[3] = outputs; memset(n,0,sizeof *n);
    for (i = 0; i < 3; ++i) { gf_dense_layer *l = &n->layers[i]; l->inputs = sizes[i]; l->outputs = sizes[i+1]; l->activation = i < 2 ? GF_TANH : outputs == 1 ? GF_LINEAR : GF_SOFTMAX; l->weights = at; at += l->inputs*l->outputs; l->biases = at; at += l->outputs; }
    n->net.layers = n->layers; n->net.count = 3;
}
typedef struct { gf_hoeffding_forest forest; gf_hoeffding_member *members; gf_hoeffding_storage s; } forest;
static void grow(forest *f) {
    gf_hoeffding_forest_config c; size_t n; memset(&c,0,sizeof c); c.tree.features = c.tree.classes = 3; c.tree.grace = 40; c.tree.delta = 1e-2; c.tree.max_leaves = 30; c.trees = 3; c.seed = 2;
    CHECK_OK(gf_hoeffding_forest_requirements(&c,&n,&f->s)); f->members = malloc(n*sizeof *f->members); f->s.nodes = malloc(f->s.node_count*sizeof *f->s.nodes); f->s.leaves = malloc(f->s.leaf_count*sizeof *f->s.leaves);
    f->s.histograms = malloc(f->s.histogram_count*sizeof *f->s.histograms); f->s.doubles = malloc(f->s.double_count*sizeof(double)); f->s.indices = malloc(f->s.index_count*sizeof(size_t)); CHECK_OK(gf_hoeffding_forest_init(&f->forest,&c,f->members,n,&f->s));
}
static int published, rejections, drifts;
static void on_publish(const gf_service_version *v, void *u) { (void)u; CHECK(v->number > 1); ++published; }
static void on_rejection(const gf_service_rejection *r, void *u) { (void)u; CHECK(r->discarded); ++rejections; }
static void on_drift(const gf_service_drift *d, void *u) { (void)u; CHECK(d->learning_rate > 0); ++drifts; }
int main(void) {
    static const double offsets[] = {0,50,0}, factors[] = {1,.1,1}; fixture f = fixture_open("tests/fixtures/service.txt"); double *x = fixture_get(&f,"x",3*N), *y = fixture_get(&f,"y",N); size_t *cls = fixture_indices(&f,"classes",N), c, i, k;
    for (c = 0; c < 3; ++c) {
        static const char *const logs[] = {"class.log","value.log","forest.log"}, *const totals[] = {"class.stats","value.stats","forest.stats"}; size_t outputs = c == 1 ? 1 : 3, nd, ni, nm, need;
        network nets[5]; forest forests[5]; gf_service_version history[3]; gf_pending_slot pslots[8]; double pdata[8*6], rdata[200*6], hdata[40*6], errors[500], *scratch, *storage = NULL; gf_replay_slot rslots[200], hslots[40]; uint64_t cells[9]; uint32_t *dims = NULL, *mass = NULL;
        gf_pending_events pending; gf_event_replay replay, holdout; gf_prequential preq; static gf_adwin adwin; gf_hst detector; gf_hst_config hc = {5,4,50,.05,0}; gf_service_config cfg; gf_service_parts parts; gf_service s; const double *want = fixture_get(&f,logs[c],SIZE_MAX), *stats; double now = 1000, out[3];
        memset(&cfg,0,sizeof cfg); memset(&parts,0,sizeof parts);
        for (i = 0; i < 5; ++i) { gf_service_model *m = i == 0 ? &parts.live : i == 1 ? &parts.shadow : &history[i-2].model; m->network = NULL; m->forest = NULL; if (c == 2) { grow(&forests[i]); m->forest = &forests[i].forest; } else { build(&nets[i],outputs); CHECK_OK(gf_dense_initialize(&nets[i].net,GF_INIT_AUTO,7)); m->network = &nets[i].net; } }
        CHECK_OK(gf_pending_init(&pending,8,3,outputs,20,pslots,8,pdata,48)); CHECK_OK(gf_event_replay_init(&replay,200,3,outputs,rslots,200,rdata,1200,0)); CHECK_OK(gf_event_replay_init(&holdout,40,3,outputs,hslots,40,hdata,240,0));
        CHECK_OK(gf_prequential_init(&preq,errors,500,c == 1 ? 0 : 3,c == 1 ? NULL : cells,c == 1 ? 0 : 9)); CHECK_OK(gf_adwin_init(&adwin,.002,5,5,1));
        cfg.task = c == 1 ? GF_SERVICE_REGRESSION : GF_SERVICE_CLASSIFICATION; cfg.metric = c == 1 ? GF_EVENT_RMSE : GF_EVENT_ACCURACY; cfg.replay_batch = 6; cfg.steps = 1; cfg.learning_rate = .1; cfg.clip_norm = 1; cfg.publish_every = 25; cfg.tolerance = .02; cfg.holdout_every = 5; cfg.minimum_holdout = 8;
        cfg.value_filter.z_limit = 6; cfg.value_filter.warmup = 20; cfg.drift.boost_updates = 30; cfg.drift.cooldown = 50; cfg.drift.multiplier = 3; cfg.seed = 6; cfg.input_offsets = offsets; cfg.input_factors = factors; if (c == 1) { cfg.target_offset = 100; cfg.target_factor = .05; } else cfg.epsilon = .15;
        cfg.on_publish = on_publish; cfg.on_rejection = on_rejection; cfg.on_drift = on_drift; published = rejections = drifts = 0;
        parts.pending = &pending; parts.replay = &replay; parts.holdout = &holdout; parts.prequential = &preq; parts.adwin = &adwin; parts.history = history; parts.history_capacity = 3;
        if (!c) { CHECK_OK(gf_hst_workspace(3,&hc,&nd,&ni,&nm)); storage = malloc(nd*sizeof(double)); dims = malloc(ni*sizeof *dims); mass = malloc(nm*sizeof *mass); CHECK_OK(gf_hst_init(&detector,3,&hc,storage,nd,dims,ni,mass,nm)); parts.anomaly = &detector; }
        CHECK_OK(gf_service_workspace(&cfg,&parts,&need)); scratch = malloc(need*sizeof(double)); CHECK(scratch); CHECK_OK(gf_service_init(&s,&cfg,&parts,now));
        for (i = 0; i < N; ++i) {
            gf_service_prediction p; gf_service_update u; size_t todo[2], t = 0; now += 1;
            CHECK_OK(gf_service_predict(&s,i,now,x+3*i,3,out,outputs,&p,scratch,need)); CHECK_NEAR(out[0],want[0],1e-7);
            if (c == 1) CHECK_NEAR(p.value,want[1],1e-7); else CHECK((double)p.label == want[1]);
            CHECK((isnan(p.anomaly) ? 0 : p.anomaly) == want[2]); want += 3;
            if (i >= 3 && i%11) todo[t++] = i-3;
            if (i%50 == 40) todo[t++] = i-10;
            for (k = 0; k < t; ++k) { gf_status status = gf_service_feedback(&s,todo[k],now,cls[todo[k]],y[todo[k]],&u,scratch,need); double e = status == GF_OK && u.accepted ? u.error : -1; if (status != GF_OK && status != GF_END) fprintf(stderr,"case %lu event %lu feedback %lu: %s\n",(unsigned long)c,(unsigned long)i,(unsigned long)todo[k],gf_status_string(status)); CHECK(status == GF_OK || status == GF_END); CHECK_NEAR(e,want[0],1e-7); if ((double)s.live.number != want[1]) fprintf(stderr,"case %lu event %lu feedback %lu: version %lu want %g, cand %g live %g, e %g, updates %lu holdout %lu\n",(unsigned long)c,(unsigned long)i,(unsigned long)todo[k],(unsigned long)s.live.number,want[1],u.candidate_score,u.live_score,e,(unsigned long)s.stats.updates,(unsigned long)holdout.length); CHECK((double)s.live.number == want[1]); want += 2; }
            if (i == 700) CHECK_OK(gf_service_rollback(&s));
            if (i == 100) { /* save the events and go on from the restored ones */
                size_t bytes, written; void *state; gf_event_value_stats values = s.values; CHECK_OK(gf_service_state_size(&s,now,&bytes)); state = malloc(bytes); CHECK_OK(gf_service_state_write(&s,now,state,bytes,&written)); CHECK(written == bytes);
                memset(pdata,0,sizeof pdata); memset(rdata,0,sizeof rdata); memset(&s.values,0,sizeof s.values); CHECK_OK(gf_service_state_read(&s,state,bytes,now,0)); CHECK(!memcmp(&values,&s.values,sizeof values)); CHECK(gf_service_next_id(&s) == 101); --s.next_id; free(state);
            }
        }
        stats = fixture_get(&f,totals[c],17); { double rate; size_t dropped; CHECK_OK(gf_pending_expire(&pending,now,&dropped)); CHECK_OK(gf_service_learning_rate(&s,&rate));
          CHECK((double)s.live.number == stats[0] && (double)pending.count == stats[1] && (double)replay.length == stats[2] && (double)holdout.length == stats[3]); CHECK((double)s.stats.feedback == stats[4] && (double)s.stats.corrections == stats[5] && (double)s.stats.rejected == stats[6]);
          CHECK((double)(s.stats.expired+dropped) == stats[7] && (double)s.stats.evicted == stats[8] && (double)s.stats.updates == stats[9] && (double)s.stats.drifts == stats[10] && (double)s.stats.anomalies == stats[11]);
          CHECK((double)s.stats.published == stats[12] && (double)s.stats.rollbacks == stats[13]); CHECK_NEAR(rate,stats[14],1e-12); if (c != 1) CHECK_NEAR(gf_prequential_accuracy(&preq),stats[15],1e-12); else CHECK_NEAR(gf_prequential_mae(&preq),stats[16],1e-7); }
        CHECK(published == (int)s.stats.published && rejections+1 == (int)s.stats.rollbacks && drifts == (int)s.stats.drifts); printf("%s: %d published, %d rejected, %d drifts\n",logs[c],published,rejections,drifts);
        free(scratch); free(storage); free(dims); free(mass); if (c == 2) for (i = 0; i < 5; ++i) { free(forests[i].members); free(forests[i].s.nodes); free(forests[i].s.leaves); free(forests[i].s.histograms); free(forests[i].s.doubles); free(forests[i].s.indices); }
    }
    free(cls); fixture_close(&f); puts("service tests passed"); return 0;
}
