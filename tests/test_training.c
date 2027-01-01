/* SPDX-License-Identifier: Apache-2.0 */
/* Complete seeded training runs against reference data. */
#include "support.h"
#include "gofast/batch_network.h"
#include "gofast/loss.h"
#include "gofast/nn.h"
#define WORK 4096
#define ROWS 40

static char key[96];
static const char *join(const char *a, const char *b) { snprintf(key, sizeof key, "%s.%s", a, b); return key; }
static double work[WORK], more[WORK]; static size_t order[64];

/* A 3-5-4-k network with room for layer normalization; the parameters lie in
 * the order of the fixtures and of gf_dense_parameter_vjp. */
typedef struct { gf_dense_layer layers[3]; gf_dense_network net; double values[128]; size_t count; } network;
static void build(network *n, size_t outputs, gf_activation hidden, gf_activation out, int norm) {
    size_t sizes[4] = {3,5,4,0}, i; double *at = n->values; sizes[3] = outputs; memset(n,0,sizeof *n);
    for (i = 0; i < 3; ++i) {
        gf_dense_layer *l = n->layers+i; l->inputs = sizes[i]; l->outputs = sizes[i+1]; l->activation = i < 2 ? hidden : out;
        l->weights = at; at += l->inputs*l->outputs; l->biases = at; at += l->outputs;
        if (norm && i < 2) { l->gain = at; at += l->outputs; l->shift = at; at += l->outputs; }
    }
    n->net.layers = n->layers; n->net.count = 3; n->count = (size_t)(at-n->values);
}
typedef struct { const fixture *f; const char *name; size_t epoch; int validation; } curve;
static int on_epoch(const gf_fit_report *r, void *user) {
    curve *c = (curve *)user;
    CHECK_NEAR(r->last_train_loss, fixture_get(c->f, join(c->name,"train_loss"), SIZE_MAX)[c->epoch], 1e-9);
    if (c->validation) CHECK_NEAR(r->last_validation_loss, fixture_get(c->f, join(c->name,"validation_loss"), SIZE_MAX)[c->epoch], 1e-9);
    ++c->epoch; return 1;
}
static void initializers(const fixture *f) {
    double w1[12], b1[4], w2[8], b2[2]; int i; gf_dense_layer l[2] = {{3,4,w1,b1,GF_RELU,NULL,NULL},{4,2,w2,b2,GF_LINEAR,NULL,NULL}}; gf_dense_network n = {l,2};
    for (i = 0; i < 5; ++i) {
        double *want; snprintf(key,sizeof key,"init%d",i); want = fixture_get(f,key,26);
        CHECK_OK(gf_dense_initialize(&n,(gf_initializer)i,(uint64_t)i+3));
        CHECK_ALL_NEAR(w1,want,12,1e-15); CHECK_ALL_NEAR(b1,want+12,4,0); CHECK_ALL_NEAR(w2,want+16,8,1e-15);
    }
}
typedef struct {
    const char *name, *targets; size_t outputs; gf_activation hidden, out; int norm, weighted, validation;
    gf_optimizer_kind kind; double decay, clip; gf_fit_config config; const gf_regression_loss_config *loss; size_t width;
} run;
static void runs(const fixture *f) {
    static const double levels[] = {.2,.9};
    static const gf_regression_loss_config huber = {GF_LOSS_HUBER,.5,0,NULL,0}, quantile = {GF_LOSS_QUANTILE,0,0,levels,2}, gaussian = {GF_LOSS_GAUSSIAN,0,.5,NULL,0};
    static const run cases[] = { /* config: epochs, batch, patience, step_every, rate, min_delta, factor, schedule, seed, dropout */
        {"adam","y_regression",2,GF_TANH,GF_LINEAR,0,0,0,GF_OPT_ADAM,0,0,{6,8,0,0,.02,0,0,GF_RATE_CONSTANT,11,0,NULL},NULL,2},
        {"momentum","y_classes",3,GF_RELU,GF_SOFTMAX,0,0,0,GF_OPT_MOMENTUM,.01,0,{6,7,0,0,.05,0,0,GF_RATE_CONSTANT,11,0,NULL},NULL,3},
        {"sgd","y_classes",3,GF_SIGMOID,GF_SIGMOID,0,1,0,GF_OPT_SGD,0,.05,{6,10,0,2,.5,0,.5,GF_RATE_STEP,11,0,NULL},NULL,3},
        {"layer_norm","y_classes",3,GF_TANH,GF_SOFTMAX,1,0,1,GF_OPT_ADAM,0,0,{40,8,3,0,.1,0,0,GF_RATE_COSINE,11,0,NULL},NULL,3},
        {"dropout","y_regression",2,GF_RELU,GF_LINEAR,0,0,0,GF_OPT_ADAM,0,0,{5,9,0,0,.02,0,0,GF_RATE_CONSTANT,11,.3,NULL},NULL,2},
        {"dropout_norm","y_classes",3,GF_TANH,GF_SOFTMAX,1,1,1,GF_OPT_ADAM,0,0,{5,16,0,0,.02,.001,0,GF_RATE_CONSTANT,11,.5,NULL},NULL,3},
        {"huber","y_regression",2,GF_TANH,GF_LINEAR,0,1,1,GF_OPT_ADAM,0,0,{6,8,0,0,.02,0,0,GF_RATE_CONSTANT,11,0,NULL},&huber,2},
        {"quantile","y_regression",2,GF_TANH,GF_LINEAR,1,0,0,GF_OPT_ADAM,0,0,{6,8,0,0,.02,0,0,GF_RATE_CONSTANT,11,0,NULL},&quantile,2},
        {"gaussian","y_single",2,GF_TANH,GF_LINEAR,0,0,1,GF_OPT_ADAM,0,0,{6,8,0,0,.02,0,0,GF_RATE_CONSTANT,11,0,NULL},&gaussian,1}};
    double *x = fixture_get(f,"x",150), *w = fixture_get(f,"weights",50); size_t i;
    for (i = 0; i < sizeof cases/sizeof *cases; ++i) {
        const run *c = cases+i; network n; gf_optimizer opt; double first[128], second[128], batch_weights[16], y[3]; gf_fit_report report; curve state; gf_fit_hooks hooks;
        double *t = fixture_get(f,c->targets,50*c->width), *want; const double *vx = c->validation ? x+3*ROWS : NULL, *vt = c->validation ? t+c->width*ROWS : NULL; size_t nv = c->validation ? 10 : 0, need;
        build(&n,c->outputs,c->hidden,c->out,c->norm); CHECK_OK(gf_dense_initialize(&n.net,GF_INIT_AUTO,7));
        CHECK_OK(gf_optimizer_init(&opt,c->kind,n.count,first,second)); if (c->kind == GF_OPT_MOMENTUM) opt.beta1 = .8;
        opt.weight_decay = c->decay; opt.clip_norm = c->clip;
        state.f = f; state.name = c->name; state.epoch = 0; state.validation = c->validation; hooks.on_epoch = on_epoch; hooks.cancelled = NULL; hooks.user = &state;
        if (c->loss) {
            CHECK_OK(gf_regression_fit_workspace(&n.net,ROWS,c->config.batch_size,c->width,&need)); CHECK(need <= WORK);
            CHECK_OK(gf_regression_fit(&n.net,c->loss,x,t,c->weighted ? w : NULL,ROWS,c->width,vx,vt,c->weighted && nv ? w+ROWS : NULL,nv,&c->config,&opt,&hooks,&report,work,WORK,order,64));
        } else {
            CHECK_OK(gf_dense_fit_workspace(&n.net,ROWS,c->config.batch_size,&need)); CHECK(need <= WORK);
            if (c->weighted) CHECK_OK(gf_dense_fit_weighted(&n.net,x,t,w,ROWS,ROWS,vx,vt,nv ? w+ROWS : NULL,nv,nv,&c->config,&opt,&hooks,&report,work,WORK,order,64,batch_weights,16));
            else CHECK_OK(gf_dense_fit_with_hooks(&n.net,x,t,ROWS,vx,vt,nv,&c->config,&opt,&hooks,&report,work,WORK,order,64));
        }
        CHECK(report.epochs_completed == fixture_count(f,join(c->name,"train_loss")) && (double)report.best_epoch == fixture_get(f,join(c->name,"best_epoch"),1)[0]);
        want = fixture_get(f,join(c->name,"params"),n.count); CHECK_ALL_NEAR(n.values,want,n.count,1e-8);
        CHECK_OK(gf_dense_predict(&n.net,x,3,y,c->outputs,work,WORK)); CHECK_ALL_NEAR(y,fixture_get(f,join(c->name,"prediction"),c->outputs),c->outputs,1e-8);
        if (i == 0 || i == 3) {
            static const double up[] = {.3,-1,2,.3,-1,2}; double both[12], g[6]; size_t j, k = c->outputs;
            for (j = 0; j < 2*k; ++j) both[j] = up[j%k];
            CHECK_OK(gf_dense_batch_vjp(&n.net,x+3,6,both,2*k,2,1,g,6,more,2*n.count,work,WORK));
            CHECK_ALL_NEAR(more,fixture_get(f,join(c->name,"parameter_gradient"),n.count),n.count,1e-8);
            CHECK_ALL_NEAR(g,fixture_get(f,join(c->name,"input_gradient"),6),6,1e-8);
        }
    }
}
static void batch_runs(const fixture *f) {
    static const struct { const char *name, *targets; size_t outputs; gf_activation out; int inputs; double drop; gf_batchnorm_config config; } cases[] = {
        {"batch","y_regression",2,GF_LINEAR,0,0,{.8,0,0,0,0}},{"batch_inputs","y_classes",3,GF_SOFTMAX,1,0,{.9,0,0,0,0}},
        {"batch_dropout","y_regression",2,GF_LINEAR,0,.25,{.7,0,0,0,0}},{"renorm","y_classes",3,GF_SOFTMAX,1,.2,{.8,0,1.5,.5,3}}};
    double *x = fixture_get(f,"x",150); size_t i, j, s;
    for (i = 0; i < 4; ++i) {
        network n, folded; gf_batchnorm norms[3]; gf_batch_layer layers[3]; gf_batch_network net; gf_optimizer opt; gf_dense_builtin_loss loss; gf_batchnorm_cache caches[3]; gf_dense_network flat; gf_dense_layer flat_layers[3];
        double gains[3][5], shifts[3][5], means[3][5], vars[3][5], first[128], second[128], mean, y[3], z[3], *want, *t, *stats; size_t offsets[16], np, ns, no, nc, nl, k = cases[i].outputs;
        t = fixture_get(f,cases[i].targets,50*k); build(&n,k,GF_TANH,cases[i].out,0); CHECK_OK(gf_dense_initialize(&n.net,GF_INIT_AUTO,8));
        for (j = 0; j < 3; ++j) {
            size_t d = cases[i].inputs ? n.layers[j].inputs : n.layers[j].outputs; int on = cases[i].inputs || j < 2;
            CHECK_OK(gf_batchnorm_init(norms+j,d,&cases[i].config,gains[j],shifts[j],means[j],vars[j]));
            layers[j].state = on ? norms+j : NULL; layers[j].normalize_inputs = cases[i].inputs; layers[j].dropout = j < 2 ? cases[i].drop : 0;
        }
        net.network = &n.net; net.layers = layers; net.count = 3; gf_random_init(&net.random,12);
        CHECK_OK(gf_batch_network_parameter_count(&net,&np)); CHECK_OK(gf_optimizer_init(&opt,GF_OPT_ADAM,np,first,second)); opt.clip_norm = .8; opt.weight_decay = .01;
        CHECK_OK(gf_batch_network_workspace(&net,10,&ns,&no,&nc)); CHECK(ns <= WORK && no <= 16 && nc <= 3);
        want = fixture_get(f,join(cases[i].name,"loss"),12);
        for (s = 0; s < 12; ++s) {
            size_t lo = s*7%40; loss.output_activation = cases[i].out; loss.targets = t+lo*k; loss.target_count = 10*k; loss.weights = NULL; loss.weight_count = 0;
            CHECK_OK(gf_batch_network_train_with(&net,x+3*lo,30,10,.03,&opt,gf_dense_builtin_batch_gradient,&loss,&mean,work,WORK,offsets,16,caches,3)); CHECK_NEAR(mean,want[s],1e-9);
        }
        want = fixture_get(f,join(cases[i].name,"params"),np); stats = fixture_get(f,join(cases[i].name,"statistics"),SIZE_MAX);
        for (j = 0; j < 3; ++j) {
            size_t d = norms[j].dimensions, w = n.layers[j].inputs*n.layers[j].outputs;
            CHECK_ALL_NEAR(n.layers[j].weights,want,w,1e-8); want += w; CHECK_ALL_NEAR(n.layers[j].biases,want,n.layers[j].outputs,1e-8); want += n.layers[j].outputs;
            if (layers[j].state) { CHECK_ALL_NEAR(gains[j],want,d,1e-8); want += d; CHECK_ALL_NEAR(shifts[j],want,d,1e-8); want += d; CHECK_ALL_NEAR(means[j],stats,d,1e-8); stats += d; CHECK_ALL_NEAR(vars[j],stats,d,1e-8); stats += d; }
        }
        CHECK_OK(gf_batch_network_predict_workspace(&net,&ns)); CHECK(ns <= WORK); CHECK_OK(gf_batch_network_fold_workspace(&net,&nl,&np)); CHECK(nl == 3 && np <= 128);
        CHECK_OK(gf_batch_network_fold(&net,&flat,flat_layers,3,folded.values,128)); want = fixture_get(f,join(cases[i].name,"predictions"),5*k);
        for (s = 0; s < 5; ++s) {
            CHECK_OK(gf_batch_network_predict(&net,x+3*s,3,y,k,work,WORK)); CHECK_ALL_NEAR(y,want+s*k,k,1e-8);
            CHECK_OK(gf_dense_predict(&flat,x+3*s,3,z,k,work,WORK)); CHECK_ALL_NEAR(z,y,k,1e-12);
        }
    }
}
typedef struct { const double *want; size_t epoch; } losses;
static int batch_epoch(const gf_fit_report *r, void *user) { losses *l = (losses *)user; CHECK_NEAR(r->last_train_loss,l->want[2*l->epoch],1e-8); CHECK_NEAR(r->last_validation_loss,l->want[2*l->epoch+1],1e-8); ++l->epoch; return 1; }
static void batch_fits(const fixture *f) {
    static const gf_regression_loss_config huber = {GF_LOSS_HUBER,.5,0,NULL,0}; double *x = fixture_get(f,"x",150), *w = fixture_get(f,"weights",50); int c;
    for (c = 0; c < 2; ++c) {
        const char *name = c ? "batch_fit_huber" : "batch_fit"; size_t k = c ? 2 : 3, j, np; double *t = fixture_get(f,c ? "y_regression" : "y_classes",50*k), *want, *stats;
        gf_batchnorm_config bn[2] = {{.8,0,0,0,0},{.9,0,2,1,5}}; gf_fit_config cfg[2] = {{30,13,3,0,.05,0,0,GF_RATE_CONSTANT,12,0,NULL},{6,8,0,0,.03,0,0,GF_RATE_COSINE,12,0,NULL}};
        network n; gf_batchnorm norms[3]; gf_batch_layer layers[3]; gf_batch_network net; gf_optimizer opt; double gains[3][5], shifts[3][5], means[3][5], vars[3][5], first[128], second[128]; size_t offsets[16]; gf_batchnorm_cache caches[3]; gf_batch_fit_sizes sizes; gf_batch_fit_workspace ws; gf_fit_report report; losses state; gf_fit_hooks hooks;
        build(&n,k,GF_TANH,c ? GF_LINEAR : GF_SOFTMAX,0); CHECK_OK(gf_dense_initialize(&n.net,GF_INIT_AUTO,8));
        for (j = 0; j < 3; ++j) { CHECK_OK(gf_batchnorm_init(norms+j,c ? n.layers[j].inputs : n.layers[j].outputs,&bn[c],gains[j],shifts[j],means[j],vars[j])); layers[j].state = c || j < 2 ? norms+j : NULL; layers[j].normalize_inputs = c; layers[j].dropout = !c && j < 2 ? .2 : 0; }
        net.network = &n.net; net.layers = layers; net.count = 3; CHECK_OK(gf_batch_network_parameter_count(&net,&np)); CHECK_OK(gf_optimizer_init(&opt,GF_OPT_ADAM,np,first,second));
        CHECK_OK(gf_batch_network_fit_sizes(&net,ROWS,cfg[c].batch_size,k,&sizes)); CHECK(sizes.doubles <= WORK && sizes.offsets <= 16 && sizes.caches <= 3);
        ws.doubles = work; ws.double_count = WORK; ws.indices = order; ws.index_count = 64; ws.offsets = offsets; ws.offset_count = 16; ws.caches = caches; ws.cache_count = 3;
        state.want = fixture_get(f,join(name,"loss"),SIZE_MAX); state.epoch = 0; hooks.on_epoch = batch_epoch; hooks.cancelled = NULL; hooks.user = &state;
        CHECK_OK(gf_batch_network_fit(&net,c ? &huber : NULL,x,t,c ? NULL : w,ROWS,k,x+3*ROWS,t+k*ROWS,c ? NULL : w+ROWS,10,&cfg[c],&opt,&hooks,&report,&ws));
        CHECK(2*report.epochs_completed == fixture_count(f,join(name,"loss"))); want = fixture_get(f,join(name,"params"),np); stats = fixture_get(f,join(name,"statistics"),SIZE_MAX);
        for (j = 0; j < 3; ++j) { size_t d = norms[j].dimensions, m = n.layers[j].inputs*n.layers[j].outputs; CHECK_ALL_NEAR(n.layers[j].weights,want,m,1e-7); want += m; CHECK_ALL_NEAR(n.layers[j].biases,want,n.layers[j].outputs,1e-7); want += n.layers[j].outputs; if (layers[j].state) { CHECK_ALL_NEAR(gains[j],want,d,1e-7); want += 2*d; CHECK_ALL_NEAR(means[j],stats,d,1e-7); stats += d; CHECK_ALL_NEAR(vars[j],stats,d,1e-7); stats += d; } }
    }
}
int main(void) {
    fixture f = fixture_open("tests/fixtures/networks.txt");
    initializers(&f); runs(&f); batch_runs(&f); batch_fits(&f); fixture_close(&f);
    puts("training run tests passed"); return 0;
}
