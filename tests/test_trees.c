/* SPDX-License-Identifier: Apache-2.0 */
/* Boosted trees: training, prediction, importance and TreeSHAP. */
#include "support.h"
#include "gofast/gbdt.h"
#include <float.h>
#define N 240
#define NV 60
#define D 4
#define ROUNDS 200
#define NODES 60000

static char key[96];
static const char *join(const char *a, const char *b) { snprintf(key, sizeof key, "%s.%s", a, b); return key; }
/* Large, so static; every case overwrites them. */
static gf_tree trees[3*ROUNDS], tree_copy[3*ROUNDS];
static gf_tree_node nodes[NODES], node_copy[NODES];
static double scratch[4096], edges[D*255], val_scores[3*NV], cover[512];
static size_t indices[1024]; static gf_gbdt_train_frame frames[64];
static int32_t categories[8192]; static uint8_t encoded[N*D];
static unsigned char colors[512]; static gf_tree_frame stack[512];

typedef struct {
    const char *name; int missing; size_t classes; int weighted, early;
    size_t bins; double l2, rate, alpha, subsample, columns, min_gain; uint64_t seed; size_t patience;
    int8_t monotone[D]; unsigned char categorical[D];
} tree_case;
static const tree_case cases[] = {
    {"regression",0,0,0,0,0,0,0,0,0,0,0,0,0,{0,0,0,0},{0,0,0,0}},
    {"weighted",0,0,1,0,0,3,.3,0,0,0,0,0,0,{0,0,0,0},{0,0,0,0}},
    {"binary",0,2,0,0,0,0,0,0,0,0,0,0,0,{0,0,0,0},{0,0,0,0}},
    {"multiclass",0,3,1,0,0,0,0,0,0,0,0,0,0,{0,0,0,0},{0,0,0,0}},
    {"missing",1,0,0,0,0,0,0,0,0,0,0,0,0,{0,0,0,0},{0,0,0,0}},
    {"missing_multiclass",1,3,0,0,0,0,0,0,0,0,0,0,0,{0,0,0,0},{0,0,0,0}},
    {"constant",2,0,0,0,0,0,0,0,0,0,0,0,0,{0,0,0,0},{0,0,0,0}},
    {"coarse",0,0,0,0,8,0,0,0,0,0,0,0,0,{0,0,0,0},{0,0,0,0}},
    {"quantile",0,0,1,0,0,0,0,.8,0,0,0,0,0,{0,0,0,0},{0,0,0,0}},
    {"monotone",0,0,0,0,0,0,0,0,0,0,0,0,0,{1,0,0,-1},{0,0,0,0}},
    {"categorical",0,0,0,0,0,0,0,0,0,0,0,0,0,{0,0,0,0},{0,0,1,0}},
    {"categorical_missing",1,2,0,0,0,0,0,0,0,0,0,0,0,{0,0,0,0},{0,0,1,0}},
    {"categorical_monotone",1,0,0,0,0,0,0,0,0,0,0,0,0,{1,0,0,0},{0,0,1,0}},
    {"sampled",0,0,0,0,0,0,0,0,.7,.6,0,5,0,{0,0,0,0},{0,0,0,0}},
    {"sampled_multiclass",0,3,0,0,0,0,0,0,.5,0,0,77,0,{0,0,0,0},{0,0,0,0}},
    {"early",0,0,1,1,0,0,.5,0,0,0,.01,0,3,{0,0,0,0},{0,0,0,0}},
    {"early_binary",0,2,0,1,0,0,.8,0,0,0,0,0,2,{0,0,0,0},{0,0,0,0}},
    {"early_multiclass",0,3,1,1,0,0,.8,0,0,0,0,0,2,{0,0,0,0},{0,0,0,0}},
    {"early_quantile",0,0,0,1,0,0,.8,.5,0,0,0,0,2,{0,0,0,0},{0,0,0,0}}};

typedef struct { gf_gbdt model; gf_gbdt_train_config config; gf_gbdt_validation validation; gf_gbdt_bin_map map; double base[3]; } trained;

static gf_status train(trained *t, const tree_case *c, const double *x, const double *y, const double *w, int cached) {
    static size_t counts[D]; static unsigned char missing[D]; static double sample[N];
    size_t bins = c->bins ? c->bins : 256, i; int mono = 0, cat = 0;
    memset(t, 0, sizeof *t);
    for (i = 0; i < D; ++i) { mono |= c->monotone[i]; cat |= c->categorical[i]; }
    CHECK_OK(gf_gbdt_quantile_bins_fit(&t->map, x, N, D, bins, cat ? c->categorical : NULL, edges, D*255, counts, D, missing, D, sample, N));
    if (cached) CHECK_OK(gf_gbdt_bin_map_encode(&t->map, x, N, D, cat ? c->categorical : NULL, encoded, N*D, &t->map));
    t->config.rounds = c->early ? ROUNDS : 12; t->config.max_depth = 4; t->config.min_leaf = 5; t->config.bins = c->bins;
    t->config.learning_rate = c->rate; t->config.l2 = c->l2; t->config.min_gain = c->min_gain; t->config.subsample = c->subsample;
    t->config.column_sample = c->columns; t->config.seed = c->seed; t->config.bin_map = &t->map;
    if (mono) { t->config.monotone = c->monotone; t->config.monotone_count = D; }
    if (cat) { t->config.categorical = c->categorical; t->config.categorical_count = D; t->config.category_storage = categories; t->config.category_capacity = 8192; }
    if (c->alpha) { t->config.loss = GF_GBDT_QUANTILE; t->config.quantile_alpha = c->alpha; }
    if (c->early) {
        t->validation.data = x+N*D; t->validation.targets = y+N; t->validation.weights = w ? w+N : NULL; t->validation.rows = NV;
        t->validation.patience = c->patience; t->validation.scores = val_scores; t->validation.score_capacity = 3*NV; t->config.validation = &t->validation;
    }
    return gf_gbdt_train(&t->model, x, y, w, N, D, c->classes, &t->config, t->base, trees, 3*ROUNDS, nodes, NODES,
                         scratch, 4096, indices, 1024, frames, 64);
}
static void reference(void) {
    fixture f = fixture_open("tests/fixtures/trees.txt"); size_t i, j, k, m;
    double *plain = fixture_get(&f,"x",(N+NV)*D), *holes = fixture_get(&f,"x_missing",(N+NV)*D), *constant = fixture_get(&f,"x_constant",(N+NV)*D), *y = fixture_get(&f,"y",N+NV);
    double *cls = fixture_get(&f,"classes",N+NV), *w = fixture_get(&f,"weights",N+NV), target[N+NV];
    for (i = 0; i < 2*sizeof cases/sizeof *cases; ++i) {
        const tree_case *c = cases+i/2; const double *x = c->missing == 2 ? constant : c->missing ? holes : plain; double *want, out[3], total = 0, phi[D], base; size_t outputs, count = 0;
        gf_gbdt_feature_gain gain[D]; trained t; gf_gbdt copy; size_t depth, np, nf, nt, nn, nw; gf_gbdt_shap_path paths[64]; gf_gbdt_shap_frame shap[16];
        for (j = 0; j < N+NV; ++j) target[j] = c->classes ? fmin(cls[j],(double)c->classes-1) : y[j];
        CHECK_OK(train(&t,c,x,target,c->weighted ? w : NULL,(int)(i&1)));
        CHECK_OK(gf_gbdt_validate(&t.model,colors,stack,512)); outputs = t.model.outputs;
        CHECK_ALL_NEAR(t.base,fixture_get(&f,join(c->name,"base"),outputs),outputs,1e-14);
        want = fixture_get(&f,join(c->name,"shape"),4);
        if ((double)t.model.tree_count != want[0]) fprintf(stderr,"%s: %lu trees, want %g\n",c->name,(unsigned long)t.model.tree_count,want[0]);
        CHECK((double)t.model.tree_count == want[0] && (double)outputs == want[1]); CHECK_NEAR(t.model.best_loss,want[3],1e-9);
        want = fixture_get(&f,join(c->name,"scores"),NV*outputs);
        for (j = 0; j < NV; ++j) for (k = 0; k < outputs; ++k) {
            CHECK_OK(gf_gbdt_scores(&t.model,x+(N+j)*D,D,out,outputs));
            if (fabs(out[k]-want[j*outputs+k]) > 1e-9) fprintf(stderr,"case %s, row %lu\n",c->name,(unsigned long)j);
            CHECK_NEAR(out[k],want[j*outputs+k],1e-9);
        }
        for (j = 0; j < t.model.tree_count; ++j) { count += trees[j].node_count; for (k = 0; k < trees[j].node_count; ++k) total += trees[j].nodes[k].cover; }
        want = fixture_get(&f,join(c->name,"nodes"),2); CHECK((double)count == want[0]); CHECK_NEAR(total,want[1],1e-12);
        CHECK_OK(gf_gbdt_importance(&t.model,gain,D)); want = fixture_get(&f,join(c->name,"gain"),D);
        for (j = 0; j < D; ++j) { CHECK_NEAR(gain[j].gain,want[gain[j].feature],1e-6); CHECK(!j || gain[j].gain <= gain[j-1].gain); }
        if (c->classes) { CHECK_OK(gf_gbdt_probabilities(&t.model,x+N*D,D,out,c->classes)); CHECK_ALL_NEAR(out,fixture_get(&f,join(c->name,"probabilities"),c->classes),c->classes,1e-9); }
        CHECK_OK(gf_gbdt_cover_workspace(&t.model,&nt,&nn,&nw)); CHECK(nn == count && nw <= 512);
        CHECK_OK(gf_gbdt_copy_with_cover(&t.model,&copy,x,N,NULL,tree_copy,3*ROUNDS,node_copy,NODES,cover,colors,stack,512));
        for (k = 0; k < outputs; ++k) {
            char name[32]; snprintf(name,sizeof name,"shap%lu",(unsigned long)k); want = fixture_get(&f,join(c->name,name),D+1);
            CHECK_OK(gf_gbdt_shap_model_workspace(&t.model,k,colors,stack,512,&depth,&np,&nf)); CHECK(depth <= 4 && np <= 64 && nf <= 16);
            CHECK_OK(gf_gbdt_contributions(&t.model,x+(N+1)*D,D,k,&base,phi,D,depth,paths,64,shap,16));
            CHECK_NEAR(base,want[0],1e-8); CHECK_ALL_NEAR(phi,want+1,D,1e-8);
            /* Shapley values add up to the score for any background data. */
            CHECK_OK(gf_gbdt_contributions(&copy,x+(N+1)*D,D,k,&base,phi,D,depth,paths,64,shap,16));
            for (total = base, m = 0; m < D; ++m) total += phi[m];
            CHECK_OK(gf_gbdt_scores(&copy,x+(N+1)*D,D,out,outputs)); CHECK_NEAR(total,out[k],1e-9);
        }
    }
    fixture_close(&f);
}
/* A split on feature 0 with a categorical split on feature 1 below it. */
static void small_model(gf_gbdt *m, gf_tree *tree, gf_tree_node *n, const double *base, const int32_t *cats) {
    memset(n,0,5*sizeof *n); memset(tree,0,sizeof *tree); memset(m,0,sizeof *m);
    n[0].left = 1; n[0].right = 2; n[0].threshold = .5; n[0].gain = 2; n[0].cover = 10;
    n[1].feature = GF_TREE_LEAF; n[1].value = 1; n[1].cover = 4;
    n[2].feature = 1; n[2].left = 3; n[2].right = 4; n[2].categorical = 1; n[2].category_count = 2; n[2].gain = 1; n[2].cover = 6;
    n[3].feature = GF_TREE_LEAF; n[3].value = -2; n[3].cover = 1; n[4].feature = GF_TREE_LEAF; n[4].value = 5; n[4].cover = 5;
    tree->nodes = n; tree->node_count = 5; tree->categories = cats; tree->category_count = 2;
    m->inputs = 2; m->outputs = 1; m->base = base; m->trees = tree; m->tree_count = 1;
}
static void inference_errors(void) {
    gf_gbdt m, copy; gf_tree tree, tree2; gf_tree_node n[5], n2[5]; double base[3] = {.25,0,0}, x[2] = {1,7}, y[3], b, phi[2]; int32_t cats[2] = {3,7}, swapped[2] = {7,3};
    gf_gbdt_shap_path paths[16]; gf_gbdt_shap_frame shap[8]; gf_gbdt_feature_gain gain[2]; size_t a, c, d;
#define RESET() small_model(&m,&tree,n,base,cats)
#define VALID() gf_gbdt_validate(&m,colors,stack,512)
#define SCORE() gf_gbdt_scores(&m,x,2,y,1)
#define SHAP() gf_gbdt_contributions(&m,x,2,0,&b,phi,2,2,paths,16,shap,8)
#define SPACE() gf_gbdt_shap_model_workspace(&m,0,colors,stack,512,&a,&c,&d)
#define COVER() gf_gbdt_tree_set_cover(n,5,cats,2,2,x,1,NULL,cover,colors,stack,512)
    RESET(); CHECK_OK(VALID()); CHECK_OK(SCORE()); CHECK(y[0] == -1.75);
    x[1] = 6; CHECK_OK(SCORE()); CHECK(y[0] == 5.25); x[1] = 7.5; CHECK_OK(SCORE()); CHECK(y[0] == 5.25); x[1] = 1e300; CHECK_OK(SCORE()); CHECK(y[0] == 5.25);
    x[1] = NAN; CHECK_OK(SCORE()); CHECK(y[0] == 5.25); n[2].missing_left = 1; CHECK_OK(SCORE()); CHECK(y[0] == -1.75);
    CHECK_OK(SPACE()); CHECK(a == 2); CHECK_OK(SHAP()); CHECK_NEAR(b+phi[0]+phi[1],-1.75,1e-14);
    x[1] = 1e300; CHECK_OK(SHAP()); CHECK_NEAR(b+phi[0]+phi[1],5.25,1e-14); x[1] = 7;
    /* structure errors that every traversal must notice */
    RESET(); m.outputs = 0; CHECK_BAD(VALID()); CHECK_BAD(SCORE()); CHECK_BAD(SHAP()); CHECK_BAD(SPACE()); CHECK_BAD(gf_gbdt_importance(&m,gain,2)); CHECK_BAD(gf_gbdt_probabilities(&m,x,2,y,2));
    RESET(); m.classes = 1; CHECK_STATUS(VALID(),GF_DIMENSION_MISMATCH); m.classes = 3; CHECK_STATUS(VALID(),GF_DIMENSION_MISMATCH);
    RESET(); m.quantile_alpha = .5; CHECK_BAD(VALID()); m.loss = GF_GBDT_QUANTILE; CHECK_OK(VALID()); m.quantile_alpha = 1; CHECK_BAD(VALID()); m.loss = (gf_gbdt_loss)7; CHECK_BAD(VALID());
    RESET(); base[0] = NAN; CHECK_BAD(VALID()); CHECK_STATUS(SHAP(),GF_INVALID_FORMAT); base[0] = .25;
    m.outputs = m.classes = SIZE_MAX/2; CHECK_STATUS(VALID(),GF_OVERFLOW);
    RESET(); CHECK_BAD(gf_gbdt_validate(&m,NULL,stack,512)); CHECK_STATUS(gf_gbdt_validate(&m,colors,stack,4),GF_BUFFER_TOO_SMALL); CHECK_STATUS(gf_gbdt_shap_model_workspace(&m,0,colors,stack,4,&a,&c,&d),GF_BUFFER_TOO_SMALL);
    CHECK_STATUS(gf_gbdt_shap_model_workspace(&m,1,colors,stack,512,&a,&c,&d),GF_DIMENSION_MISMATCH); CHECK_BAD(gf_gbdt_shap_model_workspace(&m,0,NULL,stack,512,&a,&c,&d));
    tree.node_count = 0; CHECK_STATUS(VALID(),GF_INVALID_FORMAT); CHECK_STATUS(SCORE(),GF_INVALID_FORMAT); CHECK_STATUS(SHAP(),GF_INVALID_FORMAT); CHECK_STATUS(gf_gbdt_importance(&m,gain,2),GF_INVALID_FORMAT); CHECK_STATUS(gf_gbdt_cover_workspace(&m,&a,&c,&d),GF_INVALID_FORMAT);
    RESET(); tree.category_count = SIZE_MAX; CHECK_STATUS(VALID(),GF_OVERFLOW);
    RESET(); n[1].value = INFINITY; CHECK_STATUS(VALID(),GF_INVALID_FORMAT); CHECK_STATUS(SHAP(),GF_INVALID_FORMAT); x[0] = 0; CHECK_STATUS(SCORE(),GF_OVERFLOW); x[0] = 1;
    RESET(); n[0].gain = -1; CHECK_STATUS(VALID(),GF_INVALID_FORMAT); CHECK_STATUS(gf_gbdt_importance(&m,gain,2),GF_INVALID_FORMAT); n[0].gain = n[2].gain = DBL_MAX; CHECK_STATUS(gf_gbdt_importance(&m,gain,2),GF_OVERFLOW);
    RESET(); n[0].feature = 2; CHECK_STATUS(VALID(),GF_INVALID_FORMAT); CHECK_STATUS(SCORE(),GF_INVALID_FORMAT); CHECK_STATUS(SHAP(),GF_INVALID_FORMAT); CHECK_STATUS(SPACE(),GF_INVALID_FORMAT); CHECK_STATUS(COVER(),GF_INVALID_FORMAT);
    RESET(); n[0].right = 9; CHECK_STATUS(VALID(),GF_INVALID_FORMAT); CHECK_STATUS(SCORE(),GF_INVALID_FORMAT); CHECK_STATUS(COVER(),GF_INVALID_FORMAT);
    RESET(); n[2].right = 0; CHECK_STATUS(VALID(),GF_INVALID_FORMAT); CHECK_STATUS(SPACE(),GF_INVALID_FORMAT); CHECK_STATUS(COVER(),GF_INVALID_FORMAT); x[1] = 1; CHECK_STATUS(SCORE(),GF_INVALID_FORMAT); CHECK_STATUS(SHAP(),GF_BUFFER_TOO_SMALL); x[1] = 7;
    RESET(); n[0].right = 1; CHECK_STATUS(SPACE(),GF_INVALID_FORMAT); CHECK_STATUS(COVER(),GF_INVALID_FORMAT);
    RESET(); n[0].feature = GF_TREE_LEAF; CHECK_OK(VALID()); CHECK_STATUS(SPACE(),GF_INVALID_FORMAT); CHECK_STATUS(COVER(),GF_INVALID_FORMAT);
    RESET(); tree.categories = swapped; CHECK_STATUS(VALID(),GF_INVALID_FORMAT); tree.categories = NULL; CHECK_STATUS(VALID(),GF_INVALID_FORMAT); CHECK_STATUS(SCORE(),GF_INVALID_FORMAT);
    RESET(); n[0].cover = 0; CHECK_STATUS(SHAP(),GF_INVALID_FORMAT); RESET(); n[4].cover = 0; CHECK_STATUS(SHAP(),GF_INVALID_FORMAT); RESET(); n[1].cover = n[2].cover = DBL_MAX; CHECK_STATUS(SHAP(),GF_OVERFLOW);
    RESET(); CHECK_STATUS(gf_gbdt_scores(&m,x,1,y,1),GF_DIMENSION_MISMATCH); CHECK_BAD(gf_gbdt_scores(&m,NULL,2,y,1)); CHECK_BAD(gf_gbdt_probabilities(&m,x,2,y,2));
    m.classes = 2; CHECK_STATUS(gf_gbdt_probabilities(&m,x,2,y,3),GF_DIMENSION_MISMATCH); CHECK_OK(gf_gbdt_probabilities(&m,x,2,y,2)); CHECK_NEAR(y[1],1/(1+exp(1.75)),1e-15); CHECK_STATUS(gf_gbdt_probabilities(&m,x,1,y,2),GF_DIMENSION_MISMATCH);
    m.classes = m.outputs = 3; CHECK_OK(gf_gbdt_probabilities(&m,x,2,y,3)); CHECK_NEAR(y[0]+y[1]+y[2],1,1e-15); CHECK_STATUS(gf_gbdt_probabilities(&m,x,1,y,3),GF_DIMENSION_MISMATCH);
    CHECK_BAD(gf_gbdt_importance(&m,NULL,2)); CHECK_STATUS(gf_gbdt_importance(&m,gain,1),GF_DIMENSION_MISMATCH);
    RESET(); CHECK_BAD(gf_gbdt_contributions(&m,NULL,2,0,&b,phi,2,2,paths,16,shap,8)); CHECK_STATUS(gf_gbdt_contributions(&m,x,2,1,&b,phi,2,2,paths,16,shap,8),GF_DIMENSION_MISMATCH);
    CHECK_STATUS(gf_gbdt_contributions(&m,x,2,0,&b,phi,2,2,paths,5,shap,8),GF_BUFFER_TOO_SMALL); CHECK_STATUS(gf_gbdt_contributions(&m,x,2,0,&b,phi,2,1,paths,16,shap,8),GF_BUFFER_TOO_SMALL);
    CHECK_BAD(gf_gbdt_shap_workspace(1,NULL,&a)); CHECK_STATUS(gf_gbdt_shap_workspace(SIZE_MAX,&a,&c),GF_OVERFLOW); CHECK_STATUS(gf_gbdt_shap_workspace(SIZE_MAX/2,&a,&c),GF_OVERFLOW);
    /* covers */
    { double data[6] = {1,7,0,0,0,NAN}, w[3] = {1,0,2}; CHECK_OK(gf_gbdt_tree_set_cover(n,5,cats,2,2,data,3,w,cover,colors,stack,512)); CHECK(n[1].cover == 2 && n[3].cover == 1 && n[4].cover == 1e-9*3);
      w[1] = -1; CHECK_BAD(gf_gbdt_tree_set_cover(n,5,cats,2,2,data,3,w,cover,colors,stack,512)); w[0] = w[1] = w[2] = 0; CHECK_BAD(gf_gbdt_tree_set_cover(n,5,cats,2,2,data,3,w,cover,colors,stack,512));
      w[0] = w[1] = DBL_MAX; CHECK_STATUS(gf_gbdt_tree_set_cover(n,5,cats,2,2,data,3,w,cover,colors,stack,512),GF_OVERFLOW); w[0] = 5e-324; w[1] = 0; CHECK_STATUS(gf_gbdt_tree_set_cover(n,5,cats,2,2,data,3,w,cover,colors,stack,512),GF_OVERFLOW); }
    CHECK_BAD(gf_gbdt_tree_set_cover(NULL,5,cats,2,2,x,1,NULL,cover,colors,stack,512)); CHECK_STATUS(gf_gbdt_tree_set_cover(n,5,cats,2,2,x,SIZE_MAX,NULL,cover,colors,stack,512),GF_OVERFLOW); CHECK_STATUS(gf_gbdt_tree_set_cover(n,5,cats,2,2,x,1,NULL,cover,colors,stack,4),GF_BUFFER_TOO_SMALL);
    RESET(); CHECK_BAD(gf_gbdt_cover_workspace(NULL,&a,&c,&d)); CHECK_BAD(gf_gbdt_copy_with_cover(&m,NULL,x,1,NULL,&tree2,1,n2,5,cover,colors,stack,512)); CHECK_BAD(gf_gbdt_copy_with_cover(NULL,&copy,x,1,NULL,&tree2,1,n2,5,cover,colors,stack,512));
    CHECK_BAD(gf_gbdt_copy_with_cover(&m,&copy,x,1,NULL,NULL,1,n2,5,cover,colors,stack,512)); CHECK_STATUS(gf_gbdt_copy_with_cover(&m,&copy,x,1,NULL,&tree2,1,n2,4,cover,colors,stack,512),GF_BUFFER_TOO_SMALL);
    n[0].feature = 5; CHECK_STATUS(gf_gbdt_copy_with_cover(&m,&copy,x,1,NULL,&tree2,1,n2,5,cover,colors,stack,512),GF_INVALID_FORMAT);
}
static void training_errors(void) {
    static double x[N*D], y[N], w[N]; tree_case c = cases[0]; trained t; size_t i, a, b, d; gf_gbdt_bin_map map; size_t counts[D]; unsigned char miss[D], cat[D] = {0,0,1,0}; int8_t mono[D] = {0,0,1,0};
    for (i = 0; i < N*D; ++i) x[i] = (double)(i*7%13);
    for (i = 0; i < N; ++i) { y[i] = (double)(i%3); w[i] = 1; }
#define TRAIN() gf_gbdt_train(&t.model,x,y,w,N,D,t.model.classes,&t.config,t.base,trees,3*ROUNDS,nodes,NODES,scratch,4096,indices,1024,frames,64)
#define WITH(change, want) do { CHECK_OK(train(&t,&c,x,y,w,1)); t.map.binned = encoded; change; CHECK_STATUS(TRAIN(), want); } while (0)
    WITH(t.config.bins = 1, GF_INVALID_ARGUMENT); WITH(t.config.learning_rate = 2, GF_INVALID_ARGUMENT); WITH(t.config.quantile_alpha = .5, GF_INVALID_ARGUMENT);
    WITH(t.config.max_depth = 31, GF_INVALID_ARGUMENT); WITH(t.config.monotone_count = 1, GF_INVALID_ARGUMENT); WITH((t.config.monotone = mono, t.config.monotone_count = 1), GF_INVALID_ARGUMENT);
    mono[0] = 2; WITH((t.config.monotone = mono, t.config.monotone_count = D), GF_INVALID_ARGUMENT); mono[0] = 0;
    WITH(t.config.categorical_count = 1, GF_INVALID_ARGUMENT); WITH((t.config.categorical = cat, t.config.categorical_count = 1), GF_INVALID_ARGUMENT);
    WITH((t.config.categorical = cat, t.config.categorical_count = D, t.config.monotone = mono, t.config.monotone_count = D), GF_INVALID_ARGUMENT);
    WITH(t.map.features = 1, GF_INVALID_ARGUMENT); WITH(t.map.binned_count = 1, GF_DIMENSION_MISMATCH); WITH(encoded[0] ^= 1, GF_INVALID_ARGUMENT); WITH(edges[1] = -100, GF_INVALID_ARGUMENT);
    WITH(x[0] = INFINITY, GF_INVALID_ARGUMENT); x[0] = 0; WITH(x[0] = NAN, GF_INVALID_ARGUMENT); x[0] = 0; WITH(y[0] = NAN, GF_INVALID_ARGUMENT); y[0] = 0; WITH(w[0] = -1, GF_INVALID_ARGUMENT); w[0] = 1;
    WITH((w[0] = w[1] = DBL_MAX), GF_OVERFLOW); w[0] = w[1] = 1; WITH((t.model.classes = 2), GF_INVALID_ARGUMENT); WITH(y[0] = 1e200, GF_OVERFLOW); y[0] = 0;
    WITH((t.config.validation = &t.validation), GF_INVALID_ARGUMENT);
    c.early = 1; { static double all[(N+NV)*D], ally[N+NV];
      memcpy(all,x,sizeof x); memcpy(ally,y,sizeof y);
#define EARLY(change, want) do { CHECK_OK(train(&t,&c,all,ally,NULL,0)); change; CHECK_STATUS(gf_gbdt_train(&t.model,all,ally,NULL,N,D,0,&t.config,t.base,trees,3*ROUNDS,nodes,NODES,scratch,4096,indices,1024,frames,64),want); } while (0)
      EARLY(t.validation.score_capacity = 1, GF_BUFFER_TOO_SMALL); EARLY(t.validation.rows = SIZE_MAX, GF_OVERFLOW); EARLY(all[N*D] = INFINITY, GF_INVALID_ARGUMENT); all[N*D] = 0; EARLY(ally[N] = NAN, GF_INVALID_ARGUMENT); ally[N] = 0; EARLY(ally[N] = 1e200, GF_OVERFLOW); } c.early = 0;
    CHECK_OK(train(&t,&c,x,y,w,0));
    CHECK_BAD(gf_gbdt_train(NULL,x,y,w,N,D,0,&t.config,t.base,trees,3*ROUNDS,nodes,NODES,scratch,4096,indices,1024,frames,64));
    CHECK_STATUS(gf_gbdt_train(&t.model,x,y,w,N,D,0,&t.config,t.base,trees,1,nodes,NODES,scratch,4096,indices,1024,frames,64),GF_BUFFER_TOO_SMALL);
    CHECK_STATUS(gf_gbdt_train(&t.model,x,y,w,N,D,0,&t.config,t.base,trees,3*ROUNDS,nodes,0,scratch,4096,indices,1024,frames,64),GF_BUFFER_TOO_SMALL);
    CHECK_STATUS(gf_gbdt_train(&t.model,x,y,w,N,D,0,&t.config,t.base,trees,3*ROUNDS,nodes,2,scratch,4096,indices,1024,frames,64),GF_BUFFER_TOO_SMALL);
    CHECK_BAD(gf_gbdt_train_workspace(0,0,0,0,&a,&b,&d)); CHECK_STATUS(gf_gbdt_train_workspace(SIZE_MAX/2,0,0,0,&a,&b,&d),GF_OVERFLOW); CHECK_STATUS(gf_gbdt_train_workspace(SIZE_MAX/8,0,0,3,&a,&b,&d),GF_OVERFLOW);
    CHECK_BAD(gf_gbdt_train_workspace_ex(10,0,0,0,0,&a,&b,&d)); CHECK_BAD(gf_gbdt_train_workspace_ex(0,1,0,0,0,&a,&b,&d)); CHECK_STATUS(gf_gbdt_train_workspace_ex(10,SIZE_MAX,0,0,0,&a,&b,&d),GF_OVERFLOW); CHECK_OK(gf_gbdt_train_workspace_categorical(10,3,0,0,&a,&b,&d)); CHECK(b == 10+256+3);
    /* equal-width bins without a fitted map still learn the target */
    t.config.bin_map = NULL; t.config.rounds = 100; t.config.learning_rate = .3; for (i = 0; i < N; ++i) y[i] = x[i*D]*2; CHECK_OK(gf_gbdt_train(&t.model,x,y,NULL,N,D,0,&t.config,t.base,trees,3*ROUNDS,nodes,NODES,scratch,4096,indices,1024,frames,64));
    for (i = 0; i < N; ++i) { double p; CHECK_OK(gf_gbdt_scores(&t.model,x+i*D,D,&p,1)); CHECK(fabs(p-y[i]) < .1); }
    /* bin maps */
#define BINS(data, rows, bins, cats) gf_gbdt_quantile_bins_fit(&map,data,rows,D,bins,cats,edges,D*255,counts,D,miss,D,scratch,4096)
    CHECK_BAD(BINS(NULL,N,8,NULL)); CHECK_BAD(BINS(x,N,1,NULL)); CHECK_STATUS(BINS(x,SIZE_MAX,8,NULL),GF_OVERFLOW); CHECK_STATUS(gf_gbdt_quantile_bins_fit(&map,x,N,D,256,NULL,edges,9,counts,D,NULL,0,scratch,4096),GF_BUFFER_TOO_SMALL);
    cat[0] = 2; CHECK_BAD(BINS(x,N,8,cat)); cat[0] = 0; x[2] = 300; CHECK_BAD(BINS(x,N,8,cat)); x[2] = INFINITY; CHECK_BAD(BINS(x,N,8,cat)); x[2] = 1;
    { double nan[D*2] = {NAN,1,2,-DBL_MAX,NAN,1,3,DBL_MAX}; CHECK_OK(BINS(nan,2,256,NULL)); CHECK(counts[0] == 0 && miss[0] == 1 && counts[1] == 0 && counts[2] == 1 && edges[2*255] == 2.5 && edges[3*255] == 0); }
    CHECK_BAD(gf_gbdt_quantile_sample_capacity(0,&a)); CHECK_OK(gf_gbdt_quantile_sample_capacity(100001,&a)); CHECK(a == 33334);
    CHECK_OK(BINS(x,N,8,NULL));
#define ENCODE(cats, size) gf_gbdt_bin_map_encode(&map,x,N,D,cats,encoded,size,&map)
    CHECK_BAD(gf_gbdt_bin_map_encode(NULL,x,N,D,NULL,encoded,N*D,&map)); CHECK_STATUS(gf_gbdt_bin_map_encode(&map,x,SIZE_MAX,D,NULL,encoded,N*D,&map),GF_OVERFLOW); CHECK_STATUS(ENCODE(NULL,1),GF_BUFFER_TOO_SMALL); CHECK_BAD(ENCODE(cat,N*D));
    miss[0] = 1; CHECK_BAD(ENCODE(NULL,N*D)); miss[0] = 0; edges[1] = -100; CHECK_BAD(ENCODE(NULL,N*D)); CHECK_OK(BINS(x,N,8,NULL)); x[0] = INFINITY; CHECK_BAD(ENCODE(NULL,N*D)); x[0] = 0; CHECK_OK(BINS(x,N,8,cat)); x[2] = -1; CHECK_BAD(ENCODE(cat,N*D));
}
int main(void) { reference(); inference_errors(); training_errors(); puts("tree tests passed"); return 0; }
