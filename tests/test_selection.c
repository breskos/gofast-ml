/* SPDX-License-Identifier: Apache-2.0 */
/* Splits, searches, permutation importance and anomaly detection. */
#include "support.h"
#include "gofast/anomaly.h"
#include "gofast/persist.h"
#include "gofast/explain.h"
#include "gofast/split.h"
#include "gofast/tune.h"
#include <float.h>
#define N 60

static char key[96];
static const char *join(const char *a, const char *b) { snprintf(key, sizeof key, "%s.%s", a, b); return key; }
static void same(const size_t *got, const double *want, size_t n) { size_t i; for (i = 0; i < n; ++i) CHECK((double)got[i] == want[i]); }

static void splits(const fixture *f) {
    static const double ratios[] = {.75,.001,.999}; static const char *const names[] = {"split0","split1","split2"};
    size_t *classes = fixture_indices(f,"classes",N), out[N], order[N], group[6], i, a, b, c, d;
    CHECK_OK(gf_random_kfold(N,4,5,out,N,order,N)); same(out,fixture_get(f,"regression.folds",N),N);
    CHECK_OK(gf_stratified_kfold(classes,N,3,4,5,out,N,order,N,group,6)); same(out,fixture_get(f,"classification.folds",N),N);
    for (i = 0; i < 3; ++i) {
        CHECK_OK(gf_random_split(N,ratios[i],6,out,N,order,N)); same(out,fixture_get(f,join("regression",names[i]),N),N);
        CHECK_OK(gf_stratified_split(classes,N,3,ratios[i],6,out,N,order,N,group,6)); same(out,fixture_get(f,join("classification",names[i]),N),N);
    }
    CHECK_BAD(gf_random_kfold(N,1,5,out,N,order,N)); CHECK_BAD(gf_random_kfold(N,2,5,NULL,N,order,N)); CHECK_STATUS(gf_random_kfold(N,2,5,out,N-1,order,N),GF_BUFFER_TOO_SMALL); CHECK_STATUS(gf_random_kfold(SIZE_MAX,2,5,out,N,order,N),GF_OVERFLOW);
    CHECK_BAD(gf_random_split(1,.5,6,out,N,order,N)); CHECK_STATUS(gf_random_split(N,.5,6,out,N,order,1),GF_BUFFER_TOO_SMALL);
    CHECK_OK(gf_time_fold(10,4,1,0,&a,&b,&c)); CHECK(a == 1 && b == 2 && c == 4); CHECK_OK(gf_time_fold(10,4,1,3,&a,&b,&c)); CHECK(a == 7 && b == 8 && c == 10);
    CHECK_BAD(gf_time_fold(10,4,2,0,&a,&b,&c)); CHECK_BAD(gf_time_fold(10,1,0,0,&a,&b,&c)); CHECK_STATUS(gf_time_fold(SIZE_MAX,4,0,0,&a,&b,&c),GF_OVERFLOW);
    { double t[] = {5,1,2,3,3,9}; size_t o[] = {1,2,3,4,0,5};
#define SECONDS(rows, sel, gap, fold) gf_time_fold_seconds(t,o,rows,sel,2,gap,fold,&a,&b,&c,&d)
      CHECK_OK(SECONDS(6,6,0,0)); CHECK(a == 0 && b == 2 && c == 2 && d == 4); CHECK_OK(SECONDS(6,6,1.5,1)); CHECK(b == 4 && c == 4 && d == 6); CHECK_OK(SECONDS(6,6,2,1)); CHECK(b == 2);
      CHECK_OK(SECONDS(6,3,0,0)); CHECK(a == 3 && c == 4 && d == 5); CHECK_BAD(SECONDS(6,2,0,0)); CHECK_BAD(SECONDS(6,6,-1,0)); CHECK_STATUS(SECONDS(SIZE_MAX,6,0,0),GF_OVERFLOW);
      o[1] = 3; o[2] = 2; CHECK_BAD(SECONDS(6,6,0,0)); o[1] = 2; o[2] = 4; o[3] = 3; CHECK_BAD(SECONDS(6,6,0,0)); o[2] = 3; o[3] = 9; CHECK_BAD(SECONDS(6,6,0,0)); o[3] = 4;
      t[1] = t[2] = t[3] = t[4] = -DBL_MAX; CHECK_STATUS(SECONDS(6,6,DBL_MAX,0),GF_OVERFLOW); }
    free(classes);
}
static gf_status failing(const double *c, size_t n, const size_t *a, size_t rows, size_t fold, void *user, double *score, size_t *iterations) {
    (void)c; (void)n; (void)a; (void)rows; (void)fold; *score = *(double *)user; *iterations = 1; return *score == 7 ? GF_CANCELLED : GF_OK;
}
static void searches(const fixture *f) {
    static const char *const names[] = {"rmse","mae","r2","accuracy","log_loss"}; double *x = fixture_get(f,"x",3*N), *y = fixture_get(f,"y",N), penalties[] = {.01,.3,5}, scores[12], *scratch;
    size_t *classes = fixture_indices(f,"classes",N), indices[N], i, j, need, need2, ni, best, picked[6], space[11]; gf_tune_trial trials[3]; gf_logistic_config config = {0,0,0};
    CHECK_OK(gf_tune_regression_workspace(N,3,&need)); CHECK_OK(gf_tune_logistic_workspace(N,3,3,&need2,&ni)); CHECK(ni == N); if (need2 > need) need = need2;
    scratch = (double *)malloc(need*sizeof(double)); CHECK(scratch);
    for (i = 0; i < 5; ++i) {
        size_t *folds = fixture_indices(f,join(names[i],"assignment"),N); double *want;
        if (i < 3) CHECK_OK(gf_tune_regression(x,y,N,3,penalties,3,folds,4,(gf_regression_metric)i,scores,12,trials,3,&best,scratch,need));
        else CHECK_OK(gf_tune_logistic(x,classes,N,3,3,penalties,3,folds,4,(gf_classification_metric)(i-3),&config,scores,12,trials,3,&best,scratch,need,indices,N));
        CHECK_ALL_NEAR(scores,fixture_get(f,join(names[i],"scores"),12),12,i < 3 ? 1e-12 : 1e-5); want = fixture_get(f,join(names[i],"trials"),6);
        for (j = 0; j < 3; ++j) { CHECK_NEAR(trials[j].mean,want[2*j],1e-5); CHECK_NEAR(trials[j].standard_deviation,want[2*j+1],1e-5); }
        CHECK((double)best == fixture_get(f,join(names[i],"best"),1)[0]);
        if (i == 4) {
            CHECK_BAD(gf_tune_logistic(NULL,classes,N,3,3,penalties,3,folds,4,GF_TUNE_ACCURACY,&config,scores,12,trials,3,&best,scratch,need,indices,N)); CHECK_STATUS(gf_tune_logistic(x,classes,N,3,3,penalties,3,folds,4,GF_TUNE_ACCURACY,&config,scores,12,trials,3,&best,scratch,1,indices,N),GF_BUFFER_TOO_SMALL);
            CHECK_BAD(gf_tune_regression(NULL,y,N,3,penalties,3,folds,4,GF_TUNE_R2,scores,12,trials,3,&best,scratch,need)); CHECK_STATUS(gf_tune_regression(x,y,N,3,penalties,3,folds,4,GF_TUNE_R2,scores,12,trials,3,&best,scratch,1),GF_BUFFER_TOO_SMALL);
            CHECK_STATUS(gf_tune_regression(x,y,N,3,penalties,3,folds,4,GF_TUNE_R2,scores,11,trials,3,&best,scratch,need),GF_BUFFER_TOO_SMALL); CHECK_STATUS(gf_tune_regression(x,y,N,3,penalties,SIZE_MAX,folds,4,GF_TUNE_R2,scores,12,trials,3,&best,scratch,need),GF_OVERFLOW);
            penalties[0] = NAN; CHECK_BAD(gf_tune_regression(x,y,N,3,penalties,3,folds,4,GF_TUNE_R2,scores,12,trials,3,&best,scratch,need)); penalties[0] = -1; CHECK_BAD(gf_tune_regression(x,y,N,3,penalties,3,folds,4,GF_TUNE_R2,scores,12,trials,3,&best,scratch,need)); penalties[0] = 0;
            { double v = 7; CHECK_STATUS(gf_tune_search(penalties,3,1,folds,N,4,0,failing,&v,scores,12,trials,3,&best),GF_CANCELLED); v = NAN; CHECK_STATUS(gf_tune_search(penalties,3,1,folds,N,4,0,failing,&v,scores,12,trials,3,&best),GF_OVERFLOW);
              v = 1; CHECK_OK(gf_tune_search(penalties,3,1,folds,N,4,1,failing,&v,scores,12,trials,3,&best)); CHECK(best == 0 && trials[2].iterations == 4); }
            classes[0] = 3; CHECK_BAD(gf_tune_logistic(x,classes,N,3,3,penalties,3,folds,4,GF_TUNE_ACCURACY,&config,scores,12,trials,3,&best,scratch,need,indices,N)); classes[0] = 0;
            y[0] = NAN; CHECK_BAD(gf_tune_regression(x,y,N,3,penalties,3,folds,4,GF_TUNE_R2,scores,12,trials,3,&best,scratch,need)); folds[0] = 4; CHECK_BAD(gf_tune_regression(x,y,N,3,penalties,3,folds,4,GF_TUNE_R2,scores,12,trials,3,&best,scratch,need));
            for (j = 0; j < N; ++j) folds[j] = 0;
            CHECK_BAD(gf_tune_regression(x,y,N,3,penalties,3,folds,4,GF_TUNE_R2,scores,12,trials,3,&best,scratch,need));
        }
        free(folds);
    }
    CHECK_BAD(gf_tune_regression_workspace(0,3,&need)); CHECK_BAD(gf_tune_regression_workspace(1,0,&need)); CHECK_STATUS(gf_tune_regression_workspace(SIZE_MAX,3,&need),GF_OVERFLOW); CHECK_STATUS(gf_tune_regression_workspace(SIZE_MAX/8,1,&need),GF_OVERFLOW);
    CHECK_BAD(gf_tune_logistic_workspace(0,3,3,&need,&ni)); CHECK_BAD(gf_tune_logistic_workspace(1,0,3,&need,&ni)); CHECK_STATUS(gf_tune_logistic_workspace(SIZE_MAX,3,3,&need,&ni),GF_OVERFLOW); CHECK_STATUS(gf_tune_logistic_workspace(SIZE_MAX/3,3,3,&need,&ni),GF_OVERFLOW); CHECK_STATUS(gf_tune_logistic_workspace(SIZE_MAX/8,1,2,&need,&ni),GF_OVERFLOW);
    CHECK_OK(gf_tune_sample(11,6,9,picked,space)); same(picked,fixture_get(f,"sample",6),6); CHECK_OK(gf_tune_sample(6,6,9,picked,space)); for (i = 0; i < 6; ++i) CHECK(picked[i] == i);
    CHECK_BAD(gf_tune_sample(3,4,9,picked,space)); CHECK_STATUS(gf_tune_sample(SIZE_MAX,4,9,picked,space),GF_OVERFLOW);
    { double a[] = {1,2}, b[] = {3,4,5}, grid[12], nan = NAN; gf_tune_axis axes[2] = {{a,2},{b,3}};
      CHECK_OK(gf_tune_grid(axes,2,grid,12,&need)); CHECK(need == 6 && grid[0] == 1 && grid[1] == 3 && grid[2] == 1 && grid[3] == 4 && grid[10] == 2 && grid[11] == 5);
      CHECK_STATUS(gf_tune_grid(axes,2,grid,11,&need),GF_BUFFER_TOO_SMALL); CHECK_BAD(gf_tune_grid(axes,2,NULL,12,&need)); CHECK_BAD(gf_tune_grid(axes,0,grid,12,&need)); axes[1].count = 0; CHECK_BAD(gf_tune_grid_count(axes,2,&need)); axes[1].count = SIZE_MAX; CHECK_STATUS(gf_tune_grid_count(axes,2,&need),GF_OVERFLOW);
      axes[1].values = &nan; axes[1].count = 1; CHECK_BAD(gf_tune_grid_count(axes,2,&need)); }
    free(scratch); free(classes);
}
typedef struct { double *x, *y; double fail; size_t calls; } view;
static gf_status rmse(size_t feature, const size_t *order, size_t rows, void *user, double *score) {
    view *v = (view *)user; size_t i, j; double sum = 0;
    if (v->fail && v->calls++ >= 1) { *score = v->fail; return v->fail == 9 ? GF_CANCELLED : GF_OK; }
    CHECK((feature == SIZE_MAX) == (order == NULL));
    for (i = 0; i < rows; ++i) { double r[3], d; for (j = 0; j < 3; ++j) r[j] = v->x[3*(j == feature ? order[i] : i)+j]; d = v->y[i]-2*r[0]+r[1]; sum += d*d; }
    *score = sum/(double)rows; return GF_OK;
}
static void importance(const fixture *f) {
    view v; gf_importance result[3]; double drops[12], *want = fixture_get(f,"importance",9); size_t order[N], i;
    v.x = fixture_get(f,"x",3*N); v.y = fixture_get(f,"y",N); v.fail = 0; v.calls = 0;
#define IMPORTANCE(repeats, capacity) gf_permutation_importance(3,N,repeats,0,10,rmse,&v,result,3,drops,capacity,order,N)
    CHECK_OK(IMPORTANCE(4,12));
    for (i = 0; i < 3; ++i) { CHECK((double)result[i].feature == want[3*i]); CHECK_NEAR(result[i].mean,want[3*i+1],1e-12); CHECK_NEAR(result[i].standard_deviation,want[3*i+2],1e-12); }
    CHECK_ALL_NEAR(drops,fixture_get(f,"importance_drops",12),12,1e-12);
    CHECK_STATUS(IMPORTANCE(0,12),GF_BUFFER_TOO_SMALL); CHECK_STATUS(IMPORTANCE(SIZE_MAX,12),GF_OVERFLOW); CHECK_BAD(gf_permutation_importance(3,1,4,0,10,rmse,&v,result,3,drops,12,order,N));
    CHECK_OK(IMPORTANCE(1,12)); CHECK(result[0].standard_deviation == 0); v.fail = 9; v.calls = 0; CHECK_STATUS(IMPORTANCE(4,12),GF_CANCELLED); v.calls = 1; CHECK_STATUS(IMPORTANCE(4,12),GF_CANCELLED);
    v.fail = INFINITY; v.calls = 0; CHECK_STATUS(IMPORTANCE(4,12),GF_OVERFLOW); v.calls = 1; CHECK_STATUS(IMPORTANCE(4,12),GF_OVERFLOW);
}
static void anomalies(const fixture *f) {
    gf_hst d, bad; gf_hst_config config = {7,5,40,.05,3}, zero = {0,0,0,0,0}; size_t nd, ni, nm, i, run; double *storage, s, *x, *want; uint32_t *dims, *mass;
    for (run = 0; run < 2; ++run) {
        size_t n = run ? 300 : 240, window = run ? 256 : 40; const gf_hst_config *c = run ? &zero : &config;
        CHECK_OK(gf_hst_workspace(2,c,&nd,&ni,&nm)); storage = (double *)malloc(nd*sizeof(double)); dims = (uint32_t *)malloc(ni*sizeof *dims); mass = (uint32_t *)malloc(nm*sizeof *mass); CHECK(storage && dims && mass);
        CHECK_STATUS(gf_hst_init(&d,2,c,storage,nd-1,dims,ni,mass,nm),GF_BUFFER_TOO_SMALL); CHECK_OK(gf_hst_init(&d,2,c,storage,nd,dims,ni,mass,nm));
        x = fixture_get(f,run ? "default_stream" : "stream",2*n); want = fixture_get(f,run ? "default_scores" : "stream_scores",n-window);
        CHECK_STATUS(gf_hst_score(&d,x,2,&s),GF_END);
        for (i = 0; i < n; ++i) { if (i >= window) { CHECK_OK(gf_hst_score(&d,x+2*i,2,&s)); CHECK(s == want[i-window]); } CHECK_OK(gf_hst_learn(&d,x+2*i,2)); }
        CHECK(d.builds == (run ? 1 : 2)); CHECK_OK(gf_hst_threshold(&d,&s)); CHECK_NEAR(s,run ? .99 : .95,1e-15);
        s = NAN; CHECK_BAD(gf_hst_learn(&d,&s,1+1)); CHECK_STATUS(gf_hst_learn(&d,x,1),GF_DIMENSION_MISMATCH); CHECK_BAD(gf_hst_score(&d,x,2,NULL)); CHECK_BAD(gf_hst_score(NULL,x,2,&s));
        bad = d; bad.seen = UINT64_MAX; CHECK_STATUS(gf_hst_learn(&bad,x,2),GF_OVERFLOW); bad = d; bad.current_count = window; CHECK_BAD(gf_hst_learn(&bad,x,2)); bad.config.share = 1; CHECK_BAD(gf_hst_threshold(&bad,&s));
        free(storage); free(dims); free(mass);
    }
    { double st[4000], v[2]; uint32_t dd[4000], mm[4000]; gf_hst_config c = {1,2,10,0,0}; int big;
      for (big = 0; big < 3; ++big) { CHECK_OK(gf_hst_init(&d,2,&c,st,4000,dd,4000,mm,4000)); if (big == 2) d.builds = UINT64_MAX;
        for (i = 0; i < 10; ++i) { v[0] = big == 1 ? (i ? DBL_MAX : -DBL_MAX) : 3; v[1] = 0; if (i < 9 || !big) CHECK_OK(gf_hst_learn(&d,v,2)); else CHECK_STATUS(gf_hst_learn(&d,v,2),GF_OVERFLOW); } }
      CHECK_OK(gf_hst_init(&d,2,&c,st,4000,dd,4000,mm,4000)); for (i = 0; i < 10; ++i) { v[0] = i ? DBL_MAX/2 : -DBL_MAX/3; CHECK_STATUS(gf_hst_learn(&d,v,2),i < 9 ? GF_OK : GF_OVERFLOW); } }
    config.depth = 17; CHECK_BAD(gf_hst_workspace(2,&config,&nd,&ni,&nm)); CHECK_BAD(gf_hst_workspace(0,&zero,&nd,&ni,&nm)); CHECK_BAD(gf_hst_workspace(2,&zero,NULL,&ni,&nm)); CHECK_BAD(gf_hst_init(NULL,2,&zero,&s,1,NULL,1,NULL,1));
}
/* A detector saved after 155 records goes on like the original. */
static void saved_detector(const fixture *f) {
    size_t n, nd, ni, nm, i, size, written; double *x = fixture_get(f,"stream",480), *want = fixture_get(f,"stream_scores",200), s, *storage; uint32_t *dims, *mass; char *json; gf_hst d; gf_hst_config c = {7,5,40,.05,3};
    CHECK_OK(gf_hst_workspace(2,&c,&nd,&ni,&nm)); storage = malloc(nd*sizeof(double)); dims = malloc(ni*sizeof *dims); mass = malloc(nm*sizeof *mass); CHECK(storage && dims && mass);
    CHECK_OK(gf_hst_init(&d,2,&c,storage,nd,dims,ni,mass,nm)); for (i = 0; i < 155; ++i) CHECK_OK(gf_hst_learn(&d,x+2*i,2));
    CHECK_OK(gf_hst_json_size(&d,&size)); json = malloc(size); CHECK(json); CHECK_OK(gf_hst_json_write(&d,json,size,&written)); CHECK(written == size);
    memset(storage,0,nd*sizeof(double)); CHECK_OK(gf_hst_json_config(json,size,&c,&n)); CHECK(n == 2 && c.trees == 7);
    for (i = 0; i < size; i += 7) CHECK(gf_hst_json_read(json,i,&d,storage,nd,dims,ni,mass,nm) != GF_OK);
    CHECK_OK(gf_hst_json_read(json,size,&d,storage,nd,dims,ni,mass,nm));
    for (i = 155; i < 240; ++i) { CHECK_OK(gf_hst_score(&d,x+2*i,2,&s)); CHECK(s == want[i-40]); CHECK_OK(gf_hst_learn(&d,x+2*i,2)); }
    free(json); free(storage); free(dims); free(mass);
}
int main(void) {
    fixture f = fixture_open("tests/fixtures/selection.txt");
    splits(&f); importance(&f); anomalies(&f); saved_detector(&f); searches(&f); fixture_close(&f); puts("selection tests passed"); return 0;
}
