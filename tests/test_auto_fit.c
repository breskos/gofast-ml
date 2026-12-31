/* SPDX-License-Identifier: Apache-2.0 */
/* Automatic model choice on data with a known structure. */
#include "support.h"
#include "gofast/auto_fit.h"
#include "gofast/onnx.h"
static const char *const statuses[] = {"not compared","eligible","chosen","too large","too slow","slow training","invalid"};
static void show(const char *title, const gf_auto_fit_report *r, const gf_auto_model *m, size_t bytes) {
    size_t i; printf("%s: %lu rungs, %.0f of %.0f KB\n", title, (unsigned long)r->rungs, (double)m->bytes/1024, (double)bytes/1024);
    if (r->tuning.trials) printf("  tuning: %lu settings, %.4f +- %.4f%s\n",(unsigned long)r->tuning.trials,r->tuning.after.mean,r->tuning.after.standard_deviation,r->tuning.accepted ? ", accepted" : "");
    for (i = 0; i < r->count; ++i) printf("  %-13s%s %8.4f +- %.4f %8.0f ns %7lu B %s%s%s\n", r->results[i].name, r->results[i].weighted ? "w" : " ", r->results[i].measured.mean, r->results[i].measured.standard_deviation, r->results[i].measured.latency_seconds*1e9, (unsigned long)r->results[i].measured.model_bytes, statuses[r->results[i].status], r->results[i].pruned ? ", pruned" : "", r->results[i].failed ? ", failed" : "");
}
static double held_out(const gf_auto_model *m, const double *x, const double *y, size_t from, size_t to, size_t d) {
    double sum = 0, out[3], scratch[4096]; size_t i, label = 0; CHECK(m->scratch_doubles <= 4096);
    for (i = from; i < to; ++i) { CHECK_OK(gf_auto_predict(m,x+i*d,d,out,m->classes ? m->classes : 1,&label,scratch,4096)); sum += m->classes ? (double)label == y[i] : (out[0]-y[i])*(out[0]-y[i]); }
    return m->classes ? sum/(double)(to-from) : sqrt(sum/(double)(to-from));
}
/* A file gives the same predictions; damaged files fail. */
static void reload(const gf_auto_model *m, const double *x, size_t rows, size_t d) {
    size_t bytes, need, i, la = 0, lb = 0, k = m->classes ? m->classes : 1; unsigned char *file; void *memory; gf_auto_model back; double a[3], b[3], s[4096];
    CHECK_OK(gf_auto_model_size(m,&bytes)); file = malloc(bytes); CHECK(file); CHECK_OK(gf_auto_model_write(m,file,bytes,&i)); CHECK(i == bytes); CHECK_STATUS(gf_auto_model_write(m,file,bytes-1,&i),GF_BUFFER_TOO_SMALL); CHECK_OK(gf_auto_model_write(m,file,bytes,&i));
    CHECK_OK(gf_auto_model_open(file,bytes,&need)); memory = malloc(need); CHECK(memory); CHECK_STATUS(gf_auto_model_read(file,bytes,memory,need-1,&back),GF_BUFFER_TOO_SMALL); CHECK_OK(gf_auto_model_read(file,bytes,memory,need,&back));
    for (i = 0; i < rows; ++i) { CHECK_OK(gf_auto_predict(m,x+i*d,d,a,k,&la,s,4096)); CHECK_OK(gf_auto_predict(&back,x+i*d,d,b,k,&lb,s,4096)); CHECK(!memcmp(a,b,k*sizeof *a) && la == lb); }
    for (i = 0; i < bytes; i += 1+bytes/50) { file[i] ^= 4; CHECK(gf_auto_model_open(file,bytes,&need) != GF_OK); file[i] ^= 4; } CHECK(gf_auto_model_open(file,bytes/2,&need) != GF_OK);
    printf("  file of %lu bytes\n",(unsigned long)bytes); free(memory); free(file);
}
static void onnx(const gf_auto_model *m, const double *x, size_t rows, size_t d) { /* and back */
    size_t n, cap = 4*m->bytes+20000, i, label; void *room = malloc(m->bytes+4096), *file = malloc(cap), *back = malloc(40*cap); gf_onnx_model o; gf_onnx_report r; double a[3], b[3], s[4096]; size_t k = m->classes ? m->classes : 1; CHECK(room && file && back); CHECK_OK(gf_onnx_auto_write(m,room,m->bytes+4096,file,cap,&n)); CHECK_OK(gf_onnx_read(file,n,back,40*cap,&o,&r)); for (i = 0; i < rows; ++i) { CHECK_OK(gf_auto_predict(m,x+i*d,d,a,k,&label,s,4096)); CHECK_OK(gf_onnx_predict(&o,x+i*d,d,b,k,s,4096)); CHECK_ALL_NEAR(b,a,k,1e-5); } printf("  ONNX of %lu bytes\n",(unsigned long)n); free(room); free(file); free(back);
}
static void explain(const gf_auto_model *m, const double *x, size_t d, double *phi) {
    static const size_t groups[] = {0,1,2,3}; size_t need, i; gf_auto_explanation e; double *scratch, sum; CHECK_OK(gf_auto_explain_scratch(m,d,&need)); scratch = malloc(need*sizeof *scratch); CHECK(scratch);
    CHECK_OK(gf_auto_explain(m,x,d,0,groups,d,&e,phi,scratch,need)); sum = e.base; for (i = 0; i < d; ++i) sum += phi[i]; CHECK(fabs(sum-e.value) < 1e-9 && e.exact); free(scratch);
}
static int stop_after(void *user) { int *n = (int *)user; return --*n < 0; }
int main(void) {
    enum { N = 900, T = 700, D = 4 }; static double x[N*D], y[N], t[N]; size_t i, need; gf_auto_data d; gf_auto_config c; gf_auto_model m; gf_auto_fit_report r; void *memory; gf_random g; double error; unsigned char categorical[D] = {0,0,1,0};
    gf_random_init(&g,1); memset(&d,0,sizeof d); d.inputs = x; d.targets = y; d.rows = T; d.features = D; memset(&c,0,sizeof c);
#define RUN(want) do { CHECK_OK(gf_auto_fit_memory(&d,&c,&need)); memory = malloc(need); CHECK(memory); CHECK_STATUS(gf_auto_fit(&d,&c,memory,need,&m,&r), want); } while (0)
    /* a line: the simplest model wins */
    for (i = 0; i < N; ++i) { size_t j; for (j = 0; j < D; ++j) x[i*D+j] = gf_random_normal(&g); y[i] = 3*x[i*D]-2*x[i*D+1]+5+.1*gf_random_normal(&g); }
    RUN(GF_OK); show("line",&r,&m,need); CHECK(r.results[r.winner].learner == GF_AUTO_LINEAR); CHECK(held_out(&m,x,y,T,N,D) < .12); reload(&m,x,N,D); onnx(&m,x,N,D);
    CHECK(r.has_interval && m.has_interval && fabs(m.interval_high-m.interval_low-.256) < .05); CHECK(r.tuning.trials == 5 && !r.tuning.accepted);
    { double phi[D], mean = 0; for (i = 0; i < T; ++i) mean += x[i*D]/T; explain(&m,x,D,phi); CHECK(fabs(phi[0]-3*(x[0]-mean)) < .05 && fabs(phi[2]) < .05); } free(memory);
    /* rules on categories with missing values: trees or a combination */
    d.categorical = categorical; d.classes = 3;
    for (i = 0; i < N; ++i) { double *v = x+i*D; v[2] = (double)gf_random_below(&g,12); y[i] = (int)v[2]%3 == 0 ? (v[0] > 0) : v[1] > .3 ? 2 : (v[3] > 0); if (gf_random_uniform(&g) < .1) v[0] = NAN; }
    c.goal = GF_AUTO_ACCURACY; RUN(GF_OK); { size_t w; double none[4]; CHECK_STATUS(gf_onnx_auto_write(&m,none,sizeof none,none,sizeof none,&w),m.members[0].native ? GF_BUFFER_TOO_SMALL : GF_INVALID_FORMAT); } show("rules",&r,&m,need); CHECK(r.score == GF_AUTO_SCORE_ACCURACY); CHECK(r.results[r.winner].learner != GF_AUTO_LINEAR); error = held_out(&m,x,y,T,N,D); printf("  held out %.3f\n",error); CHECK(error > .88); reload(&m,x,N,D); { double phi[D]; explain(&m,x+D,D,phi); }
    { gf_auto_model again; gf_auto_fit_report r2; void *other = malloc(need); double a[3], b[3], s[4096]; size_t la, lb; CHECK_OK(gf_auto_fit(&d,&c,other,need,&again,&r2)); CHECK(r2.winner == r.winner); for (i = T; i < N; ++i) { CHECK_OK(gf_auto_predict(&m,x+i*D,D,a,3,&la,s,4096)); CHECK_OK(gf_auto_predict(&again,x+i*D,D,b,3,&lb,s,4096)); CHECK(!memcmp(a,b,sizeof a) && la == lb); } free(other); }
    free(memory); c.goal = GF_AUTO_SIZE; c.max_model_bytes = 3000; RUN(GF_OK); show("small",&r,&m,need); CHECK(r.results[r.winner].measured.model_bytes <= 3000); free(memory);
    c.max_model_bytes = 1; RUN(GF_END); CHECK(r.winner == SIZE_MAX); free(memory); c.max_model_bytes = 0; c.goal = GF_AUTO_BALANCED;
    /* a rare class with a threshold */
    d.categorical = NULL; d.classes = 2; { static const gf_threshold_goal goal = {GF_THRESHOLD_MAX_FPR,.1,0,0}; c.threshold = &goal;
      for (i = 0; i < N; ++i) { size_t j; for (j = 0; j < D; ++j) x[i*D+j] = gf_random_normal(&g); y[i] = x[i*D]+x[i*D+1]*x[i*D+1]+.7*gf_random_normal(&g) > 3.4; }
      RUN(GF_OK); show("rare",&r,&m,need); printf("  log loss %.4f platt %.4f isotonic %.4f, threshold %.3f recall %.2f false alarms %.3f\n",r.loss_before,r.loss_platt,r.loss_isotonic,r.threshold.value,r.threshold.recall,r.threshold.false_positive_rate);
      reload(&m,x,N,D); CHECK(r.imbalanced && r.score == GF_AUTO_SCORE_BALANCED_ACCURACY && r.has_threshold && m.has_threshold && r.threshold.false_positive_rate <= .1 && r.threshold.recall > .6); free(memory); c.threshold = NULL; }
    /* time order: a trend must be scored on the future */
    d.classes = 0; d.times = t; for (i = 0; i < N; ++i) { t[i] = (double)((i*37)%N); x[i*D] = t[i]/100; y[i] = 2*x[i*D]+x[i*D+1]; }
    c.without_ensembles = 1; RUN(GF_OK); show("trend",&r,&m,need); CHECK(r.results[r.winner].learner == GF_AUTO_LINEAR); CHECK(r.results[1].measured.mean > 5*r.results[0].measured.mean); free(memory);
    /* lags in their own columns, used by two more candidates */
    d.times = t; for (i = 0; i < N; ++i) t[i] = (double)i; for (i = 0; i < N; ++i) { size_t j; for (j = 0; j < D; ++j) x[i*D+j] = gf_random_normal(&g); y[i] = (i ? .9*y[i-1] : 0)+gf_random_normal(&g); x[i*D+3] = i ? y[i-1] : NAN; }
    d.base_features = 3; RUN(GF_OK); show("lags",&r,&m,need); CHECK(!strcmp(r.results[r.winner].name,"linear-lags")); reload(&m,x,N,D); free(memory); c.probe = c.compare_only = 1; RUN(GF_OK); CHECK(r.count == 4 && r.winner != SIZE_MAX); free(memory); c.probe = c.compare_only = 0; d.base_features = 0;
    for (i = 0; i < N; ++i) x[i*D] = y[i] = (double)i;
    /* a budget keeps what is complete; too little memory is reported */
    d.times = NULL; { int left = 7; c.should_stop = stop_after; c.user = &left; RUN(GF_OK); CHECK(r.stopped && r.count >= 1); free(memory); left = 2; RUN(GF_CANCELLED); free(memory); c.should_stop = NULL; }
    memory = malloc(need); CHECK_STATUS(gf_auto_fit(&d,&c,memory,need/50,&m,&r),GF_BUFFER_TOO_SMALL); free(memory); x[0] = INFINITY; CHECK_BAD(gf_auto_fit_memory(&d,&c,&need));
    /* a larger table drops weak candidates early */
    { enum { M = 5000 }; double *big = malloc(M*2*sizeof *big), *by = malloc(M*sizeof *by); CHECK(big && by); memset(&d,0,sizeof d); d.inputs = big; d.targets = by; d.rows = 4000; d.features = 2; d.classes = 2; memset(&c,0,sizeof c);
      for (i = 0; i < M; ++i) { double turn = gf_random_uniform(&g)*8, arm = (double)(i%2)*3.14159; big[2*i] = turn*cos(turn+arm)+.1*gf_random_normal(&g); big[2*i+1] = turn*sin(turn+arm)+.1*gf_random_normal(&g); by[i] = (double)(i%2); }
      c.without_calibration = 1; RUN(GF_OK); show("spirals",&r,&m,need); CHECK(r.rungs > 1 && r.results[0].pruned); onnx(&m,big,500,2); free(memory); c.without_trees = c.without_linear = 1; c.without_tuning = 1; RUN(GF_OK); onnx(&m,big,500,2); error = held_out(&m,big,by,4000,M,2); printf("  held out %.3f\n",error); CHECK(error > .9); free(memory); free(big); free(by); }
    puts("automatic model choice tests passed"); return 0;
}
