/* SPDX-License-Identifier: Apache-2.0 */
/* Calibration, thresholds, score metrics and losses against the Go reference. */
#include "support.h"
#include "gofast/calibration.h"
#include "gofast/evaluation.h"
#include "gofast/loss.h"
#include <float.h>
#define ROWS 60

static char key[96];
static void calibration_reference(void) {
    fixture f = fixture_open("tests/fixtures/calibration.txt"); size_t k, c, i, picked;
    double slope[3], intercept[3], x[3*ROWS], y[3*ROWS], ss[ROWS], out[3]; unsigned char ts[ROWS];
    gf_calibration_item items[ROWS]; size_t blocks[ROWS], offsets[4]; gf_calibration m, broken;
    for (k = 2; k <= 3; ++k) {
        double *scores, *want; size_t *actual, cal = k == 2 ? 1 : 3;
        snprintf(key, sizeof key, "k%u.scores", (unsigned)k); scores = fixture_get(&f, key, ROWS*k);
        snprintf(key, sizeof key, "k%u.actual", (unsigned)k); actual = fixture_indices(&f, key, ROWS);
        CHECK_OK(gf_calibration_fit_platt(&m,scores,actual,ROWS,k,slope,intercept,3,ss,ts,ROWS));
        for (c = 0; c < cal; ++c) {
            snprintf(key, sizeof key, "k%u.platt.ab%u", (unsigned)k, (unsigned)c); want = fixture_get(&f, key, 2);
            /* Newton stops within rounding noise of the loss, not of the slope. */
            CHECK_NEAR(slope[c], want[0], 1e-7); CHECK_NEAR(intercept[c], want[1], 1e-7);
        }
        snprintf(key, sizeof key, "k%u.platt.applied", (unsigned)k); want = fixture_get(&f, key, ROWS*k);
        for (i = 0; i < ROWS; ++i) {
            CHECK_OK(gf_calibration_apply(&m,scores+i*k,k,out,k,0,0,&picked)); CHECK_ALL_NEAR(out, want+i*k, k, 1e-7);
            CHECK(out[picked] >= out[0] && out[picked] >= out[1]);
        }
        CHECK_OK(gf_calibration_apply(&m,scores,k,out,k,1,1,&picked)); CHECK(picked == 1);
        CHECK_BAD(gf_calibration_apply(&m,scores,k,out,k,1,k,&picked));
        CHECK_STATUS(gf_calibration_apply(&m,scores,k+1,out,k,0,0,&picked), GF_DIMENSION_MISMATCH);
        broken = m; broken.slope = NULL; CHECK_BAD(gf_calibration_apply(&broken,scores,k,out,k,0,0,&picked));
        broken = m; broken.kind = (gf_calibration_kind)9; CHECK_BAD(gf_calibration_apply(&broken,scores,k,out,k,0,0,&picked));
        slope[0] = NAN; CHECK_BAD(gf_calibration_apply(&m,scores,k,out,k,0,0,&picked));
        CHECK_STATUS(gf_calibration_fit_platt(&m,scores,actual,ROWS,k,slope,intercept,cal-1,ss,ts,ROWS), GF_BUFFER_TOO_SMALL);
        CHECK_BAD(gf_calibration_fit_platt(NULL,scores,actual,ROWS,k,slope,intercept,3,ss,ts,ROWS));

        CHECK_OK(gf_calibration_fit_isotonic(&m,scores,actual,ROWS,k,offsets,4,x,y,3*ROWS,ss,ts,items,blocks,ROWS));
        for (c = 0; c < cal; ++c) {
            size_t n = offsets[c+1]-offsets[c];
            snprintf(key, sizeof key, "k%u.isotonic.x%u", (unsigned)k, (unsigned)c); CHECK_ALL_NEAR(x+offsets[c], fixture_get(&f, key, n), n, 1e-12);
            snprintf(key, sizeof key, "k%u.isotonic.y%u", (unsigned)k, (unsigned)c); CHECK_ALL_NEAR(y+offsets[c], fixture_get(&f, key, n), n, 1e-12);
        }
        snprintf(key, sizeof key, "k%u.isotonic.applied", (unsigned)k); want = fixture_get(&f, key, ROWS*k);
        for (i = 0; i < ROWS; ++i) {
            CHECK_OK(gf_calibration_apply(&m,scores+i*k,k,out,k,0,0,&picked)); CHECK_ALL_NEAR(out, want+i*k, k, 1e-12);
        }
        broken = m; broken.step_count++; CHECK_BAD(gf_calibration_apply(&broken,scores,k,out,k,0,0,&picked));
        offsets[1] = 0; if (k == 3) CHECK_BAD(gf_calibration_apply(&m,scores,k,out,k,0,0,&picked));
        CHECK_STATUS(gf_calibration_fit_isotonic(&m,scores,actual,ROWS,k,offsets,cal,x,y,3*ROWS,ss,ts,items,blocks,ROWS), GF_BUFFER_TOO_SMALL);
        CHECK_BAD(gf_calibration_fit_isotonic(&m,scores,actual,ROWS,1,offsets,4,x,y,3*ROWS,ss,ts,items,blocks,ROWS));
        CHECK_BAD(gf_calibration_fit_isotonic(&m,scores,actual,ROWS,k,NULL,4,x,y,3*ROWS,ss,ts,items,blocks,ROWS));
        CHECK_STATUS(gf_calibration_fit_isotonic(&m,scores,actual,SIZE_MAX,k,offsets,4,x,y,3*ROWS,ss,ts,items,blocks,ROWS), GF_OVERFLOW);
        actual[0] = k; CHECK_BAD(gf_calibration_fit_platt(&m,scores,actual,ROWS,k,slope,intercept,3,ss,ts,ROWS)); actual[0] = 0;
        scores[0] = NAN; CHECK_BAD(gf_calibration_fit_platt(&m,scores,actual,ROWS,k,slope,intercept,3,ss,ts,ROWS));
        CHECK_BAD(gf_calibration_apply(&m,scores,k,out,k,0,0,&picked));
        free(actual);
    }
    { double p; unsigned char t[2] = {0,2}; double s[2] = {.1,.2}, big[2] = {DBL_MAX,DBL_MAX}; size_t n;
      CHECK_BAD(gf_platt_fit(s,t,2,&p,&p)); CHECK_BAD(gf_platt_fit(NULL,t,2,&p,&p)); CHECK_BAD(gf_isotonic_fit(s,t,2,x,y,&n,items,blocks));
      CHECK_BAD(gf_isotonic_fit(s,t,0,x,y,&n,items,blocks)); CHECK_STATUS(gf_isotonic_fit(s,t,SIZE_MAX,x,y,&n,items,blocks), GF_OVERFLOW);
      t[0] = 1; t[1] = 0; CHECK_STATUS(gf_isotonic_fit(big,t,2,x,y,&n,items,blocks), GF_OVERFLOW);
      CHECK_BAD(gf_platt_apply(.5,INFINITY,0,&p)); CHECK_STATUS(gf_platt_apply(1,DBL_MAX,-DBL_MAX,&p), GF_OK);
      CHECK_BAD(gf_isotonic_apply(x,y,0,.5,&p)); x[0] = 1; x[1] = 0; y[0] = y[1] = .5; CHECK_BAD(gf_isotonic_apply(x,y,2,.5,&p));
      x[0] = -DBL_MAX; x[1] = DBL_MAX; y[0] = 0; y[1] = 1; CHECK_OK(gf_isotonic_apply(x,y,2,0,&p)); CHECK_NEAR(p, .5, 1e-15); }
    fixture_close(&f);
}
static void threshold_check(const gf_threshold_result *r, const double *want) {
    CHECK_NEAR(r->value, want[0], 0); CHECK_NEAR(r->precision, want[1], 1e-15); CHECK_NEAR(r->recall, want[2], 1e-15);
    CHECK_NEAR(r->false_positive_rate, want[3], 1e-15); CHECK_NEAR(r->f1, want[4], 1e-15); CHECK_NEAR(r->balanced_accuracy, want[5], 1e-15);
}
static void threshold_reference(void) {
    static const struct { const char *name; gf_threshold_goal goal; } cases[] = {
        {"threshold.f1",{GF_THRESHOLD_F1,0,0,0}},{"threshold.balanced",{GF_THRESHOLD_BALANCED_ACCURACY,0,0,0}},
        {"threshold.precision",{GF_THRESHOLD_MIN_PRECISION,.9,0,0}},{"threshold.fpr",{GF_THRESHOLD_MAX_FPR,.1,0,0}},
        {"threshold.cost",{GF_THRESHOLD_MIN_COST,0,1,5}}};
    static const char *const first[] = {"negative_first.fpr0","negative_first.fpr0.5","negative_first.fpr1"};
    fixture f = fixture_open("tests/fixtures/calibration.txt"); gf_calibration_item items[ROWS]; gf_threshold_result r;
    double s[ROWS], *scores = fixture_get(&f, "k2.scores", 2*ROWS), *actual = fixture_get(&f, "k2.actual", ROWS); unsigned char t[ROWS]; size_t i;
    for (i = 0; i < ROWS; ++i) { s[i] = scores[2*i+1]; t[i] = actual[i] == 1; }
    for (i = 0; i < 5; ++i) { CHECK_OK(gf_threshold_choose(s,t,ROWS,&cases[i].goal,&r,items)); threshold_check(&r, fixture_get(&f, cases[i].name, 6)); }
    { double q[4] = {.9,.8,.3,.2}; unsigned char u[4] = {0,1,0,1}; gf_threshold_goal g = {GF_THRESHOLD_MAX_FPR,0,0,0};
      for (i = 0; i < 3; ++i) { g.value = .5*(double)i; CHECK_OK(gf_threshold_choose(q,u,4,&g,&r,items)); threshold_check(&r, fixture_get(&f, first[i], 6)); }
      g.objective = GF_THRESHOLD_MIN_PRECISION; g.value = .99; CHECK_BAD(gf_threshold_choose(q,u,4,&g,&r,items));
      g.value = 2; CHECK_BAD(gf_threshold_choose(q,u,4,&g,&r,items));
      g.objective = GF_THRESHOLD_MIN_COST; CHECK_BAD(gf_threshold_choose(q,u,4,&g,&r,items));
      g.false_positive_cost = DBL_MAX; g.false_negative_cost = DBL_MAX; CHECK_STATUS(gf_threshold_choose(q,u,4,&g,&r,items), GF_OVERFLOW);
      g.objective = GF_THRESHOLD_F1; CHECK_BAD(gf_threshold_choose(q,u,1,&g,&r,items)); CHECK_STATUS(gf_threshold_choose(q,u,SIZE_MAX,&g,&r,items), GF_OVERFLOW);
      u[0] = 2; CHECK_BAD(gf_threshold_choose(q,u,4,&g,&r,items)); memset(u,0,4); CHECK_BAD(gf_threshold_choose(q,u,4,&g,&r,items)); }
    fixture_close(&f);
}
static void score_reference(void) {
    fixture f = fixture_open("tests/fixtures/scores.txt"); double *scores = fixture_get(&f, "scores", 150), *want, error;
    size_t *actual = fixture_indices(&f, "actual", 50), *predicted = fixture_indices(&f, "predicted", 50), c, i, n;
    gf_score_item scratch[50]; gf_score_metrics m; gf_reliability_bin bins[5]; uint64_t cells[9]; gf_confusion matrix; gf_class_metrics q; gf_class_summary all;
    CHECK_OK(gf_confusion_init(&matrix,3,cells,9));
    for (i = 0; i < 50; ++i) CHECK_OK(gf_confusion_add(&matrix,actual[i],predicted[i]));
    for (c = 0; c < 3; ++c) {
        CHECK_OK(gf_score_evaluate(scores,150,actual,50,3,c,scratch,50,&m));
        CHECK_NEAR(m.log_loss, fixture_get(&f,"log_loss",1)[0], 1e-12); CHECK_NEAR(m.brier, fixture_get(&f,"brier",1)[0], 1e-12);
        CHECK_NEAR(m.auc, fixture_get(&f,"auc",3)[c], 1e-12);
        CHECK_OK(gf_reliability_evaluate(scores,150,actual,50,3,c,5,bins,5,&n,&error));
        snprintf(key,sizeof key,"reliability%u",(unsigned)c); want = fixture_get(&f,key,5*n);
        for (i = 0; i < n; ++i) {
            CHECK_NEAR(bins[i].low,want[5*i],1e-15); CHECK_NEAR(bins[i].high,want[5*i+1],1e-15); CHECK((double)bins[i].count == want[5*i+2]);
            CHECK_NEAR(bins[i].predicted,want[5*i+3],1e-12); CHECK_NEAR(bins[i].observed,want[5*i+4],1e-12);
        }
        snprintf(key,sizeof key,"calibration_error%u",(unsigned)c); CHECK_NEAR(error, fixture_get(&f,key,1)[0], 1e-12);
        CHECK_OK(gf_confusion_class(&matrix,c,&q)); snprintf(key,sizeof key,"class%u",(unsigned)c); want = fixture_get(&f,key,15);
        CHECK((double)q.tp == want[0] && (double)q.tn == want[1] && (double)q.fp == want[2] && (double)q.fn == want[3]);
        CHECK_NEAR(q.accuracy,want[4],1e-14); CHECK_NEAR(q.recall,want[5],1e-14); CHECK_NEAR(q.specificity,want[6],1e-14); CHECK_NEAR(q.precision,want[7],1e-14);
        CHECK_NEAR(q.f1,want[8],1e-14); CHECK_NEAR(q.balanced_accuracy,want[9],1e-14); CHECK_NEAR(q.fallout,want[10],1e-14); CHECK_NEAR(q.false_discovery_rate,want[11],1e-14);
        CHECK_NEAR(q.negative_predictive_value,want[12],1e-14); CHECK_NEAR(q.informedness,want[13],1e-14); CHECK_NEAR(q.markedness,want[14],1e-14);
    }
    CHECK_OK(gf_confusion_summary(&matrix,&all)); want = fixture_get(&f,"overall",4);
    CHECK_NEAR(all.accuracy,want[0],1e-14); CHECK_NEAR(all.macro_one_vs_rest_accuracy,want[1],1e-14); CHECK_NEAR(all.macro_f1,want[2],1e-14); CHECK_NEAR(all.macro_balanced_accuracy,want[3],1e-14);
    { gf_regression_metrics r; double *y = fixture_get(&f,"regression.actual",30), *p = fixture_get(&f,"regression.predicted",30); memset(&r,0,sizeof r);
      for (i = 0; i < 30; ++i) CHECK_OK(gf_regression_add(&r,y[i],p[i]));
      want = fixture_get(&f,"regression",3); CHECK_NEAR(gf_regression_mae(&r),want[0],1e-13); CHECK_NEAR(gf_regression_rmse(&r),want[1],1e-13); CHECK_NEAR(gf_regression_r2(&r),want[2],1e-12); }
    free(actual); free(predicted); fixture_close(&f);
}
static void loss_reference(void) {
    static const double one[] = {.9}, many[] = {.1,.2,.3,.6,.8,.95}, wrong[] = {0,1}, bounds[] = {.1,.9};
    static const struct { const char *name; gf_regression_loss_config c; size_t targets; } cases[] = {
        {"squared",{GF_LOSS_SQUARED,0,0,NULL,0},6},{"absolute",{GF_LOSS_ABSOLUTE,0,0,NULL,0},6},{"huber",{GF_LOSS_HUBER,0,0,NULL,0},6},
        {"huber2",{GF_LOSS_HUBER,2,0,NULL,0},6},{"quantile",{GF_LOSS_QUANTILE,0,0,NULL,0},6},{"quantile1",{GF_LOSS_QUANTILE,0,0,one,1},6},
        {"quantiles",{GF_LOSS_QUANTILE,0,0,many,6},6},{"gaussian",{GF_LOSS_GAUSSIAN,0,0,NULL,0},3},{"gaussian_beta",{GF_LOSS_GAUSSIAN,0,.5,NULL,0},3}};
    fixture f = fixture_open("tests/fixtures/loss.txt"); double *y = fixture_get(&f,"output",6), *t = fixture_get(&f,"target",6), g[6], loss; size_t i, a;
    gf_regression_loss_config bad = {GF_LOSS_HUBER,-1,0,NULL,0}, interval = {GF_LOSS_INTERVAL_SQUARED,0,0,bounds,2}; gf_regression_loss_context ctx;
    for (i = 0; i < sizeof cases/sizeof *cases; ++i) {
        double *want = fixture_get(&f,cases[i].name,7);
        CHECK_OK(gf_regression_loss_evaluate(&cases[i].c,y,6,t,cases[i].targets,g,6,&loss)); CHECK_NEAR(loss,want[0],1e-13); CHECK_ALL_NEAR(g,want+1,6,1e-13);
    }
    CHECK_OK(gf_regression_loss_evaluate(&interval,y,3,t,1,g,3,&loss)); CHECK_NEAR(g[0],.4,1e-15); CHECK_NEAR(g[1],-.1,1e-15); CHECK_NEAR(g[2],1-.9,1e-15); CHECK_NEAR(loss,.08+.1*2.1+.1*2.9,1e-14);
    CHECK_BAD(gf_regression_loss_evaluate(&bad,y,6,t,6,g,6,&loss)); CHECK_STATUS(gf_regression_loss_evaluate(&bad,y,6,t,5,g,6,&loss), GF_DIMENSION_MISMATCH);
    bad.kind = GF_LOSS_QUANTILE; bad.levels = wrong; bad.level_count = 1; CHECK_BAD(gf_regression_loss_evaluate(&bad,y,6,t,6,g,6,&loss));
    bad.level_count = 2; CHECK_STATUS(gf_regression_loss_evaluate(&bad,y,6,t,6,g,6,&loss), GF_DIMENSION_MISMATCH); bad.levels = NULL; bad.level_count = 1; CHECK_BAD(gf_regression_loss_evaluate(&bad,y,6,t,6,g,6,&loss));
    bad.kind = GF_LOSS_GAUSSIAN; bad.beta = 2; CHECK_BAD(gf_regression_loss_evaluate(&bad,y,6,t,3,g,6,&loss)); CHECK_STATUS(gf_regression_loss_evaluate(&bad,y,5,t,3,g,5,&loss), GF_DIMENSION_MISMATCH);
    interval.levels = wrong; CHECK_BAD(gf_regression_loss_evaluate(&interval,y,3,t,1,g,3,&loss)); CHECK_STATUS(gf_regression_loss_evaluate(&interval,y,2,t,1,g,2,&loss), GF_DIMENSION_MISMATCH);
    CHECK_BAD(gf_regression_loss_evaluate(NULL,y,6,t,6,g,6,&loss)); CHECK_BAD(gf_regression_loss_evaluate(&cases[0].c,NULL,6,t,6,g,6,&loss)); CHECK_STATUS(gf_regression_loss_evaluate(&cases[0].c,y,6,t,6,g,5,&loss), GF_DIMENSION_MISMATCH);
    { double big[2] = {DBL_MAX,0}, nan[2] = {NAN,0}, zero[2] = {0,0}; CHECK_STATUS(gf_regression_loss_evaluate(&cases[0].c,big,2,zero,2,g,2,&loss), GF_OVERFLOW);
      CHECK_BAD(gf_regression_loss_evaluate(&cases[0].c,nan,2,zero,2,g,2,&loss)); CHECK_BAD(gf_regression_loss_evaluate(&cases[0].c,zero,2,nan,2,g,2,&loss)); }
    /* Chain rule through each activation against numerical differentiation. */
    for (a = GF_SIGMOID; a <= GF_SOFTMAX; ++a) {
        double z[3] = {.3,-.4,.9}, target[3] = {.2,.1,.5}, w[1] = {2}, out[3], grad[3], lp[2], tmp[3], total; int sign;
        memset(&ctx,0,sizeof ctx); ctx.activation = (gf_activation)a; ctx.targets = target; ctx.rows = 1; ctx.targets_per_row = 3; ctx.weights = w; ctx.weight_count = 1;
        for (i = 0; i < 4; ++i) for (sign = 0; sign < 2; ++sign) {
            double v[3], sum = 0; size_t j; memcpy(v,z,sizeof v); if (i < 3) v[i] += sign ? -1e-6 : 1e-6;
            for (j = 0; j < 3; ++j) sum += exp(v[j]);
            for (j = 0; j < 3; ++j) out[j] = a == GF_SIGMOID ? 1/(1+exp(-v[j])) : a == GF_TANH ? tanh(v[j]) : a == GF_RELU ? fmax(v[j],0) : a == GF_SOFTMAX ? exp(v[j])/sum : v[j];
            if (i == 3) { CHECK_OK(gf_regression_loss_batch_gradient(out,1,3,tmp,&ctx,&total)); CHECK_ALL_NEAR(tmp,grad,3,1e-7); break; }
            CHECK_OK(gf_regression_loss_gradient(0,out,3,tmp,&ctx,&lp[sign])); if (sign) grad[i] = (lp[0]-lp[1])/2e-6;
        }
        CHECK_BAD(gf_regression_loss_gradient(1,out,3,tmp,&ctx,&total)); CHECK_STATUS(gf_regression_loss_batch_gradient(out,2,3,tmp,&ctx,&total), GF_DIMENSION_MISMATCH);
        CHECK_BAD(gf_regression_loss_batch_gradient(NULL,1,3,tmp,&ctx,&total));
        w[0] = -1; CHECK_BAD(gf_regression_loss_batch_gradient(out,1,3,tmp,&ctx,&total)); w[0] = 1; ctx.rows = SIZE_MAX; ctx.weight_count = SIZE_MAX;
        CHECK_STATUS(gf_regression_loss_gradient(0,out,3,tmp,&ctx,&total), GF_OVERFLOW); CHECK_STATUS(gf_regression_loss_batch_gradient(out,SIZE_MAX,3,tmp,&ctx,&total), GF_OVERFLOW);
    }
    fixture_close(&f);
}
int main(void) {
    calibration_reference(); threshold_reference(); score_reference(); loss_reference();
    puts("calibration, score and loss tests passed"); return 0;
}
