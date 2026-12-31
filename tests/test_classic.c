/* SPDX-License-Identifier: Apache-2.0 */
/* Linear, logistic, k-means and PCA models against the Go reference. */
#include "support.h"
#include "gofast/cluster.h"
#include "gofast/linear.h"
#include "gofast/pca.h"
#include <float.h>

static char key[96];
static const char *join(const char *a, const char *b) { snprintf(key, sizeof key, "%s.%s", a, b); return key; }

static void linear_reference(void) {
    static const struct { const char *name; double l2; int weighted; } cases[] = {
        {"ols",0,0},{"ridge",.1,0},{"weighted",0,1},{"weighted_ridge",.5,1}};
    fixture f = fixture_open("tests/fixtures/linear.txt");
    double *x = fixture_get(&f, "x", 120), *y = fixture_get(&f, "y", 40), *sw = fixture_get(&f, "sample_weights", 40);
    size_t i, need;
    CHECK_OK(gf_linear_fit_workspace(3, &need)); CHECK(need <= 64);
    for (i = 0; i < 4; ++i) {
        double w[3], bias, scratch[64];
        if (cases[i].weighted)
            CHECK_OK(gf_linear_fit_weighted(x, 120, y, 40, sw, 40, 40, 3, cases[i].l2, w, &bias, scratch, 64));
        else CHECK_OK(gf_linear_fit(x, 120, y, 40, 40, 3, cases[i].l2, w, &bias, scratch, 64));
        CHECK_ALL_NEAR(w, fixture_get(&f, join(cases[i].name, "weights"), 3), 3, 1e-9);
        CHECK_NEAR(bias, fixture_get(&f, join(cases[i].name, "bias"), 1)[0], 1e-9);
    }
    {
        double w[3], bias, scratch[64], bad[40]; memcpy(bad, sw, sizeof bad); bad[3] = -1;
        CHECK_BAD(gf_linear_fit_weighted(x,120,y,40,bad,40,40,3,0,w,&bias,scratch,64));
        CHECK_STATUS(gf_linear_fit_weighted(x,120,y,40,sw,39,40,3,0,w,&bias,scratch,64), GF_DIMENSION_MISMATCH);
    }
    fixture_close(&f);
}
static void logistic_reference(void) {
    static const struct { const char *name; double l2; size_t k; int weighted; } cases[] = {
        {"logistic3",0,3,0},{"logistic3_l2",.1,3,0},{"logistic2",.01,2,0},{"logistic3_weighted",.05,3,1}};
    fixture f = fixture_open("tests/fixtures/linear.txt");
    double *x = fixture_get(&f, "x", 120), *sw = fixture_get(&f, "sample_weights", 40);
    size_t *classes = fixture_indices(&f, "classes", 40), targets[40], i, j, need;
    for (i = 0; i < 4; ++i) {
        size_t k = cases[i].k; double w[9], b[3], p[3], *scratch, *want;
        gf_logistic_config config; gf_logistic_report report;
        config.l2 = cases[i].l2; config.tolerance = 1e-9; config.max_iterations = 0;
        for (j = 0; j < 40; ++j) targets[j] = classes[j] < k ? classes[j] : k-1;
        CHECK_OK(gf_logistic_fit_workspace(3, k, &need));
        scratch = (double *)malloc(need*sizeof(double)); CHECK(scratch);
        CHECK_OK(gf_logistic_fit(x, targets, cases[i].weighted ? sw : NULL, 40, 3, k, &config, w, b, &report, scratch, need));
        CHECK(report.converged && report.iterations && report.loss > 0);
        /* Both optimizers stop at a gradient below 1e-9. */
        CHECK_ALL_NEAR(w, fixture_get(&f, join(cases[i].name, "weights"), 3*k), 3*k, 1e-4);
        CHECK_ALL_NEAR(b, fixture_get(&f, join(cases[i].name, "biases"), k), k, 1e-4);
        want = fixture_get(&f, join(cases[i].name, "probabilities"), 5*k);
        for (j = 0; j < 5; ++j) {
            CHECK_OK(gf_logistic_probabilities(w, b, k, 3, x+3*j, 3, p, k));
            CHECK_ALL_NEAR(p, want+j*k, k, 1e-6);
        }
        if (!i) {
            double saved = x[4]; gf_logistic_config bad = config;
            CHECK_BAD(gf_logistic_fit(NULL,targets,NULL,40,3,k,&config,w,b,&report,scratch,need));
            CHECK_STATUS(gf_logistic_fit(x,targets,NULL,40,3,k,&config,w,b,&report,scratch,need-1), GF_BUFFER_TOO_SMALL);
            CHECK_BAD(gf_logistic_fit(x,targets,NULL,40,3,1,&config,w,b,&report,scratch,need));
            bad.tolerance = -1; CHECK_BAD(gf_logistic_fit(x,targets,NULL,40,3,k,&bad,w,b,&report,scratch,need));
            bad = config; bad.l2 = NAN; CHECK_BAD(gf_logistic_fit(x,targets,NULL,40,3,k,&bad,w,b,&report,scratch,need));
            targets[0] = k; CHECK_BAD(gf_logistic_fit(x,targets,NULL,40,3,k,&config,w,b,&report,scratch,need)); targets[0] = classes[0];
            x[4] = INFINITY; CHECK_BAD(gf_logistic_fit(x,targets,NULL,40,3,k,&config,w,b,&report,scratch,need)); x[4] = saved;
            { double neg[40]; memcpy(neg,sw,sizeof neg); neg[1] = -1;
              CHECK_BAD(gf_logistic_fit(x,targets,neg,40,3,k,&config,w,b,&report,scratch,need)); }
            bad = config; bad.max_iterations = 1;
            CHECK_OK(gf_logistic_fit(x,targets,NULL,40,3,k,&bad,w,b,&report,scratch,need));
            CHECK(!report.converged && report.iterations == 1);
        }
        free(scratch);
    }
    CHECK_BAD(gf_logistic_fit_workspace(0, 2, &need));
    CHECK_STATUS(gf_logistic_fit_workspace(SIZE_MAX/2, 3, &need), GF_OVERFLOW);
    free(classes); fixture_close(&f);
}
static void cluster_reference(void) {
    fixture f = fixture_open("tests/fixtures/cluster.txt");
    double *x = fixture_get(&f, "points", 90), *want = fixture_get(&f, "centroids", 6), c[8], scratch[80], sums[6], s, d;
    size_t *labels = fixture_indices(&f, "labels", 45), *bad = fixture_indices(&f, "bad_labels", 45);
    size_t got[45], idx[64], sizes[6], i, j, map[3], nd, ni, label;
    gf_kmeans_config config = {3, 0, 0, 7}; gf_kmeans_report report;
    CHECK_OK(gf_kmeans_workspace(45, 2, 3, &nd, &ni)); CHECK(nd <= 80 && ni <= 64);
    CHECK_OK(gf_kmeans_fit(x,45,2,&config,c,6,got,45,&report,scratch,80,idx,64));
    CHECK(report.converged); CHECK_NEAR(report.inertia, fixture_get(&f, "inertia", 1)[0], 1e-10);
    for (i = 0; i < 3; ++i) { /* cluster numbers depend on the random stream */
        CHECK_OK(gf_kmeans_predict(want, 3, 2, c+2*i, 2, &map[i], &d)); CHECK(d < 1e-18);
    }
    for (i = 0; i < 45; ++i) {
        CHECK(map[got[i]] == labels[i]);
        CHECK_OK(gf_kmeans_predict(want, 3, 2, x+2*i, 2, &label, &d)); CHECK(label == labels[i]);
    }
    CHECK_OK(gf_silhouette(x,45,2,labels,3,sizes,sums,&s)); CHECK_NEAR(s, fixture_get(&f, "silhouette", 1)[0], 1e-12);
    CHECK_OK(gf_silhouette(x,45,2,bad,6,sizes,sums,&s)); CHECK_NEAR(s, fixture_get(&f, "bad_silhouette", 1)[0], 1e-12);
    memset(got, 0, sizeof got); CHECK_OK(gf_silhouette(x,45,2,got,3,sizes,sums,&s)); CHECK(s == 0);
    { /* empty clusters are refilled from the farthest point */
        double same[10] = {1,1,1,1,1,1,1,1,1,5}; gf_kmeans_config k4 = {4, 3, 2, 1};
        CHECK_OK(gf_kmeans_fit(same,10,1,&k4,c,8,got,45,&report,scratch,80,idx,64));
        CHECK(report.inertia == 0);
        same[3] = 9; same[4] = -4; k4.max_iterations = 0;
        CHECK_OK(gf_kmeans_fit(same,10,1,&k4,c,8,got,45,&report,scratch,80,idx,64)); CHECK(report.inertia == 0);
    }
    { double huge[4] = {DBL_MAX,-DBL_MAX,DBL_MAX,0}; gf_kmeans_config k2 = {2, 1, 0, 0};
      CHECK_STATUS(gf_kmeans_fit(huge,4,1,&k2,c,8,got,45,&report,scratch,80,idx,64), GF_OVERFLOW);
      CHECK_STATUS(gf_kmeans_predict(huge,2,1,huge+1,1,&label,&d), GF_OVERFLOW);
      memset(got,0,sizeof got); CHECK_STATUS(gf_silhouette(huge,4,1,got,1,sizes,sums,&s), GF_OVERFLOW); }
    CHECK_BAD(gf_kmeans_fit(NULL,45,2,&config,c,6,got,45,&report,scratch,80,idx,64));
    CHECK_STATUS(gf_kmeans_fit(x,45,2,&config,c,5,got,45,&report,scratch,80,idx,64), GF_BUFFER_TOO_SMALL);
    config.clusters = 46; CHECK_BAD(gf_kmeans_fit(x,45,2,&config,c,6,got,45,&report,scratch,80,idx,64)); config.clusters = 3;
    CHECK_BAD(gf_kmeans_workspace(0,2,3,&nd,&ni));
    CHECK_STATUS(gf_kmeans_workspace(4,SIZE_MAX/2,3,&nd,&ni), GF_OVERFLOW);
    CHECK_STATUS(gf_kmeans_workspace(4,SIZE_MAX/4,2,&nd,&ni), GF_OVERFLOW);
    CHECK_STATUS(gf_kmeans_workspace(SIZE_MAX/8,1,1,&nd,&ni), GF_OVERFLOW);
    CHECK_BAD(gf_kmeans_predict(NULL,3,2,x,2,&label,&d));
    CHECK_STATUS(gf_kmeans_predict(want,3,2,x,1,&label,&d), GF_DIMENSION_MISMATCH);
    CHECK_STATUS(gf_kmeans_predict(want,SIZE_MAX,2,x,2,&label,&d), GF_OVERFLOW);
    d = x[0]; x[0] = NAN;
    CHECK_BAD(gf_kmeans_fit(x,45,2,&config,c,6,got,45,&report,scratch,80,idx,64));
    CHECK_BAD(gf_kmeans_predict(want,3,2,x,2,&label,&s));
    CHECK_BAD(gf_silhouette(x,45,2,labels,3,sizes,sums,&s)); x[0] = d;
    want[0] = NAN; CHECK_BAD(gf_kmeans_predict(want,3,2,x,2,&label,&d));
    CHECK_BAD(gf_silhouette(x,1,2,labels,3,sizes,sums,&s));
    CHECK_BAD(gf_silhouette(x,45,2,labels,2,sizes,sums,&s));
    CHECK_STATUS(gf_silhouette(x,SIZE_MAX,2,labels,3,sizes,sums,&s), GF_OVERFLOW);
    for (j = 0; j < 3; ++j) CHECK(map[j] < 3);
    free(labels); free(bad); fixture_close(&f);
}
static void pca_reference(void) {
    static const struct { const char *name; gf_pca_config config; } cases[] = {
        {"plain",{0,0,0,0}},{"standardized",{2,0,1,0}},{"whitened",{3,0,1,1}},{"explained",{0,.9,1,0}}};
    fixture f = fixture_open("tests/fixtures/pca.txt"); double *x = fixture_get(&f, "points", 120);
    double mean[4], scale[4], dir[16], var[4], scratch[64], z[4], back[4]; gf_pca m, broken; size_t i, k, need;
    CHECK_OK(gf_pca_workspace(4, &need)); CHECK(need <= 64);
    for (i = 0; i < 4; ++i) {
        const char *n = cases[i].name;
        CHECK_OK(gf_pca_fit(&m,x,30,4,&cases[i].config,mean,scale,dir,16,var,scratch,64));
        k = m.components; CHECK(k == fixture_count(&f, join(n, "variance")));
        CHECK_ALL_NEAR(mean, fixture_get(&f, join(n,"mean"), 4), 4, 1e-12);
        CHECK_ALL_NEAR(scale, fixture_get(&f, join(n,"scale"), 4), 4, 1e-12);
        CHECK_ALL_NEAR(dir, fixture_get(&f, join(n,"components"), 4*k), 4*k, 1e-9);
        CHECK_ALL_NEAR(var, fixture_get(&f, join(n,"variance"), k), k, 1e-10);
        CHECK_NEAR(m.total_variance, fixture_get(&f, join(n,"total_variance"), 1)[0], 1e-10);
        CHECK_OK(gf_pca_explained_ratio(&m, z, k)); CHECK_ALL_NEAR(z, fixture_get(&f, join(n,"ratio"), k), k, 1e-10);
        CHECK_OK(gf_pca_transform(&m, x+12, 4, z, k)); CHECK_ALL_NEAR(z, fixture_get(&f, join(n,"transformed"), k), k, 1e-8);
        CHECK_OK(gf_pca_inverse(&m, z, k, back, 4)); CHECK_ALL_NEAR(back, fixture_get(&f, join(n,"inverse"), 4), 4, 1e-8);
    }
    CHECK_STATUS(gf_pca_transform(&m,x,3,z,k), GF_DIMENSION_MISMATCH); CHECK_BAD(gf_pca_transform(&m,NULL,4,z,k));
    CHECK_STATUS(gf_pca_inverse(&m,z,k+1,back,4), GF_DIMENSION_MISMATCH); CHECK_BAD(gf_pca_inverse(&m,NULL,k,back,4));
    CHECK_STATUS(gf_pca_explained_ratio(&m,z,k+1), GF_DIMENSION_MISMATCH); CHECK_BAD(gf_pca_explained_ratio(&m,NULL,k));
    z[0] = NAN; CHECK_BAD(gf_pca_inverse(&m,z,k,back,4)); CHECK_BAD(gf_pca_transform(&m,z,4,back,k));
    { double big[4] = {DBL_MAX,DBL_MAX,-DBL_MAX,DBL_MAX}; m.scale[0] = 1e-10;
      CHECK_STATUS(gf_pca_transform(&m,big,4,back,k), GF_OVERFLOW);
      m.scale[0] = 1e300; CHECK_STATUS(gf_pca_inverse(&m,big,k,back,4), GF_OVERFLOW); m.scale[0] = 1; }
    broken = m; broken.whiten = 2; CHECK_BAD(gf_pca_transform(&broken,x,4,z,k)); CHECK_BAD(gf_pca_inverse(&broken,x,k,z,4)); CHECK_BAD(gf_pca_explained_ratio(&broken,z,k));
    broken = m; broken.features = SIZE_MAX; CHECK_STATUS(gf_pca_transform(&broken,x,4,z,k), k > 1 ? GF_OVERFLOW : GF_INVALID_ARGUMENT);
    m.scale[1] = 0; CHECK_BAD(gf_pca_transform(&m,x,4,z,k)); m.scale[1] = 1;
    var[0] = -1; CHECK_BAD(gf_pca_transform(&m,x,4,z,k)); var[0] = 1;
    dir[0] = NAN; CHECK_BAD(gf_pca_transform(&m,x,4,z,k));
    { gf_pca_config c = {5,0,0,0};
      CHECK_BAD(gf_pca_fit(&m,x,30,4,&c,mean,scale,dir,16,var,scratch,64)); c.components = 0; c.min_explained = 2;
      CHECK_BAD(gf_pca_fit(&m,x,30,4,&c,mean,scale,dir,16,var,scratch,64)); c.min_explained = 0;
      CHECK_BAD(gf_pca_fit(&m,x,1,4,&c,mean,scale,dir,16,var,scratch,64));
      CHECK_STATUS(gf_pca_fit(&m,x,30,4,&c,mean,scale,dir,15,var,scratch,64), GF_BUFFER_TOO_SMALL);
      CHECK_STATUS(gf_pca_fit(&m,x,SIZE_MAX,4,&c,mean,scale,dir,16,var,scratch,64), GF_OVERFLOW);
      { double huge[4] = {1e200,-1e200,1e200,-1e200};
        CHECK_STATUS(gf_pca_fit(&m,huge,4,1,&c,mean,scale,dir,16,var,scratch,64), GF_OVERFLOW); }
      x[1] = NAN; CHECK_BAD(gf_pca_fit(&m,x,30,4,&c,mean,scale,dir,16,var,scratch,64)); }
    CHECK_BAD(gf_pca_workspace(0,&need)); CHECK_STATUS(gf_pca_workspace(SIZE_MAX,&need), GF_OVERFLOW);
    CHECK_STATUS(gf_pca_workspace((size_t)1 << (sizeof(size_t)*4-1),&need), GF_OVERFLOW);
    CHECK_STATUS(gf_pca_workspace((size_t)1 << (sizeof(size_t)*4-4),&need), GF_OK);
    fixture_close(&f);
}
int main(void) {
    linear_reference(); logistic_reference(); cluster_reference(); pca_reference();
    puts("classic model tests passed"); return 0;
}
