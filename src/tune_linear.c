/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/tune.h"
#include "gofast/evaluation.h"
#include <math.h>
#include <string.h>

gf_status gf_tune_regression_workspace(size_t rows,size_t d,size_t *count) {
    size_t fit,base; gf_status status;
    if (!rows || !count) return GF_INVALID_ARGUMENT;
    status=gf_linear_fit_workspace(d,&fit); if (status!=GF_OK) return status;
    if (rows>SIZE_MAX/d || rows*d>SIZE_MAX-rows || rows*d+rows>SIZE_MAX-d) return GF_OVERFLOW;
    base=rows*d+rows+d;
    if (fit>SIZE_MAX-base || base+fit>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    *count=base+fit; return GF_OK;
}
typedef struct {
    const double *data,*targets; size_t d; gf_regression_metric metric;
    double *train,*target,*weights,*fit; size_t fit_count;
} regression_context;
static gf_status regression_trial(const double *candidate,size_t dimensions,const size_t *assignment,
                                  size_t rows,size_t fold,void *user,double *score,size_t *iterations) {
    regression_context *c=(regression_context *)user; gf_regression_metrics metrics={0,0,0,0,0};
    size_t i,n=0; double bias; gf_status status;
    if (dimensions!=1) return GF_DIMENSION_MISMATCH;
    for (i=0;i<rows;++i) if (assignment[i]!=fold) {
        memcpy(c->train+n*c->d,c->data+i*c->d,c->d*sizeof(double)); c->target[n++]=c->targets[i];
    }
    status=gf_linear_fit(c->train,n*c->d,c->target,n,n,c->d,candidate[0],c->weights,&bias,c->fit,c->fit_count);
    if (status!=GF_OK) return status;
    for (i=0;i<rows;++i) if (assignment[i]==fold) {
        double prediction;
        status=gf_linear_predict(c->weights,c->d,bias,c->data+i*c->d,c->d,&prediction); if (status!=GF_OK) return status;
        status=gf_regression_add(&metrics,c->targets[i],prediction); if (status!=GF_OK) return status;
    }
    *score=c->metric==GF_TUNE_RMSE?gf_regression_rmse(&metrics):
        c->metric==GF_TUNE_MAE?gf_regression_mae(&metrics):gf_regression_r2(&metrics);
    *iterations=0; return GF_OK;
}
gf_status gf_tune_regression(const double *data,const double *targets,size_t rows,size_t d,
                              const double *penalties,size_t nc,const size_t *assignment,size_t folds,
                              gf_regression_metric metric,double *scores,size_t ns,gf_tune_trial *trials,
                              size_t nt,size_t *best,double *scratch,size_t scratch_count) {
    size_t needed,fit; gf_status status; regression_context ctx;
    if (!data || !targets || !scratch || metric<GF_TUNE_RMSE || metric>GF_TUNE_R2) return GF_INVALID_ARGUMENT;
    status=gf_tune_regression_workspace(rows,d,&needed); if (status!=GF_OK) return status;
    if (scratch_count<needed) return GF_BUFFER_TOO_SMALL;
    status=gf_linear_fit_workspace(d,&fit); if (status!=GF_OK) return status;
    ctx.data=data; ctx.targets=targets; ctx.d=d; ctx.metric=metric; ctx.train=scratch;
    ctx.target=ctx.train+rows*d; ctx.weights=ctx.target+rows; ctx.fit=ctx.weights+d; ctx.fit_count=fit;
    return gf_tune_search(penalties,nc,1,assignment,rows,folds,metric==GF_TUNE_R2,
                          regression_trial,&ctx,scores,ns,trials,nt,best);
}
gf_status gf_tune_logistic_workspace(size_t rows,size_t d,size_t classes,size_t *doubles,size_t *indices) {
    size_t fit,base; gf_status status;
    if (!rows || !doubles || !indices) return GF_INVALID_ARGUMENT;
    status=gf_logistic_fit_workspace(d,classes,&fit); if (status!=GF_OK) return status;
    if (rows>SIZE_MAX/d || classes>SIZE_MAX/d || classes>SIZE_MAX/2) return GF_OVERFLOW;
    if (rows*d>SIZE_MAX-classes*d || rows*d+classes*d>SIZE_MAX-2*classes) return GF_OVERFLOW;
    base=rows*d+classes*d+2*classes;
    if (fit>SIZE_MAX-base || base+fit>SIZE_MAX/sizeof(double) || rows>SIZE_MAX/sizeof(size_t)) return GF_OVERFLOW;
    *doubles=base+fit; *indices=rows; return GF_OK;
}
typedef struct {
    const double *data; const size_t *targets; size_t d,k; gf_classification_metric metric;
    gf_logistic_config config; double *train,*weights,*biases,*probabilities,*fit; size_t fit_count,*labels;
} logistic_context;
static gf_status logistic_trial(const double *candidate,size_t dimensions,const size_t *assignment,
                                size_t rows,size_t fold,void *user,double *score,size_t *iterations) {
    logistic_context *c=(logistic_context *)user; gf_logistic_report report; size_t i,j,n=0,valid=0,correct=0;
    double loss=0; gf_status status;
    if (dimensions!=1) return GF_DIMENSION_MISMATCH;
    for (i=0;i<rows;++i) if (assignment[i]!=fold) {
        memcpy(c->train+n*c->d,c->data+i*c->d,c->d*sizeof(double)); c->labels[n++]=c->targets[i];
    }
    c->config.l2=candidate[0];
    status=gf_logistic_fit(c->train,c->labels,NULL,n,c->d,c->k,&c->config,c->weights,c->biases,&report,c->fit,c->fit_count);
    if (status!=GF_OK) return status;
    for (i=0;i<rows;++i) if (assignment[i]==fold) {
        size_t predicted=0;
        if (c->targets[i]>=c->k) return GF_INVALID_ARGUMENT;
        status=gf_logistic_probabilities(c->weights,c->biases,c->k,c->d,c->data+i*c->d,c->d,c->probabilities,c->k);
        if (status!=GF_OK) return status;
        for (j=1;j<c->k;++j) if (c->probabilities[j]>c->probabilities[predicted]) predicted=j;
        if (predicted==c->targets[i]) ++correct;
        loss-=log(fmax(c->probabilities[c->targets[i]],1e-300)); ++valid;
    }
    *score=c->metric==GF_TUNE_ACCURACY?(double)correct/(double)valid:loss/(double)valid;
    *iterations=report.iterations; return GF_OK;
}
gf_status gf_tune_logistic(const double *data,const size_t *targets,size_t rows,size_t d,size_t k,
                            const double *penalties,size_t nc,const size_t *assignment,size_t folds,
                            gf_classification_metric metric,const gf_logistic_config *config,
                            double *scores,size_t ns,gf_tune_trial *trials,size_t nt,size_t *best,
                            double *scratch,size_t scratch_count,size_t *indices,size_t index_count) {
    size_t needed,ineed,fit; logistic_context ctx; gf_status status;
    if (!data || !targets || !config || !scratch || !indices || metric<GF_TUNE_ACCURACY || metric>GF_TUNE_LOG_LOSS)
        return GF_INVALID_ARGUMENT;
    status=gf_tune_logistic_workspace(rows,d,k,&needed,&ineed); if (status!=GF_OK) return status;
    if (scratch_count<needed || index_count<ineed) return GF_BUFFER_TOO_SMALL;
    status=gf_logistic_fit_workspace(d,k,&fit); if (status!=GF_OK) return status;
    ctx.data=data; ctx.targets=targets; ctx.d=d; ctx.k=k; ctx.metric=metric; ctx.config=*config;
    ctx.train=scratch; ctx.weights=ctx.train+rows*d; ctx.biases=ctx.weights+k*d;
    ctx.probabilities=ctx.biases+k; ctx.fit=ctx.probabilities+k; ctx.fit_count=fit; ctx.labels=indices;
    return gf_tune_search(penalties,nc,1,assignment,rows,folds,metric==GF_TUNE_ACCURACY,
                          logistic_trial,&ctx,scores,ns,trials,nt,best);
}
