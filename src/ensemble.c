/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/ensemble.h"
#include <math.h>
#include <string.h>
static gf_status ensemble_shape(const gf_ensemble *e,size_t *width,size_t *values) {
    if (!e || !width || !values || e->members<2 || e->classes==1 ||
        (e->method!=GF_ENSEMBLE_VOTING && e->method!=GF_ENSEMBLE_STACKING)) return GF_INVALID_ARGUMENT;
    *width=e->classes?e->classes:1;
    if (e->members>SIZE_MAX/ *width || e->members* *width>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    *values=e->members* *width;
    if (e->method==GF_ENSEMBLE_STACKING && (!e->meta_weights || !e->meta_biases || e->weights)) return GF_INVALID_ARGUMENT;
    return GF_OK;
}
gf_status gf_ensemble_combine(const gf_ensemble *e,const double *predictions,size_t count,
                               double *output,size_t output_count,size_t *class_index) {
    size_t width,values,i,j; gf_status status=ensemble_shape(e,&width,&values);
    if (status!=GF_OK) return status;
    if (!predictions || !output) return GF_INVALID_ARGUMENT;
    if (count!=values || output_count!=width) return GF_DIMENSION_MISMATCH;
    for (i=0;i<values;++i) if (!isfinite(predictions[i])) return GF_INVALID_ARGUMENT;
    if (e->method==GF_ENSEMBLE_VOTING) {
        double sum=0;
        for (i=0;i<e->members;++i) {
            double weight=e->weights?e->weights[i]:1;
            if (!isfinite(weight) || weight<0) return GF_INVALID_ARGUMENT;
            sum+=weight; if (!isfinite(sum)) return GF_OVERFLOW;
        }
        if (sum<=0) return GF_INVALID_ARGUMENT;
        for (j=0;j<width;++j) output[j]=0;
        for (i=0;i<e->members;++i) {
            double w=(e->weights?e->weights[i]:1)/sum;
            for (j=0;j<width;++j) { output[j]+=w*predictions[i*width+j]; if (!isfinite(output[j])) return GF_OVERFLOW; }
        }
    } else if (!e->classes) {
        status=gf_linear_predict(e->meta_weights,values,e->meta_biases[0],predictions,values,output);
        if (status!=GF_OK) return status;
    } else {
        status=gf_logistic_probabilities(e->meta_weights,e->meta_biases,e->classes,values,predictions,values,output,width);
        if (status!=GF_OK) return status;
    }
    if (class_index) {
        size_t best=0;
        for (i=1;i<width;++i) if (output[i]>output[best]) best=i;
        *class_index=best;
    }
    return GF_OK;
}
gf_status gf_ensemble_predict(const gf_ensemble *e,const gf_ensemble_member *members,size_t member_count,
                               const void *record,double *predictions,size_t capacity,double *output,size_t output_count,
                               size_t *class_index) {
    size_t width,values,i; gf_status status=ensemble_shape(e,&width,&values);
    if (status!=GF_OK) return status;
    if (!members || !record || !predictions || !output) return GF_INVALID_ARGUMENT;
    if (member_count!=e->members || output_count!=width) return GF_DIMENSION_MISMATCH;
    if (capacity<values) return GF_BUFFER_TOO_SMALL;
    for (i=0;i<e->members;++i) {
        if (!members[i].predict) return GF_INVALID_ARGUMENT;
        status=members[i].predict(record,members[i].user,predictions+i*width,width); if (status!=GF_OK) return status;
    }
    return gf_ensemble_combine(e,predictions,values,output,output_count,class_index);
}
gf_status gf_ensemble_stack_regression(gf_ensemble *out,const double *predictions,const double *targets,
                                         const double *weights,size_t rows,size_t members,double l2,
                                         double *meta_weights,double *meta_bias,double *scratch,size_t scratch_count) {
    gf_ensemble e; gf_status status;
    if (!out || !predictions || !targets || !rows || members<2 || !meta_weights || !meta_bias || !scratch) return GF_INVALID_ARGUMENT;
    if (rows>SIZE_MAX/members || rows*members>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    if (weights) status=gf_linear_fit_weighted(predictions,rows*members,targets,rows,weights,rows,rows,members,l2,
                                                meta_weights,meta_bias,scratch,scratch_count);
    else status=gf_linear_fit(predictions,rows*members,targets,rows,rows,members,l2,meta_weights,meta_bias,scratch,scratch_count);
    if (status!=GF_OK) return status;
    memset(&e,0,sizeof e); e.method=GF_ENSEMBLE_STACKING; e.members=members; e.meta_weights=meta_weights; e.meta_biases=meta_bias;
    *out=e; return GF_OK;
}
gf_status gf_ensemble_stack_classification(gf_ensemble *out,const double *predictions,const size_t *targets,
                                             const double *weights,size_t rows,size_t members,size_t classes,
                                             const gf_logistic_config *config,double *meta_weights,double *meta_biases,
                                             gf_logistic_report *report,double *scratch,size_t scratch_count) {
    size_t features; gf_ensemble e; gf_status status;
    if (!out || !predictions || !targets || !rows || members<2 || classes<2 || !config || !meta_weights ||
        !meta_biases || !report || !scratch) return GF_INVALID_ARGUMENT;
    if (members>SIZE_MAX/classes || rows>SIZE_MAX/(members*classes) ||
        rows*members*classes>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    features=members*classes;
    status=gf_logistic_fit(predictions,targets,weights,rows,features,classes,config,meta_weights,meta_biases,report,scratch,scratch_count);
    if (status!=GF_OK) return status;
    memset(&e,0,sizeof e); e.method=GF_ENSEMBLE_STACKING; e.members=members; e.classes=classes;
    e.meta_weights=meta_weights; e.meta_biases=meta_biases; *out=e; return GF_OK;
}
