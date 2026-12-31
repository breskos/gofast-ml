/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/interval.h"
#include <math.h>

gf_status gf_dense_interval_predict(const gf_dense_network *net,const double *input,size_t count,
                                     double offset,double factor,gf_prediction_interval *output,
                                     double *scratch,size_t scratch_count) {
    size_t pred,train,i; double values[3]; gf_prediction_interval result; gf_status status;
    if (!output || !isfinite(offset) || !isfinite(factor) || factor==0) return GF_INVALID_ARGUMENT;
    status=gf_dense_requirements(net,&pred,&train); if (status!=GF_OK) return status;
    if (net->layers[net->count-1].outputs!=3) return GF_DIMENSION_MISMATCH;
    status=gf_dense_predict(net,input,count,values,3,scratch,scratch_count); if (status!=GF_OK) return status;
    for (i=0;i<3;++i) { values[i]=values[i]/factor+offset; if (!isfinite(values[i])) return GF_OVERFLOW; }
    result.value=values[0]; result.low=fmin(values[1],values[2]); result.high=fmax(values[1],values[2]);
    *output=result; return GF_OK;
}
gf_status gf_gbdt_interval_predict(const gf_gbdt *point,const gf_gbdt *low,const gf_gbdt *high,
                                     const double *input,size_t count,gf_prediction_interval *output) {
    double v,l,h; gf_prediction_interval result; gf_status status;
    if (!point || !low || !high || !output || point->classes || low->classes || high->classes ||
        low->loss!=GF_GBDT_QUANTILE || high->loss!=GF_GBDT_QUANTILE ||
        !(low->quantile_alpha>0 && low->quantile_alpha<high->quantile_alpha && high->quantile_alpha<1))
        return GF_INVALID_ARGUMENT;
    if (point->outputs!=1 || low->outputs!=1 || high->outputs!=1 ||
        point->inputs!=low->inputs || point->inputs!=high->inputs) return GF_DIMENSION_MISMATCH;
    status=gf_gbdt_scores(point,input,count,&v,1); if (status!=GF_OK) return status;
    status=gf_gbdt_scores(low,input,count,&l,1); if (status!=GF_OK) return status;
    status=gf_gbdt_scores(high,input,count,&h,1); if (status!=GF_OK) return status;
    result.value=v; result.low=fmin(l,h); result.high=fmax(l,h); *output=result; return GF_OK;
}

gf_status gf_gbdt_interval_train(gf_gbdt_interval_model *out,const double *data,const double *targets,
                                   const double *weights,size_t rows,size_t features,double low,double high,
                                   const gf_gbdt_train_config *config,gf_gbdt_interval_storage storage[3],
                                   double *scratch,size_t scratch_count,size_t *indices,size_t index_count,
                                   gf_gbdt_train_frame *frames,size_t frame_count) {
    gf_gbdt_interval_model result; gf_gbdt_train_config cfg; gf_gbdt *models[3]; size_t i; gf_status status;
    if (!out || !data || !targets || !config || !storage || !scratch || !indices || !frames ||
        !(low>0 && low<high && high<1) || config->loss!=GF_GBDT_SQUARED_ERROR || config->quantile_alpha!=0)
        return GF_INVALID_ARGUMENT;
    models[0]=&result.point; models[1]=&result.low; models[2]=&result.high;
    for (i=0;i<3;++i) {
        cfg=*config; cfg.loss=i?GF_GBDT_QUANTILE:GF_GBDT_SQUARED_ERROR;
        cfg.quantile_alpha=i==1?low:i==2?high:0;
        cfg.category_storage=storage[i].categories; cfg.category_capacity=storage[i].category_capacity;
        status=gf_gbdt_train(models[i],data,targets,weights,rows,features,0,&cfg,
                              storage[i].base,storage[i].trees,storage[i].tree_capacity,
                              storage[i].nodes,storage[i].node_capacity,scratch,scratch_count,
                              indices,index_count,frames,frame_count);
        if (status!=GF_OK) return status;
    }
    result.low_level=low; result.high_level=high; *out=result; return GF_OK;
}
gf_status gf_gbdt_interval_model_predict(const gf_gbdt_interval_model *model,const double *input,size_t count,
                                           gf_prediction_interval *output) {
    if (!model || !(model->low_level>0 && model->low_level<model->high_level && model->high_level<1) ||
        model->low.quantile_alpha!=model->low_level || model->high.quantile_alpha!=model->high_level)
        return GF_INVALID_ARGUMENT;
    return gf_gbdt_interval_predict(&model->point,&model->low,&model->high,input,count,output);
}
