/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/model.h"
#include "gofast/parse.h"
#include <float.h>
#include <math.h>
#include <string.h>

gf_status gf_raw_model_validate(const gf_raw_model *m) {
    size_t i,pred,train,inputs=0,outputs=0; gf_status status;
    if (!m || !m->pipeline || (m->task!=GF_MODEL_REGRESSION && m->task!=GF_MODEL_CLASSIFICATION) ||
        m->kind<GF_MODEL_DENSE || m->kind>GF_MODEL_HOEFFDING_FOREST || (m->has_threshold!=0 && m->has_threshold!=1) ||
        (m->has_target_scaler!=0 && m->has_target_scaler!=1) ||
        (m->keep_calibrated_label!=0 && m->keep_calibrated_label!=1)) return GF_INVALID_ARGUMENT;
    status=gf_pipeline_validate(m->pipeline); if (status!=GF_OK) return status;
    if ((!m->feature_order && m->feature_order_count) ||
        (m->feature_order && m->feature_order_count!=m->pipeline->feature_count)) return GF_INVALID_ARGUMENT;
    if (m->feature_order) for (i=0;i<m->feature_order_count;++i) {
        size_t j;
        if (m->feature_order[i]>=m->feature_order_count) return GF_INVALID_ARGUMENT;
        for (j=0;j<i;++j) if (m->feature_order[i]==m->feature_order[j]) return GF_INVALID_ARGUMENT;
    }
    switch (m->kind) {
    case GF_MODEL_DENSE:
        status=gf_dense_requirements(m->predictor.dense,&pred,&train); if (status!=GF_OK) return status;
        inputs=m->predictor.dense->layers[0].inputs;
        outputs=m->predictor.dense->layers[m->predictor.dense->count-1].outputs; break;
    case GF_MODEL_BATCH_NETWORK:
        status=gf_batch_network_predict_workspace(m->predictor.batch,&pred); if (status!=GF_OK) return status;
        inputs=m->predictor.batch->network->layers[0].inputs;
        outputs=m->predictor.batch->network->layers[m->predictor.batch->network->count-1].outputs; break;
    case GF_MODEL_LINEAR:
        if (!m->predictor.linear.weights || !isfinite(m->predictor.linear.bias)) return GF_INVALID_ARGUMENT;
        inputs=m->predictor.linear.features; outputs=1;
        if (m->task!=GF_MODEL_REGRESSION) return GF_INVALID_ARGUMENT;
        break;
    case GF_MODEL_LOGISTIC:
        if (!m->predictor.logistic.weights || !m->predictor.logistic.biases || m->task!=GF_MODEL_CLASSIFICATION)
            return GF_INVALID_ARGUMENT;
        inputs=m->predictor.logistic.features; outputs=m->predictor.logistic.classes; break;
    case GF_MODEL_GBDT:
        if (!m->predictor.gbdt || !m->predictor.gbdt->base ||
            (m->predictor.gbdt->tree_count && !m->predictor.gbdt->trees)) return GF_INVALID_ARGUMENT;
        inputs=m->predictor.gbdt->inputs;
        outputs=m->task==GF_MODEL_REGRESSION ? m->predictor.gbdt->outputs : m->predictor.gbdt->classes;
        if ((m->task==GF_MODEL_REGRESSION && m->predictor.gbdt->classes) ||
            (m->task==GF_MODEL_CLASSIFICATION && m->predictor.gbdt->classes<2)) return GF_INVALID_ARGUMENT;
        break;
    case GF_MODEL_HOEFFDING_TREE:
    case GF_MODEL_HOEFFDING_FOREST: {
        const gf_hoeffding_tree *tree;
        if (m->kind==GF_MODEL_HOEFFDING_TREE) tree=m->predictor.tree;
        else {
            const gf_hoeffding_forest *forest=m->predictor.forest;
            if (!forest || !forest->members || !forest->count) return GF_INVALID_ARGUMENT;
            tree=forest->members[0].tree;
        }
        if (!tree || !tree->nodes || !tree->totals || !tree->counts || !tree->node_count ||
            (tree->config.task!=GF_HOEFFDING_REGRESSION && tree->config.task!=GF_HOEFFDING_CLASSIFICATION) ||
            (m->task==GF_MODEL_REGRESSION && tree->config.task!=GF_HOEFFDING_REGRESSION) ||
            (m->task==GF_MODEL_CLASSIFICATION && tree->config.task!=GF_HOEFFDING_CLASSIFICATION))
            return GF_INVALID_ARGUMENT;
        inputs=tree->config.features;
        outputs=tree->config.task==GF_HOEFFDING_CLASSIFICATION?tree->config.classes:1; break;
    }
    default: return GF_INVALID_ARGUMENT;
    }
    if (inputs!=m->pipeline->feature_count) return GF_DIMENSION_MISMATCH;
    if (m->task==GF_MODEL_REGRESSION) {
        if (outputs!=1 || m->labels || m->label_count || m->calibration || m->has_threshold) return GF_INVALID_ARGUMENT;
        if (m->has_target_scaler && (!isfinite(m->target_offset) || !isfinite(m->target_factor) || m->target_factor==0))
            return GF_INVALID_ARGUMENT;
    } else {
        if (outputs<2 || !m->labels || outputs!=m->label_count || m->has_target_scaler ||
            (m->calibration && m->calibration->classes!=outputs)) return GF_INVALID_ARGUMENT;
        for (i=0;i<outputs;++i) if (!m->labels[i].data) return GF_INVALID_ARGUMENT;
        if (m->has_threshold && (outputs!=2 || !isfinite(m->threshold) || m->threshold<0 || m->threshold>1))
            return GF_INVALID_ARGUMENT;
    }
    return GF_OK;
}
gf_status gf_raw_model_predict_validated(const gf_raw_model *m,const gf_text_span *fields,size_t field_count,
                                double *features,size_t feature_count,char *text_scratch,size_t text_capacity,
                                double *model_scratch,size_t model_scratch_count,double *scores,size_t score_count,
                                gf_model_prediction *prediction) {
    gf_model_prediction out; gf_status status; double raw=0,*result,*work=model_scratch;
    const double *model_features=features; size_t work_count=model_scratch_count,outputs,i,index=0; int classification;
    if (!m || !m->pipeline || !prediction || !features || !text_scratch) return GF_INVALID_ARGUMENT;
    if (feature_count<m->pipeline->feature_count) return GF_BUFFER_TOO_SMALL;
    classification=m->task==GF_MODEL_CLASSIFICATION;
    if (classification) {
        if (!scores || score_count!=m->label_count) return GF_DIMENSION_MISMATCH;
        result=scores; outputs=m->label_count;
    } else {
        if (scores || score_count) return GF_INVALID_ARGUMENT;
        result=&raw; outputs=1;
    }
    status=gf_pipeline_encode(m->pipeline,fields,field_count,features,m->pipeline->feature_count,text_scratch,text_capacity);
    if (status!=GF_OK) return status;
    if (m->feature_order) {
        if (!model_scratch || model_scratch_count<m->pipeline->feature_count) return GF_BUFFER_TOO_SMALL;
        for (i=0;i<m->pipeline->feature_count;++i) model_scratch[i]=features[m->feature_order[i]];
        model_features=model_scratch; work=model_scratch+m->pipeline->feature_count;
        work_count=model_scratch_count-m->pipeline->feature_count;
    }
    switch (m->kind) {
    case GF_MODEL_DENSE:
        status=gf_dense_predict(m->predictor.dense,model_features,m->pipeline->feature_count,result,outputs,
                                work,work_count); break;
    case GF_MODEL_BATCH_NETWORK:
        status=gf_batch_network_predict(m->predictor.batch,model_features,m->pipeline->feature_count,result,outputs,
                                        work,work_count); break;
    case GF_MODEL_LINEAR:
        status=gf_linear_predict(m->predictor.linear.weights,m->predictor.linear.features,m->predictor.linear.bias,
                                  model_features,m->pipeline->feature_count,result); break;
    case GF_MODEL_LOGISTIC:
        status=gf_logistic_probabilities(m->predictor.logistic.weights,m->predictor.logistic.biases,
                                          m->predictor.logistic.classes,m->predictor.logistic.features,
                                          model_features,m->pipeline->feature_count,result,outputs); break;
    case GF_MODEL_GBDT:
        status=!classification ?
            gf_gbdt_scores(m->predictor.gbdt,model_features,m->pipeline->feature_count,result,outputs) :
            gf_gbdt_probabilities(m->predictor.gbdt,model_features,m->pipeline->feature_count,result,outputs);
        break;
    case GF_MODEL_HOEFFDING_TREE:
        status=gf_hoeffding_tree_predict(m->predictor.tree,model_features,m->pipeline->feature_count,result,outputs); break;
    case GF_MODEL_HOEFFDING_FOREST:
        status=gf_hoeffding_forest_predict(m->predictor.forest,model_features,m->pipeline->feature_count,result,outputs,
                                            work,work_count); break;
    default: return GF_INVALID_ARGUMENT;
    }
    if (status!=GF_OK) return status;
    memset(&out,0,sizeof out);
    if (!classification) {
        out.value=m->has_target_scaler ? raw/m->target_factor+m->target_offset : raw;
        if (!isfinite(out.value)) return GF_OVERFLOW;
    } else {
        for (i=0;i<outputs;++i) {
            if (!isfinite(scores[i])) return GF_OVERFLOW;
            if (scores[i]>scores[index]) index=i;
        }
        if (m->calibration) {
            status=gf_calibration_apply(m->calibration,scores,outputs,scores,outputs,m->keep_calibrated_label,index,&index);
            if (status!=GF_OK) return status;
        }
        if (m->has_threshold) index=scores[1]>=m->threshold?1:0;
        out.class_index=index; out.label=m->labels[index];
    }
    *prediction=out; return GF_OK;
}
gf_status gf_raw_model_predict(const gf_raw_model *m,const gf_text_span *fields,size_t field_count,
                                double *features,size_t feature_count,char *text_scratch,size_t text_capacity,
                                double *model_scratch,size_t model_scratch_count,double *scores,size_t score_count,
                                gf_model_prediction *prediction) {
    gf_status status=gf_raw_model_validate(m);
    if (status!=GF_OK) return status;
    return gf_raw_model_predict_validated(m,fields,field_count,features,feature_count,text_scratch,text_capacity,
                                           model_scratch,model_scratch_count,scores,score_count,prediction);
}
gf_status gf_raw_model_predict_named(const gf_raw_model *m,const gf_text_span *field_names,size_t field_name_count,
                                      const gf_named_field *record,size_t record_count,gf_text_span *positional,
                                      size_t positional_capacity,double *features,size_t feature_count,
                                      char *text_scratch,size_t text_capacity,double *model_scratch,
                                      size_t model_scratch_count,double *scores,size_t score_count,
                                      gf_model_prediction *prediction) {
    gf_status status=gf_raw_model_validate(m);
    if (status!=GF_OK) return status;
    status=gf_record_bind_names(field_names,field_name_count,record,record_count,positional,positional_capacity);
    if (status!=GF_OK) return status;
    return gf_raw_model_predict_validated(m,positional,field_name_count,features,feature_count,text_scratch,text_capacity,
                                            model_scratch,model_scratch_count,scores,score_count,prediction);
}

/* Compact native checkpoint for the all-numeric linear-model subset. */
static int raw_binary64(void) {
    return sizeof(double)==8 && DBL_MANT_DIG==53 && DBL_MAX_EXP==1024 && FLT_RADIX==2;
}
static void raw_put64(unsigned char *p,uint64_t value) {
    size_t i; for (i=0;i<8;++i) p[i]=(unsigned char)(value>>(8*i));
}
static uint64_t raw_get64(const unsigned char *p) {
    size_t i; uint64_t value=0; for (i=0;i<8;++i) value|=(uint64_t)p[i]<<(8*i); return value;
}
static void raw_put_double(unsigned char *p,double value) {
    uint64_t bits; memcpy(&bits,&value,8); raw_put64(p,bits);
}
static double raw_get_double(const unsigned char *p) {
    uint64_t bits=raw_get64(p); double value; memcpy(&value,&bits,8); return value;
}
static int raw_numeric_kind(uint64_t kind) {
    return kind==GF_COLUMN_NUMBER || kind==GF_COLUMN_BOOLEAN || kind==GF_COLUMN_DURATION ||
        kind==GF_COLUMN_MISSING_INDICATOR;
}
gf_status gf_raw_linear_state_size(const gf_raw_model *m,size_t *bytes) {
    size_t i,n,stride; gf_status status;
    if (!raw_binary64() || !bytes) return GF_INVALID_ARGUMENT;
    status=gf_raw_model_validate(m); if (status!=GF_OK) return status;
    if (m->task!=GF_MODEL_REGRESSION || m->kind!=GF_MODEL_LINEAR || m->feature_order ||
        m->pipeline->column_count!=m->pipeline->feature_count) return GF_INVALID_ARGUMENT;
    n=m->pipeline->column_count; stride=m->pipeline->offsets?56:40;
    if (n>(SIZE_MAX-48)/stride) return GF_OVERFLOW;
    for (i=0;i<n;++i) {
        const gf_pipeline_column *c=m->pipeline->columns+i;
        if (!raw_numeric_kind((uint64_t)c->kind) || c->width!=1 || !isfinite(c->imputed_value) ||
            !isfinite(m->predictor.linear.weights[i])) return GF_INVALID_ARGUMENT;
    }
    *bytes=48+n*stride; return GF_OK;
}
gf_status gf_raw_linear_state_write(const gf_raw_model *m,void *output,size_t capacity,size_t *written) {
    static const unsigned char magic[8]={'G','F','R','L',1,0,0,0};
    unsigned char *bytes=(unsigned char *)output,*entry; size_t total,n,i; uint64_t flags=0; gf_status status;
    if (!output || !written) return GF_INVALID_ARGUMENT;
    status=gf_raw_linear_state_size(m,&total); if (status!=GF_OK) return status;
    if (capacity<total) return GF_BUFFER_TOO_SMALL;
    n=m->pipeline->column_count;
    if (m->pipeline->offsets) flags|=1;
    if (m->has_target_scaler) flags|=2;
    memcpy(bytes,magic,8); raw_put64(bytes+8,(uint64_t)n); raw_put64(bytes+16,flags);
    raw_put_double(bytes+24,m->has_target_scaler?m->target_offset:0);
    raw_put_double(bytes+32,m->has_target_scaler?m->target_factor:1);
    raw_put_double(bytes+40,m->predictor.linear.bias);
    entry=bytes+48;
    for (i=0;i<n;++i) {
        const gf_pipeline_column *c=m->pipeline->columns+i;
        raw_put64(entry,(uint64_t)c->input_column); raw_put64(entry+8,(uint64_t)c->kind);
        raw_put64(entry+16,(uint64_t)c->impute_empty | ((uint64_t)c->impute_missing<<1));
        raw_put_double(entry+24,c->imputed_value); entry+=32;
    }
    for (i=0;i<n;++i) raw_put_double(entry+8*i,m->predictor.linear.weights[i]);
    entry+=8*n;
    if (flags&1) {
        for (i=0;i<n;++i) raw_put_double(entry+8*i,m->pipeline->offsets[i]);
        entry+=8*n;
        for (i=0;i<n;++i) raw_put_double(entry+8*i,m->pipeline->factors[i]);
    }
    *written=total; return GF_OK;
}
gf_status gf_raw_linear_state_read(const void *input,size_t length,gf_pipeline_column *columns,size_t column_capacity,
                                   double *weights,size_t weight_capacity,double *offsets,double *factors,
                                   size_t scaler_capacity,gf_pipeline *pipeline,gf_raw_model *model) {
    static const unsigned char magic[8]={'G','F','R','L',1,0,0,0};
    const unsigned char *bytes=(const unsigned char *)input,*entry,*values; gf_pipeline p; gf_raw_model m;
    uint64_t count,flags; size_t n,i,stride,total; double target_offset,target_factor,bias;
    if (!raw_binary64() || !input || !columns || !weights || !pipeline || !model || (offsets && offsets==factors))
        return GF_INVALID_ARGUMENT;
    if (length<48 || memcmp(bytes,magic,8)) return GF_INVALID_FORMAT;
    count=raw_get64(bytes+8); flags=raw_get64(bytes+16);
    if (!count || count>SIZE_MAX || flags>3) return GF_INVALID_FORMAT;
    n=(size_t)count; stride=(flags&1)?56:40;
    if (n>(SIZE_MAX-48)/stride || n>SIZE_MAX/sizeof(*columns) || n>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    total=48+n*stride; if (length!=total) return GF_INVALID_FORMAT;
    if (column_capacity<n || weight_capacity<n || ((flags&1) && (!offsets || !factors || scaler_capacity<n)))
        return GF_BUFFER_TOO_SMALL;
    target_offset=raw_get_double(bytes+24); target_factor=raw_get_double(bytes+32); bias=raw_get_double(bytes+40);
    if (!isfinite(target_offset) || !isfinite(target_factor) || !isfinite(bias) || ((flags&2) && target_factor==0))
        return GF_INVALID_FORMAT;
    entry=bytes+48;
    for (i=0;i<n;++i,entry+=32) {
        uint64_t field=raw_get64(entry),kind=raw_get64(entry+8),impute=raw_get64(entry+16);
        if (field>SIZE_MAX || !raw_numeric_kind(kind) || impute>3 || !isfinite(raw_get_double(entry+24)))
            return GF_INVALID_FORMAT;
    }
    values=entry;
    for (i=0;i<n;++i) if (!isfinite(raw_get_double(values+8*i))) return GF_INVALID_FORMAT;
    values+=8*n;
    if (flags&1) {
        for (i=0;i<n;++i) if (!isfinite(raw_get_double(values+8*i)) ||
             !isfinite(raw_get_double(values+8*n+8*i)) || raw_get_double(values+8*n+8*i)==0) return GF_INVALID_FORMAT;
    }
    entry=bytes+48;
    for (i=0;i<n;++i,entry+=32) {
        gf_pipeline_column c; uint64_t impute=raw_get64(entry+16);
        memset(&c,0,sizeof c); c.input_column=(size_t)raw_get64(entry); c.kind=(gf_column_kind)raw_get64(entry+8);
        c.width=1; c.impute_empty=(int)(impute&1); c.impute_missing=(int)((impute>>1)&1);
        c.imputed_value=raw_get_double(entry+24); columns[i]=c;
    }
    values=entry; for (i=0;i<n;++i) weights[i]=raw_get_double(values+8*i); values+=8*n;
    if (flags&1) {
        for (i=0;i<n;++i) offsets[i]=raw_get_double(values+8*i);
        values+=8*n; for (i=0;i<n;++i) factors[i]=raw_get_double(values+8*i);
    }
    p.columns=columns; p.column_count=n; p.feature_count=n; p.offsets=(flags&1)?offsets:NULL; p.factors=(flags&1)?factors:NULL;
    memset(&m,0,sizeof m); m.pipeline=pipeline; m.task=GF_MODEL_REGRESSION; m.kind=GF_MODEL_LINEAR;
    m.predictor.linear.weights=weights; m.predictor.linear.features=n; m.predictor.linear.bias=bias;
    m.has_target_scaler=(flags&2)!=0; m.target_offset=target_offset; m.target_factor=target_factor;
    *pipeline=p; *model=m; return GF_OK;
}

gf_status gf_raw_model_evaluate(const gf_raw_model *m,const gf_text_span *records,size_t rows,size_t fields,
                                 const size_t *indices,size_t selected,const double *regression_targets,
                                 const size_t *class_targets,gf_regression_metrics *regression,
                                 gf_confusion *confusion,double *features,size_t feature_count,
                                 char *text_scratch,size_t text_capacity,double *model_scratch,
                                 size_t model_scratch_count,double *class_scores,size_t score_count) {
    size_t i; gf_status status=gf_raw_model_validate(m);
    if (status!=GF_OK) return status;
    if (!records || !fields || !selected || rows>SIZE_MAX/fields ||
        rows*fields>SIZE_MAX/sizeof(*records)) return GF_INVALID_ARGUMENT;
    if (!indices && selected>rows) return GF_DIMENSION_MISMATCH;
    if (m->task==GF_MODEL_REGRESSION) {
        if (!regression_targets || !regression || class_targets || confusion || class_scores || score_count)
            return GF_INVALID_ARGUMENT;
        memset(regression,0,sizeof *regression);
    } else {
        if (!class_targets || !confusion || regression_targets || regression || !class_scores ||
            score_count!=m->label_count || confusion->classes!=m->label_count || !confusion->cells)
            return GF_INVALID_ARGUMENT;
    }
    for (i=0;i<selected;++i) {
        gf_model_prediction prediction; size_t row=indices?indices[i]:i;
        if (row>=rows) return GF_DIMENSION_MISMATCH;
        status=gf_raw_model_predict_validated(m,records+row*fields,fields,features,feature_count,
                                                text_scratch,text_capacity,model_scratch,model_scratch_count,
                                                class_scores,score_count,&prediction);
        if (status!=GF_OK) return status;
        if (m->task==GF_MODEL_REGRESSION)
            status=gf_regression_add(regression,regression_targets[row],prediction.value);
        else status=gf_confusion_add(confusion,class_targets[row],prediction.class_index);
        if (status!=GF_OK) return status;
    }
    return GF_OK;
}

static int target_space(unsigned char c) {
    return c==' ' || c=='\t' || c=='\n' || c=='\r' || c=='\v' || c=='\f';
}
static gf_status raw_record_target(const gf_text_span *records,size_t row,size_t fields,size_t target_field,
                                    gf_text_span *target) {
    size_t begin=0,end;
    *target=records[row*fields+target_field];
    if (!target->data) return GF_INVALID_ARGUMENT;
    end=target->length;
    while (begin<end && target_space((unsigned char)target->data[begin])) ++begin;
    while (end>begin && target_space((unsigned char)target->data[end-1])) --end;
    if (begin==end) return GF_INVALID_ARGUMENT;
    target->data+=begin; target->length=end-begin; return GF_OK;
}
static gf_status raw_class_target(const gf_raw_model *m,gf_text_span target,size_t *actual) {
    size_t index;
    for (index=0;index<m->label_count;++index) if (m->labels[index].length==target.length &&
        !memcmp(m->labels[index].data,target.data,target.length)) break;
    if (index==m->label_count) return GF_INVALID_ARGUMENT;
    *actual=index; return GF_OK;
}
gf_status gf_raw_model_evaluate_records(const gf_raw_model *m,const gf_text_span *records,size_t rows,
                                         size_t fields,size_t target_field,const size_t *indices,size_t selected,
                                         gf_regression_metrics *regression,gf_confusion *confusion,
                                         double *features,size_t feature_count,char *text_scratch,size_t text_capacity,
                                         double *model_scratch,size_t model_scratch_count,
                                         double *class_scores,size_t score_count) {
    size_t i; gf_status status=gf_raw_model_validate(m);
    if (status!=GF_OK) return status;
    if (!records || !fields || target_field>=fields || !selected) return GF_INVALID_ARGUMENT;
    if (rows>SIZE_MAX/fields || rows*fields>SIZE_MAX/sizeof(*records)) return GF_OVERFLOW;
    if (!indices && selected>rows) return GF_DIMENSION_MISMATCH;
    if (m->task==GF_MODEL_REGRESSION) {
        if (!regression || confusion || class_scores || score_count) return GF_INVALID_ARGUMENT;
        memset(regression,0,sizeof *regression);
    } else {
        if (regression || !confusion || confusion->classes!=m->label_count || !confusion->cells ||
            !class_scores || score_count!=m->label_count) return GF_INVALID_ARGUMENT;
    }
    for (i=0;i<selected;++i) {
        gf_model_prediction prediction; gf_text_span target; size_t row=indices?indices[i]:i;
        if (row>=rows) return GF_DIMENSION_MISMATCH;
        status=raw_record_target(records,row,fields,target_field,&target); if (status!=GF_OK) return status;
        if (m->task==GF_MODEL_REGRESSION) {
            double actual;
            status=gf_parse_float(target.data,target.length,&actual); if (status!=GF_OK) return status;
            status=gf_raw_model_predict_validated(m,records+row*fields,fields,features,feature_count,
                                                    text_scratch,text_capacity,model_scratch,model_scratch_count,
                                                    NULL,0,&prediction);
            if (status!=GF_OK) return status;
            status=gf_regression_add(regression,actual,prediction.value);
        } else {
            size_t actual;
            status=raw_class_target(m,target,&actual); if (status!=GF_OK) return status;
            status=gf_raw_model_predict_validated(m,records+row*fields,fields,features,feature_count,
                                                    text_scratch,text_capacity,model_scratch,model_scratch_count,
                                                    class_scores,score_count,&prediction);
            if (status!=GF_OK) return status;
            status=gf_confusion_add(confusion,actual,prediction.class_index);
        }
        if (status!=GF_OK) return status;
    }
    return GF_OK;
}
gf_status gf_raw_model_score_records(const gf_raw_model *m,const gf_text_span *records,size_t rows,
                                      size_t fields,size_t target_field,const size_t *indices,size_t selected,
                                      double *scores,size_t score_capacity,size_t *targets,size_t target_capacity,
                                      double *features,size_t feature_count,char *text_scratch,size_t text_capacity,
                                      double *model_scratch,size_t model_scratch_count) {
    size_t i,total; gf_status status=gf_raw_model_validate(m);
    if (status!=GF_OK) return status;
    if (m->task!=GF_MODEL_CLASSIFICATION || !records || !fields || target_field>=fields || !selected ||
        !scores || !targets) return GF_INVALID_ARGUMENT;
    if (rows>SIZE_MAX/fields || rows*fields>SIZE_MAX/sizeof(*records) ||
        selected>SIZE_MAX/m->label_count || selected>SIZE_MAX/sizeof(*targets)) return GF_OVERFLOW;
    total=selected*m->label_count;
    if (total>SIZE_MAX/sizeof(*scores)) return GF_OVERFLOW;
    if (score_capacity<total || target_capacity<selected) return GF_BUFFER_TOO_SMALL;
    if (!indices && selected>rows) return GF_DIMENSION_MISMATCH;
    for (i=0;i<selected;++i) {
        gf_text_span target; gf_model_prediction prediction; size_t row=indices?indices[i]:i,actual;
        if (row>=rows) return GF_DIMENSION_MISMATCH;
        status=raw_record_target(records,row,fields,target_field,&target); if (status!=GF_OK) return status;
        status=raw_class_target(m,target,&actual); if (status!=GF_OK) return status;
        status=gf_raw_model_predict_validated(m,records+row*fields,fields,features,feature_count,
                                                text_scratch,text_capacity,model_scratch,model_scratch_count,
                                                scores+i*m->label_count,m->label_count,&prediction);
        if (status!=GF_OK) return status;
        targets[i]=actual;
    }
    return GF_OK;
}
