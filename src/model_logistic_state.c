/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/model.h"
#include <float.h>
#include <math.h>
#include <string.h>
static const unsigned char magic[8]={'G','F','R','G',1,0,0,0};
static int binary64(void) { return sizeof(double)==8 && DBL_MANT_DIG==53 && DBL_MAX_EXP==1024 && FLT_RADIX==2; }
static void put64(unsigned char *p,uint64_t value) {
    size_t i; for (i=0;i<8;++i) p[i]=(unsigned char)(value>>(8*i));
}
static uint64_t get64(const unsigned char *p) {
    size_t i; uint64_t value=0; for (i=0;i<8;++i) value|=(uint64_t)p[i]<<(8*i); return value;
}
static void put_double(unsigned char *p,double value) { uint64_t bits; memcpy(&bits,&value,8); put64(p,bits); }
static double get_double(const unsigned char *p) { uint64_t bits=get64(p); double value; memcpy(&value,&bits,8); return value; }
static int scalar_kind(uint64_t kind) {
    return kind==GF_COLUMN_NUMBER || kind==GF_COLUMN_BOOLEAN || kind==GF_COLUMN_DURATION ||
        kind==GF_COLUMN_MISSING_INDICATOR;
}
static gf_status layout(size_t features,size_t classes,int scaled,size_t label_bytes,size_t *total) {
    size_t n=48,columns,weights,biases,scaler=0,lengths;
    if (!features || classes<2 || features>SIZE_MAX/32 || features>SIZE_MAX/classes) return GF_OVERFLOW;
    columns=features*32; weights=features*classes;
    if (weights>SIZE_MAX/8 || classes>SIZE_MAX/8 || (scaled && features>SIZE_MAX/16))
        return GF_OVERFLOW;
    weights*=8; biases=classes*8; lengths=classes*8;
    if (scaled) scaler=features*16;
    if (columns>SIZE_MAX-n) return GF_OVERFLOW;
    n+=columns;
    if (weights>SIZE_MAX-n) return GF_OVERFLOW;
    n+=weights;
    if (biases>SIZE_MAX-n) return GF_OVERFLOW;
    n+=biases;
    if (scaler>SIZE_MAX-n) return GF_OVERFLOW;
    n+=scaler;
    if (lengths>SIZE_MAX-n) return GF_OVERFLOW;
    n+=lengths;
    if (label_bytes>SIZE_MAX-n) return GF_OVERFLOW;
    *total=n+label_bytes; return GF_OK;
}
gf_status gf_raw_logistic_state_size(const gf_raw_model *m,size_t *bytes) {
    size_t i,j,n,c,label_bytes=0; gf_status status;
    if (!binary64() || !bytes) return GF_INVALID_ARGUMENT;
    status=gf_raw_model_validate(m); if (status!=GF_OK) return status;
    if (m->task!=GF_MODEL_CLASSIFICATION || m->kind!=GF_MODEL_LOGISTIC || m->feature_order || m->calibration ||
        m->pipeline->column_count!=m->pipeline->feature_count) return GF_INVALID_ARGUMENT;
    n=m->pipeline->feature_count; c=m->label_count;
    if (!n || c<2) return GF_INVALID_ARGUMENT;
    for (i=0;i<n;++i) {
        const gf_pipeline_column *column=m->pipeline->columns+i;
        if (!scalar_kind((uint64_t)column->kind) || column->width!=1 || !isfinite(column->imputed_value))
            return GF_INVALID_ARGUMENT;
    }
    for (i=0;i<c;++i) {
        if (!m->labels[i].length || m->labels[i].length>SIZE_MAX-label_bytes) return GF_INVALID_ARGUMENT;
        label_bytes+=m->labels[i].length;
        if (!isfinite(m->predictor.logistic.biases[i])) return GF_INVALID_ARGUMENT;
        for (j=0;j<i;++j) if (m->labels[i].length==m->labels[j].length &&
            !memcmp(m->labels[i].data,m->labels[j].data,m->labels[i].length)) return GF_INVALID_ARGUMENT;
    }
    if (n>SIZE_MAX/c) return GF_OVERFLOW;
    for (i=0;i<n*c;++i) if (!isfinite(m->predictor.logistic.weights[i])) return GF_INVALID_ARGUMENT;
    return layout(n,c,m->pipeline->offsets!=NULL,label_bytes,bytes);
}
gf_status gf_raw_logistic_state_write(const gf_raw_model *m,void *output,size_t capacity,size_t *written) {
    unsigned char *bytes=(unsigned char *)output,*p; size_t total,n,c,i,j,label_bytes=0; uint64_t flags=0; gf_status status;
    if (!output || !written) return GF_INVALID_ARGUMENT;
    status=gf_raw_logistic_state_size(m,&total); if (status!=GF_OK) return status;
    if (capacity<total) return GF_BUFFER_TOO_SMALL;
    n=m->pipeline->feature_count; c=m->label_count;
    if (m->pipeline->offsets) flags|=1;
    if (m->has_threshold) flags|=2;
    for (i=0;i<c;++i) label_bytes+=m->labels[i].length;
    memcpy(bytes,magic,8); put64(bytes+8,(uint64_t)n); put64(bytes+16,(uint64_t)c);
    put64(bytes+24,flags); put_double(bytes+32,m->has_threshold?m->threshold:0); put64(bytes+40,(uint64_t)label_bytes);
    p=bytes+48;
    for (i=0;i<n;++i) {
        const gf_pipeline_column *column=m->pipeline->columns+i;
        put64(p,(uint64_t)column->input_column); put64(p+8,(uint64_t)column->kind);
        put64(p+16,(uint64_t)column->impute_empty | ((uint64_t)column->impute_missing<<1));
        put_double(p+24,column->imputed_value); p+=32;
    }
    for (i=0;i<n*c;++i) put_double(p+8*i,m->predictor.logistic.weights[i]);
    p+=8*n*c;
    for (i=0;i<c;++i) put_double(p+8*i,m->predictor.logistic.biases[i]);
    p+=8*c;
    if (flags&1) {
        for (i=0;i<n;++i) put_double(p+8*i,m->pipeline->offsets[i]);
        p+=8*n;
        for (i=0;i<n;++i) put_double(p+8*i,m->pipeline->factors[i]);
        p+=8*n;
    }
    for (i=0;i<c;++i) put64(p+8*i,(uint64_t)m->labels[i].length);
    p+=8*c;
    for (i=0;i<c;++i) {
        for (j=0;j<m->labels[i].length;++j) p[j]=(unsigned char)m->labels[i].data[j];
        p+=m->labels[i].length;
    }
    *written=total; return GF_OK;
}
gf_status gf_raw_logistic_state_read(const void *input,size_t length,gf_pipeline_column *columns,size_t column_capacity,
                                     double *weights,size_t weight_capacity,double *biases,size_t bias_capacity,
                                     double *offsets,double *factors,size_t scaler_capacity,gf_label *labels,
                                     size_t label_capacity,char *label_bytes,size_t label_byte_capacity,
                                     gf_pipeline *pipeline,gf_raw_model *model) {
    const unsigned char *bytes=(const unsigned char *)input,*p,*weight_data,*bias_data,*scale_data,*length_data,*text_data;
    uint64_t features,classes,flags,label_size; size_t n,c,total,i,j,used=0; double threshold;
    gf_pipeline parsed; gf_raw_model result; gf_status status;
    if (!binary64() || !input || !columns || !weights || !biases || !labels || !label_bytes || !pipeline || !model ||
        (offsets && offsets==factors)) return GF_INVALID_ARGUMENT;
    if (length<48 || memcmp(bytes,magic,8)) return GF_INVALID_FORMAT;
    features=get64(bytes+8); classes=get64(bytes+16); flags=get64(bytes+24); label_size=get64(bytes+40);
    if (!features || features>SIZE_MAX || classes<2 || classes>SIZE_MAX || flags>3 || label_size>SIZE_MAX)
        return GF_INVALID_FORMAT;
    n=(size_t)features; c=(size_t)classes; threshold=get_double(bytes+32);
    if (!isfinite(threshold) || ((flags&2) && (threshold<0 || threshold>1))) return GF_INVALID_FORMAT;
    status=layout(n,c,(flags&1)!=0,(size_t)label_size,&total); if (status!=GF_OK) return status;
    if (total!=length) return GF_INVALID_FORMAT;
    if (column_capacity<n || weight_capacity<n*c || bias_capacity<c || label_capacity<c ||
        label_byte_capacity<(size_t)label_size || ((flags&1) && (!offsets || !factors || scaler_capacity<n)))
        return GF_BUFFER_TOO_SMALL;
    p=bytes+48;
    for (i=0;i<n;++i,p+=32) {
        uint64_t field=get64(p),kind=get64(p+8),impute=get64(p+16);
        if (field>SIZE_MAX || !scalar_kind(kind) || impute>3 || !isfinite(get_double(p+24))) return GF_INVALID_FORMAT;
    }
    weight_data=p;
    for (i=0;i<n*c;++i) if (!isfinite(get_double(p+8*i))) return GF_INVALID_FORMAT;
    p+=8*n*c; bias_data=p;
    for (i=0;i<c;++i) if (!isfinite(get_double(p+8*i))) return GF_INVALID_FORMAT;
    p+=8*c; scale_data=p;
    if (flags&1) {
        for (i=0;i<n;++i) if (!isfinite(get_double(p+8*i)) || !isfinite(get_double(p+8*n+8*i)) ||
            get_double(p+8*n+8*i)==0) return GF_INVALID_FORMAT;
        p+=16*n;
    }
    length_data=p; p+=8*c; text_data=p;
    for (i=0;i<c;++i) {
        uint64_t width=get64(length_data+8*i); size_t previous=0;
        if (!width || width>(size_t)label_size-used) return GF_INVALID_FORMAT;
        for (j=0;j<i;++j) {
            if (width==get64(length_data+8*j) &&
                !memcmp(text_data+used,text_data+previous,(size_t)width)) return GF_INVALID_FORMAT;
            previous+=(size_t)get64(length_data+8*j);
        }
        used+=(size_t)width;
    }
    if (used!=(size_t)label_size) return GF_INVALID_FORMAT;
    p=bytes+48;
    for (i=0;i<n;++i,p+=32) {
        gf_pipeline_column column; uint64_t impute=get64(p+16);
        memset(&column,0,sizeof column); column.input_column=(size_t)get64(p);
        column.kind=(gf_column_kind)get64(p+8); column.width=1;
        column.impute_empty=(int)(impute&1); column.impute_missing=(int)((impute>>1)&1);
        column.imputed_value=get_double(p+24); columns[i]=column;
    }
    for (i=0;i<n*c;++i) weights[i]=get_double(weight_data+8*i);
    for (i=0;i<c;++i) biases[i]=get_double(bias_data+8*i);
    if (flags&1) for (i=0;i<n;++i) {
        offsets[i]=get_double(scale_data+8*i); factors[i]=get_double(scale_data+8*n+8*i);
    }
    memcpy(label_bytes,text_data,used); used=0;
    for (i=0;i<c;++i) {
        size_t width=(size_t)get64(length_data+8*i);
        labels[i].data=label_bytes+used; labels[i].length=width; used+=width;
    }
    parsed.columns=columns; parsed.column_count=n; parsed.feature_count=n;
    parsed.offsets=(flags&1)?offsets:NULL; parsed.factors=(flags&1)?factors:NULL;
    memset(&result,0,sizeof result); result.pipeline=pipeline; result.task=GF_MODEL_CLASSIFICATION;
    result.kind=GF_MODEL_LOGISTIC; result.predictor.logistic.weights=weights;
    result.predictor.logistic.biases=biases; result.predictor.logistic.features=n;
    result.predictor.logistic.classes=c; result.labels=labels; result.label_count=c;
    result.has_threshold=(flags&2)!=0; result.threshold=threshold;
    *pipeline=parsed; *model=result; return GF_OK;
}
