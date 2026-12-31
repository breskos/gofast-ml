/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/series.h"
#include <math.h>
#include <string.h>

static int later(const double *times,size_t a,size_t b) {
    return times[a]>times[b] || (times[a]==times[b] && a>b);
}
static void sift(const double *times,size_t *order,size_t root,size_t n) {
    for (;;) {
        size_t child,tmp;
        if (root>=n/2) return;
        child=2*root+1;
        if (child+1<n && later(times,order[child+1],order[child])) ++child;
        if (!later(times,order[child],order[root])) return;
        tmp=order[root]; order[root]=order[child]; order[child]=tmp; root=child;
    }
}
gf_status gf_series_order(const double *times,size_t rows,size_t *order,size_t capacity) {
    size_t i;
    if (!times || !order) return GF_INVALID_ARGUMENT;
    if (rows>SIZE_MAX/sizeof(*order) || rows>SIZE_MAX/sizeof(*times)) return GF_OVERFLOW;
    if (capacity<rows) return GF_BUFFER_TOO_SMALL;
    for (i=0;i<rows;++i) if (!isfinite(times[i])) return GF_INVALID_ARGUMENT;
    for (i=0;i<rows;++i) order[i]=i;
    for (i=rows/2;i>0;--i) sift(times,order,i-1,rows);
    for (i=rows;i>1;--i) { size_t tmp=order[0]; order[0]=order[i-1]; order[i-1]=tmp; sift(times,order,0,i-1); }
    return GF_OK;
}
gf_status gf_series_compute(const double *times,const size_t *entities,const double *values,
                             size_t rows,size_t columns,size_t entity,double target,
                             const gf_series_feature *features,size_t nf,double *output,size_t no,
                             size_t *scratch,size_t ns) {
    size_t i,j,n=0;
    if (!times || !values || !columns || !isfinite(target) || !features || !nf || !output || !scratch)
        return GF_INVALID_ARGUMENT;
    if (rows>SIZE_MAX/columns || rows*columns>SIZE_MAX/sizeof(*values) || rows>SIZE_MAX/sizeof(*scratch) ||
        nf>SIZE_MAX/sizeof(*features)) return GF_OVERFLOW;
    if (no!=nf) return GF_DIMENSION_MISMATCH;
    if (ns<rows) return GF_BUFFER_TOO_SMALL;
    for (i=0;i<rows;++i) {
        if (!isfinite(times[i]) || (i && times[i]<times[i-1])) return GF_INVALID_ARGUMENT;
        for (j=0;j<columns;++j) if (isinf(values[i*columns+j])) return GF_INVALID_ARGUMENT;
        if ((!entities || entities[i]==entity) && times[i]<target) scratch[n++]=i;
    }
    for (i=0;i<nf;++i) {
        const gf_series_feature *f=&features[i]; size_t from=0,count=0;
        double mean=0,m2=0,min=INFINITY,max=-INFINITY;
        if (f->source>=columns || f->kind<GF_SERIES_LAG || f->kind>GF_SERIES_STD ||
            !isfinite(f->distance) || f->distance<0) return GF_INVALID_ARGUMENT;
        if (f->kind==GF_SERIES_LAG || f->kind==GF_SERIES_DIFFERENCE) {
            if (!f->steps || f->steps>100000 || f->distance!=0) return GF_INVALID_ARGUMENT;
            if (f->kind==GF_SERIES_LAG)
                output[i]=n<f->steps?NAN:values[scratch[n-f->steps]*columns+f->source];
            else if (n<=f->steps) output[i]=NAN;
            else {
                output[i]=values[scratch[n-1]*columns+f->source]-values[scratch[n-1-f->steps]*columns+f->source];
                if (isinf(output[i])) return GF_OVERFLOW;
            }
            continue;
        }
        if ((f->steps==0)==(f->distance==0) || f->steps>100000) return GF_INVALID_ARGUMENT;
        if (f->steps) {
            if (n<f->steps) { output[i]=NAN; continue; }
            from=n-f->steps;
        } else {
            double start=target-f->distance;
            if (!isfinite(start)) return GF_OVERFLOW;
            if (!n || times[scratch[0]]>start) { output[i]=NAN; continue; }
            from=n;
            while (from && times[scratch[from-1]]>=start) --from;
        }
        for (j=from;j<n;++j) {
            double x=values[scratch[j]*columns+f->source],delta;
            if (isnan(x)) continue;
            ++count; if (x<min) min=x; if (x>max) max=x;
            delta=x-mean; mean+=delta/(double)count; m2+=delta*(x-mean);
            if (!isfinite(mean) || !isfinite(m2)) return GF_OVERFLOW;
        }
        if (!count || (f->kind==GF_SERIES_STD && count<2)) output[i]=NAN;
        else if (f->kind==GF_SERIES_MEAN) output[i]=mean;
        else if (f->kind==GF_SERIES_MIN) output[i]=min;
        else if (f->kind==GF_SERIES_MAX) output[i]=max;
        else output[i]=sqrt(fmax(m2,0)/(double)(count-1));
    }
    return GF_OK;
}
gf_status gf_series_history_init(gf_series_history *history,size_t capacity,size_t columns,
                                  double *times,size_t nt,double *values,size_t nv) {
    gf_series_history out;
    if (!history || !capacity || !columns || !times || !values) return GF_INVALID_ARGUMENT;
    if (capacity>SIZE_MAX/columns || capacity*columns>SIZE_MAX/sizeof(double) ||
        capacity>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    if (nt<capacity || nv<capacity*columns) return GF_BUFFER_TOO_SMALL;
    out.capacity=capacity; out.columns=columns; out.length=0; out.next=0; out.times=times; out.values=values;
    *history=out; return GF_OK;
}
gf_status gf_series_history_add(gf_series_history *h,double time,const double *values,size_t count) {
    size_t i,last;
    if (!h || !h->times || !h->values || !h->capacity || !h->columns || !values || !isfinite(time))
        return GF_INVALID_ARGUMENT;
    if (count!=h->columns) return GF_DIMENSION_MISMATCH;
    if (h->length>h->capacity || h->next>=h->capacity) return GF_INVALID_ARGUMENT;
    if (h->length) {
        last=h->next?h->next-1:h->capacity-1;
        if (time<h->times[last]) return GF_INVALID_ARGUMENT;
    }
    for (i=0;i<count;++i) if (isinf(values[i])) return GF_INVALID_ARGUMENT;
    h->times[h->next]=time; memcpy(h->values+h->next*h->columns,values,h->columns*sizeof(double));
    if (++h->next==h->capacity) h->next=0;
    if (h->length<h->capacity) ++h->length;
    return GF_OK;
}
gf_status gf_series_history_workspace(const gf_series_history *h,size_t *doubles,size_t *indices) {
    if (!h || !h->capacity || !h->columns || !h->times || !h->values || !doubles || !indices)
        return GF_INVALID_ARGUMENT;
    if (h->columns==SIZE_MAX || h->capacity>SIZE_MAX/(h->columns+1) ||
        h->capacity*(h->columns+1)>SIZE_MAX/sizeof(double) || h->capacity>SIZE_MAX/sizeof(size_t)) return GF_OVERFLOW;
    *doubles=h->capacity*(h->columns+1); *indices=h->capacity; return GF_OK;
}
gf_status gf_series_history_compute(const gf_series_history *h,double target,const gf_series_feature *features,
                                     size_t nf,double *output,size_t no,double *scratch,size_t ns,
                                     size_t *indices,size_t ni) {
    size_t nd,need,i,start; double *times,*values; gf_status status;
    if (!scratch || !indices) return GF_INVALID_ARGUMENT;
    status=gf_series_history_workspace(h,&nd,&need); if (status!=GF_OK) return status;
    if (h->length>h->capacity || h->next>=h->capacity) return GF_INVALID_ARGUMENT;
    if (ns<nd || ni<need) return GF_BUFFER_TOO_SMALL;
    times=scratch; values=times+h->capacity; start=h->length==h->capacity?h->next:0;
    for (i=0;i<h->length;++i) {
        size_t slot=start+i;
        if (slot>=h->capacity) slot-=h->capacity;
        times[i]=h->times[slot]; memcpy(values+i*h->columns,h->values+slot*h->columns,h->columns*sizeof(double));
    }
    return gf_series_compute(times,NULL,values,h->length,h->columns,0,target,features,nf,output,no,indices,ni);
}

gf_status gf_series_forecast_regression(const gf_series_history *history,const double *future_times,
                                         const double *future_values,size_t rows,size_t target_column,
                                         const gf_series_feature *features,size_t nf,
                                         gf_series_forecast_predictor predict,void *user,
                                         double *output,size_t no,gf_forecast_storage *s) {
    gf_series_history copy; size_t need,indices,i,start,d; gf_status status;
    if (!history || !future_times || !future_values || !rows || !features || !nf || !predict || !output || !s ||
        !s->history_times || !s->history_values || !s->series_scratch || !s->history_indices ||
        !s->future_order || !s->row || !s->derived) return GF_INVALID_ARGUMENT;
    status=gf_series_history_workspace(history,&need,&indices); if (status!=GF_OK) return status;
    d=history->columns;
    if (history->length>history->capacity || history->next>=history->capacity || target_column>=d) return GF_INVALID_ARGUMENT;
    if (rows>SIZE_MAX/d || rows*d>SIZE_MAX/sizeof(double) || rows>SIZE_MAX/sizeof(size_t)) return GF_OVERFLOW;
    if (no!=rows) return GF_DIMENSION_MISMATCH;
    if (s->history_time_capacity<history->capacity || s->history_value_capacity<history->capacity*d ||
        s->series_scratch_count<need || s->history_index_count<indices || s->future_order_count<rows ||
        s->row_count<d || s->derived_count<nf) return GF_BUFFER_TOO_SMALL;
    for (i=0;i<rows*d;++i) if (isinf(future_values[i])) return GF_INVALID_ARGUMENT;
    status=gf_series_order(future_times,rows,s->future_order,s->future_order_count); if (status!=GF_OK) return status;
    if (history->length) {
        size_t last=history->next?history->next-1:history->capacity-1;
        if (future_times[s->future_order[0]]<history->times[last]) return GF_INVALID_ARGUMENT;
    }
    status=gf_series_history_init(&copy,history->capacity,d,s->history_times,s->history_time_capacity,
                                  s->history_values,s->history_value_capacity);
    if (status!=GF_OK) return status;
    start=history->length==history->capacity?history->next:0;
    for (i=0;i<history->length;++i) {
        size_t slot=start+i; if (slot>=history->capacity) slot-=history->capacity;
        status=gf_series_history_add(&copy,history->times[slot],history->values+slot*d,d);
        if (status!=GF_OK) return status;
    }
    for (i=0;i<rows;++i) {
        size_t row=s->future_order[i]; double value;
        status=gf_series_history_compute(&copy,future_times[row],features,nf,s->derived,nf,
                                          s->series_scratch,s->series_scratch_count,s->history_indices,s->history_index_count);
        if (status!=GF_OK) return status;
        status=predict(future_values+row*d,d,s->derived,nf,user,&value); if (status!=GF_OK) return status;
        if (!isfinite(value)) return GF_OVERFLOW;
        memcpy(s->row,future_values+row*d,d*sizeof(double)); s->row[target_column]=value;
        status=gf_series_history_add(&copy,future_times[row],s->row,d); if (status!=GF_OK) return status;
        output[row]=value;
    }
    return GF_OK;
}

typedef struct {
    gf_series_class_predictor predict;
    void *user;
    size_t classes;
} gf_forecast_class_context;
static gf_status forecast_class_adapter(const double *known,size_t columns,const double *derived,
                                         size_t count,void *user,double *prediction) {
    gf_forecast_class_context *context=(gf_forecast_class_context *)user;
    size_t label; gf_status status=context->predict(known,columns,derived,count,context->user,&label);
    if (status!=GF_OK) return status;
    if (label>=context->classes) return GF_INVALID_ARGUMENT;
    *prediction=(double)label; return GF_OK;
}
gf_status gf_series_forecast_classification(const gf_series_history *history,const double *future_times,
                                             const double *future_values,size_t rows,size_t target_column,
                                             const gf_series_feature *features,size_t nf,size_t classes,
                                             gf_series_class_predictor predict,void *user,
                                             size_t *output,size_t output_count,double *predicted_codes,
                                             size_t code_count,gf_forecast_storage *storage) {
    gf_forecast_class_context context; gf_status status; size_t i;
    if (!classes || !predict || !output || !predicted_codes) return GF_INVALID_ARGUMENT;
    /* A class code must survive storage as a double without rounding. */
    if ((double)(classes-1)>9007199254740991.0) return GF_OVERFLOW;
    if (output_count!=rows) return GF_DIMENSION_MISMATCH;
    if (code_count<rows) return GF_BUFFER_TOO_SMALL;
    context.predict=predict; context.user=user; context.classes=classes;
    status=gf_series_forecast_regression(history,future_times,future_values,rows,target_column,
                                         features,nf,forecast_class_adapter,&context,
                                         predicted_codes,rows,storage);
    if (status!=GF_OK) return status;
    for (i=0;i<rows;++i) output[i]=(size_t)predicted_codes[i];
    return GF_OK;
}
