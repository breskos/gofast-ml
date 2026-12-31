/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/evaluation.h"
#include <math.h>
#include <string.h>

static double ratio(uint64_t a, uint64_t b) {
    return b ? (double)a / (double)b : 0.0;
}

gf_status gf_confusion_init(gf_confusion *m, size_t classes, uint64_t *storage, size_t n) {
    size_t cells;
    if (!m || !storage || !classes) return GF_INVALID_ARGUMENT;
    if (classes > SIZE_MAX / classes) return GF_OVERFLOW;
    cells = classes * classes;
    if (cells > SIZE_MAX / sizeof(*storage)) return GF_OVERFLOW;
    if (n < cells) return GF_BUFFER_TOO_SMALL;
    memset(storage, 0, cells * sizeof(*storage));
    m->cells = storage; m->classes = classes; m->count = 0;
    return GF_OK;
}

gf_status gf_confusion_add(gf_confusion *m, size_t actual, size_t predicted) {
    if (!m || !m->cells || !m->classes) return GF_INVALID_ARGUMENT;
    if (actual >= m->classes || predicted >= m->classes) return GF_DIMENSION_MISMATCH;
    if (m->count == UINT64_MAX) return GF_OVERFLOW;
    ++m->cells[actual*m->classes + predicted]; ++m->count;
    return GF_OK;
}

gf_status gf_confusion_class(const gf_confusion *m, size_t c, gf_class_metrics *out) {
    size_t i; uint64_t actual = 0, predicted = 0; gf_class_metrics r;
    if (!m || !m->cells || !m->classes || !out) return GF_INVALID_ARGUMENT;
    if (c >= m->classes) return GF_DIMENSION_MISMATCH;
    for (i = 0; i < m->classes; ++i) {
        actual += m->cells[c*m->classes+i];
        predicted += m->cells[i*m->classes+c];
    }
    r.tp = m->cells[c*m->classes+c]; r.fn = actual-r.tp;
    r.fp = predicted-r.tp; r.tn = m->count-actual-r.fp;
    r.accuracy = ratio(r.tp+r.tn,m->count);
    r.recall = ratio(r.tp,actual); r.specificity = ratio(r.tn,m->count-actual);
    r.precision = ratio(r.tp,predicted);
    /* Avoid overflowing 2*TP, as the total can be UINT64_MAX. */
    r.f1 = r.precision + r.recall ? 2*r.precision*r.recall/(r.precision+r.recall) : 0;
    r.balanced_accuracy = (r.recall+r.specificity)/2;
    r.fallout=ratio(r.fp,m->count-actual);
    r.false_discovery_rate=ratio(r.fp,predicted);
    r.negative_predictive_value=ratio(r.tn,m->count-predicted);
    r.informedness=r.recall+r.specificity-1;
    r.markedness=r.precision+r.negative_predictive_value-1;
    *out = r; return GF_OK;
}
gf_status gf_confusion_summary(const gf_confusion *m, gf_class_summary *out) {
    size_t i; uint64_t correct=0; gf_class_summary s={0,0,0,0,0,0};
    if (!m || !m->cells || !m->classes || !out) return GF_INVALID_ARGUMENT;
    for (i=0;i<m->classes;++i) {
        gf_class_metrics c; gf_status status=gf_confusion_class(m,i,&c);
        if (status!=GF_OK) return status;
        correct+=c.tp; s.macro_one_vs_rest_accuracy+=c.accuracy; s.macro_precision+=c.precision;
        s.macro_recall+=c.recall; s.macro_f1+=c.f1; s.macro_balanced_accuracy+=c.balanced_accuracy;
    }
    s.accuracy=ratio(correct,m->count); s.macro_one_vs_rest_accuracy/=(double)m->classes;
    s.macro_precision/=(double)m->classes; s.macro_recall/=(double)m->classes;
    s.macro_f1/=(double)m->classes; s.macro_balanced_accuracy/=(double)m->classes;
    *out=s; return GF_OK;
}

gf_status gf_regression_add(gf_regression_metrics *m, double actual, double predicted) {
    gf_regression_metrics next; double error, delta;
    if (!m || !isfinite(actual) || !isfinite(predicted)) return GF_INVALID_ARGUMENT;
    if (m->count == UINT64_MAX) return GF_OVERFLOW;
    next = *m; ++next.count; error = predicted-actual;
    delta = actual-next.mean_actual; next.mean_actual += delta/(double)next.count;
    next.m2_actual += delta*(actual-next.mean_actual);
    next.sum_abs_error += fabs(error); next.sum_sq_error += error*error;
    if (!isfinite(next.mean_actual) || !isfinite(next.m2_actual) ||
        !isfinite(next.sum_abs_error) || !isfinite(next.sum_sq_error)) return GF_OVERFLOW;
    *m = next; return GF_OK;
}
double gf_regression_mae(const gf_regression_metrics *m) {
    return m && m->count ? m->sum_abs_error/(double)m->count : 0;
}
double gf_regression_rmse(const gf_regression_metrics *m) {
    return m && m->count ? sqrt(m->sum_sq_error/(double)m->count) : 0;
}
double gf_regression_r2(const gf_regression_metrics *m) {
    return m && m->count && m->m2_actual > 0 ? 1-m->sum_sq_error/m->m2_actual : 0;
}

static void sift(gf_score_item *a, size_t root, size_t n) {
    while (root < n/2) {
        size_t child=root*2+1; gf_score_item tmp;
        if (child+1<n && a[child].score<a[child+1].score) ++child;
        if (a[root].score>=a[child].score) break;
        tmp=a[root]; a[root]=a[child]; a[child]=tmp; root=child;
    }
}
static void sort_scores(gf_score_item *a, size_t n) {
    size_t i;
    for (i=n/2;i>0;--i) sift(a,i-1,n);
    for (i=n;i>1;--i) {
        gf_score_item tmp=a[0]; a[0]=a[i-1]; a[i-1]=tmp; sift(a,0,i-1);
    }
}
gf_status gf_score_evaluate(const double *scores, size_t score_count,
                            const size_t *actual, size_t rows, size_t classes,
                            size_t class_index, gf_score_item *scratch, size_t scratch_count,
                            gf_score_metrics *metrics) {
    size_t i,j,pos=0; double logloss=0,brier=0,rank_sum=0; gf_score_metrics result={0,0,0};
    if (!metrics || !classes || class_index>=classes || (rows && (!scores || !actual || !scratch))) return GF_INVALID_ARGUMENT;
    if (rows>SIZE_MAX/classes || rows>SIZE_MAX/sizeof(*scratch)) return GF_OVERFLOW;
    if (score_count!=rows*classes) return GF_DIMENSION_MISMATCH;
    if (scratch_count<rows) return GF_BUFFER_TOO_SMALL;
    if (!rows) { *metrics=result; return GF_OK; }
    for (i=0;i<rows;++i) {
        double sum=0,ptrue=0,selected=0;
        if (actual[i]>=classes) return GF_DIMENSION_MISMATCH;
        for (j=0;j<classes;++j) {
            double s=scores[i*classes+j];
            if (!isfinite(s)) return GF_INVALID_ARGUMENT;
            if (s>0) sum+=s;
        }
        if (!isfinite(sum)) return GF_OVERFLOW;
        for (j=0;j<classes;++j) {
            double s=scores[i*classes+j],p=sum ? fmax(s,0)/sum : 1/(double)classes;
            double diff=p-(j==actual[i] ? 1.0 : 0.0);
            brier+=diff*diff;
            if (j==actual[i]) ptrue=p;
            if (j==class_index) selected=p;
        }
        logloss-=log(fmax(ptrue,1e-15));
        scratch[i].score=selected; scratch[i].positive=actual[i]==class_index;
        if (scratch[i].positive) ++pos;
    }
    if (!isfinite(brier) || !isfinite(logloss)) return GF_OVERFLOW;
    result.log_loss=logloss/(double)rows; result.brier=brier/(double)rows;
    if (pos && pos<rows) {
        sort_scores(scratch,rows);
        for (i=0;i<rows;) {
            size_t end=i+1; double rank;
            while (end<rows && scratch[end].score==scratch[i].score) ++end;
            rank=((double)i+(double)end+1)/2;
            for (j=i;j<end;++j) if (scratch[j].positive) rank_sum+=rank;
            i=end;
        }
        result.auc=(rank_sum-(double)pos*((double)pos+1)/2)/((double)pos*(double)(rows-pos));
    }
    *metrics=result; return GF_OK;
}

gf_status gf_prequential_init(gf_prequential *p, double *errors, size_t window,
                              size_t classes, uint64_t *cells, size_t cell_count) {
    gf_prequential n; gf_status status;
    if (!p || !errors || !window) return GF_INVALID_ARGUMENT;
    if (window>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    memset(&n,0,sizeof n); n.errors=errors; n.window=window;
    if (classes) {
        status=gf_confusion_init(&n.classification,classes,cells,cell_count);
        if (status!=GF_OK) return status;
    }
    *p=n; return GF_OK;
}
static gf_status prequential_push(gf_prequential *p, double error) {
    double sum=p->sum,sq=p->sum_sq; size_t index;
    if (p->length<p->window) index=p->length;
    else { double old=p->errors[p->next]; index=p->next; sum-=old; sq-=old*old; }
    sum+=error; sq+=error*error;
    if (!isfinite(sum) || !isfinite(sq)) return GF_OVERFLOW;
    p->errors[index]=error; p->sum=sum; p->sum_sq=sq;
    if (p->length<p->window) ++p->length;
    else p->next=(p->next+1)%p->window;
    if (!p->next && p->length==p->window) {
        size_t i; p->sum=0; p->sum_sq=0;
        for (i=0;i<p->length;++i) { p->sum+=p->errors[i]; p->sum_sq+=p->errors[i]*p->errors[i]; }
    }
    return GF_OK;
}
gf_status gf_prequential_add_class(gf_prequential *p, size_t actual, size_t predicted, double *error) {
    double e; gf_status status;
    if (!p || !p->errors || !p->window || !p->classification.cells || !error) return GF_INVALID_ARGUMENT;
    if (actual>=p->classification.classes || predicted>=p->classification.classes) return GF_DIMENSION_MISMATCH;
    if (p->classification.count==UINT64_MAX) return GF_OVERFLOW;
    e=actual==predicted ? 0 : 1;
    status=prequential_push(p,e); if (status!=GF_OK) return status;
    ++p->classification.cells[actual*p->classification.classes+predicted];
    ++p->classification.count; *error=e; return GF_OK;
}
gf_status gf_prequential_add_regression(gf_prequential *p, double actual, double predicted, double *error) {
    gf_regression_metrics next; double e; gf_status status;
    if (!p || !p->errors || !p->window || p->classification.cells || !error) return GF_INVALID_ARGUMENT;
    next=p->regression; status=gf_regression_add(&next,actual,predicted); if (status!=GF_OK) return status;
    e=fabs(predicted-actual); status=prequential_push(p,e); if (status!=GF_OK) return status;
    p->regression=next; *error=e; return GF_OK;
}
double gf_prequential_accuracy(const gf_prequential *p) {
    return p && p->length ? 1-p->sum/(double)p->length : 0;
}
double gf_prequential_mae(const gf_prequential *p) {
    return p && p->length ? p->sum/(double)p->length : 0;
}
double gf_prequential_rmse(const gf_prequential *p) {
    return p && p->length ? sqrt(fmax(p->sum_sq,0)/(double)p->length) : 0;
}

gf_status gf_reliability_evaluate(const double *scores,size_t score_count,const size_t *actual,
                                   size_t rows,size_t classes,size_t class_index,size_t bins,
                                   gf_reliability_bin *out,size_t capacity,size_t *written,double *error) {
    size_t i,j,n=0; double e=0;
    if (!classes || class_index>=classes || !bins || !out || !written || !error ||
        (rows && (!scores || !actual))) return GF_INVALID_ARGUMENT;
    if (rows>SIZE_MAX/classes || bins>SIZE_MAX/sizeof(*out)) return GF_OVERFLOW;
    if (score_count!=rows*classes) return GF_DIMENSION_MISMATCH;
    if (capacity<bins) return GF_BUFFER_TOO_SMALL;
    memset(out,0,bins*sizeof(*out));
    for (i=0;i<rows;++i) {
        double sum=0,p; size_t b;
        if (actual[i]>=classes) return GF_DIMENSION_MISMATCH;
        for (j=0;j<classes;++j) {
            double x=scores[i*classes+j];
            if (!isfinite(x)) return GF_INVALID_ARGUMENT;
            if (x>0) sum+=x;
        }
        if (!isfinite(sum)) return GF_OVERFLOW;
        p=sum?fmax(scores[i*classes+class_index],0)/sum:1.0/(double)classes;
        b=p>=1?bins-1:(size_t)(p*(double)bins);
        if (b>=bins) b=bins-1;
        ++out[b].count; out[b].predicted+=p;
        if (actual[i]==class_index) out[b].observed+=1;
    }
    for (i=0;i<bins;++i) if (out[i].count) {
        gf_reliability_bin entry=out[i];
        entry.low=(double)i/(double)bins; entry.high=(double)(i+1)/(double)bins;
        entry.predicted/=(double)entry.count; entry.observed/=(double)entry.count;
        e+=(double)entry.count*fabs(entry.predicted-entry.observed); out[n++]=entry;
    }
    *written=n; *error=rows?e/(double)rows:0; return GF_OK;
}
