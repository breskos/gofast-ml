/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/calibration.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

static double sigmoid(double x) {
    if (x>=0) return 1/(1+exp(-x));
    { double e=exp(x); return e/(1+e); }
}
static double logit(double p) {
    p=fmin(fmax(p,1e-12),1-1e-12); return log(p/(1-p));
}
static double platt_loss(const double *scores,const unsigned char *targets,size_t n,
                          double a,double b,double hi,double lo) {
    size_t i; double loss=0;
    for (i=0;i<n;++i) {
        double p=fmin(fmax(sigmoid(a*logit(scores[i])+b),1e-15),1-1e-15);
        double t=targets[i]?hi:lo;
        loss-=t*log(p)+(1-t)*log(1-p);
    }
    return loss;
}
gf_status gf_platt_fit(const double *scores,const unsigned char *targets,size_t n,
                        double *slope,double *intercept) {
    size_t i,it,positive=0; double hi,lo,a=1,b=0,cur;
    if (!scores || !targets || !n || !slope || !intercept) return GF_INVALID_ARGUMENT;
    for (i=0;i<n;++i) {
        if (!isfinite(scores[i]) || targets[i]>1) return GF_INVALID_ARGUMENT;
        positive+=targets[i];
    }
    hi=((double)positive+1)/((double)positive+2);
    lo=1/((double)(n-positive)+2);
    cur=platt_loss(scores,targets,n,a,b,hi,lo);
    for (it=0;it<100;++it) {
        double ga=0,gb=0,haa=1e-12,hab=0,hbb=1e-12,det,da,db,step=1;
        for (i=0;i<n;++i) {
            double z=logit(scores[i]),p=sigmoid(a*z+b),t=targets[i]?hi:lo;
            double diff=p-t,w=fmax(p*(1-p),1e-12);
            ga+=diff*z; gb+=diff; haa+=w*z*z; hab+=w*z; hbb+=w;
        }
        det=haa*hbb-hab*hab; if (!(det>0) || !isfinite(det)) break;
        da=(hbb*ga-hab*gb)/det; db=(haa*gb-hab*ga)/det;
        for (i=0;i<30;++i) {
            double na=a-step*da,nb=b-step*db;
            double candidate=platt_loss(scores,targets,n,na,nb,hi,lo);
            if (candidate<=cur) { a=na; b=nb; cur=candidate; break; }
            step*=0.5;
        }
        if (fabs(step*da)+fabs(step*db)<1e-10) break;
    }
    if (!isfinite(a) || !isfinite(b)) return GF_OVERFLOW;
    *slope=a; *intercept=b; return GF_OK;
}
gf_status gf_platt_apply(double score,double slope,double intercept,double *probability) {
    double z;
    if (!probability || !isfinite(score) || !isfinite(slope) || !isfinite(intercept)) return GF_INVALID_ARGUMENT;
    z=slope*logit(score)+intercept;
    if (isnan(z)) return GF_OVERFLOW;
    *probability=sigmoid(z); return GF_OK;
}
static int greater(const gf_calibration_item *a,const gf_calibration_item *b) {
    return a->score>b->score || (a->score==b->score && a->index>b->index);
}
static void sift(gf_calibration_item *items,size_t root,size_t n) {
    for (;;) {
        size_t child; gf_calibration_item tmp;
        if (root>=n/2) return;
        child=2*root+1;
        if (child+1<n && greater(&items[child+1],&items[child])) ++child;
        if (!greater(&items[child],&items[root])) return;
        tmp=items[root]; items[root]=items[child]; items[child]=tmp; root=child;
    }
}
static void sort_items(gf_calibration_item *items,size_t n) {
    size_t i;
    for (i=n/2;i>0;--i) sift(items,i-1,n);
    for (i=n;i>1;--i) {
        gf_calibration_item tmp=items[0]; items[0]=items[i-1]; items[i-1]=tmp;
        sift(items,0,i-1);
    }
}
gf_status gf_isotonic_fit(const double *scores,const unsigned char *targets,size_t n,
                           double *x,double *y,size_t *nsteps,
                           gf_calibration_item *items,size_t *sizes) {
    size_t i,blocks=0; double lo,hi;
    if (!scores || !targets || !n || !x || !y || !nsteps || !items || !sizes) return GF_INVALID_ARGUMENT;
    if (n>SIZE_MAX/sizeof(*items) || n>SIZE_MAX/sizeof(*sizes) || n>SIZE_MAX/sizeof(*x)) return GF_OVERFLOW;
    for (i=0;i<n;++i) {
        if (!isfinite(scores[i]) || targets[i]>1) return GF_INVALID_ARGUMENT;
        items[i].score=scores[i]; items[i].positive=targets[i]; items[i].index=i;
    }
    sort_items(items,n);
    for (i=0;i<n;++i) {
        x[blocks]=items[i].score; y[blocks]=items[i].positive; sizes[blocks]=1; ++blocks;
        while (blocks>1 && y[blocks-2]/(double)sizes[blocks-2]>=y[blocks-1]/(double)sizes[blocks-1]) {
            x[blocks-2]+=x[blocks-1]; y[blocks-2]+=y[blocks-1]; sizes[blocks-2]+=sizes[blocks-1]; --blocks;
            if (!isfinite(x[blocks-1])) return GF_OVERFLOW;
        }
    }
    lo=1/((double)n+2); hi=((double)n+1)/((double)n+2);
    for (i=0;i<blocks;++i) { x[i]/=(double)sizes[i]; y[i]=fmin(fmax(y[i]/(double)sizes[i],lo),hi); }
    *nsteps=blocks; return GF_OK;
}
gf_status gf_isotonic_apply(const double *x,const double *y,size_t n,double score,double *probability) {
    size_t i,lo=0,hi=n;
    if (!x || !y || !n || !isfinite(score) || !probability) return GF_INVALID_ARGUMENT;
    for (i=0;i<n;++i) {
        if (!isfinite(x[i]) || !isfinite(y[i]) || y[i]<0 || y[i]>1 ||
            (i && (x[i]<x[i-1] || y[i]<y[i-1]))) return GF_INVALID_ARGUMENT;
    }
    while (lo<hi) { size_t mid=lo+(hi-lo)/2; if (x[mid]<score) lo=mid+1; else hi=mid; }
    if (!lo) *probability=y[0];
    else if (lo==n) *probability=y[n-1];
    else {
        double span=x[lo]-x[lo-1], ratio;
        if (isfinite(span)) ratio=(score-x[lo-1])/span;
        else ratio=(score*0.5-x[lo-1]*0.5)/(x[lo]*0.5-x[lo-1]*0.5);
        *probability=y[lo-1]+(y[lo]-y[lo-1])*ratio;
    }
    return GF_OK;
}
static gf_threshold_result threshold_stats(double value,size_t tp,size_t fp,size_t np,size_t nn) {
    gf_threshold_result r; double positives=(double)tp+(double)fp;
    r.value=value; r.precision=positives?(double)tp/positives:0;
    r.recall=(double)tp/(double)np; r.false_positive_rate=(double)fp/(double)nn;
    r.f1=(2*(double)tp+fp+(np-tp))?2*(double)tp/(2*(double)tp+fp+(np-tp)):0;
    r.balanced_accuracy=(r.recall+1-r.false_positive_rate)/2; return r;
}
gf_status gf_threshold_choose(const double *scores,const unsigned char *targets,size_t n,
                               const gf_threshold_goal *goal,gf_threshold_result *result,
                               gf_calibration_item *items) {
    size_t i,np=0,nn,tp=0,fp=0; int found; gf_threshold_result best;
    if (!scores || !targets || !goal || !result || !items || n<2 ||
        goal->objective<GF_THRESHOLD_F1 || goal->objective>GF_THRESHOLD_MIN_COST) return GF_INVALID_ARGUMENT;
    if (n>SIZE_MAX/sizeof(*items)) return GF_OVERFLOW;
    if ((goal->objective==GF_THRESHOLD_MIN_PRECISION || goal->objective==GF_THRESHOLD_MAX_FPR) &&
        (!isfinite(goal->value) || goal->value<0 || goal->value>1)) return GF_INVALID_ARGUMENT;
    if (goal->objective==GF_THRESHOLD_MIN_COST &&
        (!isfinite(goal->false_positive_cost) || !isfinite(goal->false_negative_cost) ||
         goal->false_positive_cost<0 || goal->false_negative_cost<0 ||
         (goal->false_positive_cost==0 && goal->false_negative_cost==0))) return GF_INVALID_ARGUMENT;
    for (i=0;i<n;++i) {
        if (!isfinite(scores[i]) || targets[i]>1) return GF_INVALID_ARGUMENT;
        items[i].score=scores[i]; items[i].positive=targets[i]; items[i].index=i; np+=targets[i];
    }
    nn=n-np; if (!np || !nn) return GF_INVALID_ARGUMENT;
    sort_items(items,n); best=threshold_stats(INFINITY,0,0,np,nn);
    found=goal->objective!=GF_THRESHOLD_MIN_PRECISION;
    i=n;
    while (i) {
        double score=items[i-1].score; gf_threshold_result candidate; int better=0;
        do { --i; if (items[i].positive) ++tp; else ++fp; } while (i && items[i-1].score==score);
        candidate=threshold_stats(score,tp,fp,np,nn);
        switch (goal->objective) {
        case GF_THRESHOLD_F1: better=candidate.f1>best.f1; break;
        case GF_THRESHOLD_BALANCED_ACCURACY: better=candidate.balanced_accuracy>best.balanced_accuracy; break;
        case GF_THRESHOLD_MIN_PRECISION:
            better=candidate.precision>=goal->value && (!found || candidate.recall>best.recall); break;
        case GF_THRESHOLD_MAX_FPR:
            better=candidate.false_positive_rate<=goal->value && (!found || candidate.recall>best.recall); break;
        case GF_THRESHOLD_MIN_COST: {
            double cost=goal->false_positive_cost*(double)fp+goal->false_negative_cost*(double)(np-tp);
            double bestcost=goal->false_positive_cost*best.false_positive_rate*(double)nn+
                goal->false_negative_cost*(1-best.recall)*(double)np;
            if (!isfinite(cost) || !isfinite(bestcost)) return GF_OVERFLOW;
            better=cost<bestcost; break;
        }
        }
        if (better) { best=candidate; found=1; }
    }
    if (!found) return GF_INVALID_ARGUMENT;
    *result=best; return GF_OK;
}

static gf_status calibration_data(const double *scores,const size_t *targets,size_t rows,size_t classes) {
    size_t i;
    if (!scores || !targets || !rows || classes<2) return GF_INVALID_ARGUMENT;
    if (rows>SIZE_MAX/classes || rows*classes>SIZE_MAX/sizeof(*scores) || rows>SIZE_MAX/sizeof(*targets)) return GF_OVERFLOW;
    for (i=0;i<rows;++i) if (targets[i]>=classes) return GF_INVALID_ARGUMENT;
    for (i=0;i<rows*classes;++i) if (!isfinite(scores[i])) return GF_INVALID_ARGUMENT;
    return GF_OK;
}
gf_status gf_calibration_fit_platt(gf_calibration *model,const double *scores,const size_t *targets,
                                    size_t rows,size_t classes,double *slope,double *intercept,size_t capacity,
                                    double *score_scratch,unsigned char *target_scratch,size_t scratch_rows) {
    size_t c,i,ncal; gf_calibration result; gf_status status;
    if (!model || !slope || !intercept || !score_scratch || !target_scratch) return GF_INVALID_ARGUMENT;
    status=calibration_data(scores,targets,rows,classes); if (status!=GF_OK) return status;
    ncal=classes==2?1:classes;
    if (capacity<ncal || scratch_rows<rows) return GF_BUFFER_TOO_SMALL;
    for (c=0;c<ncal;++c) {
        size_t selected=classes==2?1:c;
        for (i=0;i<rows;++i) { score_scratch[i]=scores[i*classes+selected]; target_scratch[i]=(unsigned char)(targets[i]==selected); }
        status=gf_platt_fit(score_scratch,target_scratch,rows,&slope[c],&intercept[c]); if (status!=GF_OK) return status;
    }
    memset(&result,0,sizeof result); result.kind=GF_CALIBRATION_PLATT; result.classes=classes;
    result.slope=slope; result.intercept=intercept; *model=result; return GF_OK;
}
gf_status gf_calibration_fit_isotonic(gf_calibration *model,const double *scores,const size_t *targets,
                                       size_t rows,size_t classes,size_t *offsets,size_t offset_capacity,
                                       double *x,double *y,size_t step_capacity,double *score_scratch,
                                       unsigned char *target_scratch,gf_calibration_item *items,
                                       size_t *block_sizes,size_t scratch_rows) {
    size_t c,i,ncal,used=0; gf_calibration result; gf_status status;
    if (!model || !offsets || !x || !y || !score_scratch || !target_scratch || !items || !block_sizes)
        return GF_INVALID_ARGUMENT;
    status=calibration_data(scores,targets,rows,classes); if (status!=GF_OK) return status;
    ncal=classes==2?1:classes;
    if (ncal==SIZE_MAX || ncal+1>SIZE_MAX/sizeof(*offsets) || ncal>SIZE_MAX/rows ||
        ncal*rows>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    if (offset_capacity<ncal+1 || step_capacity<ncal*rows || scratch_rows<rows) return GF_BUFFER_TOO_SMALL;
    offsets[0]=0;
    for (c=0;c<ncal;++c) {
        size_t selected=classes==2?1:c,nsteps;
        for (i=0;i<rows;++i) { score_scratch[i]=scores[i*classes+selected]; target_scratch[i]=(unsigned char)(targets[i]==selected); }
        status=gf_isotonic_fit(score_scratch,target_scratch,rows,x+used,y+used,&nsteps,items,block_sizes);
        if (status!=GF_OK) return status;
        used+=nsteps; offsets[c+1]=used;
    }
    memset(&result,0,sizeof result); result.kind=GF_CALIBRATION_ISOTONIC; result.classes=classes;
    result.offsets=offsets; result.x=x; result.y=y; result.step_count=used; *model=result; return GF_OK;
}
gf_status gf_calibration_apply(const gf_calibration *model,const double *scores,size_t count,double *output,size_t no,
                                int keep_label,size_t original,size_t *selected_class) {
    size_t i,ncal,best=0; double sum=0; gf_status status;
    if (!model || model->classes<2 || !scores || !output || !selected_class ||
        (keep_label!=0 && keep_label!=1) || (keep_label && original>=model->classes)) return GF_INVALID_ARGUMENT;
    if (count!=model->classes || no!=model->classes) return GF_DIMENSION_MISMATCH;
    if (count>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    for (i=0;i<count;++i) if (!isfinite(scores[i])) return GF_INVALID_ARGUMENT;
    ncal=count==2?1:count;
    if (model->kind==GF_CALIBRATION_PLATT) {
        if (!model->slope || !model->intercept) return GF_INVALID_ARGUMENT;
    } else if (model->kind==GF_CALIBRATION_ISOTONIC) {
        if (ncal==SIZE_MAX || ncal+1>SIZE_MAX/sizeof(*model->offsets)) return GF_OVERFLOW;
        if (!model->offsets || !model->x || !model->y || model->offsets[0]!=0 || model->offsets[ncal]!=model->step_count)
            return GF_INVALID_ARGUMENT;
        for (i=0;i<ncal;++i) if (model->offsets[i]>=model->offsets[i+1] || model->offsets[i+1]>model->step_count)
            return GF_INVALID_ARGUMENT;
    } else return GF_INVALID_ARGUMENT;
    for (i=0;i<ncal;++i) {
        size_t target=count==2?1:i;
        if (model->kind==GF_CALIBRATION_PLATT)
            status=gf_platt_apply(scores[target],model->slope[i],model->intercept[i],&output[target]);
        else status=gf_isotonic_apply(model->x+model->offsets[i],model->y+model->offsets[i],
                                       model->offsets[i+1]-model->offsets[i],scores[target],&output[target]);
        if (status!=GF_OK) return status;
    }
    if (count==2) output[0]=1-output[1];
    else {
        for (i=0;i<count;++i) sum+=output[i];
        if (!isfinite(sum)) return GF_OVERFLOW;
        for (i=0;i<count;++i) output[i]=sum>0?output[i]/sum:1/(double)count;
    }
    for (i=1;i<count;++i) if (output[i]>output[best]) best=i;
    *selected_class=keep_label?original:best; return GF_OK;
}
