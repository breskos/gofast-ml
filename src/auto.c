/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/auto.h"
#include <math.h>
#include <string.h>
static int better(double a,double b,int maximize) {
    if (isnan(a)) return 0;
    if (isnan(b)) return 1;
    return maximize?a>b:a<b;
}
static double gap(double score,double best,int maximize) {
    double d=maximize?best-score:score-best;
    return d<=0?0:d/fmax(fabs(best),1e-12);
}
static int simpler(const gf_auto_candidate *a,const gf_auto_candidate *b) {
    return a->rank<b->rank;
}
static int smaller(const gf_auto_candidate *a,const gf_auto_candidate *b) {
    return a->model_bytes!=b->model_bytes?a->model_bytes<b->model_bytes:simpler(a,b);
}
gf_status gf_auto_choose(const gf_auto_candidate *c,size_t count,const gf_auto_choice_config *cfg,
                           gf_auto_candidate_report *reports,size_t report_count,gf_auto_choice *out) {
    size_t i,j,rows=0,best=SIZE_MAX,winner=SIZE_MAX; double tolerance,fastest=0;
    if (!c || !count || !cfg || !reports || !out || cfg->goal<GF_AUTO_BALANCED || cfg->goal>GF_AUTO_SIZE ||
        (cfg->maximize!=0 && cfg->maximize!=1) || !isfinite(cfg->tolerance) || cfg->tolerance<0 ||
        !isfinite(cfg->max_latency_seconds) || cfg->max_latency_seconds<0 ||
        !isfinite(cfg->max_training_seconds) || cfg->max_training_seconds<0) return GF_INVALID_ARGUMENT;
    if (count>SIZE_MAX/sizeof(*c) || count>SIZE_MAX/sizeof(*reports)) return GF_OVERFLOW;
    if (report_count<count) return GF_BUFFER_TOO_SMALL;
    tolerance=cfg->tolerance?cfg->tolerance:.01;
    for (i=0;i<count;++i) {
        if (c[i].available!=0 && c[i].available!=1) return GF_INVALID_ARGUMENT;
        if (!c[i].available) continue;
        if ((!isfinite(c[i].mean) && !isnan(c[i].mean)) || !isfinite(c[i].standard_deviation) ||
            c[i].standard_deviation<0 || !isfinite(c[i].latency_seconds) || c[i].latency_seconds<0 ||
            !isfinite(c[i].training_seconds) || c[i].training_seconds<0) return GF_INVALID_ARGUMENT;
        if (c[i].rows>rows) rows=c[i].rows;
    }
    for (i=0;i<count;++i) {
        reports[i].status=GF_AUTO_NOT_COMPARED; reports[i].pareto=0;
        if (!c[i].available || c[i].rows!=rows) continue;
        if (cfg->max_model_bytes && c[i].model_bytes>cfg->max_model_bytes) reports[i].status=GF_AUTO_TOO_LARGE;
        else if (cfg->max_latency_seconds && c[i].latency_seconds>cfg->max_latency_seconds) reports[i].status=GF_AUTO_TOO_SLOW;
        else if (cfg->max_training_seconds && c[i].training_seconds>cfg->max_training_seconds) reports[i].status=GF_AUTO_TRAIN_TOO_SLOW;
        else if (isnan(c[i].mean)) reports[i].status=GF_AUTO_INVALID_SCORE;
        else {
            reports[i].status=GF_AUTO_ELIGIBLE;
            if (best==SIZE_MAX || better(c[i].mean,c[best].mean,cfg->maximize) ||
                (c[i].mean==c[best].mean && simpler(c+i,c+best))) best=i;
        }
        reports[i].pareto=1;
        for (j=0;j<count;++j) if (i!=j && c[j].available && c[j].rows==rows) {
            int not_worse=!better(c[i].mean,c[j].mean,cfg->maximize) &&
                          c[j].model_bytes<=c[i].model_bytes && c[j].latency_seconds<=c[i].latency_seconds;
            int strict=better(c[j].mean,c[i].mean,cfg->maximize) || c[j].model_bytes<c[i].model_bytes ||
                       c[j].latency_seconds<c[i].latency_seconds;
            if (not_worse && strict) { reports[i].pareto=0; break; }
        }
    }
    if (best!=SIZE_MAX) {
        winner=best;
        if (cfg->goal==GF_AUTO_BALANCED) {
            double band=c[best].standard_deviation/fmax(fabs(c[best].mean),1e-12);
            for (i=0;i<count;++i) if (reports[i].status==GF_AUTO_ELIGIBLE && gap(c[i].mean,c[best].mean,cfg->maximize)<=band &&
                simpler(c+i,c+winner)) winner=i;
        } else if (cfg->goal==GF_AUTO_SIZE) {
            for (i=0;i<count;++i) if (reports[i].status==GF_AUTO_ELIGIBLE && gap(c[i].mean,c[best].mean,cfg->maximize)<=tolerance &&
                smaller(c+i,c+winner)) winner=i;
        } else if (cfg->goal==GF_AUTO_SPEED) {
            fastest=c[best].latency_seconds;
            for (i=0;i<count;++i) if (reports[i].status==GF_AUTO_ELIGIBLE && gap(c[i].mean,c[best].mean,cfg->maximize)<=tolerance &&
                c[i].latency_seconds<fastest) fastest=c[i].latency_seconds;
            winner=SIZE_MAX;
            for (i=0;i<count;++i) if (reports[i].status==GF_AUTO_ELIGIBLE && gap(c[i].mean,c[best].mean,cfg->maximize)<=tolerance &&
                c[i].latency_seconds<=1.5*fastest && (winner==SIZE_MAX || smaller(c+i,c+winner))) winner=i;
        }
        reports[winner].status=GF_AUTO_CHOSEN;
    }
    out->best=best; out->winner=winner; out->compared_rows=rows; return GF_OK;
}

gf_status gf_auto_prune(const gf_auto_candidate *c,size_t count,const size_t *finished,size_t n,
                          int maximize,double tolerance,size_t *output,size_t output_capacity,
                          size_t *scratch,size_t scratch_capacity,size_t *output_count) {
    size_t i,j,kept=0,top; double denominator; const gf_auto_candidate *best;
    if (!c || !count || !finished || !n || !output || !scratch || !output_count ||
        (maximize!=0 && maximize!=1) || !isfinite(tolerance) || tolerance<0) return GF_INVALID_ARGUMENT;
    if (n>SIZE_MAX/sizeof(size_t)) return GF_OVERFLOW;
    if (output_capacity<n || scratch_capacity<n) return GF_BUFFER_TOO_SMALL;
    for (i=0;i<n;++i) {
        if (finished[i]>=count) return GF_DIMENSION_MISMATCH;
        if ((!isfinite(c[finished[i]].mean) && !isnan(c[finished[i]].mean)) ||
            !isfinite(c[finished[i]].standard_deviation) || c[finished[i]].standard_deviation<0) return GF_INVALID_ARGUMENT;
        scratch[i]=finished[i];
    }
    for (i=1;i<n;++i) {
        size_t item=scratch[i]; j=i;
        while (j && better(c[item].mean,c[scratch[j-1]].mean,maximize)) { scratch[j]=scratch[j-1]; --j; }
        scratch[j]=item;
    }
    best=c+scratch[0]; denominator=fmax(fabs(best->mean),1e-12); top=n/3+(n%3!=0);
    for (i=0;i<n;++i) {
        const gf_auto_candidate *candidate=c+scratch[i];
        double band=2*tolerance+(best->standard_deviation+candidate->standard_deviation)/denominator;
        if (i<top || (!isnan(candidate->mean) && !isnan(best->mean) && gap(candidate->mean,best->mean,maximize)<=band))
            output[kept++]=scratch[i];
    }
    for (i=1;i<kept;++i) {
        size_t item=output[i]; j=i;
        while (j && output[j-1]>item) { output[j]=output[j-1]; --j; }
        output[j]=item;
    }
    *output_count=kept; return GF_OK;
}

gf_status gf_auto_profile_classification(const size_t *targets,size_t rows,size_t classes,size_t *counts,
                                          size_t capacity,gf_auto_class_profile *out) {
    size_t i,rarest; gf_auto_class_profile result;
    if (!targets || !rows || classes<2 || !counts || !out) return GF_INVALID_ARGUMENT;
    if (classes>SIZE_MAX/sizeof(*counts) || rows>SIZE_MAX/sizeof(*targets)) return GF_OVERFLOW;
    if (capacity<classes) return GF_BUFFER_TOO_SMALL;
    for (i=0;i<classes;++i) counts[i]=0;
    for (i=0;i<rows;++i) {
        if (targets[i]>=classes) return GF_DIMENSION_MISMATCH;
        ++counts[targets[i]];
    }
    rarest=counts[0];
    for (i=1;i<classes;++i) if (counts[i]<rarest) rarest=counts[i];
    if (!rarest) return GF_INVALID_ARGUMENT;
    result.classes=classes; result.rarest_count=rarest; result.balance=(double)rarest/(double)rows*(double)classes;
    result.imbalanced=result.balance<.5;
    result.suggested_metric=result.imbalanced?GF_AUTO_METRIC_BALANCED_ACCURACY:GF_AUTO_METRIC_ACCURACY;
    *out=result; return GF_OK;
}
static void sort_sift(double *a,size_t root,size_t n) {
    while (root<n/2) {
        size_t child=root*2+1; double tmp;
        if (child+1<n && a[child]<a[child+1]) ++child;
        if (a[root]>=a[child]) break;
        tmp=a[root]; a[root]=a[child]; a[child]=tmp; root=child;
    }
}
static void sort_values(double *a,size_t n) {
    size_t i;
    for (i=n/2;i>0;--i) sort_sift(a,i-1,n);
    for (i=n;i>1;--i) { double t=a[0]; a[0]=a[i-1]; a[i-1]=t; sort_sift(a,0,i-1); }
}
static double median(const double *a,size_t n) {
    return n%2?a[n/2]:a[n/2-1]/2+a[n/2]/2;
}
gf_status gf_auto_profile_regression(const double *targets,size_t rows,double *scratch,size_t cap,
                                      gf_auto_regression_profile *out) {
    size_t i,far=0; double mean=0,m2=0,center,robust,sd; gf_auto_regression_profile result;
    if (!targets || !rows || !scratch || !out) return GF_INVALID_ARGUMENT;
    if (rows>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    if (cap<rows) return GF_BUFFER_TOO_SMALL;
    for (i=0;i<rows;++i) {
        double delta;
        if (!isfinite(targets[i])) return GF_INVALID_ARGUMENT;
        delta=targets[i]-mean; mean+=delta/(double)(i+1); m2+=delta*(targets[i]-mean);
        if (!isfinite(mean) || !isfinite(m2)) return GF_OVERFLOW;
        scratch[i]=targets[i];
    }
    sort_values(scratch,rows); center=median(scratch,rows);
    for (i=0;i<rows;++i) { scratch[i]=fabs(targets[i]-center); if (!isfinite(scratch[i])) return GF_OVERFLOW; }
    sort_values(scratch,rows); robust=1.4826*median(scratch,rows); sd=sqrt(fmax(0,m2/(double)rows));
    if (!isfinite(robust) || !isfinite(sd)) return GF_OVERFLOW;
    result.mean=mean; result.standard_deviation=sd; result.median=center; result.robust_standard_deviation=robust;
    result.outlier_share=0; result.huber_delta_scaled=0; result.has_outliers=0; result.suggested_metric=GF_AUTO_METRIC_RMSE;
    if (robust>0 && sd>0) {
        for (i=0;i<rows;++i) if (scratch[i]>4.5*robust) ++far;
        result.outlier_share=(double)far/(double)rows;
        result.huber_delta_scaled=1.345*robust/sd;
        if (!isfinite(result.huber_delta_scaled)) return GF_OVERFLOW;
        result.has_outliers=result.outlier_share>=.01;
    }
    *out=result; return GF_OK;
}

gf_status gf_auto_halving(gf_auto_candidate *c,size_t count,const size_t *rung_rows,size_t rung_count,
                            const gf_auto_choice_config *config,const gf_auto_search_hooks *hooks,
                            size_t *active,size_t *finished,size_t *order,size_t *kept,size_t workspace_count,
                            gf_auto_rung *rungs,size_t rung_capacity,gf_auto_candidate_report *reports,size_t report_count,
                            gf_auto_search_report *out) {
    size_t i,r,nactive=0,done_rungs=0,evaluations=0; int stopped=0; gf_auto_search_report result; gf_status status;
    if (!c || !count || !rung_rows || !rung_count || !config || !hooks || !hooks->evaluate || !active || !finished ||
        !order || !kept || !rungs || !reports || !out || config->goal<GF_AUTO_BALANCED || config->goal>GF_AUTO_SIZE ||
        (config->maximize!=0 && config->maximize!=1) || !isfinite(config->tolerance) || config->tolerance<0 ||
        !isfinite(config->max_latency_seconds) || config->max_latency_seconds<0 ||
        !isfinite(config->max_training_seconds) || config->max_training_seconds<0) return GF_INVALID_ARGUMENT;
    if (count>SIZE_MAX/sizeof(size_t) || rung_count>SIZE_MAX/sizeof(*rungs)) return GF_OVERFLOW;
    if (workspace_count<count || report_count<count || rung_capacity<rung_count) return GF_BUFFER_TOO_SMALL;
    for (r=0;r<rung_count;++r) if (!rung_rows[r] || (r && rung_rows[r]<=rung_rows[r-1])) return GF_INVALID_ARGUMENT;
    for (i=0;i<count;++i) {
        if (c[i].available!=0 && c[i].available!=1) return GF_INVALID_ARGUMENT;
        if (c[i].available) active[nactive++]=i;
    }
    if (!nactive) return GF_INVALID_ARGUMENT;
    for (i=0;i<count;++i) c[i].available=0;
    for (r=0;r<rung_count && nactive;++r) {
        size_t nfinished=0;
        rungs[r].rows=rung_rows[r]; rungs[r].started=nactive; rungs[r].finished=0;
        for (i=0;i<nactive;++i) {
            size_t index=active[i],rank=c[index].rank; gf_auto_candidate measured;
            if (hooks->should_stop && hooks->should_stop(hooks->user)) { stopped=1; break; }
            memset(&measured,0,sizeof measured); measured.rank=rank; measured.rows=rung_rows[r];
            status=hooks->evaluate(index,rung_rows[r],hooks->user,&measured);
            if (status==GF_CANCELLED) { stopped=1; break; }
            if (status!=GF_OK) return status;
            if ((!isfinite(measured.mean) && !isnan(measured.mean)) || !isfinite(measured.standard_deviation) ||
                measured.standard_deviation<0 || !isfinite(measured.latency_seconds) || measured.latency_seconds<0 ||
                !isfinite(measured.training_seconds) || measured.training_seconds<0) return GF_INVALID_ARGUMENT;
            measured.rank=rank; measured.rows=rung_rows[r]; measured.available=1; c[index]=measured;
            finished[nfinished++]=index; ++evaluations; ++rungs[r].finished;
        }
        ++done_rungs;
        if (stopped || r+1==rung_count || !nfinished) break;
        status=gf_auto_prune(c,count,finished,nfinished,config->maximize,config->tolerance?config->tolerance:.01,
                              kept,workspace_count,order,workspace_count,&nactive);
        if (status!=GF_OK) return status;
        for (i=0;i<nfinished;++i) {
            size_t lo=0,hi=nactive;
            while (lo<hi) { size_t mid=lo+(hi-lo)/2; if (kept[mid]<finished[i]) lo=mid+1; else hi=mid; }
            if (lo==nactive || kept[lo]!=finished[i]) c[finished[i]].available=0;
        }
        for (i=0;i<nactive;++i) active[i]=kept[i];
    }
    status=gf_auto_choose(c,count,config,reports,report_count,&result.choice); if (status!=GF_OK) return status;
    result.rung_count=done_rungs; result.evaluations=evaluations; result.stopped=stopped; *out=result; return GF_OK;
}
