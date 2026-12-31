/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/event.h"
#include "gofast/evaluation.h"
#include <math.h>
#include <string.h>
static gf_status sizes(size_t cap,size_t inputs,size_t outputs,size_t *stride,size_t *total) {
    if (!cap || !inputs || !outputs) return GF_INVALID_ARGUMENT;
    if (inputs>SIZE_MAX-outputs) return GF_OVERFLOW;
    *stride=inputs+outputs;
    if (cap>SIZE_MAX/ *stride || cap* *stride>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    *total=cap* *stride; return GF_OK;
}
static int finite_array(const double *v,size_t n) {
    size_t i; for (i=0;i<n;++i) if (!isfinite(v[i])) return 0; return 1;
}
static gf_status guard_match(const gf_dense_network *x,const gf_dense_network *y) {
    size_t i,a,t,b,u; gf_status status;
    if (x==y) return GF_INVALID_ARGUMENT;
    status=gf_dense_requirements(x,&a,&t); if (status!=GF_OK) return status;
    status=gf_dense_requirements(y,&b,&u); if (status!=GF_OK) return status;
    if (x->count!=y->count) return GF_DIMENSION_MISMATCH;
    for (i=0;i<x->count;++i) {
        const gf_dense_layer *p=x->layers+i,*q=y->layers+i;
        if (p->inputs!=q->inputs || p->outputs!=q->outputs || p->activation!=q->activation ||
            (!!p->gain!=!!q->gain)) return GF_DIMENSION_MISMATCH;
    }
    return GF_OK;
}
static gf_status guard_validate(const gf_dense_network *live,const gf_dense_network *shadow,
                                 const gf_dense_network *previous,const gf_optimizer *opt) {
    size_t a,t; gf_status status;
    if (shadow==previous) return GF_INVALID_ARGUMENT;
    status=guard_match(live,shadow); if (status!=GF_OK) return status;
    status=guard_match(live,previous); if (status!=GF_OK) return status;
    status=gf_dense_requirements(live,&a,&t); if (status!=GF_OK) return status;
    if (opt && (opt->parameters!=t-2*a || opt->kind<GF_OPT_SGD || opt->kind>GF_OPT_ADAM ||
        (opt->kind!=GF_OPT_SGD && !opt->first) ||
        (opt->kind==GF_OPT_ADAM && (!opt->second || opt->first==opt->second)))) return GF_INVALID_ARGUMENT;
    return GF_OK;
}
static int guard_finite(const gf_dense_network *net) {
    size_t i; for (i=0;i<net->count;++i) {
        const gf_dense_layer *l=net->layers+i;
        if (!finite_array(l->weights,l->inputs*l->outputs) || !finite_array(l->biases,l->outputs) ||
            (l->gain && (!finite_array(l->gain,l->outputs) || !finite_array(l->shift,l->outputs)))) return 0;
    }
    return 1;
}
static void guard_copy(gf_dense_network *dst,const gf_dense_network *src) {
    size_t i; for (i=0;i<src->count;++i) {
        const gf_dense_layer *s=src->layers+i; gf_dense_layer *d=dst->layers+i;
        memcpy(d->weights,s->weights,s->inputs*s->outputs*sizeof(double));
        memcpy(d->biases,s->biases,s->outputs*sizeof(double));
        if (s->gain) {
            memcpy(d->gain,s->gain,s->outputs*sizeof(double));
            memcpy(d->shift,s->shift,s->outputs*sizeof(double));
        }
    }
}
static void guard_reset_optimizer(gf_optimizer *opt) {
    if (!opt) return;
    if (opt->kind!=GF_OPT_SGD) memset(opt->first,0,opt->parameters*sizeof(double));
    if (opt->kind==GF_OPT_ADAM) memset(opt->second,0,opt->parameters*sizeof(double));
    opt->step=0;
}
gf_status gf_event_guard(gf_dense_network *live,gf_dense_network *shadow,gf_dense_network *previous,
                          gf_optimizer *optimizer,double tolerance,int higher,gf_event_score scorer,
                          void *user,gf_guard_result *result) {
    gf_guard_result r; double slack; int accept; gf_status status;
    if (!result || !isfinite(tolerance) || (higher!=0 && higher!=1)) return GF_INVALID_ARGUMENT;
    status=guard_validate(live,shadow,previous,optimizer); if (status!=GF_OK) return status;
    r.candidate_score=NAN; r.live_score=NAN; accept=guard_finite(shadow);
    if (accept && scorer) {
        if (scorer(shadow,user,&r.candidate_score)!=GF_OK) r.candidate_score=NAN;
        if (scorer(live,user,&r.live_score)!=GF_OK) r.live_score=NAN;
        if (isnan(r.candidate_score)) accept=0;
        else if (!isnan(r.live_score)) {
            slack=(tolerance>0?tolerance:0)*fabs(r.live_score);
            accept=higher ? r.candidate_score>=r.live_score-slack : r.candidate_score<=r.live_score+slack;
        }
    }
    if (accept) { guard_copy(previous,live); guard_copy(live,shadow); }
    else { guard_copy(shadow,live); guard_reset_optimizer(optimizer); }
    r.published=accept; *result=r; return GF_OK;
}
gf_status gf_event_rollback(gf_dense_network *live,gf_dense_network *shadow,
                             const gf_dense_network *previous,gf_optimizer *optimizer) {
    gf_status status=guard_validate(live,shadow,previous,optimizer);
    if (status!=GF_OK) return status;
    guard_copy(live,previous); guard_copy(shadow,previous); guard_reset_optimizer(optimizer); return GF_OK;
}
gf_status gf_event_history_init(gf_event_history *history,gf_event_version *versions,size_t capacity) {
    if (!history || !versions || !capacity) return GF_INVALID_ARGUMENT;
    if (capacity>SIZE_MAX/sizeof(*versions)) return GF_OVERFLOW;
    history->versions=versions; history->capacity=capacity; history->length=0; history->next=0; return GF_OK;
}
static int guard_history_valid(const gf_event_history *h) {
    return h && h->versions && h->capacity && h->capacity<=SIZE_MAX/sizeof(*h->versions) &&
        h->length<=h->capacity && h->next<h->capacity;
}
gf_status gf_event_history_push(gf_event_history *h,uint64_t version,double score,const gf_dense_network *source) {
    gf_event_version *slot; gf_status status;
    if (!guard_history_valid(h)) return GF_INVALID_ARGUMENT;
    slot=h->versions+h->next;
    status=guard_match(source,&slot->network); if (status!=GF_OK) return status;
    if (!guard_finite(source)) return GF_INVALID_ARGUMENT;
    guard_copy(&slot->network,source); slot->version=version; slot->score=score;
    h->next=h->next+1==h->capacity?0:h->next+1;
    if (h->length<h->capacity) ++h->length;
    return GF_OK;
}
gf_status gf_event_history_rollback(gf_event_history *h,gf_dense_network *live,gf_dense_network *shadow,
                                     gf_optimizer *optimizer,uint64_t *version,double *score) {
    size_t latest,prior; gf_event_version *slot; gf_status status;
    if (!guard_history_valid(h) || !version || !score) return GF_INVALID_ARGUMENT;
    if (h->length<2) return GF_END;
    latest=h->next?h->next-1:h->capacity-1;
    prior=latest?latest-1:h->capacity-1; slot=h->versions+prior;
    status=gf_event_rollback(live,shadow,&slot->network,optimizer); if (status!=GF_OK) return status;
    h->next=latest; --h->length; *version=slot->version; *score=slot->score; return GF_OK;
}
static int value_valid(const gf_event_value_stats *s,const gf_event_value_filter *f) {
    return s && f && isfinite(s->mean) && isfinite(s->deviation) && s->deviation>=0 &&
        isfinite(f->z_limit) && f->z_limit>=0 && (f->has_range==0 || f->has_range==1) &&
        (!f->has_range || (isfinite(f->min_value) && isfinite(f->max_value) && f->min_value<=f->max_value));
}
gf_status gf_event_value_check(gf_event_value_stats *s,const gf_event_value_filter *f,
                                double value,int first,int *accepted,double *z_score) {
    gf_event_value_stats next; double scale,z=0,v,rate,limit,low,high; int ok=1;
    if (!value_valid(s,f) || !isfinite(value) || (first!=0 && first!=1) || !accepted || !z_score)
        return GF_INVALID_ARGUMENT;
    if (f->has_range && (value<f->min_value || value>f->max_value)) {
        *accepted=0; *z_score=NAN; return GF_OK;
    }
    if (f->z_limit>0) {
        scale=fmax(1.2533*s->deviation,1e-9*(1+fabs(s->mean)));
        if (!isfinite(scale)) return GF_OVERFLOW;
        if (s->count) z=fabs(value-s->mean)/scale;
        if (isnan(z)) return GF_OVERFLOW;
        ok=s->count<f->warmup || z<=f->z_limit;
        if (first) {
            if (s->count==UINT64_MAX) return GF_OVERFLOW;
            next=*s; v=value;
            if (s->count>=f->warmup) {
                limit=f->z_limit*scale; low=s->mean-limit; high=s->mean+limit;
                if (isnan(low) || isnan(high)) return GF_OVERFLOW;
                v=fmin(fmax(v,low),high);
            }
            ++next.count; rate=1.0/(double)(next.count<200?next.count:200);
            next.mean+=rate*(v-next.mean);
            if (next.count>1) next.deviation+=rate*(fabs(v-next.mean)-next.deviation);
            if (!isfinite(next.mean) || !isfinite(next.deviation)) return GF_OVERFLOW;
            *s=next;
        }
    }
    *accepted=ok; *z_score=z; return GF_OK;
}
gf_status gf_event_value_drift(gf_event_value_stats *s,const gf_event_value_filter *f) {
    if (!value_valid(s,f)) return GF_INVALID_ARGUMENT;
    if (s->count>f->warmup/2) s->count=f->warmup/2;
    return GF_OK;
}
static gf_status pending_valid(const gf_pending_events *p,double now) {
    size_t stride,total; gf_status status;
    if (!p || !p->slots || !p->data || !isfinite(now) || !isfinite(p->ttl) || p->ttl<=0 ||
        (p->has_time!=0 && p->has_time!=1) || p->count>p->capacity ||
        (p->has_time && (!isfinite(p->last_time) || now<p->last_time))) return GF_INVALID_ARGUMENT;
    status=sizes(p->capacity,p->inputs,p->outputs,&stride,&total); return status;
}
gf_status gf_pending_init(gf_pending_events *p,size_t cap,size_t inputs,size_t outputs,double ttl,
                           gf_pending_slot *slots,size_t slots_cap,double *data,size_t data_cap) {
    size_t stride,total; gf_pending_events r; gf_status status=sizes(cap,inputs,outputs,&stride,&total);
    if (status!=GF_OK) return status;
    if (!p || !slots || !data || !isfinite(ttl) || ttl<=0) return GF_INVALID_ARGUMENT;
    if (cap>SIZE_MAX/sizeof(*slots)) return GF_OVERFLOW;
    if (slots_cap<cap || data_cap<total) return GF_BUFFER_TOO_SMALL;
    memset(slots,0,cap*sizeof(*slots)); memset(&r,0,sizeof r);
    r.slots=slots; r.data=data; r.capacity=cap; r.inputs=inputs; r.outputs=outputs; r.ttl=ttl; *p=r; return GF_OK;
}
gf_status gf_pending_expire(gf_pending_events *p,double now,size_t *expired) {
    size_t i,n=0; gf_status status=pending_valid(p,now);
    if (status!=GF_OK) return status;
    if (!expired) return GF_INVALID_ARGUMENT;
    for (i=0;i<p->capacity;++i) if (p->slots[i].active && p->slots[i].expires<=now) {
        p->slots[i].active=0; --p->count; ++n;
    }
    p->last_time=now; p->has_time=1; *expired=n; return GF_OK;
}
gf_status gf_pending_add(gf_pending_events *p,uint64_t id,double now,const double *input,size_t ni,
                          const double *prediction,size_t no,int *evicted,uint64_t *evicted_id) {
    size_t i,slot=SIZE_MAX,expired,stride; double expires; int removed=0; uint64_t old=0; gf_status status=pending_valid(p,now);
    if (status!=GF_OK) return status;
    if (!input || !prediction || !evicted || !evicted_id) return GF_INVALID_ARGUMENT;
    if (ni!=p->inputs || no!=p->outputs) return GF_DIMENSION_MISMATCH;
    if (!finite_array(input,ni) || !finite_array(prediction,no)) return GF_INVALID_ARGUMENT;
    expires=now+p->ttl; if (!isfinite(expires) || expires<=now || p->sequence==UINT64_MAX) return GF_OVERFLOW;
    for (i=0;i<p->capacity;++i) if (p->slots[i].active && p->slots[i].expires>now && p->slots[i].id==id)
        return GF_INVALID_ARGUMENT;
    status=gf_pending_expire(p,now,&expired); if (status!=GF_OK) return status;
    for (i=0;i<p->capacity;++i) if (!p->slots[i].active) { slot=i; break; }
    if (slot==SIZE_MAX) {
        slot=0; for (i=1;i<p->capacity;++i) if (p->slots[i].sequence<p->slots[slot].sequence) slot=i;
        old=p->slots[slot].id; removed=1;
    } else ++p->count;
    stride=p->inputs+p->outputs;
    memcpy(p->data+slot*stride,input,p->inputs*sizeof(double));
    memcpy(p->data+slot*stride+p->inputs,prediction,p->outputs*sizeof(double));
    p->slots[slot].id=id; p->slots[slot].sequence=++p->sequence; p->slots[slot].expires=expires; p->slots[slot].active=1;
    *evicted=removed; if (removed) *evicted_id=old; return GF_OK;
}
gf_status gf_pending_get(const gf_pending_events *p,uint64_t id,double now,const double **input,const double **prediction) {
    size_t i,stride; gf_status status=pending_valid(p,now);
    if (status!=GF_OK) return status;
    if (!input || !prediction) return GF_INVALID_ARGUMENT;
    stride=p->inputs+p->outputs;
    for (i=0;i<p->capacity;++i) if (p->slots[i].active && p->slots[i].id==id && p->slots[i].expires>now) {
        *input=p->data+i*stride; *prediction=*input+p->inputs; return GF_OK;
    }
    return GF_END;
}
gf_status gf_pending_remove(gf_pending_events *p,uint64_t id,double now) {
    size_t i,expired; gf_status status=pending_valid(p,now);
    if (status!=GF_OK) return status;
    status=gf_pending_expire(p,now,&expired); if (status!=GF_OK) return status;
    for (i=0;i<p->capacity;++i) if (p->slots[i].active && p->slots[i].id==id) {
        p->slots[i].active=0; --p->count; return GF_OK;
    }
    return GF_END;
}
gf_status gf_event_predict(const gf_dense_network *live,gf_pending_events *pending,uint64_t id,double now,
                            const double *input,size_t input_count,double *output,size_t output_count,
                            double *scratch,size_t scratch_count,int *evicted,uint64_t *evicted_id) {
    size_t pred,train; gf_status status=pending_valid(pending,now);
    if (status!=GF_OK) return status;
    if (!evicted || !evicted_id) return GF_INVALID_ARGUMENT;
    status=gf_dense_requirements(live,&pred,&train); if (status!=GF_OK) return status;
    if (live->layers[0].inputs!=pending->inputs || live->layers[live->count-1].outputs!=pending->outputs)
        return GF_DIMENSION_MISMATCH;
    status=gf_dense_predict(live,input,input_count,output,output_count,scratch,scratch_count);
    if (status!=GF_OK) return status;
    return gf_pending_add(pending,id,now,input,input_count,output,output_count,evicted,evicted_id);
}
static gf_status replay_valid(const gf_event_replay *r) {
    size_t stride,total; gf_status status;
    if (!r || !r->slots || !r->data || r->length>r->capacity || r->next>=r->capacity) return GF_INVALID_ARGUMENT;
    status=sizes(r->capacity,r->inputs,r->outputs,&stride,&total); return status;
}
gf_status gf_event_replay_init(gf_event_replay *r,size_t cap,size_t inputs,size_t outputs,gf_replay_slot *slots,
                                size_t slots_cap,double *data,size_t data_cap,uint64_t seed) {
    size_t stride,total; gf_event_replay result; gf_status status=sizes(cap,inputs,outputs,&stride,&total);
    if (status!=GF_OK) return status;
    if (!r || !slots || !data) return GF_INVALID_ARGUMENT;
    if (cap>SIZE_MAX/sizeof(*slots)) return GF_OVERFLOW;
    if (slots_cap<cap || data_cap<total) return GF_BUFFER_TOO_SMALL;
    memset(&result,0,sizeof result); result.slots=slots; result.data=data; result.capacity=cap;
    result.inputs=inputs; result.outputs=outputs; result.random_state=seed; *r=result; return GF_OK;
}
gf_status gf_event_replay_put(gf_event_replay *r,uint64_t id,const double *input,size_t ni,const double *target,size_t nt,
                               int *corrected,int *evicted,uint64_t *evicted_id) {
    size_t i,slot,stride; gf_status status=replay_valid(r);
    if (status!=GF_OK) return status;
    if (!input || !target || !corrected || !evicted || !evicted_id) return GF_INVALID_ARGUMENT;
    if (ni!=r->inputs || nt!=r->outputs) return GF_DIMENSION_MISMATCH;
    if (!finite_array(input,ni) || !finite_array(target,nt)) return GF_INVALID_ARGUMENT;
    stride=r->inputs+r->outputs;
    for (i=0;i<r->length;++i) if (r->slots[i].id==id) {
        memcpy(r->data+i*stride+r->inputs,target,r->outputs*sizeof(double)); *corrected=1; *evicted=0; return GF_OK;
    }
    *corrected=0; *evicted=0;
    if (r->length<r->capacity) slot=r->length++;
    else { slot=r->next; *evicted=1; *evicted_id=r->slots[slot].id; r->next=(r->next+1)%r->capacity; }
    r->slots[slot].id=id; memcpy(r->data+slot*stride,input,r->inputs*sizeof(double));
    memcpy(r->data+slot*stride+r->inputs,target,r->outputs*sizeof(double)); return GF_OK;
}
gf_status gf_event_replay_get(const gf_event_replay *r,uint64_t id,const double **input,const double **target) {
    size_t i,stride; gf_status status=replay_valid(r);
    if (status!=GF_OK) return status;
    if (!input || !target) return GF_INVALID_ARGUMENT;
    stride=r->inputs+r->outputs;
    for (i=0;i<r->length;++i) if (r->slots[i].id==id) { *input=r->data+i*stride; *target=*input+r->inputs; return GF_OK; }
    return GF_END;
}
static uint64_t random64(uint64_t *state) {
    uint64_t z=(*state+=UINT64_C(0x9e3779b97f4a7c15));
    z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9); z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb); return z^(z>>31);
}
gf_status gf_event_replay_sample(gf_event_replay *r,size_t batch,double *inputs,size_t ni,double *targets,size_t nt) {
    size_t i,stride; uint64_t state,bound,threshold; gf_status status=replay_valid(r);
    if (status!=GF_OK) return status;
    if (!batch || !inputs || !targets) return GF_INVALID_ARGUMENT;
    if (batch>SIZE_MAX/r->inputs || batch>SIZE_MAX/r->outputs || batch*r->inputs>SIZE_MAX/sizeof(double) ||
        batch*r->outputs>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    if (ni<batch*r->inputs || nt<batch*r->outputs) return GF_BUFFER_TOO_SMALL;
    if (!r->length) return GF_END;
    state=r->random_state; bound=(uint64_t)r->length; threshold=(uint64_t)(0-bound)%bound; stride=r->inputs+r->outputs;
    for (i=0;i<batch;++i) {
        uint64_t x; size_t slot;
        do { x=random64(&state); } while (x<threshold);
        slot=(size_t)(x%bound); memcpy(inputs+i*r->inputs,r->data+slot*stride,r->inputs*sizeof(double));
        memcpy(targets+i*r->outputs,r->data+slot*stride+r->inputs,r->outputs*sizeof(double));
    }
    r->random_state=state; return GF_OK;
}
static void replay_reverse(gf_event_replay *r,size_t begin,size_t end) {
    size_t stride=r->inputs+r->outputs,j;
    while (begin<end && begin<--end) {
        gf_replay_slot slot=r->slots[begin]; r->slots[begin]=r->slots[end]; r->slots[end]=slot;
        for (j=0;j<stride;++j) {
            double v=r->data[begin*stride+j]; r->data[begin*stride+j]=r->data[end*stride+j];
            r->data[end*stride+j]=v;
        }
        ++begin;
    }
}
gf_status gf_event_replay_keep_recent(gf_event_replay *r,size_t keep,size_t *dropped) {
    size_t remove,stride; gf_status status=replay_valid(r);
    if (status!=GF_OK) return status;
    if (!dropped) return GF_INVALID_ARGUMENT;
    if (keep>=r->length) { *dropped=0; return GF_OK; }
    if (r->length==r->capacity && r->next) {
        replay_reverse(r,0,r->next); replay_reverse(r,r->next,r->length); replay_reverse(r,0,r->length);
    }
    remove=r->length-keep; stride=r->inputs+r->outputs;
    if (keep) {
        memmove(r->slots,r->slots+remove,keep*sizeof(*r->slots));
        memmove(r->data,r->data+remove*stride,keep*stride*sizeof(*r->data));
    }
    r->length=keep; r->next=0; *dropped=remove; return GF_OK;
}
static int drift_valid(const gf_event_drift_state *s,const gf_event_drift_config *c) {
    return s && c && isfinite(c->multiplier) && c->multiplier>=1 && s->boost_left<=c->boost_updates &&
        (s->has_feedback==0 || s->has_feedback==1) && (s->has_report==0 || s->has_report==1) &&
        (!s->has_report || (s->has_feedback && s->last_report<=s->last_feedback));
}
gf_status gf_event_drift_detected(gf_event_drift_state *s,const gf_event_drift_config *c,
                                   gf_event_replay *r,size_t keep,uint64_t feedback,
                                   gf_event_value_stats *stats,const gf_event_value_filter *filter,
                                   size_t *dropped,int *reported) {
    size_t removed; int report; gf_status status;
    if (!drift_valid(s,c) || !dropped || !reported || (!!stats!=!!filter) ||
        (stats && !value_valid(stats,filter)) || (s->has_feedback && feedback<s->last_feedback))
        return GF_INVALID_ARGUMENT;
    status=replay_valid(r); if (status!=GF_OK) return status;
    report=!s->has_report || feedback-s->last_report>c->cooldown;
    status=gf_event_replay_keep_recent(r,keep,&removed); if (status!=GF_OK) return status;
    if (stats) (void)gf_event_value_drift(stats,filter);
    s->boost_left=c->boost_updates; s->last_feedback=feedback; s->has_feedback=1;
    if (report) { s->last_report=feedback; s->has_report=1; }
    *dropped=removed; *reported=report; return GF_OK;
}
gf_status gf_event_drift_rate(const gf_event_drift_state *s,const gf_event_drift_config *c,
                               double base,double *rate) {
    double v;
    if (!drift_valid(s,c) || !isfinite(base) || base<=0 || !rate) return GF_INVALID_ARGUMENT;
    v=base;
    if (s->boost_left && c->boost_updates)
        v*=1+(c->multiplier-1)*((double)s->boost_left/(double)c->boost_updates);
    if (!isfinite(v)) return GF_OVERFLOW;
    *rate=v; return GF_OK;
}
gf_status gf_event_drift_completed(gf_event_drift_state *s,const gf_event_drift_config *c) {
    if (!drift_valid(s,c)) return GF_INVALID_ARGUMENT;
    if (s->boost_left) --s->boost_left;
    return GF_OK;
}
gf_status gf_event_feedback(gf_pending_events *pending,gf_event_replay *replay,uint64_t id,double now,
                             const double *target,size_t target_count,double *prediction,size_t prediction_count,
                             int *corrected,int *evicted,uint64_t *evicted_id) {
    const double *input,*old_target,*parked; gf_status status; int is_correction,is_evicted; uint64_t old=0;
    if (!pending || !replay || !target || !prediction || !corrected || !evicted || !evicted_id) return GF_INVALID_ARGUMENT;
    status=pending_valid(pending,now); if (status!=GF_OK) return status;
    status=replay_valid(replay); if (status!=GF_OK) return status;
    if (pending->inputs!=replay->inputs || target_count!=replay->outputs || prediction_count!=pending->outputs)
        return GF_DIMENSION_MISMATCH;
    if (!finite_array(target,target_count)) return GF_INVALID_ARGUMENT;
    status=gf_event_replay_get(replay,id,&input,&old_target);
    if (status==GF_OK) {
        status=gf_event_replay_put(replay,id,input,replay->inputs,target,target_count,&is_correction,&is_evicted,&old);
        if (status!=GF_OK) return status;
        *corrected=1; *evicted=0; return GF_OK;
    }
    if (status!=GF_END) return status;
    status=gf_pending_get(pending,id,now,&input,&parked); if (status!=GF_OK) return status;
    status=gf_event_replay_put(replay,id,input,replay->inputs,target,target_count,&is_correction,&is_evicted,&old);
    if (status!=GF_OK) return status;
    memcpy(prediction,parked,pending->outputs*sizeof(double));
    status=gf_pending_remove(pending,id,now); if (status!=GF_OK) return status;
    *corrected=0; *evicted=is_evicted; if (is_evicted) *evicted_id=old; return GF_OK;
}
gf_status gf_event_feedback_routed(gf_pending_events *pending,gf_event_replay *replay,
                                    gf_event_replay *holdout,uint64_t every,uint64_t *count,
                                    uint64_t id,double now,const double *target,size_t target_count,
                                    double *prediction,size_t prediction_count,int *corrected,
                                    int *is_holdout,int *evicted,uint64_t *evicted_id) {
    const double *input,*old_target; gf_status a,b,status; int chosen,correction,was_evicted; uint64_t old=0;
    if (!pending || !replay || !holdout || replay==holdout || every<2 || !count || !corrected ||
        !is_holdout || !evicted || !evicted_id) return GF_INVALID_ARGUMENT;
    status=replay_valid(replay); if (status!=GF_OK) return status;
    status=replay_valid(holdout); if (status!=GF_OK) return status;
    if (replay->inputs!=holdout->inputs || replay->outputs!=holdout->outputs) return GF_DIMENSION_MISMATCH;
    a=gf_event_replay_get(replay,id,&input,&old_target);
    b=gf_event_replay_get(holdout,id,&input,&old_target);
    if (a!=GF_OK && a!=GF_END) return a;
    if (b!=GF_OK && b!=GF_END) return b;
    if (a==GF_OK && b==GF_OK) return GF_INVALID_ARGUMENT;
    if (a==GF_OK || b==GF_OK) chosen=b==GF_OK;
    else {
        if (*count==UINT64_MAX) return GF_OVERFLOW;
        chosen=(*count+1)%every==0;
    }
    status=gf_event_feedback(pending,chosen?holdout:replay,id,now,target,target_count,
                              prediction,prediction_count,&correction,&was_evicted,&old);
    if (status!=GF_OK) return status;
    if (!correction) ++*count;
    *corrected=correction; *is_holdout=chosen; *evicted=was_evicted;
    if (was_evicted) *evicted_id=old;
    return GF_OK;
}
gf_status gf_event_score_samples(const gf_dense_network *network,void *context,double *score) {
    gf_event_score_context *c=(gf_event_score_context *)context; gf_regression_metrics metrics={0};
    size_t i,j,pred,train,outputs,stride,correct=0; double *out; gf_status status;
    if (!c || !c->samples || !c->scratch || !score || c->metric<GF_EVENT_ACCURACY || c->metric>GF_EVENT_R2)
        return GF_INVALID_ARGUMENT;
    status=replay_valid(c->samples); if (status!=GF_OK) return status;
    if (!c->samples->length) return GF_END;
    status=gf_dense_requirements(network,&pred,&train); if (status!=GF_OK) return status;
    outputs=network->layers[network->count-1].outputs;
    if (network->layers[0].inputs!=c->samples->inputs || outputs!=c->samples->outputs ||
        (c->metric!=GF_EVENT_ACCURACY && outputs!=1)) return GF_DIMENSION_MISMATCH;
    if (pred>SIZE_MAX-outputs || pred+outputs>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    if (c->scratch_count<pred+outputs) return GF_BUFFER_TOO_SMALL;
    out=c->scratch+pred; stride=c->samples->inputs+c->samples->outputs;
    for (i=0;i<c->samples->length;++i) {
        const double *input=c->samples->data+i*stride,*target=input+c->samples->inputs;
        status=gf_dense_predict(network,input,c->samples->inputs,out,outputs,c->scratch,pred);
        if (status!=GF_OK) return status;
        if (!finite_array(target,outputs)) return GF_INVALID_ARGUMENT;
        if (c->metric==GF_EVENT_ACCURACY) {
            size_t actual=0,forecast=0;
            for (j=1;j<outputs;++j) {
                if (target[j]>target[actual]) actual=j;
                if (out[j]>out[forecast]) forecast=j;
            }
            if (actual==forecast) ++correct;
        } else {
            status=gf_regression_add(&metrics,target[0],out[0]); if (status!=GF_OK) return status;
        }
    }
    switch (c->metric) {
    case GF_EVENT_ACCURACY: *score=(double)correct/(double)c->samples->length; break;
    case GF_EVENT_MAE: *score=gf_regression_mae(&metrics); break;
    case GF_EVENT_RMSE: *score=gf_regression_rmse(&metrics); break;
    case GF_EVENT_R2: *score=gf_regression_r2(&metrics); break;
    default: return GF_INVALID_ARGUMENT;
    }
    return GF_OK;
}

gf_status gf_event_replay_train_workspace(const gf_dense_network *net,const gf_event_replay *replay,
                                           size_t batch,size_t *out) {
    size_t pred,train,rows,stride; gf_status status;
    if (!out) return GF_INVALID_ARGUMENT;
    status=replay_valid(replay); if (status!=GF_OK) return status;
    status=gf_dense_requirements(net,&pred,&train); if (status!=GF_OK) return status;
    if (net->layers[0].inputs!=replay->inputs || net->layers[net->count-1].outputs!=replay->outputs)
        return GF_DIMENSION_MISMATCH;
    if (batch==SIZE_MAX) return GF_OVERFLOW;
    rows=batch+1; stride=replay->inputs+replay->outputs;
    if (rows>SIZE_MAX/stride || rows*stride>SIZE_MAX-train || rows*stride+train>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    *out=train+rows*stride; return GF_OK;
}
gf_status gf_event_replay_train(gf_event_replay *replay,uint64_t id,gf_dense_network *net,gf_optimizer *optimizer,
                                 size_t batch,size_t steps,double rate,double *loss,double *scratch,size_t cap) {
    size_t need,pred,train,rows,i; const double *input,*target; double *xs,*ys,first=0; gf_status status;
    if (!loss || !scratch || !steps || !isfinite(rate) || rate<=0) return GF_INVALID_ARGUMENT;
    status=gf_event_replay_train_workspace(net,replay,batch,&need); if (status!=GF_OK) return status;
    if (cap<need) return GF_BUFFER_TOO_SMALL;
    status=gf_dense_requirements(net,&pred,&train); if (status!=GF_OK) return status;
    status=gf_event_replay_get(replay,id,&input,&target); if (status!=GF_OK) return status;
    rows=batch+1; xs=scratch+train; ys=xs+rows*replay->inputs;
    memcpy(xs,input,replay->inputs*sizeof(double)); memcpy(ys,target,replay->outputs*sizeof(double));
    if (batch) {
        status=gf_event_replay_sample(replay,batch,xs+replay->inputs,batch*replay->inputs,
                                       ys+replay->outputs,batch*replay->outputs);
        if (status!=GF_OK) return status;
    }
    for (i=0;i<steps;++i) {
        double value;
        status=gf_dense_train_with(net,xs,rows*replay->inputs,ys,rows*replay->outputs,rows,rate,optimizer,&value,scratch,train);
        if (status!=GF_OK) return status;
        if (!i) first=value;
    }
    *loss=first; return GF_OK;
}
