/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/service.h"
#include <math.h>
#include <string.h>

static gf_status networks(const gf_dense_network *a,const gf_dense_network *b,const gf_dense_network *c,
                           const gf_optimizer *optimizer) {
    size_t i,p,t,q,u,r,v; gf_status status;
    if (a==b || a==c || b==c) return GF_INVALID_ARGUMENT;
    status=gf_dense_requirements(a,&p,&t); if (status!=GF_OK) return status;
    status=gf_dense_requirements(b,&q,&u); if (status!=GF_OK) return status;
    status=gf_dense_requirements(c,&r,&v); if (status!=GF_OK) return status;
    if (a->count!=b->count || a->count!=c->count) return GF_DIMENSION_MISMATCH;
    for (i=0;i<a->count;++i) {
        const gf_dense_layer *x=a->layers+i,*y=b->layers+i,*z=c->layers+i;
        if (x->inputs!=y->inputs || x->inputs!=z->inputs || x->outputs!=y->outputs || x->outputs!=z->outputs ||
            x->activation!=y->activation || x->activation!=z->activation ||
            (!!x->gain!=!!y->gain) || (!!x->gain!=!!z->gain)) return GF_DIMENSION_MISMATCH;
    }
    if (optimizer && (optimizer->parameters!=t-2*p || optimizer->kind<GF_OPT_SGD || optimizer->kind>GF_OPT_ADAM ||
        (optimizer->kind!=GF_OPT_SGD && !optimizer->first) ||
        (optimizer->kind==GF_OPT_ADAM && (!optimizer->second || optimizer->first==optimizer->second))))
        return GF_INVALID_ARGUMENT;
    return GF_OK;
}
gf_status gf_service_init(gf_service *s,const gf_service_config *cfg,gf_dense_network *live,
                           gf_dense_network *shadow,gf_dense_network *previous,gf_optimizer *optimizer,
                           gf_pending_events *pending,gf_event_replay *replay,gf_event_replay *holdout,double now) {
    gf_service result; gf_status status; size_t need; const double *x,*y; int accepted; double z;
    gf_event_value_stats values={0};
    if (!s || !cfg || !pending || !replay || holdout==replay || !isfinite(now) ||
        (cfg->task!=GF_SERVICE_REGRESSION && cfg->task!=GF_SERVICE_CLASSIFICATION) ||
        !cfg->steps || !isfinite(cfg->learning_rate) || cfg->learning_rate<=0 || !isfinite(cfg->tolerance))
        return GF_INVALID_ARGUMENT;
    status=networks(live,shadow,previous,optimizer); if (status!=GF_OK) return status;
    status=gf_pending_get(pending,0,now,&x,&y); if (status!=GF_OK && status!=GF_END) return status;
    status=gf_event_replay_get(replay,0,&x,&y); if (status!=GF_OK && status!=GF_END) return status;
    if (holdout) {
        status=gf_event_replay_get(holdout,0,&x,&y); if (status!=GF_OK && status!=GF_END) return status;
        if (cfg->holdout_every<2 || !cfg->minimum_holdout || cfg->minimum_holdout>holdout->capacity)
            return GF_INVALID_ARGUMENT;
    } else if (cfg->minimum_holdout || cfg->holdout_every) return GF_INVALID_ARGUMENT;
    if (live->layers[0].inputs!=pending->inputs || live->layers[0].inputs!=replay->inputs ||
        live->layers[live->count-1].outputs!=pending->outputs ||
        live->layers[live->count-1].outputs!=replay->outputs ||
        (holdout && (holdout->inputs!=replay->inputs || holdout->outputs!=replay->outputs)))
        return GF_DIMENSION_MISMATCH;
    if (cfg->task==GF_SERVICE_REGRESSION) {
        if (replay->outputs!=1 || cfg->metric<GF_EVENT_MAE || cfg->metric>GF_EVENT_R2) return GF_INVALID_ARGUMENT;
        status=gf_event_value_check(&values,&cfg->value_filter,0,0,&accepted,&z); if (status!=GF_OK) return status;
    } else if (replay->outputs<2 || cfg->metric!=GF_EVENT_ACCURACY) return GF_INVALID_ARGUMENT;
    status=gf_event_replay_train_workspace(shadow,replay,cfg->replay_batch,&need); if (status!=GF_OK) return status;
    memset(&result,0,sizeof result); result.live=live; result.shadow=shadow; result.previous=previous;
    result.optimizer=optimizer; result.pending=pending; result.replay=replay; result.holdout=holdout; result.config=*cfg;
    *s=result; return GF_OK;
}
gf_status gf_service_monitor(gf_service *s,gf_prequential *prequential,gf_page_hinkley *page_hinkley,
                              gf_adwin *adwin,const gf_event_drift_config *cfg) {
    gf_event_drift_state initial={0}; double rate; gf_status status;
    if (!s || !s->replay || (page_hinkley && adwin) || (!!cfg!=!!(page_hinkley || adwin)))
        return GF_INVALID_ARGUMENT;
    if (s->feedback_count || s->updates_since_check) return GF_INVALID_ARGUMENT;
    if (prequential && (!prequential->errors || !prequential->window ||
        (s->config.task==GF_SERVICE_REGRESSION && prequential->classification.classes) ||
        (s->config.task==GF_SERVICE_CLASSIFICATION &&
          (prequential->classification.classes!=s->replay->outputs || !prequential->classification.cells))))
        return GF_DIMENSION_MISMATCH;
    if (cfg) {
        status=gf_event_drift_rate(&initial,cfg,s->config.learning_rate,&rate);
        if (status!=GF_OK) return status;
    }
    s->prequential=prequential; s->page_hinkley=page_hinkley; s->adwin=adwin; s->drift_state=initial;
    if (cfg) s->drift_config=*cfg; else memset(&s->drift_config,0,sizeof s->drift_config);
    return GF_OK;
}
gf_status gf_service_reference(gf_service *s,gf_event_score scorer,void *user) {
    if (!s || !s->live || !s->shadow) return GF_INVALID_ARGUMENT;
    s->reference_score=scorer; s->reference_user=scorer?user:NULL; return GF_OK;
}
gf_status gf_service_predict(gf_service *s,uint64_t id,double now,const double *input,size_t input_count,
                              double *output,size_t output_count,double *scratch,size_t scratch_count,
                              int *evicted,uint64_t *evicted_id) {
    const double *x,*y; gf_status status;
    if (!s || !s->replay || !s->pending || !s->live) return GF_INVALID_ARGUMENT;
    status=gf_event_replay_get(s->replay,id,&x,&y);
    if (status==GF_OK) return GF_INVALID_ARGUMENT;
    if (status!=GF_END) return status;
    if (s->holdout) {
        status=gf_event_replay_get(s->holdout,id,&x,&y);
        if (status==GF_OK) return GF_INVALID_ARGUMENT;
        if (status!=GF_END) return status;
    }
    return gf_event_predict(s->live,s->pending,id,now,input,input_count,output,output_count,scratch,scratch_count,
                             evicted,evicted_id);
}
gf_status gf_service_publish(gf_service *s,double *scratch,size_t scratch_count,gf_guard_result *result) {
    gf_event_score_context ctx; gf_event_score scorer=NULL; void *user=NULL; size_t p,t; gf_status status; int higher;
    if (!s || !result || !s->live || !s->shadow || !s->previous || !s->replay) return GF_INVALID_ARGUMENT;
    if (s->version==UINT64_MAX) return GF_OVERFLOW;
    higher=s->config.metric==GF_EVENT_ACCURACY || s->config.metric==GF_EVENT_R2;
    if (s->reference_score) { scorer=s->reference_score; user=s->reference_user; }
    else if (s->holdout && s->holdout->length>=s->config.minimum_holdout) {
        status=gf_dense_requirements(s->live,&p,&t); if (status!=GF_OK) return status;
        if (p>SIZE_MAX-s->replay->outputs) return GF_OVERFLOW;
        if (!scratch || scratch_count<p+s->replay->outputs) return GF_BUFFER_TOO_SMALL;
        ctx.samples=s->holdout; ctx.metric=s->config.metric; ctx.scratch=scratch; ctx.scratch_count=scratch_count;
        scorer=gf_event_score_samples; user=&ctx;
    }
    status=gf_event_guard(s->live,s->shadow,s->previous,s->optimizer,s->config.tolerance,higher,
                           scorer,user,result);
    if (status!=GF_OK) return status;
    s->updates_since_check=0;
    if (result->published) { ++s->version; s->has_previous=1; }
    return GF_OK;
}
gf_status gf_service_rollback(gf_service *s) {
    gf_status status;
    if (!s || !s->live || !s->shadow || !s->previous) return GF_INVALID_ARGUMENT;
    if (!s->has_previous || !s->version) return GF_END;
    status=gf_event_rollback(s->live,s->shadow,s->previous,s->optimizer); if (status!=GF_OK) return status;
    --s->version; s->has_previous=0; s->updates_since_check=0; return GF_OK;
}
gf_status gf_service_feedback(gf_service *s,uint64_t id,double now,const double *target,size_t target_count,
                               double *prediction,size_t prediction_count,double *train_scratch,size_t train_count,
                               double *score_scratch,size_t score_count,gf_service_update *update) {
    const double *x,*old; gf_status a,b,status; int correction=0,is_holdout=0,evicted=0,valid=1;
    uint64_t evicted_id=0; size_t i; double z=0; gf_service_update result; gf_guard_result guard;
    if (!s || !s->pending || !s->replay || !s->live || !s->shadow || !update || !target || !prediction ||
        target_count!=s->replay->outputs || prediction_count!=s->pending->outputs) return GF_INVALID_ARGUMENT;
    for (i=0;i<target_count;++i) if (!isfinite(target[i])) return GF_INVALID_ARGUMENT;
    if (s->config.task==GF_SERVICE_CLASSIFICATION) {
        size_t ones=0;
        for (i=0;i<target_count;++i) {
            if (target[i]==1) ++ones;
            else if (target[i]!=0) return GF_INVALID_ARGUMENT;
        }
        if (ones!=1) return GF_INVALID_ARGUMENT;
    }
    a=gf_event_replay_get(s->replay,id,&x,&old); if (a!=GF_OK && a!=GF_END) return a;
    b=GF_END;
    if (s->holdout) { b=gf_event_replay_get(s->holdout,id,&x,&old); if (b!=GF_OK && b!=GF_END) return b; }
    if (a==GF_OK && b==GF_OK) return GF_INVALID_ARGUMENT;
    correction=(a==GF_OK || b==GF_OK);
    if (!correction) {
        status=gf_pending_get(s->pending,id,now,&x,&old); if (status!=GF_OK) return status;
        if (s->feedback_count==UINT64_MAX) return GF_OVERFLOW;
    }
    memset(&result,0,sizeof result); result.version=s->version; result.z_score=NAN;
    result.candidate_score=NAN; result.live_score=NAN;
    if (s->config.task==GF_SERVICE_REGRESSION) {
        status=gf_event_value_check(&s->values,&s->config.value_filter,target[0],!correction,&valid,&z);
        if (status!=GF_OK) return status;
        result.z_score=z;
        if (!valid) { *update=result; return GF_OK; }
    }
    if (!correction) {
        size_t actual=0,predicted=0; double measured;
        if (s->config.task==GF_SERVICE_REGRESSION) result.error=fabs(old[0]-target[0]);
        else {
            for (i=1;i<target_count;++i) {
                if (target[i]>target[actual]) actual=i;
                if (old[i]>old[predicted]) predicted=i;
            }
            result.error=actual==predicted?0:1;
        }
        if (!isfinite(result.error)) { *update=result; return GF_OVERFLOW; }
        if (s->prequential) {
            status=s->config.task==GF_SERVICE_REGRESSION ?
                gf_prequential_add_regression(s->prequential,target[0],old[0],&measured) :
                gf_prequential_add_class(s->prequential,actual,predicted,&measured);
            if (status!=GF_OK) { *update=result; return status; }
        }
        if (s->page_hinkley || s->adwin) {
            int detected=0; size_t keep;
            if (s->page_hinkley) status=gf_page_hinkley_add(s->page_hinkley,result.error,&detected);
            else {
                status=gf_adwin_add(s->adwin,result.error,&detected);
                if (status==GF_OK && s->adwin->change<=0) detected=0;
            }
            if (status!=GF_OK) { *update=result; return status; }
            if (detected) {
                keep=s->config.replay_batch+1;
                if (s->adwin) keep=s->adwin->width>s->replay->length?s->replay->length:(size_t)s->adwin->width;
                status=gf_event_drift_detected(&s->drift_state,&s->drift_config,s->replay,keep,
                        s->feedback_count+1,s->config.task==GF_SERVICE_REGRESSION?&s->values:NULL,
                        s->config.task==GF_SERVICE_REGRESSION?&s->config.value_filter:NULL,
                        &result.forgotten,&result.drift_reported);
                if (status!=GF_OK) { *update=result; return status; }
                result.drift_detected=1;
            }
        }
    }
    if (s->holdout) {
        status=gf_event_feedback_routed(s->pending,s->replay,s->holdout,s->config.holdout_every,
                                         &s->feedback_count,id,now,target,target_count,prediction,prediction_count,
                                         &correction,&is_holdout,&evicted,&evicted_id);
    } else {
        status=gf_event_feedback(s->pending,s->replay,id,now,target,target_count,prediction,prediction_count,
                                  &correction,&evicted,&evicted_id);
        if (status==GF_OK && !correction) ++s->feedback_count;
    }
    if (status!=GF_OK) return status;
    result.accepted=1; result.corrected=correction; result.holdout=is_holdout; result.evicted=evicted;
    if (evicted) result.evicted_id=evicted_id;
    if (!is_holdout) {
        if (s->updates_since_check==SIZE_MAX) { *update=result; return GF_OVERFLOW; }
        result.learning_rate=s->config.learning_rate;
        if (s->page_hinkley || s->adwin) {
            status=gf_event_drift_rate(&s->drift_state,&s->drift_config,s->config.learning_rate,&result.learning_rate);
            if (status!=GF_OK) { *update=result; return status; }
        }
        status=gf_event_replay_train(s->replay,id,s->shadow,s->optimizer,s->config.replay_batch,
                                      s->config.steps,result.learning_rate,&result.loss,train_scratch,train_count);
        if (status!=GF_OK) { *update=result; return status; }
        ++s->updates_since_check;
        if (s->page_hinkley || s->adwin) {
            status=gf_event_drift_completed(&s->drift_state,&s->drift_config);
            if (status!=GF_OK) { *update=result; return status; }
        }
        if (s->config.publish_every && s->updates_since_check>=s->config.publish_every) {
            status=gf_service_publish(s,score_scratch,score_count,&guard);
            if (status!=GF_OK) { *update=result; return status; }
            result.published=guard.published; result.rolled_back=!guard.published;
            result.candidate_score=guard.candidate_score; result.live_score=guard.live_score;
        }
    }
    result.version=s->version; *update=result; return GF_OK;
}
