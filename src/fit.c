/* SPDX-License-Identifier: Apache-2.0 */
#include "nn_internal.h"
#include <string.h>

gf_status gf_dense_fit_workspace(const gf_dense_network *net, size_t rows,
                                 size_t batch, size_t *count) {
    size_t pred,train,params,d,o,each; gf_status status;
    if (!rows || !batch || !count) return GF_INVALID_ARGUMENT;
    status=gf_dense_requirements(net,&pred,&train); if (status!=GF_OK) return status;
    d=net->layers[0].inputs; o=net->layers[net->count-1].outputs; params=train-2*pred;
    if (batch>rows) batch=rows;
    if (d>SIZE_MAX-o) return GF_OVERFLOW;
    each=d+o;
    if (batch>SIZE_MAX/each || train>SIZE_MAX-pred || train+pred>SIZE_MAX-params ||
        batch*each>SIZE_MAX-train-pred-params) return GF_OVERFLOW;
    *count=train+pred+params+batch*each;
    if (*count>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    return GF_OK;
}
static void checkpoint(gf_dense_network *net, double *data, int restore) {
    size_t i,offset=0;
    for (i=0;i<net->count;++i) {
        gf_dense_layer *l=net->layers+i; size_t w=l->inputs*l->outputs;
        if (restore) { memcpy(l->weights,data+offset,w*sizeof(double)); memcpy(l->biases,data+offset+w,l->outputs*sizeof(double)); }
        else { memcpy(data+offset,l->weights,w*sizeof(double)); memcpy(data+offset+w,l->biases,l->outputs*sizeof(double)); }
        offset+=w+l->outputs;
        if (l->gain) {
            if (restore) { memcpy(l->gain,data+offset,l->outputs*sizeof(double)); memcpy(l->shift,data+offset+l->outputs,l->outputs*sizeof(double)); }
            else { memcpy(data+offset,l->gain,l->outputs*sizeof(double)); memcpy(data+offset+l->outputs,l->shift,l->outputs*sizeof(double)); }
            offset+=2*l->outputs;
        }
    }
}
/* The sums of gf_dense_loss and gf_dense_loss_weighted, in the same order. */
static gf_status shared_loss(const gf_dense_network *net, const double *x, const double *y, const double *weights, size_t rows,
                             const gf_parallel *parallel, double *outputs, double *scratch, double *loss) {
    size_t i,j,r,d=net->layers[0].inputs,o=net->layers[net->count-1].outputs; double total=0,sum=0; int softmax=net->layers[net->count-1].activation==GF_SOFTMAX; gf_status status;
    if (weights) for (i=0;i<rows;++i) sum+=weights[i];
    for (i=0;i<rows;i+=r) {
        r=rows-i<GF_NN_OUTPUT_ROWS ? rows-i : GF_NN_OUTPUT_ROWS; status=gf_nn_outputs(net,x+i*d,r,parallel,outputs,scratch); if (status!=GF_OK) return status;
        for (j=0;j<r;++j) {
            double one=0,*to=sum>0 ? &one : &total; size_t k;
            for (k=0;k<o;++k) { double p=outputs[j*o+k],t=y[(i+j)*o+k],diff=p-t; if (!isfinite(t)) return GF_INVALID_ARGUMENT; if (!softmax) *to+=.5*diff*diff; else if (t>0) *to-=t*log(p>1e-15 ? p : 1e-15); }
            if (sum>0) total+=one*weights[i+j];
        }
    }
    if (!isfinite(total)) return GF_OVERFLOW;
    *loss=total/(sum>0 ? sum : (double)rows); return GF_OK;
}
static gf_status fit(gf_dense_network *net, const double *x, const double *y, size_t rows,
                     const double *vx, const double *vy, size_t vr, const gf_fit_config *cfg,
                     gf_optimizer *opt, const gf_fit_hooks *hooks, const double *weights,
                     const double *val_weights, double *batch_weights, size_t weight_capacity, gf_random *stream, gf_fit_report *report,
                     double *scratch, size_t ns, size_t *indices, size_t ni) {
    size_t needed,pred,train,params,d,o,batch,i,j,epoch,since=0,shared=0; const gf_parallel *parallel=NULL; double *best,*bx,*by;
    double best_loss=INFINITY,weight_sum=0; gf_random rng; gf_status status; gf_fit_report r;
    if (!x || !y || !cfg || !opt || !report || !scratch || !indices || !rows || !cfg->epochs || !cfg->batch_size ||
        !isfinite(cfg->learning_rate) || cfg->learning_rate<=0 || !isfinite(cfg->min_delta) || cfg->min_delta<0 ||
        !isfinite(cfg->dropout) || cfg->dropout<0 || cfg->dropout>=1 ||
        cfg->schedule<GF_RATE_CONSTANT || cfg->schedule>GF_RATE_COSINE ||
        (cfg->schedule==GF_RATE_STEP && (!cfg->step_every || !isfinite(cfg->step_factor) || cfg->step_factor<=0)) ||
        (vr && (!vx || !vy)) || (cfg->patience && !vr)) return GF_INVALID_ARGUMENT;
    status=gf_dense_fit_workspace(net,rows,cfg->batch_size,&needed); if (status!=GF_OK) return status;
    status=gf_dense_requirements(net,&pred,&train); if (status!=GF_OK) return status;
    if (gf_parallel_workers(cfg->parallel)>1) {
        parallel=cfg->parallel; status=gf_fit_workspace(net,rows,cfg->batch_size,net->layers[net->count-1].outputs,parallel,&needed); if (status!=GF_OK) return status;
        status=gf_nn_step_size(net,cfg->batch_size<rows ? cfg->batch_size : rows,&shared); if (status!=GF_OK) return status;
    }
    if (ni<rows || ns<needed) return GF_BUFFER_TOO_SMALL;
    d=net->layers[0].inputs; o=net->layers[net->count-1].outputs; params=train-2*pred;
    if (rows>SIZE_MAX/d || rows>SIZE_MAX/o || vr>SIZE_MAX/d || vr>SIZE_MAX/o ||
        rows>SIZE_MAX/sizeof(size_t) || rows*d>SIZE_MAX/sizeof(double) || rows*o>SIZE_MAX/sizeof(double) ||
        vr*d>SIZE_MAX/sizeof(double) || vr*o>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    batch=cfg->batch_size<rows ? cfg->batch_size : rows;
    if (weights) {
        if (!batch_weights || weight_capacity<batch) return GF_BUFFER_TOO_SMALL;
        for (i=0;i<rows;++i) {
            if (!isfinite(weights[i]) || weights[i]<0) return GF_INVALID_ARGUMENT;
            weight_sum+=weights[i];
        }
        if (!isfinite(weight_sum)) return GF_OVERFLOW;
        if (weight_sum==0) return GF_INVALID_ARGUMENT;
    }
    if (val_weights) {
        double sum=0;
        for (i=0;i<vr;++i) {
            if (!isfinite(val_weights[i]) || val_weights[i]<0) return GF_INVALID_ARGUMENT;
            sum+=val_weights[i];
        }
        if (!isfinite(sum)) return GF_OVERFLOW;
    }
    best=scratch+(shared ? shared : train+pred); bx=best+params; by=bx+batch*d; if (stream) rng=*stream; else gf_random_init(&rng,cfg->seed);
    memset(&r,0,sizeof r); r.best_loss=INFINITY; r.stop=GF_FIT_EPOCHS; r.has_validation=vr>0;
    for (epoch=0;epoch<cfg->epochs;++epoch) {
        double lr=cfg->learning_rate, total=0,monitored;
        if (cfg->schedule==GF_RATE_STEP) lr*=pow(cfg->step_factor,(double)(epoch/cfg->step_every));
        else if (cfg->schedule==GF_RATE_COSINE) lr*=.5*(1+cos(3.14159265358979323846*(double)epoch/(double)cfg->epochs));
        if (!isfinite(lr) || lr<=0) return GF_OVERFLOW;
        gf_random_permutation(&rng,indices,rows);
        for (i=0;i<rows;) {
            size_t take=rows-i<batch ? rows-i : batch; double loss;
            if (hooks && hooks->cancelled && hooks->cancelled(hooks->user)) { *report=r; return GF_CANCELLED; }
            for (j=0;j<take;++j) {
                memcpy(bx+j*d,x+indices[i+j]*d,d*sizeof(double));
                memcpy(by+j*o,y+indices[i+j]*o,o*sizeof(double));
                if (weights) batch_weights[j]=(weights[indices[i+j]]/weight_sum)*(double)rows;
            }
            if (gf_nn_worth(net,take,parallel)) {
                gf_nn_step step; memset(&step,0,sizeof step); step.net=net; step.inputs=bx; step.batch=take; step.targets=by; step.weights=weights ? batch_weights : NULL;
                step.rate=lr; step.dropout=cfg->dropout; step.random=&rng; step.optimizer=opt; step.parallel=parallel; status=gf_nn_step_run(&step,&loss,scratch,shared);
            } else if (weights && cfg->dropout>0)
                status=gf_dense_train_weighted_dropout(net,bx,take*d,by,take*o,batch_weights,take,take,lr,cfg->dropout,&rng,opt,&loss,scratch,train+pred);
            else if (weights)
                status=gf_dense_train_weighted(net,bx,take*d,by,take*o,batch_weights,take,take,lr,opt,&loss,scratch,train);
            else if (cfg->dropout>0)
                status=gf_dense_train_dropout(net,bx,take*d,by,take*o,take,lr,cfg->dropout,&rng,opt,&loss,scratch,train+pred);
            else status=gf_dense_train_with(net,bx,take*d,by,take*o,take,lr,opt,&loss,scratch,train);
            if (status==GF_OVERFLOW && epoch) { r.stop=GF_FIT_DIVERGED; break; }
            if (status!=GF_OK) return status;
            total+=loss*(double)take; i+=take;
        }
        if (r.stop==GF_FIT_DIVERGED) break;
        r.last_train_loss=total/(double)rows;
        r.last_learning_rate=lr;
        monitored=r.last_train_loss;
        if (vr) {
            if (parallel) status=shared_loss(net,vx,vy,val_weights,vr,parallel,by+batch*o,by+(batch+GF_NN_OUTPUT_ROWS)*o,&r.last_validation_loss);
            else if (val_weights) status=gf_dense_loss_weighted(net,vx,vr*d,vy,vr*o,val_weights,vr,vr,&r.last_validation_loss,scratch,pred);
            else status=gf_dense_loss(net,vx,vr*d,vy,vr*o,vr,&r.last_validation_loss,scratch,pred);
            if (status==GF_OVERFLOW && epoch) { r.stop=GF_FIT_DIVERGED; break; }
            if (status!=GF_OK) return status;
            monitored=r.last_validation_loss;
        }
        if (!isfinite(monitored)) { if (!epoch) return GF_OVERFLOW; r.stop=GF_FIT_DIVERGED; break; }
        if (monitored<best_loss-cfg->min_delta) {
            best_loss=monitored; r.best_loss=monitored; r.best_epoch=epoch; since=0;
            if (vr) checkpoint(net,best,0);
        } else ++since;
        r.epochs_completed=epoch+1;
        if (hooks && hooks->on_epoch && !hooks->on_epoch(&r,hooks->user)) { r.stop=GF_FIT_CALLBACK; break; }
        if (cfg->patience && since>=cfg->patience) { r.stop=GF_FIT_PATIENCE; break; }
    }
    if (vr) checkpoint(net,best,1);
    if (stream) *stream=rng;
    *report=r; return GF_OK;
}
gf_status gf_dense_fit(gf_dense_network *net, const double *x, const double *y, size_t rows,
                       const double *vx, const double *vy, size_t vr, const gf_fit_config *cfg,
                       gf_optimizer *opt, gf_fit_report *report, double *scratch, size_t ns,
                       size_t *indices, size_t ni) {
    return fit(net,x,y,rows,vx,vy,vr,cfg,opt,NULL,NULL,NULL,NULL,0,NULL,report,scratch,ns,indices,ni);
}
gf_status gf_dense_fit_with_hooks(gf_dense_network *net, const double *x, const double *y, size_t rows,
                                  const double *vx, const double *vy, size_t vr, const gf_fit_config *cfg,
                                  gf_optimizer *opt, const gf_fit_hooks *hooks, gf_fit_report *report,
                                  double *scratch, size_t ns, size_t *indices, size_t ni) {
    return fit(net,x,y,rows,vx,vy,vr,cfg,opt,hooks,NULL,NULL,NULL,0,NULL,report,scratch,ns,indices,ni);
}
gf_status gf_dense_fit_random(gf_dense_network *net, const double *x, const double *y, size_t rows,
                              const double *vx, const double *vy, size_t vr, const gf_fit_config *cfg,
                              gf_optimizer *opt, const gf_fit_hooks *hooks, gf_random *random, gf_fit_report *report,
                              double *scratch, size_t ns, size_t *indices, size_t ni) {
    return random ? fit(net,x,y,rows,vx,vy,vr,cfg,opt,hooks,NULL,NULL,NULL,0,random,report,scratch,ns,indices,ni) : GF_INVALID_ARGUMENT;
}
gf_status gf_dense_fit_weighted(gf_dense_network *net, const double *x, const double *y,
                                const double *weights, size_t nw, size_t rows,
                                const double *vx, const double *vy, const double *val_weights,
                                size_t nvw, size_t vr, const gf_fit_config *cfg, gf_optimizer *opt,
                                const gf_fit_hooks *hooks, gf_fit_report *report, double *scratch,
                                size_t ns, size_t *indices, size_t ni, double *batch_weights, size_t nbw) {
    if (!weights || (!val_weights && nvw)) return GF_INVALID_ARGUMENT;
    if (nw!=rows || (val_weights && nvw!=vr)) return GF_DIMENSION_MISMATCH;
    return fit(net,x,y,rows,vx,vy,vr,cfg,opt,hooks,weights,val_weights,batch_weights,nbw,NULL,report,scratch,ns,indices,ni);
}
gf_status gf_dense_fit_weighted_random(gf_dense_network *net, const double *x, const double *y, const double *weights, size_t rows,
                                       const double *vx, const double *vy, const double *val_weights, size_t vr,
                                       const gf_fit_config *cfg, gf_optimizer *opt, const gf_fit_hooks *hooks, gf_random *random,
                                       gf_fit_report *report, double *scratch, size_t ns, size_t *indices, size_t ni, double *batch_weights, size_t nbw) {
    return random ? fit(net,x,y,rows,vx,vy,vr,cfg,opt,hooks,weights,val_weights,batch_weights,nbw,random,report,scratch,ns,indices,ni) : GF_INVALID_ARGUMENT;
}
