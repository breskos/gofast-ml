/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/loss.h"
#include <math.h>
#include <string.h>

static uint64_t fit_random(uint64_t *state) {
    uint64_t z=(*state+=UINT64_C(0x9e3779b97f4a7c15));
    z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9); z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb);
    return z^(z>>31);
}
static gf_status sizes(const gf_dense_network *net,size_t rows,size_t batch,size_t targets,
                       size_t *total,size_t *worker,size_t *params) {
    size_t pred,train,d,o,sum,each; gf_status status;
    if (!rows || !batch || !targets) return GF_INVALID_ARGUMENT;
    status=gf_dense_requirements(net,&pred,&train); if (status!=GF_OK) return status;
    status=gf_dense_custom_workspace(net,worker); if (status!=GF_OK) return status;
    d=net->layers[0].inputs; o=net->layers[net->count-1].outputs; *params=train-2*pred;
    if (batch>rows) batch=rows;
    if (d>SIZE_MAX-targets || d+targets>SIZE_MAX-1 || o>SIZE_MAX/2) return GF_OVERFLOW;
    each=d+targets+1;
    if (batch>SIZE_MAX/each || *worker>SIZE_MAX-*params) return GF_OVERFLOW;
    sum=*worker+*params;
    if (batch*each>SIZE_MAX-sum) return GF_OVERFLOW;
    sum+=batch*each;
    if (2*o>SIZE_MAX-sum || sum+2*o>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    *total=sum+2*o; return GF_OK;
}
gf_status gf_regression_fit_workspace(const gf_dense_network *net,size_t rows,size_t batch,size_t targets,size_t *out) {
    size_t total,worker,params; gf_status status;
    if (!out) return GF_INVALID_ARGUMENT;
    status=sizes(net,rows,batch,targets,&total,&worker,&params); if (status!=GF_OK) return status;
    *out=total; return GF_OK;
}
static void save_parameters(gf_dense_network *net,double *storage,int restore) {
    size_t i,offset=0;
    for (i=0;i<net->count;++i) {
        gf_dense_layer *layer=net->layers+i; size_t nw=layer->inputs*layer->outputs,nb=layer->outputs;
        if (restore) { memcpy(layer->weights,storage+offset,nw*sizeof(double)); memcpy(layer->biases,storage+offset+nw,nb*sizeof(double)); }
        else { memcpy(storage+offset,layer->weights,nw*sizeof(double)); memcpy(storage+offset+nw,layer->biases,nb*sizeof(double)); }
        offset+=nw+nb;
        if (layer->gain) {
            if (restore) { memcpy(layer->gain,storage+offset,nb*sizeof(double)); memcpy(layer->shift,storage+offset+nb,nb*sizeof(double)); }
            else { memcpy(storage+offset,layer->gain,nb*sizeof(double)); memcpy(storage+offset+nb,layer->shift,nb*sizeof(double)); }
            offset+=2*nb;
        }
    }
}
static gf_status regression_validation(const gf_dense_network *net,const gf_regression_loss_config *config,
                                        const double *x,const double *y,const double *weights,size_t rows,size_t nt,
                                        double *output,double *gradient,double *work,size_t work_count,double *result) {
    size_t i,d=net->layers[0].inputs,o=net->layers[net->count-1].outputs; double sum=0,wsum=0,unweighted=0;
    for (i=0;i<rows;++i) {
        double loss,w=weights?weights[i]:1; gf_status status;
        status=gf_dense_predict(net,x+i*d,d,output,o,work,work_count); if (status!=GF_OK) return status;
        status=gf_regression_loss_evaluate(config,output,o,y+i*nt,nt,gradient,o,&loss); if (status!=GF_OK) return status;
        sum+=w*loss; wsum+=w; unweighted+=loss;
        if (!isfinite(sum) || !isfinite(wsum) || !isfinite(unweighted)) return GF_OVERFLOW;
    }
    *result=wsum?sum/wsum:unweighted/(double)rows; return GF_OK;
}
gf_status gf_regression_fit(gf_dense_network *net,const gf_regression_loss_config *loss_config,
                             const double *x,const double *y,const double *weights,size_t rows,size_t nt,
                             const double *vx,const double *vy,const double *vw,size_t vr,
                             const gf_fit_config *cfg,gf_optimizer *optimizer,const gf_fit_hooks *hooks,
                             gf_fit_report *report,double *scratch,size_t ns,size_t *indices,size_t ni) {
    size_t needed,worker,params,pred,train,d,o,batch,i,j,epoch,since=0;
    double *best,*bx,*by,*bw,*out,*gradient,weight_sum=0,best_loss=INFINITY;
    uint64_t rng; gf_status status; gf_fit_report r; gf_regression_loss_context context;
    if (!x || !y || !loss_config || !cfg || !optimizer || !report || !scratch || !indices || !rows || !nt ||
        !cfg->epochs || !cfg->batch_size || !isfinite(cfg->learning_rate) || cfg->learning_rate<=0 ||
        !isfinite(cfg->min_delta) || cfg->min_delta<0 || cfg->dropout!=0 ||
        cfg->schedule<GF_RATE_CONSTANT || cfg->schedule>GF_RATE_COSINE ||
        (cfg->schedule==GF_RATE_STEP && (!cfg->step_every || !isfinite(cfg->step_factor) || cfg->step_factor<=0)) ||
        (vr && (!vx || !vy)) || (!vr && vw) || (cfg->patience && !vr)) return GF_INVALID_ARGUMENT;
    status=sizes(net,rows,cfg->batch_size,nt,&needed,&worker,&params); if (status!=GF_OK) return status;
    if (ns<needed || ni<rows) return GF_BUFFER_TOO_SMALL;
    status=gf_dense_requirements(net,&pred,&train); if (status!=GF_OK) return status;
    d=net->layers[0].inputs; o=net->layers[net->count-1].outputs;
    if (rows>SIZE_MAX/d || rows>SIZE_MAX/nt || vr>SIZE_MAX/d || vr>SIZE_MAX/nt ||
        rows*d>SIZE_MAX/sizeof(double) || rows*nt>SIZE_MAX/sizeof(double) ||
        vr*d>SIZE_MAX/sizeof(double) || vr*nt>SIZE_MAX/sizeof(double) || rows>SIZE_MAX/sizeof(size_t)) return GF_OVERFLOW;
    batch=cfg->batch_size<rows?cfg->batch_size:rows;
    for (i=0;i<rows;++i) { double w=weights?weights[i]:1; if (!isfinite(w) || w<0) return GF_INVALID_ARGUMENT; weight_sum+=w; }
    if (!isfinite(weight_sum)) return GF_OVERFLOW;
    if (weight_sum==0) return GF_INVALID_ARGUMENT;
    for (i=0;i<vr;++i) if (vw && (!isfinite(vw[i]) || vw[i]<0)) return GF_INVALID_ARGUMENT;
    best=scratch+worker; bx=best+params; by=bx+batch*d; bw=by+batch*nt; out=bw+batch; gradient=out+o;
    /* Validate loss shape and parameters before training without changing model. */
    status=gf_dense_predict(net,x,d,out,o,scratch,worker); if (status!=GF_OK) return status;
    { double l; status=gf_regression_loss_evaluate(loss_config,out,o,y,nt,gradient,o,&l); if (status!=GF_OK) return status; }
    context.loss=*loss_config; context.activation=net->layers[net->count-1].activation;
    context.targets_per_row=nt; context.weights=weights?bw:NULL; rng=cfg->seed;
    memset(&r,0,sizeof r); r.best_loss=INFINITY; r.stop=GF_FIT_EPOCHS; r.has_validation=vr>0;
    for (epoch=0;epoch<cfg->epochs;++epoch) {
        double rate=cfg->learning_rate,total=0,monitored;
        if (cfg->schedule==GF_RATE_STEP) rate*=pow(cfg->step_factor,(double)(epoch/cfg->step_every));
        else if (cfg->schedule==GF_RATE_COSINE) rate*=.5*(1+cos(3.14159265358979323846*(double)epoch/(double)cfg->epochs));
        if (!isfinite(rate) || rate<=0) return GF_OVERFLOW;
        for (i=0;i<rows;++i) indices[i]=i;
        for (i=rows;i>1;--i) { size_t k=(size_t)(fit_random(&rng)%i),v=indices[i-1]; indices[i-1]=indices[k]; indices[k]=v; }
        for (i=0;i<rows;) {
            size_t take=rows-i<batch?rows-i:batch; double loss;
            if (hooks && hooks->cancelled && hooks->cancelled(hooks->user)) { *report=r; return GF_CANCELLED; }
            for (j=0;j<take;++j) {
                memcpy(bx+j*d,x+indices[i+j]*d,d*sizeof(double)); memcpy(by+j*nt,y+indices[i+j]*nt,nt*sizeof(double));
                if (weights) bw[j]=(weights[indices[i+j]]/weight_sum)*(double)rows;
            }
            context.targets=by; context.rows=take; context.weight_count=weights?take:0;
            status=gf_dense_train_custom(net,bx,take*d,take,rate,optimizer,gf_regression_loss_gradient,&context,&loss,scratch,worker);
            if (status!=GF_OK) return status;
            total+=loss*(double)take; if (!isfinite(total)) return GF_OVERFLOW; i+=take;
        }
        r.last_train_loss=total/(double)rows; r.last_learning_rate=rate; monitored=r.last_train_loss;
        if (vr) {
            status=regression_validation(net,loss_config,vx,vy,vw,vr,nt,out,gradient,scratch,worker,&r.last_validation_loss);
            if (status!=GF_OK) return status;
            monitored=r.last_validation_loss;
        }
        if (!isfinite(monitored)) return GF_OVERFLOW;
        if (monitored<best_loss-cfg->min_delta) {
            best_loss=monitored; r.best_loss=monitored; r.best_epoch=epoch; since=0;
            if (vr) save_parameters(net,best,0);
        } else ++since;
        r.epochs_completed=epoch+1;
        if (hooks && hooks->on_epoch && !hooks->on_epoch(&r,hooks->user)) { r.stop=GF_FIT_CALLBACK; break; }
        if (cfg->patience && since>=cfg->patience) { r.stop=GF_FIT_PATIENCE; break; }
    }
    if (vr) save_parameters(net,best,1);
    *report=r; return GF_OK;
}
