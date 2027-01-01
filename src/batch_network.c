/* SPDX-License-Identifier: Apache-2.0 */
#include "nn_internal.h"
#include <string.h>
#define MAX_TASKS 64

typedef struct { size_t activations, input_grad, gradients, parameters, total; } batch_layout;
static gf_status layout(const gf_batch_network *bn,size_t rows,size_t *offsets,batch_layout *out) {
    size_t i,a,train,act=0,cursor,parameters=0,n;
    gf_status status;
    if (!bn || !bn->network || !bn->layers || !rows || rows<2 || !out) return GF_INVALID_ARGUMENT;
    status=gf_dense_requirements(bn->network,&a,&train); if (status!=GF_OK) return status;
    n=bn->network->count;
    if (bn->count!=n || n>SIZE_MAX/4 || 4*n>SIZE_MAX/sizeof(size_t)) return GF_DIMENSION_MISMATCH;
    for (i=0;i<n;++i) {
        const gf_dense_layer *layer=&bn->network->layers[i]; const gf_batch_layer *norm=&bn->layers[i];
        size_t nw=layer->inputs*layer->outputs,par=nw+layer->outputs;
        if (layer->gain || layer->shift || (norm->normalize_inputs!=0 && norm->normalize_inputs!=1) ||
            !isfinite(norm->dropout) || norm->dropout<0 || norm->dropout>=1 || (i+1==n && norm->dropout!=0))
            return GF_INVALID_ARGUMENT;
        if (norm->state) {
            size_t dim=norm->normalize_inputs?layer->inputs:layer->outputs;
            if (norm->state->dimensions!=dim || (!norm->normalize_inputs && i+1==n)) return GF_DIMENSION_MISMATCH;
            if (dim>(SIZE_MAX-par)/2) return GF_OVERFLOW;
            par+=2*dim;
        }
        if (par>SIZE_MAX-parameters || rows>SIZE_MAX/layer->outputs || rows*layer->outputs>SIZE_MAX-act) return GF_OVERFLOW;
        parameters+=par;
        if (offsets) offsets[i]=act;
        act+=rows*layer->outputs;
    }
    if (act>SIZE_MAX/2) return GF_OVERFLOW;
    cursor=2*act;
    for (i=0;i<n;++i) {
        const gf_dense_layer *layer=&bn->network->layers[i]; const gf_batch_layer *norm=&bn->layers[i];
        if (offsets) { offsets[n+i]=SIZE_MAX; offsets[2*n+i]=SIZE_MAX; offsets[3*n+i]=SIZE_MAX; }
        if (norm->state) {
            size_t dim=norm->state->dimensions,need;
            status=gf_batchnorm_workspace(rows,dim,&need); if (status!=GF_OK) return status;
            if (norm->normalize_inputs) {
                if (rows>SIZE_MAX/layer->inputs || rows*layer->inputs>SIZE_MAX-cursor) return GF_OVERFLOW;
                if (offsets) offsets[n+i]=cursor;
                cursor+=rows*layer->inputs;
            }
            if (need>SIZE_MAX-cursor) return GF_OVERFLOW;
            if (offsets) offsets[2*n+i]=cursor;
            cursor+=need;
        }
        if (norm->dropout>0) {
            if (rows>SIZE_MAX/layer->outputs || rows*layer->outputs>SIZE_MAX-cursor) return GF_OVERFLOW;
            if (offsets) offsets[3*n+i]=cursor;
            cursor+=rows*layer->outputs;
        }
    }
    if (rows>SIZE_MAX/bn->network->layers[0].inputs || rows*bn->network->layers[0].inputs>SIZE_MAX-cursor) return GF_OVERFLOW;
    out->activations=act; out->input_grad=cursor;
    cursor+=rows*bn->network->layers[0].inputs; out->gradients=cursor; out->parameters=parameters;
    if (parameters>SIZE_MAX-cursor || cursor+parameters>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    out->total=cursor+parameters; return GF_OK;
}
gf_status gf_batch_network_workspace(const gf_batch_network *network,size_t rows,
                                      size_t *scratch_doubles,size_t *offset_count,size_t *cache_count) {
    batch_layout l; gf_status status;
    if (!scratch_doubles || !offset_count || !cache_count) return GF_INVALID_ARGUMENT;
    status=layout(network,rows,NULL,&l); if (status!=GF_OK) return status;
    *scratch_doubles=l.total; *offset_count=4*network->count; *cache_count=network->count; return GF_OK;
}
gf_status gf_batch_network_parameter_count(const gf_batch_network *network,size_t *parameters) {
    batch_layout l; gf_status status;
    if (!parameters) return GF_INVALID_ARGUMENT;
    status=layout(network,2,NULL,&l); if (status!=GF_OK) return status;
    *parameters=l.parameters; return GF_OK;
}
static gf_status activation(double *values,size_t rows,size_t width,gf_activation kind) {
    size_t i,j;
    for (i=0;i<rows;++i) {
        double *row=values+i*width;
        if (kind==GF_SOFTMAX) {
            double max=row[0],sum=0;
            for (j=1;j<width;++j) if (row[j]>max) max=row[j];
            for (j=0;j<width;++j) { row[j]=exp(row[j]-max); sum+=row[j]; }
            if (!isfinite(sum) || sum<=0) return GF_OVERFLOW;
            for (j=0;j<width;++j) row[j]/=sum;
        } else for (j=0;j<width;++j) {
            if (kind==GF_SIGMOID) row[j]=1/(1+exp(-row[j]));
            else if (kind==GF_TANH) row[j]=tanh(row[j]);
            else if (kind==GF_RELU && row[j]<0) row[j]=0;
            if (!isfinite(row[j])) return GF_OVERFLOW;
        }
    }
    return GF_OK;
}
gf_status gf_batch_network_predict_workspace(const gf_batch_network *network,size_t *count) {
    batch_layout l; size_t i,width=0; gf_status status;
    if (!count) return GF_INVALID_ARGUMENT;
    status=layout(network,2,NULL,&l); if (status!=GF_OK) return status;
    for (i=0;i<network->count;++i) {
        const gf_dense_layer *layer=&network->network->layers[i];
        if (layer->inputs>width) width=layer->inputs;
        if (layer->outputs>width) width=layer->outputs;
    }
    if (width>SIZE_MAX/3 || 3*width>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    *count=3*width; return GF_OK;
}
gf_status gf_batch_network_predict(const gf_batch_network *bn,const double *input,size_t ni,
                                    double *output,size_t no,double *scratch,size_t ns) {
    size_t needed,width,i,j,k; const double *previous=input; gf_status status;
    if (!input || !output || !scratch) return GF_INVALID_ARGUMENT;
    status=gf_batch_network_predict_workspace(bn,&needed); if (status!=GF_OK) return status;
    if (ni!=bn->network->layers[0].inputs || no!=bn->network->layers[bn->count-1].outputs) return GF_DIMENSION_MISMATCH;
    if (ns<needed) return GF_BUFFER_TOO_SMALL;
    for (i=0;i<ni;++i) if (!isfinite(input[i])) return GF_INVALID_ARGUMENT;
    width=needed/3;
    for (i=0;i<bn->count;++i) {
        const gf_dense_layer *layer=&bn->network->layers[i]; const gf_batch_layer *norm=&bn->layers[i];
        double *out=scratch+(i%2)*width;
        if (norm->state && norm->normalize_inputs) {
            double *normalized=scratch+2*width;
            status=gf_batchnorm_infer(norm->state,previous,layer->inputs,normalized,layer->inputs);
            if (status!=GF_OK) return status;
            previous=normalized;
        }
        for (j=0;j<layer->outputs;++j) {
            double value=layer->biases[j];
            for (k=0;k<layer->inputs;++k) value+=layer->weights[j*layer->inputs+k]*previous[k];
            if (!isfinite(value)) return GF_OVERFLOW;
            out[j]=value;
        }
        if (norm->state && !norm->normalize_inputs) {
            status=gf_batchnorm_infer(norm->state,out,layer->outputs,out,layer->outputs); if (status!=GF_OK) return status;
        }
        status=activation(out,1,layer->outputs,layer->activation); if (status!=GF_OK) return status;
        previous=out;
    }
    memcpy(output,previous,no*sizeof(*output)); return GF_OK;
}
gf_status gf_batch_network_fold_workspace(const gf_batch_network *bn,size_t *layer_count,size_t *parameters) {
    batch_layout l; size_t i,total=0; gf_status status;
    if (!layer_count || !parameters) return GF_INVALID_ARGUMENT;
    status=layout(bn,2,NULL,&l); if (status!=GF_OK) return status;
    for (i=0;i<bn->count;++i) {
        const gf_dense_layer *layer=&bn->network->layers[i]; size_t nw=layer->inputs*layer->outputs;
        if (nw>SIZE_MAX-layer->outputs || total>SIZE_MAX-nw-layer->outputs) return GF_OVERFLOW;
        total+=nw+layer->outputs;
    }
    if (total>SIZE_MAX/sizeof(double) || bn->count>SIZE_MAX/sizeof(gf_dense_layer)) return GF_OVERFLOW;
    *layer_count=bn->count; *parameters=total; return GF_OK;
}
gf_status gf_batch_network_fold(const gf_batch_network *bn,gf_dense_network *output,
                                 gf_dense_layer *layers,size_t layer_capacity,double *parameters,size_t parameter_capacity) {
    size_t count,needed,i,j,used=0; gf_dense_network result; gf_status status;
    if (!output || !layers || !parameters) return GF_INVALID_ARGUMENT;
    status=gf_batch_network_fold_workspace(bn,&count,&needed); if (status!=GF_OK) return status;
    if (layer_capacity<count || parameter_capacity<needed) return GF_BUFFER_TOO_SMALL;
    for (i=0;i<count;++i) {
        const gf_dense_layer *source=&bn->network->layers[i]; const gf_batch_layer *setting=&bn->layers[i];
        size_t nw=source->inputs*source->outputs; gf_dense_layer layer;
        layer.inputs=source->inputs; layer.outputs=source->outputs; layer.activation=source->activation;
        layer.weights=parameters+used; layer.biases=layer.weights+nw; layer.gain=NULL; layer.shift=NULL;
        if (setting->state) {
            status=gf_batchnorm_fold(setting->state,source,setting->normalize_inputs,&layer);
            if (status!=GF_OK) return status;
        } else {
            for (j=0;j<nw;++j) if (!isfinite(source->weights[j])) return GF_INVALID_ARGUMENT;
            for (j=0;j<source->outputs;++j) if (!isfinite(source->biases[j])) return GF_INVALID_ARGUMENT;
            memcpy(layer.weights,source->weights,nw*sizeof(double));
            memcpy(layer.biases,source->biases,source->outputs*sizeof(double));
        }
        layers[i]=layer; used+=nw+source->outputs;
    }
    result.layers=layers; result.count=count; *output=result; return GF_OK;
}
/* The parts of a step that several threads share, layer by layer. Every task
 * has some of the rows, or some of the outputs over all rows in their order. */
typedef enum { FORWARD, GRADIENTS, BACKWARD, CHANGE } part;
typedef struct {
    part what; gf_dense_layer *layer; size_t rows,count,tasks,at; const double *input; double *out,*previous,*gradients;
    gf_optimizer *optimizer; double scale,rate,c1,c2; int commit; gf_status states[MAX_TASKS];
} layer_job;
static void layer_task(void *context,size_t index,size_t worker) {
    layer_job *w=(layer_job *)context; gf_dense_layer *l=w->layer; size_t i,j,k,lo=index*w->count/w->tasks,hi=(index+1)*w->count/w->tasks,n=l->inputs,m=l->outputs; (void)worker;
    w->states[index]=GF_OK;
    switch (w->what) {
    case FORWARD:
        for (i=lo;i<hi;++i) for (j=0;j<m;++j) {
            double value=l->biases[j];
            for (k=0;k<n;++k) value+=l->weights[j*n+k]*w->input[i*n+k];
            if (!isfinite(value)) { w->states[index]=GF_OVERFLOW; return; }
            w->out[i*m+j]=value;
        }
        break;
    case GRADIENTS:
        for (j=lo;j<hi;++j) for (i=0;i<w->rows;++i) {
            double value=w->out[i*m+j],*row=w->gradients+j*n; const double *in=w->input+i*n;
            w->gradients[m*n+j]+=value; for (k=0;k<n;++k) row[k]+=value*in[k];
        }
        break;
    case BACKWARD:
        for (i=lo;i<hi;++i) {
            double *row=w->previous+i*n; memset(row,0,n*sizeof(*row));
            for (j=0;j<m;++j) { const double *weights=l->weights+j*n; double value=w->out[i*m+j]; for (k=0;k<n;++k) row[k]+=weights[k]*value; }
            for (k=0;k<n;++k) if (!isfinite(row[k])) { w->states[index]=GF_OVERFLOW; return; }
        }
        break;
    case CHANGE:
        for (j=lo*n;j<hi*n;++j) {
            w->states[index]=gf_nn_update(&l->weights[j],w->gradients[j]*w->scale,w->rate,w->optimizer?w->optimizer->weight_decay:0,w->optimizer,w->at+j,w->commit,w->c1,w->c2);
            if (w->states[index]!=GF_OK) return;
        }
    }
}
static gf_status share(layer_job *w,part what,const gf_parallel *parallel) {
    size_t i,workers=gf_parallel_workers(parallel); w->what=what; w->count=what==FORWARD || what==BACKWARD?w->rows:w->layer->outputs;
    w->tasks=workers<2?1:workers<MAX_TASKS/2?2*workers:MAX_TASKS; if (w->tasks>w->count) w->tasks=w->count;
    gf_parallel_run(parallel,w->tasks,layer_task,w); for (i=0;i<w->tasks;++i) if (w->states[i]!=GF_OK) return w->states[i];
    return GF_OK;
}
gf_status gf_batch_network_step(gf_batch_network *bn,const double *inputs,size_t ni,size_t rows,
                        double rate,gf_optimizer *optimizer,gf_dense_batch_loss_gradient callback,void *user,const gf_parallel *parallel,double *loss,
                        double *scratch,size_t ns,size_t *offsets,size_t no,gf_batchnorm_cache *caches,size_t nc) {
    size_t required,need_offsets,need_caches,n,i,j,k,row,po; batch_layout l; gf_status status;
    double total=0,*gradients,norm=0,gradient_scale; gf_random random; int dropout_used=0; layer_job job;
    if (!inputs || !callback || !loss || !scratch || !offsets || !caches || !isfinite(rate) || rate<=0) return GF_INVALID_ARGUMENT;
    status=gf_batch_network_workspace(bn,rows,&required,&need_offsets,&need_caches); if (status!=GF_OK) return status;
    n=bn->count; memset(&job,0,sizeof job); job.rows=rows; job.optimizer=optimizer; job.rate=rate; parallel=gf_nn_worth(bn->network,rows,parallel);
    random=bn->random;
    if (rows>SIZE_MAX/bn->network->layers[0].inputs || rows*bn->network->layers[0].inputs>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    if (ni!=rows*bn->network->layers[0].inputs) return GF_DIMENSION_MISMATCH;
    if (ns<required || no<need_offsets || nc<need_caches) return GF_BUFFER_TOO_SMALL;
    for (i=0;i<ni;++i) if (!isfinite(inputs[i])) return GF_INVALID_ARGUMENT;
    status=layout(bn,rows,offsets,&l); if (status!=GF_OK) return status;
    status=gf_nn_check_optimizer(optimizer,l.parameters); if (status!=GF_OK) return status;
    gradients=scratch+l.gradients; memset(gradients,0,l.parameters*sizeof(double));
    for (i=0;i<n;++i) {
        gf_dense_layer *layer=&bn->network->layers[i]; const gf_batch_layer *norm=&bn->layers[i];
        const double *input=i?scratch+offsets[i-1]:inputs; double *out=scratch+offsets[i];
        if (norm->state && norm->normalize_inputs) {
            double *normalized=scratch+offsets[n+i]; size_t count=rows*layer->inputs;
            status=gf_batchnorm_forward(norm->state,input,count,rows,1,normalized,count,&caches[i],
                                         scratch+offsets[2*n+i],ns-offsets[2*n+i]);
            if (status!=GF_OK) return status;
            input=normalized;
        }
        job.layer=layer; job.input=input; job.out=out; status=share(&job,FORWARD,parallel); if (status!=GF_OK) return status;
        if (norm->state && !norm->normalize_inputs) {
            size_t count=rows*layer->outputs;
            status=gf_batchnorm_forward(norm->state,out,count,rows,1,out,count,&caches[i],
                                         scratch+offsets[2*n+i],ns-offsets[2*n+i]);
            if (status!=GF_OK) return status;
        }
        status=activation(out,rows,layer->outputs,layer->activation); if (status!=GF_OK) return status;
        if (norm->dropout>0) {
            double *mask=scratch+offsets[3*n+i],keep=1/(1-norm->dropout);
            size_t count=rows*layer->outputs;
            dropout_used=1;
            for (j=0;j<count;++j) {
                mask[j]=gf_random_uniform(&random)>=norm->dropout?keep:0;
                out[j]*=mask[j]; if (!isfinite(out[j])) return GF_OVERFLOW;
            }
        }
    }
    {
        size_t outputs=bn->network->layers[n-1].outputs; double *dz=scratch+l.activations+offsets[n-1];
        memset(dz,0,rows*outputs*sizeof(double));
        status=callback(scratch+offsets[n-1],rows,outputs,dz,user,&total); if (status!=GF_OK) return status;
        if (!isfinite(total)) return GF_OVERFLOW;
        for (i=0;i<rows*outputs;++i) if (!isfinite(dz[i])) return GF_OVERFLOW;
    }
    po=l.parameters;
    for (i=n;i>0;--i) {
        size_t index=i-1; gf_dense_layer *layer=&bn->network->layers[index]; const gf_batch_layer *norm=&bn->layers[index];
        size_t nw=layer->inputs*layer->outputs,dim=norm->state?norm->state->dimensions:0;
        double *dz=scratch+l.activations+offsets[index];
        const double *layer_input=norm->state && norm->normalize_inputs?scratch+offsets[n+index]:(index?scratch+offsets[index-1]:inputs);
        double *previous=index?scratch+l.activations+offsets[index-1]:scratch+l.input_grad;
        po-=nw+layer->outputs+2*dim;
        if (norm->state && !norm->normalize_inputs) {
            status=gf_batchnorm_backward(norm->state,&caches[index],dz,rows*layer->outputs,dz,rows*layer->outputs,
                                          gradients+po+nw+layer->outputs,gradients+po+nw+layer->outputs+dim,dim);
            if (status!=GF_OK) return status;
        }
        job.layer=layer; job.input=layer_input; job.out=dz; job.previous=previous; job.gradients=gradients+po;
        status=share(&job,GRADIENTS,parallel); if (status!=GF_OK) return status;
        status=share(&job,BACKWARD,parallel); if (status!=GF_OK) return status;
        if (norm->state && norm->normalize_inputs) {
            status=gf_batchnorm_backward(norm->state,&caches[index],previous,rows*layer->inputs,previous,rows*layer->inputs,
                                          gradients+po+nw+layer->outputs,gradients+po+nw+layer->outputs+dim,dim);
            if (status!=GF_OK) return status;
        }
        if (index) for (row=0;row<rows;++row) for (k=0;k<layer->inputs;++k) {
            size_t at=row*layer->inputs+k;
            if (bn->layers[index-1].dropout>0) {
                double mask=scratch[offsets[3*n+index-1]+at];
                previous[at]=mask?previous[at]*gf_nn_derivative(bn->network->layers[index-1].activation,
                                                          scratch[offsets[index-1]+at]/mask)*mask:0;
            } else previous[at]*=gf_nn_derivative(bn->network->layers[index-1].activation,scratch[offsets[index-1]+at]);
            if (!isfinite(previous[at])) return GF_OVERFLOW;
        }
    }
    for (i=0;i<l.parameters;++i) { if (!isfinite(gradients[i])) return GF_OVERFLOW; norm+=gradients[i]*gradients[i]; }
    norm=sqrt(norm)/(double)rows; if (!isfinite(norm)) return GF_OVERFLOW;
    gradient_scale=1/(double)rows;
    if (optimizer && optimizer->clip_norm>0 && norm>optimizer->clip_norm) gradient_scale*=optimizer->clip_norm/norm;
    /* Preflight running statistics, then parameter changes, before committing. */
    for (i=0;i<n;++i) if (bn->layers[i].state) {
        gf_batchnorm *b=bn->layers[i].state; double m=b->config.momentum;
        if (b->steps==UINT64_MAX) return GF_OVERFLOW;
        for (j=0;j<b->dimensions;++j) {
            double mean=m*b->mean[j]+(1-m)*caches[i].mean[j];
            double variance=m*b->variance[j]+(1-m)*caches[i].variance[j];
            if (!isfinite(mean) || !isfinite(variance) || variance<0 || !isfinite(variance+b->config.epsilon)) return GF_OVERFLOW;
        }
    }
    gf_nn_adam_factors(optimizer,&job.c1,&job.c2); job.scale=gradient_scale;
    for (k=0;k<2;++k) {
        po=0;
        for (i=0;i<n;++i) {
            gf_dense_layer *layer=&bn->network->layers[i]; gf_batchnorm *b=bn->layers[i].state;
            size_t nw=layer->inputs*layer->outputs,dim=b?b->dimensions:0;
            job.layer=layer; job.gradients=gradients+po; job.at=po; job.commit=(int)k; status=share(&job,CHANGE,parallel); if (status!=GF_OK) return status;
            for (j=0;j<layer->outputs;++j) {
                status=gf_nn_update(&layer->biases[j],gradients[po+nw+j]*gradient_scale,rate,0,optimizer,po+nw+j,(int)k,job.c1,job.c2);
                if (status!=GF_OK) return status;
            }
            for (j=0;j<dim;++j) {
                status=gf_nn_update(&b->gain[j],gradients[po+nw+layer->outputs+j]*gradient_scale,rate,0,optimizer,
                                         po+nw+layer->outputs+j,(int)k,job.c1,job.c2); if (status!=GF_OK) return status;
                status=gf_nn_update(&b->shift[j],gradients[po+nw+layer->outputs+dim+j]*gradient_scale,rate,0,optimizer,
                                         po+nw+layer->outputs+dim+j,(int)k,job.c1,job.c2); if (status!=GF_OK) return status;
            }
            po+=nw+layer->outputs+2*dim;
        }
    }
    for (i=0;i<n;++i) if (bn->layers[i].state) {
        status=gf_batchnorm_update(bn->layers[i].state,&caches[i]); if (status!=GF_OK) return status;
    }
    if (optimizer) ++optimizer->step;
    if (dropout_used) bn->random=random;
    *loss=total/(double)rows; return GF_OK;
}
gf_status gf_batch_network_train(gf_batch_network *network,const double *inputs,size_t input_values,size_t rows,
                                  double rate,gf_dense_batch_loss_gradient callback,void *user,double *loss,
                                  double *scratch,size_t scratch_count,size_t *offsets,size_t offset_count,
                                  gf_batchnorm_cache *caches,size_t cache_count) {
    return gf_batch_network_step(network,inputs,input_values,rows,rate,NULL,callback,user,NULL,loss,scratch,scratch_count,offsets,offset_count,caches,cache_count);
}
gf_status gf_batch_network_train_with(gf_batch_network *network,const double *inputs,size_t input_values,size_t rows,
                                       double rate,gf_optimizer *optimizer,gf_dense_batch_loss_gradient callback,void *user,double *loss,
                                       double *scratch,size_t scratch_count,size_t *offsets,size_t offset_count,
                                       gf_batchnorm_cache *caches,size_t cache_count) {
    if (!optimizer) return GF_INVALID_ARGUMENT;
    return gf_batch_network_step(network,inputs,input_values,rows,rate,optimizer,callback,user,NULL,loss,scratch,scratch_count,offsets,offset_count,caches,cache_count);
}
