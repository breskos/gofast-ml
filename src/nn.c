/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/nn.h"
#include "gofast/random.h"
#include <float.h>
#include <math.h>
#include <string.h>
typedef char gf_nn_requires_binary32[(sizeof(float)==4 && FLT_RADIX==2 && FLT_MANT_DIG==24 && FLT_MAX_EXP==128) ? 1 : -1];

gf_status gf_optimizer_init(gf_optimizer *opt, gf_optimizer_kind kind, size_t n,
                            double *first, double *second) {
    gf_optimizer o;
    if (!opt || !n || kind<GF_OPT_SGD || kind>GF_OPT_ADAM ||
        (kind!=GF_OPT_SGD && !first) || (kind==GF_OPT_ADAM && (!second || first==second))) return GF_INVALID_ARGUMENT;
    if (n>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    o.kind=kind; o.parameters=n; o.step=0; o.beta1=.9; o.beta2=.999; o.epsilon=1e-8;
    o.clip_norm=0; o.weight_decay=0;
    o.first=first; o.second=second;
    if (kind!=GF_OPT_SGD) memset(first,0,n*sizeof(double));
    if (kind==GF_OPT_ADAM) memset(second,0,n*sizeof(double));
    *opt=o; return GF_OK;
}

gf_status gf_dense_requirements(const gf_dense_network *n, size_t *pred, size_t *train) {
    size_t i, a=0, p=0;
    if (!n || !n->layers || !n->count || !pred || !train) return GF_INVALID_ARGUMENT;
    for (i=0;i<n->count;++i) {
        const gf_dense_layer *l=n->layers+i; size_t count;
        if (!l->inputs || !l->outputs || !l->weights || !l->biases ||
            l->activation < GF_SIGMOID || l->activation > GF_SOFTMAX ||
            (l->activation==GF_SOFTMAX && i+1!=n->count) ||
            (!!l->gain != !!l->shift) || (l->gain && i+1==n->count)) return GF_INVALID_ARGUMENT;
        if (i && n->layers[i-1].outputs!=l->inputs) return GF_DIMENSION_MISMATCH;
        if (l->inputs > SIZE_MAX/l->outputs) return GF_OVERFLOW;
        count=l->inputs*l->outputs;
        if (count > SIZE_MAX-l->outputs) return GF_OVERFLOW;
        count+=l->outputs;
        if (l->gain) {
            if (l->outputs>(SIZE_MAX-count)/2) return GF_OVERFLOW;
            count+=2*l->outputs;
        }
        if (p>SIZE_MAX-count || a>SIZE_MAX-l->outputs) return GF_OVERFLOW;
        p+=count; a+=l->outputs;
    }
    if (a > (SIZE_MAX-p)/2 || (2*a+p) > SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    *pred=a; *train=2*a+p; return GF_OK;
}

gf_status gf_dense_initialize(gf_dense_network *n, gf_initializer init, uint64_t seed) {
    gf_random random; gf_random_init(&random,seed); return gf_dense_initialize_random(n,init,&random);
}
gf_status gf_dense_initialize_random(gf_dense_network *n, gf_initializer init, gf_random *random) {
    size_t i,j,p,t; gf_status status;
    if (!random || init<GF_INIT_AUTO || init>GF_HE_NORMAL) return GF_INVALID_ARGUMENT;
    status=gf_dense_requirements(n,&p,&t); if (status!=GF_OK) return status;
    for (i=0;i<n->count;++i) {
        gf_dense_layer *l=n->layers+i; gf_initializer choice=init; double variance,scale;
        if (choice==GF_INIT_AUTO) choice=l->activation==GF_RELU ? GF_HE_UNIFORM : GF_GLOROT_UNIFORM;
        variance=(choice==GF_HE_UNIFORM || choice==GF_HE_NORMAL) ? 2.0/(double)l->inputs :
                 2.0/((double)l->inputs+(double)l->outputs);
        scale=sqrt((choice==GF_HE_UNIFORM || choice==GF_GLOROT_UNIFORM) ? 3*variance : variance);
        for (j=0;j<l->inputs*l->outputs;++j) {
            if (choice==GF_HE_UNIFORM || choice==GF_GLOROT_UNIFORM)
                l->weights[j]=(2*gf_random_uniform(random)-1)*scale;
            else l->weights[j]=gf_random_normal(random)*scale;
        }
        memset(l->biases,0,l->outputs*sizeof(*l->biases));
        if (l->gain) for (j=0;j<l->outputs;++j) { l->gain[j]=1; l->shift[j]=0; }
    }
    return GF_OK;
}

gf_status gf_dense_export32_size(const gf_dense_network *n, const gf_label *labels,
                                 size_t label_count, size_t *bytes) {
    size_t i,j,p,t,total=12,values=0; gf_status status;
    if (!bytes || (label_count && !labels)) return GF_INVALID_ARGUMENT;
    status=gf_dense_requirements(n,&p,&t); if (status!=GF_OK) return status;
    if (n->count>1024 || label_count>((size_t)1<<28)) return GF_OVERFLOW;
    if (label_count && label_count!=n->layers[n->count-1].outputs) return GF_DIMENSION_MISMATCH;
    for (i=0;i<n->count;++i) {
        const gf_dense_layer *l=n->layers+i; size_t count=l->inputs*l->outputs+l->outputs;
        if (l->gain) count+=2*l->outputs;
        if (l->inputs>((size_t)1<<28) || l->outputs>((size_t)1<<28) ||
            count>((size_t)1<<28) || values>((size_t)1<<28)-count) return GF_OVERFLOW;
        values+=count;
        if (count>(SIZE_MAX-16)/4 || total>SIZE_MAX-16-4*count) return GF_OVERFLOW;
        total+=16+4*count;
        for (j=0;j<l->inputs*l->outputs;++j)
            if (!isfinite(l->weights[j]) || fabs(l->weights[j])>FLT_MAX) return GF_OVERFLOW;
        for (j=0;j<l->outputs;++j)
            if (!isfinite(l->biases[j]) || fabs(l->biases[j])>FLT_MAX) return GF_OVERFLOW;
        if (l->gain) for (j=0;j<l->outputs;++j)
            if (!isfinite(l->gain[j]) || fabs(l->gain[j])>FLT_MAX ||
                !isfinite(l->shift[j]) || fabs(l->shift[j])>FLT_MAX) return GF_OVERFLOW;
    }
    for (i=0;i<label_count;++i) {
        if (!labels[i].data && labels[i].length) return GF_INVALID_ARGUMENT;
        if (labels[i].length>65536 || total>SIZE_MAX-4-labels[i].length) return GF_OVERFLOW;
        total+=4+labels[i].length;
    }
    *bytes=total; return GF_OK;
}
static void put32(uint8_t *p, uint32_t v) {
    p[0]=(uint8_t)v; p[1]=(uint8_t)(v>>8); p[2]=(uint8_t)(v>>16); p[3]=(uint8_t)(v>>24);
}
static void putfloat(uint8_t *p, double x) {
    float f=(float)x; uint32_t bits; memcpy(&bits,&f,sizeof(bits)); put32(p,bits);
}
gf_status gf_dense_export32(const gf_dense_network *n, const gf_label *labels,
                            size_t label_count, void *output, size_t capacity, size_t *written) {
    size_t size,i,j,offset=12; uint8_t *b=(uint8_t *)output; gf_status status;
    if (!output || !written) return GF_INVALID_ARGUMENT;
    status=gf_dense_export32_size(n,labels,label_count,&size); if (status!=GF_OK) return status;
    if (capacity<size) return GF_BUFFER_TOO_SMALL;
    memcpy(b,"GLN1",4); put32(b+4,(uint32_t)n->count); put32(b+8,(uint32_t)label_count);
    for (i=0;i<n->count;++i) {
        const gf_dense_layer *l=n->layers+i;
        put32(b+offset,(uint32_t)l->inputs); put32(b+offset+4,(uint32_t)l->outputs);
        put32(b+offset+8,(uint32_t)l->activation); put32(b+offset+12,l->gain ? 1u : 0u); offset+=16;
        for (j=0;j<l->inputs*l->outputs;++j) { putfloat(b+offset,l->weights[j]); offset+=4; }
        for (j=0;j<l->outputs;++j) { putfloat(b+offset,l->biases[j]); offset+=4; }
        if (l->gain) {
            for (j=0;j<l->outputs;++j) { putfloat(b+offset,l->gain[j]); offset+=4; }
            for (j=0;j<l->outputs;++j) { putfloat(b+offset,l->shift[j]); offset+=4; }
        }
    }
    for (i=0;i<label_count;++i) {
        put32(b+offset,(uint32_t)labels[i].length); offset+=4;
        if (labels[i].length) memcpy(b+offset,labels[i].data,labels[i].length);
        offset+=labels[i].length;
    }
    *written=offset; return GF_OK;
}

/* Dropout draws layer by layer for the whole batch, but samples are computed
 * one at a time: each layer of a sample starts at its place in the stream. */
typedef struct { double *masks; double drop; const gf_random *stream; size_t batch, sample; } dropout_state;
/* Eight sums side by side, which a compiler can put into vector registers. */
static double dot(const double *a, const double *b, size_t n) {
    double s[8]={0,0,0,0,0,0,0,0}; size_t i=0,k;
    for (;i+8<=n;i+=8) for (k=0;k<8;++k) s[k]+=a[i+k]*b[i+k];
    for (;i<n;++i) s[0]+=a[i]*b[i];
    return ((s[0]+s[1])+(s[2]+s[3]))+((s[4]+s[5])+(s[6]+s[7]));
}
static gf_status forward(const gf_dense_network *n, const double *input, double *acts,
                         const dropout_state *dropout) {
    size_t i,j,offset=0; const double *in=input;
    for (i=0;i<n->count;++i) {
        const gf_dense_layer *l=n->layers+i; double *out=acts+offset;
        for (j=0;j<l->outputs;++j) {
            double v=l->biases[j]+dot(l->weights+j*l->inputs,in,l->inputs);
            if (!isfinite(v)) return GF_OVERFLOW;
            out[j]=v;
        }
        if (l->gain) {
            double mean=0,variance=0,inv;
            for (j=0;j<l->outputs;++j) mean+=out[j];
            mean/=(double)l->outputs;
            for (j=0;j<l->outputs;++j) { double v=out[j]-mean; variance+=v*v; }
            inv=1/sqrt(variance/(double)l->outputs+1e-5);
            if (!isfinite(mean) || !isfinite(variance) || !isfinite(inv)) return GF_OVERFLOW;
            for (j=0;j<l->outputs;++j) {
                out[j]=l->gain[j]*((out[j]-mean)*inv)+l->shift[j];
                if (!isfinite(out[j])) return GF_OVERFLOW;
            }
        }
        if (l->activation==GF_SOFTMAX) {
            double max=out[0], sum=0;
            for (j=1;j<l->outputs;++j) if (out[j]>max) max=out[j];
            for (j=0;j<l->outputs;++j) { out[j]=exp(out[j]-max); sum+=out[j]; }
            for (j=0;j<l->outputs;++j) out[j]/=sum;
        } else for (j=0;j<l->outputs;++j) {
            if (l->activation==GF_SIGMOID) out[j]=1/(1+exp(-out[j]));
            else if (l->activation==GF_TANH) out[j]=tanh(out[j]);
            else if (l->activation==GF_RELU && out[j]<0) out[j]=0;
        }
        if (dropout && i+1<n->count) {
            double keep=1/(1-dropout->drop); gf_random random=*dropout->stream;
            gf_random_advance(&random,(uint64_t)offset*dropout->batch+(uint64_t)l->outputs*dropout->sample);
            for (j=0;j<l->outputs;++j) {
                double mask=gf_random_uniform(&random)>=dropout->drop ? keep : 0;
                dropout->masks[offset+j]=mask; out[j]*=mask;
                if (!isfinite(out[j])) return GF_OVERFLOW;
            }
        }
        in=out; offset+=l->outputs;
    }
    return GF_OK;
}
static double derivative(gf_activation a, double y) {
    if (a==GF_SIGMOID) return y*(1-y);
    if (a==GF_TANH) return 1-y*y;
    if (a==GF_RELU) return y>0 ? 1 : 0;
    return 1;
}
gf_status gf_dense_predict(const gf_dense_network *n, const double *in, size_t ni,
                           double *out, size_t no, double *scratch, size_t ns) {
    size_t a,p; gf_status status;
    if (!in || !out || !scratch) return GF_INVALID_ARGUMENT;
    status=gf_dense_requirements(n,&a,&p); if (status!=GF_OK) return status;
    if (ni!=n->layers[0].inputs || no!=n->layers[n->count-1].outputs) return GF_DIMENSION_MISMATCH;
    if (ns<a) return GF_BUFFER_TOO_SMALL;
    status=forward(n,in,scratch,NULL); if (status!=GF_OK) return status;
    memcpy(out,scratch+a-no,no*sizeof(*out)); return GF_OK;
}
gf_status gf_dense_loss(const gf_dense_network *n, const double *x, size_t nx,
                        const double *target, size_t nt, size_t batch,
                        double *loss, double *scratch, size_t ns) {
    size_t a,p,d,o,i,j; double total=0; gf_status status;
    if (!x || !target || !loss || !scratch || !batch) return GF_INVALID_ARGUMENT;
    status=gf_dense_requirements(n,&a,&p); if (status!=GF_OK) return status;
    d=n->layers[0].inputs; o=n->layers[n->count-1].outputs;
    if (batch>SIZE_MAX/d || batch>SIZE_MAX/o) return GF_OVERFLOW;
    if (nx!=batch*d || nt!=batch*o) return GF_DIMENSION_MISMATCH;
    if (ns<a) return GF_BUFFER_TOO_SMALL;
    for (i=0;i<batch;++i) {
        status=forward(n,x+i*d,scratch,NULL); if (status!=GF_OK) return status;
        for (j=0;j<o;++j) {
            double y=scratch[a-o+j], t=target[i*o+j], diff=y-t;
            if (!isfinite(t)) return GF_INVALID_ARGUMENT;
            if (n->layers[n->count-1].activation==GF_SOFTMAX) {
                if (t>0) total-=t*log(y>1e-15 ? y : 1e-15);
            } else total+=0.5*diff*diff;
        }
    }
    total/=(double)batch;
    if (!isfinite(total)) return GF_OVERFLOW;
    *loss=total; return GF_OK;
}
gf_status gf_dense_loss_weighted(const gf_dense_network *n, const double *x, size_t nx,
                                 const double *target, size_t nt, const double *weights,
                                 size_t nw, size_t batch, double *loss, double *scratch, size_t ns) {
    size_t i,j,p,t,d,o; double total=0,sum=0; gf_status status;
    if (!x || !target || !weights || !batch || !loss || !scratch) return GF_INVALID_ARGUMENT;
    if (nw!=batch) return GF_DIMENSION_MISMATCH;
    status=gf_dense_requirements(n,&p,&t); if (status!=GF_OK) return status;
    d=n->layers[0].inputs; o=n->layers[n->count-1].outputs;
    if (batch>SIZE_MAX/d || batch>SIZE_MAX/o) return GF_OVERFLOW;
    if (nx!=batch*d || nt!=batch*o) return GF_DIMENSION_MISMATCH;
    if (ns<p) return GF_BUFFER_TOO_SMALL;
    for (i=0;i<batch;++i) {
        if (!isfinite(weights[i]) || weights[i]<0) return GF_INVALID_ARGUMENT;
        sum+=weights[i];
    }
    if (!isfinite(sum)) return GF_OVERFLOW;
    if (sum==0) return gf_dense_loss(n,x,nx,target,nt,batch,loss,scratch,ns);
    for (i=0;i<batch;++i) {
        double one=0;
        status=forward(n,x+i*d,scratch,NULL); if (status!=GF_OK) return status;
        for (j=0;j<o;++j) {
            double y=scratch[p-o+j],v=target[i*o+j],diff=y-v;
            if (!isfinite(v)) return GF_INVALID_ARGUMENT;
            if (n->layers[n->count-1].activation==GF_SOFTMAX) {
                if (v>0) one-=v*log(y>1e-15 ? y : 1e-15);
            } else one+=.5*diff*diff;
        }
        total+=one*weights[i];
    }
    if (!isfinite(total)) return GF_OVERFLOW;
    *loss=total/sum; return GF_OK;
}
static void adam_factors(const gf_optimizer *opt, double *c1, double *c2) {
    *c1=*c2=1;
    if (opt && opt->kind==GF_OPT_ADAM) { *c1=1-pow(opt->beta1,(double)(opt->step+1)); *c2=1-pow(opt->beta2,(double)(opt->step+1)); }
}
static gf_status update(double *parameter, double gradient, double rate, double decay,
                        gf_optimizer *opt, size_t index, int commit, double c1, double c2) {
    double result, first=0, second=0, base;
    if (!isfinite(*parameter) || !isfinite(gradient)) return GF_OVERFLOW;
    base=*parameter*(1-rate*decay);
    if (!opt || opt->kind==GF_OPT_SGD) result=base-rate*gradient;
    else if (opt->kind==GF_OPT_MOMENTUM) {
        first=opt->beta1*opt->first[index]-rate*gradient;
        result=base+first;
    } else {
        first=opt->beta1*opt->first[index]+(1-opt->beta1)*gradient;
        second=opt->beta2*opt->second[index]+(1-opt->beta2)*gradient*gradient;
        result=base-rate*(first/c1)/(sqrt(second/c2)+opt->epsilon);
    }
    if (!isfinite(result) || !isfinite(first) || !isfinite(second) || second<0) return GF_OVERFLOW;
    if (commit) {
        *parameter=result;
        if (opt && opt->kind!=GF_OPT_SGD) opt->first[index]=first;
        if (opt && opt->kind==GF_OPT_ADAM) opt->second[index]=second;
    }
    return GF_OK;
}

static gf_status train(gf_dense_network *n, const double *x, size_t nx,
                       const double *target, size_t nt, size_t batch, double rate,
                       const double *sample_weights, gf_optimizer *optimizer, double dropout, gf_random *rng,
                       double *loss, double *scratch, size_t ns) {
    size_t a,p,d,o,s,i,j,k,off,po; double total=0,*delta,*grad,*masks=NULL,scale,norm=0,c1,c2; gf_status status;
    dropout_state drop;
    if (!x || !target || !loss || !scratch || !batch || !isfinite(rate) || rate<=0) return GF_INVALID_ARGUMENT;
    status=gf_dense_requirements(n,&a,&p); if (status!=GF_OK) return status;
    if (dropout>0) {
        if (!rng || p>SIZE_MAX-a || p+a>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
        if (ns<p+a) return GF_BUFFER_TOO_SMALL;
        masks=scratch+p; drop.masks=masks; drop.drop=dropout; drop.stream=rng; drop.batch=batch;
    }
    if (optimizer) {
        if (optimizer->parameters!=p-2*a || optimizer->kind<GF_OPT_SGD || optimizer->kind>GF_OPT_ADAM ||
            !isfinite(optimizer->clip_norm) || optimizer->clip_norm<0 || !isfinite(optimizer->weight_decay) || optimizer->weight_decay<0 ||
            (optimizer->kind!=GF_OPT_SGD && (!optimizer->first || !isfinite(optimizer->beta1) || optimizer->beta1<0 || optimizer->beta1>=1)) ||
            (optimizer->kind==GF_OPT_ADAM && (!optimizer->second || optimizer->first==optimizer->second ||
              !isfinite(optimizer->beta2) || optimizer->beta2<0 || optimizer->beta2>=1 || !isfinite(optimizer->epsilon) || optimizer->epsilon<=0))) return GF_INVALID_ARGUMENT;
        if (optimizer->step==UINT64_MAX) return GF_OVERFLOW;
    }
    d=n->layers[0].inputs; o=n->layers[n->count-1].outputs;
    if (batch>SIZE_MAX/d || batch>SIZE_MAX/o) return GF_OVERFLOW;
    if (nx!=batch*d || nt!=batch*o) return GF_DIMENSION_MISMATCH;
    if (ns<p) return GF_BUFFER_TOO_SMALL;
    if (sample_weights) for (s=0;s<batch;++s)
        if (!isfinite(sample_weights[s]) || sample_weights[s]<0) return GF_INVALID_ARGUMENT;
    delta=scratch+a; grad=delta+a; memset(grad,0,(p-2*a)*sizeof(*grad));
    for (s=0;s<batch;++s) {
        const double *out; const gf_dense_layer *last=n->layers+n->count-1;
        double sample_loss=0, weight=sample_weights ? sample_weights[s] : 1;
        drop.sample=s;
        status=forward(n,x+s*d,scratch,masks ? &drop : NULL); if (status!=GF_OK) return status;
        out=scratch+a-o;
        for (j=0;j<o;++j) {
            double y=out[j], t=target[s*o+j], diff=y-t;
            if (!isfinite(t)) return GF_INVALID_ARGUMENT;
            if (last->activation==GF_SOFTMAX) {
                if (t>0) sample_loss-=t*log(y>1e-15 ? y : 1e-15);
                delta[a-o+j]=diff;
            } else {
                sample_loss+=0.5*diff*diff; delta[a-o+j]=diff*derivative(last->activation,y);
            }
            delta[a-o+j]*=weight;
        }
        total+=sample_loss*weight;
        off=a; po=p-2*a;
        for (i=n->count;i>0;--i) {
            const gf_dense_layer *l=n->layers+i-1; const double *in;
            size_t weights=l->inputs*l->outputs;
            off-=l->outputs; po-=weights+l->outputs+(l->gain ? 2*l->outputs : 0);
            in=i==1 ? x+s*d : scratch+off-l->inputs;
            if (l->gain) {
                double mean=0,variance=0,inv,m1=0,m2=0;
                /* The current layer's activation is no longer needed: reuse
                 * its space for normalized preactivations during backprop. */
                for (j=0;j<l->outputs;++j) {
                    double v=l->biases[j]+dot(l->weights+j*l->inputs,in,l->inputs);
                    scratch[off+j]=v; mean+=v;
                }
                mean/=(double)l->outputs;
                for (j=0;j<l->outputs;++j) { double v=scratch[off+j]-mean; variance+=v*v; }
                inv=1/sqrt(variance/(double)l->outputs+1e-5);
                if (!isfinite(mean) || !isfinite(variance) || !isfinite(inv)) return GF_OVERFLOW;
                for (j=0;j<l->outputs;++j) {
                    double h=(scratch[off+j]-mean)*inv, g=delta[off+j];
                    scratch[off+j]=h;
                    grad[po+weights+l->outputs+j]+=g*h;
                    grad[po+weights+2*l->outputs+j]+=g;
                    delta[off+j]=g*l->gain[j]; m1+=delta[off+j]; m2+=delta[off+j]*h;
                }
                m1/=(double)l->outputs; m2/=(double)l->outputs;
                for (j=0;j<l->outputs;++j)
                    delta[off+j]=inv*(delta[off+j]-m1-scratch[off+j]*m2);
            }
            for (j=0;j<l->outputs;++j) {
                double g=delta[off+j],*row=grad+po+j*l->inputs; grad[po+weights+j]+=g;
                for (k=0;k<l->inputs;++k) row[k]+=g*in[k];
            }
            if (i>1) {
                double *before=delta+off-l->inputs; memset(before,0,l->inputs*sizeof(*before));
                for (j=0;j<l->outputs;++j) { const double *row=l->weights+j*l->inputs; double g=delta[off+j]; for (k=0;k<l->inputs;++k) before[k]+=row[k]*g; }
            }
            if (i>1) for (k=0;k<l->inputs;++k) {
                double v=delta[off-l->inputs+k];
                if (masks) {
                    double mask=masks[off-l->inputs+k];
                    delta[off-l->inputs+k]=mask ? v*derivative(n->layers[i-2].activation,in[k]/mask)*mask : 0;
                } else delta[off-l->inputs+k]=v*derivative(n->layers[i-2].activation,in[k]);
            }
        }
    }
    total/=(double)batch;
    if (!isfinite(total)) return GF_OVERFLOW;
    for (i=0;i<p-2*a;++i) norm+=grad[i]*grad[i];
    norm=sqrt(norm)/(double)batch;
    if (!isfinite(norm)) return GF_OVERFLOW;
    scale=1/(double)batch;
    if (optimizer && optimizer->clip_norm>0 && norm>optimizer->clip_norm) scale*=optimizer->clip_norm/norm;
    adam_factors(optimizer,&c1,&c2);
    for (k=0;k<2;++k) {
        po=0;
        for (i=0;i<n->count;++i) {
            gf_dense_layer *l=n->layers+i; size_t weights=l->inputs*l->outputs;
            for (j=0;j<weights;++j) {
                status=update(&l->weights[j],grad[po+j]*scale,rate,optimizer ? optimizer->weight_decay : 0,optimizer,po+j,(int)k,c1,c2);
                if (status!=GF_OK) return status;
            }
            for (j=0;j<l->outputs;++j) {
                status=update(&l->biases[j],grad[po+weights+j]*scale,rate,0,optimizer,po+weights+j,(int)k,c1,c2);
                if (status!=GF_OK) return status;
            }
            if (l->gain) for (j=0;j<l->outputs;++j) {
                status=update(&l->gain[j],grad[po+weights+l->outputs+j]*scale,rate,0,optimizer,po+weights+l->outputs+j,(int)k,c1,c2);
                if (status!=GF_OK) return status;
                status=update(&l->shift[j],grad[po+weights+2*l->outputs+j]*scale,rate,0,optimizer,po+weights+2*l->outputs+j,(int)k,c1,c2);
                if (status!=GF_OK) return status;
            }
            po+=weights+l->outputs+(l->gain ? 2*l->outputs : 0);
        }
    }
    if (optimizer) ++optimizer->step;
    if (masks) gf_random_advance(rng,(uint64_t)(a-o)*batch);
    *loss=total; return GF_OK;
}

gf_status gf_dense_train(gf_dense_network *n, const double *x, size_t nx,
                         const double *target, size_t nt, size_t batch, double rate,
                         double *loss, double *scratch, size_t ns) {
    return train(n,x,nx,target,nt,batch,rate,NULL,NULL,0,NULL,loss,scratch,ns);
}
gf_status gf_dense_train_with(gf_dense_network *n, const double *x, size_t nx,
                              const double *target, size_t nt, size_t batch, double rate,
                              gf_optimizer *optimizer, double *loss, double *scratch, size_t ns) {
    if (!optimizer) return GF_INVALID_ARGUMENT;
    return train(n,x,nx,target,nt,batch,rate,NULL,optimizer,0,NULL,loss,scratch,ns);
}
gf_status gf_dense_train_weighted(gf_dense_network *n, const double *x, size_t nx,
                                  const double *target, size_t nt, const double *weights,
                                  size_t nw, size_t batch, double rate, gf_optimizer *optimizer,
                                  double *loss, double *scratch, size_t ns) {
    if (!optimizer || !weights) return GF_INVALID_ARGUMENT;
    if (nw!=batch) return GF_DIMENSION_MISMATCH;
    return train(n,x,nx,target,nt,batch,rate,weights,optimizer,0,NULL,loss,scratch,ns);
}
gf_status gf_dense_train_dropout(gf_dense_network *n, const double *x, size_t nx,
                                 const double *target, size_t nt, size_t batch, double rate,
                                 double dropout, gf_random *rng, gf_optimizer *optimizer,
                                 double *loss, double *scratch, size_t ns) {
    if (!rng || !optimizer || !isfinite(dropout) || dropout<0 || dropout>=1) return GF_INVALID_ARGUMENT;
    return train(n,x,nx,target,nt,batch,rate,NULL,optimizer,dropout,rng,loss,scratch,ns);
}
gf_status gf_dense_train_weighted_dropout(gf_dense_network *n, const double *x, size_t nx,
                                          const double *target, size_t nt, const double *weights,
                                          size_t nw, size_t batch, double rate, double dropout,
                                          gf_random *rng, gf_optimizer *optimizer, double *loss,
                                          double *scratch, size_t ns) {
    if (!weights || !rng || !optimizer || !isfinite(dropout) || dropout<0 || dropout>=1) return GF_INVALID_ARGUMENT;
    if (nw!=batch) return GF_DIMENSION_MISMATCH;
    return train(n,x,nx,target,nt,batch,rate,weights,optimizer,dropout,rng,loss,scratch,ns);
}

static gf_status dense_vjp(const gf_dense_network *net,const double *input,size_t ni,
                            const double *upstream,size_t nu,double *input_gradient,size_t ng,
                            double *parameter_gradient,size_t np,int upstream_logits,double *scratch,size_t ns) {
    size_t activations,train,i,j,k,offset,outputs,parameter_offset; double *delta; gf_status status;
    if (!input || !upstream || (!input_gradient && !parameter_gradient) || !scratch) return GF_INVALID_ARGUMENT;
    status=gf_dense_requirements(net,&activations,&train); if (status!=GF_OK) return status;
    if (ni!=net->layers[0].inputs || (input_gradient && ng!=ni) ||
        (parameter_gradient && np!=train-2*activations) || nu!=net->layers[net->count-1].outputs)
        return GF_DIMENSION_MISMATCH;
    if (ns<2*activations) return GF_BUFFER_TOO_SMALL;
    for (i=0;i<nu;++i) if (!isfinite(upstream[i])) return GF_INVALID_ARGUMENT;
    status=forward(net,input,scratch,NULL); if (status!=GF_OK) return status;
    delta=scratch+activations; outputs=nu; offset=activations-outputs;
    if (upstream_logits) {
        for (i=0;i<outputs;++i) delta[offset+i]=upstream[i];
    } else if (net->layers[net->count-1].activation==GF_SOFTMAX) {
        double mean=0;
        for (i=0;i<outputs;++i) mean+=upstream[i]*scratch[offset+i];
        if (!isfinite(mean)) return GF_OVERFLOW;
        for (i=0;i<outputs;++i) delta[offset+i]=scratch[offset+i]*(upstream[i]-mean);
    } else for (i=0;i<outputs;++i)
        delta[offset+i]=upstream[i]*derivative(net->layers[net->count-1].activation,scratch[offset+i]);
    offset=activations; parameter_offset=train-2*activations;
    for (i=net->count;i>0;--i) {
        const gf_dense_layer *layer=&net->layers[i-1]; const double *in;
        size_t weights=layer->inputs*layer->outputs;
        offset-=layer->outputs; in=i==1?input:scratch+offset-layer->inputs;
        parameter_offset-=weights+layer->outputs+(layer->gain?2*layer->outputs:0);
        if (layer->gain) {
            double mean=0,variance=0,inverse,m1=0,m2=0;
            for (j=0;j<layer->outputs;++j) {
                double value=layer->biases[j];
                for (k=0;k<layer->inputs;++k) value+=layer->weights[j*layer->inputs+k]*in[k];
                scratch[offset+j]=value; mean+=value;
            }
            mean/=(double)layer->outputs;
            for (j=0;j<layer->outputs;++j) { double v=scratch[offset+j]-mean; variance+=v*v; }
            inverse=1/sqrt(variance/(double)layer->outputs+1e-5);
            if (!isfinite(mean) || !isfinite(variance) || !isfinite(inverse)) return GF_OVERFLOW;
            for (j=0;j<layer->outputs;++j) {
                double value=(scratch[offset+j]-mean)*inverse;
                scratch[offset+j]=value;
                if (parameter_gradient) {
                    parameter_gradient[parameter_offset+weights+layer->outputs+j]=delta[offset+j]*value;
                    parameter_gradient[parameter_offset+weights+2*layer->outputs+j]=delta[offset+j];
                }
                delta[offset+j]*=layer->gain[j];
                m1+=delta[offset+j]; m2+=delta[offset+j]*value;
            }
            m1/=(double)layer->outputs; m2/=(double)layer->outputs;
            for (j=0;j<layer->outputs;++j)
                delta[offset+j]=inverse*(delta[offset+j]-m1-scratch[offset+j]*m2);
        }
        if (parameter_gradient) for (j=0;j<layer->outputs;++j) {
            double value=delta[offset+j];
            if (!isfinite(value)) return GF_OVERFLOW;
            parameter_gradient[parameter_offset+weights+j]=value;
            for (k=0;k<layer->inputs;++k) {
                double gradient=value*in[k];
                if (!isfinite(gradient)) return GF_OVERFLOW;
                parameter_gradient[parameter_offset+j*layer->inputs+k]=gradient;
            }
            if (layer->gain && (!isfinite(parameter_gradient[parameter_offset+weights+layer->outputs+j]) ||
                !isfinite(parameter_gradient[parameter_offset+weights+2*layer->outputs+j]))) return GF_OVERFLOW;
        }
        if (i>1 || input_gradient) for (k=0;k<layer->inputs;++k) {
            double value=0;
            for (j=0;j<layer->outputs;++j) value+=layer->weights[j*layer->inputs+k]*delta[offset+j];
            if (i>1) {
                value*=derivative(net->layers[i-2].activation,in[k]);
                if (!isfinite(value)) return GF_OVERFLOW;
                delta[offset-layer->inputs+k]=value;
            } else {
                if (!isfinite(value)) return GF_OVERFLOW;
                input_gradient[k]=value;
            }
        }
    }
    return GF_OK;
}
gf_status gf_dense_input_vjp(const gf_dense_network *net,const double *input,size_t ni,
                              const double *upstream,size_t nu,double *input_gradient,size_t ng,
                              double *scratch,size_t ns) {
    if (!input_gradient) return GF_INVALID_ARGUMENT;
    return dense_vjp(net,input,ni,upstream,nu,input_gradient,ng,NULL,0,0,scratch,ns);
}
gf_status gf_dense_parameter_vjp(const gf_dense_network *net,const double *input,size_t ni,
                                  const double *upstream,size_t nu,double *gradient,size_t ng,
                                  double *scratch,size_t ns) {
    if (!gradient) return GF_INVALID_ARGUMENT;
    return dense_vjp(net,input,ni,upstream,nu,NULL,0,gradient,ng,0,scratch,ns);
}
gf_status gf_dense_batch_vjp(const gf_dense_network *net,const double *inputs,size_t ni,
                              const double *upstream,size_t nu,size_t batch,int upstream_logits,
                              double *input_gradients,size_t ng,double *parameter_gradients,size_t np,
                              double *scratch,size_t ns) {
    size_t activations,train,parameters,d,o,i; gf_status status;
    if (!inputs || !upstream || !batch || (upstream_logits!=0 && upstream_logits!=1) ||
        (!input_gradients && !parameter_gradients) || !scratch || (!input_gradients && ng) ||
        (!parameter_gradients && np)) return GF_INVALID_ARGUMENT;
    status=gf_dense_requirements(net,&activations,&train); if (status!=GF_OK) return status;
    parameters=train-2*activations; d=net->layers[0].inputs; o=net->layers[net->count-1].outputs;
    if (batch>SIZE_MAX/d || batch>SIZE_MAX/o || batch>SIZE_MAX/parameters ||
        batch*d>SIZE_MAX/sizeof(double) || batch*o>SIZE_MAX/sizeof(double) ||
        batch*parameters>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    if (ni!=batch*d || nu!=batch*o || (input_gradients && ng!=batch*d) ||
        (parameter_gradients && np!=batch*parameters)) return GF_DIMENSION_MISMATCH;
    if (ns<2*activations) return GF_BUFFER_TOO_SMALL;
    for (i=0;i<batch;++i) {
        status=dense_vjp(net,inputs+i*d,d,upstream+i*o,o,input_gradients?input_gradients+i*d:NULL,
                         input_gradients?d:0,parameter_gradients?parameter_gradients+i*parameters:NULL,
                         parameter_gradients?parameters:0,upstream_logits,scratch,ns);
        if (status!=GF_OK) return status;
    }
    return GF_OK;
}

gf_status gf_dense_custom_workspace(const gf_dense_network *net,size_t *count) {
    size_t a,train,parameters,outputs; gf_status status;
    if (!count) return GF_INVALID_ARGUMENT;
    status=gf_dense_requirements(net,&a,&train); if (status!=GF_OK) return status;
    parameters=train-2*a; outputs=net->layers[net->count-1].outputs;
    if (parameters>(SIZE_MAX-2*a)/2 || outputs>SIZE_MAX-2*a-2*parameters ||
        2*a+2*parameters+outputs>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    *count=2*a+2*parameters+outputs; return GF_OK;
}
static gf_status custom_optimizer_valid(const gf_optimizer *opt,size_t parameters) {
    if (!opt) return GF_OK;
    if (opt->parameters!=parameters || opt->kind<GF_OPT_SGD || opt->kind>GF_OPT_ADAM ||
        !isfinite(opt->clip_norm) || opt->clip_norm<0 || !isfinite(opt->weight_decay) || opt->weight_decay<0 ||
        (opt->kind!=GF_OPT_SGD && (!opt->first || !isfinite(opt->beta1) || opt->beta1<0 || opt->beta1>=1)) ||
        (opt->kind==GF_OPT_ADAM && (!opt->second || opt->first==opt->second ||
          !isfinite(opt->beta2) || opt->beta2<0 || opt->beta2>=1 || !isfinite(opt->epsilon) || opt->epsilon<=0)))
        return GF_INVALID_ARGUMENT;
    return opt->step==UINT64_MAX?GF_OVERFLOW:GF_OK;
}
static gf_status custom_apply(gf_dense_network *net,const double *sum,size_t parameters,size_t batch,
                               double rate,gf_optimizer *optimizer) {
    size_t i,j,k,offset; double norm=0,scale,c1,c2; gf_status status;
    for (i=0;i<parameters;++i) norm+=sum[i]*sum[i];
    norm=sqrt(norm)/(double)batch; if (!isfinite(norm)) return GF_OVERFLOW;
    scale=1/(double)batch;
    if (optimizer && optimizer->clip_norm>0 && norm>optimizer->clip_norm) scale*=optimizer->clip_norm/norm;
    adam_factors(optimizer,&c1,&c2);
    for (k=0;k<2;++k) {
        offset=0;
        for (i=0;i<net->count;++i) {
            gf_dense_layer *layer=&net->layers[i]; size_t nw=layer->inputs*layer->outputs;
            for (j=0;j<nw;++j) {
                status=update(&layer->weights[j],sum[offset+j]*scale,rate,optimizer?optimizer->weight_decay:0,optimizer,offset+j,(int)k,c1,c2);
                if (status!=GF_OK) return status;
            }
            for (j=0;j<layer->outputs;++j) {
                status=update(&layer->biases[j],sum[offset+nw+j]*scale,rate,0,optimizer,offset+nw+j,(int)k,c1,c2);
                if (status!=GF_OK) return status;
            }
            if (layer->gain) for (j=0;j<layer->outputs;++j) {
                status=update(&layer->gain[j],sum[offset+nw+layer->outputs+j]*scale,rate,0,optimizer,offset+nw+layer->outputs+j,(int)k,c1,c2);
                if (status!=GF_OK) return status;
                status=update(&layer->shift[j],sum[offset+nw+2*layer->outputs+j]*scale,rate,0,optimizer,offset+nw+2*layer->outputs+j,(int)k,c1,c2);
                if (status!=GF_OK) return status;
            }
            offset+=nw+layer->outputs+(layer->gain?2*layer->outputs:0);
        }
    }
    if (optimizer) ++optimizer->step;
    return GF_OK;
}
gf_status gf_dense_train_custom(gf_dense_network *net,const double *inputs,size_t ni,size_t batch,
                                 double rate,gf_optimizer *optimizer,gf_dense_loss_gradient callback,
                                 void *user,double *loss,double *scratch,size_t ns) {
    size_t needed,a,train,p,d,o,s,i; double *temporary,*sum,*logits,total=0;
    gf_status status;
    if (!inputs || !batch || !isfinite(rate) || rate<=0 || !callback || !loss || !scratch) return GF_INVALID_ARGUMENT;
    status=gf_dense_custom_workspace(net,&needed); if (status!=GF_OK) return status;
    status=gf_dense_requirements(net,&a,&train); if (status!=GF_OK) return status;
    p=train-2*a; d=net->layers[0].inputs; o=net->layers[net->count-1].outputs;
    if (batch>SIZE_MAX/d || batch*d>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    if (ni!=batch*d) return GF_DIMENSION_MISMATCH;
    if (ns<needed) return GF_BUFFER_TOO_SMALL;
    status=custom_optimizer_valid(optimizer,p); if (status!=GF_OK) return status;
    temporary=scratch+2*a; sum=temporary+p; logits=sum+p;
    memset(sum,0,p*sizeof(*sum));
    for (s=0;s<batch;++s) {
        double sample_loss=0;
        status=forward(net,inputs+s*d,scratch,NULL); if (status!=GF_OK) return status;
        memset(logits,0,o*sizeof(*logits));
        status=callback(s,scratch+a-o,o,logits,user,&sample_loss); if (status!=GF_OK) return status;
        if (!isfinite(sample_loss)) return GF_OVERFLOW;
        for (i=0;i<o;++i) if (!isfinite(logits[i])) return GF_OVERFLOW;
        total+=sample_loss; if (!isfinite(total)) return GF_OVERFLOW;
        status=dense_vjp(net,inputs+s*d,d,logits,o,NULL,0,temporary,p,1,scratch,2*a);
        if (status!=GF_OK) return status;
        for (i=0;i<p;++i) { sum[i]+=temporary[i]; if (!isfinite(sum[i])) return GF_OVERFLOW; }
    }
    status=custom_apply(net,sum,p,batch,rate,optimizer); if (status!=GF_OK) return status;
    *loss=total/(double)batch; return GF_OK;
}

gf_status gf_dense_custom_batch_workspace(const gf_dense_network *net,size_t batch,size_t *count) {
    size_t a,train,p,o,base,extra; gf_status status;
    if (!batch || !count) return GF_INVALID_ARGUMENT;
    status=gf_dense_requirements(net,&a,&train); if (status!=GF_OK) return status;
    p=train-2*a; o=net->layers[net->count-1].outputs;
    if (p>(SIZE_MAX-2*a)/2 || batch>SIZE_MAX/o || batch*o>SIZE_MAX/2) return GF_OVERFLOW;
    base=2*a+2*p; extra=2*batch*o;
    if (extra>SIZE_MAX-base || base+extra>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    *count=base+extra; return GF_OK;
}
gf_status gf_dense_train_custom_batch(gf_dense_network *net,const double *inputs,size_t ni,
                                       size_t batch,double rate,gf_optimizer *optimizer,
                                       gf_dense_batch_loss_gradient callback,void *user,double *loss,
                                       double *scratch,size_t ns) {
    size_t needed,a,train,p,d,o,i,j; double *temporary,*sum,*outputs,*logits,total=0; gf_status status;
    if (!inputs || !batch || !isfinite(rate) || rate<=0 || !callback || !loss || !scratch) return GF_INVALID_ARGUMENT;
    status=gf_dense_custom_batch_workspace(net,batch,&needed); if (status!=GF_OK) return status;
    status=gf_dense_requirements(net,&a,&train); if (status!=GF_OK) return status;
    p=train-2*a; d=net->layers[0].inputs; o=net->layers[net->count-1].outputs;
    if (batch>SIZE_MAX/d || batch*d>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    if (ni!=batch*d) return GF_DIMENSION_MISMATCH;
    if (ns<needed) return GF_BUFFER_TOO_SMALL;
    status=custom_optimizer_valid(optimizer,p); if (status!=GF_OK) return status;
    temporary=scratch+2*a; sum=temporary+p; outputs=sum+p; logits=outputs+batch*o;
    memset(sum,0,p*sizeof(*sum)); memset(logits,0,batch*o*sizeof(*logits));
    for (i=0;i<batch;++i) {
        status=forward(net,inputs+i*d,scratch,NULL); if (status!=GF_OK) return status;
        memcpy(outputs+i*o,scratch+a-o,o*sizeof(*outputs));
    }
    status=callback(outputs,batch,o,logits,user,&total); if (status!=GF_OK) return status;
    if (!isfinite(total)) return GF_OVERFLOW;
    for (i=0;i<batch*o;++i) if (!isfinite(logits[i])) return GF_OVERFLOW;
    for (i=0;i<batch;++i) {
        status=dense_vjp(net,inputs+i*d,d,logits+i*o,o,NULL,0,temporary,p,1,scratch,2*a);
        if (status!=GF_OK) return status;
        for (j=0;j<p;++j) { sum[j]+=temporary[j]; if (!isfinite(sum[j])) return GF_OVERFLOW; }
    }
    status=custom_apply(net,sum,p,batch,rate,optimizer); if (status!=GF_OK) return status;
    *loss=total/(double)batch; return GF_OK;
}

static gf_status blend_values(double *dst,const double *src,size_t count,double tau,int commit) {
    size_t i;
    for (i=0;i<count;++i) {
        double value;
        if (!isfinite(dst[i]) || !isfinite(src[i])) return GF_INVALID_ARGUMENT;
        value=tau==0?dst[i]:(tau==1?src[i]:(1-tau)*dst[i]+tau*src[i]);
        if (!isfinite(value)) return GF_OVERFLOW;
        if (commit) dst[i]=value;
    }
    return GF_OK;
}
gf_status gf_dense_blend(gf_dense_network *dst,const gf_dense_network *src,double tau) {
    size_t a,p,b,q,i,pass; gf_status status;
    if (!isfinite(tau) || tau<0 || tau>1) return GF_INVALID_ARGUMENT;
    status=gf_dense_requirements(dst,&a,&p); if (status!=GF_OK) return status;
    status=gf_dense_requirements(src,&b,&q); if (status!=GF_OK) return status;
    if (dst->count!=src->count) return GF_DIMENSION_MISMATCH;
    for (i=0;i<dst->count;++i) {
        const gf_dense_layer *x=&dst->layers[i],*y=&src->layers[i];
        if (x->inputs!=y->inputs || x->outputs!=y->outputs || (!!x->gain!=!!y->gain))
            return GF_DIMENSION_MISMATCH;
    }
    for (pass=0;pass<2;++pass) for (i=0;i<dst->count;++i) {
        gf_dense_layer *x=&dst->layers[i]; const gf_dense_layer *y=&src->layers[i];
        status=blend_values(x->weights,y->weights,x->inputs*x->outputs,tau,(int)pass); if (status!=GF_OK) return status;
        status=blend_values(x->biases,y->biases,x->outputs,tau,(int)pass); if (status!=GF_OK) return status;
        if (x->gain) {
            status=blend_values(x->gain,y->gain,x->outputs,tau,(int)pass); if (status!=GF_OK) return status;
            status=blend_values(x->shift,y->shift,x->outputs,tau,(int)pass); if (status!=GF_OK) return status;
        }
    }
    return GF_OK;
}

gf_status gf_dense_builtin_batch_gradient(const double *outputs,size_t rows,size_t width,
                                           double *logit_gradients,void *user,double *total_loss) {
    const gf_dense_builtin_loss *config=(const gf_dense_builtin_loss *)user; size_t i,j; double total=0;
    if (!outputs || !rows || !width || !logit_gradients || !config || !config->targets || !total_loss ||
        config->output_activation<GF_SIGMOID || config->output_activation>GF_SOFTMAX ||
        (!config->weights && config->weight_count)) return GF_INVALID_ARGUMENT;
    if (rows>SIZE_MAX/width || rows*width>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    if (config->target_count!=rows*width || (config->weights && config->weight_count!=rows)) return GF_DIMENSION_MISMATCH;
    for (i=0;i<rows;++i) {
        double weight=config->weights?config->weights[i]:1;
        if (!isfinite(weight) || weight<0) return GF_INVALID_ARGUMENT;
        for (j=0;j<width;++j) {
            size_t index=i*width+j; double y=outputs[index],target=config->targets[index],difference,gradient;
            if (!isfinite(y) || !isfinite(target)) return GF_INVALID_ARGUMENT;
            difference=y-target;
            if (config->output_activation==GF_SOFTMAX) {
                if (y<0 || y>1) return GF_INVALID_ARGUMENT;
                if (target>0) total-=weight*target*log(y>1e-15?y:1e-15);
                gradient=weight*difference;
            } else {
                total+=weight*.5*difference*difference;
                gradient=weight*difference*derivative(config->output_activation,y);
            }
            if (!isfinite(total) || !isfinite(gradient)) return GF_OVERFLOW;
            logit_gradients[index]=gradient;
        }
    }
    *total_loss=total; return GF_OK;
}
