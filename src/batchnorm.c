/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/batchnorm.h"
#include <math.h>
#include <string.h>

static gf_status validate(const gf_batchnorm *b) {
    size_t i; const gf_batchnorm_config *c;
    if (!b || !b->dimensions || !b->gain || !b->shift || !b->mean || !b->variance) return GF_INVALID_ARGUMENT;
    c=&b->config;
    if (!isfinite(c->momentum) || c->momentum<0 || c->momentum>=1 || !isfinite(c->epsilon) || c->epsilon<=0 ||
        !isfinite(c->r_max) || (c->r_max!=0 && c->r_max<1) || !isfinite(c->d_max) || c->d_max<0 ||
        (!c->r_max && c->d_max)) return GF_INVALID_ARGUMENT;
    if (b->dimensions>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    for (i=0;i<b->dimensions;++i)
        if (!isfinite(b->gain[i]) || !isfinite(b->shift[i]) || !isfinite(b->mean[i]) ||
            !isfinite(b->variance[i]) || b->variance[i]<0) return GF_INVALID_ARGUMENT;
        else if (!isfinite(b->variance[i]+c->epsilon)) return GF_OVERFLOW;
    return GF_OK;
}
gf_status gf_batchnorm_validate(const gf_batchnorm *state) { return validate(state); }
gf_status gf_batchnorm_init(gf_batchnorm *state,size_t d,const gf_batchnorm_config *config,
                             double *gain,double *shift,double *mean,double *variance) {
    size_t i; gf_batchnorm b; gf_batchnorm_config c;
    if (!state || !d || !config || !gain || !shift || !mean || !variance) return GF_INVALID_ARGUMENT;
    if (d>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    c=*config; if (!c.momentum) c.momentum=.99; if (!c.epsilon) c.epsilon=.001;
    if (!isfinite(c.momentum) || c.momentum<0 || c.momentum>=1 || !isfinite(c.epsilon) || c.epsilon<=0 ||
        !isfinite(c.r_max) || (c.r_max!=0 && c.r_max<1) || !isfinite(c.d_max) || c.d_max<0 ||
        (!c.r_max && c.d_max)) return GF_INVALID_ARGUMENT;
    for (i=0;i<d;++i) { gain[i]=1; shift[i]=0; mean[i]=0; variance[i]=1; }
    b.dimensions=d; b.config=c; b.steps=0; b.gain=gain; b.shift=shift; b.mean=mean; b.variance=variance;
    *state=b; return GF_OK;
}
gf_status gf_batchnorm_workspace(size_t rows,size_t d,size_t *count) {
    size_t values;
    if (!rows || !d || !count) return GF_INVALID_ARGUMENT;
    if (rows>SIZE_MAX/d || d>SIZE_MAX/5) return GF_OVERFLOW;
    values=rows*d;
    if (values>SIZE_MAX-5*d || values+5*d>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    *count=values+5*d; return GF_OK;
}
gf_status gf_batchnorm_infer(const gf_batchnorm *b,const double *input,size_t ni,double *output,size_t no) {
    size_t i; gf_status status=validate(b);
    if (status!=GF_OK) return status;
    if (!input || !output) return GF_INVALID_ARGUMENT;
    if (ni!=b->dimensions || no!=b->dimensions) return GF_DIMENSION_MISMATCH;
    for (i=0;i<ni;++i) {
        double value;
        if (!isfinite(input[i])) return GF_INVALID_ARGUMENT;
        value=b->gain[i]*((input[i]-b->mean[i])/sqrt(b->variance[i]+b->config.epsilon))+b->shift[i];
        if (!isfinite(value)) return GF_OVERFLOW;
        output[i]=value;
    }
    return GF_OK;
}
gf_status gf_batchnorm_affine(const gf_batchnorm *b,double *scale,double *offset,size_t count) {
    size_t i; gf_status status=validate(b);
    if (status!=GF_OK) return status;
    if (!scale || !offset) return GF_INVALID_ARGUMENT;
    if (count!=b->dimensions) return GF_DIMENSION_MISMATCH;
    for (i=0;i<count;++i) {
        double a=b->gain[i]/sqrt(b->variance[i]+b->config.epsilon),c=b->shift[i]-a*b->mean[i];
        if (!isfinite(a) || !isfinite(c)) return GF_OVERFLOW;
        scale[i]=a; offset[i]=c;
    }
    return GF_OK;
}
gf_status gf_batchnorm_forward(const gf_batchnorm *b,const double *input,size_t ni,size_t rows,
                                int batch,double *output,size_t no,gf_batchnorm_cache *cache,
                                double *scratch,size_t ns) {
    size_t need,d,i,j; gf_batchnorm_cache c; gf_status status=validate(b);
    if (status!=GF_OK) return status;
    if (!input || !output || !cache || !scratch || (batch!=0 && batch!=1) || (batch && rows<2)) return GF_INVALID_ARGUMENT;
    d=b->dimensions; status=gf_batchnorm_workspace(rows,d,&need); if (status!=GF_OK) return status;
    if (ni!=rows*d || no!=rows*d) return GF_DIMENSION_MISMATCH;
    if (ns<need) return GF_BUFFER_TOO_SMALL;
    for (i=0;i<ni;++i) if (!isfinite(input[i])) return GF_INVALID_ARGUMENT;
    c.rows=rows; c.dimensions=d; c.batch_statistics=batch; c.normalized=scratch;
    c.mean=c.normalized+rows*d; c.variance=c.mean+d; c.inverse_std=c.variance+d; c.r=c.inverse_std+d; c.d=c.r+d;
    for (j=0;j<d;++j) {
        double mean=b->mean[j],variance=b->variance[j],inverse,r=1,shift=0;
        if (batch) {
            double m=0,m2=0;
            for (i=0;i<rows;++i) { double delta=input[i*d+j]-m; m+=delta/(double)(i+1); m2+=delta*(input[i*d+j]-m); }
            mean=m; variance=m2/(double)rows;
        }
        if (!isfinite(mean) || !isfinite(variance) || variance<0 || !isfinite(variance+b->config.epsilon)) return GF_OVERFLOW;
        inverse=1/sqrt(variance+b->config.epsilon);
        if (batch && b->config.r_max>0 && b->steps>=b->config.warmup) {
            double running=sqrt(b->variance[j]+b->config.epsilon);
            r=fmin(fmax((1/inverse)/running,1/b->config.r_max),b->config.r_max);
            shift=fmin(fmax((mean-b->mean[j])/running,-b->config.d_max),b->config.d_max);
        }
        if (!isfinite(inverse) || !isfinite(r) || !isfinite(shift)) return GF_OVERFLOW;
        c.mean[j]=mean; c.variance[j]=variance; c.inverse_std[j]=inverse; c.r[j]=r; c.d[j]=shift;
    }
    for (i=0;i<rows;++i) for (j=0;j<d;++j) {
        double u=(input[i*d+j]-c.mean[j])*c.inverse_std[j];
        double value=b->gain[j]*(c.r[j]*u+c.d[j])+b->shift[j];
        if (!isfinite(u) || !isfinite(value)) return GF_OVERFLOW;
        c.normalized[i*d+j]=u; output[i*d+j]=value;
    }
    *cache=c; return GF_OK;
}
static gf_status valid_cache(const gf_batchnorm *b,const gf_batchnorm_cache *c) {
    size_t need; gf_status status=validate(b);
    if (status!=GF_OK) return status;
    if (!c || !c->normalized || !c->mean || !c->variance || !c->inverse_std || !c->r || !c->d ||
        c->dimensions!=b->dimensions || (c->batch_statistics!=0 && c->batch_statistics!=1) ||
        (c->batch_statistics && c->rows<2)) return GF_INVALID_ARGUMENT;
    return gf_batchnorm_workspace(c->rows,c->dimensions,&need);
}
gf_status gf_batchnorm_backward(const gf_batchnorm *b,const gf_batchnorm_cache *c,
                                 const double *upstream,size_t nu,double *input_gradient,size_t ng,
                                 double *gain_gradient,double *shift_gradient,size_t np) {
    size_t i,j,d,n; gf_status status=valid_cache(b,c);
    if (status!=GF_OK) return status;
    if (!upstream || !input_gradient || !gain_gradient || !shift_gradient) return GF_INVALID_ARGUMENT;
    d=c->dimensions; n=c->rows;
    if (nu!=n*d || ng!=n*d || np!=d) return GF_DIMENSION_MISMATCH;
    for (j=0;j<d;++j) {
        double gg=0,gs=0,m1=0,m2=0;
        if (!isfinite(c->inverse_std[j]) || c->inverse_std[j]<=0 || !isfinite(c->r[j]) || !isfinite(c->d[j])) return GF_INVALID_ARGUMENT;
        for (i=0;i<n;++i) {
            double g=upstream[i*d+j],u=c->normalized[i*d+j],gx;
            if (!isfinite(g) || !isfinite(u)) return GF_INVALID_ARGUMENT;
            gx=g*b->gain[j]*c->r[j]; gg+=g*(c->r[j]*u+c->d[j]); gs+=g; m1+=gx; m2+=gx*u;
        }
        if (!isfinite(gg) || !isfinite(gs) || !isfinite(m1) || !isfinite(m2)) return GF_OVERFLOW;
        gain_gradient[j]=gg; shift_gradient[j]=gs; m1/=(double)n; m2/=(double)n;
        for (i=0;i<n;++i) {
            double g=upstream[i*d+j]*b->gain[j]*c->r[j];
            double v=(c->batch_statistics?g-m1-c->normalized[i*d+j]*m2:g)*c->inverse_std[j];
            if (!isfinite(v)) return GF_OVERFLOW;
            input_gradient[i*d+j]=v;
        }
    }
    return GF_OK;
}
gf_status gf_batchnorm_update(gf_batchnorm *b,const gf_batchnorm_cache *c) {
    size_t i; double m; gf_status status=valid_cache(b,c);
    if (status!=GF_OK) return status;
    if (!c->batch_statistics) return GF_INVALID_ARGUMENT;
    if (b->steps==UINT64_MAX) return GF_OVERFLOW;
    m=b->config.momentum;
    for (i=0;i<b->dimensions;++i) {
        double mean=m*b->mean[i]+(1-m)*c->mean[i],variance=m*b->variance[i]+(1-m)*c->variance[i];
        if (!isfinite(mean) || !isfinite(variance) || variance<0) return GF_OVERFLOW;
    }
    for (i=0;i<b->dimensions;++i) {
        b->mean[i]=m*b->mean[i]+(1-m)*c->mean[i];
        b->variance[i]=m*b->variance[i]+(1-m)*c->variance[i];
    }
    ++b->steps; return GF_OK;
}
gf_status gf_batchnorm_fold(const gf_batchnorm *b,const gf_dense_layer *source,int inputs,gf_dense_layer *dest) {
    size_t i,j; gf_status status=validate(b);
    if (status!=GF_OK) return status;
    if (!source || !dest || !source->weights || !source->biases || !dest->weights || !dest->biases ||
        !source->inputs || !source->outputs || (inputs!=0 && inputs!=1) || source->gain || source->shift) return GF_INVALID_ARGUMENT;
    if (source->inputs>SIZE_MAX/source->outputs || source->inputs*source->outputs>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    if ((inputs?source->inputs:source->outputs)!=b->dimensions) return GF_DIMENSION_MISMATCH;
    for (i=0;i<source->outputs;++i) {
        double bias=source->biases[i];
        if (!isfinite(bias)) return GF_INVALID_ARGUMENT;
        if (inputs) {
            for (j=0;j<source->inputs;++j) {
                double scale=b->gain[j]/sqrt(b->variance[j]+b->config.epsilon);
                double offset=b->shift[j]-scale*b->mean[j];
                double weight=source->weights[i*source->inputs+j];
                if (!isfinite(weight)) return GF_INVALID_ARGUMENT;
                bias+=weight*offset; dest->weights[i*source->inputs+j]=weight*scale;
                if (!isfinite(bias) || !isfinite(dest->weights[i*source->inputs+j])) return GF_OVERFLOW;
            }
        } else {
            double scale=b->gain[i]/sqrt(b->variance[i]+b->config.epsilon);
            double offset=b->shift[i]-scale*b->mean[i];
            bias=bias*scale+offset;
            for (j=0;j<source->inputs;++j) {
                double weight=source->weights[i*source->inputs+j];
                if (!isfinite(weight)) return GF_INVALID_ARGUMENT;
                dest->weights[i*source->inputs+j]=weight*scale;
                if (!isfinite(dest->weights[i*source->inputs+j])) return GF_OVERFLOW;
            }
            if (!isfinite(bias)) return GF_OVERFLOW;
        }
        dest->biases[i]=bias;
    }
    dest->inputs=source->inputs; dest->outputs=source->outputs; dest->activation=source->activation;
    dest->gain=NULL; dest->shift=NULL; return GF_OK;
}

gf_status gf_batchnorm_blend(gf_batchnorm *dst,const gf_batchnorm *src,double tau) {
    size_t i,pass; gf_status status=validate(dst);
    if (status!=GF_OK) return status;
    status=validate(src); if (status!=GF_OK) return status;
    if (!isfinite(tau) || tau<0 || tau>1) return GF_INVALID_ARGUMENT;
    if (dst->dimensions!=src->dimensions) return GF_DIMENSION_MISMATCH;
    for (pass=0;pass<2;++pass) for (i=0;i<dst->dimensions;++i) {
        double gain=tau==0?dst->gain[i]:(tau==1?src->gain[i]:(1-tau)*dst->gain[i]+tau*src->gain[i]);
        double shift=tau==0?dst->shift[i]:(tau==1?src->shift[i]:(1-tau)*dst->shift[i]+tau*src->shift[i]);
        double mean=tau==0?dst->mean[i]:(tau==1?src->mean[i]:(1-tau)*dst->mean[i]+tau*src->mean[i]);
        double variance=tau==0?dst->variance[i]:(tau==1?src->variance[i]:(1-tau)*dst->variance[i]+tau*src->variance[i]);
        if (!isfinite(gain) || !isfinite(shift) || !isfinite(mean) || !isfinite(variance) || variance<0) return GF_OVERFLOW;
        if (pass) { dst->gain[i]=gain; dst->shift[i]=shift; dst->mean[i]=mean; dst->variance[i]=variance; }
    }
    return GF_OK;
}
