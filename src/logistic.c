/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/linear.h"
#include "gofast/scaler.h"
#include <math.h>
#include <string.h>
#define HISTORY 10

typedef struct {
    const double *data,*weights,*mean,*factor;
    const size_t *targets;
    size_t rows,d,k,stride,parameters;
    double total,l2,*prob;
} objective_data;
static double dot(const double *x,const double *y,size_t n) {
    size_t i; double v=0; for (i=0;i<n;++i) v+=x[i]*y[i]; return v;
}
static double max_abs(const double *x,size_t n) {
    size_t i; double v=0; for (i=0;i<n;++i) v=fmax(v,fabs(x[i])); return v;
}
static int finite_array(const double *x,size_t n) {
    size_t i; for (i=0;i<n;++i) if (!isfinite(x[i])) return 0; return 1;
}
static double objective(objective_data *o,const double *theta,double *grad) {
    size_t i,j,c; double loss=0;
    memset(grad,0,o->parameters*sizeof(*grad));
    for (i=0;i<o->rows;++i) {
        double max=-INFINITY,sum=0,sw=o->weights?o->weights[i]:1;
        if (sw==0) sw=1;
        for (c=0;c<o->k;++c) {
            double value=theta[c*o->stride+o->d];
            for (j=0;j<o->d;++j)
                value+=theta[c*o->stride+j]*(o->data[i*o->d+j]-o->mean[j])*o->factor[j];
            o->prob[c]=value; if (value>max) max=value;
        }
        for (c=0;c<o->k;++c) { o->prob[c]=exp(o->prob[c]-max); sum+=o->prob[c]; }
        loss-=sw*log(fmax(o->prob[o->targets[i]]/sum,1e-300));
        for (c=0;c<o->k;++c) {
            double residual=(o->prob[c]/sum-(c==o->targets[i]?1:0))*sw;
            for (j=0;j<o->d;++j)
                grad[c*o->stride+j]+=residual*(o->data[i*o->d+j]-o->mean[j])*o->factor[j];
            grad[c*o->stride+o->d]+=residual;
        }
    }
    loss/=o->total;
    for (i=0;i<o->parameters;++i) grad[i]/=o->total;
    for (c=0;c<o->k;++c) for (j=0;j<o->d;++j) {
        double v=theta[c*o->stride+j];
        loss+=0.5*o->l2*v*v; grad[c*o->stride+j]+=o->l2*v;
    }
    return loss;
}
gf_status gf_logistic_fit_workspace(size_t d,size_t k,size_t *count) {
    size_t p,base;
    if (!d || k<2 || !count) return GF_INVALID_ARGUMENT;
    if (d==SIZE_MAX || k>SIZE_MAX/(d+1)) return GF_OVERFLOW;
    p=k*(d+1);
    if (d>SIZE_MAX/2 || k>SIZE_MAX-2*d || 20>SIZE_MAX-(2*d+k)) return GF_OVERFLOW;
    base=2*d+k+20;
    if (p>(SIZE_MAX-base)/25) return GF_OVERFLOW;
    *count=base+25*p;
    return *count>SIZE_MAX/sizeof(double)?GF_OVERFLOW:GF_OK;
}
gf_status gf_logistic_fit(const double *data,const size_t *targets,const double *sample_weights,
                           size_t rows,size_t d,size_t k,const gf_logistic_config *config,
                           double *weights,double *biases,gf_logistic_report *report,
                           double *scratch,size_t scratch_count) {
    size_t need,p,i,j,c,it,limit,h=0,iterations=0; int converged=0;
    double *mean,*factor,*prob,*x,*g,*direction,*newx,*newg,*s,*y,*rho,*alpha;
    double fx,tolerance,l2; gf_status status; objective_data o;
    if (!data || !targets || !config || !weights || !biases || !report || !scratch || rows<2 ||
        !isfinite(config->l2) || !isfinite(config->tolerance) || config->tolerance<0) return GF_INVALID_ARGUMENT;
    status=gf_logistic_fit_workspace(d,k,&need); if (status!=GF_OK) return status;
    if (rows>SIZE_MAX/d || rows*d>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    if (scratch_count<need) return GF_BUFFER_TOO_SMALL;
    p=k*(d+1); mean=scratch; factor=mean+d; prob=factor+d; x=prob+k; g=x+p;
    direction=g+p; newx=direction+p; newg=newx+p; s=newg+p; y=s+HISTORY*p;
    rho=y+HISTORY*p; alpha=rho+HISTORY;
    status=gf_scaler_fit(data,rows,d,GF_STANDARDIZE,mean,factor); if (status!=GF_OK) return status;
    o.total=0;
    for (i=0;i<rows;++i) {
        double w=sample_weights?sample_weights[i]:1;
        if (targets[i]>=k || !isfinite(w) || w<0) return GF_INVALID_ARGUMENT;
        o.total+=w==0?1:w;
    }
    if (!isfinite(o.total)) return GF_OVERFLOW;
    l2=config->l2==0?1e-4:(config->l2<0?0:config->l2);
    tolerance=config->tolerance?config->tolerance:1e-6;
    limit=config->max_iterations?config->max_iterations:500;
    o.data=data; o.weights=sample_weights; o.targets=targets; o.mean=mean; o.factor=factor;
    o.rows=rows; o.d=d; o.k=k; o.stride=d+1; o.parameters=p; o.l2=l2; o.prob=prob;
    memset(x,0,p*sizeof(*x)); fx=objective(&o,x,g);
    if (!isfinite(fx) || !finite_array(g,p)) return GF_OVERFLOW;
    for (it=0;it<limit;++it) {
        double gamma,slope,step=1,newfx=0,improvement; int accepted=0;
        if (max_abs(g,p)<tolerance) { converged=1; break; }
        memcpy(direction,g,p*sizeof(*g));
        for (i=h;i>0;--i) {
            size_t t=i-1; alpha[t]=rho[t]*dot(s+t*p,direction,p);
            for (j=0;j<p;++j) direction[j]-=alpha[t]*y[t*p+j];
        }
        gamma=1/fmax(1,sqrt(dot(g,g,p)));
        if (h) gamma=dot(s+(h-1)*p,y+(h-1)*p,p)/dot(y+(h-1)*p,y+(h-1)*p,p);
        for (j=0;j<p;++j) direction[j]*=gamma;
        for (i=0;i<h;++i) {
            double beta=rho[i]*dot(y+i*p,direction,p);
            for (j=0;j<p;++j) direction[j]+=(alpha[i]-beta)*s[i*p+j];
        }
        for (j=0;j<p;++j) direction[j]=-direction[j];
        slope=dot(g,direction,p);
        if (!isfinite(slope)) return GF_OVERFLOW;
        if (slope>=0) {
            h=0; for (j=0;j<p;++j) direction[j]=-g[j]; slope=-dot(g,g,p);
        }
        for (i=0;i<40;++i) {
            for (j=0;j<p;++j) newx[j]=x[j]+step*direction[j];
            newfx=objective(&o,newx,newg);
            if (isfinite(newfx) && newfx<=fx+1e-4*step*slope) { accepted=1; break; }
            step*=0.5;
        }
        if (!accepted || !finite_array(newg,p)) break;
        {
            double sy=0;
            for (j=0;j<p;++j) sy+=(newx[j]-x[j])*(newg[j]-g[j]);
            if (sy>1e-12 && isfinite(sy)) {
                if (h==HISTORY) {
                    memmove(s,s+p,(HISTORY-1)*p*sizeof(*s));
                    memmove(y,y+p,(HISTORY-1)*p*sizeof(*y));
                    memmove(rho,rho+1,(HISTORY-1)*sizeof(*rho)); --h;
                }
                for (j=0;j<p;++j) { s[h*p+j]=newx[j]-x[j]; y[h*p+j]=newg[j]-g[j]; }
                rho[h++]=1/sy;
            }
        }
        memcpy(x,newx,p*sizeof(*x)); memcpy(g,newg,p*sizeof(*g));
        improvement=fx-newfx; fx=newfx; iterations=it+1;
        if (improvement<=1e-15*fabs(fx)) { converged=max_abs(g,p)<sqrt(tolerance); break; }
    }
    for (c=0;c<k;++c) {
        double bias=x[c*(d+1)+d];
        for (j=0;j<d;++j) {
            double w=x[c*(d+1)+j]*factor[j];
            if (!isfinite(w)) return GF_OVERFLOW;
            weights[c*d+j]=w; bias-=w*mean[j];
        }
        if (!isfinite(bias)) return GF_OVERFLOW;
        biases[c]=bias;
    }
    report->loss=fx; report->iterations=iterations; report->converged=converged;
    return GF_OK;
}
