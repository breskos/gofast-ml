/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/loss.h"
#include <math.h>

static int is_interval(gf_regression_loss_kind kind) { return kind>=GF_LOSS_INTERVAL_SQUARED && kind<=GF_LOSS_INTERVAL_HUBER; }
static gf_status loss_validate(const gf_regression_loss_config *c,size_t outputs,size_t targets) {
    size_t i;
    if (!c || !outputs || c->kind<GF_LOSS_SQUARED || c->kind>GF_LOSS_INTERVAL_HUBER) return GF_INVALID_ARGUMENT;
    if (c->kind==GF_LOSS_GAUSSIAN) {
        if (outputs<2 || outputs%2 || targets!=outputs/2) return GF_DIMENSION_MISMATCH;
        if (!isfinite(c->beta) || c->beta<0 || c->beta>1) return GF_INVALID_ARGUMENT;
    } else if (is_interval(c->kind)) {
        if (c->kind==GF_LOSS_INTERVAL_HUBER && (!isfinite(c->delta) || c->delta<0)) return GF_INVALID_ARGUMENT;
        if (outputs!=3 || targets!=1) return GF_DIMENSION_MISMATCH;
        if (!c->levels || c->level_count!=2 || !(c->levels[0]>0 && c->levels[0]<c->levels[1] && c->levels[1]<1))
            return GF_INVALID_ARGUMENT;
    } else {
        if (targets!=outputs) return GF_DIMENSION_MISMATCH;
        if (c->kind==GF_LOSS_HUBER && (!isfinite(c->delta) || c->delta<0)) return GF_INVALID_ARGUMENT;
        if (c->kind==GF_LOSS_QUANTILE) {
            if (c->level_count!=0 && c->level_count!=1 && c->level_count!=outputs) return GF_DIMENSION_MISMATCH;
            if (c->level_count && !c->levels) return GF_INVALID_ARGUMENT;
            for (i=0;i<c->level_count;++i) if (!(c->levels[i]>0 && c->levels[i]<1)) return GF_INVALID_ARGUMENT;
        }
    }
    return GF_OK;
}
static double huber(double diff,double delta,double *gradient) {
    double d=delta?delta:1,a=fabs(diff); if (a<=d) { *gradient=diff; return .5*diff*diff; }
    *gradient=d*((diff>0)-(diff<0)); return d*(a-.5*d);
}
static double quantile(double y,double target,double alpha,int midpoint,double *gradient) {
    double diff=target-y;
    if (diff>0) { *gradient=-alpha; return alpha*diff; }
    *gradient=diff==0 && midpoint?.5-alpha:1-alpha; return -(1-alpha)*diff;
}
gf_status gf_regression_loss_evaluate(const gf_regression_loss_config *c,const double *y,size_t n,
                                       const double *target,size_t nt,double *gradient,size_t ng,double *loss) {
    size_t i; double sum=0; gf_status status;
    if (!y || !target || !gradient || !loss) return GF_INVALID_ARGUMENT;
    status=loss_validate(c,n,nt); if (status!=GF_OK) return status;
    if (ng!=n) return GF_DIMENSION_MISMATCH;
    for (i=0;i<n;++i) if (!isfinite(y[i])) return GF_INVALID_ARGUMENT;
    for (i=0;i<nt;++i) if (!isfinite(target[i])) return GF_INVALID_ARGUMENT;
    if (c->kind==GF_LOSS_GAUSSIAN) {
        const double log_two_pi=1.83787706640934548356; size_t m=n/2;
        for (i=0;i<m;++i) {
            double s=fmax(-30,fmin(30,y[m+i])),inverse=exp(-s),diff=y[i]-target[i];
            double w=c->beta?exp(c->beta*s):1,term=diff*diff*inverse;
            sum+=w*.5*(log_two_pi+s+term);
            gradient[i]=w*diff*inverse;
            gradient[m+i]=y[m+i]==s?w*.5*(1-term):0;
        }
    } else if (is_interval(c->kind)) {
        double diff=y[0]-target[0];
        if (c->kind==GF_LOSS_INTERVAL_ABSOLUTE) { gradient[0]=(diff>0)-(diff<0); sum=fabs(diff); } else if (c->kind==GF_LOSS_INTERVAL_HUBER) sum=huber(diff,c->delta,&gradient[0]); else { gradient[0]=diff; sum=.5*diff*diff; }
        for (i=0;i<2;++i) sum+=quantile(y[i+1],target[0],c->levels[i],0,&gradient[i+1]);
    } else for (i=0;i<n;++i) {
        double diff=y[i]-target[i],a=fabs(diff);
        switch (c->kind) {
        case GF_LOSS_SQUARED: gradient[i]=diff; sum+=.5*diff*diff; break;
        case GF_LOSS_ABSOLUTE: gradient[i]=(diff>0)-(diff<0); sum+=a; break;
        case GF_LOSS_HUBER: sum+=huber(diff,c->delta,&gradient[i]); break;
        case GF_LOSS_QUANTILE: {
            double q=c->level_count?c->levels[c->level_count==1?0:i]:.5;
            sum+=quantile(y[i],target[i],q,1,&gradient[i]); break;
        }
        default: return GF_INVALID_ARGUMENT;
        }
    }
    if (!isfinite(sum)) return GF_OVERFLOW;
    for (i=0;i<n;++i) if (!isfinite(gradient[i])) return GF_OVERFLOW;
    *loss=sum; return GF_OK;
}
gf_status gf_regression_loss_gradient(size_t row,const double *y,size_t n,double *gradient,void *user,double *loss) {
    gf_regression_loss_context *c=(gf_regression_loss_context *)user;
    size_t i; double l,w=1,dot=0; gf_status status;
    if (!c || !y || !gradient || !loss || !c->targets || row>=c->rows || !c->targets_per_row ||
        c->activation<GF_SIGMOID || c->activation>GF_SOFTMAX || (c->weights && c->weight_count!=c->rows) ||
        (!c->weights && c->weight_count)) return GF_INVALID_ARGUMENT;
    if (c->rows>SIZE_MAX/c->targets_per_row || c->rows*c->targets_per_row>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    if (c->weights) { w=c->weights[row]; if (!isfinite(w) || w<0) return GF_INVALID_ARGUMENT; }
    status=gf_regression_loss_evaluate(&c->loss,y,n,c->targets+row*c->targets_per_row,c->targets_per_row,gradient,n,&l);
    if (status!=GF_OK) return status;
    if (c->activation==GF_SOFTMAX) for (i=0;i<n;++i) dot+=gradient[i]*y[i];
    for (i=0;i<n;++i) {
        double g=gradient[i];
        switch (c->activation) {
        case GF_SIGMOID: g*=y[i]*(1-y[i]); break;
        case GF_TANH: g*=1-y[i]*y[i]; break;
        case GF_RELU: if (y[i]<=0) g=0; break;
        case GF_SOFTMAX: g=y[i]*(g-dot); break;
        case GF_LINEAR: break;
        }
        gradient[i]=w*g; if (!isfinite(gradient[i])) return GF_OVERFLOW;
    }
    l*=w; if (!isfinite(l)) return GF_OVERFLOW; *loss=l; return GF_OK;
}
gf_status gf_regression_loss_batch_gradient(const double *outputs,size_t rows,size_t n,double *gradients,
                                             void *user,double *total_loss) {
    gf_regression_loss_context *c=(gf_regression_loss_context *)user; size_t i; double total=0; gf_status status;
    if (!c || !outputs || !gradients || !total_loss || !rows || !n) return GF_INVALID_ARGUMENT;
    if (rows!=c->rows) return GF_DIMENSION_MISMATCH;
    if (rows>SIZE_MAX/n || rows*n>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    for (i=0;i<rows;++i) {
        double loss;
        status=gf_regression_loss_gradient(i,outputs+i*n,n,gradients+i*n,user,&loss); if (status!=GF_OK) return status;
        total+=loss; if (!isfinite(total)) return GF_OVERFLOW;
    }
    *total_loss=total; return GF_OK;
}
