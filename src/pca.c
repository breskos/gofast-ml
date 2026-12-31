/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/pca.h"
#include "gofast/scaler.h"
#include <float.h>
#include <math.h>
#include <string.h>

gf_status gf_pca_workspace(size_t d, size_t *count) {
    size_t square;
    if (!d || !count) return GF_INVALID_ARGUMENT;
    if (d>SIZE_MAX/d) return GF_OVERFLOW;
    square=d*d;
    if (d>SIZE_MAX/2 || square>(SIZE_MAX-2*d)/2 || square>SIZE_MAX/100) return GF_OVERFLOW;
    *count=2*square+2*d;
    return *count>SIZE_MAX/sizeof(double)?GF_OVERFLOW:GF_OK;
}
gf_status gf_pca_fit(gf_pca *model, const double *points, size_t rows, size_t d,
                      const gf_pca_config *config, double *mean, double *scale,
                      double *directions, size_t direction_count, double *variance,
                      double *scratch, size_t scratch_count) {
    size_t need,square,i,j,k,p=0,q=0,iter,limit,keep; double *avg,*factor,*a,*v,total=0;
    gf_status status;
    if (!model || !points || !config || !mean || !scale || !directions || !variance || !scratch || rows<2 ||
        !isfinite(config->min_explained) || config->min_explained<0 || config->min_explained>1 ||
        (config->standardize!=0 && config->standardize!=1) || (config->whiten!=0 && config->whiten!=1))
        return GF_INVALID_ARGUMENT;
    status=gf_pca_workspace(d,&need); if (status!=GF_OK) return status;
    if (rows>SIZE_MAX/d || rows*d>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    if (config->components>d) return GF_INVALID_ARGUMENT;
    square=d*d;
    if (direction_count<square || scratch_count<need) return GF_BUFFER_TOO_SMALL;
    avg=scratch; factor=avg+d; a=factor+d; v=a+square;
    status=gf_scaler_fit(points,rows,d,GF_STANDARDIZE,avg,factor); if (status!=GF_OK) return status;
    if (!config->standardize) for (i=0;i<d;++i) factor[i]=1;
    memset(a,0,square*sizeof(*a)); memset(v,0,square*sizeof(*v));
    for (i=0;i<d;++i) v[i*d+i]=1;
    for (k=0;k<rows;++k) for (i=0;i<d;++i) {
        double xi=(points[k*d+i]-avg[i])*factor[i];
        if (!isfinite(xi)) return GF_OVERFLOW;
        for (j=0;j<=i;++j) {
            double xj=(points[k*d+j]-avg[j])*factor[j];
            a[i*d+j]+=xi*xj;
            if (!isfinite(a[i*d+j])) return GF_OVERFLOW;
        }
    }
    for (i=0;i<d;++i) for (j=0;j<=i;++j) {
        a[i*d+j]/=(double)(rows-1); a[j*d+i]=a[i*d+j];
    }
    limit=100*square;
    for (iter=0;iter<limit;++iter) {
        double largest=0, diagonal=0;
        for (i=0;i<d;++i) {
            diagonal=fmax(diagonal,fabs(a[i*d+i]));
            for (j=i+1;j<d;++j) if (fabs(a[i*d+j])>largest) {
                largest=fabs(a[i*d+j]); p=i; q=j;
            }
        }
        if (largest<=DBL_EPSILON*diagonal*(double)d) break;
        {
            double app=a[p*d+p], aqq=a[q*d+q], apq=a[p*d+q];
            double angle=0.5*atan2(apq,0.5*aqq-0.5*app), cs=cos(angle), sn=sin(angle);
            for (i=0;i<d;++i) if (i!=p && i!=q) {
                double aip=a[i*d+p], aiq=a[i*d+q];
                a[i*d+p]=a[p*d+i]=cs*aip-sn*aiq;
                a[i*d+q]=a[q*d+i]=sn*aip+cs*aiq;
            }
            a[p*d+p]=cs*cs*app-2*cs*sn*apq+sn*sn*aqq;
            a[q*d+q]=sn*sn*app+2*cs*sn*apq+cs*cs*aqq;
            a[p*d+q]=a[q*d+p]=0;
            for (i=0;i<d;++i) {
                double vip=v[i*d+p], viq=v[i*d+q];
                v[i*d+p]=cs*vip-sn*viq; v[i*d+q]=sn*vip+cs*viq;
            }
            if (!isfinite(a[p*d+p]) || !isfinite(a[q*d+q])) return GF_OVERFLOW;
        }
    }
    if (iter==limit) return GF_OVERFLOW;
    for (i=0;i<d;++i) {
        size_t best=i;
        for (j=i+1;j<d;++j) if (a[j*d+j]>a[best*d+best]) best=j;
        if (best!=i) {
            double tmp=a[i*d+i]; a[i*d+i]=a[best*d+best]; a[best*d+best]=tmp;
            for (j=0;j<d;++j) { tmp=v[j*d+i]; v[j*d+i]=v[j*d+best]; v[j*d+best]=tmp; }
        }
        total+=fmax(a[i*d+i],0);
        if (!isfinite(total)) return GF_OVERFLOW;
    }
    keep=config->components?config->components:d;
    if (!config->components && config->min_explained>0 && total>0) {
        double sum=0;
        for (i=0;i<d;++i) { sum+=fmax(a[i*d+i],0); if (sum>=config->min_explained*total*(1-1e-12)) { keep=i+1; break; } }
    }
    for (i=0;i<d;++i) if (!isfinite(1/factor[i])) return GF_OVERFLOW;
    for (i=0;i<d;++i) { mean[i]=avg[i]; scale[i]=1/factor[i]; }
    for (i=0;i<keep;++i) {
        size_t biggest=0; double sign;
        variance[i]=fmax(a[i*d+i],0);
        for (j=1;j<d;++j) if (fabs(v[j*d+i])>fabs(v[biggest*d+i])) biggest=j;
        sign=v[biggest*d+i]<0?-1:1;
        for (j=0;j<d;++j) directions[i*d+j]=sign*v[j*d+i];
    }
    model->features=d; model->components=keep; model->mean=mean; model->scale=scale;
    model->directions=directions; model->variance=variance; model->total_variance=total; model->whiten=config->whiten;
    return GF_OK;
}
static gf_status valid(const gf_pca *model) {
    size_t i,d,k;
    if (!model || !model->mean || !model->scale || !model->directions || !model->variance ||
        !model->features || !model->components || model->components>model->features ||
        (model->whiten!=0 && model->whiten!=1) || !isfinite(model->total_variance) || model->total_variance<0)
        return GF_INVALID_ARGUMENT;
    d=model->features; k=model->components;
    if (d>SIZE_MAX/k) return GF_OVERFLOW;
    for (i=0;i<d;++i) if (!isfinite(model->mean[i]) || !isfinite(model->scale[i]) || model->scale[i]<=0) return GF_INVALID_ARGUMENT;
    for (i=0;i<k;++i) if (!isfinite(model->variance[i]) || model->variance[i]<0) return GF_INVALID_ARGUMENT;
    for (i=0;i<k*d;++i) if (!isfinite(model->directions[i])) return GF_INVALID_ARGUMENT;
    return GF_OK;
}
gf_status gf_pca_transform(const gf_pca *m, const double *input, size_t ni, double *output, size_t no) {
    size_t i,j; gf_status status=valid(m);
    if (status!=GF_OK) return status;
    if (!input || !output) return GF_INVALID_ARGUMENT;
    if (ni!=m->features || no!=m->components) return GF_DIMENSION_MISMATCH;
    for (i=0;i<m->components;++i) {
        double sum=0;
        for (j=0;j<m->features;++j) {
            if (!isfinite(input[j])) return GF_INVALID_ARGUMENT;
            sum+=m->directions[i*m->features+j]*(input[j]-m->mean[j])/m->scale[j];
        }
        if (m->whiten && m->variance[i]>0) sum/=sqrt(m->variance[i]);
        if (!isfinite(sum)) return GF_OVERFLOW;
        output[i]=sum;
    }
    return GF_OK;
}
gf_status gf_pca_inverse(const gf_pca *m, const double *input, size_t ni, double *output, size_t no) {
    size_t i,j; gf_status status=valid(m);
    if (status!=GF_OK) return status;
    if (!input || !output) return GF_INVALID_ARGUMENT;
    if (ni!=m->components || no!=m->features) return GF_DIMENSION_MISMATCH;
    for (j=0;j<m->features;++j) {
        double sum=0;
        for (i=0;i<m->components;++i) {
            double z=input[i]; if (!isfinite(z)) return GF_INVALID_ARGUMENT;
            if (m->whiten && m->variance[i]>0) z*=sqrt(m->variance[i]);
            sum+=z*m->directions[i*m->features+j];
        }
        sum=sum*m->scale[j]+m->mean[j];
        if (!isfinite(sum)) return GF_OVERFLOW;
        output[j]=sum;
    }
    return GF_OK;
}
gf_status gf_pca_explained_ratio(const gf_pca *m, double *output, size_t count) {
    size_t i; gf_status status=valid(m);
    if (status!=GF_OK) return status;
    if (!output) return GF_INVALID_ARGUMENT;
    if (count!=m->components) return GF_DIMENSION_MISMATCH;
    for (i=0;i<count;++i) output[i]=m->total_variance?m->variance[i]/m->total_variance:0;
    return GF_OK;
}
