/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/linear.h"
#include "gofast/scaler.h"
#include <math.h>
#include <string.h>

gf_status gf_linear_predict(const double *w, size_t d, double bias,
                            const double *x, size_t nx, double *result) {
    size_t i; double sum = bias;
    if (!w || !x || !result || !d || !isfinite(bias)) return GF_INVALID_ARGUMENT;
    if (nx != d) return GF_DIMENSION_MISMATCH;
    for (i=0; i<d; ++i) {
        if (!isfinite(w[i]) || !isfinite(x[i])) return GF_INVALID_ARGUMENT;
        sum += w[i]*x[i];
    }
    if (!isfinite(sum)) return GF_OVERFLOW;
    *result=sum; return GF_OK;
}

gf_status gf_logistic_probabilities(const double *w, const double *b,
    size_t classes, size_t features, const double *x, size_t nx,
    double *p, size_t np) {
    size_t i; double max, sum=0; gf_status status;
    if (!w || !b || !x || !p || classes<2 || !features) return GF_INVALID_ARGUMENT;
    if (features > SIZE_MAX / classes) return GF_OVERFLOW;
    if (nx != features || np != classes) return GF_DIMENSION_MISMATCH;
    for (i=0; i<classes; ++i) {
        status=gf_linear_predict(w+i*features,features,b[i],x,nx,&p[i]);
        if (status != GF_OK) return status;
    }
    max=p[0]; for (i=1; i<classes; ++i) if (p[i]>max) max=p[i];
    for (i=0; i<classes; ++i) { p[i]=exp(p[i]-max); sum+=p[i]; }
    for (i=0; i<classes; ++i) p[i]/=sum;
    return GF_OK;
}

gf_status gf_linear_fit_workspace(size_t d, size_t *count) {
    size_t square;
    if (!d || !count) return GF_INVALID_ARGUMENT;
    if (d>SIZE_MAX/d) return GF_OVERFLOW;
    square=d*d;
    if (d>SIZE_MAX/3 || square>(SIZE_MAX-3*d)/2) return GF_OVERFLOW;
    *count=2*square+3*d;
    if (*count>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    return GF_OK;
}

static int cholesky(double *a, size_t d) {
    size_t i,j,k;
    for (j=0;j<d;++j) {
        double v=a[j*d+j];
        for (k=0;k<j;++k) v-=a[j*d+k]*a[j*d+k];
        if (!(v>0) || !isfinite(v)) return 0;
        a[j*d+j]=sqrt(v);
        for (i=j+1;i<d;++i) {
            v=a[i*d+j];
            for (k=0;k<j;++k) v-=a[i*d+k]*a[j*d+k];
            a[i*d+j]=v/a[j*d+j];
        }
    }
    return 1;
}

static gf_status linear_fit(const double *data, size_t nd, const double *target, size_t nt,
                        const double *sample_weights, size_t nw, size_t rows, size_t d,
                        double l2, double *weights, double *bias, double *scratch, size_t ns) {
    size_t needed, i,j,k,attempt, square; double *mean,*inv,*rhs,*matrix,*lower;
    double ym=0, total=0, trace=0, jitter=0, b; gf_status status;
    if (!data || !target || !weights || !bias || !scratch || rows<2 || !isfinite(l2) || l2<0) return GF_INVALID_ARGUMENT;
    status=gf_linear_fit_workspace(d,&needed); if (status!=GF_OK) return status;
    if (rows>SIZE_MAX/d) return GF_OVERFLOW;
    if (nd!=rows*d || nt!=rows || (sample_weights && nw!=rows)) return GF_DIMENSION_MISMATCH;
    if (ns<needed) return GF_BUFFER_TOO_SMALL;
    square=d*d; mean=scratch; inv=mean+d; rhs=inv+d; matrix=rhs+d; lower=matrix+square;
    status=gf_scaler_fit(data,rows,d,GF_STANDARDIZE,mean,inv); if (status!=GF_OK) return status;
    for (i=0;i<rows;++i) {
        double sw=sample_weights?sample_weights[i]:1;
        if (!isfinite(target[i]) || !isfinite(sw) || sw<0) return GF_INVALID_ARGUMENT;
        if (sw==0) sw=1;
        total+=sw; ym+=sw*target[i];
    }
    if (!isfinite(total) || !isfinite(ym)) return GF_OVERFLOW;
    ym/=total;
    if (sample_weights) {
        for (j=0;j<d;++j) mean[j]=0;
        for (i=0;i<rows;++i) {
            double sw=sample_weights[i]==0?1:sample_weights[i];
            for (j=0;j<d;++j) mean[j]+=sw*data[i*d+j];
        }
        for (j=0;j<d;++j) { mean[j]/=total; if (!isfinite(mean[j])) return GF_OVERFLOW; }
    }
    memset(rhs,0,d*sizeof(*rhs)); memset(matrix,0,square*sizeof(*matrix));
    for (i=0;i<rows;++i) for (j=0;j<d;++j) {
        double z=(data[i*d+j]-mean[j])*inv[j];
        double sw=sample_weights?(sample_weights[i]==0?1:sample_weights[i]):1;
        rhs[j]+=sw*z*(target[i]-ym);
        for (k=0;k<=j;++k) matrix[j*d+k]+=sw*z*(data[i*d+k]-mean[k])*inv[k];
    }
    for (j=0;j<d;++j) {
        rhs[j]/=total;
        for (k=0;k<=j;++k) { matrix[j*d+k]/=total; matrix[k*d+j]=matrix[j*d+k]; }
        matrix[j*d+j]+=l2; trace+=matrix[j*d+j];
    }
    if (!isfinite(trace)) return GF_OVERFLOW;
    for (attempt=0;attempt<8;++attempt) {
        memcpy(lower,matrix,square*sizeof(*lower));
        for (j=0;j<d;++j) lower[j*d+j]+=jitter;
        if (cholesky(lower,d)) break;
        jitter=fmax(jitter*100,1e-10*fmax(trace/(double)d,1));
    }
    if (attempt==8) return GF_OVERFLOW;
    for (i=0;i<d;++i) { for (k=0;k<i;++k) rhs[i]-=lower[i*d+k]*rhs[k]; rhs[i]/=lower[i*d+i]; }
    for (i=d;i>0;--i) { j=i-1; for (k=j+1;k<d;++k) rhs[j]-=lower[k*d+j]*rhs[k]; rhs[j]/=lower[j*d+j]; }
    b=ym;
    for (j=0;j<d;++j) { rhs[j]*=inv[j]; b-=rhs[j]*mean[j]; if (!isfinite(rhs[j])) return GF_OVERFLOW; }
    if (!isfinite(b)) return GF_OVERFLOW;
    memcpy(weights,rhs,d*sizeof(*weights)); *bias=b; return GF_OK;
}

gf_status gf_linear_fit(const double *data, size_t nd, const double *target, size_t nt,
                        size_t rows, size_t d, double l2, double *weights, double *bias,
                        double *scratch, size_t ns) {
    return linear_fit(data,nd,target,nt,NULL,0,rows,d,l2,weights,bias,scratch,ns);
}
gf_status gf_linear_fit_weighted(const double *data, size_t nd, const double *target, size_t nt,
                                 const double *sample_weights, size_t nw, size_t rows, size_t d,
                                 double l2, double *weights, double *bias, double *scratch, size_t ns) {
    if (!sample_weights) return GF_INVALID_ARGUMENT;
    return linear_fit(data,nd,target,nt,sample_weights,nw,rows,d,l2,weights,bias,scratch,ns);
}
