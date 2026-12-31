/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/drift.h"
#include <math.h>
#include <string.h>

gf_status gf_page_hinkley_init(gf_page_hinkley *p) {
    if (!p) return GF_INVALID_ARGUMENT;
    p->delta=0.005; p->threshold=50; p->alpha=0.9999; p->min_samples=30;
    return gf_page_hinkley_reset(p);
}
gf_status gf_page_hinkley_reset(gf_page_hinkley *p) {
    if (!p) return GF_INVALID_ARGUMENT;
    p->count=0; p->mean=0; p->sum=0; p->min=0; return GF_OK;
}
gf_status gf_page_hinkley_add(gf_page_hinkley *p, double x, int *drift) {
    gf_page_hinkley next;
    if (!p || !drift || !isfinite(x)) return GF_INVALID_ARGUMENT;
    if (!isfinite(p->delta) || p->delta<=0 || !isfinite(p->threshold) || p->threshold<=0 ||
        !isfinite(p->alpha) || p->alpha<=0 || p->alpha>1 || !p->min_samples ||
        !isfinite(p->mean) || !isfinite(p->sum) || !isfinite(p->min)) return GF_INVALID_ARGUMENT;
    if (p->count==UINT64_MAX) return GF_OVERFLOW;
    next=*p; ++next.count; next.mean+=(x-next.mean)/(double)next.count;
    next.sum=next.alpha*next.sum+x-next.mean-next.delta;
    if (!isfinite(next.mean) || !isfinite(next.sum)) return GF_OVERFLOW;
    if (next.sum<next.min) next.min=next.sum;
    *drift=next.count>=next.min_samples && next.sum-next.min>next.threshold;
    if (*drift) gf_page_hinkley_reset(&next);
    *p=next; return GF_OK;
}

gf_status gf_adwin_init(gf_adwin *a, double delta, uint64_t min_window,
                        size_t max_buckets, uint64_t clock) {
    if (!a || !isfinite(delta) || delta<=0 || delta>=1 || !min_window ||
        min_window>UINT64_MAX/2 || max_buckets<2 || max_buckets>GF_ADWIN_MAX_BUCKETS || !clock)
        return GF_INVALID_ARGUMENT;
    memset(a,0,sizeof(*a)); a->delta=delta; a->min_window=min_window;
    a->max_buckets=max_buckets; a->clock=clock; return GF_OK;
}
gf_status gf_adwin_reset(gf_adwin *a) {
    if (!a) return GF_INVALID_ARGUMENT;
    memset(a->lengths,0,sizeof a->lengths); a->level_count=0; a->width=0;
    a->total=0; a->variance=0; a->ticks=0; a->change=0; return GF_OK;
}
double gf_adwin_mean(const gf_adwin *a) {
    return a && a->width ? a->total/(double)a->width : 0;
}
static gf_adwin_bucket merge(gf_adwin_bucket a, gf_adwin_bucket b) {
    gf_adwin_bucket c; double n1=(double)a.count,n2=(double)b.count,d=a.total/n1-b.total/n2;
    c.count=a.count+b.count; c.total=a.total+b.total;
    c.variance=a.variance+b.variance+n1*n2*d*d/(n1+n2); return c;
}
static void compress(gf_adwin *a) {
    size_t i;
    for (i=0;i<a->level_count && a->lengths[i]>a->max_buckets;++i) {
        gf_adwin_bucket b=merge(a->buckets[i][0],a->buckets[i][1]);
        a->lengths[i]-=2;
        memmove(a->buckets[i],a->buckets[i]+2,a->lengths[i]*sizeof(b));
        if (i+1==a->level_count) ++a->level_count;
        a->buckets[i+1][a->lengths[i+1]++]=b;
    }
}
static void drop_oldest(gf_adwin *a) {
    size_t top=a->level_count-1; gf_adwin_bucket b=a->buckets[top][0];
    double nb=(double)b.count,mean=b.total/nb;
    --a->lengths[top]; memmove(a->buckets[top],a->buckets[top]+1,a->lengths[top]*sizeof(b));
    while (a->level_count && !a->lengths[a->level_count-1]) --a->level_count;
    a->width-=b.count; a->total-=b.total;
    if (!a->width) { a->total=0; a->variance=0; return; }
    {
        double n=(double)a->width,d=mean-a->total/n;
        a->variance=fmax(a->variance-b.variance-nb*n*d*d/(nb+n),0);
    }
}
static int cut(gf_adwin *a) {
    size_t i,j; double n,v,dd,n0=0,t0=0;
    if (a->width<2*a->min_window) return 0;
    n=(double)a->width; v=a->variance/n; dd=log(2*log(n)/a->delta);
    for (i=a->level_count;i>0;--i) for (j=0;j<a->lengths[i-1];++j) {
        gf_adwin_bucket b=a->buckets[i-1][j]; double n1,diff,m,eps;
        n0+=(double)b.count; t0+=b.total; n1=n-n0;
        if (n1<(double)a->min_window) return 0;
        if (n0<(double)a->min_window) continue;
        diff=t0/n0-(a->total-t0)/n1;
        m=1/(n0-(double)a->min_window+1)+1/(n1-(double)a->min_window+1);
        eps=sqrt(2*m*v*dd)+(2.0/3)*dd*m;
        if (fabs(diff)>eps) { a->change=-diff; drop_oldest(a); return 1; }
    }
    return 0;
}
gf_status gf_adwin_add(gf_adwin *a, double x, int *drift) {
    size_t i; int changed=0; double total,variance;
    if (!a || !drift || !isfinite(x) || !a->clock || !a->min_window ||
        a->min_window>UINT64_MAX/2 || a->max_buckets<2 || a->max_buckets>GF_ADWIN_MAX_BUCKETS ||
        !isfinite(a->delta) || a->delta<=0 || a->delta>=1 || a->level_count>GF_ADWIN_LEVELS)
        return GF_INVALID_ARGUMENT;
    if (a->width==UINT64_MAX) return GF_OVERFLOW;
    if (a->level_count==GF_ADWIN_LEVELS) {
        for (i=0;i<GF_ADWIN_LEVELS && a->lengths[i]==a->max_buckets;++i) {}
        if (i==GF_ADWIN_LEVELS) return GF_OVERFLOW;
    }
    total=a->total+x; variance=a->variance;
    if (a->width) { double d=x-gf_adwin_mean(a); variance+=(double)a->width*d*d/(double)(a->width+1); }
    if (!isfinite(total) || !isfinite(variance)) return GF_OVERFLOW;
    /* Check every merge before mutating state, including overflow in the
     * bucket sum or variance for values outside the unit interval. */
    for (i=0;i<a->level_count && a->lengths[i]==a->max_buckets;++i) {
        gf_adwin_bucket combined=merge(a->buckets[i][0],a->buckets[i][1]);
        if (!isfinite(combined.total) || !isfinite(combined.variance)) return GF_OVERFLOW;
    }
    ++a->width; a->total=total; a->variance=variance;
    if (!a->level_count) a->level_count=1;
    a->buckets[0][a->lengths[0]++]=(gf_adwin_bucket){1,x,0};
    compress(a);
    if (++a->ticks==a->clock) {
        a->ticks=0;
        while (cut(a)) changed=1;
    }
    *drift=changed; return GF_OK;
}
