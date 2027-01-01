/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/anomaly.h"
#include "gofast/random.h"
#include <math.h>
#include <string.h>

static gf_status config_for(size_t d,const gf_hst_config *in,gf_hst_config *out) {
    if (!d || !in || !out) return GF_INVALID_ARGUMENT;
    *out=*in;
    if (!out->trees) out->trees=25;
    if (!out->depth) out->depth=8;
    if (!out->window) out->window=256;
    if (!out->share) out->share=.01;
    if (!out->seed) out->seed=1;
    if (out->trees>1000 || out->depth>16 || out->window<10 || out->window>((size_t)1<<20) ||
        !isfinite(out->share) || out->share<=0 || out->share>=.5 ||
        out->trees>((size_t)1<<22)/( (size_t)1<<out->depth ) ||
        d>UINT32_MAX || d>((size_t)1<<26)/out->window) return GF_INVALID_ARGUMENT;
    return GF_OK;
}
gf_status gf_hst_workspace(size_t d,const gf_hst_config *config,size_t *doubles,size_t *dims,size_t *masses) {
    gf_hst_config c; size_t internal,nodes,nd,window_values,base; gf_status status;
    if (!doubles || !dims || !masses) return GF_INVALID_ARGUMENT;
    status=config_for(d,config,&c); if (status!=GF_OK) return status;
    internal=((size_t)1<<c.depth)-1; nodes=((size_t)1<<(c.depth+1))-1;
    if (c.trees>SIZE_MAX/internal || c.trees>SIZE_MAX/nodes || d>SIZE_MAX/c.window) return GF_OVERFLOW;
    nd=c.trees*internal; *masses=c.trees*nodes; *dims=nd; window_values=c.window*d;
    if (d>SIZE_MAX/4 || window_values>(SIZE_MAX-4*d)/2) return GF_OVERFLOW;
    base=4*d+2*window_values;
    if (c.window>SIZE_MAX-base || nd>SIZE_MAX-base-c.window) return GF_OVERFLOW;
    *doubles=base+c.window+nd;
    if (*doubles>SIZE_MAX/sizeof(double) || *dims>SIZE_MAX/sizeof(uint32_t) ||
        *masses>SIZE_MAX/sizeof(uint32_t)) return GF_OVERFLOW;
    return GF_OK;
}
gf_status gf_hst_init(gf_hst *det,size_t d,const gf_hst_config *config,double *storage,size_t ns,
                       uint32_t *dim_storage,size_t nd,uint32_t *mass_storage,size_t nm) {
    size_t ds,is,ms; gf_hst_config c; gf_hst out; gf_status status;
    if (!det || !storage || !dim_storage || !mass_storage) return GF_INVALID_ARGUMENT;
    status=gf_hst_workspace(d,config,&ds,&is,&ms); if (status!=GF_OK) return status;
    if (ns<ds || nd<is || nm<ms) return GF_BUFFER_TOO_SMALL;
    status=config_for(d,config,&c); if (status!=GF_OK) return status;
    memset(&out,0,sizeof(out)); out.config=c; out.dimensions=d;
    out.internal=((size_t)1<<c.depth)-1; out.nodes=((size_t)1<<(c.depth+1))-1;
    out.low=storage; out.high=out.low+d; out.work_low=out.high+d; out.work_high=out.work_low+d;
    out.splits=out.work_high+d; out.scores=out.splits+c.trees*out.internal;
    out.windows[0]=out.scores+c.window; out.windows[1]=out.windows[0]+c.window*d;
    out.dimensions_by_node=dim_storage; out.mass=mass_storage;
    *det=out; return GF_OK;
}
static gf_status node(gf_hst *d,size_t base,size_t i,gf_random *rng) {
    size_t q; double mid,old; gf_status status;
    if (i>=d->internal) return GF_OK;
    q=(size_t)gf_random_below(rng,d->dimensions);
    mid=d->work_low[q]*.5+d->work_high[q]*.5;
    if (!isfinite(mid)) return GF_OVERFLOW;
    d->dimensions_by_node[base+i]=(uint32_t)q; d->splits[base+i]=mid;
    old=d->work_high[q]; d->work_high[q]=mid;
    status=node(d,base,2*i+1,rng); d->work_high[q]=old; if (status!=GF_OK) return status;
    old=d->work_low[q]; d->work_low[q]=mid;
    status=node(d,base,2*i+2,rng); d->work_low[q]=old; return status;
}
/* Draws the half-spaces for the range low to high, from the seed and the
 * number of the build. */
static gf_status grow(gf_hst *d) {
    size_t q,t; gf_random rng; gf_random_seed(&rng,d->config.seed,d->builds);
    for (t=0;t<d->config.trees;++t) {
        gf_status status;
        for (q=0;q<d->dimensions;++q) {
            double span=d->high[q]-d->low[q],u=gf_random_uniform(&rng),s,ext;
            if (!isfinite(span)) return GF_OVERFLOW;
            if (span==0) span=fmax(fabs(d->low[q]),1);
            s=d->low[q]+u*span; ext=2*fmax(u,1-u)*span;
            d->work_low[q]=s-ext; d->work_high[q]=s+ext;
            if (!isfinite(d->work_low[q]) || !isfinite(d->work_high[q])) return GF_OVERFLOW;
        }
        status=node(d,t*d->internal,0,&rng); if (status!=GF_OK) return status;
    }
    return GF_OK;
}
static gf_status build(gf_hst *d) {
    size_t i,q,from=d->ready?d->config.window/2:0;
    double *current=d->windows[d->current_window];
    for (q=0;q<d->dimensions;++q) { d->low[q]=INFINITY; d->high[q]=-INFINITY; }
    for (i=from;i<d->config.window;++i) for (q=0;q<d->dimensions;++q) {
        double v=current[i*d->dimensions+q];
        if (v<d->low[q]) d->low[q]=v;
        if (v>d->high[q]) d->high[q]=v;
    }
    if (d->builds==UINT64_MAX) return GF_OVERFLOW;
    ++d->builds; return grow(d);
}
static int outside(const gf_hst *d) {
    size_t i,q,far=0; const double *current=d->windows[d->current_window];
    for (i=0;i<d->config.window;++i) for (q=0;q<d->dimensions;++q) {
        double v=current[i*d->dimensions+q],margin=d->high[q]*.5-d->low[q]*.5;
        if (v<d->low[q]-margin || v>d->high[q]+margin) { ++far; break; }
    }
    return far>d->config.window/2;
}
static double raw(const gf_hst *d,const double *x,uint32_t self) {
    size_t t; uint32_t limit=(uint32_t)(d->config.window/100); double sum=0;
    for (t=0;t<d->config.trees;++t) {
        size_t n=0,level=0,ib=t*d->internal,mb=t*d->nodes;
        for (;;) {
            uint32_t mass=d->mass[mb+n]-self;
            if (mass<limit || n>=d->internal) { sum+=(double)mass*(double)((uint32_t)1<<level); break; }
            n=x[d->dimensions_by_node[ib+n]]>=d->splits[ib+n]?2*n+2:2*n+1; ++level;
        }
    }
    return sum;
}
static void sift(double *a,size_t root,size_t n) {
    for (;;) {
        size_t child; double tmp;
        if (root>=n/2) return;
        child=2*root+1; if (child+1<n && a[child+1]>a[child]) ++child;
        if (a[child]<=a[root]) return;
        tmp=a[root]; a[root]=a[child]; a[child]=tmp; root=child;
    }
}
static void sort(double *a,size_t n) {
    size_t i;
    for (i=n/2;i>0;--i) sift(a,i-1,n);
    for (i=n;i>1;--i) { double tmp=a[0]; a[0]=a[i-1]; a[i-1]=tmp; sift(a,0,i-1); }
}
static void count(gf_hst *d,size_t ref) {
    size_t i,t; const double *reference=d->windows[ref];
    memset(d->mass,0,d->config.trees*d->nodes*sizeof(*d->mass));
    for (i=0;i<d->config.window;++i) for (t=0;t<d->config.trees;++t) {
        const double *x=reference+i*d->dimensions; size_t n=0,ib=t*d->internal,mb=t*d->nodes;
        for (;;) {
            ++d->mass[mb+n]; if (n>=d->internal) break;
            n=x[d->dimensions_by_node[ib+n]]>=d->splits[ib+n]?2*n+2:2*n+1;
        }
    }
    for (i=0;i<d->config.window;++i) d->scores[i]=raw(d,reference+i*d->dimensions,1);
    sort(d->scores,d->config.window);
}
static gf_status check(const gf_hst *d,const double *input,size_t n) {
    size_t i;
    if (!d || !input || !d->dimensions || !d->windows[0] || !d->windows[1] || !d->splits ||
        !d->mass || !d->dimensions_by_node) return GF_INVALID_ARGUMENT;
    if (n!=d->dimensions) return GF_DIMENSION_MISMATCH;
    for (i=0;i<n;++i) if (!isfinite(input[i])) return GF_INVALID_ARGUMENT;
    return GF_OK;
}
gf_status gf_hst_learn(gf_hst *d,const double *input,size_t n) {
    size_t ref; gf_status status=check(d,input,n);
    if (status!=GF_OK) return status;
    if (d->seen==UINT64_MAX) return GF_OVERFLOW;
    if (d->current_count>=d->config.window) return GF_INVALID_ARGUMENT;
    memcpy(d->windows[d->current_window]+d->current_count*d->dimensions,input,n*sizeof(*input));
    ++d->current_count; ++d->seen;
    if (d->current_count<d->config.window) return GF_OK;
    if (!d->ready || outside(d)) { status=build(d); if (status!=GF_OK) return status; }
    ref=d->current_window; count(d,ref); d->current_window=1-ref; d->current_count=0; d->ready=1;
    return GF_OK;
}
gf_status gf_hst_score(const gf_hst *d,const double *input,size_t n,double *score) {
    size_t lo=0,hi; double value; gf_status status=check(d,input,n);
    if (status!=GF_OK) return status;
    if (!score) return GF_INVALID_ARGUMENT;
    if (!d->ready) return GF_END;
    value=raw(d,input,0); hi=d->config.window;
    while (lo<hi) { size_t mid=lo+(hi-lo)/2; if (d->scores[mid]<value) lo=mid+1; else hi=mid; }
    *score=(double)(d->config.window-lo)/(double)d->config.window; return GF_OK;
}
gf_status gf_hst_threshold(const gf_hst *d,double *threshold) {
    if (!d || !threshold || !isfinite(d->config.share) || d->config.share<=0 || d->config.share>=.5)
        return GF_INVALID_ARGUMENT;
    *threshold=1-d->config.share; return GF_OK;
}
gf_status gf_hst_restore(gf_hst *d,uint64_t builds) {
    gf_status status;
    if (!d || !d->dimensions || !d->windows[0] || !builds) return GF_INVALID_ARGUMENT;
    d->builds=builds; status=grow(d); if (status!=GF_OK) return status;
    count(d,0); d->current_window=1; d->current_count=0; d->ready=1; return GF_OK;
}
