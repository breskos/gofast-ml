/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/gbdt.h"
#include <math.h>
static void sift(double *a,size_t root,size_t n) {
    while (root<n/2) {
        size_t child=root*2+1; double tmp;
        if (child+1<n && a[child]<a[child+1]) ++child;
        if (a[root]>=a[child]) break;
        tmp=a[root]; a[root]=a[child]; a[child]=tmp; root=child;
    }
}
static void sort(double *a,size_t n) {
    size_t i;
    for (i=n/2;i>0;--i) sift(a,i-1,n);
    for (i=n;i>1;--i) { double t=a[0]; a[0]=a[i-1]; a[i-1]=t; sift(a,0,i-1); }
}
gf_status gf_gbdt_quantile_sample_capacity(size_t rows,size_t *capacity) {
    size_t stride;
    if (!rows || !capacity) return GF_INVALID_ARGUMENT;
    stride=rows/50000+(rows%50000!=0);
    *capacity=(rows-1)/stride+1; return GF_OK;
}
gf_status gf_gbdt_quantile_bins_fit(gf_gbdt_bin_map *map,const double *data,size_t rows,size_t features,
                                      size_t bins,const unsigned char *categorical,double *edges,size_t edge_capacity,
                                      size_t *counts,size_t count_capacity,unsigned char *missing_flags,size_t missing_capacity,
                                      double *scratch,size_t scratch_capacity) {
    size_t need,stride,f,i; gf_status status;
    if (!map || !data || !rows || !features || bins<2 || bins>256 || !edges || !counts || !scratch ||
        (!missing_flags && missing_capacity)) return GF_INVALID_ARGUMENT;
    if (rows>SIZE_MAX/features || rows*features>SIZE_MAX/sizeof(double) ||
        features>SIZE_MAX/(bins-1) || features*(bins-1)>SIZE_MAX/sizeof(double) ||
        features>SIZE_MAX/sizeof(size_t)) return GF_OVERFLOW;
    status=gf_gbdt_quantile_sample_capacity(rows,&need); if (status!=GF_OK) return status;
    if (edge_capacity<features*(bins-1) || count_capacity<features || scratch_capacity<need ||
        (missing_flags && missing_capacity<features)) return GF_BUFFER_TOO_SMALL;
    stride=rows/50000+(rows%50000!=0);
    for (f=0;f<features;++f) {
        size_t n=0,k,ne=0,distinct=0,effective=bins; int missing=0; double *column=edges+f*(bins-1);
        if (categorical && categorical[f]>1) return GF_INVALID_ARGUMENT;
        for (i=0;i<rows;++i) {
            double x=data[i*features+f];
            if (isinf(x)) return GF_INVALID_ARGUMENT;
            if (isnan(x)) missing=1;
            else if (categorical && categorical[f] && (x<0 || x>254 || trunc(x)!=x)) return GF_INVALID_ARGUMENT;
        }
        if (missing_flags) missing_flags[f]=(unsigned char)missing;
        if (categorical && categorical[f]) { counts[f]=0; continue; }
        if (missing && effective>255) effective=255;
        for (i=0;i<rows;i+=stride) { double x=data[i*features+f]; if (!isnan(x)) scratch[n++]=x; }
        if (!n) { counts[f]=0; continue; }
        sort(scratch,n);
        for (k=1;k<effective;++k) {
            double q=scratch[(k*n)/effective];
            if (!ne || q>column[ne-1]) column[ne++]=q;
        }
        if (ne && column[ne-1]>=scratch[n-1]) --ne;
        for (i=0;i<n;++i) if (!i || scratch[i]!=scratch[i-1]) ++distinct;
        if (distinct<=effective) {
            ne=0;
            for (i=1;i<n;++i) if (scratch[i]!=scratch[i-1]) {
                double delta=scratch[i]-scratch[i-1];
                double midpoint=isfinite(delta)?scratch[i-1]+delta/2:scratch[i-1]/2+scratch[i]/2;
                if (!isfinite(midpoint)) return GF_OVERFLOW;
                column[ne++]=midpoint;
            }
        }
        counts[f]=ne;
    }
    map->edges=edges; map->counts=counts; map->has_missing=missing_flags;
    map->binned=NULL; map->binned_rows=0; map->binned_count=0; map->features=features; map->edge_stride=bins-1; return GF_OK;
}

gf_status gf_gbdt_bin_map_encode(const gf_gbdt_bin_map *map,const double *data,size_t rows,size_t features,
                                  const unsigned char *categorical,uint8_t *output,size_t capacity,gf_gbdt_bin_map *out) {
    size_t f,i; gf_gbdt_bin_map result;
    if (!map || !data || !rows || !features || !output || !out || !map->edges || !map->counts ||
        map->features!=features || !map->edge_stride || map->edge_stride>255) return GF_INVALID_ARGUMENT;
    if (rows>SIZE_MAX/features || rows*features>SIZE_MAX/sizeof(double) ||
        features>SIZE_MAX/map->edge_stride || features*map->edge_stride>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    if (capacity<rows*features) return GF_BUFFER_TOO_SMALL;
    for (f=0;f<features;++f) {
        size_t k,n=map->counts[f]; const double *edges=map->edges+f*map->edge_stride; int missing=0;
        if (n>map->edge_stride || (categorical && categorical[f]>1) ||
            (categorical && categorical[f] && n) || (map->has_missing && map->has_missing[f]>1)) return GF_INVALID_ARGUMENT;
        for (k=0;k<n;++k) if (!isfinite(edges[k]) || (k && edges[k]<edges[k-1])) return GF_INVALID_ARGUMENT;
        for (i=0;i<rows;++i) {
            double x=data[i*features+f]; size_t lo=0,hi=n;
            if (isinf(x)) return GF_INVALID_ARGUMENT;
            if (isnan(x)) { output[f*rows+i]=255; missing=1; continue; }
            if (categorical && categorical[f]) {
                if (x<0 || x>254 || trunc(x)!=x) return GF_INVALID_ARGUMENT;
                output[f*rows+i]=(uint8_t)x;
            } else {
                while (hi) { size_t half=hi/2; int above=edges[lo+half]<x; lo=above?lo+half+1:lo; hi=above?hi-half-1:half; } /* hi is the length */
                output[f*rows+i]=(uint8_t)lo;
            }
        }
        if (missing && !(categorical && categorical[f]) && n>254) return GF_INVALID_ARGUMENT;
        if (map->has_missing && map->has_missing[f]!=(unsigned char)missing) return GF_INVALID_ARGUMENT;
    }
    result=*map; result.binned=output; result.binned_rows=rows; result.binned_count=rows*features; *out=result; return GF_OK;
}
