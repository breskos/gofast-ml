/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/split.h"
#include <math.h>
#include <string.h>

static uint64_t next64(uint64_t *state) {
    uint64_t z=(*state+=UINT64_C(0x9e3779b97f4a7c15));
    z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9);
    z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb);
    return z^(z>>31);
}
static gf_status groups(const size_t *labels, size_t rows, size_t classes, uint64_t *seed,
                        size_t *out, size_t no, size_t *order, size_t nr,
                        size_t *scratch, size_t ns) {
    size_t i,c,sum=0,*starts,*cursor;
    if (!labels || !out || !order || !scratch || !rows || !classes) return GF_INVALID_ARGUMENT;
    if (classes>SIZE_MAX/2 || rows>SIZE_MAX/sizeof(size_t) || classes>SIZE_MAX/(2*sizeof(size_t))) return GF_OVERFLOW;
    if (no<rows || nr<rows || ns<2*classes) return GF_BUFFER_TOO_SMALL;
    starts=scratch; cursor=scratch+classes; memset(starts,0,classes*sizeof(*starts));
    for (i=0;i<rows;++i) { if (labels[i]>=classes) return GF_DIMENSION_MISMATCH; ++starts[labels[i]]; }
    for (c=0;c<classes;++c) { size_t n=starts[c]; starts[c]=sum; cursor[c]=sum; sum+=n; }
    for (i=0;i<rows;++i) order[cursor[labels[i]]++]=i;
    for (c=0;c<classes;++c) {
        size_t begin=starts[c],end=cursor[c];
        for (i=end;i>begin+1;--i) {
            size_t k=begin+(size_t)(next64(seed)%(i-begin)),tmp=order[i-1]; order[i-1]=order[k]; order[k]=tmp;
        }
    }
    return GF_OK;
}
gf_status gf_stratified_kfold(const size_t *labels, size_t rows, size_t classes,
                              size_t folds, uint64_t seed, size_t *out, size_t no,
                              size_t *order, size_t nr, size_t *scratch, size_t ns) {
    size_t c,i,next=0; gf_status status;
    if (folds<2 || folds>rows) return GF_INVALID_ARGUMENT;
    status=groups(labels,rows,classes,&seed,out,no,order,nr,scratch,ns); if (status!=GF_OK) return status;
    for (c=0;c<classes;++c) for (i=scratch[c];i<scratch[classes+c];++i) {
        out[order[i]]=next; next=(next+1)%folds;
    }
    return GF_OK;
}
gf_status gf_stratified_split(const size_t *labels, size_t rows, size_t classes,
                              double ratio, uint64_t seed, size_t *out, size_t no,
                              size_t *order, size_t nr, size_t *scratch, size_t ns) {
    size_t c,i; gf_status status;
    if (!isfinite(ratio) || ratio<=0 || ratio>=1) return GF_INVALID_ARGUMENT;
    status=groups(labels,rows,classes,&seed,out,no,order,nr,scratch,ns); if (status!=GF_OK) return status;
    for (c=0;c<classes;++c) {
        size_t begin=scratch[c],n=scratch[classes+c]-begin,cut=(size_t)round(ratio*(double)n);
        if (n>=2) { if (!cut) cut=1; if (cut>=n) cut=n-1; }
        for (i=0;i<n;++i) out[order[begin+i]]=i<cut ? 0 : 1;
    }
    return GF_OK;
}
static gf_status shuffled(size_t rows,uint64_t *seed,size_t *out,size_t no,size_t *order,size_t ns) {
    size_t i;
    if (!rows || !out || !order) return GF_INVALID_ARGUMENT;
    if (rows>SIZE_MAX/sizeof(*order)) return GF_OVERFLOW;
    if (no<rows || ns<rows) return GF_BUFFER_TOO_SMALL;
    for (i=0;i<rows;++i) order[i]=i;
    for (i=rows;i>1;--i) {
        uint64_t bound=(uint64_t)i,threshold=(uint64_t)(0-bound)%bound,r;
        size_t j,tmp; do { r=next64(seed); } while (r<threshold);
        j=(size_t)(r%bound); tmp=order[i-1]; order[i-1]=order[j]; order[j]=tmp;
    }
    return GF_OK;
}
gf_status gf_random_kfold(size_t rows,size_t folds,uint64_t seed,size_t *out,size_t no,size_t *order,size_t ns) {
    size_t i; gf_status status;
    if (folds<2 || folds>rows) return GF_INVALID_ARGUMENT;
    status=shuffled(rows,&seed,out,no,order,ns); if (status!=GF_OK) return status;
    for (i=0;i<rows;++i) out[order[i]]=i%folds;
    return GF_OK;
}
gf_status gf_random_split(size_t rows,double ratio,uint64_t seed,size_t *out,size_t no,size_t *order,size_t ns) {
    size_t i,cut; gf_status status;
    if (rows<2 || !isfinite(ratio) || ratio<=0 || ratio>=1) return GF_INVALID_ARGUMENT;
    status=shuffled(rows,&seed,out,no,order,ns); if (status!=GF_OK) return status;
    cut=(size_t)round(ratio*(double)rows);
    if (!cut || cut>=rows) return GF_INVALID_ARGUMENT;
    for (i=0;i<rows;++i) out[order[i]]=i<cut?0:1;
    return GF_OK;
}
gf_status gf_time_fold(size_t rows,size_t folds,size_t gap,size_t fold,
                        size_t *train_end,size_t *validation_begin,size_t *validation_end) {
    size_t first,lo,hi;
    if (folds<2 || fold>=folds || !train_end || !validation_begin || !validation_end) return GF_INVALID_ARGUMENT;
    if (folds==SIZE_MAX || rows>SIZE_MAX/(folds+1)) return GF_OVERFLOW;
    first=rows/(folds+1);
    if (first<=gap) return GF_INVALID_ARGUMENT;
    lo=(fold+1)*rows/(folds+1); hi=(fold+2)*rows/(folds+1);
    *train_end=lo-gap; *validation_begin=lo; *validation_end=hi;
    return GF_OK;
}

gf_status gf_time_fold_seconds(const double *times,const size_t *order,size_t rows,size_t selected,size_t folds,
                                 double gap,size_t fold,size_t *train_begin,size_t *train_end,
                                 size_t *validation_begin,size_t *validation_end) {
    size_t i,start,lo,hi,left,right; double cutoff;
    if (!times || !order || !rows || !selected || selected>rows || folds<2 || folds==SIZE_MAX || fold>=folds ||
        !isfinite(gap) || gap<0 || !train_begin || !train_end || !validation_begin || !validation_end)
        return GF_INVALID_ARGUMENT;
    if (rows>SIZE_MAX/sizeof(*times) || rows>SIZE_MAX/sizeof(*order) || selected>SIZE_MAX/(folds+1)) return GF_OVERFLOW;
    if (selected<folds+1) return GF_INVALID_ARGUMENT;
    for (i=0;i<rows;++i) {
        if (order[i]>=rows || !isfinite(times[order[i]])) return GF_INVALID_ARGUMENT;
        if (i && (times[order[i]]<times[order[i-1]] ||
            (times[order[i]]==times[order[i-1]] && order[i]<=order[i-1]))) return GF_INVALID_ARGUMENT;
    }
    start=rows-selected; lo=start+(fold+1)*selected/(folds+1); hi=start+(fold+2)*selected/(folds+1);
    cutoff=times[order[lo]]-gap;
    if (!isfinite(cutoff)) return GF_OVERFLOW;
    left=start; right=lo;
    while (left<right) {
        size_t mid=left+(right-left)/2;
        if (times[order[mid]]<cutoff) left=mid+1; else right=mid;
    }
    *train_begin=start; *train_end=left; *validation_begin=lo; *validation_end=hi; return GF_OK;
}
