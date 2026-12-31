/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/tune.h"
#include <math.h>
#include <string.h>

gf_status gf_tune_grid_count(const gf_tune_axis *axes,size_t dimensions,size_t *count) {
    size_t i,j,total=1;
    if (!axes || !dimensions || !count) return GF_INVALID_ARGUMENT;
    for (i=0;i<dimensions;++i) {
        if (!axes[i].values || !axes[i].count) return GF_INVALID_ARGUMENT;
        if (axes[i].count>SIZE_MAX/sizeof(double) || total>SIZE_MAX/axes[i].count) return GF_OVERFLOW;
        for (j=0;j<axes[i].count;++j) if (!isfinite(axes[i].values[j])) return GF_INVALID_ARGUMENT;
        total*=axes[i].count;
    }
    *count=total; return GF_OK;
}
gf_status gf_tune_grid(const gf_tune_axis *axes,size_t dimensions,double *candidates,
                        size_t capacity,size_t *count) {
    size_t total,i,j; gf_status status;
    if (!candidates || !count) return GF_INVALID_ARGUMENT;
    status=gf_tune_grid_count(axes,dimensions,&total); if (status!=GF_OK) return status;
    if (total>SIZE_MAX/dimensions || total*dimensions>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    if (capacity<total*dimensions) return GF_BUFFER_TOO_SMALL;
    for (i=0;i<total;++i) {
        size_t value=i;
        for (j=dimensions;j>0;--j) {
            size_t axis=j-1, index=value%axes[axis].count;
            candidates[i*dimensions+axis]=axes[axis].values[index]; value/=axes[axis].count;
        }
    }
    *count=total; return GF_OK;
}
static uint64_t random64(uint64_t *state) {
    uint64_t z=(*state+=UINT64_C(0x9e3779b97f4a7c15));
    z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9);
    z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb);
    return z^(z>>31);
}
gf_status gf_tune_sample(size_t total,size_t selected,uint64_t seed,size_t *output,size_t *workspace) {
    size_t i;
    if (!total || selected>total || !output || !workspace) return GF_INVALID_ARGUMENT;
    if (total>SIZE_MAX/sizeof(*workspace)) return GF_OVERFLOW;
    for (i=0;i<total;++i) workspace[i]=i;
    for (i=0;i<selected;++i) {
        uint64_t bound=(uint64_t)(total-i),threshold=(uint64_t)(0-bound)%bound,r;
        size_t j,tmp;
        do { r=random64(&seed); } while (r<threshold);
        j=i+(size_t)(r%bound); tmp=workspace[i]; workspace[i]=workspace[j]; workspace[j]=tmp;
    }
    memcpy(output,workspace,selected*sizeof(*output)); return GF_OK;
}
gf_status gf_tune_search(const double *candidates,size_t candidate_count,size_t dimensions,
                          const size_t *assignment,size_t rows,size_t folds,int maximize,
                          gf_tune_evaluate evaluate,void *user,double *scores,size_t score_capacity,
                          gf_tune_trial *trials,size_t trial_capacity,size_t *best_index) {
    size_t i,j,best=0; double best_score=0;
    if (!candidates || !candidate_count || !dimensions || !assignment || folds<2 || folds>rows ||
        (maximize!=0 && maximize!=1) || !evaluate || !scores || !trials || !best_index) return GF_INVALID_ARGUMENT;
    if (candidate_count>SIZE_MAX/dimensions || candidate_count>SIZE_MAX/folds ||
        candidate_count*dimensions>SIZE_MAX/sizeof(double) || candidate_count*folds>SIZE_MAX/sizeof(double) ||
        candidate_count>SIZE_MAX/sizeof(*trials) || rows>SIZE_MAX/sizeof(*assignment)) return GF_OVERFLOW;
    if (score_capacity<candidate_count*folds || trial_capacity<candidate_count) return GF_BUFFER_TOO_SMALL;
    for (i=0;i<candidate_count*dimensions;++i) if (!isfinite(candidates[i])) return GF_INVALID_ARGUMENT;
    for (i=0;i<rows;++i) if (assignment[i]>=folds) return GF_INVALID_ARGUMENT;
    for (j=0;j<folds;++j) {
        size_t n=0; for (i=0;i<rows;++i) if (assignment[i]==j) ++n;
        if (!n || n==rows) return GF_INVALID_ARGUMENT;
    }
    for (i=0;i<candidate_count;++i) {
        double mean=0,m2=0; size_t iterations=0;
        for (j=0;j<folds;++j) {
            double score,delta; size_t count=0;
            gf_status status=evaluate(candidates+i*dimensions,dimensions,assignment,rows,j,user,&score,&count);
            if (status!=GF_OK) return status;
            if (!isfinite(score) || count>SIZE_MAX-iterations) return GF_OVERFLOW;
            iterations+=count; scores[i*folds+j]=score;
            delta=score-mean; mean+=delta/(double)(j+1); m2+=delta*(score-mean);
            if (!isfinite(mean) || !isfinite(m2)) return GF_OVERFLOW;
        }
        trials[i].mean=mean; trials[i].standard_deviation=sqrt(fmax(m2,0)/(double)(folds-1));
        trials[i].iterations=iterations;
        if (!i || (maximize?mean>best_score:mean<best_score)) { best=i; best_score=mean; }
    }
    *best_index=best; return GF_OK;
}
