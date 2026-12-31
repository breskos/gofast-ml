/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/explain.h"
#include "gofast/random.h"
#include <math.h>
gf_status gf_permutation_importance(size_t features,size_t rows,size_t repeats,
                                     int higher,uint64_t seed,gf_explain_score score,void *user,
                                     gf_importance *result,size_t result_capacity,
                                     double *drops,size_t drop_capacity,size_t *order,size_t order_capacity) {
    size_t feature,r,i; double base; gf_random seeds,rng; gf_status status;
    if (!features || rows<2 || (higher!=0 && higher!=1) || !score || !result || !drops || !order)
        return GF_INVALID_ARGUMENT;
    if (!repeats) repeats=5;
    if (features>SIZE_MAX/repeats || features*repeats>SIZE_MAX/sizeof(*drops) ||
        features>SIZE_MAX/sizeof(*result) || rows>SIZE_MAX/sizeof(*order)) return GF_OVERFLOW;
    if (result_capacity<features || drop_capacity<features*repeats || order_capacity<rows) return GF_BUFFER_TOO_SMALL;
    status=score(SIZE_MAX,NULL,rows,user,&base); if (status!=GF_OK) return status;
    if (!isfinite(base)) return GF_OVERFLOW;
    gf_random_init(&seeds,seed);
    for (feature=0;feature<features;++feature) {
        double mean=0,m2=0;
        gf_random_init(&rng,gf_random_next(&seeds)); /* one stream per feature */
        for (r=0;r<repeats;++r) {
            double value,drop,delta;
            gf_random_permutation(&rng,order,rows);
            status=score(feature,order,rows,user,&value); if (status!=GF_OK) return status;
            if (!isfinite(value)) return GF_OVERFLOW;
            drop=higher?base-value:value-base; if (!isfinite(drop)) return GF_OVERFLOW;
            drops[feature*repeats+r]=drop; delta=drop-mean; mean+=delta/(double)(r+1); m2+=delta*(drop-mean);
            if (!isfinite(mean) || !isfinite(m2)) return GF_OVERFLOW;
        }
        result[feature].feature=feature; result[feature].mean=mean;
        result[feature].standard_deviation=repeats>1?sqrt(fmax(m2,0)/(double)(repeats-1)):0;
    }
    for (i=1;i<features;++i) {
        gf_importance value=result[i]; size_t j=i;
        while (j && result[j-1].mean<value.mean) { result[j]=result[j-1]; --j; }
        result[j]=value;
    }
    return GF_OK;
}
