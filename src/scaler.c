/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/scaler.h"
#include <math.h>

gf_status gf_scaler_fit(const double *data, size_t rows, size_t columns,
                        gf_scale_method method, double *offsets, double *factors) {
    size_t i,j;
    if (!data || !offsets || !factors || !rows || !columns ||
        (method != GF_STANDARDIZE && method != GF_MIN_MAX)) return GF_INVALID_ARGUMENT;
    if (rows > SIZE_MAX / columns) return GF_OVERFLOW;
    for (j=0; j<columns; ++j) {
        if (!isfinite(data[j])) return GF_INVALID_ARGUMENT;
        offsets[j]=method == GF_STANDARDIZE ? 0 : data[j];
        factors[j]=method == GF_STANDARDIZE ? 0 : data[j];
    }
    for (i=0; i<rows; ++i) for (j=0; j<columns; ++j) {
        double x=data[i*columns+j];
        if (!isfinite(x)) return GF_INVALID_ARGUMENT;
        if (method == GF_STANDARDIZE) {
            double delta=x-offsets[j]; offsets[j]+=delta/(double)(i+1);
            factors[j]+=delta*(x-offsets[j]);
        } else {
            if (x<offsets[j]) offsets[j]=x;
            if (x>factors[j]) factors[j]=x;
        }
    }
    for (j=0; j<columns; ++j) {
        double spread = method == GF_STANDARDIZE ? sqrt(factors[j]/(double)rows) : factors[j]-offsets[j];
        if (!isfinite(offsets[j]) || !isfinite(spread)) return GF_OVERFLOW;
        factors[j]=spread == 0 ? 1 : 1/spread;
        if (!isfinite(factors[j])) return GF_OVERFLOW;
    }
    return GF_OK;
}
gf_status gf_scaler_apply(const double *offsets, const double *factors,
                          const double *in, double *out, size_t count, int inverse) {
    size_t i;
    if (!offsets || !factors || !in || !out || !count) return GF_INVALID_ARGUMENT;
    for (i=0; i<count; ++i) {
        double value;
        if (!isfinite(offsets[i]) || !isfinite(factors[i]) || factors[i]==0 || !isfinite(in[i])) return GF_INVALID_ARGUMENT;
        value=inverse ? in[i]/factors[i]+offsets[i] : (in[i]-offsets[i])*factors[i];
        if (!isfinite(value)) return GF_OVERFLOW;
        out[i]=value;
    }
    return GF_OK;
}
