/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_SCALER_H
#define GOFAST_SCALER_H
#include "gofast/gofast.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef enum { GF_STANDARDIZE = 0, GF_MIN_MAX = 1 } gf_scale_method;
/* Row-major data; offsets and factors have columns entries and must not alias
 * each other or the data. Output arrays may be modified on error. */
gf_status gf_scaler_fit(const double *data, size_t rows, size_t columns,
                        gf_scale_method method, double *offsets, double *factors);
/* Computes (input-offset)*factor, or its inverse. In-place input/output is OK;
 * offsets and factors may not alias the output. Arrays have count elements. */
gf_status gf_scaler_apply(const double *offsets, const double *factors,
                          const double *input, double *output, size_t count, int inverse);
#ifdef __cplusplus
}
#endif
#endif
