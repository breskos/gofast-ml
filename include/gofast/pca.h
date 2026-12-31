/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_PCA_H
#define GOFAST_PCA_H
#include "gofast/gofast.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    size_t components; /* zero selects all, or the minimum needed below */
    double min_explained; /* [0,1], used only when components is zero */
    int standardize, whiten;
} gf_pca_config;
typedef struct {
    size_t features, components;
    double *mean, *scale, *directions, *variance;
    double total_variance;
    int whiten;
} gf_pca;
/* No allocation. The caller supplies distinct storage for d mean values,
 * d scale values, d*d directions and d variance values, and scratch as
 * reported by gf_pca_workspace. Scales are standard deviations (or 1 when
 * not standardized). Directions are component-major. Storage may be changed
 * on failure; model metadata is only committed on success. */
gf_status gf_pca_workspace(size_t features, size_t *scratch_doubles);
gf_status gf_pca_fit(gf_pca *model, const double *points, size_t rows, size_t features,
                      const gf_pca_config *config, double *mean, double *scale,
                      double *directions, size_t directions_count, double *variance,
                      double *scratch, size_t scratch_count);
/* Inputs, outputs and model storage must be distinct. */
gf_status gf_pca_transform(const gf_pca *model, const double *input, size_t input_count,
                            double *output, size_t output_count);
gf_status gf_pca_inverse(const gf_pca *model, const double *input, size_t input_count,
                         double *output, size_t output_count);
gf_status gf_pca_explained_ratio(const gf_pca *model, double *output, size_t output_count);
#ifdef __cplusplus
}
#endif
#endif
