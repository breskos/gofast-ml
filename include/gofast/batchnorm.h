/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_BATCHNORM_H
#define GOFAST_BATCHNORM_H
#include "gofast/nn.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    double momentum, epsilon, r_max, d_max;
    uint64_t warmup;
} gf_batchnorm_config;
typedef struct {
    size_t dimensions;
    gf_batchnorm_config config;
    uint64_t steps;
    double *gain, *shift, *mean, *variance;
} gf_batchnorm;
typedef struct {
    size_t rows, dimensions;
    int batch_statistics;
    double *normalized, *mean, *variance, *inverse_std, *r, *d;
} gf_batchnorm_cache;
/* Caller owns four distinct arrays of dimensions doubles. They are initialized
 * to gain=1, shift=0, mean=0 and variance=1. Zero momentum/epsilon choose the
 * gopher-learn defaults .99 and .001. No allocation. */
gf_status gf_batchnorm_init(gf_batchnorm *state, size_t dimensions,
                             const gf_batchnorm_config *config,
                             double *gain, double *shift, double *mean, double *variance);
gf_status gf_batchnorm_validate(const gf_batchnorm *state);
/* Scratch holds rows*dimensions+5*dimensions doubles; cache borrows it until
 * the caller next changes scratch. Forward does not update running statistics.
 * Batch statistics require rows>=2; inference uses running statistics.
 * Input and output may be identical; all other buffers must be distinct.
 * Output/cache scratch may be overwritten on errors. */
gf_status gf_batchnorm_workspace(size_t rows, size_t dimensions, size_t *scratch_doubles);
/* Inference using running statistics, without temporary storage. Input and
 * output may be identical; output is not atomic on numerical errors. */
gf_status gf_batchnorm_infer(const gf_batchnorm *state, const double *input, size_t input_count,
                              double *output, size_t output_count);
/* Running normalization as scale*x + offset. Output buffers are distinct. */
gf_status gf_batchnorm_affine(const gf_batchnorm *state, double *scale, double *offset, size_t count);
gf_status gf_batchnorm_forward(const gf_batchnorm *state, const double *input, size_t input_count,
                                size_t rows, int batch_statistics, double *output, size_t output_count,
                                gf_batchnorm_cache *cache, double *scratch, size_t scratch_count);
/* Uses the unchanged state and cache from forward. upstream and input_gradient
 * may be identical; gain_gradient and shift_gradient are sums over rows.
 * Other arrays are distinct and outputs may be partially written on error. */
gf_status gf_batchnorm_backward(const gf_batchnorm *state, const gf_batchnorm_cache *cache,
                                 const double *upstream, size_t upstream_count,
                                 double *input_gradient, size_t gradient_count,
                                 double *gain_gradient, double *shift_gradient, size_t parameter_count);
/* Update running statistics after a successful batch forward/backward.
 * This operation leaves state unchanged on a numerical error. */
gf_status gf_batchnorm_update(gf_batchnorm *state, const gf_batchnorm_cache *cache);
/* Blend learned and running arrays; settings and step count are unchanged.
 * Buffers must be identical or completely distinct. */
gf_status gf_batchnorm_blend(gf_batchnorm *destination, const gf_batchnorm *source, double tau);
/* Fold running normalization into a dense layer for inference. If inputs is
 * nonzero, normalization precedes the affine layer; otherwise it follows the
 * affine layer and must precede activation. Destination weights/biases may be
 * the source arrays, or must be completely distinct from all source storage.
 * Destination storage may be partially overwritten on error. */
gf_status gf_batchnorm_fold(const gf_batchnorm *state, const gf_dense_layer *source,
                             int inputs, gf_dense_layer *destination);
#ifdef __cplusplus
}
#endif
#endif
