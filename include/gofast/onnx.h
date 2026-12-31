/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_ONNX_H
#define GOFAST_ONNX_H
#include "gofast/nn.h"
#include "gofast/batch_network.h"
#include "gofast/gbdt.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Export a dense network as ONNX IR 8 / opset 17, with float32 initializers,
 * dynamic batch dimension and float32 input/output. Gemm, hidden layer
 * normalization and the supported activations are represented; labels,
 * preprocessing, dropout and batch-normalization are not included. Output
 * bytes are binary and are not NUL-terminated. Float values must be finite
 * and representable as binary32. All model and output storage is distinct.
 * The result has not yet been validated against ONNX runtimes. */
gf_status gf_onnx_dense_size(const gf_dense_network *network, size_t *bytes);
gf_status gf_onnx_dense_write(const gf_dense_network *network, void *output,
                                size_t capacity, size_t *bytes_written);
/* Export linear regression or softmax logistic regression through the same
 * dense-network graph format. Logistic weights are class-major. Both graphs
 * expose the tensor named "output"; label metadata is not yet exported. */
gf_status gf_onnx_linear_size(const double *weights, size_t features, double bias, size_t *bytes);
gf_status gf_onnx_linear_write(const double *weights, size_t features, double bias,
                                 void *output, size_t capacity, size_t *bytes_written);
gf_status gf_onnx_logistic_size(const double *weights, const double *biases, size_t classes,
                                  size_t features, size_t *bytes);
gf_status gf_onnx_logistic_write(const double *weights, const double *biases, size_t classes,
                                   size_t features, void *output, size_t capacity, size_t *bytes_written);
/* Export an inference-mode batch-normalized network by first folding its
 * running statistics into a caller-owned temporary dense network. Size and
 * write both modify temporary storage. Query capacities with
 * gf_batch_network_fold_workspace; input, temporary and output must be distinct. */
gf_status gf_onnx_batch_network_size(const gf_batch_network *network,
                                       gf_dense_layer *layers, size_t layer_capacity,
                                       double *parameters, size_t parameter_capacity, size_t *bytes);
gf_status gf_onnx_batch_network_write(const gf_batch_network *network,
                                        gf_dense_layer *layers, size_t layer_capacity,
                                        double *parameters, size_t parameter_capacity,
                                        void *output, size_t capacity, size_t *bytes_written);
/* Export a validated GBDT as an ONNX TreeEnsembleRegressor with raw score
 * output "scores". Numeric and NaN-routing splits are supported; categorical
 * set splits, labels, preprocessing and probability conversion are omitted.
 * Coefficients and thresholds must fit float32. Float32 rounding can alter
 * branch decisions near thresholds. No allocation; input/output are distinct.
 * The result has not yet been validated against ONNX runtimes. */
gf_status gf_onnx_gbdt_size(const gf_gbdt *model, size_t *bytes);
gf_status gf_onnx_gbdt_write(const gf_gbdt *model, void *output, size_t capacity, size_t *bytes_written);
/* Classification variant adds probability conversion and an ArgMax label
 * index output. Output names are "probabilities" and "label". Class names
 * are not embedded. Restrictions match gf_onnx_gbdt_write. */
gf_status gf_onnx_gbdt_probabilities_size(const gf_gbdt *model, size_t *bytes);
gf_status gf_onnx_gbdt_probabilities_write(const gf_gbdt *model, void *output,
                                             size_t capacity, size_t *bytes_written);
#ifdef __cplusplus
}
#endif
#endif
