/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_ONNX_H
#define GOFAST_ONNX_H
#include "gofast/nn.h"
#include "gofast/batch_network.h"
#include "gofast/gbdt.h"
#include "gofast/auto_fit.h"
#include "gofast/calibration.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Names for the file, so that its user knows the order of columns and classes.
 * They are stored in the metadata: "features" and "labels" as JSON lists,
 * "target" as text, and "categories" as one list per input, with the value of
 * every code of an input that trees split by sets, empty for numbers. Counts
 * of 0 leave names out; others have to match the model. Text that is not UTF-8
 * is read as Latin-1. */
typedef struct { const gf_label *values; size_t count; } gf_onnx_categories;
typedef struct {
    const gf_label *features; size_t feature_count;
    const gf_label *labels; size_t label_count;
    gf_label target;
    const gf_onnx_categories *categories; /* NULL or one per input */
} gf_onnx_names;
/* Every file has the input "input", float32 [N, inputs], and is written in
 * 32-bit numbers, IR 8 and operator set 17. The outputs:
 *   values            "value" [N, 1]
 *   classes           "probabilities" [N, classes] and "label" [N], an int64 index
 *   other networks    "output" [N, outputs]
 *   scores of trees   "scores" [N, outputs]
 * names may be NULL. The size functions count the bytes of the file. The write
 * functions return GF_BUFFER_TOO_SMALL with the bytes needed in written. Model,
 * names and output are distinct. Checked in ONNX Runtime, see
 * tools/onnxruntime.
 *
 * A dense network, with hidden layer normalization; dropout only acts in
 * training. With labels the last layer has to be a softmax. */
gf_status gf_onnx_dense_size(const gf_dense_network *network, const gf_onnx_names *names, size_t *bytes);
gf_status gf_onnx_dense_write(const gf_dense_network *network, const gf_onnx_names *names,
                              void *output, size_t capacity, size_t *written);
gf_status gf_onnx_linear_size(const double *weights, size_t features, double bias, const gf_onnx_names *names, size_t *bytes);
gf_status gf_onnx_linear_write(const double *weights, size_t features, double bias, const gf_onnx_names *names,
                               void *output, size_t capacity, size_t *written);
/* Weights are class-major. */
gf_status gf_onnx_logistic_size(const double *weights, const double *biases, size_t classes, size_t features,
                                const gf_onnx_names *names, size_t *bytes);
gf_status gf_onnx_logistic_write(const double *weights, const double *biases, size_t classes, size_t features,
                                 const gf_onnx_names *names, void *output, size_t capacity, size_t *written);
/* A batch-normalized network, with its running statistics folded into a
 * temporary dense network of the caller. Query the capacities with
 * gf_batch_network_fold_workspace. */
gf_status gf_onnx_batch_network_size(const gf_batch_network *network, const gf_onnx_names *names,
                                     gf_dense_layer *layers, size_t layer_capacity,
                                     double *parameters, size_t parameter_capacity, size_t *bytes);
gf_status gf_onnx_batch_network_write(const gf_batch_network *network, const gf_onnx_names *names,
                                      gf_dense_layer *layers, size_t layer_capacity,
                                      double *parameters, size_t parameter_capacity,
                                      void *output, size_t capacity, size_t *written);
/* Trees: TreeEnsembleRegressor of ai.onnx.ml 3, which every runtime reads.
 * Trees with sets of categories need TreeEnsemble of ai.onnx.ml 5 with its
 * BRANCH_MEMBER, and IR 10; the input holds the code of a category. Missing
 * values are NaN. The first pair writes the raw scores of a classifier, the
 * second its probabilities. */
gf_status gf_onnx_gbdt_size(const gf_gbdt *model, const gf_onnx_names *names, size_t *bytes);
gf_status gf_onnx_gbdt_write(const gf_gbdt *model, const gf_onnx_names *names, void *output, size_t capacity, size_t *written);
gf_status gf_onnx_gbdt_probabilities_size(const gf_gbdt *model, const gf_onnx_names *names, size_t *bytes);
gf_status gf_onnx_gbdt_probabilities_write(const gf_gbdt *model, const gf_onnx_names *names,
                                           void *output, size_t capacity, size_t *written);
/* A chosen model with its scaling, calibration and threshold, so that the
 * graph takes the raw columns and gives the same label. A score within 32-bit
 * rounding of the threshold may get the other one. Fills are left out: the
 * graph needs every input, except for trees that take missing values
 * themselves. Ensembles, online forests, missing-value indicators and
 * categories outside of trees have no place in the graph; such models return
 * GF_INVALID_FORMAT. Without output only the bytes are counted, with
 * GF_BUFFER_TOO_SMALL. */
gf_status gf_onnx_auto_write(const gf_auto_model *model, const gf_onnx_names *names, void *output, size_t capacity, size_t *written);
/* Read a tabular ONNX model: one float input [N, features], optional scaling
 * (Sub, Add, Mul, Div, Scaler, BatchNormalization), one learner, and optional
 * scaling of the result. Learners are dense layers (Gemm or MatMul with Add,
 * LayerNormalization, Relu, Tanh, Sigmoid, Softmax), LinearRegressor,
 * LinearClassifier, TreeEnsembleRegressor, TreeEnsembleClassifier and
 * TreeEnsemble. Label outputs are left out. Names in the metadata are read, see
 * gf_onnx_names, and the calibration and threshold of a file of
 * gf_onnx_auto_write. Anything else is refused with GF_INVALID_FORMAT and a
 * reason, never read differently. See docs/onnx-import.md.
 *
 * Scaling is folded into the learner, so the model takes raw features. Tree
 * thresholds keep the comparisons that the float32 input of a runtime makes. */
typedef enum { GF_ONNX_NETWORK, GF_ONNX_TREES } gf_onnx_kind;
typedef struct {
    gf_onnx_kind kind;
    size_t inputs, outputs;           /* outputs is the number of classes, or of values */
    size_t classes;                   /* 0 for values */
    gf_dense_network network; gf_gbdt trees;
    const gf_label *labels;           /* class names from the file, or NULL */
    const gf_label *features;         /* column names, or NULL */
    const gf_onnx_categories *categories; /* one per input, or NULL */
    gf_label target;                  /* empty if the file has no name for it */
    int calibrated; gf_calibration calibration;
    int has_threshold; double threshold; /* class 1 from this probability on */
    size_t scratch_doubles, bytes;
} gf_onnx_model;
typedef struct {
    const char *reason;               /* static text, NULL after success */
    gf_label operation;               /* operator it is about, borrows the file */
} gf_onnx_report;
/* memory is aligned for double and size_t; the model keeps its first
 * model->bytes and does not borrow the file. A block of 40 times the file is
 * enough for the common models; GF_BUFFER_TOO_SMALL asks for more. report may
 * be NULL. */
gf_status gf_onnx_read(const void *file, size_t length, void *memory, size_t bytes, gf_onnx_model *model, gf_onnx_report *report);
/* Values, or class probabilities after calibration; output has model->outputs
 * entries. */
gf_status gf_onnx_predict(const gf_onnx_model *model, const double *input, size_t input_count,
                          double *output, size_t output_count, double *scratch, size_t scratch_count);
#ifdef __cplusplus
}
#endif
#endif
