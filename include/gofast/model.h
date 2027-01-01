/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_MODEL_H
#define GOFAST_MODEL_H
#include "gofast/pipeline.h"
#include "gofast/calibration.h"
#include "gofast/evaluation.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef enum { GF_MODEL_REGRESSION, GF_MODEL_CLASSIFICATION } gf_model_task;
typedef enum { GF_MODEL_DENSE, GF_MODEL_BATCH_NETWORK, GF_MODEL_LINEAR, GF_MODEL_LOGISTIC, GF_MODEL_GBDT,
               GF_MODEL_HOEFFDING_TREE, GF_MODEL_HOEFFDING_FOREST } gf_model_kind;
typedef struct { const double *weights; size_t features; double bias; } gf_model_linear;
typedef struct { const double *weights, *biases; size_t features, classes; } gf_model_logistic;
typedef struct {
    const gf_pipeline *pipeline;
    /* Optional numeric-first permutation, for models trained in that order.
     * Leave NULL for trainers that use the pipeline's positional order. */
    const size_t *feature_order; size_t feature_order_count;
    gf_model_task task;
    gf_model_kind kind;
    union {
        const gf_dense_network *dense;
        const gf_batch_network *batch;
        gf_model_linear linear;
        gf_model_logistic logistic;
        const gf_gbdt *gbdt;
        const gf_hoeffding_tree *tree;
        const gf_hoeffding_forest *forest;
    } predictor;
    const gf_label *labels; size_t label_count;
    const gf_calibration *calibration;
    int keep_calibrated_label;
    int has_threshold; double threshold; /* binary class 1 */
    int has_target_scaler; double target_offset, target_factor;
} gf_raw_model;
typedef struct { double value; size_t class_index; gf_label label; } gf_model_prediction;
/* All model and pipeline arrays are borrowed and must outlive the model.
 * For GBDT, callers must first validate the entire tree with gf_gbdt_validate.
 * Classification requires one label per output; regression requires one
 * output. Calibration and threshold selection are classification-only.
 * Intervals and time series belong to records.h. */
gf_status gf_raw_model_validate(const gf_raw_model *model);
/* Encode positional fields and predict. Classification scores has exactly
 * label_count entries; regression uses scores=NULL, score_count=0. feature
 * scratch has pipeline->feature_count doubles. Model scratch needs the
 * selected predictor's inference requirement plus feature_count doubles if
 * feature_order is configured. The order can be created with
 * gf_pipeline_reference_order. Result changes only on success;
 * score and scratch buffers may be modified on failure. All storage must be
 * distinct. If a target scaler is configured, regression output is converted
 * back via value/factor + offset. */
gf_status gf_raw_model_predict(const gf_raw_model *model, const gf_text_span *fields, size_t field_count,
                                double *features, size_t feature_count, char *text_scratch, size_t text_capacity,
                                double *model_scratch, size_t model_scratch_count,
                                double *scores, size_t score_count, gf_model_prediction *prediction);
/* Faster repeated inference after successful gf_raw_model_validate. The model,
 * pipeline and permutation must remain immutable and alive; input and buffer
 * checks still apply. */
gf_status gf_raw_model_predict_validated(const gf_raw_model *model, const gf_text_span *fields, size_t field_count,
                                          double *features, size_t feature_count, char *text_scratch, size_t text_capacity,
                                          double *model_scratch, size_t model_scratch_count,
                                          double *scores, size_t score_count, gf_model_prediction *prediction);
/* Name-keyed variant. Missing names and duplicates follow gf_record_bind_names;
 * positional has field_name_count scratch entries. */
gf_status gf_raw_model_predict_named(const gf_raw_model *model,
                                      const gf_text_span *field_names, size_t field_name_count,
                                      const gf_named_field *record, size_t record_count,
                                      gf_text_span *positional, size_t positional_capacity,
                                      double *features, size_t feature_count, char *text_scratch, size_t text_capacity,
                                      double *model_scratch, size_t model_scratch_count,
                                      double *scores, size_t score_count, gf_model_prediction *prediction);
/* Evaluate selected rows of a positional record table with a fitted model.
 * Regression targets contain record_count doubles; classification targets
 * contain record_count class indices. Pass exactly one target array. The
 * confusion matrix is caller-initialized with label_count classes, while
 * regression metrics are zero-initialized by this call. Class score scratch
 * needs label_count doubles. Rows are processed in selection order, so an
 * error can leave partial metrics. Model and pipeline remain immutable. */
gf_status gf_raw_model_evaluate(const gf_raw_model *model, const gf_text_span *records,
                                 size_t record_count, size_t fields_per_record,
                                 const size_t *indices, size_t selected_count,
                                 const double *regression_targets, const size_t *class_targets,
                                 gf_regression_metrics *regression, gf_confusion *confusion,
                                 double *features, size_t feature_count,
                                 char *text_scratch, size_t text_capacity,
                                 double *model_scratch, size_t model_scratch_count,
                                 double *class_scores, size_t score_count);
/* Evaluate selected raw rows using a target field in each record. Numeric
 * targets use the finite-number parser; class targets match model labels
 * byte-for-byte after trimming ASCII whitespace. Labels need not be sorted.
 * Prediction inputs still contain the target field, so pipeline columns must
 * not reference it. Metrics can contain a successfully processed prefix if a
 * later record is invalid. Regression metrics are initialized here; pass an
 * initialized confusion matrix for classification. Buffer rules match
 * gf_raw_model_evaluate. */
gf_status gf_raw_model_evaluate_records(const gf_raw_model *model, const gf_text_span *records,
                                         size_t record_count, size_t fields_per_record, size_t target_field,
                                         const size_t *indices, size_t selected_count,
                                         gf_regression_metrics *regression, gf_confusion *confusion,
                                         double *features, size_t feature_count,
                                         char *text_scratch, size_t text_capacity,
                                         double *model_scratch, size_t model_scratch_count,
                                         double *class_scores, size_t score_count);
/* Collect row-major class scores and target indices from selected raw rows.
 * Pass the outputs to gf_score_evaluate for log-loss, Brier score and AUC.
 * scores needs selected_count * label_count doubles; targets needs
 * selected_count entries. Labels match after ASCII whitespace trimming and
 * need not be sorted. Arrays may contain a completed prefix on error. */
gf_status gf_raw_model_score_records(const gf_raw_model *model, const gf_text_span *records,
                                      size_t record_count, size_t fields_per_record, size_t target_field,
                                      const size_t *indices, size_t selected_count,
                                      double *scores, size_t score_capacity,
                                      size_t *targets, size_t target_capacity,
                                      double *features, size_t feature_count,
                                      char *text_scratch, size_t text_capacity,
                                      double *model_scratch, size_t model_scratch_count);
/* One file for a model of any kind: predictor, every kind of column with its
 * encoder, scaling, labels, calibration and threshold. An online tree or
 * forest keeps its whole state and learns on exactly as before; a network with
 * batch normalization keeps its statistics and random numbers, the state of an
 * optimizer is not part of a model. Little-endian with a checksum. names is
 * optional and holds the name of every field of a record. size and write
 * validate the model; GF_INVALID_ARGUMENT also reports a weight that is not
 * finite. */
gf_status gf_raw_model_size(const gf_raw_model *model, const gf_label *names, size_t name_count, size_t *bytes);
gf_status gf_raw_model_write(const gf_raw_model *model, const gf_label *names, size_t name_count, void *output, size_t capacity, size_t *written);
/* open reports the memory that read needs, aligned for double and size_t. The
 * model points into it and not into the file. names and name_count may be NULL. */
gf_status gf_raw_model_open(const void *input, size_t length, size_t *memory_bytes);
gf_status gf_raw_model_read(const void *input, size_t length, void *memory, size_t bytes,
                            gf_raw_model *model, const gf_label **names, size_t *name_count);
/* The same for a pipeline alone: encoders and scaling without a model. */
gf_status gf_pipeline_size(const gf_pipeline *pipeline, size_t *bytes);
gf_status gf_pipeline_write(const gf_pipeline *pipeline, void *output, size_t capacity, size_t *written);
gf_status gf_pipeline_open(const void *input, size_t length, size_t *memory_bytes);
gf_status gf_pipeline_read(const void *input, size_t length, void *memory, size_t bytes, gf_pipeline *pipeline);
/* Native binary checkpoint for a regression linear model and its numeric
 * pipeline (number, boolean, duration and missing-indicator columns only),
 * without a feature permutation.
 * It excludes categorical encoders, labels, and intervals.
 * Uses little-endian IEEE binary64 and a caller-provided byte buffer; no heap
 * or filesystem is used. All storage must be distinct. */
gf_status gf_raw_linear_state_size(const gf_raw_model *model, size_t *bytes);
gf_status gf_raw_linear_state_write(const gf_raw_model *model, void *output, size_t capacity, size_t *written);
/* Read into caller-owned arrays. columns and weights each need one entry per
 * feature; offsets and factors are required only if the checkpoint has a
 * feature scaler. Pipeline and model descriptors change only after validation.
 * The returned model borrows pipeline and all arrays. */
gf_status gf_raw_linear_state_read(const void *input, size_t length,
                                   gf_pipeline_column *columns, size_t column_capacity,
                                   double *weights, size_t weight_capacity,
                                   double *offsets, double *factors, size_t scaler_capacity,
                                   gf_pipeline *pipeline, gf_raw_model *model);
/* Native binary checkpoint for a numeric logistic raw model. Supported
 * pipeline columns match the raw linear checkpoint. Labels are preserved as
 * byte spans; calibration and feature permutations are not included. The
 * format is binary. */
gf_status gf_raw_logistic_state_size(const gf_raw_model *model, size_t *bytes);
gf_status gf_raw_logistic_state_write(const gf_raw_model *model, void *output, size_t capacity, size_t *written);
/* All destination arrays are caller-owned, distinct and may be changed only
 * after the complete document has been validated. labels has one entry per
 * class, label_bytes contains concatenated label data. */
gf_status gf_raw_logistic_state_read(const void *input, size_t length,
                                     gf_pipeline_column *columns, size_t column_capacity,
                                     double *weights, size_t weight_capacity,
                                     double *biases, size_t bias_capacity,
                                     double *offsets, double *factors, size_t scaler_capacity,
                                     gf_label *labels, size_t label_capacity,
                                     char *label_bytes, size_t label_byte_capacity,
                                     gf_pipeline *pipeline, gf_raw_model *model);
/* Write a "model" JSON document for the scalar numeric
 * linear/logistic subset. field_names maps input-column indices to record
 * names; target_name is the name of the predicted field. Number, formatted
 * number, vector, coordinates, boolean, duration and adjacent missing-indicator columns are supported, optionally
 * with a feature scaler. Text encoders, calibration, thresholds, target
 * scaling and feature permutations are excluded. scaler_method is used only
 * if the pipeline has a scaler. JSON uses the C numeric locale. The output
 * ends in newline, without a NUL byte. Input and output storage must be
 * distinct. Hosted profile only. */
gf_status gf_raw_model_json_size(const gf_raw_model *model,
                                    const gf_label *field_names, size_t field_name_count,
                                    gf_label target_name, gf_scale_method scaler_method,
                                    size_t *bytes);
gf_status gf_raw_model_json_write(const gf_raw_model *model,
                                     const gf_label *field_names, size_t field_name_count,
                                     gf_label target_name, gf_scale_method scaler_method,
                                     char *output, size_t capacity, size_t *written);
typedef struct {
    gf_pipeline_column *columns; size_t column_capacity;
    double *weights; size_t weight_capacity;
    double *biases; size_t bias_capacity;
    double *offsets, *factors; size_t scaler_capacity;
    gf_label *labels; size_t label_capacity;
    char *label_bytes; size_t label_byte_capacity;
    gf_label *field_names; size_t field_name_capacity;
    char *field_name_bytes; size_t field_name_byte_capacity;
    char *target_bytes; size_t target_capacity;
    /* Required only when JSON columns use decimal, unit or family metadata. */
    gf_number_format *formats; size_t format_capacity;
    char *format_units; size_t format_unit_capacity;
    /* Vector fills are concatenated by field; also scratch for coordinate fills. */
    gf_pipeline_vector *vectors; size_t vector_capacity;
    double *vector_fills; size_t vector_fill_capacity;
    gf_pipeline_coordinates *coordinates; size_t coordinate_capacity;
} gf_raw_model_json_storage;
/* Read version-2 or version-3 model JSON for the same scalar
 * numeric linear/logistic subset. Input field positions follow the order of
 * columns in the JSON document; field_names gives those names for binding
 * records. The returned model and pipeline borrow every storage array.
 * Input JSON and all writable storage must be distinct.
 * Unsupported model components and column formats are rejected. Storage
 * may be partially modified on failure; descriptors and outputs change only
 * after the complete document validates. Hosted profile only. */
gf_status gf_raw_model_json_read(const char *json, size_t length,
                                    gf_raw_model_json_storage *storage,
                                    gf_pipeline *pipeline, gf_raw_model *model,
                                    gf_label *target_name, size_t *field_count,
                                    gf_scale_method *scaler_method);
#ifdef __cplusplus
}
#endif
#endif
