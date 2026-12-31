/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_PIPELINE_H
#define GOFAST_PIPELINE_H
#include "gofast/encoder.h"
#include "gofast/scaler.h"
#include "gofast/nn.h"
#include "gofast/gbdt.h"
#include "gofast/batch_network.h"
#include "gofast/hoeffding.h"
#include "gofast/interval.h"
#include "gofast/datetime.h"
#include "gofast/formatted.h"
#include "gofast/ordinal.h"
#include "gofast/ip.h"
#include "gofast/structured.h"
#include "gofast/linear.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef enum {
    GF_COLUMN_NUMBER, GF_COLUMN_HASH, GF_COLUMN_DICTIONARY,
    GF_COLUMN_TFIDF, GF_COLUMN_NGRAMS, GF_COLUMN_FLOAT_CATEGORY, GF_COLUMN_HASH_UTF8,
    GF_COLUMN_DICTIONARY_UTF8, GF_COLUMN_TFIDF_UTF8, GF_COLUMN_NGRAMS_UTF8, GF_COLUMN_TAGS_UTF8,
    GF_COLUMN_MISSING_INDICATOR, GF_COLUMN_BOOLEAN, GF_COLUMN_DATETIME, GF_COLUMN_DURATION, GF_COLUMN_FORMATTED_NUMBER, GF_COLUMN_VECTOR, GF_COLUMN_COORDINATES, GF_COLUMN_ORDINAL, GF_COLUMN_IP, GF_COLUMN_EMAIL, GF_COLUMN_URL, GF_COLUMN_PHONE, GF_COLUMN_POSTAL
} gf_column_kind;
typedef struct { const gf_dictionary *country, *prefix; } gf_pipeline_phone;
typedef struct { const gf_dictionary *code, *region, *area; } gf_pipeline_postal;
typedef struct {
    const gf_dictionary *host, *tld, *path; /* optional whole-value dictionaries */
} gf_pipeline_url;
typedef struct {
    const gf_dictionary *domain, *tld; /* optional whole-value dictionaries */
} gf_pipeline_email;
typedef struct {
    const gf_dictionary *network; /* optional whole-value dictionary for /24 or /48 network */
} gf_pipeline_ip;
typedef struct { double latitude, longitude; } gf_pipeline_coordinates;
typedef struct {
    size_t size;
    const double *fills; /* size finite values when missing imputation is enabled */
} gf_pipeline_vector;
typedef struct {
    gf_datetime_format format;
    int include_date, include_time;
    double origin;
} gf_pipeline_datetime;
typedef struct {
    size_t input_column;
    gf_column_kind kind;
    size_t width; /* 1 for number; encoder dimension otherwise */
    const void *encoder; /* encoder for text/category columns, gf_pipeline_datetime, gf_number_format, gf_pipeline_vector, gf_pipeline_coordinates, gf_pipeline_ip, gf_pipeline_email, gf_pipeline_url or gf_ordinal */
    int impute_empty;
    double imputed_value;
    int impute_missing; /* also recognize NA, N/A, NaN, null, none and ? */
} gf_pipeline_column;
typedef struct {
    const gf_pipeline_column *columns;
    size_t column_count;
    const double *offsets, *factors; /* both NULL, or one per output feature */
    size_t feature_count;
} gf_pipeline;
/* A positional raw-record preprocessing pipeline. ASCII and UTF-8 variants
 * of the text encoders are separately selectable.
 * Numeric values use the C numeric locale. Empty numeric fields fail unless
 * impute_empty or impute_missing is set. An indicator column writes 1 for a
 * missing value, 0 otherwise. Encoders and scaler storage are borrowed and
 * must outlive the pipeline. Fields, output, scratch and model storage cannot
 * overlap. The caller must pass non-NULL data even for an empty field.
 * Datetime columns require an explicit layout; imputed values are UTC epoch
 * seconds or seconds from midnight for time-only values. Output may be modified
 * on failure. */
gf_status gf_pipeline_validate(const gf_pipeline *pipeline);
gf_status gf_pipeline_encode(const gf_pipeline *pipeline, const gf_text_span *fields,
                              size_t field_count, double *output, size_t output_count,
                              char *scratch, size_t scratch_capacity);
typedef struct { gf_text_span name, value; } gf_named_field;
/* Map a name-keyed record to positional spans using the same rules as
 * gf_pipeline_encode_named. Values borrow the input, or an empty string. */
gf_status gf_record_bind_names(const gf_text_span *field_names, size_t field_name_count,
                                const gf_named_field *record, size_t record_count,
                                gf_text_span *positional, size_t positional_capacity);
/* Encode a name-keyed raw record. field_names maps pipeline input-column
 * indices to case-sensitive UTF-8 byte spans; named fields may arrive in any
 * order. Missing names supply an empty value, and unrecognized names are
 * ignored. Duplicate record names or duplicate field_names are rejected.
 * positional has field_name_count entries and is scratch. All arrays and
 * referenced name/value data must be distinct from mutable output/scratch. */
gf_status gf_pipeline_encode_named(const gf_pipeline *pipeline,
                                    const gf_text_span *field_names, size_t field_name_count,
                                    const gf_named_field *record, size_t record_count,
                                    gf_text_span *positional, size_t positional_capacity,
                                    double *output, size_t output_count,
                                    char *scratch, size_t scratch_capacity);
/* Encode selected records from a row-major matrix of text spans into a
 * row-major numeric matrix. indices=NULL selects the first selected_count
 * records. Scratch is reused for every record; arrays must be distinct.
 * Output may be partially written on error. */
gf_status gf_pipeline_encode_records(const gf_pipeline *pipeline, const gf_text_span *records,
                                       size_t record_count, size_t fields_per_record,
                                       const size_t *indices, size_t selected_count,
                                       double *output, size_t output_count,
                                       char *scratch, size_t scratch_capacity);
/* Fit offsets/factors on selected training records only. pipeline must not
 * already have a scaler. matrix is temporary selected_count*feature_count
 * doubles; offsets and factors have feature_count entries. All storage must
 * be distinct; fitting may overwrite outputs on failure. */
gf_status gf_pipeline_fit_scaler(const gf_pipeline *pipeline, const gf_text_span *records,
                                  size_t record_count, size_t fields_per_record,
                                  const size_t *indices, size_t selected_count, gf_scale_method method,
                                  double *matrix, size_t matrix_capacity, double *offsets, double *factors,
                                  size_t scaler_capacity, char *scratch, size_t scratch_capacity);
/* As above, but scale only numeric features, including missing indicators
 * and numeric parts of structured columns. Encoded text/category components
 * receive identity scaling. Feature order remains the pipeline's positional
 * order and may differ from gopher-learn's full-model feature order. */
gf_status gf_pipeline_fit_numeric_scaler(const gf_pipeline *pipeline, const gf_text_span *records,
                                          size_t record_count, size_t fields_per_record,
                                          const size_t *indices, size_t selected_count, gf_scale_method method,
                                          double *matrix, size_t matrix_capacity, double *offsets, double *factors,
                                          size_t scaler_capacity, char *scratch, size_t scratch_capacity);
/* Construct the reference model's numeric-first, encoded-text-second feature
 * order. Each output entry is an index into a positional pipeline vector;
 * within each group pipeline column order is preserved. To match a Go model,
 * the caller must also supply columns in the same order as that model.
 * permutation has feature_count entries, and storage must not overlap. */
gf_status gf_pipeline_reference_order(const gf_pipeline *pipeline, size_t *permutation, size_t capacity);
/* Encode and reorder a record. Positional workspace and output each need
 * feature_count doubles and must be distinct from the permutation and model. */
gf_status gf_pipeline_encode_reference(const gf_pipeline *pipeline, const gf_text_span *fields,
                                         size_t field_count, const size_t *permutation, size_t permutation_count,
                                         double *positional, size_t positional_count,
                                         double *output, size_t output_count,
                                         char *scratch, size_t scratch_capacity);
/* Prepare an aligned training matrix and target vector from selected rows.
 * target_width is one for regression or the number of outputs for a dense
 * network. targets and optional weights are aligned with the full records
 * matrix; output_targets/output_weights are compacted in selection order.
 * Output buffers have at least selected_count*feature_count,
 * selected_count*target_width and selected_count elements, respectively.
 * Select and fit preprocessing on training rows before calling this function;
 * reusing that fitted pipeline for validation avoids leakage. All buffers must
 * be distinct. Workspaces and outputs may be partially written on error. */
gf_status gf_pipeline_prepare_training(const gf_pipeline *pipeline, const gf_text_span *records,
                                        size_t record_count, size_t fields_per_record,
                                        const size_t *indices, size_t selected_count,
                                        const double *targets, size_t target_values, size_t target_width,
                                        const double *weights, size_t weight_count,
                                        double *matrix, size_t matrix_capacity,
                                        double *output_targets, size_t output_target_capacity,
                                        double *output_weights, size_t output_weight_capacity,
                                        char *text_scratch, size_t text_capacity);
/* Fit linear regression over selected raw records using a fitted pipeline.
 * Coefficients describe the encoded/scaled feature space. The caller retains
 * that same pipeline for prediction. Numeric training buffers and fit scratch
 * are caller-owned; weighted mode is selected by a non-NULL weights array. */
gf_status gf_pipeline_linear_fit(const gf_pipeline *pipeline, const gf_text_span *records,
                                  size_t record_count, size_t fields_per_record,
                                  const size_t *indices, size_t selected_count,
                                  const double *targets, size_t target_count,
                                  const double *weights, size_t weight_count, double l2,
                                  double *matrix, size_t matrix_capacity,
                                  double *selected_targets, size_t selected_target_capacity,
                                  double *selected_weights, size_t selected_weight_capacity,
                                  double *coefficients, double *bias,
                                  double *fit_scratch, size_t fit_scratch_count,
                                  char *text_scratch, size_t text_capacity);
/* Classification counterpart. Class indices and optional sample weights are
 * aligned with the full table and compacted in selection order. Coefficients
 * use the fitted pipeline's feature space; keep the pipeline with the model. */
gf_status gf_pipeline_logistic_fit(const gf_pipeline *pipeline, const gf_text_span *records,
                                    size_t record_count, size_t fields_per_record,
                                    const size_t *indices, size_t selected_count,
                                    const size_t *targets, size_t target_count, size_t classes,
                                    const double *weights, size_t weight_count,
                                    const gf_logistic_config *config,
                                    double *matrix, size_t matrix_capacity,
                                    size_t *selected_targets, size_t selected_target_capacity,
                                    double *selected_weights, size_t selected_weight_capacity,
                                    double *coefficients, double *biases, gf_logistic_report *report,
                                    double *fit_scratch, size_t fit_scratch_count,
                                    char *text_scratch, size_t text_capacity);
typedef struct {
    double *train_matrix; size_t train_matrix_capacity;
    double *train_targets; size_t train_target_capacity;
    double *train_weights; size_t train_weight_capacity;
    double *validation_matrix; size_t validation_matrix_capacity;
    double *validation_targets; size_t validation_target_capacity;
    double *validation_weights; size_t validation_weight_capacity;
    double *fit_scratch; size_t fit_scratch_count;
    size_t *fit_indices; size_t fit_index_count;
    double *batch_weights; size_t batch_weight_capacity;
    char *text_scratch; size_t text_capacity;
} gf_pipeline_dense_storage;
/* Prepare selected training/validation rows and run dense epoch training.
 * targets is a full-table row-major vector of network outputs; weights are
 * optional full-table row weights. Validation indices must be supplied when
 * validation_count>0 and must not intersect training rows. The caller must
 * fit the pipeline on training rows only. Storage is borrowed and distinct;
 * a failed fit can leave earlier updates and workspaces changed. */
gf_status gf_pipeline_dense_fit(const gf_pipeline *pipeline, gf_dense_network *network,
                                 const gf_text_span *records, size_t record_count, size_t fields_per_record,
                                 const size_t *training_indices, size_t training_count,
                                 const size_t *validation_indices, size_t validation_count,
                                 const double *targets, size_t target_values,
                                 const double *weights, size_t weight_count,
                                 const gf_fit_config *config, gf_optimizer *optimizer,
                                 const gf_fit_hooks *hooks, gf_fit_report *report,
                                 gf_pipeline_dense_storage *storage);
typedef struct {
    double *matrix; size_t matrix_capacity;
    double *targets; size_t target_capacity;
    double *weights; size_t weight_capacity;
    double *base; /* classes entries for multiclass, otherwise one */
    gf_tree *trees; size_t tree_capacity;
    gf_tree_node *nodes; size_t node_capacity;
    double *fit_scratch; size_t fit_scratch_count;
    size_t *fit_indices; size_t fit_index_count;
    gf_gbdt_train_frame *frames; size_t frame_count;
    char *text_scratch; size_t text_capacity;
} gf_pipeline_gbdt_storage;
/* Prepare selected raw records and fit a gradient-boosted tree model. Full
 * table targets are numeric; classification uses integer class codes. Any
 * validation matrix or bin map in config must already be encoded using the
 * same fitted pipeline and training-row order. Model and pipeline remain
 * separate borrowed objects; all storage must be distinct. */
gf_status gf_pipeline_gbdt_fit(const gf_pipeline *pipeline, gf_gbdt *model,
                                const gf_text_span *records, size_t record_count, size_t fields_per_record,
                                const size_t *indices, size_t selected_count,
                                const double *targets, size_t target_count,
                                const double *weights, size_t weight_count, size_t classes,
                                const gf_gbdt_train_config *config, gf_pipeline_gbdt_storage *storage);
/* Encode then run an existing dense network. features has feature_count
 * doubles, network_scratch has the network's predict_doubles; all buffers are
 * distinct. Network and encoder storage remain caller-owned. */
gf_status gf_pipeline_dense_predict(const gf_pipeline *pipeline, const gf_dense_network *network,
                                     const gf_text_span *fields, size_t field_count,
                                     double *features, size_t feature_capacity,
                                     char *text_scratch, size_t text_capacity,
                                     double *output, size_t output_count,
                                     double *network_scratch, size_t network_scratch_count);
gf_status gf_pipeline_batch_network_predict(const gf_pipeline *pipeline, const gf_batch_network *network,
                                             const gf_text_span *fields, size_t field_count,
                                             double *features, size_t feature_capacity,
                                             char *text_scratch, size_t text_capacity,
                                             double *output, size_t output_count,
                                             double *network_scratch, size_t network_scratch_count);
/* Other model adapters use the same caller-owned preprocessing workspace and
 * aliasing rules. The GLN1 adapter converts features into float_input. */
gf_status gf_pipeline_network32_predict(const gf_pipeline *pipeline, const gf_network32 *network,
                                         const gf_text_span *fields, size_t field_count,
                                         double *features, size_t feature_capacity,
                                         char *text_scratch, size_t text_capacity,
                                         float *float_input, size_t float_input_capacity,
                                         float *output, size_t output_count,
                                         float *network_scratch, size_t network_scratch_count);
gf_status gf_pipeline_linear_predict(const gf_pipeline *pipeline, const double *weights, double bias,
                                      const gf_text_span *fields, size_t field_count,
                                      double *features, size_t feature_capacity,
                                      char *text_scratch, size_t text_capacity, double *result);
gf_status gf_pipeline_logistic_probabilities(const gf_pipeline *pipeline, const double *weights,
                                              const double *biases, size_t classes,
                                              const gf_text_span *fields, size_t field_count,
                                              double *features, size_t feature_capacity,
                                              char *text_scratch, size_t text_capacity,
                                              double *probabilities, size_t probability_count);
gf_status gf_pipeline_gbdt_scores(const gf_pipeline *pipeline, const gf_gbdt *model,
                                   const gf_text_span *fields, size_t field_count,
                                   double *features, size_t feature_capacity,
                                   char *text_scratch, size_t text_capacity,
                                   double *scores, size_t score_count);
gf_status gf_pipeline_gbdt_probabilities(const gf_pipeline *pipeline, const gf_gbdt *model,
                                          const gf_text_span *fields, size_t field_count,
                                          double *features, size_t feature_capacity,
                                          char *text_scratch, size_t text_capacity,
                                          double *probabilities, size_t probability_count);
/* Hoeffding tree and forest adapters use the same preprocessing workspace.
 * Forest scratch needs one double per output. */
gf_status gf_pipeline_hoeffding_tree_predict(const gf_pipeline *pipeline, const gf_hoeffding_tree *tree,
                                               const gf_text_span *fields, size_t field_count,
                                               double *features, size_t feature_capacity,
                                               char *text_scratch, size_t text_capacity,
                                               double *output, size_t output_count);
gf_status gf_pipeline_hoeffding_forest_predict(const gf_pipeline *pipeline, const gf_hoeffding_forest *forest,
                                                 const gf_text_span *fields, size_t field_count,
                                                 double *features, size_t feature_capacity,
                                                 char *text_scratch, size_t text_capacity,
                                                 double *output, size_t output_count,
                                                 double *model_scratch, size_t model_scratch_count);
gf_status gf_pipeline_dense_interval(const gf_pipeline *pipeline, const gf_dense_network *network,
                                      const gf_text_span *fields, size_t field_count,
                                      double *features, size_t feature_capacity,
                                      char *text_scratch, size_t text_capacity,
                                      double offset, double factor, gf_prediction_interval *output,
                                      double *network_scratch, size_t network_scratch_count);
gf_status gf_pipeline_gbdt_interval(const gf_pipeline *pipeline, const gf_gbdt *point,
                                     const gf_gbdt *low, const gf_gbdt *high,
                                     const gf_text_span *fields, size_t field_count,
                                     double *features, size_t feature_capacity,
                                     char *text_scratch, size_t text_capacity,
                                     gf_prediction_interval *output);
#ifdef __cplusplus
}
#endif
#endif
