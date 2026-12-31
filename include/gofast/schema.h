/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_SCHEMA_H
#define GOFAST_SCHEMA_H
#include "gofast/pipeline.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef enum {
    GF_SCHEMA_TEXT, GF_SCHEMA_NUMBER, GF_SCHEMA_BOOLEAN,
    GF_SCHEMA_DATETIME, GF_SCHEMA_DURATION, GF_SCHEMA_FORMATTED_NUMBER, GF_SCHEMA_VECTOR, GF_SCHEMA_COORDINATES, GF_SCHEMA_ORDINAL, GF_SCHEMA_IP, GF_SCHEMA_EMAIL, GF_SCHEMA_URL, GF_SCHEMA_PHONE, GF_SCHEMA_POSTAL
} gf_schema_kind;
typedef struct {
    gf_schema_kind kind;
    int has_missing;
    gf_pipeline_datetime datetime;
    gf_number_format number;
    gf_pipeline_vector vector;
    gf_pipeline_coordinates coordinates;
    gf_ordinal ordinal;
    gf_pipeline_ip ip;
    gf_pipeline_email email;
    gf_pipeline_url url;
    gf_pipeline_phone phone;
    gf_pipeline_postal postal;
    const gf_dictionary *text_dictionary; /* optional whole-value dictionary */
    gf_column_kind text_kind;
    const void *text_encoder;
    size_t text_width; /* zero retains the legacy whole-dictionary behavior */
} gf_schema_column;
typedef struct {
    int auto_select;
    gf_text_encoder_type type;
    gf_text_scan_config scan;
    size_t hash_dimensions, tfidf_max_terms, ngram_size, ngram_max_capacity;
    double ngram_crop_ratio;
} gf_schema_text_config;
typedef struct {
    gf_dictionary dictionary;
    gf_tfidf tfidf;
    gf_ngrams ngrams;
    gf_tags tags;
    gf_dictionary_entry *entries; size_t entry_capacity;
    gf_tfidf_term *terms; size_t term_capacity;
    char *text; size_t text_capacity;
    char *scratch; size_t scratch_capacity;
    char *combination; size_t combination_capacity;
} gf_schema_text_storage;
/* Go-inspired defaults for automatic UTF-8 text-encoder selection and fit. */
gf_status gf_schema_text_config_default(gf_schema_text_config *config);
/* Fit and attach an encoder for one text schema using only selected records.
 * indices=NULL selects the first selected_count rows. `documents` is scratch
 * for selected_count spans. Model descriptors and vocabulary arrays in
 * storage must remain alive; scratch, combination and documents may be reused
 * after fitting. All mutable storage and input records must be distinct.
 * In auto mode, scan may temporarily use entries, text and scratch before
 * the final encoder is fitted. The schema changes only on success; storage
 * may change on failure. Empty vocabularies cannot form pipeline columns. */
gf_status gf_schema_fit_text(gf_schema_column *schema, size_t field,
                              const gf_text_span *records, size_t record_count, size_t fields,
                              const size_t *indices, size_t selected_count,
                              const gf_schema_text_config *config, gf_schema_text_storage *storage,
                              gf_text_span *documents, size_t document_capacity,
                              gf_text_encoder_type *chosen);
/* Apply the same selection policy to all non-ignored text fields. storages
 * and chosen have fields entries; only text positions are read or written.
 * Each fitted field needs distinct retained vocabulary/model storage. The
 * documents scratch is reused across columns; earlier fields may have been
 * fitted if a later column fails. */
gf_status gf_schema_fit_text_table(gf_schema_column *schemas, size_t fields,
                                    const gf_text_span *records, size_t record_count,
                                    const unsigned char *ignored, const size_t *indices,
                                    size_t selected_count, const gf_schema_text_config *config,
                                    gf_schema_text_storage *storages, size_t storage_count,
                                    gf_text_span *documents, size_t document_capacity,
                                    gf_text_encoder_type *chosen, size_t chosen_capacity);
/* Fit every textual part of a structured column from selected rows, using
 * frequency-limited whole-value dictionaries. The caller supplies three model
 * and storage slots (only the first one/two may be used for IP/email/phone).
 * Retained entries and dictionary bytes must remain distinct and alive;
 * temporary storage and column_values may be reused after fitting. Schema
 * pointers are attached only after all parts succeed. */
gf_status gf_schema_fit_structured(gf_schema_column *schema, size_t field,
                                    const gf_text_span *records, size_t record_count, size_t fields,
                                    const size_t *indices, size_t selected_count, size_t max_entries,
                                    gf_dictionary *models, size_t model_count,
                                    gf_structured_dictionary_storage *storages, size_t storage_count,
                                    gf_text_span *column_values, size_t value_capacity);
/* Extract classification labels from selected training records, trim ASCII
 * whitespace, deduplicate and sort by UTF-8 bytes like Go string order.
 * Output spans borrow the input records. Empty labels are invalid. Unicode
 * whitespace trimming is not yet supported. labels may change on failure. */
gf_status gf_schema_fit_labels(const gf_text_span *records, size_t record_count, size_t fields,
                                size_t target_field, const size_t *indices, size_t selected_count,
                                gf_text_span *labels, size_t label_capacity, size_t *label_count);
/* Encode selected class targets against a sorted label list, or parse finite
 * regression targets. indices=NULL selects the first selected_count rows.
 * Output has selected_count entries and may be partially written on error. */
gf_status gf_schema_class_targets(const gf_text_span *records, size_t record_count, size_t fields,
                                   size_t target_field, const size_t *indices, size_t selected_count,
                                   const gf_text_span *labels, size_t label_count,
                                   size_t *output, size_t output_capacity);
gf_status gf_schema_regression_targets(const gf_text_span *records, size_t record_count, size_t fields,
                                        size_t target_field, const size_t *indices, size_t selected_count,
                                        double *output, size_t output_capacity);
/* Fit a one-dimensional target scaler on selected training rows only. The
 * work array has selected_count doubles; offset and factor are ready for a
 * regression raw model's has_target_scaler fields. */
gf_status gf_schema_fit_target_scaler(const gf_text_span *records, size_t record_count, size_t fields,
                                       size_t target_field, const size_t *indices, size_t selected_count,
                                       gf_scale_method method, double *work, size_t work_capacity,
                                       double *offset, double *factor);
/* Transform or inverse-transform finite numeric targets in-place or between
 * distinct arrays. Uses (value-offset)*factor in the forward direction.
 * Output can contain a successfully transformed prefix on error. */
gf_status gf_schema_target_scale(const double *input, size_t count, double offset, double factor,
                                  int inverse, double *output, size_t output_capacity);
/* Convert selected text labels to a row-major one-hot matrix. Labels must be
 * sorted as returned by gf_schema_fit_labels. For a full-table target matrix,
 * pass indices=NULL and selected_count=record_count. This output can be used
 * with gf_pipeline_dense_fit. */
gf_status gf_schema_one_hot_targets(const gf_text_span *records, size_t record_count, size_t fields,
                                     size_t target_field, const size_t *indices, size_t selected_count,
                                     const gf_text_span *labels, size_t label_count,
                                     double *output, size_t output_capacity);
/* Infer a supported column type from byte spans. Pointers and lengths need
 * count entries and are scratch; the result's number.unit may borrow text
 * from a value. With impute_missing, recognized missing tokens are ignored;
 * otherwise a blank causes nonnumeric values to fall back to text. Plain
 * numeric values with leading zeros are treated as text. duration_hint makes
 * time-only values prefer duration. Some structured text types are detected;
 * name hints, ordinal refinement and the remaining Go layouts require the
 * named variant below or are not yet supported. */
gf_status gf_schema_detect(const gf_text_span *values, size_t count, int impute_missing, int duration_hint,
                            gf_schema_column *column, const char **pointers, size_t *lengths,
                            size_t workspace_count);
/* Like gf_schema_detect, with ASCII column-name hints for Unix time, plain
 * phone and postal values, coordinates and duration. If scratch is non-NULL,
 * text columns are also checked against built-in ordinal scales. This covers
 * a subset of the reference's Unicode/name and structured-text heuristics. */
gf_status gf_schema_detect_named(const char *name, size_t name_length,
                                  const gf_text_span *values, size_t count, int impute_missing,
                                  gf_schema_column *column, const char **pointers, size_t *lengths,
                                  size_t workspace_count, char *scratch, size_t scratch_capacity);
/* Infer every non-ignored column from selected rows of a row-major record
 * matrix. names may be NULL or one span per field. indices=NULL selects the
 * first selected_count rows. Results has fields_per_record entries; ignored
 * positions are zeroed as text schemas. column_values, pointers and lengths
 * each need selected_count entries, and all arrays must be distinct. Schema
 * number-unit spans borrow records. Partial results/workspaces remain on error. */
gf_status gf_schema_detect_table(const gf_text_span *records, size_t record_count,
                                  size_t fields_per_record, const gf_text_span *names,
                                  const unsigned char *ignored, const size_t *indices,
                                  size_t selected_count, int impute_missing,
                                  gf_schema_column *results, size_t result_capacity,
                                  gf_text_span *column_values, const char **pointers, size_t *lengths,
                                  size_t workspace_count, char *scratch, size_t scratch_capacity);
/* Refine a text schema using built-in ordinal scales. Unknown scales leave
 * the schema unchanged; normalizing values requires caller-provided scratch. */
gf_status gf_schema_refine_ordinal(gf_schema_column *column, const gf_text_span *values, size_t count,
                                    int skip_missing, char *scratch, size_t scratch_capacity);
/* Fit the median ordinal index with a separate Unicode normalization buffer.
 * Selection and missing-value rules match gf_schema_fit_impute. */
gf_status gf_schema_fit_ordinal_impute(const gf_schema_column *column, const gf_text_span *values,
                                        size_t values_count, const size_t *indices, size_t selected_count,
                                        double *scratch, size_t scratch_count, char *text_scratch,
                                        size_t text_capacity, double *fill, int *indicator);
/* Fit the median from selected training values (0 when none are parseable),
 * and indicate whether any selected value is missing. indices=NULL selects
 * values[0..selected_count); otherwise each index addresses values_count.
 * Invalid nonmissing values are skipped as in gopher-learn. scratch has at
 * least selected_count doubles and is modified. */
gf_status gf_schema_fit_impute(const gf_schema_column *column, const gf_text_span *values,
                                size_t values_count, const size_t *indices, size_t selected_count,
                                double *scratch, size_t scratch_count, double *fill, int *indicator);
/* Fit one median per position of a vector or coordinate column. Coordinate
 * columns have size two. scratch needs
 * selected_count*vector.size + vector.size doubles; fills needs vector.size
 * entries. Missing rows set indicator. Invalid nonmissing rows are skipped.
 * Initialize schema.vector.fills, or schema.coordinates with the two results,
 * before making an imputed pipeline column. All arrays must be distinct. */
gf_status gf_schema_fit_vector_impute(const gf_schema_column *column, const gf_text_span *values,
                                       size_t values_count, const size_t *indices, size_t selected_count,
                                       double *scratch, size_t scratch_count,
                                       double *fills, size_t fill_count, int *indicator);
/* Translate a detected column to a pipeline column. Text columns require a
 * caller-fitted text encoder or whole-value text_dictionary. The schema and borrowed storage
 * must remain alive; impute enables supplied scalar or per-component fills.
 * Construct a separate GF_COLUMN_MISSING_INDICATOR when needed. */
gf_status gf_schema_pipeline_column(const gf_schema_column *schema, size_t input_column,
                                     int impute, double fill, gf_pipeline_column *column);
/* Fit median fills and missing indicators for every selected training column.
 * fills and indicators have fields entries. component_fills holds all vector
 * medians, in field order; schemas borrow those slices on success. Coordinate
 * medians are written into the schemas. column_values holds selected_count
 * spans. scratch must fit the largest (selected_count+1)*vector width, or
 * selected_count for scalar columns. All mutable storage must be distinct.
 * Text and structured parts receive no imputation. On failure schemas and
 * output arrays may already have changed. */
gf_status gf_schema_fit_table_imputation(gf_schema_column *schemas, size_t fields,
                                          const gf_text_span *records, size_t record_count,
                                          const unsigned char *ignored, const size_t *indices,
                                          size_t selected_count, double *fills, unsigned char *indicators,
                                          size_t fill_capacity, double *component_fills,
                                          size_t component_capacity, size_t *components_written,
                                          gf_text_span *column_values, size_t workspace_count,
                                          double *scratch, size_t scratch_count,
                                          char *text_scratch, size_t text_capacity);
/* Build a positional pipeline from configured schemas. fills has one scalar
 * per field; vector/coordinate fills and structured dictionaries are attached
 * to the schemas separately. indicator, when non-NULL, has one byte per field
 * and adds an adjacent missing indicator for scalar/vector/date/coordinate
 * fields. Text needs a caller-fitted encoder; structured parts need their
 * optional dictionaries attached before this call. ignored may be NULL. All
 * referenced schemas, dictionaries and columns must outlive the pipeline.
 * columns may be partially written on error; pipeline changes only on success. */
gf_status gf_schema_build_pipeline(const gf_schema_column *schemas, size_t fields,
                                     const unsigned char *ignored, int impute,
                                     const double *fills, const unsigned char *indicator,
                                     gf_pipeline_column *columns, size_t column_capacity,
                                     gf_pipeline *pipeline);
#ifdef __cplusplus
}
#endif
#endif
