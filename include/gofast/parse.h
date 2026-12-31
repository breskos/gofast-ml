/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_PARSE_H
#define GOFAST_PARSE_H
#include "gofast/gofast.h"
#include "gofast/csv.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Parse a finite C-locale floating-point token without requiring a terminating
 * NUL. Uses the C library strtod and requires LC_NUMERIC's decimal point to
 * be ".". Tokens longer than 127 bytes and non-finite results are rejected. */
gf_status gf_parse_float(const char *text, size_t length, double *value);
/* Convert a decoded CSV record to numeric features and a target byte span.
 * target_column is zero-based; ignored, when non-NULL, has field_count bytes
 * and marks feature columns to skip. The target must not be ignored. ASCII
 * whitespace is trimmed. The target span refers to scratch, which must remain
 * unchanged while it is used. On error features may have been overwritten;
 * feature_count and target are changed only on success. All buffers must be
 * distinct. Classification labels are returned as text; regression callers
 * can pass the returned span to gf_parse_float. */
gf_status gf_csv_numeric_record(const char *scratch, size_t scratch_length,
                                 const gf_csv_field *fields, size_t field_count,
                                 size_t target_column, const unsigned char *ignored,
                                 double *features, size_t feature_capacity,
                                 size_t *feature_count, gf_csv_field *target);
typedef struct { const char *data; size_t length; } gf_csv_name;
/* Resolve names in a decoded CSV header. Header names are ASCII-trimmed;
 * requested names are matched byte-for-byte, using the first matching column.
 * A NULL or empty target name selects the last column. ignored_output has one
 * byte per field. Missing names, an ignored target and zero feature columns
 * fail. On error the mask may change; target and feature count do not. */
gf_status gf_csv_header_layout(const char *header, size_t header_length,
                                const gf_csv_field *fields, size_t field_count,
                                const char *target_name, size_t target_length,
                                const gf_csv_name *ignored_names, size_t ignored_count,
                                unsigned char *ignored_output, size_t ignored_capacity,
                                size_t *target_column, size_t *feature_count);
typedef struct {
    size_t position, columns;
    int header_pending;
} gf_csv_numeric_reader;
/* Initialize a reader over immutable in-memory CSV input. If has_header is
 * nonzero, the first nonblank record is consumed as a header and determines
 * the column count. Use target_column=SIZE_MAX to select the last column.
 * ignored, when non-NULL, must have at least one entry per column.
 * Each successful call yields numeric features and a target span into scratch;
 * a later call may overwrite it. Records must all have the same column count.
 * Reader state, feature_count and target are unchanged on error; scratch,
 * fields and features may be overwritten. GF_END commits end-of-input. */
gf_status gf_csv_numeric_reader_init(gf_csv_numeric_reader *reader, int has_header);
gf_status gf_csv_numeric_next(gf_csv_numeric_reader *reader, const void *input, size_t length,
                              char delimiter, size_t target_column,
                              const unsigned char *ignored, size_t ignored_count,
                              char *scratch, size_t scratch_capacity,
                              gf_csv_field *fields, size_t field_capacity,
                              double *features, size_t feature_capacity,
                              size_t *feature_count, gf_csv_field *target);
typedef enum { GF_DATA_REGRESSION, GF_DATA_CLASSIFICATION } gf_dataset_task;
typedef struct {
    gf_dataset_task task;
    size_t rows, features, label_count, label_bytes_used;
    double *inputs, *values;
    size_t *classes;
    gf_csv_field *labels; /* spans in label_bytes */
    char *label_bytes;
} gf_dataset;
typedef struct {
    char delimiter;
    int has_header;
    size_t target_column; /* SIZE_MAX selects last */
    const unsigned char *ignored;
    size_t ignored_count, features;
} gf_csv_dataset_config;
typedef struct {
    double *inputs; size_t input_capacity; /* doubles */
    double *values; size_t value_capacity; /* regression only */
    size_t *classes; size_t class_capacity; /* classification only */
    gf_csv_field *labels; size_t label_capacity;
    char *label_bytes; size_t label_byte_capacity;
    char *record_bytes; size_t record_byte_capacity;
    gf_csv_field *fields; size_t field_capacity;
    double *row; size_t row_capacity;
} gf_dataset_storage;
/* Load complete numeric features from a memory-backed CSV into caller-owned
 * row-major arrays. Targets are parsed as finite numbers for regression, or
 * interned in order of appearance for classification. Labels are byte spans
 * in label_bytes. Column names are not resolved. All storage must be distinct.
 * On failure storage may be overwritten, but dataset is unchanged. Empty data
 * is accepted, except when the requested header is missing. */
gf_status gf_dataset_from_csv(gf_dataset *dataset, gf_dataset_task task,
                               const void *input, size_t length,
                               const gf_csv_dataset_config *config,
                               gf_dataset_storage *storage);
/* As above with a required header and columns selected by name. mask has one
 * byte per header column and is scratch storage; names and storage must not
 * alias. The number of features is inferred from the header. */
gf_status gf_dataset_from_csv_named(gf_dataset *dataset, gf_dataset_task task,
                                     const void *input, size_t length, char delimiter,
                                     const char *target_name, size_t target_length,
                                     const gf_csv_name *ignored_names, size_t ignored_count,
                                     unsigned char *mask, size_t mask_capacity,
                                     gf_dataset_storage *storage);
/* Load LIBSVM records using the fixed dense feature count. Empty lines and
 * comment lines are skipped. The row workspace and output storage have the
 * same ownership, label and error semantics as gf_dataset_from_csv. */
gf_status gf_dataset_from_libsvm(gf_dataset *dataset, gf_dataset_task task,
                                  const void *input, size_t length, size_t features,
                                  gf_dataset_storage *storage);
/* Materialize one-hot rows from a classification dataset, for dense-network
 * training. The output has rows*label_count doubles and must not overlap any
 * dataset storage. At least two labels are required. */
gf_status gf_dataset_one_hot(const gf_dataset *dataset, double *output, size_t output_count);
/* Parse at least two finite numbers separated by comma, semicolon or |.
 * Bracketed lists may also be whitespace-separated. output=NULL with
 * capacity=0 validates and counts without storing. Otherwise output has at
 * least the number of elements and may be partially written on error.
 * Requires the C numeric locale; arrays must not overlap. */
gf_status gf_parse_vector(const char *text, size_t length, double *output,
                           size_t capacity, size_t *count);
/* Parse a latitude and longitude in degrees from comma/semicolon-separated
 * or whitespace-separated fields, optionally bracketed and marked with N/S,
 * E/W/O or degree signs. Semicolons allow decimal commas. marked indicates a
 * hemisphere or degree sign. Coordinates must lie in [-90,90] and [-180,180].
 * Requires the C numeric locale. Outputs change only on success. */
gf_status gf_parse_coordinates(const char *text, size_t length,
                                double *latitude, double *longitude, int *marked);
/* Produce latitude, longitude and the point on the unit sphere. */
gf_status gf_encode_coordinates(double latitude, double longitude, double *output, size_t output_count);
/* Parse one ASCII-whitespace-separated LIBSVM line. Indices are 1-based,
 * missing features are zero, repeated indices use the last value. The label
 * is a byte span in line and can be text or parsed with gf_parse_float.
 * Feature storage may be overwritten on errors; label changes only on success.
 * Empty lines and comment lines return GF_END. UTF-8 whitespace and the full
 * Go ParseFloat grammar are not supported. No dynamic allocation. */
gf_status gf_libsvm_parse_line(const char *line, size_t length, double *features,
                               size_t feature_count, gf_csv_field *label);
#ifdef __cplusplus
}
#endif
#endif
