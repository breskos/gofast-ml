/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_RECORDS_H
#define GOFAST_RECORDS_H
#include "gofast/auto_fit.h"
#include "gofast/explain.h"
#include "gofast/onnx.h"
#include "gofast/schema.h"
#include "gofast/series.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Automatic model choice for raw records, such as the rows of a CSV file. The
 * kind of every column is detected; columns without information, such as IDs,
 * are left out; the encoding of a column is chosen by comparison; and the
 * candidates of gf_auto_fit compete on the result. The model takes raw records,
 * explains its predictions and fits in one file. Vocabularies of text columns
 * come from all records given; everything learned from the target, and fills
 * and scaling, comes from the training part of every fold. Hosted profile. */
typedef struct {
    const gf_text_span *cells;        /* rows x fields */
    size_t rows, fields;
    const gf_text_span *names;        /* one per field */
} gf_records;
typedef enum {
    GF_ENCODING_AUTO,
    GF_ENCODING_FORMAT,               /* features of the kind: calendar, domain, unit, order */
    GF_ENCODING_NUMBER, GF_ENCODING_VECTOR,
    GF_ENCODING_CATEGORIES,           /* one feature per value, or sets of values in trees */
    GF_ENCODING_WORDS, GF_ENCODING_TFIDF, GF_ENCODING_HASHING, GF_ENCODING_NGRAMS, GF_ENCODING_TAGS
} gf_records_encoding;
typedef struct {
    const char *column;
    gf_records_encoding encoding;     /* AUTO keeps the choice open */
    const gf_text_span *levels; size_t level_count; /* order of the values, lowest first */
    /* 1: the prediction never falls when the value grows, -1: it never rises;
     * for numbers, durations, yes/no and orders, see gf_auto_data.monotone. */
    int monotone;
} gf_records_rule;
/* A feature from the past of a record: an earlier value (LAG), the value
 * before it minus the one steps rows earlier (DIFFERENCE), or a statistic of
 * the last steps rows, or of a period: seconds for a date as time, or units of
 * a numeric time. Only records of the same entity at an earlier time count. The
 * column holds numbers or is the target; a class counts as its index. */
typedef struct { const char *column; gf_series_kind kind; size_t steps; double period; } gf_records_series;
typedef struct { const char *label; double weight; } gf_records_class_weight;
#define GF_RECORDS_MAX_SERIES 64
typedef enum { GF_RECORDS_DETECT, GF_RECORDS_CLASSIFICATION, GF_RECORDS_REGRESSION } gf_records_task;
typedef struct {
    gf_auto_config search;            /* threshold is for the class positive */
    gf_records_task task;             /* numbers with over 20 distinct values are regression */
    const char *target;               /* required */
    const char *weight;               /* optional column with a weight per record */
    /* Orders the records, so that folds are scored on later records. NULL uses
     * the only column with a complete date, "-" none. */
    const char *time;
    const char *entity;               /* tells several series apart */
    double gap;                       /* seconds, or units of a numeric time */
    const char *positive;             /* class of the threshold; NULL is the rarer one */
    const char *const *ignore; size_t ignore_count;
    const gf_records_rule *rules; size_t rule_count;
    /* Without these, lags of the target are found from the step of the times.
     * They need a time, and every candidate sees them. */
    const gf_records_series *series; size_t series_count;
    const gf_records_class_weight *class_weights; size_t class_weight_count; /* 1 for the others */
    int without_encoding_search;
    size_t text_dimensions;           /* features of hashing and TF-IDF (256) */
} gf_records_config;
#define GF_RECORDS_MAX_TRIALS 8
typedef struct { gf_records_encoding encoding; size_t width; double mean, standard_deviation; int failed; } gf_records_trial;
typedef struct {
    gf_schema_kind kind;
    size_t missing, distinct, tokens, max_tokens;
    const char *ignored;              /* why the column is not an input, or NULL */
    gf_records_encoding encoding;
    gf_records_trial trials[GF_RECORDS_MAX_TRIALS]; size_t trial_count; /* encodings compared */
} gf_records_column;
typedef struct {
    gf_auto_fit_report search;
    gf_records_column *columns;       /* one per field, supplied by the caller */
    size_t classes, inputs, features;
    size_t time_field;                /* SIZE_MAX without time order */
    size_t needed;                    /* bytes, after GF_BUFFER_TOO_SMALL */
    size_t error_row, error_field;    /* SIZE_MAX unless a cell is invalid */
} gf_records_report;
typedef struct {
    size_t field; gf_records_encoding encoding; size_t at, width;
    gf_schema_column schema; gf_pipeline_column column;
    gf_dictionary parts[3]; gf_tfidf tfidf; gf_ngrams ngrams; gf_tags tags; const double *zeros;
} gf_records_input;
/* Points into the memory given to gf_records_fit or gf_records_read. */
typedef struct {
    size_t field_count, target, time, entity; /* time and entity may be SIZE_MAX */
    const gf_label *names, *labels; size_t label_count;
    const gf_records_input *inputs; size_t input_count;
    /* Features from earlier records: their columns, each read as one number,
     * and how they are computed. history_rows is kept per entity. */
    const gf_records_input *sources; size_t source_count;
    const gf_series_feature *derived; size_t derived_count, history_rows;
    gf_schema_column time_schema;
    const size_t *groups; size_t group_count; /* inputs, then derived features */
    gf_auto_model model;
    size_t scratch_doubles, bytes;
} gf_records_model;
/* memory must be aligned for double and size_t; the model keeps the first
 * model->bytes of it. GF_BUFFER_TOO_SMALL comes before the search starts, with
 * the bytes to try next in report->needed (more than once, as the amount
 * depends on the columns found). The other results are those of gf_auto_fit. */
gf_status gf_records_fit(const gf_records *data, const gf_records_config *config, void *memory, size_t bytes,
                         gf_records_model *model, gf_records_report *report);
/* The latest values of every entity, for models with derived features. Records
 * may come in any order; those older than the rows kept are dropped. For
 * windows over a period twice the rows that training saw in one are kept; if
 * a period holds more, its feature is missing. memory is aligned as above. */
typedef struct { uint64_t *keys; double *times, *values; size_t *counts, *first; size_t entities, used, rows, sources; } gf_records_history;
gf_status gf_records_history_memory(const gf_records_model *model, size_t entities, size_t *bytes);
gf_status gf_records_history_init(gf_records_history *history, const gf_records_model *model, size_t entities, void *memory, size_t bytes);
gf_status gf_records_history_add(gf_records_history *history, const gf_records_model *model, const gf_text_span *cells, size_t count, double value);
typedef struct { double value, low, high; int has_interval; size_t class_index; gf_label label; } gf_records_prediction;
/* cells has one span per field in the order of model->names; the target may be
 * empty. history may be NULL, lags are then missing. scores has one entry per
 * class, or one for a value. text is scratch with gf_records_text_scratch
 * bytes. GF_INVALID_FORMAT: a cell does not have the kind of its column. */
size_t gf_records_text_scratch(const gf_text_span *cells, size_t count);
gf_status gf_records_predict(const gf_records_model *model, const gf_records_history *history, const gf_text_span *cells, size_t count,
                             double *scores, size_t score_count, gf_records_prediction *prediction,
                             double *scratch, size_t scratch_count, char *text, size_t text_count);
/* One more record for a model with a forest (config.search.forest), from a
 * stream: predicts it, then learns its target. Calls with a target that is
 * empty or a new class return GF_INVALID_FORMAT and change nothing. The
 * encoding of the columns stays as it was fitted. replaced may be NULL. */
gf_status gf_records_learn(gf_records_model *model, const gf_records_history *history, const gf_text_span *cells, size_t count, double weight,
                           double *scores, size_t score_count, gf_records_prediction *prediction, size_t *replaced,
                           double *scratch, size_t scratch_count, char *text, size_t text_count);
/* The input columns as numbers, NaN where missing: model.features doubles,
 * then those that a member of the model computes from them. scratch as for
 * gf_records_predict. */
gf_status gf_records_features(const gf_records_model *model, const gf_records_history *history, const gf_text_span *cells, size_t count,
                              double *features, size_t feature_count, double *scratch, size_t scratch_count, char *text, size_t text_count);
gf_status gf_auto_member_encode(const gf_auto_member *member, const double *features, size_t feature_count, double *output, size_t output_count);
/* The model as an ONNX file, with the names of columns, classes and target, and
 * the values of categories, see gf_onnx_names. The input holds the numbers of
 * the columns in the order of model->inputs, then lags ("sales lag 7") and the
 * mean of a window ("sales mean 7"); a column of categories holds the position
 * of its value, and NaN for an unknown one. Columns of other kinds need their
 * text, so models with them return GF_INVALID_FORMAT, as do the models that
 * gf_onnx_auto_write refuses. memory is for the names: 64 bytes per input and
 * 16 per category, and the names of lags. Without output only the bytes of the
 * file are counted, with GF_BUFFER_TOO_SMALL. */
gf_status gf_records_onnx_write(const gf_records_model *model, void *memory, size_t bytes, void *output, size_t capacity, size_t *written);
/* A model read with gf_onnx_read, as a model on raw records: names has one
 * entry per input and one for the target, which is the last, or is NULL for
 * the names of the file, x0, x1, ... and "target" where it has none.
 * background, when not NULL, has those fields and holds records like the
 * training data; explanations compare with their average, otherwise with 0.
 * The result does not borrow the arguments, except for the network weights,
 * trees and calibration of model. */
gf_status gf_records_import(const gf_onnx_model *model, const gf_label *names, const gf_records *background,
                            void *memory, size_t bytes, gf_records_model *result);
/* Contributions of the inputs and lags to a prediction, see gf_auto_explain. */
gf_status gf_records_explain_scratch(const gf_records_model *model, size_t *doubles);
gf_status gf_records_explain(const gf_records_model *model, const gf_records_history *history, const gf_text_span *cells, size_t count,
                             size_t label, gf_auto_explanation *result, double *contributions, size_t contribution_count,
                             double *scratch, size_t scratch_count, char *text, size_t text_count);
/* The record field of a group; derived is NULL for an input. */
gf_status gf_records_group(const gf_records_model *model, size_t group, size_t *field, const gf_series_feature **derived);
/* The column, or "sales lag 7", "sales change 1", "sales mean 7", "sales max 7d"
 * and, for a numeric time, "sales min 24t"; as snprintf. */
size_t gf_records_group_name(const gf_records_model *model, size_t group, char *output, size_t capacity);
/* Target of a record as a class index or value. */
gf_status gf_records_target(const gf_records_model *model, const gf_text_span *cells, size_t count, double *value);
/* How much accuracy, or RMSE, gets worse when the values of an input are
 * shuffled. result has input_count entries with positions in model->inputs;
 * indices has rows, drops input_count*repeats and predictions rows entries. */
gf_status gf_records_importance(const gf_records_model *model, const gf_records *data, size_t repeats, uint64_t seed,
                                gf_importance *result, double *drops, size_t *indices, gf_text_span *row,
                                double *scratch, size_t scratch_count, char *text, size_t text_count);
/* One file for the model and its preprocessing, described in docs/auto-model.md. */
gf_status gf_records_size(const gf_records_model *model, size_t *bytes);
gf_status gf_records_write(const gf_records_model *model, void *output, size_t capacity, size_t *written);
gf_status gf_records_open(const void *input, size_t length, size_t *memory_bytes);
gf_status gf_records_read(const void *input, size_t length, void *memory, size_t bytes, gf_records_model *model);
const char *gf_records_encoding_name(gf_records_encoding encoding);
const char *gf_schema_kind_name(gf_schema_kind kind);
#ifdef __cplusplus
}
#endif
#endif
