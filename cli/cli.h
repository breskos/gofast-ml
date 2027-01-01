/* SPDX-License-Identifier: Apache-2.0 */
/* Shared parts of the gofast command. Unlike the library, it allocates. */
#ifndef GOFAST_CLI_H
#define GOFAST_CLI_H
#include "gofast/doctor.h"
#include "gofast/evaluation.h"
#include "gofast/parse.h"
#include "gofast/records.h"
#include "gofast/text.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define VERSION "0.4.0"
/* data.c */
void *need(size_t count, size_t size);            /* zeroed memory, or exit */
int fail(const char *format, ...);                /* message on stderr, returns 2 */
double seconds(void);
char *read_all(const char *path, size_t *size);   /* "-" is standard input; NULL after a message */
int write_all(const char *path, const void *data, size_t size); /* through a temporary file */
typedef struct { gf_text_span *cells, *names; size_t rows, fields, *lines; char *text; } csv_table;
int read_csv(const char *path, char comma, csv_table *table);
void free_table(csv_table *table);
gf_text_span span(const char *text);
int same_span(gf_text_span a, gf_text_span b);
size_t column(const csv_table *table, const char *name); /* SIZE_MAX if missing */
typedef struct { gf_records_model model; void *memory; size_t file_bytes; } model_file;
int read_model(const char *path, model_file *file);
int write_model(const char *path, const gf_records_model *model, size_t *bytes);
/* The cells of a table in the order of the model's fields. */
int align_table(const csv_table *table, const gf_records_model *model, int target, gf_text_span **cells);
/* Records from JSON: an object, an array of them or {"records": [...]}. */
typedef struct { gf_text_span *cells; size_t rows; int batch; char *text; char error[160]; } json_records;
int parse_records(const char *text, size_t size, const gf_records_model *model, json_records *out);
/* The raw value of a key of an object, as text. */
int json_value(const char *text, size_t size, const char *key, char *out, size_t capacity);
/* Predictions for records in their order; with lags, records are taken in time
 * order, and known targets, or else predictions, become the past of later ones. */
typedef struct { gf_records_prediction *p; double *scores, *truth; size_t rows, outputs; } prediction_set;
int predict_all(const gf_records_model *model, const gf_text_span *cells, size_t rows, const gf_text_span *past, size_t past_rows, int truth, prediction_set *out);
void free_predictions(prediction_set *set);
double *scratch_for(const gf_records_model *model, size_t *count);
typedef struct { const char *name; char kind; void *to; const char *help; } option; /* s text, d number, z count, b switch, l list */
typedef struct { const char *items[64]; size_t count; } list;
/* Fills options and positional arguments; negative after help or an error. */
int parse_args(int argc, char **argv, const option *options, size_t option_count, const char *usage, const char **positional, int wanted);
/* text and html */
typedef struct { char *text; size_t length, capacity; } buffer;
void put(buffer *b, const char *format, ...);
void put_json(buffer *b, const char *text, size_t length); /* quoted */
void put_html(buffer *b, const char *text, size_t length);
void page_begin(buffer *b, const char *title, const char *subtitle);
void page_end(buffer *b);
void chart_bars(buffer *b, const char *title, const char *const *names, const double *values, const double *errors, size_t count, size_t marked);
typedef struct { const char *name; const double *values; } line;
void chart_lines(buffer *b, const char *title, const char *x_name, const double *x, const line *lines, size_t line_count, size_t count, const double *marks, size_t mark_count);
void chart_losses(buffer *b, const char *title, const double *training, const double *validation, size_t count);
void page_text(buffer *b, const char *title, const char *text, size_t length);
void chart_points(buffer *b, const char *title, const double *x, const double *y, size_t count);
/* settings.c: 2 after a message */
int set_setting(gf_auto_settings *settings, const char *key, const char *value);
int learner_named(const char *name, gf_auto_learner *learner);
int parse_candidates(const char *text, gf_auto_settings *out, size_t *count);
int parse_class_weights(const list *items, gf_records_class_weight *out, size_t *count);
int parse_monotone(const list *items, gf_records_rule *rules, size_t *count, size_t capacity);
int parse_series(const list *items, const char *name, gf_series_kind kind, gf_records_series *out, size_t *count);
/* quality.c */
typedef struct { size_t rows, classes; uint64_t *cells; gf_class_summary summary; gf_score_metrics scores; double macro_auc; gf_regression_metrics values; double inside; int has_interval; } quality;
int measure(const gf_records_model *model, const prediction_set *set, quality *q);
void print_classes(const gf_records_model *model, const quality *q, const prediction_set *set); /* every metric of every class */
void print_quality(FILE *out, const gf_records_model *model, const quality *q, const char *indent);
void page_quality(buffer *b, const gf_records_model *model, const quality *q, const prediction_set *set);
void free_quality(quality *q);
/* commands */
int command_auto(int argc, char **argv, int train);
int command_serve(int argc, char **argv);
int command_stream(int argc, char **argv);
int command_datasets(int argc, char **argv);
int command_try(int argc, char **argv);
int fit_records(const gf_records *data, const gf_records_config *config, void **memory, gf_records_model *model, gf_records_report *report);
#endif
