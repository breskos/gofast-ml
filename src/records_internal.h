/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_RECORDS_INTERNAL_H
#define GOFAST_RECORDS_INTERNAL_H
#include "auto_internal.h"
#include "gofast/records.h"
#include "gofast/random.h"
void gf_archive_text(gf_archive *a, const char **data, size_t *length);
void gf_archive_labels(gf_archive *a, const gf_label **values, size_t count);
void gf_archive_dictionary(gf_archive *a, gf_dictionary *dictionary);
void gf_archive_terms(gf_archive *a, const gf_tfidf_term **values, size_t *count, const char **data, size_t *length);
void gf_archive_datetime(gf_archive *a, gf_pipeline_datetime *datetime);
gf_status gf_records_bind(gf_records_input *input);
gf_status gf_records_time(const gf_schema_column *schema, gf_text_span cell, double *time);
#endif
