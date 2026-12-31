/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_RECORDS_INTERNAL_H
#define GOFAST_RECORDS_INTERNAL_H
#include "auto_internal.h"
#include "gofast/records.h"
#include "gofast/random.h"
gf_status gf_records_bind(gf_records_input *input);
gf_status gf_records_time(const gf_schema_column *schema, gf_text_span cell, double *time);
#endif
