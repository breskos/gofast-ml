/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_CSV_H
#define GOFAST_CSV_H
#include "gofast/gofast.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct { size_t offset, length; } gf_csv_field;
/* Decode the next CSV record from immutable memory into caller-owned scratch.
 * Offsets in fields point into scratch; decoded fields are not NUL-terminated.
 * Quotes, escaped quotes, CRLF and embedded newlines are supported; blank
 * lines are skipped. Delimiter is a single byte distinct from quote and CR/LF.
 * All storage must be distinct. On GF_END there are no more records. On error,
 * input position and field_count are unchanged, scratch/fields may be modified. */
gf_status gf_csv_next(const void *input, size_t size, size_t *position, char delimiter,
                      char *scratch, size_t scratch_capacity, gf_csv_field *fields,
                      size_t field_capacity, size_t *field_count);
#ifdef __cplusplus
}
#endif
#endif
