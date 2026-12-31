/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_ORDINAL_H
#define GOFAST_ORDINAL_H
#include "gofast/encoder.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct { const gf_text_span *levels; size_t count; } gf_ordinal;
/* Return the zero-based index of a normalized UTF-8 ordinal level. The
 * supplied levels must already use gf_normalize_utf8 normalization and stay
 * alive. scratch must accommodate the normalized input; buffers are distinct. */
gf_status gf_ordinal_encode(const gf_ordinal *ordinal, const char *text, size_t length,
                              char *scratch, size_t scratch_capacity, size_t *index);
/* Find the first built-in English/German scale containing every nonmissing
 * value and at least two distinct levels. Detected levels have static lifetime.
 * If skip_missing is nonzero, recognized missing tokens are ignored. */
gf_status gf_ordinal_detect(const gf_text_span *values, size_t count, int skip_missing,
                              char *scratch, size_t scratch_capacity, gf_ordinal *ordinal);
#ifdef __cplusplus
}
#endif
#endif
