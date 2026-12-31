/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_FORMATTED_H
#define GOFAST_FORMATTED_H
#include "gofast/gofast.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef enum {
    GF_UNIT_NONE, GF_UNIT_MASS, GF_UNIT_LENGTH, GF_UNIT_VOLUME, GF_UNIT_DATA,
    GF_UNIT_POWER, GF_UNIT_ENERGY, GF_UNIT_VOLTAGE, GF_UNIT_CURRENT,
    GF_UNIT_FREQUENCY, GF_UNIT_SPEED
} gf_unit_family;
typedef struct {
    char decimal; /* '.' or ',' */
    const char *unit; size_t unit_length; /* optional suffix or currency */
    gf_unit_family family; /* when nonzero, unit is required and converted to base units */
} gf_number_format;
/* Parse a formatted decimal with optional grouping and unit. Group separators
 * are the non-decimal punctuation, spaces, NBSP, narrow NBSP or apostrophes;
 * grouped digits must use groups of three. Parentheses and Unicode minus are
 * supported. Currency prefixes and exact unit suffixes are recognized;
 * family units are converted to the reference's base units. This is a bounded
 * subset of gopher-learn's number detection and does not parse exponents.
 * unit is a UTF-8 byte span, compared ASCII-case-insensitively. */
gf_status gf_parse_formatted_number(const char *text, size_t length,
                                     const gf_number_format *format, double *value);
/* Infer decimal convention and a known unit (or common unit family) across
 * nonempty values. Ambiguous punctuation follows gopher-learn's heuristic.
 * The result's unit, when present, borrows a span from one input value; all
 * input strings must remain alive while the format is in use. All-empty or
 * unsupported input returns GF_INVALID_FORMAT. */
gf_status gf_detect_number_format(const char *const *values, const size_t *lengths, size_t count,
                                   gf_number_format *format);
#ifdef __cplusplus
}
#endif
#endif
