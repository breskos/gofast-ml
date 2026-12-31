/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_STRUCTURED_H
#define GOFAST_STRUCTURED_H
#include "gofast/encoder.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct { gf_text_span domain, tld; int freemail; } gf_email_parts;
/* Split an email into its domain, top-level domain and known-free-provider
 * flag. Returned spans borrow the input, preserving its spelling. Domain
 * matching is ASCII case-insensitive; non-ASCII domains are not yet supported. */
gf_status gf_email_parse(const char *text, size_t length, gf_email_parts *parts);
typedef struct { gf_text_span host, tld, first_path; size_t path_depth; int https; } gf_url_parts;
/* Parse HTTP(S) or www. URLs with ASCII domain names, numeric IP hosts or
 * localhost. Host and suffix borrow the input; the first percent-decoded path
 * segment is written to path_storage. path_storage=NULL, capacity=0 checks
 * the URL and reports sizes with first_path.data=NULL. Userinfo is
 * ignored; query and fragment are excluded. This is a bounded subset of common
 * URL parser. */
gf_status gf_url_parse(const char *text, size_t length, char *path_storage,
                        size_t path_capacity, gf_url_parts *parts);
typedef struct { char country[4], prefix[4]; size_t country_length, prefix_length; } gf_phone_parts;
/* Parse an international phone number, or a national one if allow_plain is
 * nonzero. Characters other than digits, initial + and common separators are
 * rejected. country and prefix are digit spans stored in the result. */
gf_status gf_phone_parse(const char *text, size_t length, int allow_plain, gf_phone_parts *parts);
typedef struct { char code[11]; size_t code_length; } gf_postal_parts;
/* Parse a supported country-prefixed code, or a plain alphanumeric code when
 * allow_plain is nonzero. code is uppercase and region/area are its first one
 * and two bytes respectively. */
gf_status gf_postal_parse(const char *text, size_t length, int allow_plain, gf_postal_parts *parts);
typedef enum {
    GF_PART_IP_NETWORK, GF_PART_EMAIL_DOMAIN, GF_PART_EMAIL_TLD,
    GF_PART_URL_HOST, GF_PART_URL_TLD, GF_PART_URL_PATH,
    GF_PART_PHONE_COUNTRY, GF_PART_PHONE_PREFIX,
    GF_PART_POSTAL_CODE, GF_PART_POSTAL_REGION, GF_PART_POSTAL_AREA
} gf_structured_part;
/* Extract one text part into caller storage. Missing input returns an empty
 * part. output=NULL, capacity=0 queries its size. Buffers cannot overlap;
 * output may be partially written on error. */
gf_status gf_structured_extract(gf_structured_part part, const char *text, size_t length,
                                 char *output, size_t capacity, size_t *written);
/* Extract selected values into document spans and a byte arena, suitable for
 * gf_dictionary_fit_utf8. indices=NULL means the first selected_count rows.
 * Spans borrow the arena; values, documents and arena must not overlap. */
gf_status gf_structured_documents(gf_structured_part part, const gf_text_span *values, size_t values_count,
                                   const size_t *indices, size_t selected_count,
                                   gf_text_span *documents, size_t document_capacity,
                                   char *arena, size_t arena_capacity, size_t *bytes_written);
typedef struct {
    gf_text_span *documents, *selected; size_t document_capacity;
    char *arena; size_t arena_capacity;
    gf_text_frequency *frequencies; size_t frequency_capacity;
    gf_dictionary_entry *entries; size_t entry_capacity;
    char *dictionary_text; size_t dictionary_text_capacity;
    char *normalization; size_t normalization_capacity;
} gf_structured_dictionary_storage;
/* Extract a structured text part, select frequent raw values and fit a whole
 * value UTF-8 dictionary. max_entries must be positive. The resulting model
 * borrows entries and dictionary_text; all storage arrays must be distinct.
 * Workspaces may change on failure; model changes only on success. */
gf_status gf_structured_dictionary_fit(gf_dictionary *model, gf_structured_part part,
                                        const gf_text_span *values, size_t values_count,
                                        const size_t *indices, size_t selected_count, size_t max_entries,
                                        gf_structured_dictionary_storage *storage);
#ifdef __cplusplus
}
#endif
#endif
