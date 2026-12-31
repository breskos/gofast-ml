/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_ENCODER_H
#define GOFAST_ENCODER_H
#include "gofast/gofast.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    size_t dimensions, value_count;
    const size_t *offsets;
    const double *values;
} gf_float_categories;
/* Row-major data. offsets has dimensions+1 entries; values_capacity of
 * rows*dimensions is sufficient. Each sorted category block has at most
 * max_categories entries. All storage must be distinct and remain alive for
 * the model's lifetime and must not be modified after a successful fit. On
 * error the descriptor is unchanged, but storage may be overwritten. */
gf_status gf_float_categories_fit(gf_float_categories *model, const double *data,
                                  size_t rows, size_t dimensions, size_t max_categories,
                                  size_t *offsets, size_t offset_capacity,
                                  double *values, size_t values_capacity);
/* Unknown categories encode to zeros. output must have model->value_count
 * entries and must not overlap input or model storage. */
gf_status gf_float_categories_encode(const gf_float_categories *model,
                                     const double *input, size_t input_count,
                                     double *output, size_t output_count);
typedef struct { size_t inputs, outputs; const unsigned char *keep; } gf_float_reducer;
/* Remove constant columns and columns whose absolute Spearman correlation
 * with an earlier retained column is >= threshold. Ranks use average ties.
 * Data is finite and row-major; keep has dimensions bytes, rank_scratch has
 * rows*dimensions doubles, order_scratch has rows indices. All storage must
 * be distinct; keep and scratch may change on failure. */
gf_status gf_float_reducer_fit(gf_float_reducer *model, const double *data, size_t rows,
                                size_t dimensions, double threshold, unsigned char *keep,
                                size_t keep_capacity, double *rank_scratch, size_t rank_count,
                                size_t *order_scratch, size_t order_count);
gf_status gf_float_reducer_encode(const gf_float_reducer *model, const double *input,
                                   size_t input_count, double *output, size_t output_count);
/* gopher-learn-compatible signed FNV-1a hashing for ASCII text. Non-ASCII
 * input is rejected; Unicode case-folding/tokenization is not implemented.
 * Output is zeroed first and must not overlap input. */
gf_status gf_hashing_encode_ascii(const char *text, size_t length,
                                  double *output, size_t dimensions);
/* Unicode 17 UTF-8 tokenization and simple lowercase mappings, matching the
 * Go unicode package used to generate the tables. Invalid UTF-8 is treated as
 * a separator. Normalization joins lowercase letter/digit tokens with spaces;
 * output is a byte span without a NUL terminator and cannot overlap input.
 * The Unicode data is compiled into a separate object so static builds that
 * do not use these functions need not include it. */
gf_status gf_normalize_utf8(const char *text, size_t length, char *output,
                             size_t capacity, size_t *written);
gf_status gf_hashing_encode_utf8(const char *text, size_t length,
                                  double *output, size_t dimensions);
/* Recognize an empty/Unicode-whitespace-only value, or NA, N/A, NaN, null,
 * none or ? with ASCII case-insensitive comparison and Unicode trimming. */
gf_status gf_text_is_missing_utf8(const char *text, size_t length, int *missing);
/* Parse the Go model's English/German boolean words, using Unicode trimming
 * and ASCII case-insensitive comparison. Output changes only on success. */
gf_status gf_text_parse_boolean_utf8(const char *text, size_t length, int *value);
typedef struct { const char *data; size_t length; } gf_text_span;
typedef struct {
    size_t offset, length, document_frequency, last_document;
    double idf;
} gf_tfidf_term;
typedef struct {
    const gf_tfidf_term *terms;
    const char *text;
    size_t count, text_length;
} gf_tfidf;
/* ASCII-only TF-IDF fitting. Terms and bytes are caller-owned, distinct and
 * remain unchanged while the model is used. Term capacity and text capacity
 * must accommodate every distinct token before the most frequent max_terms
 * are selected. On error the descriptor is unchanged; buffers may change. */
gf_status gf_tfidf_fit_ascii(gf_tfidf *model, const gf_text_span *documents,
                             size_t document_count, size_t max_terms,
                             gf_tfidf_term *terms, size_t term_capacity,
                             char *text, size_t text_capacity);
/* Encodes frequencies weighted by the fitted IDF, normalized to unit length.
 * Output has model->count doubles. Non-ASCII text is rejected. */
gf_status gf_tfidf_encode_ascii(const gf_tfidf *model, const char *text, size_t length,
                                double *output, size_t output_count);
/* Unicode counterparts require scratch large enough for each normalized text;
 * Unicode lowercase may expand the number of UTF-8 bytes. */
gf_status gf_tfidf_fit_utf8(gf_tfidf *model, const gf_text_span *documents,
                            size_t document_count, size_t max_terms,
                            gf_tfidf_term *terms, size_t term_capacity,
                            char *text, size_t text_capacity, char *scratch, size_t scratch_capacity);
gf_status gf_tfidf_encode_utf8(const gf_tfidf *model, const char *text, size_t length,
                               double *output, size_t output_count, char *scratch, size_t scratch_capacity);
typedef enum { GF_DICTIONARY_WHOLE, GF_DICTIONARY_TOKENS } gf_dictionary_mode;
typedef struct { gf_text_span value; size_t frequency; } gf_text_frequency;
/* Keep at most max_entries distinct raw byte strings, ranked by frequency and
 * then lexicographically by bytes. If there are more distinct strings than
 * the limit, excluded values become empty spans, matching the reference's
 * structured-part selection. Otherwise all original spans are preserved.
 * scratch needs at least count entries; output needs count spans. Data remains
 * borrowed and all arrays must be distinct. Uses O(count log count)
 * comparisons and no allocation. */
gf_status gf_text_select_frequent(const gf_text_span *documents, size_t count, size_t max_entries,
                                   gf_text_span *output, size_t output_count,
                                   gf_text_frequency *scratch, size_t scratch_count);
typedef struct { size_t offset, length; } gf_dictionary_entry;
typedef struct {
    gf_dictionary_mode mode;
    const gf_dictionary_entry *entries;
    const char *text;
    size_t count, text_length;
} gf_dictionary;
/* ASCII normalization matches gopher-learn for ASCII input: lower-case
 * alphanumeric tokens separated by one space. Entries retain encounter
 * order. All buffers are distinct and remain alive and unchanged after fit.
 * Temporary normalization needs enough unused text buffer space for the
 * longest normalized document/token, including duplicate entries. */
gf_status gf_dictionary_fit_ascii(gf_dictionary *model, gf_dictionary_mode mode,
                                  const gf_text_span *documents, size_t document_count,
                                  gf_dictionary_entry *entries, size_t entry_capacity,
                                  char *text, size_t text_capacity);
/* Whole mode returns one-hot; token mode returns multi-hot. Unknown values
 * encode to zeros. scratch needs at least input length bytes; input, output,
 * scratch and model storage must be distinct. */
gf_status gf_dictionary_encode_ascii(const gf_dictionary *model, const char *text,
                                     size_t length, double *output, size_t output_count,
                                     char *scratch, size_t scratch_capacity);
gf_status gf_dictionary_fit_utf8(gf_dictionary *model, gf_dictionary_mode mode,
                                 const gf_text_span *documents, size_t document_count,
                                 gf_dictionary_entry *entries, size_t entry_capacity,
                                 char *text, size_t text_capacity, char *scratch, size_t scratch_capacity);
gf_status gf_dictionary_encode_utf8(const gf_dictionary *model, const char *text, size_t length,
                                    double *output, size_t output_count, char *scratch, size_t scratch_capacity);
/* A tag keeps its internal words together, unlike a token dictionary. The
 * separator is selected from ';', '|' and ',' by document frequency, with
 * that order as tie-breaker. Empty normalized tags are ignored. */
typedef struct { char separator; gf_dictionary dictionary; } gf_tags;
gf_status gf_tags_fit_utf8(gf_tags *model, const gf_text_span *documents, size_t document_count,
                            gf_dictionary_entry *entries, size_t entry_capacity,
                            char *text, size_t text_capacity, char *scratch, size_t scratch_capacity);
gf_status gf_tags_encode_utf8(const gf_tags *model, const char *text, size_t length,
                               double *output, size_t output_count, char *scratch, size_t scratch_capacity);
typedef enum {
    GF_TEXT_DICTIONARY, GF_TEXT_SPLIT_DICTIONARY, GF_TEXT_NGRAMS,
    GF_TEXT_HASHING, GF_TEXT_TFIDF, GF_TEXT_TAGS
} gf_text_encoder_type;
typedef struct {
    size_t dictionary_max_entries, dictionary_max_tokens;
    size_t split_dictionary_max_entries, ngram_max_length;
    gf_text_encoder_type default_type;
} gf_text_scan_config;
typedef struct {
    gf_dictionary_entry *entries; size_t entry_capacity;
    char *text; size_t text_capacity;
    char *scratch; size_t scratch_capacity;
    char *combination; size_t combination_capacity;
} gf_text_scan_storage;
/* Heuristics corresponding to the Go encoder's default configuration.
 * Storage is caller-owned and distinct; entries and text must fit all unique
 * normalized strings, tokens and tag combinations. The result changes only
 * on success; scratch and storage can be overwritten on errors. */
gf_status gf_text_scan_config_default(gf_text_scan_config *config);
gf_status gf_tags_look_like_utf8(const gf_text_span *documents, size_t count,
                                  gf_text_scan_storage *storage, int *result);
gf_status gf_text_choose_utf8(const gf_text_span *documents, size_t count,
                               const gf_text_scan_config *config, gf_text_scan_storage *storage,
                               gf_text_encoder_type *result);
typedef struct {
    const gf_tfidf_term *grams;
    const char *text;
    size_t count, text_length, gram_size;
} gf_ngrams;
/* ASCII character n-grams over normalized text. max_grams=0 is unlimited;
 * crop_ratio is applied only when the vocabulary exceeds max_grams. Term and
 * byte storage must hold all distinct grams before cropping. scratch must be
 * large enough for each normalized document. All buffers must be distinct. */
gf_status gf_ngrams_fit_ascii(gf_ngrams *model, const gf_text_span *documents,
                               size_t document_count, size_t gram_size, size_t max_grams,
                               double crop_ratio, gf_tfidf_term *grams, size_t gram_capacity,
                               char *text, size_t text_capacity, char *scratch, size_t scratch_capacity);
gf_status gf_ngrams_encode_ascii(const gf_ngrams *model, const char *text, size_t length,
                                  double *output, size_t output_count,
                                  char *scratch, size_t scratch_capacity);
/* gram_size counts Unicode code points, not bytes. */
gf_status gf_ngrams_fit_utf8(gf_ngrams *model, const gf_text_span *documents, size_t document_count,
                              size_t gram_size, size_t max_grams, double crop_ratio,
                              gf_tfidf_term *grams, size_t gram_capacity, char *text, size_t text_capacity,
                              char *scratch, size_t scratch_capacity);
gf_status gf_ngrams_encode_utf8(const gf_ngrams *model, const char *text, size_t length,
                                 double *output, size_t output_count, char *scratch, size_t scratch_capacity);
#ifdef __cplusplus
}
#endif
#endif
