/* SPDX-License-Identifier: Apache-2.0 */
/* Parts of files that hold texts and encoders. */
#include "records_internal.h"
#include <string.h>
#define LIMIT ((size_t)1 << 28)
void gf_archive_text(gf_archive *a, const char **data, size_t *length) {
    const unsigned char *bytes = (const unsigned char *)*data; gf_archive_size(a, length, LIMIT); gf_archive_bytes(a, &bytes, *length); *data = (const char *)bytes;
}
void gf_archive_labels(gf_archive *a, const gf_label **values, size_t count) {
    gf_label *v = (gf_label *)(uintptr_t)*values; size_t i;
    if (a->reading) { *values = NULL; if (!gf_archive_fits(a, count, 8)) return; v = gf_archive_take(a, count, sizeof *v); *values = v; }
    for (i = 0; i < count && a->status == GF_OK; ++i) { gf_label l = {NULL, 0}; if (!a->reading) l = v[i]; gf_archive_text(a, &l.data, &l.length); if (a->reading && v) v[i] = l; }
}
void gf_archive_dictionary(gf_archive *a, gf_dictionary *d) {
    int tokens = d->mode == GF_DICTIONARY_TOKENS; size_t i; gf_dictionary_entry *e = (gf_dictionary_entry *)(uintptr_t)d->entries;
    gf_archive_int(a, &tokens, 1); d->mode = tokens ? GF_DICTIONARY_TOKENS : GF_DICTIONARY_WHOLE; gf_archive_size(a, &d->count, LIMIT); gf_archive_text(a, &d->text, &d->text_length);
    if (a->reading) { if (!gf_archive_fits(a, d->count, 16)) return; e = d->count ? gf_archive_take(a, d->count, sizeof *e) : NULL; d->entries = e; }
    for (i = 0; i < d->count && a->status == GF_OK; ++i) { gf_dictionary_entry v = {0, 0}; if (!a->reading) v = e[i]; gf_archive_size(a, &v.offset, d->text_length); gf_archive_size(a, &v.length, d->text_length-v.offset); if (a->reading && e) e[i] = v; }
}
void gf_archive_terms(gf_archive *a, const gf_tfidf_term **values, size_t *count, const char **data, size_t *length) {
    gf_tfidf_term *t = (gf_tfidf_term *)(uintptr_t)*values; size_t i; gf_archive_size(a, count, LIMIT); gf_archive_text(a, data, length);
    if (a->reading) { *values = NULL; if (!gf_archive_fits(a, *count, 32)) return; t = gf_archive_take(a, *count, sizeof *t); *values = t; }
    for (i = 0; i < *count && a->status == GF_OK; ++i) { gf_tfidf_term v; memset(&v, 0, sizeof v); if (!a->reading) v = t[i]; gf_archive_size(a, &v.offset, *length); gf_archive_size(a, &v.length, *length-v.offset); gf_archive_size(a, &v.document_frequency, SIZE_MAX); gf_archive_double(a, &v.idf); if (a->reading && t) t[i] = v; }
}
void gf_archive_datetime(gf_archive *a, gf_pipeline_datetime *d) { int format = (int)d->format; gf_archive_int(a, &format, GF_DATE_UNIX_MILLISECONDS); d->format = (gf_datetime_format)format; gf_archive_int(a, &d->include_date, 1); gf_archive_int(a, &d->include_time, 1); gf_archive_double(a, &d->origin); }
