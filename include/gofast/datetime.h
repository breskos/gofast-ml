/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_DATETIME_H
#define GOFAST_DATETIME_H
#include "gofast/gofast.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef enum {
    GF_DATE_YMD_DASH, GF_DATE_YMD_SLASH, GF_DATE_DMY_DOT,
    GF_DATE_DMY_SLASH, GF_DATE_MDY_SLASH, GF_TIME_HMS,
    GF_DATE_UNIX_SECONDS, GF_DATE_UNIX_MILLISECONDS,
    GF_DATE_YM_DASH,                  /* 2026-03, the first of the month */
    GF_DATE_DMY_DOT_SHORT, GF_DATE_DMY_SLASH_SHORT, GF_DATE_MDY_SLASH_SHORT, /* years 69 to 68 are 1969 to 2068 */
    GF_DATE_DMY_NAME,                 /* 14 March 2026, 14-Mar-2026, Sat, 14 Mar 2026 09:30:00 GMT */
    GF_DATE_MDY_NAME                  /* March 14, 2026 */
} gf_datetime_format;
typedef struct {
    int year, month, day, hour, minute, second, timezone_minutes;
    int has_date, has_time;
    double unix_seconds;
} gf_datetime;
/* Parse numeric calendar dates and/or 24-hour times. Date fields accept a
 * four-digit year unless the format says otherwise, and English month names
 * in full or with three letters; time accepts H:MM[:SS[.fraction]], optionally
 * followed by AM or PM, or by Z, GMT, UTC or a numeric offset +HH:MM or
 * +HHMM. A date may be followed by T or space and
 * a time. Dates without a zone use UTC; time-only values count from midnight.
 * ASCII surrounding whitespace is ignored. No locale or allocation required.
 * Unix seconds or whole milliseconds are accepted from 2000-01-01 inclusive
 * to 2100-01-01 exclusive. */
gf_status gf_datetime_parse(const char *text, size_t length, gf_datetime_format format, gf_datetime *result);
/* Select the first supported format accepted by every nonempty value. Day-
 * first precedes month-first when both fit. All values must agree on whether
 * they contain a date and a time. origin receives the earliest timestamp for
 * dated values (zero for time-only values). Only ASCII-empty fields are
 * ignored; all-empty input fails. */
gf_status gf_datetime_detect(const char *const *values, const size_t *lengths, size_t count,
                              gf_datetime_format *format, int *has_date, int *has_time, double *origin);
/* Convert UTC epoch seconds, or seconds since midnight when has_date=0,
 * into calendar fields. Intended for numeric imputation values. */
gf_status gf_datetime_from_seconds(double seconds, int has_date, int has_time, gf_datetime *result);
/* Produce the 9 calendar features and/or 3 clock features, in that
 * order. origin is seconds since epoch. Calendar parts use the local date and
 * time in the input's stated offset, while elapsed days use absolute time.
 * Required output count is 9*include_date + 3*include_time. */
gf_status gf_datetime_features(const gf_datetime *value, double origin, int include_date, int include_time,
                                double *output, size_t output_count);
/* Parse a duration as seconds. Supported forms include h:mm[:ss.fraction],
 * ISO 8601 P...T..., unit strings such as 1h30m and English/German
 * unit words such as 2 days 3 hours or 1,5 Stunden. No locale is used. Years
 * and months in ISO durations mean 365 and 30 days respectively. */
gf_status gf_duration_parse(const char *text, size_t length, double *seconds);
#ifdef __cplusplus
}
#endif
#endif
