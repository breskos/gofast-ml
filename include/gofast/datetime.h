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
    GF_DATE_UNIX_SECONDS, GF_DATE_UNIX_MILLISECONDS
} gf_datetime_format;
typedef struct {
    int year, month, day, hour, minute, second, timezone_minutes;
    int has_date, has_time;
    double unix_seconds;
} gf_datetime;
/* Parse numeric calendar dates and/or 24-hour times. Date fields accept a
 * four-digit year; time accepts HH:MM[:SS[.fraction]], optionally followed
 * by Z or a numeric +/-HH:MM offset. A date may be followed by T or space and
 * a time. Dates without a zone use UTC; time-only values count from midnight.
 * ASCII surrounding whitespace is ignored. No locale or allocation required.
 * Unix seconds or whole milliseconds are accepted from 2000-01-01 inclusive
 * to 2100-01-01 exclusive, as in gopher-learn. Does not implement Go's full list of date layouts or date auto-detection. */
gf_status gf_datetime_parse(const char *text, size_t length, gf_datetime_format format, gf_datetime *result);
/* Select the first supported format accepted by every nonempty value. Day-
 * first precedes month-first when both fit. All values must agree on whether
 * they contain a date and a time. origin receives the earliest timestamp for
 * dated values (zero for time-only values). Only ASCII-empty fields are
 * ignored; all-empty input fails. This detects the supported subset only. */
gf_status gf_datetime_detect(const char *const *values, const size_t *lengths, size_t count,
                              gf_datetime_format *format, int *has_date, int *has_time, double *origin);
/* Convert UTC epoch seconds, or seconds since midnight when has_date=0,
 * into calendar fields. Intended for numeric imputation values. */
gf_status gf_datetime_from_seconds(double seconds, int has_date, int has_time, gf_datetime *result);
/* Produce gopher-learn's 9 calendar features and/or 3 clock features, in that
 * order. origin is seconds since epoch. Calendar parts use the local date and
 * time in the input's stated offset, while elapsed days use absolute time.
 * Required output count is 9*include_date + 3*include_time. */
gf_status gf_datetime_features(const gf_datetime *value, double origin, int include_date, int include_time,
                                double *output, size_t output_count);
/* Parse a duration as seconds. Supported forms include h:mm[:ss.fraction],
 * ISO 8601 P...T..., Go-style unit strings such as 1h30m and English/German
 * unit words such as 2 days 3 hours or 1,5 Stunden. No locale is used. Years
 * and months in ISO durations mean 365 and 30 days respectively. */
gf_status gf_duration_parse(const char *text, size_t length, double *seconds);
#ifdef __cplusplus
}
#endif
#endif
