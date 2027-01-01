/* SPDX-License-Identifier: Apache-2.0 */
/* Declarations only, to compile for a target without a C library at hand. */
#ifndef GOFAST_EMBEDDED_MATH_H
#define GOFAST_EMBEDDED_MATH_H
#define INFINITY __builtin_inff()
#define NAN __builtin_nanf("")
#define isnan(x) __builtin_isnan(x)
#define isinf(x) __builtin_isinf(x)
#define isfinite(x) __builtin_isfinite(x)
#define signbit(x) __builtin_signbit(x)
double sqrt(double), exp(double), log(double), pow(double, double), sin(double), cos(double), tanh(double), tan(double), acos(double), asin(double), atan2(double, double);
double fabs(double), floor(double), ceil(double), fmax(double, double), fmin(double, double), fmod(double, double), round(double), log2(double), log10(double), log1p(double), expm1(double), ldexp(double, int), frexp(double, int *), nextafter(double, double), trunc(double), copysign(double, double);
float sqrtf(float), expf(float), tanhf(float), fabsf(float), floorf(float), nextafterf(float, float), fmaxf(float, float), logf(float);
#endif
