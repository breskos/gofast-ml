/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_RANDOM_H
#define GOFAST_RANDOM_H
#include "gofast/gofast.h"
#ifdef __cplusplus
extern "C" {
#endif
/* PCG-DXSM with 128 bits of state. For equal seeds every function returns the
 * same sequence as the generator gopher-learn uses, on all platforms, so
 * seeded training can be reproduced in both. Not for cryptography. The state
 * is caller-owned; use one per thread. */
typedef struct { uint64_t hi, lo; } gf_random;
void gf_random_seed(gf_random *random, uint64_t seed1, uint64_t seed2);
/* The stream most algorithms derive from a single seed. */
void gf_random_init(gf_random *random, uint64_t seed);
uint64_t gf_random_next(gf_random *random);
/* Skip count values, as if gf_random_next had been called count times, in
 * O(log count). */
void gf_random_advance(gf_random *random, uint64_t count);
/* Uniform in [0, bound) without bias; bound 0 returns 0. */
uint64_t gf_random_below(gf_random *random, uint64_t bound);
/* Uniform in [0, 1) with 53 random bits. */
double gf_random_uniform(gf_random *random);
/* Standard normal distribution. */
double gf_random_normal(gf_random *random);
/* Fisher-Yates shuffle, and the permutation of 0..count-1 it gives. */
void gf_random_shuffle(gf_random *random, size_t *values, size_t count);
void gf_random_permutation(gf_random *random, size_t *values, size_t count);
#ifdef __cplusplus
}
#endif
#endif
