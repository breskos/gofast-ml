/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/random.h"
#include "random_tables.h"
#include <math.h>

/* The full 128-bit product of two 64-bit values. */
static uint64_t multiply(uint64_t a, uint64_t b, uint64_t *low) {
    uint64_t a0 = a & UINT32_MAX, a1 = a >> 32, b0 = b & UINT32_MAX, b1 = b >> 32;
    uint64_t t = a0*b0, w1 = a1*b0 + (t >> 32), w2 = (w1 & UINT32_MAX) + a0*b1;
    *low = a*b;
    return a1*b1 + (w1 >> 32) + (w2 >> 32);
}
void gf_random_seed(gf_random *random, uint64_t seed1, uint64_t seed2) {
    random->hi = seed1; random->lo = seed2;
}
void gf_random_init(gf_random *random, uint64_t seed) {
    gf_random_seed(random, seed, seed ^ UINT64_C(0x9e3779b97f4a7c15));
}
/* a = a*b + c with 128-bit values. */
static void combine(gf_random *a, const gf_random *b, const gf_random *c) {
    uint64_t lo, hi = multiply(a->lo, b->lo, &lo);
    hi += a->hi*b->lo + a->lo*b->hi;
    a->lo = lo + c->lo; a->hi = hi + c->hi + (a->lo < lo);
}
static const gf_random multiplier = {UINT64_C(2549297995355413924), UINT64_C(4865540595714422341)};
static const gf_random increment = {UINT64_C(6364136223846793005), UINT64_C(1442695040888963407)};

uint64_t gf_random_next(gf_random *random) {
    uint64_t hi;
    combine(random, &multiplier, &increment);
    hi = random->hi;
    hi ^= hi >> 32; hi *= UINT64_C(0xda942042e4dd58b5);
    hi ^= hi >> 48; hi *= random->lo | 1;
    return hi;
}
void gf_random_advance(gf_random *random, uint64_t count) {
    /* Repeated squaring of the map x -> x*multiplier + increment. */
    const gf_random zero = {0, 0}; gf_random mul = multiplier, inc = increment;
    for (; count; count >>= 1) {
        gf_random next = inc;
        if (count & 1) combine(random, &mul, &inc);
        combine(&next, &mul, &inc); inc = next;
        next = mul; combine(&next, &mul, &zero); mul = next;
    }
}
uint64_t gf_random_below(gf_random *random, uint64_t bound) {
    uint64_t hi, lo;
    if (!(bound & (bound-1))) return bound ? gf_random_next(random) & (bound-1) : 0;
    hi = multiply(gf_random_next(random), bound, &lo);
    if (lo < bound) {
        uint64_t threshold = (0-bound) % bound;
        while (lo < threshold) hi = multiply(gf_random_next(random), bound, &lo);
    }
    return hi;
}
double gf_random_uniform(gf_random *random) {
    return (double)(gf_random_next(random) & ((UINT64_C(1) << 53)-1)) / 9007199254740992.0;
}
double gf_random_normal(gf_random *random) {
    const double tail = 3.442619855899;
    for (;;) {
        uint64_t u = gf_random_next(random);
        uint32_t low = (uint32_t)u, i = (uint32_t)(u >> 32) & 127, size = low >> 31 ? 0-low : low;
        double j = low >> 31 ? -(double)size : (double)size, x = j*(double)normal_wn[i];
        if (size < normal_kn[i]) return x;
        if (!i) {
            double y;
            do {
                x = -log(gf_random_uniform(random))*(1.0/tail);
                y = -log(gf_random_uniform(random));
            } while (y+y < x*x);
            return j > 0 ? tail+x : -tail-x;
        }
        { float f = (float)gf_random_uniform(random)*(normal_fn[i-1]-normal_fn[i]);
          f += normal_fn[i];
          if (f < (float)exp(-.5*x*x)) return x; }
    }
}
void gf_random_shuffle(gf_random *random, size_t *values, size_t count) {
    size_t i;
    for (i = count; i > 1; --i) {
        size_t j = (size_t)gf_random_below(random, i), tmp = values[i-1];
        values[i-1] = values[j]; values[j] = tmp;
    }
}
void gf_random_permutation(gf_random *random, size_t *values, size_t count) {
    size_t i;
    for (i = 0; i < count; ++i) values[i] = i;
    gf_random_shuffle(random, values, count);
}
