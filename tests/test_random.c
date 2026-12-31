/* SPDX-License-Identifier: Apache-2.0 */
/* Random streams must equal the reference bit by bit. */
#include "support.h"
#include "gofast/cluster.h"
#include "gofast/random.h"

static void check_u64(uint64_t got, const double *want) {
    CHECK((double)(got >> 32) == want[0]); CHECK((double)(got & UINT32_MAX) == want[1]);
}
int main(void) {
    static const uint64_t bounds[] = {1, 2, 3, 10, 1000, UINT64_C(1) << 20, UINT64_C(3) << 60,
        (UINT64_C(1) << 63)+1, (UINT64_C(1) << 63)+3};
    fixture f = fixture_open("tests/fixtures/random.txt"); gf_random r, s; size_t i, j, n, got[60];
    double *want = fixture_get(&f, "next", 20), x = 0;
    gf_random_seed(&r, 1, 2);
    for (i = 0; i < 10; ++i) check_u64(gf_random_next(&r), want+2*i);
    want = fixture_get(&f, "below", 72);
    for (i = 0; i < 9; ++i) for (j = 0; j < 4; ++j) check_u64(gf_random_below(&r, bounds[i]), want+8*i+2*j);
    CHECK(gf_random_below(&r, 0) == 0);
    want = fixture_get(&f, "uniform", 10);
    for (i = 0; i < 10; ++i) CHECK(gf_random_uniform(&r) == want[i]);
    want = fixture_get(&f, "normal", SIZE_MAX); n = fixture_count(&f, "normal")/2;
    for (i = j = 0; i < 3000; ++i) {
        x = gf_random_normal(&r);
        if (j < n && want[2*j] == (double)i) { CHECK_NEAR(x, want[2*j+1], 1e-15); ++j; }
    }
    CHECK(j == n);
    want = fixture_get(&f, "permutation", 17); gf_random_permutation(&r, got, 17);
    for (i = 0; i < 17; ++i) CHECK((double)got[i] == want[i]);
    gf_random_init(&r, 5); gf_random_seed(&s, 5, 5 ^ UINT64_C(0x9e3779b97f4a7c15)); CHECK(gf_random_next(&r) == gf_random_next(&s));
    { gf_kmeans_config config = {5, 0, 0, 9}; gf_kmeans_report report; double centroids[15], scratch[90]; size_t indices[65];
      size_t *labels = fixture_indices(&f, "kmeans.labels", 60);
      CHECK_OK(gf_kmeans_fit(fixture_get(&f, "kmeans.points", 180), 60, 3, &config, centroids, 15, got, 60, &report, scratch, 90, indices, 65));
      CHECK(!memcmp(got, labels, sizeof got)); CHECK_ALL_NEAR(centroids, fixture_get(&f, "kmeans.centroids", 15), 15, 1e-13);
      want = fixture_get(&f, "kmeans.report", 3); CHECK_NEAR(report.inertia, want[0], 1e-13); CHECK((double)report.iterations == want[1] && report.converged == want[2]);
      free(labels); }
    fixture_close(&f); puts("random stream tests passed"); return 0;
}
