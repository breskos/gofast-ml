/* SPDX-License-Identifier: Apache-2.0 */
/* Online networks against reference runs, and their files. */
#include "support.h"
#include "gofast/online_learner.h"
#include "gofast/random.h"
enum { N = 700 };
static double drifts[64]; static size_t drift_count; static int stop_after = -1;
static void on_drift(uint64_t sample, size_t kept, size_t forgotten, void *user) { CHECK(!user && drift_count+3 <= 64); drifts[drift_count++] = (double)sample; drifts[drift_count++] = (double)kept; drifts[drift_count++] = (double)forgotten; }
static int stop(void *user) { (void)user; return stop_after >= 0 && stop_after-- == 0; }
static void *create(gf_online_learner *l, const gf_online_config *c, size_t inputs, const size_t *hidden, size_t count, size_t classes) {
    size_t bytes; void *memory; CHECK_OK(gf_online_learner_memory(c, inputs, hidden, count, classes, &bytes)); memory = malloc(bytes); CHECK(memory);
    CHECK_STATUS(gf_online_learner_init(l, c, inputs, hidden, count, classes, memory, bytes-8), GF_BUFFER_TOO_SMALL); CHECK_OK(gf_online_learner_init(l, c, inputs, hidden, count, classes, memory, bytes)); CHECK(l->bytes == bytes); return memory;
}
static unsigned char *save(const gf_online_learner *l, size_t *bytes) { size_t n; unsigned char *file; CHECK_OK(gf_online_learner_size(l, bytes)); file = malloc(*bytes); CHECK(file); CHECK_STATUS(gf_online_learner_write(l, file, *bytes-1, &n), GF_BUFFER_TOO_SMALL); CHECK_OK(gf_online_learner_write(l, file, *bytes, &n)); CHECK(n == *bytes); return file; }
static uint32_t crc32(const unsigned char *data, size_t count) { uint32_t crc = UINT32_C(0xffffffff); size_t i; int bit; for (i = 0; i < count; ++i) { crc ^= data[i]; for (bit = 0; bit < 8; ++bit) crc = crc >> 1 ^ (crc & 1 ? UINT32_C(0xedb88320) : 0); } return ~crc; }
static void damage(const unsigned char *good, size_t bytes, size_t classes) { /* below a valid checksum */
    unsigned char *file = malloc(bytes); gf_random g; int i, refused = 0; CHECK(file); gf_random_init(&g, 5);
    for (i = 0; i < 300; ++i) {
        size_t at = 8+(size_t)gf_random_below(&g, i%2 ? 220 : bytes-12), need, k; uint32_t sum; void *memory; gf_online_learner l; double x[3] = {1,2,3}, out[3]; gf_online_result r; gf_online_iteration it; gf_status status; memcpy(file, good, bytes);
        if (i%3) file[at] ^= (unsigned char)(1u << gf_random_below(&g, 8)); else memset(file+at, 0xff, bytes-4-at < 8 ? bytes-4-at : 8);
        sum = crc32(file, bytes-4); for (k = 0; k < 4; ++k) file[bytes-4+k] = (unsigned char)(sum >> 8*k);
        if (gf_online_learner_open(file, bytes, &need) != GF_OK || need > 50000000) { ++refused; continue; }
        memory = malloc(need); CHECK(memory); if (gf_online_learner_read(file, bytes, memory, need, &l) == GF_OK && l.inputs == 3 && l.classes == classes) { status = gf_online_learner_learn(&l, x, 3, 1, out, l.outputs, &r); if (l.config.max_epochs < 100) status = gf_online_learner_iterate(&l, &it); (void)status; } free(memory);
    }
    printf("  %d of 300 damaged files refused\n", refused); CHECK(refused > 60); free(file);
}
int main(void) {
    static const char *const names[] = {"window","reservoir","value","adam"}; static const size_t hidden[4][2] = {{6,0},{5,4},{5,0},{0,0}}, layers[4] = {1,2,1,0};
    fixture f = fixture_open("tests/fixtures/online_learner.txt"); const double *x = fixture_get(&f, "x", 3*N), *y = fixture_get(&f, "y", N), *cls = fixture_get(&f, "classes", N); size_t k, i, j; char key[40];
    for (k = 0; k < 4; ++k) {
        gf_online_config c; gf_online_learner l, back; gf_online_result r, r2; gf_online_iteration it; void *memory, *second = NULL; int value = k > 1, restored = 0; size_t o = value ? 1 : 3, scored = 0, bytes, need, size; const double *log, *scores, *end, *want; double out[3], out2[3], worst = 0; unsigned char *file, *other;
        CHECK_OK(gf_online_config_default(&c)); c.seed = 11; c.min_epochs = 3; c.max_epochs = 8; c.on_drift = on_drift; drift_count = 0;
        if (k == 1) { c.memory = GF_ONLINE_RESERVOIR; c.memory_size = 120; c.detector = GF_ONLINE_PAGE_HINKLEY; c.drift_delta = 8; c.hidden_activation = GF_TANH; c.output_activation = GF_SOFTMAX; c.batch_size = 4; c.hot_shot_rate = .03; c.min_learning_rate = .03; c.max_learning_rate = .08; }
        if (k == 2) { c.memory_size = 150; c.output_activation = GF_LINEAR; c.hot_shot_rate = .05; c.min_learning_rate = .05; c.max_learning_rate = .1; c.drift_cooldown = 20; }
        if (k == 3) { c.memory = GF_ONLINE_KEEP_ALL; c.memory_size = N+10; c.detector = GF_ONLINE_NO_DETECTOR; c.optimizer = GF_OPT_ADAM; c.min_learning_rate = .005; c.max_learning_rate = .02; c.hot_shots = 1; c.prequential_window = 60; }
        memory = create(&l, &c, 3, hidden[k], layers[k], value ? 0 : 3); snprintf(key, sizeof key, "%s.log", names[k]); log = fixture_get(&f, key, SIZE_MAX); snprintf(key, sizeof key, "%s.scores", names[k]); scores = fixture_get(&f, key, SIZE_MAX);
        for (i = 0; i < N; ++i) {
            double target = value ? y[i] : cls[i];
            if (i%9 == 4) { CHECK_OK(gf_online_learner_inject(&l, x+3*i, 3, target, 0)); if (k != 1) CHECK_STATUS(gf_online_learner_inject(&l, x+3*i, 3, target, 0), GF_END); continue; }
            CHECK_OK(gf_online_learner_learn(&l, x+3*i, 3, target, out, o, &r));
            if (i%5 == 0) { for (j = 0; j < o; ++j) worst = fmax(worst, fabs(out[j]-*log++)); worst = fmax(worst, fabs(r.error-*log++)); }
            if (i%120 == 119) { CHECK_OK(gf_online_learner_iterate(&l, &it)); CHECK_NEAR(it.score, scores[scored], 1e-12); ++scored; CHECK((double)l.length == scores[scored]); ++scored; CHECK(it.trained+it.tested == l.length && it.score == l.last_score); }
            if (i == 402) { /* a file in the middle of the run goes on in the same way */
                file = save(&l, &bytes); CHECK_OK(gf_online_learner_open(file, bytes, &need)); second = malloc(need); CHECK(second); CHECK_STATUS(gf_online_learner_read(file, bytes, second, need-8, &back), GF_BUFFER_TOO_SMALL); CHECK_OK(gf_online_learner_read(file, bytes, second, need, &back)); other = save(&back, &size); CHECK(size == bytes && !memcmp(file, other, size)); damage(file, bytes, l.classes); free(file); free(other);
                for (j = 0; j < 30; ++j) { double t = value ? y[j] : cls[j]; CHECK_OK(gf_online_learner_learn(&back, x+3*j, 3, t, out2, o, &r2)); } CHECK_OK(gf_online_learner_iterate(&back, &it)); restored = 1; free(second); }
        }
        CHECK(restored); CHECK_OK(gf_online_learner_settle(&l, &it)); CHECK_NEAR(it.score, scores[scored], 1e-12); CHECK((double)l.length == scores[scored+1]);
        snprintf(key, sizeof key, "%s.end", names[k]); end = fixture_get(&f, key, o+4); CHECK_OK(gf_online_learner_predict(&l, x, 3, out, o)); for (j = 0; j < o; ++j) worst = fmax(worst, fabs(out[j]-end[j])); CHECK(worst < 1e-7);
        if (value) CHECK_NEAR(gf_prequential_mae(&l.prequential), end[o+1], 1e-7); else CHECK_NEAR(gf_prequential_accuracy(&l.prequential), end[o], 1e-12);
        CHECK((double)l.seen == end[o+2] && (double)l.learned == end[o+3]); snprintf(key, sizeof key, "%s.drifts", names[k]); CHECK(fixture_count(&f, key) == drift_count); want = fixture_get(&f, key, drift_count); for (j = 0; j < drift_count; ++j) CHECK(drifts[j] == want[j]);
        printf("%s: %lu drifts, last score %.3f, largest difference %.1e\n", names[k], (unsigned long)l.drifts, it.score, worst);
        /* two learners from one file agree to the last bit */
        { gf_online_learner a, b; void *ma, *mb; gf_online_iteration ia, ib; file = save(&l, &bytes); CHECK_OK(gf_online_learner_open(file, bytes, &need)); ma = malloc(need); mb = malloc(need); CHECK_OK(gf_online_learner_read(file, bytes, ma, need, &a)); CHECK_OK(gf_online_learner_read(file, bytes, mb, need, &b)); a.config.on_drift = NULL;
          for (i = 0; i < 9; ++i) { double t = value ? y[i] : cls[i]; CHECK_OK(gf_online_learner_learn(&l, x+3*i, 3, t, out, o, &r)); CHECK_OK(gf_online_learner_learn(&a, x+3*i, 3, t, out2, o, &r2)); CHECK(!memcmp(out, out2, o*sizeof *out) && r.error == r2.error && r.drift == r2.drift); }
          CHECK_OK(gf_online_learner_iterate(&l, &ia)); CHECK_OK(gf_online_learner_iterate(&a, &ib)); CHECK(ia.score == ib.score && ia.learning_rate == ib.learning_rate && ia.epochs == ib.epochs); free(file); free(ma); free(mb); }
        free(memory);
    }
    { /* refusals */
        gf_online_config c, bad; gf_online_learner l; gf_online_result r; gf_online_iteration it; size_t bytes, h[2] = {4,0}; void *memory; double in[2] = {1,2}, out[2]; CHECK_OK(gf_online_config_default(&c)); c.memory = GF_ONLINE_KEEP_ALL; c.memory_size = 12; memory = create(&l, &c, 2, h, 1, 2); CHECK_STATUS(gf_online_learner_iterate(&l, &it), GF_END);
        CHECK_BAD(gf_online_learner_learn(&l, in, 2, 2, out, 2, &r)); CHECK_BAD(gf_online_learner_learn(&l, in, 2, .5, out, 2, &r)); CHECK_STATUS(gf_online_learner_learn(&l, in, 1, 1, out, 2, &r), GF_DIMENSION_MISMATCH); CHECK_STATUS(gf_online_learner_learn(&l, in, 2, 1, out, 1, &r), GF_DIMENSION_MISMATCH); in[0] = NAN; CHECK_BAD(gf_online_learner_inject(&l, in, 2, 1, 1)); CHECK(!l.length);
        CHECK_BAD(gf_online_learner_learn(&l, in, 2, 1, NULL, 2, &r)); CHECK_BAD(gf_online_learner_predict(&l, in, 2, out, 2)); CHECK_BAD(gf_online_learner_iterate(&l, NULL)); CHECK_BAD(gf_online_learner_settle(NULL, &it)); in[0] = 1;
        for (i = 0; i < 12; ++i) { in[1] = (double)i; CHECK_OK(gf_online_learner_inject(&l, in, 2, (double)(i%2), 1)); } CHECK_STATUS(gf_online_learner_inject(&l, in, 2, 1, 1), GF_BUFFER_TOO_SMALL); CHECK_STATUS(gf_online_learner_learn(&l, in, 2, 1, out, 2, &r), GF_BUFFER_TOO_SMALL); l.config.should_stop = stop; stop_after = 3; CHECK_STATUS(gf_online_learner_iterate(&l, &it), GF_CANCELLED); stop_after = -1;
        l.network.layers[0].weights[0] = 1e308; l.network.layers[0].weights[1] = 1e308; in[0] = in[1] = 1e10; CHECK_STATUS(gf_online_learner_predict(&l, in, 2, out, 2), GF_OVERFLOW); free(memory);
#define REFUSE(change) do { bad = c; change; CHECK_BAD(gf_online_learner_memory(&bad, 2, h, 1, 2, &bytes)); } while (0)
        REFUSE(bad.training_split = 0); REFUSE(bad.min_epochs = 0); REFUSE(bad.max_epochs = 2); REFUSE(bad.min_learning_rate = 0); REFUSE(bad.max_learning_rate = .1); REFUSE(bad.minimum_samples = 1); REFUSE(bad.memory_size = 5); REFUSE(bad.batch_size = 0); REFUSE(bad.hot_shot_rate = NAN); REFUSE(bad.hidden_activation = GF_SOFTMAX); REFUSE(bad.drift_delta = 1); REFUSE(bad.prequential_window = 0); REFUSE(bad.regression_threshold = -1); REFUSE(bad.target_score = NAN); REFUSE(h[0] = 0); h[0] = 4;
        CHECK_BAD(gf_online_learner_memory(&c, 0, h, 1, 2, &bytes)); CHECK_BAD(gf_online_learner_memory(&c, 2, h, 1, 1, &bytes)); CHECK_BAD(gf_online_learner_memory(&c, 2, NULL, 1, 2, &bytes)); CHECK_BAD(gf_online_learner_memory(NULL, 2, h, 1, 2, &bytes)); CHECK_BAD(gf_online_learner_memory(&c, 2, h, 1, 2, NULL)); CHECK_BAD(gf_online_config_default(NULL));
        c.memory_size = (size_t)1 << 28; h[0] = (size_t)1 << 28; CHECK_STATUS(gf_online_learner_memory(&c, (size_t)1 << 28, h, 1, 2, &bytes), GF_OVERFLOW); CHECK_BAD(gf_online_learner_open(NULL, 4, &bytes)); CHECK_STATUS(gf_online_learner_open("GFONLN1\n1234", 12, &bytes), GF_INVALID_FORMAT); }
    fixture_close(&f); puts("online learner tests passed"); return 0;
}
