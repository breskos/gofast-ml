/* SPDX-License-Identifier: Apache-2.0 */
/* Searches over settings, compared with the reference, and a pool of threads. */
#include "support.h"
#include "gofast/grid.h"
#include "gofast/threads.h"
enum { N = 150, D = 4, MAX = 32, FOLDS = 4 };
static char key[96]; static const char *join(const char *a, const char *b, const char *c) { snprintf(key, sizeof key, "%s%s%s", a, b, c); return key; }
static void *room(size_t bytes) { void *p = malloc(bytes); CHECK(p); return p; }
static void search(const fixture *f, const char *name, const char *kind, const gf_grid_space *space, const gf_grid_data *d, gf_grid_config c, const gf_parallel *threads) {
    gf_auto_settings s[MAX]; gf_tune_trial trials[MAX], again[MAX]; double scores[MAX*FOLDS], other[MAX*FOLDS], worst = 0; const double *want; size_t count, i, bytes, best, k; void *memory; char longer[200]; int linear = space->learner == GF_AUTO_LINEAR, network = space->learner == GF_AUTO_NETWORK;
    CHECK_OK(gf_grid_size(space, &count)); CHECK(count <= MAX); for (i = 0; i < count; ++i) CHECK_OK(gf_grid_candidate(space, i, &s[i])); CHECK_BAD(gf_grid_candidate(space, count, s));
    CHECK_OK(gf_grid_memory(d, s, count, &c, &bytes)); memory = room(bytes); CHECK_STATUS(gf_grid_search(d, s, count, &c, memory, bytes-1, scores, MAX*FOLDS, trials, MAX, &best), GF_BUFFER_TOO_SMALL); CHECK_OK(gf_grid_search(d, s, count, &c, memory, bytes, scores, MAX*FOLDS, trials, MAX, &best)); free(memory);
    want = fixture_get(f, join(name, ".", kind), count*FOLDS); for (i = 0; i < count*FOLDS; ++i) worst = fmax(worst, fabs(scores[i]-want[i])); printf("  %-26s %-9s %2lu settings, largest difference %.1e\n", name, kind, (unsigned long)count, worst); CHECK_ALL_NEAR(scores, want, count*FOLDS, 1e-9);
    if (!linear) { snprintf(longer, sizeof longer, "%s.%s.trials", name, kind); want = fixture_get(f, longer, count*(network ? 3 : 2)); for (i = 0; i < count; ++i) { CHECK_NEAR(trials[i].mean, want[i*(network ? 3 : 2)], 1e-9); CHECK_NEAR(trials[i].standard_deviation, want[i*(network ? 3 : 2)+1], 1e-9); if (network) CHECK((double)trials[i].iterations == want[i*3+2]); } snprintf(longer, sizeof longer, "%s.%s.best", name, kind); CHECK((double)best == *fixture_get(f, longer, 1)); }
    c.parallel = threads; CHECK_OK(gf_grid_memory(d, s, count, &c, &i)); CHECK(i > bytes); memory = room(i); CHECK_OK(gf_grid_search(d, s, count, &c, memory, i, other, MAX*FOLDS, again, MAX, &k)); free(memory); CHECK(k == best && !memcmp(scores, other, count*FOLDS*sizeof *scores) && !memcmp(trials, again, count*sizeof *trials));
}
static void count_up(void *context, size_t index, size_t worker) { size_t *cells = (size_t *)context; CHECK(worker < 5); ++cells[index]; }
static void pool(void) { /* many short rounds */
    gf_parallel p; size_t bytes, cells[64], i, k; void *memory; CHECK_OK(gf_threads_memory(5, &bytes)); memory = room(bytes); CHECK_STATUS(gf_threads_start(5, memory, bytes-1, &p), GF_BUFFER_TOO_SMALL); CHECK_OK(gf_threads_start(5, memory, bytes, &p)); CHECK(gf_parallel_workers(&p) == 5);
    memset(cells, 0, sizeof cells); for (i = 0; i < 2000; ++i) gf_parallel_run(&p, i%65, count_up, cells); for (i = 0; i < 64; ++i) { size_t want = 0; for (k = 0; k < 2000; ++k) want += k%65 > i; CHECK(cells[i] == want); }
    gf_threads_stop(&p); gf_threads_stop(&p); CHECK(gf_parallel_workers(&p) == 1 && gf_parallel_workers(NULL) == 1); CHECK_BAD(gf_threads_memory(1000, &bytes)); CHECK_BAD(gf_threads_start(2, NULL, 0, &p)); CHECK_OK(gf_threads_memory(0, &bytes)); CHECK(gf_threads_processors() >= 1); free(memory);
}
int main(void) {
    static const double rounds[] = {30,60}, depth[] = {2,4}, rates[] = {.1,.3}, leaf[] = {5}, samples[] = {0,.7}, activation[] = {0,1}, rate[] = {.03}, batch[] = {8}, drop[] = {0,.1}, decay[] = {.001}, norm[] = {0,1}, l2[] = {.01,1}; static const size_t hidden[][GF_AUTO_MAX_LAYERS] = {{6},{8,4}};
    static const struct { const char *name; gf_auto_score score; int which; } runs[] = {{"values.rmse",GF_AUTO_SCORE_RMSE,0},{"values.r2",GF_AUTO_SCORE_R2,0},{"three.accuracy",GF_AUTO_SCORE_ACCURACY,0},{"three.macro-f1",GF_AUTO_SCORE_MACRO_F1,0},{"three.balanced-accuracy",GF_AUTO_SCORE_BALANCED_ACCURACY,0},{"three.macro-auc",GF_AUTO_SCORE_MACRO_AUC,0},{"binary.log-loss",GF_AUTO_SCORE_LOG_LOSS,0},{"binary.brier",GF_AUTO_SCORE_BRIER,0}}; static const size_t place[] = {0,1,0,1,2,3,0,1};
    fixture f = fixture_open("tests/fixtures/grid.txt"); gf_grid_space trees, networks, linear; gf_grid_data d; size_t i, bytes; gf_parallel threads; void *memory; gf_auto_settings s[2]; double scores[10]; gf_tune_trial trials[2]; gf_grid_config c; pool(); CHECK_OK(gf_threads_memory(4, &bytes)); memory = room(bytes); CHECK_OK(gf_threads_start(4, memory, bytes, &threads));
    memset(&trees, 0, sizeof trees); networks = linear = trees; trees.learner = GF_AUTO_TREES; linear.learner = GF_AUTO_LINEAR; networks.learner = GF_AUTO_NETWORK;
#define AXIS(a, v) do { (a).values = (v); (a).count = sizeof (v)/sizeof *(v); } while (0)
    AXIS(trees.rounds, rounds); AXIS(trees.depth, depth); AXIS(trees.learning_rate, rates); AXIS(trees.min_leaf, leaf); AXIS(trees.subsample, samples); AXIS(linear.l2, l2); AXIS(networks.activation, activation); AXIS(networks.learning_rate, rate); AXIS(networks.batch_size, batch); AXIS(networks.dropout, drop); AXIS(networks.weight_decay, decay); AXIS(networks.layer_norm, norm); networks.hidden = hidden; networks.hidden_count = 2;
    memset(&d, 0, sizeof d); d.inputs = fixture_get(&f, "x", N*D); d.rows = N; d.features = D;
    for (i = 0; i < 8; ++i) { memset(&c, 0, sizeof c); c.folds = FOLDS; c.seed = 11+place[i]; c.score = runs[i].score; c.epochs = 25; c.ordered = place[i] == 1 && i != 7; c.gap = c.ordered ? 2 : 0; c.without_early_stopping = i == 7; d.classes = i < 2 ? 0 : i < 6 ? 3 : 2; d.targets = fixture_get(&f, i < 2 ? "y" : i < 6 ? "classes" : "two", N);
        search(&f, runs[i].name, "trees", &trees, &d, c, &threads); search(&f, runs[i].name, "networks", &networks, &d, c, &threads); search(&f, runs[i].name, "linear", &linear, &d, c, &threads); }
    /* a mixed list, and refusals */
    memset(s, 0, sizeof s); s[0].learner = GF_AUTO_LINEAR; s[1].learner = GF_AUTO_TREES; s[1].rounds = 20; CHECK_OK(gf_grid_memory(&d, s, 2, NULL, &i)); { void *m = room(i); CHECK_OK(gf_grid_search(&d, s, 2, NULL, m, i, scores, 10, trials, 2, &bytes)); CHECK(trials[0].mean > .5 && bytes < 2); CHECK_STATUS(gf_grid_search(&d, s, 2, NULL, m, i, scores, 9, trials, 2, &bytes), GF_BUFFER_TOO_SMALL); free(m); }
    s[1].loss = GF_AUTO_LOSS_ABSOLUTE; CHECK_BAD(gf_grid_memory(&d, s, 2, NULL, &i)); s[1].loss = 0; s[1].hidden[1] = 3; CHECK_BAD(gf_grid_memory(&d, s, 2, NULL, &i)); s[1].hidden[1] = 0; c.score = GF_AUTO_SCORE_RMSE; CHECK_BAD(gf_grid_memory(&d, s, 2, &c, &i)); c.score = 0; c.folds = 1; CHECK_BAD(gf_grid_memory(&d, s, 2, &c, &i)); c.folds = 4; c.ordered = 1; c.gap = 30; CHECK_BAD(gf_grid_memory(&d, s, 2, &c, &i)); d.targets = d.inputs; CHECK_BAD(gf_grid_memory(&d, s, 2, NULL, &i)); { static const double bad[] = {7}; networks.activation.values = bad; networks.activation.count = 1; CHECK_BAD(gf_grid_candidate(&networks, 0, s)); networks.hidden = NULL; CHECK_BAD(gf_grid_size(&networks, &i)); trees.depth.values = NULL; CHECK_BAD(gf_grid_size(&trees, &i)); }
    gf_threads_stop(&threads); free(memory); fixture_close(&f); puts("grid search tests passed"); return 0;
}
