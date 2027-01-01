/* SPDX-License-Identifier: Apache-2.0 */
/* Training with histograms of parents equals training without them. */
#include "support.h"
#include "gofast/gbdt.h"
#include "gofast/random.h"
enum { R = 700, D = 5, ROUNDS = 25, NODES = 12000 };
static double x[R*D], y[R], w[R]; static double *room(size_t n) { double *p = malloc(n*sizeof *p); CHECK(p); return p; }
int main(void) {
    gf_random g; size_t i, j; int variant; static const unsigned char categorical[D] = {0,0,0,1,0}; static const int8_t monotone[D] = {1,-1,0,0,0};
    gf_random_init(&g, 9); for (i = 0; i < R; ++i) { double *v = x+i*D; for (j = 0; j < D; ++j) v[j] = gf_random_normal(&g); v[2] = floor(4*v[2]); v[3] = (double)gf_random_below(&g, 9); if (i%7 == 0) v[1] = NAN; if (i%11 == 0) v[3] = NAN; w[i] = 1+(double)gf_random_below(&g, 3); y[i] = v[0]*(v[2] > 0)+(isnan(v[1]) ? 2 : v[1])+((int)(isnan(v[3]) ? 0 : v[3])%3 == 1)+.2*gf_random_normal(&g); }
    for (variant = 0; variant < 8; ++variant) {
        size_t classes = variant == 1 ? 2 : variant == 2 ? 3 : 0, outputs = classes > 2 ? classes : 1, nd, ni, nf, sample, cells = 0, counts[D]; int cats = variant == 3 || variant == 4; double t[R], edges[D*255], base[2][3], out[2][3]; unsigned char missing[D]; static uint8_t bins[R*D]; gf_gbdt_bin_map map; gf_gbdt_train_config c; gf_gbdt m[2]; int run;
        static gf_tree trees[2][ROUNDS*3]; static gf_tree_node nodes[2][NODES]; static int32_t codes[2][20000]; double *scratch, *scores = room(R*3); size_t *index; gf_gbdt_train_frame *frames; gf_gbdt_validation v;
        for (i = 0; i < R; ++i) t[i] = classes == 2 ? y[i] > 1 : classes == 3 ? (y[i] > 0)+(y[i] > 2) : y[i];
        CHECK_OK(gf_gbdt_quantile_sample_capacity(R, &sample)); { double *s = room(sample); CHECK_OK(gf_gbdt_quantile_bins_fit(&map, x, R, D, 256, cats ? categorical : NULL, edges, D*255, counts, D, missing, D, s, sample)); free(s); } CHECK_OK(gf_gbdt_bin_map_encode(&map, x, R, D, cats ? categorical : NULL, bins, R*D, &map));
        memset(&c, 0, sizeof c); c.rounds = ROUNDS; c.max_depth = 5; c.min_leaf = 8; c.bin_map = &map; c.seed = 3; if (cats) { c.categorical = categorical; c.categorical_count = D; c.category_capacity = 20000; }
        if (variant == 4) { c.subsample = .7; c.column_sample = .6; } if (variant == 5) { c.monotone = monotone; c.monotone_count = D; } if (variant == 6) { c.loss = GF_GBDT_QUANTILE; c.quantile_alpha = .8; }
        if (variant == 7) { memset(&v, 0, sizeof v); v.data = x; v.targets = t; v.rows = 200; v.scores = scores; v.score_capacity = R*3; v.patience = 3; c.validation = &v; }
        CHECK_OK(gf_gbdt_train_workspace_ex(R, D, 256, 5, classes, &nd, &ni, &nf)); scratch = room(nd); index = malloc(ni*sizeof *index); frames = malloc(nf*sizeof *frames); CHECK(index && frames);
        for (run = 0; run < 2; ++run) {
            c.category_storage = cats ? codes[run] : NULL; if (run) { CHECK_OK(gf_gbdt_histogram_workspace(R, D, 5, &cells)); c.histograms = room(cells); c.histogram_count = cells; }
            CHECK_OK(gf_gbdt_train(&m[run], x, t, variant%2 ? w : NULL, R, D, classes, &c, base[run], trees[run], ROUNDS*3, nodes[run], NODES, scratch, nd, index, ni, frames, nf));
        }
        CHECK(m[0].tree_count == m[1].tree_count); for (i = 0; i < m[0].tree_count; ++i) { CHECK(trees[0][i].node_count == trees[1][i].node_count); for (j = 0; j < trees[0][i].node_count; ++j) { const gf_tree_node *a = &trees[0][i].nodes[j], *b = &trees[1][i].nodes[j]; CHECK(a->feature == b->feature && a->left == b->left && a->missing_left == b->missing_left && a->category_count == b->category_count && a->cover == b->cover); CHECK_NEAR(a->value, b->value, 1e-9); CHECK_NEAR(a->threshold, b->threshold, 1e-12); } }
        for (i = 0; i < R; ++i) { CHECK_OK(gf_gbdt_scores(&m[0], x+i*D, D, out[0], outputs)); CHECK_OK(gf_gbdt_scores(&m[1], x+i*D, D, out[1], outputs)); CHECK_ALL_NEAR(out[1], out[0], outputs, 1e-9); }
        c.histogram_count = cells-1; CHECK_STATUS(gf_gbdt_train(&m[1], x, t, NULL, R, D, classes, &c, base[1], trees[1], ROUNDS*3, nodes[1], NODES, scratch, nd, index, ni, frames, nf), GF_BUFFER_TOO_SMALL); map.binned = NULL; map.binned_rows = map.binned_count = 0; c.histogram_count = cells; CHECK_BAD(gf_gbdt_train(&m[1], x, t, NULL, R, D, classes, &c, base[1], trees[1], ROUNDS*3, nodes[1], NODES, scratch, nd, index, ni, frames, nf));
        free(c.histograms); free(scratch); free(index); free(frames); free(scores);
    }
    puts("histogram tests passed"); return 0;
}
