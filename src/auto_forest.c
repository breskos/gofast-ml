/* SPDX-License-Identifier: Apache-2.0 */
/* Online forests inside automatically chosen models: memory and files. */
#include "auto_internal.h"
#include <math.h>
#include <string.h>

gf_status gf_auto_forest_bytes(const gf_hoeffding_forest_config *config, size_t *bytes) {
    gf_hoeffding_storage s; size_t members; double total; gf_status status;
    TRY(gf_hoeffding_forest_requirements(config, &members, &s));
    total = (double)sizeof(gf_hoeffding_forest)+(double)members*sizeof(gf_hoeffding_member)+(double)s.node_count*sizeof *s.nodes+
        (double)s.leaf_count*sizeof *s.leaves+(double)s.histogram_count*sizeof *s.histograms+(double)s.double_count*sizeof *s.doubles+
        (double)s.index_count*sizeof *s.indices+7*sizeof(unit);
    if (!(total < (double)(SIZE_MAX/4))) return GF_OVERFLOW;
    *bytes = rounded((size_t)total); return GF_OK;
}
gf_status gf_auto_forest_new(arena *a, const gf_hoeffding_forest_config *config, gf_hoeffding_forest **out) {
    gf_hoeffding_storage s; gf_hoeffding_member *members; gf_hoeffding_forest *forest; size_t count; gf_status status;
    memset(&s, 0, sizeof s); TRY(gf_hoeffding_forest_requirements(config, &count, &s));
    NEW(forest, 1); NEW(members, count); NEW(s.nodes, s.node_count); NEW(s.leaves, s.leaf_count); NEW(s.histograms, s.histogram_count); NEW(s.doubles, s.double_count); NEW(s.indices, s.index_count);
    TRY(gf_hoeffding_forest_init(forest, config, members, count, &s)); *out = forest; return GF_OK;
}
gf_status gf_auto_forest_bound(size_t rows, size_t width, size_t classes, const gf_hoeffding_forest_config *config, size_t *bytes) {
    gf_hoeffding_forest_config c = *config; size_t forest; double n = (double)rows, k = classes ? (double)classes : 1, total; gf_status status;
    c.tree.task = classes ? GF_HOEFFDING_CLASSIFICATION : GF_HOEFFDING_REGRESSION; c.tree.features = width; c.tree.classes = classes; if (!c.tree.max_leaves) c.tree.max_leaves = 200;
    TRY(gf_auto_forest_bytes(&c, &forest));
    total = (double)forest+8*n*(18*k+16)+64*(double)width+64*k+65536; if (!(total < (double)(SIZE_MAX/2))) return GF_OVERFLOW; /* predictions, order and encoder */
    *bytes = rounded((size_t)total); return GF_OK;
}

/* ---- files: everything a forest needs to go on exactly where it was ---- */
static void nonnegative(gf_archive *a, double *v) { gf_archive_double(a, v); if (a->reading && *v < 0) gf_archive_fail(a, GF_INVALID_FORMAT); }
/* count numbers in an array that belongs to the forest; to may be NULL. */
static void numbers(gf_archive *a, double *to, size_t count) {
    size_t i; double v;
    if (!gf_archive_fits(a, count, 8)) return;
    for (i = 0; i < count && a->status == GF_OK; ++i) { v = a->reading ? 0 : to[i]; gf_archive_double(a, &v); if (a->reading && to) to[i] = v; }
}
static void edges(gf_archive *a, double *to, size_t count) {
    size_t i; double v, before = -INFINITY;
    for (i = 0; i < count && a->status == GF_OK; ++i) { v = a->reading ? 0 : to[i]; gf_archive_double(a, &v); if (v < before) gf_archive_fail(a, GF_INVALID_FORMAT); before = v; if (a->reading && to) to[i] = v; }
}
static void moments(gf_archive *a, gf_hoeffding_moments *m) { nonnegative(a, &m->weight); gf_archive_double(a, &m->mean); nonnegative(a, &m->m2); }
void gf_archive_random(gf_archive *a, gf_random *r) { gf_archive_u64(a, &r->hi); gf_archive_u64(a, &r->lo); }
static void tree_config(gf_archive *a, gf_hoeffding_config *c) {
    int mode = (int)c->leaf_mode;
    gf_archive_size(a, &c->grace, 1000000); gf_archive_size(a, &c->bins, 4096); gf_archive_size(a, &c->max_depth, 1000); gf_archive_size(a, &c->max_leaves, 1000000);
    gf_archive_double(a, &c->delta); gf_archive_double(a, &c->tie); gf_archive_double(a, &c->min_branch); gf_archive_double(a, &c->learning_rate);
    gf_archive_int(a, &mode, GF_HOEFFDING_MODEL); c->leaf_mode = (gf_hoeffding_leaf_mode)mode; gf_archive_size(a, &c->split_features, c->features); gf_archive_u64(a, &c->seed);
}
static void histogram(gf_archive *a, const gf_hoeffding_config *c, gf_hoeffding_histogram *h, size_t stride) {
    int seen = h->min <= h->max;
    gf_archive_size(a, &h->feature, c->features-1); gf_archive_size(a, &h->edge_count, c->bins-1); gf_archive_int(a, &h->discrete, 1); gf_archive_int(a, &seen, 1);
    if (seen) { gf_archive_double(a, &h->min); gf_archive_double(a, &h->max); if (h->min > h->max) gf_archive_fail(a, GF_INVALID_FORMAT); } else if (a->reading) { h->min = INFINITY; h->max = -INFINITY; }
    edges(a, h->edges, h->edge_count); numbers(a, h->counts, (h->edge_count+1)*stride); numbers(a, h->totals, stride);
}
static void leaf(gf_archive *a, const gf_hoeffding_config *c, gf_hoeffding_leaf *l, size_t stride) {
    size_t i; int linear = c->task == GF_HOEFFDING_REGRESSION;
    gf_archive_size(a, &l->count, SIZE_MAX); gf_archive_size(a, &l->since_split, SIZE_MAX); gf_archive_size(a, &l->histogram_count, c->split_features ? c->split_features : c->features);
    gf_archive_double(a, &l->mean_error); gf_archive_double(a, &l->model_error); numbers(a, l->stats, stride);
    if (linear) { gf_archive_double(a, &l->bias); numbers(a, l->weights, c->features); }
    for (i = 0; i < l->histogram_count && a->status == GF_OK; ++i) { gf_hoeffding_histogram local, *h = &local; memset(&local, 0, sizeof local); if (l->histograms) h = &l->histograms[i]; histogram(a, c, h, stride); }
}
/* Nodes in depth-first order, so that every file is a tree. The recursion is
 * bounded by max_depth. Reading gives leaves new places. */
static void node(gf_archive *a, gf_hoeffding_tree *t, size_t index, size_t depth, size_t stride) {
    gf_hoeffding_node n; int split = 0;
    if (a->status != GF_OK) return;
    if (depth > t->config.max_depth) { gf_archive_fail(a, GF_INVALID_FORMAT); return; }
    memset(&n, 0, sizeof n); if (!a->reading) { n = t->nodes[index]; split = n.leaf == GF_HOEFFDING_SPLIT; }
    gf_archive_int(a, &split, 1); n.depth = depth;
    if (split) {
        gf_archive_size(a, &n.feature, t->config.features-1); gf_archive_double(a, &n.threshold);
        if (a->reading) { if (t->node_count+2 > 2*t->config.max_leaves-1) { gf_archive_fail(a, GF_INVALID_FORMAT); return; } n.leaf = GF_HOEFFDING_SPLIT; n.left = t->node_count; n.right = n.left+1; t->node_count += 2; if (t->nodes) t->nodes[index] = n; }
        node(a, t, n.left, depth+1, stride); node(a, t, n.right, depth+1, stride); return;
    }
    if (a->reading) { gf_hoeffding_leaf local; memset(&local, 0, sizeof local); if (t->leaf_count >= t->config.max_leaves) { gf_archive_fail(a, GF_INVALID_FORMAT); return; } n.leaf = t->leaf_count++; if (t->nodes) t->nodes[index] = n; leaf(a, &t->config, t->leaves ? &t->leaves[n.leaf] : &local, stride); }
    else leaf(a, &t->config, &t->leaves[n.leaf], stride);
}
static void tree(gf_archive *a, gf_hoeffding_tree *t) {
    size_t i, d = t->config.features, w = t->config.bins-1, stride = t->config.task == GF_HOEFFDING_CLASSIFICATION ? t->config.classes : 3;
    gf_archive_u64(a, &t->config.seed); if (a->reading) { t->node_count = 1; t->leaf_count = 0; }
    node(a, t, 0, 0, stride); if (a->reading) t->spare_leaf = t->leaf_count++;
    gf_archive_u64(a, &t->samples); gf_archive_random(a, &t->random); moments(a, &t->target);
    for (i = 0; i < d && a->status == GF_OK; ++i) { gf_hoeffding_moments local = {0, 0, 0}; moments(a, t->inputs ? &t->inputs[i] : &local); }
    gf_archive_int(a, &t->has_edges, 1);
    if (t->has_edges) for (i = 0; i < d && a->status == GF_OK; ++i) {
        size_t count = 0; int discrete = 0; if (!a->reading) { count = t->edge_counts[i]; discrete = t->discrete[i] != 0; }
        gf_archive_size(a, &count, w); gf_archive_int(a, &discrete, 1); edges(a, t->edges ? t->edges+i*w : NULL, count); if (a->reading && t->edge_counts) { t->edge_counts[i] = count; t->discrete[i] = (size_t)discrete; }
    }
    gf_archive_size(a, &t->buffer_count, t->has_edges ? 0 : t->config.grace-1);
    for (i = 0; i < t->buffer_count && a->status == GF_OK; ++i) { /* input, class, value, weight */
        double last[3] = {0, 0, 0}, *s = t->buffer ? t->buffer+i*(d+3) : NULL; numbers(a, s, d); if (!a->reading) memcpy(last, s+d, sizeof last); numbers(a, last, 3);
        if (a->reading && (last[0] < 0 || last[0] != floor(last[0]) || last[0] >= (double)(t->config.classes ? t->config.classes : 1) || !(last[2] > 0))) gf_archive_fail(a, GF_INVALID_FORMAT);
        if (a->reading && s) memcpy(s+d, last, sizeof last);
    }
}
void gf_archive_adwin(gf_archive *a, gf_adwin *d) {
    size_t i, j; uint64_t width = 0;
    gf_archive_size(a, &d->level_count, GF_ADWIN_LEVELS-1);
    for (i = 0; i < d->level_count && a->status == GF_OK; ++i) {
        int length = d->lengths[i]; gf_archive_int(a, &length, (int)d->max_buckets); d->lengths[i] = (unsigned char)length;
        for (j = 0; j < (size_t)length && a->status == GF_OK; ++j) { gf_adwin_bucket *b = &d->buckets[i][j]; b->count = UINT64_C(1) << i; width += b->count; gf_archive_double(a, &b->total); nonnegative(a, &b->variance); }
    }
    gf_archive_double(a, &d->total); nonnegative(a, &d->variance); gf_archive_double(a, &d->change); gf_archive_u64(a, &d->ticks); if (a->reading) { d->width = width; if (d->ticks >= d->clock) gf_archive_fail(a, GF_INVALID_FORMAT); }
}
void gf_auto_forest_walk(gf_archive *a, gf_hoeffding_forest **forest, size_t features, size_t classes) {
    gf_hoeffding_forest f; gf_hoeffding_forest_config *c = &f.config; size_t i;
    if (a->status != GF_OK) return;
    memset(&f, 0, sizeof f); if (!a->reading) f = **forest;
    c->tree.task = classes ? GF_HOEFFDING_CLASSIFICATION : GF_HOEFFDING_REGRESSION; c->tree.features = features; c->tree.classes = classes;
    tree_config(a, &c->tree); gf_archive_size(a, &c->trees, 1000); gf_archive_double(a, &c->lambda); gf_archive_double(a, &c->warning); gf_archive_double(a, &c->drift); gf_archive_u64(a, &c->clock); gf_archive_u64(a, &c->seed);
    if (a->status != GF_OK) return;
    if (a->reading) {
        gf_hoeffding_storage s; gf_hoeffding_member *members; gf_hoeffding_forest *to; size_t count;
        if (!c->trees || !c->tree.grace || !c->tree.bins || !c->tree.max_leaves || !c->clock || gf_hoeffding_forest_defaults(c) != GF_OK) { gf_archive_fail(a, GF_INVALID_FORMAT); return; }
        if (gf_hoeffding_forest_requirements(c, &count, &s) != GF_OK) { gf_archive_fail(a, GF_OVERFLOW); return; }
        to = gf_archive_take(a, 1, sizeof *to); members = gf_archive_take(a, count, sizeof *members); s.nodes = gf_archive_take(a, s.node_count, sizeof *s.nodes); s.leaves = gf_archive_take(a, s.leaf_count, sizeof *s.leaves);
        s.histograms = gf_archive_take(a, s.histogram_count, sizeof *s.histograms); s.doubles = gf_archive_take(a, s.double_count, sizeof *s.doubles); s.indices = gf_archive_take(a, s.index_count, sizeof *s.indices);
        if (a->status != GF_OK) return;
        *forest = to; f.count = count; if (to) { if (gf_hoeffding_forest_init(&f, c, members, count, &s) != GF_OK) { gf_archive_fail(a, GF_INVALID_FORMAT); return; } }
    }
    gf_archive_u64(a, &f.samples); gf_archive_u64(a, &f.replaced); gf_archive_random(a, &f.random);
    for (i = 0; i < f.count && a->status == GF_OK; ++i) {
        gf_hoeffding_member *m = f.members ? &f.members[i] : NULL; gf_hoeffding_tree bare; gf_adwin idle; double error = 0, background = 0, old = 0; uint64_t seen = 0, later = 0; int has = 0, pending = 0;
        memset(&bare, 0, sizeof bare); bare.config = c->tree; (void)gf_adwin_init(&idle, .5, 5, 5, c->clock);
        if (!a->reading) { error = m->error; background = m->background_error; old = m->tree_error; seen = m->seen; later = m->background_seen; has = m->has_background; pending = m->pending; }
        gf_archive_int(a, &has, 1); gf_archive_int(a, &pending, 1); nonnegative(a, &error); nonnegative(a, &background); nonnegative(a, &old); gf_archive_u64(a, &seen); gf_archive_u64(a, &later);
        if (a->reading && m) { m->error = error; m->background_error = background; m->tree_error = old; m->seen = seen; m->background_seen = later; m->has_background = has; m->pending = pending; }
        tree(a, m ? &m->tree : &bare); if (has) { memset(&bare, 0, sizeof bare); bare.config = c->tree; tree(a, m ? &m->background : &bare); }
        gf_archive_adwin(a, m ? &m->warning : &idle); if (c->drift > 0) { (void)gf_adwin_init(&idle, .5, 5, 5, c->clock); gf_archive_adwin(a, m ? &m->drift : &idle); }
    }
    if (a->reading && *forest && a->status == GF_OK) **forest = f;
}
void gf_archive_tree(gf_archive *a, gf_hoeffding_tree **out, size_t features, size_t classes) {
    gf_hoeffding_tree t; gf_hoeffding_config c; if (a->status != GF_OK) return;
    memset(&t, 0, sizeof t); if (!a->reading) t = **out;
    c = t.config; c.task = classes ? GF_HOEFFDING_CLASSIFICATION : GF_HOEFFDING_REGRESSION; c.features = features; c.classes = classes; tree_config(a, &c); if (a->status != GF_OK) return;
    if (a->reading) {
        gf_hoeffding_storage s; gf_hoeffding_tree *to; if (!c.grace || !c.bins || !c.max_depth || !c.max_leaves || gf_hoeffding_config_defaults(&c) != GF_OK) { gf_archive_fail(a, GF_INVALID_FORMAT); return; }
        if (gf_hoeffding_tree_requirements(&c, &s) != GF_OK) { gf_archive_fail(a, GF_OVERFLOW); return; }
        to = gf_archive_take(a, 1, sizeof *to); s.nodes = gf_archive_take(a, s.node_count, sizeof *s.nodes); s.leaves = gf_archive_take(a, s.leaf_count, sizeof *s.leaves); s.histograms = gf_archive_take(a, s.histogram_count, sizeof *s.histograms); s.doubles = gf_archive_take(a, s.double_count, sizeof *s.doubles); s.indices = gf_archive_take(a, s.index_count, sizeof *s.indices);
        if (a->status != GF_OK) return;
        *out = to; if (to) { if (gf_hoeffding_tree_init(&t, &c, &s) != GF_OK) { gf_archive_fail(a, GF_INVALID_FORMAT); return; } } else t.config = c;
    }
    tree(a, &t); if (a->reading && *out && a->status == GF_OK) **out = t;
}
