/* SPDX-License-Identifier: Apache-2.0 */
/* Files for automatically chosen models. */
#include "auto_internal.h"
#include <string.h>
#define LIMIT ((size_t)1 << 28)
static size_t product(gf_archive *a, size_t x, size_t y) { if (y && x > SIZE_MAX/y) { gf_archive_fail(a, GF_INVALID_FORMAT); return 0; } return x*y; }
static void walk_node(gf_archive *a, gf_tree_node *n, size_t index, size_t nodes, size_t codes, size_t width) {
    int leaf, flags = (n->missing_left != 0)+2*(n->categorical != 0); gf_archive_int(a, &flags, 3); n->missing_left = flags & 1; n->categorical = (unsigned char)(flags >> 1); if (a->reading) n->left = n->right = GF_TREE_LEAF;
    gf_archive_u32(a, &n->feature); gf_archive_double(a, &n->value); gf_archive_double(a, &n->cover); leaf = n->feature == GF_TREE_LEAF; if (leaf) return;
    gf_archive_u32(a, &n->left); gf_archive_u32(a, &n->right); gf_archive_double(a, &n->threshold); gf_archive_double(a, &n->gain);
    if (n->categorical) { size_t offset = n->category_offset, count = n->category_count; gf_archive_size(a, &offset, codes); gf_archive_size(a, &count, codes-offset); n->category_offset = (uint32_t)offset; n->category_count = (uint32_t)count; }
    /* children behind their parent exclude cycles */
    if (a->reading && (n->feature >= width || n->left <= index || n->right <= index || n->left >= nodes || n->right >= nodes)) gf_archive_fail(a, GF_INVALID_FORMAT);
}
void gf_archive_trees(gf_archive *a, gf_gbdt *g, size_t width, size_t classes) {
    size_t i, j; gf_tree *trees = (gf_tree *)(uintptr_t)g->trees; int quantile = g->loss == GF_GBDT_QUANTILE;
    g->inputs = width; g->classes = classes; g->outputs = classes > 2 ? classes : 1; gf_archive_doubles(a, &g->base, g->outputs, 0);
    gf_archive_int(a, &quantile, 1); g->loss = quantile ? GF_GBDT_QUANTILE : GF_GBDT_SQUARED_ERROR; gf_archive_double(a, &g->quantile_alpha); gf_archive_double(a, &g->best_loss);
    gf_archive_size(a, &g->tree_count, LIMIT); if (g->tree_count%g->outputs) gf_archive_fail(a, GF_INVALID_FORMAT);
    if (a->reading) { if (!gf_archive_fits(a, g->tree_count, 16)) return; trees = gf_archive_take(a, g->tree_count, sizeof *trees); g->trees = trees; }
    for (i = 0; i < g->tree_count && a->status == GF_OK; ++i) {
        gf_tree t; gf_tree_node *nodes; int32_t *codes; memset(&t, 0, sizeof t); if (!a->reading) t = trees[i];
        gf_archive_size(a, &t.node_count, LIMIT); gf_archive_size(a, &t.category_count, LIMIT); if (!t.node_count) gf_archive_fail(a, GF_INVALID_FORMAT);
        nodes = (gf_tree_node *)(uintptr_t)t.nodes; codes = (int32_t *)(uintptr_t)t.categories;
        if (a->reading) { if (!gf_archive_fits(a, t.node_count, 21) || !gf_archive_fits(a, t.category_count, 4)) return; nodes = gf_archive_take(a, t.node_count, sizeof *nodes); codes = t.category_count ? gf_archive_take(a, t.category_count, sizeof *codes) : NULL; t.nodes = nodes; t.categories = codes; if (trees) trees[i] = t; }
        for (j = 0; j < t.node_count && a->status == GF_OK; ++j) { gf_tree_node n; memset(&n, 0, sizeof n); if (!a->reading) n = nodes[j]; walk_node(a, &n, j, t.node_count, t.category_count, width); if (a->reading && nodes) nodes[j] = n; }
        for (j = 0; j < t.category_count && a->status == GF_OK; ++j) { uint32_t c = a->reading ? 0 : (uint32_t)codes[j]; gf_archive_u32(a, &c); if (c > 254) gf_archive_fail(a, GF_INVALID_FORMAT); if (a->reading && codes) codes[j] = (int32_t)c; }
    }
}
size_t gf_archive_network(gf_archive *a, gf_dense_network *net, size_t width, size_t outputs, size_t *largest) {
    size_t i, in = width; gf_dense_layer *layers = net->layers; gf_archive_size(a, &net->count, 16); if (!net->count) { gf_archive_fail(a, GF_INVALID_FORMAT); return 0; }
    if (a->reading) { layers = gf_archive_take(a, net->count, sizeof *layers); net->layers = layers; }
    *largest = width;
    for (i = 0; i < net->count && a->status == GF_OK; ++i) {
        gf_dense_layer l; int activation; const double *w, *b; memset(&l, 0, sizeof l); if (!a->reading) l = layers[i];
        activation = (int)l.activation; gf_archive_size(a, &l.outputs, LIMIT); gf_archive_int(a, &activation, 32); l.activation = (gf_activation)activation; l.inputs = in; in = l.outputs; *largest += in;
        if (!in) gf_archive_fail(a, GF_INVALID_FORMAT);
        { int norm = l.gain != NULL; const double *gain = l.gain, *shift = l.shift; gf_archive_int(a, &norm, i+1 < net->count); if (norm) { gf_archive_doubles(a, &gain, l.outputs, 0); gf_archive_doubles(a, &shift, l.outputs, 0); l.gain = (double *)(uintptr_t)gain; l.shift = (double *)(uintptr_t)shift; } }
        w = l.weights; b = l.biases; gf_archive_doubles(a, &w, product(a, l.inputs, l.outputs), 0); gf_archive_doubles(a, &b, l.outputs, 0); l.weights = (double *)(uintptr_t)w; l.biases = (double *)(uintptr_t)b; if (a->reading && layers) layers[i] = l;
    }
    if (a->status == GF_OK && a->reading) { size_t p, t; if ((outputs ? in != outputs : in != 1 && in != 3) || (layers && gf_dense_requirements(net, &p, &t) != GF_OK)) gf_archive_fail(a, GF_INVALID_FORMAT); }
    return in;
}
/* outputs is the number of values of a network. */
static size_t walk_member(gf_archive *a, gf_auto_member *m, size_t features, size_t classes, size_t *outputs) {
    int learner = (int)m->learner; size_t k = classes ? classes : 1, scratch;
    gf_archive_int(a, &learner, GF_AUTO_FOREST); if (learner == GF_AUTO_COMBINED) gf_archive_fail(a, GF_INVALID_FORMAT);
    m->learner = (gf_auto_learner)learner; gf_archive_int(a, &m->native, 1); gf_archive_size(a, &m->inputs, features); gf_archive_size(a, &m->width, LIMIT); if (!m->inputs || !m->width) gf_archive_fail(a, GF_INVALID_FORMAT);
    if (m->native) { if (m->width != m->inputs || m->learner != GF_AUTO_TREES) gf_archive_fail(a, GF_INVALID_FORMAT); }
    else {
        size_t f, width = 0; gf_archive_doubles(a, &m->fill, m->inputs, m->learner == GF_AUTO_TREES); /* NaN leaves gaps to the trees */ gf_archive_doubles(a, &m->mean, m->inputs, 0); gf_archive_doubles(a, &m->factor, m->inputs, 0); gf_archive_sizes(a, &m->codes, m->inputs, 255); gf_archive_bytes(a, &m->indicator, m->inputs);
        if (a->status == GF_OK && m->codes) { for (f = 0; f < m->inputs; ++f) { if (m->indicator[f] > 1) gf_archive_fail(a, GF_INVALID_FORMAT); width += m->codes[f] ? m->codes[f] : 1+(size_t)m->indicator[f]; } if (width != m->width) gf_archive_fail(a, GF_INVALID_FORMAT); }
    }
    gf_archive_doubles(a, &m->average, m->width, 1); gf_archive_double(a, &m->target_mean); gf_archive_double(a, &m->target_scale); scratch = m->width;
    if (m->learner == GF_AUTO_LINEAR) { gf_archive_doubles(a, &m->weights, product(a, m->width, k), 0); gf_archive_doubles(a, &m->biases, k, 0); }
    else if (m->learner == GF_AUTO_TREES) gf_archive_trees(a, &m->trees, m->width, classes);
    else if (m->learner == GF_AUTO_FOREST) { gf_auto_forest_walk(a, &m->forest, m->width, classes); scratch += k; }
    else *outputs = gf_archive_network(a, &m->network, m->width, classes, &scratch);
    return scratch;
}
void gf_archive_calibration(gf_archive *a, gf_calibration *c, size_t k) {
    int isotonic = c->kind == GF_CALIBRATION_ISOTONIC; size_t i, cal = k == 2 ? 1 : k; gf_archive_int(a, &isotonic, 1); c->kind = isotonic ? GF_CALIBRATION_ISOTONIC : GF_CALIBRATION_PLATT; c->classes = k;
    if (isotonic) { gf_archive_size(a, &c->step_count, LIMIT); gf_archive_sizes(a, &c->offsets, cal+1, c->step_count); gf_archive_doubles(a, &c->x, c->step_count, 0); gf_archive_doubles(a, &c->y, c->step_count, 0); if (a->status == GF_OK && c->offsets) { for (i = 0; i < cal; ++i) if (c->offsets[i] >= c->offsets[i+1]) gf_archive_fail(a, GF_INVALID_FORMAT); if (c->offsets[0] || c->offsets[cal] != c->step_count) gf_archive_fail(a, GF_INVALID_FORMAT); } }
    else { gf_archive_doubles(a, &c->slope, cal, 0); gf_archive_doubles(a, &c->intercept, cal, 0); }
}
void gf_auto_model_walk(gf_archive *a, gf_auto_model *m) {
    size_t i, k, need = 0, outputs = 1; int interval = m->has_interval ? 1+(m->interval_learned != 0) : 0; if (a->reading) memset(m, 0, sizeof *m);
    gf_archive_size(a, &m->features, LIMIT); gf_archive_size(a, &m->classes, LIMIT); gf_archive_size(a, &m->member_count, GF_AUTO_MAX_MEMBERS); if (!m->features || m->classes == 1 || !m->member_count) gf_archive_fail(a, GF_INVALID_FORMAT);
    k = m->classes ? m->classes : 1; if (a->status != GF_OK || !gf_archive_fits(a, k, 8)) return;
    for (i = 0; i < m->member_count && a->status == GF_OK; ++i) { size_t s = walk_member(a, &m->members[i], m->features, m->classes, &outputs); if (s > need) need = s; }
    if (m->member_count > 1) {
        gf_ensemble *e = &m->ensemble; int stacking = e->method == GF_ENSEMBLE_STACKING; gf_archive_int(a, &stacking, 1); e->method = stacking ? GF_ENSEMBLE_STACKING : GF_ENSEMBLE_VOTING; e->members = m->member_count; e->classes = m->classes;
        if (stacking) { gf_archive_doubles(a, &e->meta_weights, product(a, product(a, k, k), e->members), 0); gf_archive_doubles(a, &e->meta_biases, k, 0); } else gf_archive_doubles(a, &e->weights, e->members, 0);
    }
    gf_archive_int(a, &m->calibrated, m->classes ? 1 : 0);
    if (m->calibrated && a->status == GF_OK) {
        gf_archive_calibration(a, &m->calibration, k);
    }
    gf_archive_int(a, &m->has_threshold, m->classes == 2); gf_archive_double(a, &m->threshold); gf_archive_int(a, &interval, m->classes ? 0 : 2); gf_archive_double(a, &m->interval_low); gf_archive_double(a, &m->interval_high);
    m->has_interval = interval > 0; m->interval_learned = interval == 2;
    if (!m->classes && a->status == GF_OK) { /* the quantiles of a learned interval */
        gf_auto_member *e = &m->members[0]; int network = e->learner == GF_AUTO_NETWORK; if (interval == 2 && (m->member_count > 1 || (!network && e->learner != GF_AUTO_TREES))) { gf_archive_fail(a, GF_INVALID_FORMAT); return; }
        if ((outputs == 3) != (interval == 2 && network)) gf_archive_fail(a, GF_INVALID_FORMAT);
        if (interval == 2 && !network) { gf_archive_trees(a, &e->low, e->width, 0); gf_archive_trees(a, &e->high, e->width, 0); }
    }
    if (a->reading) m->scratch_doubles = need+m->member_count*k+k;
}
gf_status gf_auto_model_size(const gf_auto_model *model, size_t *bytes) {
    gf_archive a; gf_auto_model m; if (!model || !model->member_count || !bytes) return GF_INVALID_ARGUMENT;
    memset(&a, 0, sizeof a); m = *model; if (gf_archive_begin(&a, "GFAUTO1\n") != GF_OK) return a.status;
    gf_auto_model_walk(&a, &m); return gf_archive_end(&a, bytes);
}
gf_status gf_auto_model_write(const gf_auto_model *model, void *output, size_t capacity, size_t *written) {
    gf_archive a; gf_auto_model m; if (!model || !model->member_count || !output || !written) return GF_INVALID_ARGUMENT;
    memset(&a, 0, sizeof a); a.out = (unsigned char *)output; a.size = capacity; m = *model; if (gf_archive_begin(&a, "GFAUTO1\n") != GF_OK) return a.status;
    gf_auto_model_walk(&a, &m); return gf_archive_end(&a, written);
}
gf_status gf_auto_model_open(const void *input, size_t length, size_t *memory_bytes) {
    gf_archive a; gf_auto_model m; gf_status status; if (!input || !memory_bytes) return GF_INVALID_ARGUMENT;
    memset(&a, 0, sizeof a); a.reading = 1; a.in = (const unsigned char *)input; a.size = length; status = gf_archive_begin(&a, "GFAUTO1\n"); if (status != GF_OK) return status;
    gf_auto_model_walk(&a, &m); status = gf_archive_end(&a, NULL); if (status == GF_OK) *memory_bytes = a.used;
    return status;
}
gf_status gf_auto_model_read(const void *input, size_t length, void *memory, size_t bytes, gf_auto_model *model) {
    gf_archive a; gf_auto_model m; gf_status status; if (!input || !memory || !model) return GF_INVALID_ARGUMENT;
    memset(&a, 0, sizeof a); a.reading = 1; a.in = (const unsigned char *)input; a.size = length; a.memory = (unsigned char *)memory; a.capacity = bytes; status = gf_archive_begin(&a, "GFAUTO1\n"); if (status != GF_OK) return status;
    gf_auto_model_walk(&a, &m); status = gf_archive_end(&a, NULL); if (status != GF_OK) return status;
    m.bytes = a.used; *model = m; return GF_OK;
}
