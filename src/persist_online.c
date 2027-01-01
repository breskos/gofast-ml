/* SPDX-License-Identifier: Apache-2.0 */
/* JSON files of online forests and anomaly detectors. */
#include "gofast/persist.h"
#include "json_internal.h"
#define TRY(call) do { status = (call); if (status != GF_OK) return status; } while (0)
/* A key that must exist. */
#define NEED(call) do { status = (call); if (status != GF_OK) return status == GF_END ? GF_INVALID_FORMAT : status; } while (0)
/* A key that may be missing; the destination then keeps its value. */
#define MAY(call) do { status = (call); if (status != GF_OK && status != GF_END) return status; } while (0)

static gf_status config_write(json_writer *w, const gf_hoeffding_config *c, const gf_label *labels, size_t n) {
    size_t i; gf_status status;
    TRY(literal(w, c->task == GF_HOEFFDING_CLASSIFICATION ? "{\"task\":\"classification\"" : "{\"task\":\"regression\""));
    TRY(json_count(w, ",\"inputs\":", c->features));
    if (n) {
        TRY(literal(w, ",\"labels\":["));
        for (i = 0; i < n; ++i) { if (i) TRY(literal(w, ",")); TRY(output_string(w, labels[i].data, labels[i].length)); }
        TRY(literal(w, "]"));
    }
    TRY(json_count(w, ",\"grace\":", c->grace)); TRY(json_field(w, ",\"delta\":", c->delta)); TRY(json_field(w, ",\"tie\":", c->tie));
    TRY(json_count(w, ",\"bins\":", c->bins)); TRY(json_count(w, ",\"max_depth\":", c->max_depth)); TRY(json_count(w, ",\"max_leaves\":", c->max_leaves));
    TRY(json_field(w, ",\"min_branch\":", c->min_branch)); TRY(json_count(w, ",\"leaves\":", (uint64_t)c->leaf_mode));
    if (c->split_features) TRY(json_count(w, ",\"features\":", c->split_features));
    TRY(json_field(w, ",\"learning_rate\":", c->learning_rate)); TRY(json_count(w, ",\"seed\":", c->seed));
    return literal(w, "}");
}
static gf_status moments_write(json_writer *w, const gf_hoeffding_moments *m) {
    gf_status status; TRY(json_field(w, "{\"w\":", m->weight)); TRY(json_field(w, ",\"mean\":", m->mean)); TRY(json_field(w, ",\"m2\":", m->m2)); return literal(w, "}");
}
static gf_status leaf_write(json_writer *w, const gf_hoeffding_tree *t, const gf_hoeffding_leaf *l) {
    int classes = t->config.task == GF_HOEFFDING_CLASSIFICATION; size_t stride = classes ? t->config.classes : 3, i; gf_status status;
    TRY(json_count(w, "{\"count\":", l->count)); TRY(json_count(w, ",\"seen\":", l->since_split));
    if (classes) TRY(json_values(w, ",\"classes\":", l->stats, stride));
    else { TRY(json_field(w, ",\"n\":", l->stats[0])); TRY(json_field(w, ",\"sum\":", l->stats[1])); TRY(json_field(w, ",\"sum_sq\":", l->stats[2])); }
    for (i = 0; i < l->histogram_count; ++i) {
        const gf_hoeffding_histogram *h = &l->histograms[i];
        TRY(json_count(w, i ? ",{\"feature\":" : ",\"hists\":[{\"feature\":", h->feature)); TRY(json_values(w, ",\"edges\":", h->edges, h->edge_count));
        if (h->discrete) TRY(literal(w, ",\"discrete\":true"));
        TRY(json_values(w, ",\"counts\":", h->counts, (h->edge_count+1)*stride));
        if (classes) TRY(json_values(w, ",\"totals\":", h->totals, stride));
        if (h->min <= h->max) { TRY(json_field(w, ",\"min\":", h->min)); TRY(json_field(w, ",\"max\":", h->max)); } /* JSON has no infinities */
        TRY(literal(w, "}"));
    }
    if (l->histogram_count) TRY(literal(w, "]"));
    TRY(json_field(w, ",\"mean_error\":", l->mean_error)); TRY(json_field(w, ",\"model_error\":", l->model_error));
    if (!classes) { TRY(json_values(w, ",\"w\":", l->weights, t->config.features)); TRY(json_field(w, ",\"b\":", l->bias)); }
    return literal(w, "}");
}
/* Recursion is bounded by max_depth, at most 1000. */
static gf_status node_write(json_writer *w, const gf_hoeffding_tree *t, size_t index) {
    const gf_hoeffding_node *n = &t->nodes[index]; gf_status status;
    TRY(json_count(w, "{\"feature\":", n->feature)); TRY(json_field(w, ",\"threshold\":", n->threshold));
    if (n->leaf == GF_HOEFFDING_SPLIT) { TRY(literal(w, ",\"left\":")); TRY(node_write(w, t, n->left)); TRY(literal(w, ",\"right\":")); TRY(node_write(w, t, n->right)); }
    TRY(json_count(w, ",\"depth\":", n->depth));
    if (n->leaf != GF_HOEFFDING_SPLIT) { TRY(literal(w, ",\"leaf\":")); TRY(leaf_write(w, t, &t->leaves[n->leaf])); }
    return literal(w, "}");
}
static gf_status tree_write(json_writer *w, const gf_hoeffding_tree *t, const gf_label *labels, size_t label_count) {
    size_t i, d = t->config.features, leaves = gf_hoeffding_tree_leaves(t); gf_status status;
    TRY(literal(w, "{\"config\":")); TRY(config_write(w, &t->config, labels, label_count)); TRY(literal(w, ",\"root\":")); TRY(node_write(w, t, 0));
    TRY(json_count(w, ",\"leaves\":", leaves)); TRY(json_count(w, ",\"splits\":", leaves-1)); TRY(json_count(w, ",\"samples\":", t->samples)); TRY(literal(w, ",\"inputs\":["));
    for (i = 0; i < d; ++i) { if (i) TRY(literal(w, ",")); TRY(moments_write(w, &t->inputs[i])); }
    TRY(literal(w, "],\"target\":")); TRY(moments_write(w, &t->target));
    if (t->has_edges) {
        TRY(literal(w, ",\"edges\":["));
        for (i = 0; i < d; ++i) { if (i) TRY(literal(w, ",")); if (t->edge_counts[i]) TRY(values(w, t->edges+i*(t->config.bins-1), t->edge_counts[i])); else TRY(literal(w, "null")); }
        TRY(literal(w, "],\"discrete\":["));
        for (i = 0; i < d; ++i) { if (i) TRY(literal(w, ",")); TRY(literal(w, t->discrete[i] ? "true" : "false")); }
        TRY(literal(w, "]"));
    }
    for (i = 0; i < t->buffer_count; ++i) {
        const double *s = t->buffer+i*(d+3);
        TRY(json_values(w, i ? ",{\"x\":" : ",\"buffer\":[{\"x\":", s, d)); TRY(json_count(w, ",\"class\":", (uint64_t)s[d])); TRY(json_field(w, ",\"y\":", s[d+1])); TRY(json_field(w, ",\"weight\":", s[d+2])); TRY(literal(w, "}"));
    }
    if (t->buffer_count) TRY(literal(w, "]"));
    TRY(literal(w, ",\"random\":")); TRY(json_random(w, &t->random)); return literal(w, "}");
}
static gf_status adwin_write(json_writer *w, const gf_adwin *a) {
    size_t i, j; gf_status status;
    TRY(json_field(w, "{\"delta\":", a->delta)); TRY(json_count(w, ",\"min_window\":", a->min_window)); TRY(json_count(w, ",\"max_buckets\":", a->max_buckets)); TRY(json_count(w, ",\"clock\":", a->clock));
    TRY(literal(w, ",\"levels\":["));
    for (i = 0; i < a->level_count; ++i) {
        TRY(literal(w, i ? ",[" : "["));
        for (j = 0; j < a->lengths[i]; ++j) {
            const gf_adwin_bucket *b = &a->buckets[i][j];
            TRY(json_count(w, j ? ",{\"count\":" : "{\"count\":", b->count)); TRY(json_field(w, ",\"total\":", b->total)); TRY(json_field(w, ",\"variance\":", b->variance)); TRY(literal(w, "}"));
        }
        TRY(literal(w, "]"));
    }
    TRY(json_count(w, "],\"width\":", a->width)); TRY(json_field(w, ",\"total\":", a->total)); TRY(json_field(w, ",\"variance\":", a->variance));
    TRY(json_count(w, ",\"ticks\":", a->ticks)); TRY(json_field(w, ",\"change\":", a->change)); return literal(w, "}");
}
static gf_status forest_write(json_writer *w, const gf_hoeffding_forest *f, const gf_label *labels, size_t label_count) {
    size_t i; gf_status status; const gf_hoeffding_forest_config *c;
    if (!f || !f->members || !f->count || (label_count && !labels) || label_count != (f->config.tree.task == GF_HOEFFDING_CLASSIFICATION ? f->config.tree.classes : 0)) return GF_INVALID_ARGUMENT;
    c = &f->config; TRY(literal(w, "{\"kind\":\"forest\",\"version\":2,\"data\":{\"config\":{\"tree\":")); TRY(config_write(w, &c->tree, labels, label_count));
    TRY(json_count(w, ",\"trees\":", c->trees)); TRY(json_field(w, ",\"lambda\":", c->lambda)); TRY(json_field(w, ",\"warning\":", c->warning)); TRY(json_field(w, ",\"drift\":", c->drift));
    TRY(json_count(w, ",\"clock\":", c->clock)); TRY(json_count(w, ",\"seed\":", c->seed)); TRY(literal(w, "},\"members\":["));
    for (i = 0; i < f->count; ++i) {
        const gf_hoeffding_member *m = &f->members[i];
        TRY(literal(w, i ? ",{\"tree\":" : "{\"tree\":")); TRY(tree_write(w, &m->tree, labels, label_count));
        if (m->has_background) { TRY(literal(w, ",\"background\":")); TRY(tree_write(w, &m->background, labels, label_count)); }
        TRY(literal(w, ",\"warning\":")); TRY(adwin_write(w, &m->warning));
        if (c->drift > 0) { TRY(literal(w, ",\"drift\":")); TRY(adwin_write(w, &m->drift)); }
        TRY(json_field(w, ",\"error\":", m->error)); TRY(json_count(w, ",\"seen\":", m->seen));
        if (m->pending) TRY(literal(w, ",\"pending\":true"));
        TRY(json_field(w, ",\"background_error\":", m->background_error)); TRY(json_field(w, ",\"tree_error\":", m->tree_error)); TRY(json_count(w, ",\"background_seen\":", m->background_seen)); TRY(literal(w, "}"));
    }
    TRY(json_count(w, "],\"samples\":", f->samples)); TRY(json_count(w, ",\"replaced\":", f->replaced)); TRY(literal(w, ",\"random\":")); TRY(json_random(w, &f->random));
    return literal(w, "}}\n");
}
gf_status gf_hoeffding_forest_json_size(const gf_hoeffding_forest *f, const gf_label *labels, size_t n, size_t *size) {
    json_writer w = {NULL, 0}; gf_status status;
    if (!size) return GF_INVALID_ARGUMENT;
    TRY(forest_write(&w, f, labels, n)); *size = w.count; return GF_OK;
}
gf_status gf_hoeffding_forest_json_write(const gf_hoeffding_forest *f, const gf_label *labels, size_t n, char *output, size_t capacity, size_t *written) {
    json_writer w; size_t size; gf_status status;
    if (!output || !written) return GF_INVALID_ARGUMENT;
    TRY(gf_hoeffding_forest_json_size(f, labels, n, &size)); if (capacity < size) return GF_BUFFER_TOO_SMALL;
    w.out = output; w.count = 0; TRY(forest_write(&w, f, labels, n)); *written = w.count; return GF_OK;
}

/* Steps through the elements of an array; GF_END after the last one. */
typedef struct { json_reader at; int started; } json_items;
static gf_status items_open(const json_reader *object, const char *key, json_items *items) {
    gf_status status = json_find(object, key, &items->at); items->started = 0;
    if (status != GF_OK) return status;
    return take(&items->at, '[') ? GF_OK : GF_INVALID_FORMAT;
}
static gf_status items_next(json_items *items, json_reader *element) {
    gf_status status;
    if (take(&items->at, ']')) return GF_END;
    if (items->started && !take(&items->at, ',')) return GF_INVALID_FORMAT;
    items->started = 1; ws(&items->at); *element = items->at; status = skip(&items->at, 0); return status;
}
static gf_status get_size(const json_reader *o, const char *key, size_t *out) { return json_get_size(o, key, out); }
static gf_status config_read(const json_reader *o, gf_hoeffding_config *c, size_t *labels) {
    json_reader at; json_items items; char task[24]; size_t n = 0, mode = 0; gf_status status;
    memset(c, 0, sizeof *c); NEED(json_find(o, "task", &at));
    if (!string(&at, task, sizeof task, NULL)) return GF_INVALID_FORMAT;
    if (!strcmp(task, "classification")) c->task = GF_HOEFFDING_CLASSIFICATION; else if (!strcmp(task, "regression")) c->task = GF_HOEFFDING_REGRESSION; else return GF_INVALID_FORMAT;
    status = items_open(o, "labels", &items);
    if (status == GF_OK) { while ((status = items_next(&items, &at)) == GF_OK) { if (at.s[at.pos] != '"') return GF_INVALID_FORMAT; ++n; } }
    if (status != GF_END) return status;
    NEED(get_size(o, "inputs", &c->features)); NEED(get_size(o, "grace", &c->grace)); NEED(get_size(o, "bins", &c->bins)); NEED(get_size(o, "max_depth", &c->max_depth)); NEED(get_size(o, "max_leaves", &c->max_leaves));
    NEED(json_get_number(o, "delta", &c->delta)); NEED(json_get_number(o, "tie", &c->tie)); NEED(json_get_number(o, "min_branch", &c->min_branch)); NEED(json_get_number(o, "learning_rate", &c->learning_rate));
    MAY(get_size(o, "leaves", &mode)); MAY(get_size(o, "features", &c->split_features)); NEED(json_get_uint64(o, "seed", &c->seed));
    if (mode > 2) return GF_INVALID_FORMAT;
    c->leaf_mode = (gf_hoeffding_leaf_mode)mode; c->classes = c->task == GF_HOEFFDING_CLASSIFICATION ? n : 0; *labels = n;
    return gf_hoeffding_config_defaults(c) == GF_OK && (c->classes || !n) ? GF_OK : GF_INVALID_FORMAT;
}
gf_status gf_hoeffding_forest_json_config(const char *json, size_t length, gf_hoeffding_forest_config *config, size_t *label_count) {
    json_reader data, o, tree; gf_hoeffding_forest_config c; size_t n; gf_status status;
    if (!json || !config || !label_count) return GF_INVALID_ARGUMENT;
    memset(&c, 0, sizeof c); TRY(json_open(json, length, "forest", &data)); NEED(json_find(&data, "config", &o)); NEED(json_find(&o, "tree", &tree)); TRY(config_read(&tree, &c.tree, &n));
    NEED(get_size(&o, "trees", &c.trees)); NEED(json_get_number(&o, "lambda", &c.lambda)); NEED(json_get_number(&o, "warning", &c.warning)); NEED(json_get_number(&o, "drift", &c.drift));
    MAY(json_get_uint64(&o, "clock", &c.clock)); NEED(json_get_uint64(&o, "seed", &c.seed));
    if (gf_hoeffding_forest_defaults(&c) != GF_OK) return GF_INVALID_FORMAT;
    *config = c; *label_count = n; return GF_OK;
}
static gf_status moments_read(const json_reader *o, gf_hoeffding_moments *m) {
    gf_status status; NEED(json_get_number(o, "w", &m->weight)); NEED(json_get_number(o, "mean", &m->mean)); NEED(json_get_number(o, "m2", &m->m2)); return m->weight >= 0 && m->m2 >= 0 ? GF_OK : GF_INVALID_FORMAT;
}
static int increasing(const double *v, size_t n) { size_t i; for (i = 1; i < n; ++i) if (v[i] < v[i-1]) return 0; return 1; }
static gf_status leaf_read(const json_reader *o, gf_hoeffding_tree *t, gf_hoeffding_leaf *l) {
    int classes = t->config.task == GF_HOEFFDING_CLASSIFICATION; size_t stride = classes ? t->config.classes : 3, limit = t->config.split_features ? t->config.split_features : t->config.features, n; json_items items; json_reader h; gf_status status;
    NEED(get_size(o, "count", &l->count)); NEED(get_size(o, "seen", &l->since_split)); NEED(json_get_number(o, "mean_error", &l->mean_error)); NEED(json_get_number(o, "model_error", &l->model_error));
    memset(l->stats, 0, stride*sizeof(double)); memset(l->weights, 0, t->config.features*sizeof(double)); l->bias = 0; l->histogram_count = 0;
    if (classes) NEED(json_get_array(o, "classes", l->stats, stride));
    else { MAY(json_get_number(o, "n", &l->stats[0])); MAY(json_get_number(o, "sum", &l->stats[1])); MAY(json_get_number(o, "sum_sq", &l->stats[2])); NEED(json_get_array(o, "w", l->weights, t->config.features)); MAY(json_get_number(o, "b", &l->bias)); }
    status = items_open(o, "hists", &items); if (status == GF_END) return GF_OK;
    if (status != GF_OK) return status;
    while ((status = items_next(&items, &h)) == GF_OK) {
        gf_hoeffding_histogram *g; json_reader at; int flag = 0;
        if (l->histogram_count == limit) return GF_INVALID_FORMAT;
        g = &l->histograms[l->histogram_count++]; NEED(get_size(&h, "feature", &g->feature)); if (g->feature >= t->config.features) return GF_INVALID_FORMAT;
        NEED(json_find(&h, "edges", &at)); n = 0;
        if (!json_null(&at)) { status = array(&at, g->edges, t->config.bins-1, &n); if (status != GF_OK) return status == GF_BUFFER_TOO_SMALL ? GF_INVALID_FORMAT : status; }
        g->edge_count = n; if (!increasing(g->edges, n)) return GF_INVALID_FORMAT;
        status = json_find(&h, "discrete", &at); if (status == GF_OK) TRY(boolean(&at, &flag)); else if (status != GF_END) return status;
        g->discrete = flag; memset(g->counts, 0, t->config.bins*stride*sizeof(double)); memset(g->totals, 0, stride*sizeof(double));
        NEED(json_get_array(&h, "counts", g->counts, (n+1)*stride)); if (classes) NEED(json_get_array(&h, "totals", g->totals, stride));
        g->min = INFINITY; g->max = -INFINITY; status = json_get_number(&h, "min", &g->min);
        if (status == GF_OK) NEED(json_get_number(&h, "max", &g->max)); else if (status != GF_END) return status;
    }
    return status == GF_END ? GF_OK : status;
}
static gf_status node_read(const json_reader *o, gf_hoeffding_tree *t, size_t index, size_t depth) {
    json_reader at; size_t left; gf_status status;
    if (depth > t->config.max_depth) return GF_INVALID_FORMAT;
    memset(&t->nodes[index], 0, sizeof *t->nodes); t->nodes[index].depth = depth; status = json_find(o, "leaf", &at);
    if (status == GF_OK) {
        if (t->leaf_count >= t->config.max_leaves) return GF_INVALID_FORMAT;
        t->nodes[index].leaf = t->leaf_count; return leaf_read(&at, t, &t->leaves[t->leaf_count++]);
    }
    if (status != GF_END) return status;
    NEED(get_size(o, "feature", &t->nodes[index].feature)); NEED(json_get_number(o, "threshold", &t->nodes[index].threshold));
    if (t->nodes[index].feature >= t->config.features || t->node_count+2 > 2*t->config.max_leaves-1) return GF_INVALID_FORMAT;
    left = t->node_count; t->node_count += 2; t->nodes[index].left = left; t->nodes[index].right = left+1; t->nodes[index].leaf = GF_HOEFFDING_SPLIT;
    NEED(json_find(o, "left", &at)); TRY(node_read(&at, t, left, depth+1)); NEED(json_find(o, "right", &at)); return node_read(&at, t, left+1, depth+1);
}
static gf_status tree_read(const json_reader *o, gf_hoeffding_tree *t) {
    gf_hoeffding_config c; json_reader at; json_items items; size_t n, labels, i = 0, d = t->config.features, w = t->config.bins-1; gf_status status;
    NEED(json_find(o, "config", &at)); TRY(config_read(&at, &c, &labels));
    if (c.task != t->config.task || c.features != d || c.classes != t->config.classes || c.bins != t->config.bins || c.max_leaves != t->config.max_leaves || c.grace != t->config.grace || c.split_features != t->config.split_features) return GF_INVALID_FORMAT;
    t->config = c; t->node_count = 1; t->leaf_count = 0; NEED(json_find(o, "root", &at)); TRY(node_read(&at, t, 0, 0)); t->spare_leaf = t->leaf_count++;
    NEED(json_get_uint64(o, "samples", &t->samples)); NEED(json_find(o, "target", &at)); TRY(moments_read(&at, &t->target));
    NEED(items_open(o, "inputs", &items)); while ((status = items_next(&items, &at)) == GF_OK) { if (i == d) return GF_INVALID_FORMAT; TRY(moments_read(&at, &t->inputs[i++])); }
    if (status != GF_END) return status;
    if (i != d) return GF_INVALID_FORMAT;
    status = items_open(o, "edges", &items); t->has_edges = status == GF_OK;
    if (status == GF_OK) {
        for (i = 0; (status = items_next(&items, &at)) == GF_OK; ++i) {
            if (i == d) return GF_INVALID_FORMAT;
            n = 0; if (!json_null(&at)) { status = array(&at, t->edges+i*w, w, &n); if (status != GF_OK) return status == GF_BUFFER_TOO_SMALL ? GF_INVALID_FORMAT : status; }
            if (!increasing(t->edges+i*w, n)) return GF_INVALID_FORMAT;
            t->edge_counts[i] = n; t->discrete[i] = 0;
        }
        if (status != GF_END) return status;
        if (i != d) return GF_INVALID_FORMAT;
        NEED(items_open(o, "discrete", &items));
        for (i = 0; (status = items_next(&items, &at)) == GF_OK; ++i) { int flag; if (i == d) return GF_INVALID_FORMAT; TRY(boolean(&at, &flag)); t->discrete[i] = (size_t)flag; }
        if (i != d) return GF_INVALID_FORMAT;
    }
    if (status != GF_END) return status;
    t->buffer_count = 0; status = items_open(o, "buffer", &items);
    if (status == GF_OK) while ((status = items_next(&items, &at)) == GF_OK) {
        double *s = t->buffer+t->buffer_count*(d+3); size_t cls;
        if (t->has_edges || ++t->buffer_count > t->config.grace) return GF_INVALID_FORMAT;
        NEED(json_get_array(&at, "x", s, d)); NEED(get_size(&at, "class", &cls)); NEED(json_get_number(&at, "y", &s[d+1])); NEED(json_get_number(&at, "weight", &s[d+2]));
        if ((c.classes && cls >= c.classes) || !(s[d+2] > 0)) return GF_INVALID_FORMAT;
        s[d] = (double)cls;
    }
    if (status != GF_END) return status;
    NEED(json_get_random(o, "random", &t->random)); return GF_OK;
}
static gf_status adwin_read(const json_reader *o, gf_adwin *a) {
    double delta; uint64_t window = 5, clock = 1; size_t buckets = 5, level = 0; json_items levels, items; json_reader at, b; uint64_t width = 0; gf_status status;
    NEED(json_get_number(o, "delta", &delta)); MAY(json_get_uint64(o, "min_window", &window)); MAY(get_size(o, "max_buckets", &buckets)); MAY(json_get_uint64(o, "clock", &clock));
    /* zero means not used yet: the defaults apply */
    if (gf_adwin_init(a, delta, window ? window : 5, buckets ? buckets : 5, clock ? clock : 1) != GF_OK) return GF_INVALID_FORMAT;
    NEED(json_find(o, "levels", &at)); if (json_null(&at)) return GF_OK;
    NEED(items_open(o, "levels", &levels));
    for (; (status = items_next(&levels, &at)) == GF_OK; ++level) {
        if (level == GF_ADWIN_LEVELS) return GF_INVALID_FORMAT;
        items.at = at; items.started = 0; if (!take(&items.at, '[')) return GF_INVALID_FORMAT;
        while ((status = items_next(&items, &b)) == GF_OK) {
            gf_adwin_bucket *q; if (a->lengths[level] == a->max_buckets) return GF_INVALID_FORMAT;
            q = &a->buckets[level][a->lengths[level]++]; NEED(json_get_uint64(&b, "count", &q->count)); NEED(json_get_number(&b, "total", &q->total)); NEED(json_get_number(&b, "variance", &q->variance));
            if (level > 62 || q->count != UINT64_C(1) << level) return GF_INVALID_FORMAT;
            width += q->count;
        }
        if (status != GF_END) return status;
    }
    if (status != GF_END) return status;
    a->level_count = level; NEED(json_get_uint64(o, "width", &a->width)); NEED(json_get_number(o, "total", &a->total)); NEED(json_get_number(o, "variance", &a->variance));
    NEED(json_get_uint64(o, "ticks", &a->ticks)); NEED(json_get_number(o, "change", &a->change)); a->ticks %= a->clock; return a->width == width ? GF_OK : GF_INVALID_FORMAT;
}
gf_status gf_hoeffding_forest_json_read(const char *json, size_t length, gf_hoeffding_forest *forest, gf_hoeffding_member *members, size_t member_count,
                                        const gf_hoeffding_storage *storage, gf_label *labels, size_t label_capacity, char *text, size_t text_capacity) {
    gf_hoeffding_forest_config c; gf_hoeffding_forest f; json_reader data, at, o; json_items items; size_t n, i = 0, used = 0; gf_status status;
    if (!forest) return GF_INVALID_ARGUMENT;
    TRY(gf_hoeffding_forest_json_config(json, length, &c, &n)); if (n && (!labels || !text)) return GF_INVALID_ARGUMENT;
    if (label_capacity < n) return GF_BUFFER_TOO_SMALL;
    TRY(gf_hoeffding_forest_init(&f, &c, members, member_count, storage)); TRY(json_open(json, length, "forest", &data)); NEED(json_find(&data, "config", &at)); NEED(json_find(&at, "tree", &o));
    if (n) { NEED(items_open(&o, "labels", &items)); while ((status = items_next(&items, &at)) == GF_OK) { size_t size; TRY(label_string(&at, text+used, text_capacity-used, &size)); labels[i].data = text+used; labels[i++].length = size; used += size; } if (status != GF_END) return status; }
    i = 0; NEED(items_open(&data, "members", &items));
    while ((status = items_next(&items, &o)) == GF_OK) {
        gf_hoeffding_member *m; int flag = 0;
        if (i == f.count) return GF_INVALID_FORMAT;
        m = &members[i++]; NEED(json_find(&o, "tree", &at)); TRY(tree_read(&at, &m->tree)); status = json_find(&o, "background", &at); m->has_background = status == GF_OK;
        if (status == GF_OK) TRY(tree_read(&at, &m->background)); else if (status != GF_END) return status;
        NEED(json_find(&o, "warning", &at)); TRY(adwin_read(&at, &m->warning)); if (c.drift > 0) { NEED(json_find(&o, "drift", &at)); TRY(adwin_read(&at, &m->drift)); }
        NEED(json_get_number(&o, "error", &m->error)); NEED(json_get_uint64(&o, "seen", &m->seen)); status = json_find(&o, "pending", &at); if (status == GF_OK) TRY(boolean(&at, &flag)); else if (status != GF_END) return status;
        m->pending = flag; MAY(json_get_number(&o, "background_error", &m->background_error)); MAY(json_get_number(&o, "tree_error", &m->tree_error)); MAY(json_get_uint64(&o, "background_seen", &m->background_seen));
    }
    if (status != GF_END) return status;
    if (i != f.count) return GF_INVALID_FORMAT;
    NEED(json_get_uint64(&data, "samples", &f.samples)); NEED(json_get_uint64(&data, "replaced", &f.replaced)); NEED(json_get_random(&data, "random", &f.random)); *forest = f; return GF_OK;
}

static gf_status detector_write(json_writer *w, const gf_hst *d) {
    size_t n; gf_status status;
    if (!d || !d->dimensions || !d->windows[0]) return GF_INVALID_ARGUMENT;
    n = d->dimensions; TRY(json_count(w, "{\"kind\":\"anomaly\",\"version\":2,\"data\":{\"trees\":", d->config.trees)); TRY(json_count(w, ",\"depth\":", d->config.depth)); TRY(json_count(w, ",\"window\":", d->config.window));
    TRY(json_field(w, ",\"share\":", d->config.share)); TRY(json_count(w, ",\"seed\":", d->config.seed)); TRY(json_count(w, ",\"dims\":", n));
    if (d->ready) { TRY(json_count(w, ",\"builds\":", d->builds)); TRY(json_values(w, ",\"lo\":", d->low, n)); TRY(json_values(w, ",\"hi\":", d->high, n)); TRY(json_values(w, ",\"reference\":", d->windows[1-d->current_window], d->config.window*n)); }
    if (d->current_count) TRY(json_values(w, ",\"current\":", d->windows[d->current_window], d->current_count*n));
    TRY(json_count(w, ",\"seen\":", d->seen)); return literal(w, "}}\n");
}
gf_status gf_hst_json_size(const gf_hst *detector, size_t *size) {
    json_writer w = {NULL, 0}; gf_status status; if (!size) return GF_INVALID_ARGUMENT; TRY(detector_write(&w, detector)); *size = w.count; return GF_OK;
}
gf_status gf_hst_json_write(const gf_hst *detector, char *output, size_t capacity, size_t *written) {
    json_writer w; size_t size; gf_status status; if (!output || !written) return GF_INVALID_ARGUMENT;
    TRY(gf_hst_json_size(detector, &size)); if (capacity < size) return GF_BUFFER_TOO_SMALL; w.out = output; w.count = 0; TRY(detector_write(&w, detector)); *written = w.count; return GF_OK;
}
gf_status gf_hst_json_config(const char *json, size_t length, gf_hst_config *config, size_t *dimensions) {
    json_reader d; gf_hst_config c; size_t n, a, b, e; gf_status status; if (!json || !config || !dimensions) return GF_INVALID_ARGUMENT;
    TRY(json_open(json, length, "anomaly", &d)); NEED(get_size(&d, "trees", &c.trees)); NEED(get_size(&d, "depth", &c.depth)); NEED(get_size(&d, "window", &c.window)); NEED(json_get_number(&d, "share", &c.share)); NEED(json_get_uint64(&d, "seed", &c.seed)); NEED(get_size(&d, "dims", &n));
    if (!c.trees || !c.depth || !c.window || !c.share || !c.seed || gf_hst_workspace(n, &c, &a, &b, &e) != GF_OK) return GF_INVALID_FORMAT;
    *config = c; *dimensions = n; return GF_OK;
}
gf_status gf_hst_json_read(const char *json, size_t length, gf_hst *detector, double *storage, size_t storage_count, uint32_t *dims, size_t dim_count, uint32_t *mass, size_t mass_count) {
    json_reader d, at; gf_hst_config c; gf_hst h; size_t n, used = 0, i; gf_status status; if (!detector) return GF_INVALID_ARGUMENT;
    TRY(gf_hst_json_config(json, length, &c, &n)); TRY(gf_hst_init(&h, n, &c, storage, storage_count, dims, dim_count, mass, mass_count)); TRY(json_open(json, length, "anomaly", &d));
    status = json_find(&d, "reference", &at);
    if (status == GF_OK) {
        uint64_t builds; NEED(json_get_array(&d, "lo", h.low, n)); NEED(json_get_array(&d, "hi", h.high, n)); NEED(json_get_array(&d, "reference", h.windows[0], c.window*n)); NEED(json_get_uint64(&d, "builds", &builds));
        for (i = 0; i < n; ++i) if (h.low[i] > h.high[i]) return GF_INVALID_FORMAT;
        if (!builds) return GF_INVALID_FORMAT;
        TRY(gf_hst_restore(&h, builds));
    } else if (status != GF_END) return status;
    status = json_find(&d, "current", &at);
    if (status == GF_OK) { if (!json_null(&at)) { status = array(&at, h.windows[h.current_window], c.window*n, &used); if (status != GF_OK) return status == GF_BUFFER_TOO_SMALL ? GF_INVALID_FORMAT : status; } } else if (status != GF_END) return status;
    if (used%n || used >= c.window*n) return GF_INVALID_FORMAT;
    h.current_count = used/n; NEED(json_get_uint64(&d, "seen", &h.seen)); if (h.seen < h.current_count+(h.ready ? c.window : 0)) return GF_INVALID_FORMAT;
    *detector = h; return GF_OK;
}
