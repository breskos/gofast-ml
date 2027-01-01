/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/hoeffding.h"
#include <math.h>
#include <string.h>

static size_t stride_of(const gf_hoeffding_config *c) { return c->task == GF_HOEFFDING_CLASSIFICATION ? c->classes : 3; }
static size_t outputs_of(const gf_hoeffding_config *c) { return c->task == GF_HOEFFDING_CLASSIFICATION ? c->classes : 1; }
static size_t histograms_of(const gf_hoeffding_config *c) { return c->split_features ? c->split_features : c->features; }

gf_status gf_hoeffding_config_defaults(gf_hoeffding_config *c) {
    if (!c) return GF_INVALID_ARGUMENT;
    if (!c->grace) c->grace = 200;
    if (!c->bins) c->bins = 32;
    if (!c->max_depth) c->max_depth = 20;
    if (!c->max_leaves) c->max_leaves = 1000;
    if (!c->delta) c->delta = 1e-7;
    if (!c->tie) c->tie = .05;
    if (!c->min_branch) c->min_branch = .01;
    if (!c->learning_rate) c->learning_rate = .1;
    if (!c->features || c->features > 1000000 || c->split_features > c->features ||
        (c->task != GF_HOEFFDING_CLASSIFICATION && c->task != GF_HOEFFDING_REGRESSION) ||
        (c->task == GF_HOEFFDING_CLASSIFICATION && (c->classes < 2 || c->classes > 100000)) ||
        c->bins < 2 || c->bins > 4096 || c->max_depth > 1000 ||
        c->leaf_mode < GF_HOEFFDING_ADAPTIVE || c->leaf_mode > GF_HOEFFDING_MODEL ||
        !(c->delta > 0 && c->delta < 1) || !(c->tie > 0 && c->tie < 1) ||
        !(c->min_branch > 0 && c->min_branch < .5) || !(c->learning_rate > 0 && c->learning_rate <= 10))
        return GF_INVALID_ARGUMENT;
    return GF_OK;
}
static int multiply(size_t a, size_t b, size_t *out) { if (b && a > SIZE_MAX/b) return 0; *out = a*b; return 1; }
static int add(size_t a, size_t b, size_t *out) { if (a > SIZE_MAX-b) return 0; *out = a+b; return 1; }
/* Doubles of one leaf and of the working memory. */
static int sizes(const gf_hoeffding_config *c, size_t *histogram, size_t *leaf, size_t *work) {
    size_t stride = stride_of(c), x;
    if (!multiply(c->bins, stride, &x) || !add(x, c->bins-1+stride, histogram)) return 0;
    if (!multiply(*histogram, histograms_of(c), &x) || !add(x, stride+c->features, leaf)) return 0;
    return add(3*c->bins+3*stride, c->grace, work);
}
gf_status gf_hoeffding_tree_requirements(const gf_hoeffding_config *config, gf_hoeffding_storage *out) {
    gf_hoeffding_config c; gf_hoeffding_storage s; size_t histogram, leaf, work, x, y; gf_status status;
    if (!config || !out) return GF_INVALID_ARGUMENT;
    c = *config; status = gf_hoeffding_config_defaults(&c); if (status != GF_OK) return status;
    memset(&s, 0, sizeof s);
    if (c.max_leaves > SIZE_MAX/2-1 || !sizes(&c, &histogram, &leaf, &work)) return GF_OVERFLOW;
    s.node_count = 2*c.max_leaves-1;
    s.leaf_count = c.max_leaves+1; /* a split needs its parent and both children */
    if (!multiply(s.leaf_count, histograms_of(&c), &s.histogram_count) || !multiply(s.leaf_count, leaf, &x) ||
        !multiply(c.grace, c.features+3, &y) || !add(x, y, &x) ||
        !add(x, 3*c.features+c.features*(c.bins-1)+work, &s.double_count)) return GF_OVERFLOW;
    s.index_count = 3*c.features;
    if (s.node_count > SIZE_MAX/sizeof(gf_hoeffding_node) || s.leaf_count > SIZE_MAX/sizeof(gf_hoeffding_leaf) ||
        s.histogram_count > SIZE_MAX/sizeof(gf_hoeffding_histogram) || s.double_count > SIZE_MAX/sizeof(double))
        return GF_OVERFLOW;
    *out = s; return GF_OK;
}

/* Every leaf slot owns a fixed part of the arrays. */
static void leaf_clear(gf_hoeffding_tree *t, size_t slot) {
    gf_hoeffding_leaf *l = &t->leaves[slot]; size_t stride = stride_of(&t->config);
    l->count = l->since_split = l->histogram_count = 0; l->mean_error = l->model_error = l->bias = 0;
    memset(l->stats, 0, stride*sizeof(double)); memset(l->weights, 0, t->config.features*sizeof(double));
}
static void tree_reset(gf_hoeffding_tree *t, uint64_t seed) {
    t->config.seed = seed; gf_random_init(&t->random, seed);
    memset(t->inputs, 0, t->config.features*sizeof(*t->inputs)); memset(&t->target, 0, sizeof t->target);
    t->has_edges = 0; t->buffer_count = 0; t->samples = 0;
    t->node_count = 1; t->leaf_count = 2; t->spare_leaf = 1; /* slot 0 is the root, 1 the spare */
    memset(&t->nodes[0], 0, sizeof t->nodes[0]); leaf_clear(t, 0);
}
gf_status gf_hoeffding_tree_init(gf_hoeffding_tree *tree, const gf_hoeffding_config *config, const gf_hoeffding_storage *s) {
    gf_hoeffding_tree t; gf_hoeffding_storage need; size_t histogram, leaf, work, i, j, stride, count; double *at; gf_status status;
    if (!tree || !config || !s) return GF_INVALID_ARGUMENT;
    status = gf_hoeffding_tree_requirements(config, &need); if (status != GF_OK) return status;
    if (!s->nodes || !s->leaves || !s->histograms || !s->doubles || !s->indices) return GF_INVALID_ARGUMENT;
    if (s->node_count < need.node_count || s->leaf_count < need.leaf_count || s->histogram_count < need.histogram_count ||
        s->double_count < need.double_count || s->index_count < need.index_count) return GF_BUFFER_TOO_SMALL;
    memset(&t, 0, sizeof t); t.config = *config; (void)gf_hoeffding_config_defaults(&t.config);
    (void)sizes(&t.config, &histogram, &leaf, &work); stride = stride_of(&t.config); count = histograms_of(&t.config);
    t.nodes = s->nodes; t.leaves = s->leaves; at = s->doubles;
    for (i = 0; i < need.leaf_count; ++i) {
        gf_hoeffding_leaf *l = &t.leaves[i]; memset(l, 0, sizeof *l);
        l->stats = at; at += stride; l->weights = at; at += t.config.features; l->histograms = s->histograms+i*count;
        for (j = 0; j < count; ++j) {
            gf_hoeffding_histogram *h = &l->histograms[j]; memset(h, 0, sizeof *h);
            h->edges = at; at += t.config.bins-1; h->totals = at; at += stride; h->counts = at; at += t.config.bins*stride;
        }
    }
    t.inputs = (gf_hoeffding_moments *)(void *)at; at += 3*t.config.features;
    t.edges = at; at += t.config.features*(t.config.bins-1);
    t.buffer = at; at += t.config.grace*(t.config.features+3); t.work = at;
    t.edge_counts = s->indices; t.discrete = t.edge_counts+t.config.features; t.order = t.discrete+t.config.features;
    tree_reset(&t, t.config.seed); *tree = t; return GF_OK;
}

static void moments_add(gf_hoeffding_moments *m, double x, double w) {
    double d;
    m->weight += w; d = x-m->mean; m->mean += w/m->weight*d; m->m2 += w*d*(x-m->mean);
}
static double deviation(const gf_hoeffding_moments *m) { return m->weight <= 1 || m->m2 <= 0 ? 1 : sqrt(m->m2/m->weight); }
static double standardized(const gf_hoeffding_tree *t, const double *x, size_t j) {
    return fmax(-5, fmin(5, (x[j]-t->inputs[j].mean)/deviation(&t->inputs[j])));
}
static size_t bin_of(const gf_hoeffding_histogram *h, double x) {
    size_t lo = 0, hi = h->edge_count;
    while (lo < hi) { size_t mid = lo+(hi-lo)/2; if (h->edges[mid] < x) lo = mid+1; else hi = mid; }
    return lo;
}
static void histogram_add(const gf_hoeffding_config *c, gf_hoeffding_histogram *h, double x, size_t cls, double y, double w) {
    size_t b = bin_of(h, x);
    h->min = fmin(h->min, x); h->max = fmax(h->max, x);
    if (c->task == GF_HOEFFDING_CLASSIFICATION) { h->counts[b*c->classes+cls] += w; h->totals[cls] += w; }
    else { h->counts[b*3] += w; h->counts[b*3+1] += w*y; h->counts[b*3+2] += w*y*y; }
}
static void sift(double *a, size_t root, size_t n) {
    while (root < n/2) {
        size_t child = root*2+1; double tmp;
        if (child+1 < n && a[child] < a[child+1]) ++child;
        if (a[root] >= a[child]) break;
        tmp = a[root]; a[root] = a[child]; a[child] = tmp; root = child;
    }
}
static void sort(double *a, size_t n) {
    size_t i;
    for (i = n/2; i > 0; --i) sift(a, i-1, n);
    for (i = n; i > 1; --i) { double tmp = a[0]; a[0] = a[i-1]; a[i-1] = tmp; sift(a, 0, i-1); }
}
/* At most bins-1 edges that split sorted values into bins of equal size, or
 * halfway between the values if there are few. */
static size_t quantile_edges(double *v, size_t n, size_t bins, double *edges, size_t *discrete) {
    size_t i, distinct = 1, count = 0;
    sort(v, n);
    for (i = 1; i < n; ++i) distinct += v[i] != v[i-1];
    *discrete = distinct <= bins;
    if (*discrete) {
        for (i = 1; i < n; ++i) if (v[i] != v[i-1]) edges[count++] = v[i-1]+(v[i]-v[i-1])/2;
        return count;
    }
    for (i = 1; i < bins; ++i) {
        double e = v[i*n/bins];
        if (e < v[n-1] && (!count || e > edges[count-1])) edges[count++] = e;
    }
    return count;
}
/* The edges of a child: discrete ones are kept, continuous ones spread so that
 * the bins hold equal weight, taking the parent's bins as uniform. cut is
 * SIZE_MAX for a feature that was not split. segments needs 3*bins doubles. */
static size_t child_edges(const gf_hoeffding_histogram *h, size_t cut, int left, size_t bins, size_t stride,
                          int classification, double *segments, double *edges) {
    size_t from = 0, to = h->edge_count, b, c, i, n = 0, k = 0, count = 0; double total = 0, before = 0;
    if (cut != SIZE_MAX) { if (left) to = cut; else from = cut+1; }
    if (h->discrete) { for (b = from; b < to; ++b) edges[count++] = h->edges[b]; return count; }
    for (b = from; b <= to; ++b) {
        double lo = h->min, hi = h->max, w = 0;
        if (b) lo = fmax(lo, h->edges[b-1]);
        if (b < h->edge_count) hi = fmin(hi, h->edges[b]);
        for (c = 0; c < (classification ? stride : 1); ++c) w += h->counts[b*stride+c];
        if (hi < lo || w <= 0) continue;
        segments[3*n] = lo; segments[3*n+1] = hi; segments[3*n+2] = w; ++n; total += w;
    }
    if (total <= 0) return 0;
    for (i = 1; i < bins; ++i) {
        double target = total*(double)i/(double)bins, e; const double *s;
        while (k+1 < n && before+segments[3*k+2] < target) before += segments[3*k++ +2];
        s = segments+3*k; e = s[0]+(s[1]-s[0])*fmin(1, fmax(0, (target-before)/s[2]));
        if (!count || e > edges[count-1]) edges[count++] = e;
    }
    while (count && edges[count-1] >= segments[3*(n-1)+1]) --count;
    return count;
}
/* Features a new leaf considers, in increasing order. */
static size_t choose_features(gf_hoeffding_tree *t) {
    size_t n = t->config.features, k = histograms_of(&t->config), i, j;
    if (k == n) { for (i = 0; i < n; ++i) t->order[i] = i; return n; }
    gf_random_permutation(&t->random, t->order, n);
    for (i = 1; i < k; ++i) {
        size_t v = t->order[i];
        for (j = i; j && t->order[j-1] > v; --j) t->order[j] = t->order[j-1];
        t->order[j] = v;
    }
    return k;
}
static void add_histograms(gf_hoeffding_tree *t, gf_hoeffding_leaf *l, const gf_hoeffding_leaf *parent,
                           size_t split, size_t cut, int left) {
    size_t n = choose_features(t), i, j, bins = t->config.bins, stride = stride_of(&t->config);
    for (i = 0; i < n; ++i) {
        gf_hoeffding_histogram *h = &l->histograms[i]; const gf_hoeffding_histogram *from = NULL; size_t f = t->order[i];
        if (parent) for (j = 0; j < parent->histogram_count; ++j) if (parent->histograms[j].feature == f) { from = &parent->histograms[j]; break; }
        h->feature = f;
        if (from) {
            h->edge_count = child_edges(from, j == split ? cut : SIZE_MAX, left, bins, stride,
                                        t->config.task == GF_HOEFFDING_CLASSIFICATION, t->work, h->edges);
            h->discrete = from->discrete;
        } else {
            h->edge_count = t->edge_counts[f]; h->discrete = (int)t->discrete[f];
            memcpy(h->edges, t->edges+f*(bins-1), h->edge_count*sizeof(double));
        }
        h->min = INFINITY; h->max = -INFINITY;
        memset(h->counts, 0, bins*stride*sizeof(double)); memset(h->totals, 0, stride*sizeof(double));
    }
    l->histogram_count = n;
}
/* Sets the split candidates from the buffered samples and fills the root. */
static void fix_edges(gf_hoeffding_tree *t) {
    size_t d = t->config.features, i, j, k; gf_hoeffding_leaf *root = &t->leaves[t->nodes[0].leaf];
    for (j = 0; j < d; ++j) {
        for (i = 0; i < t->buffer_count; ++i) t->work[i] = t->buffer[i*(d+3)+j];
        t->edge_counts[j] = quantile_edges(t->work, t->buffer_count, t->config.bins, t->edges+j*(t->config.bins-1), &t->discrete[j]);
    }
    t->has_edges = 1; add_histograms(t, root, NULL, 0, 0, 0);
    for (i = 0; i < t->buffer_count; ++i) {
        const double *s = t->buffer+i*(d+3);
        for (k = 0; k < root->histogram_count; ++k)
            histogram_add(&t->config, &root->histograms[k], s[root->histograms[k].feature], (size_t)s[d], s[d+1], s[d+2]);
    }
    t->buffer_count = 0;
}
static void normalize(double *p, size_t n) {
    size_t i; double sum = 0;
    for (i = 0; i < n; ++i) sum += p[i];
    for (i = 0; i < n; ++i) p[i] = sum > 0 ? p[i]/sum : 1/(double)n;
}
static size_t argmax(const double *p, size_t n) { size_t i, best = 0; for (i = 1; i < n; ++i) if (p[i] > p[best]) best = i; return best; }
/* Naive Bayes on the bins of the leaf, with Laplace smoothing. */
static void naive_bayes(const gf_hoeffding_tree *t, const gf_hoeffding_leaf *l, const double *x, double *p) {
    size_t k = t->config.classes, c, i; double total = 0;
    for (c = 0; c < k; ++c) total += l->stats[c];
    for (c = 0; c < k; ++c) p[c] = (l->stats[c]+1)/(total+(double)k);
    for (i = 0; i < l->histogram_count; ++i) {
        const gf_hoeffding_histogram *h = &l->histograms[i]; size_t b = bin_of(h, x[h->feature]); double largest = 0;
        for (c = 0; c < k; ++c) { p[c] *= (h->counts[b*k+c]+1)/(h->totals[c]+(double)(h->edge_count+1)); largest = fmax(largest, p[c]); }
        if (largest < 1e-150) for (c = 0; c < k; ++c) p[c] /= largest;
    }
    normalize(p, k);
}
static double linear_model(const gf_hoeffding_tree *t, const gf_hoeffding_leaf *l, const double *x) {
    size_t j; double v = l->bias;
    for (j = 0; j < t->config.features; ++j) v += l->weights[j]*standardized(t, x, j);
    return v;
}
static void learn_leaf(gf_hoeffding_tree *t, gf_hoeffding_leaf *l, const double *x, size_t cls, double y, double w) {
    size_t j, k = t->config.classes;
    ++l->count; ++l->since_split;
    if (t->config.task == GF_HOEFFDING_CLASSIFICATION) {
        if (t->config.leaf_mode == GF_HOEFFDING_ADAPTIVE && l->count > 1) {
            if (argmax(l->stats, k) != cls) l->mean_error += w;
            if (l->histogram_count) { naive_bayes(t, l, x, t->work); if (argmax(t->work, k) != cls) l->model_error += w; }
        }
        l->stats[cls] += w;
    } else {
        double sd = deviation(&t->target), model = linear_model(t, l, x), norm = 1, step;
        if (t->config.leaf_mode == GF_HOEFFDING_ADAPTIVE) {
            double mean = l->stats[0] > 0 ? l->stats[1]/l->stats[0] : t->target.mean;
            l->mean_error = .995*l->mean_error+fabs(y-mean);
            l->model_error = .995*l->model_error+fabs(y-(t->target.mean+sd*model));
        }
        /* normalized least mean squares on the standardized values */
        for (j = 0; j < t->config.features; ++j) { double v = standardized(t, x, j); norm += v*v; }
        step = t->config.learning_rate*fmin(w, 1)*((y-t->target.mean)/sd-model)/norm;
        for (j = 0; j < t->config.features; ++j) l->weights[j] += step*standardized(t, x, j);
        l->bias += step; l->stats[0] += w; l->stats[1] += w*y; l->stats[2] += w*y*y;
    }
    for (j = 0; j < l->histogram_count; ++j) histogram_add(&t->config, &l->histograms[j], x[l->histograms[j].feature], cls, y, w);
}
/* log2 with exact results for powers of two, like the reference. */
static double log_2(double x) {
    int e; double f = frexp(x, &e);
    return f == .5 ? (double)(e-1) : log(f)*(1/.693147180559945309417232121458176568)+(double)e;
}
static double entropy(const double *w, size_t n, double *total) {
    size_t i; double sum = 0, h = 0;
    for (i = 0; i < n; ++i) sum += w[i];
    *total = sum > 0 ? sum : 0;
    if (sum > 0) for (i = 0; i < n; ++i) if (w[i] > 0) { double p = w[i]/sum; h -= p*log_2(p); }
    return h;
}
static double variance(double n, double s, double ss) { return fmax(0, ss/n-(s/n)*(s/n)); }
/* Best information gain or share of the variance removed. */
static int best_split(const gf_hoeffding_tree *t, const gf_hoeffding_histogram *h, size_t *cut, double *merit) {
    size_t i, c; int found = 0; double least = t->config.min_branch;
    *merit = -INFINITY;
    if (t->config.task == GF_HOEFFDING_CLASSIFICATION) {
        size_t k = t->config.classes; double *left = t->work, *right = left+k, n, parent = entropy(h->totals, k, &n);
        if (n <= 0) return 0;
        memset(left, 0, k*sizeof(double));
        for (i = 0; i < h->edge_count; ++i) {
            double hl, hr, nl, nr, m;
            for (c = 0; c < k; ++c) { left[c] += h->counts[i*k+c]; right[c] = h->totals[c]-left[c]; }
            hl = entropy(left, k, &nl); hr = entropy(right, k, &nr);
            if (nl < least*n || nr < least*n) continue;
            m = parent-(nl*hl+nr*hr)/n; if (m > *merit) { *merit = m; *cut = i; found = 1; }
        }
    } else {
        double n = 0, s = 0, ss = 0, nl = 0, sl = 0, ssl = 0, parent;
        for (i = 0; i <= h->edge_count; ++i) { n += h->counts[i*3]; s += h->counts[i*3+1]; ss += h->counts[i*3+2]; }
        if (n <= 0) return 0;
        parent = variance(n, s, ss); if (parent <= 1e-12*fmax(1, ss/n)) return 0;
        for (i = 0; i < h->edge_count; ++i) {
            double nr, m;
            nl += h->counts[i*3]; sl += h->counts[i*3+1]; ssl += h->counts[i*3+2]; nr = n-nl;
            if (nl < least*n || nr < least*n) continue;
            m = (parent-(nl*variance(nl, sl, ssl)+nr*variance(nr, s-sl, ss-ssl))/n)/parent;
            if (m > *merit) { *merit = m; *cut = i; found = 1; }
        }
    }
    return found;
}
static void try_split(gf_hoeffding_tree *t, size_t node) {
    size_t slot = t->nodes[node].leaf, i, b, c, side, cut = 0, best = 0, stride = stride_of(&t->config);
    gf_hoeffding_leaf *l = &t->leaves[slot]; gf_hoeffding_histogram *h; double merit = 0, second = 0, r, bound; int found = 0;
    for (i = 0; i < l->histogram_count; ++i) { /* not splitting has merit 0 */
        size_t at; double m;
        if (!best_split(t, &l->histograms[i], &at, &m)) continue;
        if (m > merit) { if (found) second = merit; merit = m; cut = at; best = i; found = 1; }
        else if (m > second) second = m;
    }
    if (!found) return;
    r = t->config.task == GF_HOEFFDING_CLASSIFICATION ? log_2((double)t->config.classes) : 1;
    bound = sqrt(r*r*log(1/t->config.delta)/(2*(double)l->count));
    if (merit-second <= bound && bound >= t->config.tie) return;
    h = &l->histograms[best];
    t->nodes[node].feature = h->feature; t->nodes[node].threshold = h->edges[cut];
    t->nodes[node].left = t->node_count; t->nodes[node].right = t->node_count+1; t->nodes[node].leaf = GF_HOEFFDING_SPLIT;
    for (side = 0; side < 2; ++side) {
        size_t target = side ? t->leaf_count++ : t->spare_leaf; gf_hoeffding_leaf *child = &t->leaves[target];
        gf_hoeffding_node *n = &t->nodes[t->node_count++];
        memset(n, 0, sizeof *n); n->depth = t->nodes[node].depth+1; n->leaf = target;
        leaf_clear(t, target); memcpy(child->weights, l->weights, t->config.features*sizeof(double)); child->bias = l->bias;
        for (b = 0; b <= h->edge_count; ++b) if ((b <= cut) == !side) for (c = 0; c < stride; ++c) child->stats[c] += h->counts[b*stride+c];
        child->mean_error = l->mean_error/2; child->model_error = l->model_error/2;
        add_histograms(t, child, l, best, cut, !side);
    }
    t->spare_leaf = slot;
}
static size_t find_node(const gf_hoeffding_tree *t, const double *x) {
    size_t n = 0;
    while (t->nodes[n].leaf == GF_HOEFFDING_SPLIT) n = x[t->nodes[n].feature] <= t->nodes[n].threshold ? t->nodes[n].left : t->nodes[n].right;
    return n;
}
static gf_status check_input(const gf_hoeffding_tree *t, const double *x, size_t n) {
    size_t i;
    if (!t || !t->nodes || !x) return GF_INVALID_ARGUMENT;
    if (n != t->config.features) return GF_DIMENSION_MISMATCH;
    for (i = 0; i < n; ++i) if (!isfinite(x[i])) return GF_INVALID_ARGUMENT;
    return GF_OK;
}
static gf_status check_sample(const gf_hoeffding_tree *t, const double *x, size_t n, size_t cls, double y, double w) {
    gf_status status = check_input(t, x, n); if (status != GF_OK) return status;
    return !isfinite(w) || w <= 0 || (t->config.task == GF_HOEFFDING_CLASSIFICATION ? cls >= t->config.classes : !isfinite(y))
        ? GF_INVALID_ARGUMENT : GF_OK;
}
static void learn(gf_hoeffding_tree *t, const double *x, size_t cls, double y, double w) {
    size_t j, d = t->config.features, node; gf_hoeffding_leaf *l;
    if (t->config.task == GF_HOEFFDING_CLASSIFICATION) y = 0; else cls = 0;
    ++t->samples;
    for (j = 0; j < d; ++j) moments_add(&t->inputs[j], x[j], w);
    if (t->config.task == GF_HOEFFDING_REGRESSION) moments_add(&t->target, y, w);
    node = find_node(t, x); l = &t->leaves[t->nodes[node].leaf]; learn_leaf(t, l, x, cls, y, w);
    if (!t->has_edges) {
        double *s = t->buffer+t->buffer_count++*(d+3);
        memcpy(s, x, d*sizeof(double)); s[d] = (double)cls; s[d+1] = y; s[d+2] = w;
        if (t->buffer_count >= t->config.grace) fix_edges(t);
        return;
    }
    if (l->since_split >= t->config.grace && t->nodes[node].depth < t->config.max_depth && gf_hoeffding_tree_leaves(t) < t->config.max_leaves) {
        l->since_split = 0; try_split(t, node);
    }
}
static void predict(const gf_hoeffding_tree *t, const double *x, double *out) {
    const gf_hoeffding_leaf *l = &t->leaves[t->nodes[find_node(t, x)].leaf];
    int model = t->config.leaf_mode == GF_HOEFFDING_MODEL || (t->config.leaf_mode == GF_HOEFFDING_ADAPTIVE && l->model_error < l->mean_error);
    if (t->config.task == GF_HOEFFDING_CLASSIFICATION) {
        if (model && l->histogram_count) { naive_bayes(t, l, x, out); return; }
        memcpy(out, l->stats, t->config.classes*sizeof(double)); normalize(out, t->config.classes);
    } else if (model) out[0] = t->target.mean+deviation(&t->target)*linear_model(t, l, x);
    else out[0] = l->stats[0] > 0 ? l->stats[1]/l->stats[0] : t->target.mean;
}
gf_status gf_hoeffding_tree_learn(gf_hoeffding_tree *t, const double *x, size_t n, size_t cls, double y, double w) {
    gf_status status = check_sample(t, x, n, cls, y, w); if (status != GF_OK) return status;
    learn(t, x, cls, y, w); return GF_OK;
}
gf_status gf_hoeffding_tree_predict(const gf_hoeffding_tree *t, const double *x, size_t n, double *out, size_t count) {
    gf_status status = check_input(t, x, n); if (status != GF_OK) return status;
    if (!out) return GF_INVALID_ARGUMENT;
    if (count != outputs_of(&t->config)) return GF_DIMENSION_MISMATCH;
    predict(t, x, out); return GF_OK;
}
size_t gf_hoeffding_tree_leaves(const gf_hoeffding_tree *t) { return t ? (t->node_count+1)/2 : 0; }
size_t gf_hoeffding_tree_depth(const gf_hoeffding_tree *t) {
    size_t i, depth = 0;
    if (t) for (i = 0; i < t->node_count; ++i) if (t->nodes[i].depth > depth) depth = t->nodes[i].depth;
    return depth;
}
static int same_config(const gf_hoeffding_config *a, const gf_hoeffding_config *b) {
    return a->task == b->task && a->features == b->features && a->classes == b->classes && a->grace == b->grace && a->bins == b->bins &&
        a->max_leaves == b->max_leaves && histograms_of(a) == histograms_of(b);
}
gf_status gf_hoeffding_tree_copy(gf_hoeffding_tree *d, const gf_hoeffding_tree *s) {
    size_t i, j, n, stride; gf_hoeffding_tree t;
    if (!d || !s || !d->nodes || !s->nodes) return GF_INVALID_ARGUMENT;
    if (!same_config(&d->config, &s->config)) return GF_DIMENSION_MISMATCH;
    if (d == s) return GF_OK;
    n = s->config.features; stride = stride_of(&s->config); t = *d;
    t.config = s->config; t.node_count = s->node_count; t.leaf_count = s->leaf_count; t.spare_leaf = s->spare_leaf; t.target = s->target;
    t.has_edges = s->has_edges; t.buffer_count = s->buffer_count; t.samples = s->samples; t.random = s->random;
    memcpy(t.nodes, s->nodes, s->node_count*sizeof(*t.nodes)); memcpy(t.inputs, s->inputs, n*sizeof(*t.inputs));
    memcpy(t.edges, s->edges, n*(s->config.bins-1)*sizeof(double));
    if (s->has_edges) { memcpy(t.edge_counts, s->edge_counts, n*sizeof(size_t)); memcpy(t.discrete, s->discrete, n*sizeof(size_t)); }
    memcpy(t.buffer, s->buffer, s->buffer_count*(n+3)*sizeof(double));
    for (i = 0; i < s->leaf_count; ++i) if (i != s->spare_leaf) {
        gf_hoeffding_leaf *a = &t.leaves[i]; const gf_hoeffding_leaf *b = &s->leaves[i];
        a->count = b->count; a->since_split = b->since_split; a->histogram_count = b->histogram_count;
        a->mean_error = b->mean_error; a->model_error = b->model_error; a->bias = b->bias;
        memcpy(a->stats, b->stats, stride*sizeof(double)); memcpy(a->weights, b->weights, n*sizeof(double));
        for (j = 0; j < b->histogram_count; ++j) {
            gf_hoeffding_histogram *g = &a->histograms[j]; const gf_hoeffding_histogram *h = &b->histograms[j];
            g->feature = h->feature; g->edge_count = h->edge_count; g->discrete = h->discrete; g->min = h->min; g->max = h->max;
            memcpy(g->edges, h->edges, h->edge_count*sizeof(double)); memcpy(g->totals, h->totals, stride*sizeof(double));
            memcpy(g->counts, h->counts, (h->edge_count+1)*stride*sizeof(double));
        }
    }
    *d = t; return GF_OK;
}

gf_status gf_hoeffding_forest_defaults(gf_hoeffding_forest_config *c) {
    if (!c) return GF_INVALID_ARGUMENT;
    if (!c->trees) c->trees = 10;
    if (!c->lambda) c->lambda = 6;
    if (!c->warning) c->warning = .01;
    if (!c->drift) c->drift = .001;
    if (!c->clock) c->clock = 1;
    if (!c->tree.split_features && c->tree.features <= 1000000) c->tree.split_features = (size_t)ceil(sqrt((double)c->tree.features));
    if (c->trees > 1000 || !(c->lambda > 0 && c->lambda <= 100) || !(c->warning > 0 && c->warning < 1) || !(c->drift < 1) || !isfinite(c->drift))
        return GF_INVALID_ARGUMENT;
    return gf_hoeffding_config_defaults(&c->tree);
}
gf_status gf_hoeffding_forest_requirements(const gf_hoeffding_forest_config *config, size_t *members, gf_hoeffding_storage *out) {
    gf_hoeffding_forest_config c; gf_hoeffding_storage s; size_t n, work; gf_status status;
    if (!config || !members || !out) return GF_INVALID_ARGUMENT;
    c = *config; status = gf_hoeffding_forest_defaults(&c); if (status != GF_OK) return status;
    status = gf_hoeffding_tree_requirements(&c.tree, &s); if (status != GF_OK) return status;
    n = 2*c.trees; /* every tree may have a background tree */
    if (!multiply(s.node_count, n, &s.node_count) || !multiply(s.leaf_count, n, &s.leaf_count) || !multiply(s.histogram_count, n, &s.histogram_count) ||
        !multiply(s.index_count, n, &s.index_count) || !multiply(s.double_count, n, &s.double_count) ||
        !multiply(c.trees+2, outputs_of(&c.tree), &work) || !add(s.double_count, work, &s.double_count) || s.double_count > SIZE_MAX/sizeof(double) ||
        s.histogram_count > SIZE_MAX/sizeof(gf_hoeffding_histogram) || s.node_count > SIZE_MAX/sizeof(gf_hoeffding_node)) return GF_OVERFLOW;
    *members = c.trees; *out = s; return GF_OK;
}
static uint64_t tree_seed(gf_hoeffding_forest *f) { return gf_random_next(&f->random); }
static void member_reset(gf_hoeffding_forest *f, gf_hoeffding_member *m, uint64_t seed) {
    tree_reset(&m->tree, seed); m->has_background = m->pending = 0;
    m->error = m->background_error = m->tree_error = 0; m->seen = m->background_seen = 0;
    (void)gf_adwin_init(&m->warning, f->config.warning, 5, 5, f->config.clock);
    if (f->config.drift > 0) (void)gf_adwin_init(&m->drift, f->config.drift, 5, 5, f->config.clock);
}
gf_status gf_hoeffding_forest_init(gf_hoeffding_forest *forest, const gf_hoeffding_forest_config *config, gf_hoeffding_member *members,
                                   size_t count, const gf_hoeffding_storage *s) {
    gf_hoeffding_forest f; gf_hoeffding_storage need, one, part; size_t n, i; gf_status status;
    if (!forest || !config || !members || !s) return GF_INVALID_ARGUMENT;
    status = gf_hoeffding_forest_requirements(config, &n, &need); if (status != GF_OK) return status;
    if (!s->nodes || !s->leaves || !s->histograms || !s->doubles || !s->indices) return GF_INVALID_ARGUMENT;
    if (count < n || s->node_count < need.node_count || s->leaf_count < need.leaf_count || s->histogram_count < need.histogram_count ||
        s->double_count < need.double_count || s->index_count < need.index_count) return GF_BUFFER_TOO_SMALL;
    memset(&f, 0, sizeof f); f.config = *config; (void)gf_hoeffding_forest_defaults(&f.config); f.members = members; f.count = n;
    gf_random_seed(&f.random, f.config.seed, f.config.seed ^ UINT64_C(0x6a09e667f3bcc909));
    (void)gf_hoeffding_tree_requirements(&f.config.tree, &one);
    for (i = 0; i < 2*n; ++i) {
        gf_hoeffding_tree *t = i & 1 ? &members[i/2].background : &members[i/2].tree;
        part = one; part.nodes = s->nodes+i*one.node_count; part.leaves = s->leaves+i*one.leaf_count; part.histograms = s->histograms+i*one.histogram_count;
        part.doubles = s->doubles+i*one.double_count; part.indices = s->indices+i*one.index_count;
        status = gf_hoeffding_tree_init(t, &f.config.tree, &part); if (status != GF_OK) return status;
    }
    f.work = s->doubles+2*n*one.double_count;
    for (i = 0; i < n; ++i) member_reset(&f, &members[i], tree_seed(&f));
    *forest = f; return GF_OK;
}
static void vote(const gf_hoeffding_forest *f, size_t i, const double *p, double *out) {
    size_t c, k = outputs_of(&f->config.tree); double w = f->members[i].seen ? fmax(1-f->members[i].error, 1e-3) : 1;
    for (c = 0; c < k; ++c) out[c] += f->config.tree.task == GF_HOEFFDING_CLASSIFICATION ? w*p[c] : p[c];
}
static void vote_end(const gf_hoeffding_forest *f, double *out) {
    if (f->config.tree.task == GF_HOEFFDING_CLASSIFICATION) normalize(out, f->config.tree.classes); else out[0] /= (double)f->count;
}
static double prediction_error(const gf_hoeffding_config *c, const double *p, size_t cls, double y) {
    return c->task == GF_HOEFFDING_CLASSIFICATION ? (argmax(p, c->classes) != cls ? 1 : 0) : fabs(p[0]-y);
}
static size_t poisson(gf_hoeffding_forest *f) {
    double limit = exp(-f->config.lambda), p = 1; size_t k = 0;
    for (;; ++k) { p *= gf_random_uniform(&f->random); if (p <= limit) return k; }
}
static void start_background(gf_hoeffding_forest *f, gf_hoeffding_member *m) {
    tree_reset(&m->background, tree_seed(f)); m->has_background = 1; m->background_error = m->tree_error = 0; m->background_seen = 0;
}
gf_status gf_hoeffding_forest_learn(gf_hoeffding_forest *f, const double *x, size_t n, size_t cls, double y, double weight,
                                    double *out, size_t no, size_t *replaced) {
    size_t i, k, outputs, count = 0; double *result, *spare; uint64_t grace; gf_status status;
    if (!f || !f->members || !f->count || (!out && no)) return GF_INVALID_ARGUMENT;
    status = check_sample(&f->members[0].tree, x, n, cls, y, weight); if (status != GF_OK) return status;
    outputs = outputs_of(&f->config.tree); if (out && no != outputs) return GF_DIMENSION_MISMATCH;
    result = f->work+f->count*outputs; spare = result+outputs; memset(result, 0, outputs*sizeof(double));
    for (i = 0; i < f->count; ++i) { predict(&f->members[i].tree, x, f->work+i*outputs); vote(f, i, f->work+i*outputs, result); }
    vote_end(f, result); ++f->samples; grace = f->config.tree.grace;
    for (i = 0; i < f->count; ++i) {
        gf_hoeffding_member *m = &f->members[i]; double e = prediction_error(&f->config.tree, f->work+i*outputs, cls, y); int changed;
        ++m->seen; m->error += (e-m->error)/(double)(m->seen < 500 ? m->seen : 500);
        if (m->has_background) { predict(&m->background, x, spare); m->background_error += prediction_error(&f->config.tree, spare, cls, y); m->tree_error += e; ++m->background_seen; }
        /* only a rising error counts: a falling one means the tree learns */
        status = gf_adwin_add(&m->warning, e, &changed); if (status != GF_OK) return status;
        if (changed && m->warning.change > 0 && !m->has_background) start_background(f, m);
        if (f->config.drift > 0) {
            status = gf_adwin_add(&m->drift, e, &changed); if (status != GF_OK) return status;
            if (changed && m->drift.change > 0) { m->pending = 1; if (!m->has_background) start_background(f, m); }
        }
        if (m->pending && m->background_seen >= grace && m->background_error < m->tree_error) {
            gf_hoeffding_tree old = m->tree; uint64_t seed = tree_seed(f);
            member_reset(f, m, seed); m->tree = m->background; m->background = old; ++f->replaced; ++count;
        } else if (m->has_background && m->background_seen >= 20*grace) m->has_background = m->pending = 0;
        k = poisson(f);
        if (k) { learn(&m->tree, x, cls, y, (double)k*weight); if (m->has_background) learn(&m->background, x, cls, y, (double)k*weight); }
    }
    if (out) memcpy(out, result, outputs*sizeof(double));
    if (replaced) *replaced = count;
    return GF_OK;
}
gf_status gf_hoeffding_forest_predict(const gf_hoeffding_forest *f, const double *x, size_t n, double *out, size_t no, double *scratch, size_t ns) {
    size_t i, outputs; gf_status status;
    if (!f || !f->members || !f->count || !out || !scratch) return GF_INVALID_ARGUMENT;
    status = check_input(&f->members[0].tree, x, n); if (status != GF_OK) return status;
    outputs = outputs_of(&f->config.tree); if (no != outputs) return GF_DIMENSION_MISMATCH;
    if (ns < outputs) return GF_BUFFER_TOO_SMALL;
    memset(out, 0, outputs*sizeof(double));
    for (i = 0; i < f->count; ++i) { predict(&f->members[i].tree, x, scratch); vote(f, i, scratch, out); }
    vote_end(f, out); return GF_OK;
}
size_t gf_hoeffding_forest_leaves(const gf_hoeffding_forest *f) {
    size_t i, n = 0;
    if (f) for (i = 0; i < f->count; ++i) n += gf_hoeffding_tree_leaves(&f->members[i].tree);
    return n;
}
gf_status gf_hoeffding_forest_copy(gf_hoeffding_forest *d, const gf_hoeffding_forest *s) {
    size_t i; gf_status status;
    if (!d || !s || !d->members || !s->members) return GF_INVALID_ARGUMENT;
    if (d->count != s->count || !same_config(&d->config.tree, &s->config.tree)) return GF_DIMENSION_MISMATCH;
    if (d == s) return GF_OK;
    for (i = 0; i < s->count; ++i) {
        gf_hoeffding_member *a = &d->members[i]; const gf_hoeffding_member *b = &s->members[i];
        status = gf_hoeffding_tree_copy(&a->tree, &b->tree); if (status != GF_OK) return status;
        if (b->has_background) { status = gf_hoeffding_tree_copy(&a->background, &b->background); if (status != GF_OK) return status; }
        a->warning = b->warning; a->drift = b->drift; a->error = b->error; a->background_error = b->background_error; a->tree_error = b->tree_error;
        a->seen = b->seen; a->background_seen = b->background_seen; a->has_background = b->has_background; a->pending = b->pending;
    }
    d->config = s->config; d->samples = s->samples; d->replaced = s->replaced; d->random = s->random; return GF_OK;
}
