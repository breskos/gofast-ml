/* SPDX-License-Identifier: Apache-2.0 */
/* Settings of a learner, class weights, constraints and features from the past
 * as text on the command line. */
#include "cli.h"
#include <math.h>
static int number_of(const char *text, double *v) { char *end; *v = strtod(text, &end); return end != text && !*end && isfinite(*v); }
static int count_of(const char *text, size_t *n) { double v; if (!number_of(text, &v) || v < 1 || v != floor(v) || v > 1e9) return 0; *n = (size_t)v; return 1; }
static int word_of(const char *text, const char *const *words, int *which) { for (*which = 0; words[*which]; ++*which) if (!strcmp(words[*which], text)) return 1; return 0; }
int set_setting(gf_auto_settings *s, const char *key, const char *value) {
    static const char *const places[] = {"encoders", "median", "trees", NULL}, *const activations[] = {"tanh", "relu", "sigmoid", NULL}, *const switches[] = {"false", "true", NULL}, *const scales[] = {"standardize", "min-max", "none", NULL}; int which, ok; double v = 0;
    struct { const char *name; size_t *to; } counts[7]; struct { const char *name; double *to; } reals[7]; size_t i; 
    counts[0].name = "trees"; counts[0].to = &s->rounds; counts[1].name = "depth"; counts[1].to = &s->depth; counts[2].name = "min-leaf"; counts[2].to = &s->min_leaf; counts[3].name = "epochs"; counts[3].to = &s->epochs; counts[4].name = "batch"; counts[4].to = &s->batch_size; counts[5].name = "patience"; counts[5].to = &s->patience; counts[6].name = NULL;
    reals[0].name = "rate"; reals[0].to = &s->learning_rate; reals[1].name = "l2"; reals[1].to = &s->l2; reals[2].name = "subsample"; reals[2].to = &s->subsample; reals[3].name = "columns"; reals[3].to = &s->column_sample; reals[4].name = "dropout"; reals[4].to = &s->dropout; reals[5].name = "decay"; reals[5].to = &s->weight_decay; reals[6].name = "vote"; reals[6].to = &s->vote;
    for (i = 0; counts[i].name; ++i) if (!strcmp(key, counts[i].name)) return count_of(value, counts[i].to) ? 0 : fail("%s needs a whole number above 0, not \"%s\"", key, value);
    for (i = 0; i < 7; ++i) if (!strcmp(key, reals[i].name)) { if (!number_of(value, &v) || v < 0) return fail("%s needs a number of at least 0, not \"%s\"", key, value); *reals[i].to = v; return 0; }
    if (!strcmp(key, "hidden")) { /* 64,32 or 64x32 */
        const char *at = value; for (i = 0; *at && i < GF_AUTO_MAX_LAYERS; ++i) { char *end; double size = strtod(at, &end); if (end == at || size < 1 || size != floor(size) || size > 65536 || (*end && *end != 'x' && *end != ',')) return fail("hidden needs sizes such as 64x32, not \"%s\"", value); s->hidden[i] = (size_t)size; at = *end ? end+1 : end; }
        return *at ? fail("at most %d hidden layers", GF_AUTO_MAX_LAYERS) : 0; }
    if (!strcmp(key, "loss")) { if (!strcmp(value, "squared")) s->loss = GF_AUTO_LOSS_SQUARED; else if (!strcmp(value, "absolute")) s->loss = GF_AUTO_LOSS_ABSOLUTE; else if (!strncmp(value, "huber", 5) && (!value[5] || (value[5] == '=' && number_of(value+6, &v) && v > 0))) { s->loss = GF_AUTO_LOSS_HUBER; s->huber_delta = value[5] ? v : 1; } else return fail("unknown loss \"%s\" (squared, absolute or huber=1.5)", value); return 0; }
    if (!strcmp(key, "gaps") || !strcmp(key, "categories")) { ok = word_of(value, places, &which) && which != (*key == 'g' ? 0 : 1); if (!ok) return fail("%s is %s or trees, not \"%s\"", key, *key == 'g' ? "median" : "encoders", value); if (*key == 'g') s->gaps_in_trees = which == 2; else s->categories_in_trees = which == 2; return 0; }
    if (!strcmp(key, "activation")) { if (!word_of(value, activations, &which)) return fail("unknown activation \"%s\" (tanh, relu or sigmoid)", value); s->activation = (gf_auto_activation)which; return 0; }
    if (!strcmp(key, "scale")) { if (!word_of(value, scales, &which)) return fail("unknown scale \"%s\" (standardize, min-max or none)", value); s->scaling = (gf_auto_scaling)which; return 0; }
    if (!strcmp(key, "validation")) { if (!number_of(value, &v) || v < 0 || v >= 1) return fail("validation needs a share of the rows from 0 to below 1, not \"%s\"", value); s->validation_ratio = v; s->without_early_stopping = v == 0; return 0; }
    if (!strcmp(key, "layer-norm") || !strcmp(key, "balanced")) { if (!word_of(value, switches, &which)) return fail("%s is true or false, not \"%s\"", key, value); if (*key == 'l') s->layer_norm = which; else s->balanced = which; return 0; }
    return fail("unknown setting \"%s\"", key);
}
int learner_named(const char *name, gf_auto_learner *learner) { static const char *const names[] = {"linear", "trees", "network", NULL}; int which; if (!word_of(name, names, &which)) return 0; *learner = (gf_auto_learner)which; return 1; }
int parse_candidates(const char *text, gf_auto_settings *out, size_t *count) { /* "linear; trees depth=3 trees=100; network hidden=16" */
    char *copy = need(strlen(text)+1, 1), *at = copy; strcpy(copy, text); *count = 0;
    while (at) {
        char *next = strchr(at, ';'), *word, *name; gf_auto_settings *s; size_t i, n; if (next) *next++ = 0;
        while (*at == ' ') ++at;
        for (n = strlen(at); n && at[n-1] == ' '; --n) at[n-1] = 0;
        if (!*at) return fail("-candidates has an empty entry");
        if (*count == GF_AUTO_MAX_CANDIDATES) return fail("at most %d candidates", GF_AUTO_MAX_CANDIDATES);
        name = need(n+1, 1); strcpy(name, at); s = &out[(*count)++]; memset(s, 0, sizeof *s); s->name = name;
        for (i = 0, word = strtok(at, " "); word; ++i, word = strtok(NULL, " ")) {
            char *eq = strchr(word, '='); if (!i) { if (!learner_named(word, &s->learner)) return fail("unknown learner \"%s\" (linear, trees or network)", word); continue; }
            if (!eq) return fail("\"%s\" needs the form setting=value", word);
            *eq = 0; if (set_setting(s, word, eq+1)) return 2; }
        at = next; }
    free(copy); return 0;
}
/* column=first and further values, which the option parser split at commas. */
static char *column_of(const char *item, const char **value, char *before) { const char *eq = strrchr(item, '='); char *name; if (!eq) { *value = item; return before; } name = need((size_t)(eq-item)+1, 1); memcpy(name, item, (size_t)(eq-item)); *value = eq+1; return name; }
int parse_class_weights(const list *l, gf_records_class_weight *out, size_t *count) {
    size_t i; for (i = 0; i < l->count; ++i) { const char *value; out[i].label = column_of(l->items[i], &value, NULL); if (!out[i].label || !number_of(value, &out[i].weight) || out[i].weight < 0) return fail("-class-weights needs class=weight, not \"%s\"", l->items[i]); } *count = l->count; return 0;
}
int parse_monotone(const list *l, gf_records_rule *rules, size_t *count, size_t capacity) {
    size_t i, k; for (i = 0; i < l->count; ++i) { const char *value; char *name = column_of(l->items[i], &value, NULL); double v; if (!name || !number_of(value, &v) || (v != 1 && v != -1)) return fail("-monotone needs column=+1 or column=-1, not \"%s\"", l->items[i]); for (k = 0; k < *count && strcmp(rules[k].column, name); ++k) {} if (k == capacity) return fail("too many columns with options"); if (k == *count) { memset(&rules[k], 0, sizeof *rules); rules[(*count)++].column = name; } rules[k].monotone = (int)v; } return 0;
}
int parse_series(const list *l, const char *option_, gf_series_kind kind, gf_records_series *out, size_t *count) {
    static const char *const stats[] = {"mean", "min", "max", "std", NULL}; static const struct { char unit; double seconds; } units[] = {{'d', 86400}, {'h', 3600}, {'m', 60}, {'s', 1}, {'t', 1}}; size_t i, u; char *name = NULL;
    for (i = 0; i < l->count; ++i) {
        const char *value, *colon; gf_records_series *s; double v; char *end; name = column_of(l->items[i], &value, name); if (!name) return fail("-%s needs column=value, not \"%s\"", option_, l->items[i]);
        if (*count == GF_RECORDS_MAX_SERIES) return fail("at most %d features from the past", GF_RECORDS_MAX_SERIES);
        s = &out[(*count)++]; memset(s, 0, sizeof *s); s->column = name; s->kind = kind;
        if (kind >= GF_SERIES_MEAN && (colon = strchr(value, ':'))) { char stat[8]; int which; size_t n = (size_t)(colon-value); if (n >= sizeof stat) n = sizeof stat-1; memcpy(stat, value, n); stat[n] = 0; if (!word_of(stat, stats, &which)) return fail("unknown statistic \"%s\" (mean, min, max or std)", stat); s->kind = (gf_series_kind)(GF_SERIES_MEAN+which); value = colon+1; }
        v = strtod(value, &end); if (end == value || !(v > 0) || !isfinite(v)) return fail("-%s: \"%s\" is not a number above 0", option_, value);
        if (*end && kind >= GF_SERIES_MEAN && !end[1]) { for (u = 0; u < 5 && units[u].unit != *end; ++u) {} if (u == 5) return fail("-%s: \"%s\" needs the unit d, h, m, s or, for a numeric time, t", option_, value); s->period = v*units[u].seconds; continue; }
        if (*end || v != floor(v) || v > 100000) return fail("-%s: \"%s\" is not a number of rows", option_, value);
        s->steps = (size_t)v; }
    return 0;
}
