/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/text.h"
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
typedef struct { char *out; size_t capacity, length; } sink;
static sink begin(char *out, size_t capacity) { sink s; s.out = out; s.capacity = out ? capacity : 0; s.length = 0; if (s.capacity) *out = '\0'; return s; }
static void add(sink *s, const char *format, ...) {
    va_list v; int n; size_t left = s->length < s->capacity ? s->capacity-s->length : 0; va_start(v, format); n = vsnprintf(left ? s->out+s->length : NULL, left, format, v); va_end(v); if (n > 0) s->length += (size_t)n;
}
static void copy(sink *s, const char *text, size_t n) { size_t i; for (i = 0; i < n; ++i, ++s->length) if (s->length+1 < s->capacity) s->out[s->length] = text[i]; if (s->capacity) s->out[s->length < s->capacity ? s->length : s->capacity-1] = '\0'; }
static size_t width(gf_label l) { size_t i, n = 0; for (i = 0; i < l.length; ++i) n += ((unsigned char)l.data[i] & 0xc0) != 0x80; return n; } /* characters */
static void spaces(sink *s, size_t n) { while (n--) copy(s, " ", 1); }
static size_t digits(uint64_t v) { size_t n = 1; while (v /= 10) ++n; return n; }
size_t gf_confusion_text(const gf_confusion *m, const gf_label *labels, char *out, size_t capacity) {
    static const gf_label corner = {"actual \\ predicted", 18}; sink s = begin(out, capacity); size_t i, j, first = corner.length, w; if (!m || !m->cells || !labels) return 0;
    for (i = 0; i < m->classes; ++i) if (width(labels[i]) > first) first = width(labels[i]);
    spaces(&s, first-corner.length+2); copy(&s, corner.data, corner.length);
#define COLUMN(j) do { w = width(labels[j]); for (size_t k_ = 0; k_ < m->classes; ++k_) { size_t d_ = digits(m->cells[k_*m->classes+(j)]); if (d_ > w) w = d_; } } while (0)
    for (j = 0; j < m->classes; ++j) { COLUMN(j); spaces(&s, w+2-width(labels[j])); copy(&s, labels[j].data, labels[j].length); } add(&s, "\n");
    for (i = 0; i < m->classes; ++i) { spaces(&s, first+2-width(labels[i])); copy(&s, labels[i].data, labels[i].length); for (j = 0; j < m->classes; ++j) { uint64_t v = m->cells[i*m->classes+j]; COLUMN(j); spaces(&s, w+2-digits(v)); add(&s, "%llu", (unsigned long long)v); } add(&s, "\n"); }
#undef COLUMN
    return s.length;
}
size_t gf_class_text(const gf_confusion *m, size_t c, gf_label label, double auc, char *out, size_t capacity) {
    gf_class_metrics v; sink s = begin(out, capacity); if (!label.data || gf_confusion_class(m, c, &v) != GF_OK) return 0;
    add(&s, "summary for class "); copy(&s, label.data, label.length);
    add(&s, "\n  TP: %llu  TN: %llu  FP: %llu  FN: %llu\n  recall:              %.3f\n  precision:           %.3f\n  fallout:             %.3f\n  false discovery:     %.3f\n  neg. predictive:     %.3f\n", (unsigned long long)v.tp, (unsigned long long)v.tn, (unsigned long long)v.fp, (unsigned long long)v.fn, v.recall, v.precision, v.fallout, v.false_discovery_rate, v.negative_predictive_value);
    add(&s, "  accuracy:            %.3f\n  F1:                  %.3f\n  balanced accuracy:   %.3f\n  informedness:        %.3f\n  markedness:          %.3f\n", v.accuracy, v.f1, v.balanced_accuracy, v.informedness, v.markedness); if (!isnan(auc)) add(&s, "  ROC-AUC:             %.3f\n", auc);
    return s.length;
}
size_t gf_regression_text(const gf_regression_metrics *m, char *out, size_t capacity) { sink s = begin(out, capacity); if (!m) return 0; add(&s, "MAE: %.4f  RMSE: %.4f  R\xc2\xb2: %.3f\n", gf_regression_mae(m), gf_regression_rmse(m), gf_regression_r2(m)); return s.length; }
static void size_text(char out[32], double bytes) { if (bytes >= 1048576) snprintf(out, 32, "%.1f MB", bytes/1048576); else if (bytes >= 1024) snprintf(out, 32, "%.1f KB", bytes/1024); else snprintf(out, 32, "%.0f B", bytes); }
size_t gf_dense_text(const gf_dense_network *net, double dropout, const gf_label *labels, char *out, size_t capacity) {
    static const char *const activations[] = {"sigmoid", "tanh", "relu", "linear", "softmax"}, *const names[] = {"layer", "inputs", "outputs", "activation", "parameters"}; size_t a, b, i, k, w[5]; double total = 0; char wide[32], narrow[32]; sink s = begin(out, capacity); if (gf_dense_requirements(net, &a, &b) != GF_OK) return 0;
#define CELLS(l, i) char cell[5][32]; snprintf(cell[0], 32, "%lu", (unsigned long)(i)+1); snprintf(cell[1], 32, "%lu", (unsigned long)(l)->inputs); snprintf(cell[2], 32, "%lu", (unsigned long)(l)->outputs); snprintf(cell[3], 32, "%s", activations[(l)->activation]); snprintf(cell[4], 32, "%lu", (unsigned long)(((l)->inputs+1+((l)->gain ? 2 : 0))*(l)->outputs))
    for (k = 0; k < 5; ++k) w[k] = strlen(names[k]);
    for (i = 0; i < net->count; ++i) { const gf_dense_layer *l = &net->layers[i]; CELLS(l, i); for (k = 0; k < 5; ++k) if (strlen(cell[k]) > w[k]) w[k] = strlen(cell[k]); total += (double)((l->inputs+1+(l->gain ? 2 : 0))*l->outputs); }
    for (k = 0; k < 5; ++k) add(&s, "%-*s", (int)w[k]+2, names[k]);
    add(&s, "\n"); for (i = 0; i < net->count; ++i) { const gf_dense_layer *l = &net->layers[i]; int drops = dropout > 0 && i+1 < net->count; CELLS(l, i); for (k = 0; k < 5; ++k) add(&s, "%-*s", (int)w[k]+2, cell[k]); if (drops) add(&s, "dropout %.3g", dropout); if (l->gain) add(&s, "%slayer norm", drops ? ", " : ""); add(&s, "\n"); }
#undef CELLS
    size_text(wide, 8*total); size_text(narrow, 4*total); add(&s, "%.0f parameters: %s as float64, %s as float32\n", total, wide, narrow);
    if (labels) { add(&s, "labels: "); for (i = 0; i < net->layers[net->count-1].outputs; ++i) { if (i) add(&s, ", "); copy(&s, labels[i].data, labels[i].length); } add(&s, "\n"); }
    return s.length;
}
