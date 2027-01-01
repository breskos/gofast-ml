/* SPDX-License-Identifier: Apache-2.0 */
/* Quality of a model on labeled records, as text and as part of a page. */
#include "cli.h"
#include <math.h>
void free_quality(quality *q) { free(q->cells); memset(q, 0, sizeof *q); }
int measure(const gf_records_model *m, const prediction_set *s, quality *q) {
    size_t i, k = m->label_count; memset(q, 0, sizeof *q); q->rows = s->rows; q->classes = k;
    if (!k) { size_t inside = 0; for (i = 0; i < s->rows; ++i) { if (gf_regression_add(&q->values, s->truth[i], s->p[i].value) != GF_OK) return fail("a value is not finite"); q->has_interval = s->p[i].has_interval; inside += s->truth[i] >= s->p[i].low && s->truth[i] <= s->p[i].high; } q->inside = s->rows ? (double)inside/(double)s->rows : 0; return 0; }
    { gf_confusion c; size_t *actual = need(s->rows, sizeof *actual), present = 0; gf_score_item *items = need(s->rows, sizeof *items); q->cells = need(k*k, sizeof *q->cells); gf_confusion_init(&c, k, q->cells, k*k); for (i = 0; i < s->rows; ++i) { actual[i] = (size_t)s->truth[i]; gf_confusion_add(&c, actual[i], s->p[i].class_index); } gf_confusion_summary(&c, &q->summary);
      for (i = 0; i < k; ++i) { gf_score_metrics one; size_t j, n = 0; for (j = 0; j < s->rows; ++j) n += actual[j] == i; if (gf_score_evaluate(s->scores, s->rows*k, actual, s->rows, k, i, items, s->rows, &one) != GF_OK) continue; q->scores = one; if (n && n < s->rows) { q->macro_auc += one.auc; ++present; } } if (present) q->macro_auc /= (double)present; free(actual); free(items); } return 0;
}
void print_quality(FILE *out, const gf_records_model *m, const quality *q, const char *in) {
    size_t i, j, w = 9; if (!q->classes) { fprintf(out, "%sR2   %.4f\n%sRMSE %.6g\n%sMAE  %.6g\n", in, gf_regression_r2(&q->values), in, gf_regression_rmse(&q->values), in, gf_regression_mae(&q->values)); if (q->has_interval) fprintf(out, "%sinterval holds %.1f %%\n", in, 100*q->inside); return; }
    fprintf(out, "%saccuracy          %.4f\n%sbalanced accuracy %.4f\n%smacro F1          %.4f\n%smacro AUC         %.4f\n%slog loss          %.4f\n", in, q->summary.accuracy, in, q->summary.macro_balanced_accuracy, in, q->summary.macro_f1, in, q->macro_auc, in, q->scores.log_loss);
    if (q->classes > 12) return;
    for (i = 0; i < q->classes; ++i) if (m->labels[i].length > w) w = m->labels[i].length;
    if (w > 24) w = 24;
    fprintf(out, "%s%-*s", in, (int)w+2, "actual"); for (i = 0; i < q->classes; ++i) { int n = (int)(m->labels[i].length < w ? m->labels[i].length : w); fprintf(out, " %*s%.*s", (int)w-n, "", n, m->labels[i].data); } fprintf(out, "  (predicted)\n");
    for (i = 0; i < q->classes; ++i) { int n = (int)(m->labels[i].length < w ? m->labels[i].length : w); fprintf(out, "%s%.*s%*s", in, n, m->labels[i].data, (int)w+2-n, ""); for (j = 0; j < q->classes; ++j) fprintf(out, " %*llu", (int)w, (unsigned long long)q->cells[i*q->classes+j]); fputc('\n', out); }
}
void print_classes(const gf_records_model *m, const quality *q, const prediction_set *s) {
    size_t i, j, k = q->classes, *actual = need(s->rows, sizeof *actual); gf_score_item *items = need(s->rows, sizeof *items); gf_confusion c; c.cells = q->cells; c.classes = k; c.count = q->rows; for (j = 0; j < s->rows; ++j) actual[j] = (size_t)s->truth[j];
    for (i = 0; i < k; ++i) { gf_score_metrics one; size_t n; char *text; double auc = gf_score_evaluate(s->scores, s->rows*k, actual, s->rows, k, i, items, s->rows, &one) == GF_OK ? one.auc : NAN; n = gf_class_text(&c, i, m->labels[i], auc, NULL, 0); text = need(n+1, 1); gf_class_text(&c, i, m->labels[i], auc, text, n+1); printf("\n%s", text); free(text); } free(actual); free(items);
}
static void fact(buffer *b, const char *name, double v) { put(b, "<tr><td>%s</td><td class=\"n\">%.6g</td></tr>\n", name, v); }
void page_quality(buffer *b, const gf_records_model *m, const quality *q, const prediction_set *s) {
    size_t i, j; put(b, "<h2>Quality on %zu records</h2><table>\n", q->rows);
    if (!q->classes) { double *v = need(s->rows, sizeof *v); fact(b, "R2", gf_regression_r2(&q->values)); fact(b, "RMSE", gf_regression_rmse(&q->values)); fact(b, "MAE", gf_regression_mae(&q->values)); if (q->has_interval) fact(b, "share inside the interval", q->inside); put(b, "</table>\n"); for (i = 0; i < s->rows; ++i) v[i] = s->p[i].value; chart_points(b, "Predicted against actual values", s->truth, v, s->rows); free(v); return; }
    fact(b, "accuracy", q->summary.accuracy); fact(b, "balanced accuracy", q->summary.macro_balanced_accuracy); fact(b, "macro F1", q->summary.macro_f1); fact(b, "macro AUC", q->macro_auc); fact(b, "log loss", q->scores.log_loss); put(b, "</table>\n"); if (q->classes > 30) return;
    put(b, "<h2>Confusion matrix</h2><div class=\"scroll\"><table><tr><th>actual</th>"); for (i = 0; i < q->classes; ++i) { put(b, "<th class=\"n\">"); put_html(b, m->labels[i].data, m->labels[i].length); put(b, "</th>"); } put(b, "<th class=\"n\">recall</th><th class=\"n\">precision</th></tr>\n");
    for (i = 0; i < q->classes; ++i) { gf_confusion c; gf_class_metrics one; c.cells = q->cells; c.classes = q->classes; c.count = q->rows; put(b, "<tr><td>"); put_html(b, m->labels[i].data, m->labels[i].length); put(b, "</td>"); for (j = 0; j < q->classes; ++j) put(b, "<td class=\"n\"%s>%llu</td>", i == j ? " style=\"background:var(--soft)\"" : "", (unsigned long long)q->cells[i*q->classes+j]); if (gf_confusion_class(&c, i, &one) == GF_OK) put(b, "<td class=\"n\">%.3f</td><td class=\"n\">%.3f</td>", one.recall, one.precision); put(b, "</tr>\n"); }
    put(b, "</table></div>\n");
}
