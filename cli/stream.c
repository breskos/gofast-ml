/* SPDX-License-Identifier: Apache-2.0 */
/* Replays a stream and compares three ways to keep a model up to date. */
#include "cli.h"
#include <math.h>
typedef struct { gf_records_model model; void *memory; double *scratch, *scores; size_t n; } trained;
static void drop(trained *t) { free(t->memory); free(t->scratch); free(t->scores); memset(t, 0, sizeof *t); }
static int train(const csv_table *t, size_t from, size_t rows, const gf_records_config *c, trained *out) {
    gf_records d; gf_records_report r; int status; memset(out, 0, sizeof *out); d.cells = t->cells+from*t->fields; d.rows = rows; d.fields = t->fields; d.names = t->names; r.columns = need(t->fields, sizeof *r.columns); status = fit_records(&d, c, &out->memory, &out->model, &r); free(r.columns); if (status) return 2;
    out->scratch = scratch_for(&out->model, &out->n); out->scores = need(out->model.label_count+1, sizeof *out->scores); return 0;
}
static int predict(trained *t, const gf_text_span *cells, char *text, size_t nt, gf_records_prediction *p) { return gf_records_predict(&t->model, NULL, cells, t->model.field_count, t->scores, t->model.label_count ? t->model.label_count : 1, p, t->scratch, t->n, text, nt) == GF_OK; }
static int same_label(gf_label a, gf_text_span b) { while (b.length && *b.data == ' ') { ++b.data; --b.length; } while (b.length && b.data[b.length-1] == ' ') --b.length; return a.length == b.length && !memcmp(a.data, b.data, b.length); }
int command_stream(int argc, char **argv) {
    const char *path, *target = NULL, *task = "auto", *comma = ",", *concept_name = "concept", *report = NULL; list ignore = {{0},0}; size_t warmup = 1000, window = 1000, retrain = 1000, seed = 1; const option o[] = {{"target",'s',&target,"column to predict (required)"},{"task",'s',&task,"classification, regression or auto"},{"ignore",'l',&ignore,"columns that are not inputs"},{"concept",'s',&concept_name,"column of the true concept, which marks the drifts; - for none"},{"warmup",'z',&warmup,"first rows that every model trains on (1000)"},{"window",'z',&window,"rows per point of the curve (1000)"},{"retrain",'z',&retrain,"how often, and on how many rows, to train anew (1000)"},{"report",'s',&report,"write an HTML report"},{"seed",'z',&seed,"random seed (1)"},{"comma",'s',&comma,"field delimiter"}};
    static const char *const names[] = {"static","retrain","forest"}; csv_table t; gf_records_config c; trained first, current; size_t concept, i, k, nt = 0, rows, points, marks = 0, replaced_rows = 0; double *hits[3], *curve[3], *x, *mark, total[3] = {0,0,0}, start = seconds(); size_t *replaced; char *text; int regression, retrained = 0, status = parse_args(argc, argv, o, sizeof o/sizeof *o, "stream <data.csv> -target <column> [options]", &path, 1);
    gf_hoeffding_forest_config online; trained forest;
    if (status) return status == -2 ? 0 : 2;
    if (!target) return fail("-target is required");
    if (read_csv(path, *comma, &t)) return 2;
    if (column(&t, target) == SIZE_MAX) return fail("%s has no column \"%s\"", path, target);
    if (warmup < 50 || !window || retrain < 50 || t.rows < warmup+window) return fail("the stream has %zu rows; -warmup and -retrain need at least 50, and one -window more than the warm-up", t.rows);
    concept = strcmp(concept_name, "-") ? column(&t, concept_name) : SIZE_MAX; if (concept != SIZE_MAX) { if (ignore.count == 64) return fail("too many columns to ignore"); for (i = 0; i < ignore.count && strcmp(ignore.items[i], concept_name); ++i) {} if (i == ignore.count) ignore.items[ignore.count++] = concept_name; }
    memset(&c, 0, sizeof c); c.target = target; c.time = "-"; c.ignore = ignore.items; c.ignore_count = ignore.count; c.without_encoding_search = 1; c.search.probe = 1; c.search.folds = 2; c.search.without_linear = c.search.without_networks = c.search.without_ensembles = c.search.without_tuning = c.search.without_calibration = c.search.without_intervals = 1; c.search.seed = seed;
    if (!strcmp(task, "regression")) c.task = GF_RECORDS_REGRESSION; else if (!strcmp(task, "classification")) c.task = GF_RECORDS_CLASSIFICATION; else if (strcmp(task, "auto")) return fail("unknown task \"%s\"", task);
    if (train(&t, 0, warmup, &c, &first)) return 2;
    regression = !first.model.label_count; c.task = regression ? GF_RECORDS_REGRESSION : GF_RECORDS_CLASSIFICATION; memset(&current, 0, sizeof current);
    { gf_records_config f = c; memset(&online, 0, sizeof online); online.seed = seed; f.search.forest = &online; if (train(&t, 0, warmup, &f, &forest)) return 2; }
    for (i = 0; i < t.rows; ++i) { size_t s = gf_records_text_scratch(t.cells+i*t.fields, t.fields); if (s > nt) nt = s; } text = need(nt, 1); rows = t.rows-warmup; replaced = need(rows, sizeof *replaced); for (k = 0; k < 3; ++k) hits[k] = need(rows, sizeof(double));
    for (i = warmup; i < t.rows; ++i) {
        const gf_text_span *cells = t.cells+i*t.fields; double y; int known = gf_records_target(&first.model, cells, t.fields, &y) == GF_OK, learned; size_t h = i-warmup, gone = 0; gf_records_prediction p; double truth = NAN; if (regression) { if (!known) return fail("row %zu has no valid target", i+1); truth = y; }
        learned = gf_records_learn(&forest.model, NULL, cells, t.fields, 1, forest.scores, regression ? 1 : forest.model.label_count, &p, &gone, forest.scratch, forest.n, text, nt) == GF_OK;
        hits[2][h] = learned ? regression ? fabs(p.value-truth) : same_label(p.label, cells[first.model.target]) : regression ? NAN : 0;
        if (h && h%retrain == 0) { trained next; if (train(&t, i-retrain, retrain, &c, &next) == 0) { drop(&current); current = next; retrained = 1; } }
        if (gone) replaced[replaced_rows++] = i;
        hits[0][h] = predict(&first, cells, text, nt, &p) ? regression ? fabs(p.value-truth) : same_label(p.label, cells[first.model.target]) : regression ? NAN : 0;
        hits[1][h] = predict(retrained ? &current : &first, cells, text, nt, &p) ? regression ? fabs(p.value-truth) : same_label(p.label, cells[first.model.target]) : regression ? NAN : 0;
    }
    printf("%zu rows; every model trains on the first %zu, then predicts every row before it learns it\n  static   never learns again\n  retrain  trains trees anew every %zu rows on the last %zu\n  forest   an adaptive random forest that learns every row and replaces trees after a drift\n", t.rows, warmup, retrain, retrain);
    mark = need(t.rows, sizeof *mark); if (concept != SIZE_MAX) for (i = 1; i < t.rows; ++i) if (!same_span(t.cells[i*t.fields+concept], t.cells[(i-1)*t.fields+concept]) && (!marks || (double)i-mark[marks-1] >= (double)window)) mark[marks++] = (double)i;
    points = rows/window; x = need(points, sizeof *x); for (k = 0; k < 3; ++k) curve[k] = need(points, sizeof(double)); printf("\n%s per %zu rows:\n%10s", regression ? "mean absolute error" : "accuracy", window, "up to row"); for (k = 0; k < 3; ++k) printf(" %8s", names[k]); printf("\n");
    for (i = 0; i < points; ++i) { size_t j, m; x[i] = (double)(warmup+(i+1)*window); for (k = 0; k < 3; ++k) { double sum = 0; size_t n = 0; for (j = i*window; j < (i+1)*window; ++j) if (!isnan(hits[k][j])) { sum += hits[k][j]; ++n; } curve[k][i] = n ? sum/(double)n : NAN; } if (points <= 24 || i%(points/20) == 0) { printf("%10.0f", x[i]); for (k = 0; k < 3; ++k) printf(" %8.4g", curve[k][i]); for (m = 0; m < marks; ++m) if (mark[m] >= x[i]-(double)window && mark[m] < x[i]) printf("  <- the concept changes at row %.0f", mark[m]+1); printf("\n"); } }
    printf("\nover the %zu rows after the warm-up:", rows); for (k = 0; k < 3; ++k) { size_t n = 0; for (i = 0; i < rows; ++i) if (!isnan(hits[k][i])) { total[k] += hits[k][i]; ++n; } total[k] = n ? total[k]/(double)n : NAN; printf(" %s %.4f", names[k], total[k]); } printf(" (%.1f s)\nforest: trees replaced at %zu rows\n", seconds()-start, replaced_rows);
    for (k = 0; k < marks; ++k) { for (i = 0; i < replaced_rows && (double)replaced[i] < mark[k]; ++i) {} if (i < replaced_rows && (k+1 == marks || (double)replaced[i] < mark[k+1])) printf("  the change at row %.0f: first replaced %.0f rows later\n", mark[k]+1, (double)replaced[i]-mark[k]); else printf("  the change at row %.0f: no tree replaced\n", mark[k]+1); }
    if (report) { buffer b = {NULL,0,0}; line lines[3]; char sub[200]; for (k = 0; k < 3; ++k) { lines[k].name = names[k]; lines[k].values = curve[k]; } snprintf(sub, sizeof sub, "%zu rows; %s of %s: static %.4f, retrain %.4f, forest %.4f", t.rows, regression ? "mean absolute error" : "accuracy", target, total[0], total[1], total[2]); page_begin(&b, path, sub); chart_lines(&b, regression ? "Mean absolute error over the stream" : "Accuracy over the stream", "row; dashed lines mark a change of the concept", x, lines, 3, points, mark, marks); page_end(&b); if (write_all(report, b.text, b.length)) return 2; printf("wrote the report %s\n", report); free(b.text); }
    drop(&first); drop(&current); drop(&forest); for (k = 0; k < 3; ++k) { free(hits[k]); free(curve[k]); } free(text); free(replaced); free(mark); free(x); free_table(&t); return 0;
}
