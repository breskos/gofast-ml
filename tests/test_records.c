/* SPDX-License-Identifier: Apache-2.0 */
/* Automatic model choice on raw records of every kind. */
#include "support.h"
#include "gofast/records.h"
enum { ROWS = 900, KEEP = 700, FIELDS = 12, WIDTH = 80 };
static char cells[ROWS][FIELDS][WIDTH]; static gf_text_span spans_[ROWS*FIELDS], names[FIELDS]; static gf_records_column columns[FIELDS];
static void name(size_t f, const char *s) { names[f].data = s; names[f].length = strlen(s); }
static gf_records table(size_t rows, size_t fields) { gf_records r; size_t i, f; for (i = 0; i < ROWS; ++i) for (f = 0; f < fields; ++f) { spans_[i*fields+f].data = cells[i][f]; spans_[i*fields+f].length = strlen(cells[i][f]); } r.cells = spans_; r.names = names; r.rows = rows; r.fields = fields; return r; }
static gf_status fit(const gf_records *d, const gf_records_config *c, void **memory, gf_records_model *m, gf_records_report *r) {
    size_t bytes = 1000; gf_status status; int tries = 0; r->columns = columns;
    for (;;) { *memory = malloc(bytes); CHECK(*memory); status = gf_records_fit(d, c, *memory, bytes, m, r); if (status != GF_BUFFER_TOO_SMALL) break; free(*memory); CHECK(++tries < 6 && r->needed > bytes); bytes = r->needed; }
    if (status == GF_OK) printf("  %.0f MB in %d tries, model %.0f KB\n", (double)bytes/1e6, tries+1, (double)m->bytes/1e3);
    else printf("  %s at row %ld field %ld\n", gf_status_string(status), (long)r->error_row, (long)r->error_field);
    return status;
}
static void show(const gf_records_report *r) {
    size_t f, i; for (f = 0; f < FIELDS && names[f].data; ++f) { const gf_records_column *c = &r->columns[f]; printf("  %-10s %-18s %4lu values %3lu missing  %s%s\n", names[f].data, gf_schema_kind_name(c->kind), (unsigned long)c->distinct, (unsigned long)c->missing, c->ignored ? "left out: " : "", c->ignored ? c->ignored : gf_records_encoding_name(c->encoding));
        for (i = 0; i < c->trial_count; ++i) printf("      %-10s %4lu features %.4f +- %.4f%s\n", gf_records_encoding_name(c->trials[i].encoding), (unsigned long)c->trials[i].width, c->trials[i].mean, c->trials[i].standard_deviation, c->trials[i].failed ? " failed" : ""); }
    for (i = 0; i < r->search.count; ++i) printf("  %-13s%s %.4f +- %.4f%s\n", r->search.results[i].name, r->search.results[i].weighted ? "w" : " ", r->search.results[i].measured.mean, r->search.results[i].measured.standard_deviation, i == r->search.winner ? " <-" : "");
}
static double *scratch; static size_t scratch_n; static char text[4096];
static void room(const gf_records_model *m) { size_t need; CHECK_OK(gf_records_explain_scratch(m, &need)); if (need < m->scratch_doubles) need = m->scratch_doubles; scratch_n = need+8; free(scratch); scratch = malloc(scratch_n*sizeof *scratch); CHECK(scratch); }
static gf_records_prediction predict(const gf_records_model *m, const gf_records_history *h, size_t row, size_t fields, double *scores) { gf_records_prediction p; CHECK_OK(gf_records_predict(m, h, spans_+row*fields, fields, scores, m->label_count ? m->label_count : 1, &p, scratch, scratch_n, text, sizeof text)); return p; }
static void reload(const gf_records_model *m, size_t fields) {
    size_t bytes, need, i; unsigned char *file; void *memory; gf_records_model back; double a[8], b[8];
    CHECK_OK(gf_records_size(m, &bytes)); file = malloc(bytes); CHECK(file); CHECK_OK(gf_records_write(m, file, bytes, &i)); CHECK(i == bytes); CHECK_OK(gf_records_open(file, bytes, &need)); memory = malloc(need); CHECK(memory); CHECK_STATUS(gf_records_read(file, bytes, memory, need-1, &back), GF_BUFFER_TOO_SMALL); CHECK_OK(gf_records_read(file, bytes, memory, need, &back));
    CHECK(back.scratch_doubles == m->scratch_doubles && back.group_count == m->group_count);
    for (i = 0; i < ROWS; ++i) { gf_records_prediction p = predict(m, NULL, i, fields, a), q = predict(&back, NULL, i, fields, b); CHECK(p.value == q.value && p.class_index == q.class_index && p.low == q.low && p.label.length == q.label.length); }
    for (i = 0; i < bytes; i += 1+bytes/60) { file[i] ^= 16; CHECK(gf_records_open(file, bytes, &need) != GF_OK); file[i] ^= 16; } printf("  file of %.0f KB\n", (double)bytes/1e3); free(memory); free(file);
}
int main(void) {
    static const char *const plans[] = {"Basic","Premium","basic ","Business"}, *const good[] = {"great product, works well","very happy with the fast delivery","love it, great quality"}, *const bad[] = {"broken after a week, very sad","slow delivery and bad quality","want my money back"}, *const sizes[] = {"small","medium","large"}, *const hosts[] = {"gmail.com","firma.de","uni.edu"};
    gf_random g; size_t i, j, right = 0; gf_records d; gf_records_config c; gf_records_model m; gf_records_report r; void *memory; double scores[8], phi[FIELDS+4]; gf_records_prediction p;
    gf_random_init(&g, 5); memset(&c, 0, sizeof c); c.target = "churn"; c.search.trials = 3;
    for (i = 0; i < 12; ++i) name(i, ((const char *const[]){"id","email","plan","age","price","review","size","since","empty","code","tags","churn"})[i]);
    for (i = 0; i < ROWS; ++i) {
        size_t plan = (size_t)gf_random_below(&g, 4), happy = (size_t)gf_random_below(&g, 2), host = (size_t)gf_random_below(&g, 3), size = (size_t)gf_random_below(&g, 3), code = (size_t)gf_random_below(&g, 6); double age = 20+gf_random_uniform(&g)*50, score;
        snprintf(cells[i][0], WIDTH, "K%05lu", (unsigned long)(i*7919%100003)); snprintf(cells[i][1], WIDTH, "user%lu@%s", (unsigned long)i, hosts[host]); snprintf(cells[i][2], WIDTH, "%s", plans[plan]);
        if (gf_random_uniform(&g) < .1) snprintf(cells[i][3], WIDTH, "%s", i%2 ? "NA" : ""); else snprintf(cells[i][3], WIDTH, "%.0f", age);
        snprintf(cells[i][4], WIDTH, "%lu.%03lu,%02lu EUR", (unsigned long)(1+i%3), (unsigned long)(i*37%1000), (unsigned long)(i%100)); snprintf(cells[i][5], WIDTH, "%s", happy ? good[gf_random_below(&g, 3)] : bad[gf_random_below(&g, 3)]); snprintf(cells[i][6], WIDTH, "%s", sizes[size]);
        snprintf(cells[i][7], WIDTH, "2024-%02lu-%02lu", (unsigned long)(1+i%12), (unsigned long)(1+i%28)); snprintf(cells[i][8], WIDTH, "x"); snprintf(cells[i][9], WIDTH, "%lu", (unsigned long)code); snprintf(cells[i][10], WIDTH, "%s;%s", i%2 ? "red car" : "blue car", i%3 ? "new" : "used");
        score = 2.5*(double)!happy+(code == 1 || code == 4 ? 1.5 : 0)+(host == 0 ? .8 : 0)+(plan == 1 ? -1.5 : 0)+.6*(double)size-2.2+.3*gf_random_normal(&g); snprintf(cells[i][11], WIDTH, " %s", score > 0 ? "yes" : "no");
    }
    puts("churn:"); d = table(KEEP, 12); CHECK_OK(fit(&d, &c, &memory, &m, &r)); show(&r); room(&m); d = table(ROWS, 12);
    CHECK(columns[0].ignored && columns[8].ignored && columns[11].ignored && columns[1].kind == GF_SCHEMA_EMAIL && columns[4].kind == GF_SCHEMA_FORMATTED_NUMBER && columns[6].kind == GF_SCHEMA_ORDINAL && columns[7].kind == GF_SCHEMA_DATETIME && columns[3].missing > 40);
    CHECK(r.time_field == 7); /* the only date orders the records */
    for (i = KEEP; i < ROWS; ++i) { double y; p = predict(&m, NULL, i, 12, scores); CHECK_OK(gf_records_target(&m, d.cells+i*12, 12, &y)); right += y == (double)p.class_index; } printf("  held out %.3f\n", (double)right/(ROWS-KEEP)); CHECK(right > (ROWS-KEEP)*.85); reload(&m, 12);
    { gf_auto_explanation e; double sum; CHECK_OK(gf_records_explain(&m, NULL, d.cells, 12, 1, &e, phi, m.group_count, scratch, scratch_n, text, sizeof text)); for (sum = e.base, i = 0; i < m.group_count; ++i) sum += phi[i]; CHECK_NEAR(sum, e.value, 1e-9); }
    { gf_importance imp[FIELDS]; double drops[FIELDS*5]; static size_t order[ROWS]; gf_text_span row[FIELDS]; double *more; size_t n = m.scratch_doubles+2; d.rows = 300; more = malloc(n*sizeof *more); CHECK(more); CHECK_OK(gf_records_importance(&m, &d, 5, 1, imp, drops, order, row, more, n, text, sizeof text)); for (i = 0; i < 3; ++i) printf("  %s matters %.3f\n", names[m.inputs[imp[i].feature].field].data, imp[i].mean); CHECK(m.inputs[imp[0].feature].field == 5); free(more); }
    CHECK_STATUS(gf_records_predict(&m, NULL, d.cells, 12, scores, 2, &p, scratch, scratch_n, text, 10), GF_BUFFER_TOO_SMALL); snprintf(cells[0][3], WIDTH, "old"); d = table(KEEP, 12); CHECK_STATUS(gf_records_predict(&m, NULL, d.cells, 12, scores, 2, &p, scratch, scratch_n, text, sizeof text), GF_INVALID_FORMAT); snprintf(cells[0][3], WIDTH, "33"); free(memory);
    /* rules, random folds, a threshold for a named class and weights */
    { static const gf_threshold_goal goal = {GF_THRESHOLD_F1, 0, 0, 0}; static const char *const ignore[] = {"email","since","tags"}; static const gf_text_span levels[] = {{"Small",5},{"MEDIUM",6},{"large",5}}; gf_records_rule rules[3]; memset(rules, 0, sizeof rules); rules[0].column = "review"; rules[0].encoding = GF_ENCODING_NGRAMS; rules[1].column = "size"; rules[1].levels = levels; rules[1].level_count = 3; rules[2].column = "code"; rules[2].encoding = GF_ENCODING_CATEGORIES;
      puts("rules:"); c.rules = rules; c.rule_count = 3; c.ignore = ignore; c.ignore_count = 3; c.time = "-"; c.search.threshold = &goal; c.positive = "no"; c.weight = "code"; c.search.without_networks = c.search.without_ensembles = 1; c.search.without_tuning = 1; d = table(KEEP, 12); CHECK_OK(fit(&d, &c, &memory, &m, &r)); room(&m); show(&r);
      CHECK(columns[5].encoding == GF_ENCODING_NGRAMS && !columns[5].trial_count && columns[9].ignored && m.model.has_threshold && m.labels[1].length == 2 && r.time_field == SIZE_MAX); reload(&m, 12); free(memory); }
    /* daily sales of two shops with a weekly rhythm: lags win, a history feeds them */
    puts("sales:"); memset(names, 0, sizeof names); name(0, "day"); name(1, "shop"); name(2, "sales"); memset(&c, 0, sizeof c); c.target = "sales"; c.entity = "shop"; c.task = GF_RECORDS_REGRESSION; c.search.trials = 3; c.search.without_networks = 1;
    { double level[2] = {0, 0}, truth[ROWS], rhythm[2][7]; for (i = 0; i < 14; ++i) rhythm[i/7][i%7] = 4*gf_random_normal(&g);
      for (i = 0; i < ROWS; ++i) { size_t shop = i%2, day = i/2; level[shop] = .8*level[shop]+gf_random_normal(&g); truth[i] = 20+level[shop]+rhythm[shop][day%7]; snprintf(cells[i][0], WIDTH, "%lu", (unsigned long)(1704067200+day*86400)); snprintf(cells[i][1], WIDTH, "%s", shop ? "north" : "south"); snprintf(cells[i][2], WIDTH, "%.3f", truth[i]); }
      name(0, "timestamp"); d = table(KEEP, 3); CHECK_OK(fit(&d, &c, &memory, &m, &r)); show(&r); room(&m); CHECK(m.derived_count == 3 && m.derived[1].steps == 7 && m.derived[2].kind == GF_SERIES_MEAN && m.derived[2].steps == 7 && r.time_field == 0); CHECK(strstr(r.search.results[r.search.winner].name, "lags")); reload(&m, 3); d = table(ROWS, 3);
      { gf_records_history h; size_t need, field = 0; const gf_series_feature *f; char name[40]; void *past; double with = 0, without = 0; size_t inside = 0; CHECK_OK(gf_records_history_memory(&m, 2, &need)); past = malloc(need); CHECK(past); CHECK_OK(gf_records_history_init(&h, &m, 2, past, need));
        for (i = 0; i < ROWS; ++i) { if (i >= KEEP) { p = predict(&m, &h, i, 3, scores); with += (p.value-truth[i])*(p.value-truth[i])/(ROWS-KEEP); inside += truth[i] >= p.low && truth[i] <= p.high; CHECK(p.has_interval == r.search.has_interval); p = predict(&m, NULL, i, 3, scores); without += (p.value-truth[i])*(p.value-truth[i])/(ROWS-KEEP); } CHECK_OK(gf_records_history_add(&h, &m, d.cells+i*3, 3, truth[i])); }
        printf("  RMSE %.3f with history, %.3f without, interval held %.2f\n", sqrt(with), sqrt(without), (double)inside/(ROWS-KEEP)); CHECK(sqrt(with) < .7*sqrt(without)); snprintf(cells[0][1], WIDTH, "west"); d = table(ROWS, 3); CHECK_STATUS(gf_records_history_add(&h, &m, d.cells, 3, 1), GF_BUFFER_TOO_SMALL);
        for (j = 0; j < m.group_count; ++j) { CHECK_OK(gf_records_group(&m, j, &field, &f)); CHECK(gf_records_group_name(&m, j, name, sizeof name) == strlen(name)); CHECK(!f == (j < m.input_count)); }
        CHECK(field == 2 && f && f->steps == 7 && !strcmp(name, "sales mean 7")); free(past); } free(memory); }
    snprintf(cells[5][2], WIDTH, "none"); d = table(KEEP, 3); CHECK_STATUS(fit(&d, &c, &memory, &m, &r), GF_INVALID_FORMAT); CHECK(r.error_row == 5 && r.error_field == 2); free(memory); c.target = "nothing"; CHECK_STATUS(fit(&d, &c, &memory, &m, &r), GF_INVALID_ARGUMENT); free(memory);
    free(scratch); puts("raw record tests passed"); return 0;
}
