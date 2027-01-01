/* SPDX-License-Identifier: Apache-2.0 */
/* Online forests on raw records: training, learning on, files. */
#include "support.h"
#include "gofast/records.h"
enum { ROWS = 2400, START = 800, FIELDS = 5, WIDTH = 32 };
static char cells[ROWS][FIELDS][WIDTH]; static gf_text_span spans[ROWS*FIELDS], names[FIELDS]; static gf_records_column columns[FIELDS]; static char text[1024];
static double scratch[8192];
static void make(int regression) { /* the concept changes at row 1500 */
    static const char *const headers[] = {"price","color","minutes","noise","target"}, *const colors[] = {"red","green","blue"}; gf_random g; size_t i, f; gf_random_init(&g, 3);
    for (f = 0; f < FIELDS; ++f) { names[f].data = headers[f]; names[f].length = strlen(headers[f]); }
    for (i = 0; i < ROWS; ++i) {
        double price = 5+20*gf_random_uniform(&g), minutes = floor(60*gf_random_uniform(&g)), score; size_t color = (size_t)gf_random_below(&g, 3);
        score = (price-15)/5+(color == 1 ? 2 : color == 2 ? -1.5 : 0); if (i >= 1500) score = -score; score += .3*gf_random_normal(&g);
        snprintf(cells[i][0], WIDTH, "%.2f EUR", price); snprintf(cells[i][1], WIDTH, "%s", colors[color]); if (i%20 == 3) snprintf(cells[i][2], WIDTH, "NA"); else snprintf(cells[i][2], WIDTH, "%.0f min", minutes);
        snprintf(cells[i][3], WIDTH, "%.3f", gf_random_normal(&g)); if (regression) snprintf(cells[i][4], WIDTH, "%.3f", 100+10*score); else snprintf(cells[i][4], WIDTH, "%s", score > 0 ? "yes" : "no");
        for (f = 0; f < FIELDS; ++f) { spans[i*FIELDS+f].data = cells[i][f]; spans[i*FIELDS+f].length = strlen(cells[i][f]); }
    }
}
static gf_status fit(size_t rows, const gf_records_config *c, void **memory, gf_records_model *m, gf_records_report *r) {
    gf_records d; size_t bytes = 1000; gf_status status; int tries = 0; d.cells = spans; d.rows = rows; d.fields = FIELDS; d.names = names; r->columns = columns;
    for (;;) { *memory = malloc(bytes); CHECK(*memory); status = gf_records_fit(&d, c, *memory, bytes, m, r); if (status != GF_BUFFER_TOO_SMALL) return status; free(*memory); CHECK(++tries < 6 && r->needed > bytes); bytes = r->needed; }
}
static unsigned char *file_of(const gf_records_model *m, size_t *bytes) {
    size_t written; unsigned char *file; CHECK_OK(gf_records_size(m, bytes)); file = malloc(*bytes); CHECK(file);
    CHECK_STATUS(gf_records_write(m, file, *bytes-1, &written), GF_BUFFER_TOO_SMALL); CHECK_OK(gf_records_write(m, file, *bytes, &written)); CHECK(written == *bytes); return file;
}
static void *read_model(const unsigned char *file, size_t bytes, gf_records_model *m) {
    size_t need; void *memory; CHECK_OK(gf_records_open(file, bytes, &need)); memory = malloc(need); CHECK(memory); CHECK_STATUS(gf_records_read(file, bytes, memory, need-8, m), GF_BUFFER_TOO_SMALL); CHECK_OK(gf_records_read(file, bytes, memory, need, m)); return memory;
}
static double learn(gf_records_model *m, size_t from, size_t to, size_t *replaced) {
    size_t i, k = m->label_count ? m->label_count : 1; double sum = 0, scores[3], y; gf_records_prediction p, q; *replaced = 0; CHECK(m->scratch_doubles <= sizeof scratch/sizeof *scratch);
    for (i = from; i < to; ++i) {
        size_t n; const gf_text_span *row = spans+i*FIELDS; CHECK_OK(gf_records_predict(m, NULL, row, FIELDS, scores, k, &q, scratch, m->scratch_doubles, text, sizeof text));
        CHECK_OK(gf_records_learn(m, NULL, row, FIELDS, 1, scores, k, &p, &n, scratch, m->scratch_doubles, text, sizeof text)); *replaced += n; CHECK(p.value == q.value && p.class_index == q.class_index); /* predicted before it was learned */
        CHECK_OK(gf_records_target(m, row, FIELDS, &y)); sum += m->label_count ? (double)p.class_index == y : fabs(p.value-y);
    }
    return sum/(double)(to-from);
}
static uint32_t crc32(const unsigned char *data, size_t count) { uint32_t crc = UINT32_C(0xffffffff); size_t i; int bit; for (i = 0; i < count; ++i) { crc ^= data[i]; for (bit = 0; bit < 8; ++bit) crc = crc >> 1 ^ (crc & 1 ? UINT32_C(0xedb88320) : 0); } return ~crc; }
static void seal(unsigned char *file, size_t bytes) { uint32_t sum = crc32(file, bytes-4); int i; for (i = 0; i < 4; ++i) file[bytes-4+(size_t)i] = (unsigned char)(sum >> 8*i); }
/* Damage below a valid checksum is found, or gives a model that works. */
static void damage(const unsigned char *good, size_t bytes, int rounds) {
    unsigned char *file = malloc(bytes); gf_random g; int i, refused = 0; CHECK(file); gf_random_init(&g, 11);
    for (i = 0; i < rounds; ++i) {
        size_t at = 8+(size_t)gf_random_below(&g, bytes-12), need, k; gf_records_model m; void *memory; double scores[3]; gf_records_prediction p; gf_status status; memcpy(file, good, bytes);
        if (i%3) file[at] ^= (unsigned char)(1u << gf_random_below(&g, 8)); else memset(file+at, i%2 ? 0xff : 0, bytes-4-at < 8 ? bytes-4-at : 8);
        seal(file, bytes); if (gf_records_open(file, bytes, &need) != GF_OK || need > 50000000) { ++refused; continue; }
        memory = malloc(need); CHECK(memory); status = gf_records_read(file, bytes, memory, need, &m);
        if (status == GF_OK && m.scratch_doubles <= sizeof scratch/sizeof *scratch && m.label_count <= 3 && m.field_count == FIELDS) { k = m.label_count ? m.label_count : 1; for (at = 0; at < 3; ++at) { size_t n; status = gf_records_learn(&m, NULL, spans+at*FIELDS, FIELDS, 1, scores, k, &p, &n, scratch, m.scratch_doubles, text, sizeof text); (void)status; } }
        free(memory);
    }
    printf("  %d of %d damaged files refused\n", refused, rounds); CHECK(refused > rounds/10); free(file);
}
static void run(int regression) {
    gf_hoeffding_forest_config f; gf_records_config c; gf_records_model m, back; gf_records_report r; gf_auto_explanation e; void *memory, *second; unsigned char *file, *other; size_t bytes, size, replaced, again, need, i; double before, after, late, phi[FIELDS], scores[3], sum; gf_records_prediction p;
    make(regression); memset(&f, 0, sizeof f); memset(&c, 0, sizeof c); c.target = "target"; c.without_encoding_search = 1; c.search.forest = &f; f.tree.grace = 50; f.tree.max_leaves = 40; f.trees = 6;
    CHECK_OK(fit(START, &c, &memory, &m, &r)); CHECK(r.search.count == 1 && r.search.winner == 0 && r.search.results[0].learner == GF_AUTO_FOREST && m.model.member_count == 1 && m.model.members[0].forest); CHECK(m.model.members[0].forest->samples == START);
    printf("%s: test then train %.3f +- %.3f, %lu leaves\n", regression ? "regression" : "classification", r.search.results[0].measured.mean, r.search.results[0].measured.standard_deviation, (unsigned long)gf_hoeffding_forest_leaves(m.model.members[0].forest));
    before = learn(&m, START, 1500, &replaced); file = file_of(&m, &bytes); second = read_model(file, bytes, &back);
    after = learn(&m, 1500, 1700, &replaced); CHECK(learn(&back, 1500, 1700, &again) == after && again == replaced); late = learn(&m, 1900, ROWS, &i); CHECK(learn(&back, 1900, ROWS, &again) == late && again == i); replaced += i;
    other = file_of(&back, &size); free(file); file = file_of(&m, &bytes); CHECK(size == bytes && !memcmp(file, other, size)); free(other); /* the same model to the last bit */
    printf("  before the change %.3f, right after it %.3f, later %.3f; %lu trees replaced; file %.0f KB, memory %.0f KB\n", before, after, late, (unsigned long)replaced, (double)bytes/1e3, (double)back.bytes/1e3);
    if (regression) CHECK(before < 8 && after > 1.5*before && late < .6*after); else CHECK(before > .85 && after < before && late > after+.05);
    CHECK(replaced > 0);
    { static unsigned char graph[64]; static double copy[4096]; size_t n; CHECK_STATUS(gf_onnx_auto_write(&m.model, copy, sizeof copy, graph, sizeof graph, &n), GF_INVALID_FORMAT); } /* ONNX has no such trees */
    /* explanations add up */
    CHECK_OK(gf_records_explain_scratch(&m, &need)); CHECK(need <= sizeof scratch/sizeof *scratch); CHECK_OK(gf_records_predict(&m, NULL, spans, FIELDS, scores, m.label_count ? m.label_count : 1, &p, scratch, need, text, sizeof text)); CHECK_OK(gf_records_explain(&m, NULL, spans, FIELDS, p.class_index, &e, phi, m.group_count, scratch, need, text, sizeof text)); for (sum = e.base, i = 0; i < m.group_count; ++i) sum += phi[i]; CHECK_NEAR(sum, e.value, 1e-9);
    /* refused records change nothing */
    { gf_text_span row[FIELDS]; size_t n, k = m.label_count ? m.label_count : 1; uint64_t seen = m.model.members[0].forest->samples; memcpy(row, spans, sizeof row); row[4].data = ""; row[4].length = 0; CHECK_STATUS(gf_records_learn(&m, NULL, row, FIELDS, 1, scores, k, &p, &n, scratch, need, text, sizeof text), regression ? GF_INVALID_ARGUMENT : GF_INVALID_FORMAT);
      row[4].data = "maybe"; row[4].length = 5; CHECK_STATUS(gf_records_learn(&m, NULL, row, FIELDS, 1, scores, k, &p, &n, scratch, need, text, sizeof text), GF_INVALID_FORMAT); CHECK_BAD(gf_records_learn(&m, NULL, spans, FIELDS, 0, scores, k, &p, &n, scratch, need, text, sizeof text)); CHECK_STATUS(gf_records_learn(&m, NULL, spans, FIELDS, 1, scores, k, &p, NULL, scratch, 1, text, sizeof text), GF_BUFFER_TOO_SMALL);
      CHECK_STATUS(gf_records_learn(&m, NULL, spans, FIELDS-1, 1, scores, k, &p, NULL, scratch, need, text, sizeof text), GF_DIMENSION_MISMATCH); CHECK_BAD(gf_records_learn(NULL, NULL, spans, FIELDS, 1, scores, k, &p, NULL, scratch, need, text, sizeof text)); CHECK(m.model.members[0].forest->samples == seen); }
    damage(file, bytes, 400); free(file); free(second); free(memory);
}
int main(void) {
    gf_hoeffding_forest_config f; gf_records_config c; gf_records_model m, back; gf_records_report r; gf_threshold_goal goal; void *memory, *second; unsigned char *file; size_t bytes, i, n; double weights[40], x[80], y[40], scores[2], work[64]; gf_auto_data d; gf_auto_config a; gf_auto_model plain; gf_auto_fit_report report; size_t label;
    run(0); run(1);
    /* so few rows that the trees still collect their first samples; and a threshold */
    make(0); memset(&f, 0, sizeof f); memset(&c, 0, sizeof c); memset(&goal, 0, sizeof goal); goal.objective = GF_THRESHOLD_F1; c.target = "target"; c.without_encoding_search = 1; c.search.forest = &f; c.search.threshold = &goal; f.drift = -1; f.trees = 3; f.tree.max_leaves = 20;
    CHECK_OK(fit(120, &c, &memory, &m, &r)); CHECK(m.model.has_threshold && m.model.threshold == r.search.threshold.value); file = file_of(&m, &bytes); second = read_model(file, bytes, &back); CHECK(learn(&m, 120, 600, &i) == learn(&back, 120, 600, &n) && i == n); damage(file, bytes, 200); free(file); free(memory); free(second);
    /* numbers with weights; a weight of 0 is not learned */
    for (i = 0; i < 40; ++i) { x[2*i] = (double)(i%10); x[2*i+1] = i%7 ? (double)(i%3) : NAN; y[i] = i%10 > 4; weights[i] = i%4 ? 2 : 0; }
    memset(&d, 0, sizeof d); memset(&a, 0, sizeof a); d.inputs = x; d.rows = 40; d.features = 2; d.targets = y; d.classes = 2; d.weights = weights; a.forest = &f; CHECK_OK(gf_auto_fit_memory(&d, &a, &bytes)); memory = malloc(bytes); CHECK(memory); CHECK_OK(gf_auto_fit(&d, &a, memory, bytes, &plain, &report)); CHECK(plain.members[0].forest->samples == 30 && plain.scratch_doubles <= 64);
    CHECK_OK(gf_auto_learn(&plain, x, 2, 1, 1, scores, 2, &label, &n, work, 64)); CHECK(plain.members[0].forest->samples == 31); CHECK_BAD(gf_auto_learn(&plain, x, 2, 2, 1, scores, 2, &label, &n, work, 64)); CHECK_BAD(gf_auto_learn(&plain, x, 2, .5, 1, scores, 2, &label, &n, work, 64)); CHECK_STATUS(gf_auto_learn(&plain, x, 1, 1, 1, scores, 2, &label, &n, work, 64), GF_DIMENSION_MISMATCH); CHECK_STATUS(gf_auto_learn(&plain, x, 2, 1, 1, scores, 2, &label, &n, work, 1), GF_BUFFER_TOO_SMALL);
    f.trees = 2000; CHECK_BAD(gf_auto_fit_memory(&d, &a, &bytes)); a.forest = NULL; a.without_trees = a.without_networks = a.without_ensembles = 1; free(memory); CHECK_OK(gf_auto_fit_memory(&d, &a, &bytes)); memory = malloc(bytes); CHECK_OK(gf_auto_fit(&d, &a, memory, bytes, &plain, &report)); CHECK_BAD(gf_auto_learn(&plain, x, 2, 1, 1, scores, 2, &label, &n, work, 64)); free(memory);
    puts("forest model tests passed"); return 0;
}
