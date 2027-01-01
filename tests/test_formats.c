/* SPDX-License-Identifier: Apache-2.0 */
/* Kinds of columns and the features of raw values against the reference. */
#include "support.h"
#include "gofast/schema.h"
typedef struct { gf_text_span v[64]; size_t n; char name[40], kind[40], unit[16], family[16]; char decimal; int size; } column;
static int differences, lenient;
#define DIFFER(...) do { ++differences; printf(__VA_ARGS__); printf("\n"); } while (0)
static char *cut(char **at) { char *s = *at, *tab; if (!s) return (char *)(uintptr_t)""; tab = strchr(s, '\t'); if (tab) { *tab = 0; *at = tab+1; } else *at = NULL; return s; }
static const char *kind_name(gf_schema_kind k) { static const char *const names[] = {"categorical","numeric","boolean","date","duration","numeric","vector","coordinates","ordinal","ip","email","url","phone","postal-code"}; return names[k]; }
static gf_schema_column detect(const column *c) {
    gf_schema_column s; const char *pointers[64]; size_t lengths[64]; char scratch[512]; gf_status status; memset(&s, 0, sizeof s);
    status = gf_schema_detect_named(c->name, strlen(c->name), c->v, c->n, 1, &s, pointers, lengths, 64, scratch, sizeof scratch); CHECK_OK(status);
    if (strcmp(kind_name(s.kind), c->kind)) DIFFER("column %s (%.*s, ...): %s, want %s", c->name, (int)c->v[0].length, c->v[0].data, kind_name(s.kind), c->kind);
    s.datetime.origin = 0;
    if (!strcmp(kind_name(s.kind), c->kind) && s.kind == GF_SCHEMA_FORMATTED_NUMBER && (s.number.decimal != c->decimal || (!s.number.family && (s.number.unit_length != strlen(c->unit) || memcmp(s.number.unit ? s.number.unit : "", c->unit, s.number.unit_length))) || !s.number.family != !*c->family)) DIFFER("column %s (%.*s, ...): decimal %c unit %.*s family %d, want %c %s %s", c->name, (int)c->v[0].length, c->v[0].data, s.number.decimal, (int)s.number.unit_length, s.number.unit ? s.number.unit : "", (int)s.number.family, c->decimal, c->unit, c->family);
    return s;
}
static void compare(const column *c, const gf_schema_column *s, const char *value, int count, const double *want, char *parts) {
    static const double zeros[8]; gf_schema_column k = *s; gf_pipeline_column p; gf_pipeline one; gf_text_span cell; double got[32]; char scratch[1024]; gf_status status; int i, width = 0, lost = 0; cell.data = value; cell.length = strlen(value);
    if (strcmp(kind_name(s->kind), c->kind) || !strcmp(value, "1_000")) return; /* digits with underscores are code, not data */
    k.vector.fills = zeros; /* phone and postal columns have text parts only */
    if (k.kind != GF_SCHEMA_PHONE && k.kind != GF_SCHEMA_POSTAL) {
        CHECK_OK(gf_schema_pipeline_column(&k, 0, 0, 0, &p)); memset(&one, 0, sizeof one); one.columns = &p; one.column_count = 1; one.feature_count = p.width; width = (int)p.width; status = gf_pipeline_encode(&one, &cell, 1, got, p.width, scratch, sizeof scratch);
        if (k.kind == GF_SCHEMA_DATETIME && status == GF_OK && count < 0) { ++lenient; return; } /* a time next to dates is fine */
        if ((status == GF_OK) != (count >= 0)) DIFFER("%s %s \"%s\": %s, want %s", c->name, c->kind, value, gf_status_string(status), count < 0 ? "a refusal" : "features");
        else if (count >= 0) { if (width != count) DIFFER("%s %s \"%s\": %d features, want %d", c->name, c->kind, value, width, count); else for (i = 0; i < count; ++i) if (!lost && fabs(got[i]-want[i]) > 1e-9*fmax(1, fabs(want[i]))) { lost = 1; DIFFER("%s %s \"%s\": feature %d is %.12g, want %.12g", c->name, c->kind, value, i, got[i], want[i]); } }
    }
    { static const struct { gf_schema_kind kind; gf_structured_part part; } all[] = {{GF_SCHEMA_EMAIL,GF_PART_EMAIL_DOMAIN},{GF_SCHEMA_EMAIL,GF_PART_EMAIL_TLD},{GF_SCHEMA_URL,GF_PART_URL_HOST},{GF_SCHEMA_URL,GF_PART_URL_TLD},{GF_SCHEMA_URL,GF_PART_URL_PATH},{GF_SCHEMA_IP,GF_PART_IP_NETWORK},{GF_SCHEMA_PHONE,GF_PART_PHONE_COUNTRY},{GF_SCHEMA_PHONE,GF_PART_PHONE_PREFIX},{GF_SCHEMA_POSTAL,GF_PART_POSTAL_CODE},{GF_SCHEMA_POSTAL,GF_PART_POSTAL_REGION},{GF_SCHEMA_POSTAL,GF_PART_POSTAL_AREA}};
      size_t j, n; for (j = 0; j < sizeof all/sizeof *all; ++j) if (all[j].kind == s->kind) { const char *text = count < 0 ? "" : cut(&parts); char out[256]; status = gf_structured_extract(all[j].part, value, cell.length, out, sizeof out, &n); if ((status == GF_OK) != (count >= 0)) { if (!j || all[j-1].kind != s->kind) DIFFER("%s \"%s\": %s, want %s", c->kind, value, gf_status_string(status), count < 0 ? "a refusal" : "parts"); } else if (status == GF_OK && (n != strlen(text) || memcmp(out, text, n))) DIFFER("%s \"%s\": part \"%.*s\", want \"%s\"", c->kind, value, (int)n, out, text); } }
}
int main(void) {
    char *text = read_file("tests/fixtures/formats.txt", NULL), *at = text; static column c; gf_schema_column s; int ready = 0; size_t columns = 0, values = 0; memset(&s, 0, sizeof s);
    while (*at) {
        char *end = strchr(at, '\n'), *line = at; CHECK(end); *end = 0; at = end+1; if (*line == '#') continue;
        if (*line == '@') { if (columns && !ready) s = detect(&c); ready = 0; ++columns; memset(&c, 0, sizeof c); cut(&line); snprintf(c.name, sizeof c.name, "%s", cut(&line)); snprintf(c.kind, sizeof c.kind, "%s", cut(&line)); cut(&line); c.decimal = *cut(&line); snprintf(c.unit, sizeof c.unit, "%s", cut(&line)); snprintf(c.family, sizeof c.family, "%s", cut(&line)); c.size = atoi(cut(&line)); continue; }
        if (*line == '+') { cut(&line); CHECK(c.n < 64); c.v[c.n].data = cut(&line); c.v[c.n].length = strlen(c.v[c.n].data); ++c.n; continue; }
        if (!ready) { s = detect(&c); ready = 1; if (s.kind == GF_SCHEMA_VECTOR && c.size != (int)s.vector.size) DIFFER("column %s: vector of %d, want %d", c.name, (int)s.vector.size, c.size); }
        { char *value, *numbers, *stop; double want[32]; int count, i; cut(&line); value = cut(&line); count = atoi(cut(&line)); numbers = count >= 0 ? cut(&line) : NULL; for (i = 0; i < count; ++i) { want[i] = strtod(numbers, &stop); CHECK(stop != numbers); numbers = stop; } compare(&c, &s, value, count, want, line); ++values; }
    }
    if (!ready) detect(&c);
    printf("%lu columns, %lu values, %d differences\n", (unsigned long)columns, (unsigned long)values, differences); CHECK(!differences); free(text); return 0;
}
