/* SPDX-License-Identifier: Apache-2.0 */
/* Generated data sets with a known structure. */
#include "cli.h"
#include "gofast/random.h"
#include <math.h>
typedef void (*generator)(buffer *b, size_t rows, gf_random *g);
static double normal(gf_random *g) { return gf_random_normal(g); }
static size_t pick(gf_random *g, size_t n) { return (size_t)gf_random_below(g, n); }
static void orders(buffer *b, size_t rows, gf_random *g) {
    static const char *const yes[] = {"ja","nein"}; size_t i; put(b, "order;ordered;packing;price;discount;express;weight;shop;late\n");
    for (i = 0; i < rows; ++i) { size_t hour = pick(g, 24), minutes = 5+pick(g, 90), express = pick(g, 2); double price = exp(3+normal(g)), weight = fabs(3+4*normal(g))+.1, score = (hour > 17 ? 1.8 : -.6)+.03*((double)minutes-45)+(express ? .9 : -.9)+.12*(weight-4)+.4*normal(g);
        put(b, "K%zu;%02zu.%02zu.2026 %02zu:%02zu;", 100000+i*7919%899981, 1+pick(g, 28), 1+pick(g, 12), hour, pick(g, 60)); if (i%25 == 7) put(b, "NA;"); else put(b, "%zu min;", minutes); put(b, "\xe2\x82\xac %.0f,%02zu;%zu %%;%s;%.0f,%zu kg;Berlin;%s\n", floor(price), pick(g, 100), 5*pick(g, 5), yes[express], floor(weight), pick(g, 10), score > 0 ? "late" : "on time"); }
}
static void tickets(buffer *b, size_t rows, gf_random *g) {
    static const char *const topic[4][5] = {{"invoice is wrong","charged twice this month","please send my invoice again","refund has not arrived","the payment failed"},{"cannot log in","password reset does not work","my account is locked","two factor code never arrives","login page shows an error"},{"the app crashes on start","search is very slow","export button does nothing","error 500 when saving","the page stays empty"},{"how do I add a user","where can I change my address","is there a dark mode","can you explain the plans","do you have an API"}}, *const label[] = {"billing","access","bug","question"}, *const opening[] = {"Hello,","Hi team,","Good morning,","Urgent:",""}, *const tiers[] = {"bronze","silver","gold"}; size_t i;
    put(b, "subject,tier,topic\n"); for (i = 0; i < rows; ++i) { size_t t = pick(g, 4), s = gf_random_uniform(g) < .06 ? pick(g, 4) : t; put(b, "\"%s %s\",%s,%s\n", opening[pick(g, 5)], topic[s][pick(g, 5)], tiers[pick(g, 3)], label[t]); }
}
static void meter(buffer *b, size_t rows, gf_random *g) { double noise = 0; size_t i; put(b, "timestamp,load\n"); for (i = 0; i < rows; ++i) { double hour = (double)(i%24), day = (double)(i/24%7); noise = .8*noise+.25*normal(g); put(b, "%llu,%.3f\n", 1767225600ULL+3600ULL*i, 5+2*sin((hour-7)*.2618)+(day > 4 ? -1.2 : 0)+(hour > 17 && hour < 22 ? 1.5 : 0)+noise); } }
static void spirals(buffer *b, size_t rows, gf_random *g) { size_t i; put(b, "x,y,arm\n"); for (i = 0; i < rows; ++i) { double t = 1+8*gf_random_uniform(g), a = t+3.14159265*(double)(i%2); put(b, "%.4f,%.4f,%s\n", t*cos(a)+.2*normal(g), t*sin(a)+.2*normal(g), i%2 ? "a" : "b"); } }
static void houses(buffer *b, size_t rows, gf_random *g) { static const char *const area[] = {"centre","north","south","harbour"}; static const double extra[] = {90, 20, 35, 120}; size_t i; put(b, "area_m2,rooms,built,district,garden,price\n"); for (i = 0; i < rows; ++i) { double m = 35+130*gf_random_uniform(g); size_t d = pick(g, 4), garden = pick(g, 2), built = 1900+pick(g, 125); put(b, "%.0f,%.0f,%zu,%s,%s,%.0f\n", m, floor(m/28+gf_random_uniform(g)*1.5)+1, built, area[d], garden ? "yes" : "no", 1000*(20+m*(2.2+extra[d]/100)+(garden ? 25 : 0)+(built > 2000 ? 40 : 0)+12*normal(g))); } }
static void drift(buffer *b, size_t rows, gf_random *g) { size_t i; put(b, "a,b,c,concept,label\n"); for (i = 0; i < rows; ++i) { double a = gf_random_uniform(g), c = gf_random_uniform(g), d = gf_random_uniform(g); int second = i >= rows/2, up = second ? a+d < .9 : a+c > 1.1; if (gf_random_uniform(g) < .05) up = !up; put(b, "%.4f,%.4f,%.4f,%d,%s\n", a, c, d, second, up ? "up" : "down"); } }
static const struct { const char *name, *task, *target, *ignore, *about; size_t rows; generator make; char comma; } sets[] = {
    {"orders","classification","late",NULL,"dates, prices, durations and weights in German formats",3000,orders,';'},{"tickets","classification","topic",NULL,"short texts of a help desk",2000,tickets,','},{"smart-meter","regression","load",NULL,"hourly load with a daily and weekly rhythm; earlier values win",2500,meter,','},
    {"spirals","classification","arm",NULL,"two arms that no straight line separates",2000,spirals,','},{"houses","regression","price",NULL,"prices with an effect of district and size",2000,houses,','},{"drift","classification","label","concept","a stream whose concept changes in the middle; for the command stream",10000,drift,','}};
#define COUNT(a) (sizeof (a)/sizeof *(a))
int command_datasets(int argc, char **argv) { size_t i; int s = parse_args(argc, argv, NULL, 0, "datasets", NULL, 0); if (s) return s == -2 ? 0 : 2; for (i = 0; i < COUNT(sets); ++i) printf("%-12s %-15s target %-6s %6zu rows  %s\n", sets[i].name, sets[i].task, sets[i].target, sets[i].rows, sets[i].about); return 0; }
int command_try(int argc, char **argv) {
    const char *name = NULL, *save = NULL; size_t rows = 0, seed = 1, k; int i, n = 0, own = 0; char **rest = need((size_t)argc+8, sizeof *rest), comma[2] = {0,0}, path[] = "gofast-try.csv"; buffer b = {NULL,0,0}; gf_random g; int result;
    for (i = 0; i < argc; ++i) { const char *a = argv[i]; if (i+1 < argc && !strcmp(a, "-rows")) rows = (size_t)strtoul(argv[++i], NULL, 10); else if (i+1 < argc && !strcmp(a, "-save")) save = argv[++i]; else if (i+1 < argc && !strcmp(a, "-seed")) seed = (size_t)strtoul(argv[++i], NULL, 10); else if (!name && a[0] != '-' && (i == 0 || argv[i-1][0] != '-')) name = a; else if (!strcmp(a, "-h") || !strcmp(a, "--help")) { printf("usage: gofast try <data set> [-rows n] [-seed n] [-save file] [options of auto]\n"); free(rest); return 0; } else rest[n++] = argv[i]; }
    if (!name) { free(rest); return fail("usage: gofast try <data set>; \"gofast datasets\" lists them"); }
    for (k = 0; k < COUNT(sets) && strcmp(sets[k].name, name); ++k) {}
    if (k == COUNT(sets)) { free(rest); return fail("no data set \"%s\"; \"gofast datasets\" lists them", name); }
    if (rows > 10000000) { free(rest); return fail("too many rows"); }
    gf_random_init(&g, seed); sets[k].make(&b, rows ? rows : sets[k].rows, &g); if (!save) { save = path; own = 1; } if (write_all(save, b.text, b.length)) return 2;
    free(b.text); comma[0] = sets[k].comma; rest[n++] = (char *)(uintptr_t)save; rest[n++] = (char *)"-target"; rest[n++] = (char *)(uintptr_t)sets[k].target; rest[n++] = (char *)"-comma"; rest[n++] = comma; if (sets[k].ignore) { rest[n++] = (char *)"-ignore"; rest[n++] = (char *)(uintptr_t)sets[k].ignore; }
    result = command_auto(n, rest, 0); if (own) remove(path); free(rest); return result;
}
