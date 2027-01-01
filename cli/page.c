/* SPDX-License-Identifier: Apache-2.0 */
/* Text buffers and HTML pages without scripts, with plots as inline SVG. */
#include "cli.h"
#include <math.h>
#include <stdarg.h>
void put(buffer *b, const char *format, ...) {
    va_list v; int n; for (;;) { va_start(v, format); n = vsnprintf(b->text ? b->text+b->length : NULL, b->capacity-b->length, format, v); va_end(v); if (n < 0) return; if ((size_t)n < b->capacity-b->length) { b->length += (size_t)n; return; } { size_t want = 2*b->capacity+(size_t)n+256; char *more = realloc(b->text, want); if (!more) { fputs("gofast: out of memory\n", stderr); exit(2); } b->text = more; b->capacity = want; } }
}
void put_json(buffer *b, const char *s, size_t n) { size_t i; put(b, "\""); for (i = 0; i < n; ++i) { unsigned char c = (unsigned char)s[i]; if (c == '"' || c == '\\') put(b, "\\%c", c); else if (c < 32) put(b, "\\u%04x", c); else put(b, "%c", c); } put(b, "\""); }
void put_html(buffer *b, const char *s, size_t n) { size_t i; for (i = 0; i < n; ++i) { char c = s[i]; if (c == '<') put(b, "&lt;"); else if (c == '>') put(b, "&gt;"); else if (c == '&') put(b, "&amp;"); else if (c == '"') put(b, "&quot;"); else put(b, "%c", c); } }
void page_begin(buffer *b, const char *title, const char *subtitle) {
    put(b, "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>"); put_html(b, title, strlen(title));
    put(b, "</title><style>:root{color-scheme:light dark;--ink:#1f2328;--dim:#656d76;--line:#d0d7de;--back:#fff;--a:#0969da;--b:#bc4c00;--c:#1a7f37;--soft:#ddf4ff}@media(prefers-color-scheme:dark){:root{--ink:#e6edf3;--dim:#8d96a0;--line:#30363d;--back:#0d1117;--a:#58a6ff;--b:#f0883e;--c:#3fb950;--soft:#12263a}}body{font:15px/1.5 system-ui,sans-serif;color:var(--ink);background:var(--back);max-width:900px;margin:2rem auto;padding:0 1rem}h1{font-size:1.6rem;margin-bottom:0}h2{font-size:1.15rem;margin-top:2rem}p.sub{color:var(--dim);margin-top:.2rem}table{border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:.25rem .7rem;border-bottom:1px solid var(--line);text-align:left}td.n,th.n{text-align:right}tr.on td{background:var(--soft)}.scroll{overflow-x:auto}svg{max-width:100%%;height:auto}svg text{fill:var(--dim);font:12px system-ui,sans-serif}.axis{stroke:var(--line)}</style></head><body><h1>");
    put_html(b, title, strlen(title)); put(b, "</h1><p class=\"sub\">"); put_html(b, subtitle, strlen(subtitle)); put(b, "</p>\n");
}
void page_end(buffer *b) { put(b, "</body></html>\n"); }
static void heading(buffer *b, const char *title) { put(b, "<h2>"); put_html(b, title, strlen(title)); put(b, "</h2>\n"); }
void chart_bars(buffer *b, const char *title, const char *const *names, const double *v, const double *e, size_t n, size_t marked) {
    double low = 0, high = 0; size_t i; for (i = 0; i < n; ++i) if (isfinite(v[i])) { double x = v[i]+(e ? e[i] : 0); if (x > high) high = x; if (v[i] < low) low = v[i]; }
    if (high == low) high = low+1;
    heading(b, title); put(b, "<svg viewBox=\"0 0 860 %zu\" role=\"img\" aria-label=\"", 26*n+10); put_html(b, title, strlen(title)); put(b, "\">\n");
#define X(t) (190+560*((t)-low)/(high-low))
    for (i = 0; i < n; ++i) { double y = 8+26*(double)i; put(b, "<text x=\"180\" y=\"%.0f\" text-anchor=\"end\">", y+13); put_html(b, names[i], strlen(names[i])); put(b, "</text>"); if (!isfinite(v[i])) { put(b, "<text x=\"195\" y=\"%.0f\">not measured</text>\n", y+13); continue; }
        put(b, "<rect x=\"%.1f\" y=\"%.0f\" width=\"%.1f\" height=\"16\" rx=\"2\" fill=\"var(--%s)\"/>", X(fmin(0, v[i])), y, fmax(1, fabs(X(v[i])-X(0))), i == marked ? "b" : "a"); if (e && e[i] > 0) put(b, "<line x1=\"%.1f\" x2=\"%.1f\" y1=\"%.0f\" y2=\"%.0f\" stroke=\"var(--ink)\"/>", X(v[i]-e[i]), X(v[i]+e[i]), y+8, y+8); put(b, "<text x=\"760\" y=\"%.0f\">%.4g</text>\n", y+13, v[i]); }
#undef X
    put(b, "</svg>\n");
}
static void frame(buffer *b, double x0, double x1, double y0, double y1, const char *x_name, int powers) {
    int i; for (i = 0; i <= 4; ++i) { double y = 280-65*i; put(b, "<line class=\"axis\" x1=\"60\" x2=\"840\" y1=\"%.0f\" y2=\"%.0f\"/><text x=\"52\" y=\"%.0f\" text-anchor=\"end\">%.3g</text><text x=\"%.0f\" y=\"298\" text-anchor=\"middle\">%.4g</text>", y, y, y+4, powers ? pow(10, y0+(y1-y0)*i/4) : y0+(y1-y0)*i/4, 60+195.*i, x0+(x1-x0)*i/4); }
    put(b, "<text x=\"450\" y=\"316\" text-anchor=\"middle\">"); put_html(b, x_name, strlen(x_name)); put(b, "</text>\n");
}
static void bounds(const double *v, size_t n, double *lo, double *hi) { size_t i; for (i = 0; i < n; ++i) if (isfinite(v[i])) { if (v[i] < *lo) *lo = v[i]; if (v[i] > *hi) *hi = v[i]; } }
static void widen(double *lo, double *hi) { if (!(*lo <= *hi)) { *lo = 0; *hi = 1; } if (*lo == *hi) { *lo -= .5; *hi += .5; } }
static void draw_lines(buffer *b, const char *title, const char *x_name, const double *x, const line *lines, size_t count, size_t n, const double *marks, size_t nm, int powers) {
    static const char *const color[] = {"a","b","c","ink"}; double x0 = INFINITY, x1 = -INFINITY, y0 = INFINITY, y1 = -INFINITY; size_t i, k; bounds(x, n, &x0, &x1); for (k = 0; k < count; ++k) bounds(lines[k].values, n, &y0, &y1); widen(&x0, &x1); widen(&y0, &y1);
    heading(b, title); put(b, "<svg viewBox=\"0 0 860 340\" role=\"img\" aria-label=\""); put_html(b, title, strlen(title)); put(b, "\">\n"); frame(b, x0, x1, y0, y1, x_name, powers);
#define PX(v) (60+780*((v)-x0)/(x1-x0))
#define PY(v) (280-260*((v)-y0)/(y1-y0))
    for (i = 0; i < nm; ++i) if (marks[i] >= x0 && marks[i] <= x1) put(b, "<line x1=\"%.1f\" x2=\"%.1f\" y1=\"20\" y2=\"280\" stroke=\"var(--dim)\" stroke-dasharray=\"4 4\"/>\n", PX(marks[i]), PX(marks[i]));
    for (k = 0; k < count; ++k) { int pen = 0; put(b, "<path fill=\"none\" stroke=\"var(--%s)\" stroke-width=\"2\" d=\"", color[k%4]); for (i = 0; i < n; ++i) { if (!isfinite(lines[k].values[i])) { pen = 0; continue; } put(b, "%c%.1f %.1f", pen ? 'L' : 'M', PX(x[i]), PY(lines[k].values[i])); pen = 1; } put(b, "\"/><rect x=\"%zu\" y=\"326\" width=\"12\" height=\"4\" fill=\"var(--%s)\"/><text x=\"%zu\" y=\"332\">", 60+150*k, color[k%4], 78+150*k); put_html(b, lines[k].name, strlen(lines[k].name)); put(b, "</text>\n"); }
#undef PX
#undef PY
    put(b, "</svg>\n");
}
void chart_lines(buffer *b, const char *title, const char *x_name, const double *x, const line *lines, size_t count, size_t n, const double *marks, size_t nm) { draw_lines(b, title, x_name, x, lines, count, n, marks, nm, 0); }
/* Losses above 0 on a logarithmic scale, as the first epochs would squeeze the
 * rest into a flat line. */
void chart_losses(buffer *b, const char *title, const double *training, const double *validation, size_t n) {
    double *x = need(n, sizeof *x), *v[2], best = 0; line lines[2]; size_t i, k, count = 1; int powers = 1; const double *watched;
    for (i = 0; i < n; ++i) { powers = powers && training[i] > 0 && !(validation[i] <= 0); if (isfinite(validation[i])) count = 2; x[i] = (double)i+1; }
    watched = count == 2 ? validation : training; for (i = 1; i < n; ++i) if (watched[i] < watched[(size_t)best]) best = (double)i;
    ++best; for (k = 0; k < 2; ++k) { const double *from = k ? validation : training; v[k] = need(n, sizeof(double)); for (i = 0; i < n; ++i) v[k][i] = powers ? log10(from[i]) : from[i]; lines[k].values = v[k]; } lines[0].name = "training"; lines[1].name = "held out";
    draw_lines(b, title, "epoch; the dashed line marks the one that was kept", x, lines, count, n, &best, count == 2, powers); free(x); free(v[0]); free(v[1]);
}
void page_text(buffer *b, const char *title, const char *text, size_t n) { heading(b, title); put(b, "<div class=\"scroll\"><pre>"); put_html(b, text, n); put(b, "</pre></div>\n"); }
#define PX(v) (60+780*((v)-x0)/(x1-x0))
#define PY(v) (280-260*((v)-y0)/(y1-y0))
void chart_points(buffer *b, const char *title, const double *x, const double *y, size_t n) {
    double x0 = INFINITY, x1 = -INFINITY, y0, y1; size_t i, step = n/2000+1; bounds(x, n, &x0, &x1); bounds(y, n, &x0, &x1); widen(&x0, &x1); y0 = x0; y1 = x1;
    heading(b, title); put(b, "<svg viewBox=\"0 0 860 340\" role=\"img\" aria-label=\""); put_html(b, title, strlen(title)); put(b, "\">\n"); frame(b, x0, x1, y0, y1, "actual value; predictions on the line are exact", 0); put(b, "<line x1=\"60\" y1=\"280\" x2=\"840\" y2=\"20\" stroke=\"var(--dim)\"/>\n");
    for (i = 0; i < n; i += step) if (isfinite(x[i]) && isfinite(y[i])) put(b, "<circle cx=\"%.1f\" cy=\"%.1f\" r=\"2.5\" fill=\"var(--a)\" fill-opacity=\".5\"/>\n", PX(x[i]), PY(y[i]));
#undef PX
#undef PY
    put(b, "</svg>\n");
}
