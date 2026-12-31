/* SPDX-License-Identifier: Apache-2.0 */
/* Reads the JSON of "llvm-cov export -summary-only" from stdin and fails if
 * the total line coverage is below the percentage given as argument. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    double required = argc > 1 ? strtod(argv[1], NULL) : 99.0, percent;
    size_t used = 0, capacity = 1u << 16, got;
    char *text = (char *)malloc(capacity), *at = NULL, *next, *end;
    if (!text) return 2;
    while ((got = fread(text + used, 1, capacity - used - 1, stdin)) > 0) {
        used += got;
        if (capacity - used < 2) {
            char *grown = (char *)realloc(text, capacity *= 2);
            if (!grown) { free(text); return 2; }
            text = grown;
        }
    }
    text[used] = 0;
    for (next = text; (next = strstr(next, "\"totals\"")) != NULL; ++next) at = next;
    if (at) at = strstr(at, "\"lines\"");
    if (at) at = strstr(at, "\"percent\"");
    if (at) at = strchr(at, ':');
    if (!at) { fputs("no coverage totals found on stdin\n", stderr); free(text); return 2; }
    percent = strtod(at + 1, &end);
    if (end == at + 1) { fputs("invalid coverage percentage\n", stderr); free(text); return 2; }
    printf("Library line coverage: %.2f%% (required: %.2f%%)\n", percent, required);
    free(text);
    return percent < required;
}
