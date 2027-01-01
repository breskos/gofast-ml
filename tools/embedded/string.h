/* SPDX-License-Identifier: Apache-2.0 */
/* Declarations only, to compile for a target without a C library at hand. */
#ifndef GOFAST_EMBEDDED_STRING_H
#define GOFAST_EMBEDDED_STRING_H
#include <stddef.h>
void *memcpy(void *, const void *, size_t);
void *memmove(void *, const void *, size_t);
void *memset(void *, int, size_t);
void *memchr(const void *, int, size_t);
int memcmp(const void *, const void *, size_t);
char *strchr(const char *, int);
size_t strlen(const char *);
int strcmp(const char *, const char *);
#endif
