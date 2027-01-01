/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_THREADS_H
#define GOFAST_THREADS_H
#include "gofast/parallel.h"
#ifdef __cplusplus
extern "C" {
#endif
/* POSIX threads that wait for work, for gf_parallel. Programs link with
 * -pthread. The pool lives in memory of the caller, aligned for a pointer.
 * workers counts the calling thread, which works too; 0 takes one per
 * processor. GF_CANCELLED: the system starts no more threads. One thread at a
 * time may use the pool. Not part of the embedded profile. */
gf_status gf_threads_memory(size_t workers, size_t *bytes);
gf_status gf_threads_start(size_t workers, void *memory, size_t bytes, gf_parallel *parallel);
/* Ends the threads; the memory is then free again. */
void gf_threads_stop(gf_parallel *parallel);
size_t gf_threads_processors(void); /* at least 1 */
#ifdef __cplusplus
}
#endif
#endif
