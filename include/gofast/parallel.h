/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_PARALLEL_H
#define GOFAST_PARALLEL_H
#include "gofast/gofast.h"
#ifdef __cplusplus
extern "C" {
#endif
/* The library starts no threads. Functions that can use several take this
 * from the caller, for example from gofast/threads.h, and give the same result
 * for every number of workers. NULL, or workers below 2, runs in the calling
 * thread. run calls task once for every index below count and returns after the
 * last one has ended; calls at the same time have different workers, each below
 * workers. run is not called from inside a task. */
typedef void (*gf_task)(void *context, size_t index, size_t worker);
typedef struct {
    void (*run)(void *user, size_t count, gf_task task, void *context);
    void *user;
    size_t workers;
} gf_parallel;
/* Runs the tasks with parallel, or one after the other. */
void gf_parallel_run(const gf_parallel *parallel, size_t count, gf_task task, void *context);
size_t gf_parallel_workers(const gf_parallel *parallel); /* at least 1 */
#ifdef __cplusplus
}
#endif
#endif
