/* SPDX-License-Identifier: Apache-2.0 */
/* A pool of POSIX threads. */
#define _POSIX_C_SOURCE 200809L
#ifdef __APPLE__
#define _DARWIN_C_SOURCE /* for the number of processors */
#endif
#include "gofast/threads.h"
#include <pthread.h>
#include <unistd.h>
#define MAX_WORKERS 256
typedef struct pool pool;
typedef struct { pool *owner; pthread_t thread; size_t worker; } member;
struct pool {
    pthread_mutex_t lock; pthread_cond_t begin, end;
    gf_task task; void *context; size_t count, next, busy, round; int stopping;
    size_t threads; member *members;
};
size_t gf_threads_processors(void) { long n = sysconf(_SC_NPROCESSORS_ONLN); return n < 1 ? 1 : n > MAX_WORKERS ? MAX_WORKERS : (size_t)n; }
/* Takes tasks until none is left; the lock is held before and after. */
static void work(pool *p, size_t worker) {
    while (p->next < p->count) { size_t i = p->next++; gf_task task = p->task; void *context = p->context; pthread_mutex_unlock(&p->lock); task(context, i, worker); pthread_mutex_lock(&p->lock); }
}
static void *loop(void *argument) {
    member *m = (member *)argument; pool *p = m->owner; size_t seen = 0; pthread_mutex_lock(&p->lock);
    for (;;) { while (p->round == seen && !p->stopping) pthread_cond_wait(&p->begin, &p->lock);
        if (p->stopping) break;
        seen = p->round; ++p->busy; work(p, m->worker); if (!--p->busy) pthread_cond_signal(&p->end); }
    pthread_mutex_unlock(&p->lock); return NULL;
}
static void run(void *user, size_t count, gf_task task, void *context) {
    pool *p = (pool *)user; pthread_mutex_lock(&p->lock); p->task = task; p->context = context; p->count = count; p->next = 0; ++p->round; pthread_cond_broadcast(&p->begin);
    work(p, 0); while (p->busy) pthread_cond_wait(&p->end, &p->lock);
    p->count = 0; pthread_mutex_unlock(&p->lock);
}
static size_t wanted(size_t workers) { return workers ? workers : gf_threads_processors(); }
gf_status gf_threads_memory(size_t workers, size_t *bytes) { if (!bytes || workers > MAX_WORKERS) return GF_INVALID_ARGUMENT; *bytes = sizeof(pool)+wanted(workers)*sizeof(member)+sizeof(void *); return GF_OK; }
static void finish(pool *p) {
    size_t i; pthread_mutex_lock(&p->lock); p->stopping = 1; pthread_cond_broadcast(&p->begin); pthread_mutex_unlock(&p->lock);
    for (i = 0; i < p->threads; ++i) pthread_join(p->members[i].thread, NULL);
    pthread_cond_destroy(&p->begin); pthread_cond_destroy(&p->end); pthread_mutex_destroy(&p->lock);
}
gf_status gf_threads_start(size_t workers, void *memory, size_t bytes, gf_parallel *parallel) {
    pool *p = (pool *)memory; size_t need, i; gf_status status; if (!memory || !parallel) return GF_INVALID_ARGUMENT;
    status = gf_threads_memory(workers, &need); if (status != GF_OK) return status;
    if (bytes < need) return GF_BUFFER_TOO_SMALL;
    workers = wanted(workers); p->task = NULL; p->context = NULL; p->count = p->next = p->busy = p->round = p->threads = 0; p->stopping = 0; p->members = (member *)(void *)(p+1);
    if (pthread_mutex_init(&p->lock, NULL)) return GF_CANCELLED;
    if (pthread_cond_init(&p->begin, NULL)) { pthread_mutex_destroy(&p->lock); return GF_CANCELLED; }
    if (pthread_cond_init(&p->end, NULL)) { pthread_cond_destroy(&p->begin); pthread_mutex_destroy(&p->lock); return GF_CANCELLED; }
    for (i = 0; i+1 < workers; ++i) { member *m = &p->members[i]; m->owner = p; m->worker = i+1; if (pthread_create(&m->thread, NULL, loop, m)) { finish(p); return GF_CANCELLED; } ++p->threads; }
    parallel->run = run; parallel->user = p; parallel->workers = workers; return GF_OK;
}
void gf_threads_stop(gf_parallel *parallel) { if (!parallel || parallel->run != run) return; finish((pool *)parallel->user); parallel->run = NULL; parallel->user = NULL; parallel->workers = 0; }
