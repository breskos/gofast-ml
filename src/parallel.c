/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/parallel.h"
size_t gf_parallel_workers(const gf_parallel *p) { return p && p->run && p->workers > 1 ? p->workers : 1; }
void gf_parallel_run(const gf_parallel *p, size_t count, gf_task task, void *context) {
    size_t i; if (count > 1 && gf_parallel_workers(p) > 1) { p->run(p->user, count, task, context); return; }
    for (i = 0; i < count; ++i) task(context, i, 0);
}
