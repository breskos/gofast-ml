/* SPDX-License-Identifier: Apache-2.0 */
/* An online service for a regression: predict now, learn when the outcome is
 * known. The input scaling, an outlier filter and a guardrail protect the live
 * model. Build with "make examples". */
#include "gofast/service.h"
#include <stdio.h>
#include <string.h>

#define CHECK(call) do { gf_status status_ = (call); if (status_ != GF_OK) { \
    fprintf(stderr, "%s failed: %s\n", #call, gf_status_string(status_)); return 1; } } while (0)

/* One linear layer per model: live, shadow and an earlier version. */
static double weights[3][1], biases[3][1];
static gf_dense_layer layers[3] = {
    {1, 1, weights[0], biases[0], GF_LINEAR, NULL, NULL},
    {1, 1, weights[1], biases[1], GF_LINEAR, NULL, NULL},
    {1, 1, weights[2], biases[2], GF_LINEAR, NULL, NULL}};
static gf_dense_network networks[3] = {{&layers[0], 1}, {&layers[1], 1}, {&layers[2], 1}};

int main(void) {
    static const double offset[1] = {50}, factor[1] = {0.02};
    gf_pending_slot pending_slots[4]; double pending_data[8];
    gf_replay_slot replay_slots[32], holdout_slots[8]; double replay_data[64], holdout_data[16], scratch[64];
    gf_pending_events pending; gf_event_replay replay, holdout; gf_service_version history[1];
    gf_service_config config; gf_service_parts parts; gf_service service; size_t need, i;

    CHECK(gf_pending_init(&pending, 4, 1, 1, 60, pending_slots, 4, pending_data, 8));
    CHECK(gf_event_replay_init(&replay, 32, 1, 1, replay_slots, 32, replay_data, 64, 0));
    CHECK(gf_event_replay_init(&holdout, 8, 1, 1, holdout_slots, 8, holdout_data, 16, 0));
    memset(&config, 0, sizeof config); memset(&parts, 0, sizeof parts); memset(history, 0, sizeof history);
    config.task = GF_SERVICE_REGRESSION; config.metric = GF_EVENT_RMSE;
    config.replay_batch = 4; config.steps = 1; config.learning_rate = 0.2; config.clip_norm = 10;
    config.publish_every = 10; config.holdout_every = 5; config.minimum_holdout = 2; config.tolerance = 0.02;
    config.value_filter.z_limit = 6; config.value_filter.warmup = 50;
    config.input_offsets = offset; config.input_factors = factor;
    parts.live.network = &networks[0]; parts.shadow.network = &networks[1]; history[0].model.network = &networks[2];
    parts.pending = &pending; parts.replay = &replay; parts.holdout = &holdout;
    parts.history = history; parts.history_capacity = 1;
    CHECK(gf_service_workspace(&config, &parts, &need));
    if (need > 64) return 1;
    CHECK(gf_service_init(&service, &config, &parts, 0));

    for (i = 0; i < 120; ++i) { /* the outcome is 3 + 0.1 x */
        double now = (double)i, x[1], y[1]; gf_service_prediction p; gf_service_update u; uint64_t id = gf_service_next_id(&service);
        x[0] = (double)(i*37%100);
        CHECK(gf_service_predict(&service, id, now, x, 1, y, 1, &p, scratch, 64));
        CHECK(gf_service_feedback(&service, id, now+0.5, 0, 3+0.1*x[0], &u, scratch, 64));
        if (u.published || u.rejected)
            printf("event %3lu: predicted %6.3f, outcome %6.3f, version %lu %s\n", (unsigned long)i, p.value, 3+0.1*x[0],
                   (unsigned long)u.version, u.published ? "published" : "kept");
    }
    return 0;
}
