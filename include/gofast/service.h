/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_SERVICE_H
#define GOFAST_SERVICE_H
#include "gofast/event.h"
#include "gofast/evaluation.h"
#include "gofast/drift.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef enum { GF_SERVICE_REGRESSION, GF_SERVICE_CLASSIFICATION } gf_service_task;
typedef struct {
    gf_service_task task;
    size_t replay_batch, steps, publish_every, minimum_holdout;
    uint64_t holdout_every;
    double learning_rate, tolerance;
    gf_event_metric metric;
    gf_event_value_filter value_filter;
} gf_service_config;
typedef struct {
    gf_dense_network *live, *shadow, *previous;
    gf_optimizer *optimizer;
    gf_pending_events *pending;
    gf_event_replay *replay, *holdout;
    gf_service_config config;
    gf_event_value_stats values;
    uint64_t feedback_count, version;
    size_t updates_since_check;
    int has_previous;
    gf_prequential *prequential;
    gf_page_hinkley *page_hinkley;
    gf_adwin *adwin;
    gf_event_drift_config drift_config;
    gf_event_drift_state drift_state;
    gf_event_score reference_score;
    void *reference_user;
} gf_service;
typedef struct {
    int accepted, corrected, holdout, evicted, published, rolled_back;
    uint64_t evicted_id, version;
    double error, loss, z_score, candidate_score, live_score;
    double learning_rate;
    int drift_detected, drift_reported;
    size_t forgotten;
} gf_service_update;
/* Caller owns all storage and synchronizes every operation. Networks must have
 * identical dense architectures and distinct parameters. The previous network
 * is scratch for a one-version rollback, not a persistent history. Replay and
 * optional holdout must match network input/output sizes. `now` is monotonic.
 * Initialize all component objects before calling this function. No model or
 * optimizer is modified by initialization. */
gf_status gf_service_init(gf_service *service, const gf_service_config *config,
                           gf_dense_network *live, gf_dense_network *shadow, gf_dense_network *previous,
                           gf_optimizer *optimizer, gf_pending_events *pending,
                           gf_event_replay *replay, gf_event_replay *holdout, double now);
/* Optionally attach initialized prequential metrics and one initialized drift
 * detector. Detector/configuration and metric storage are borrowed; call once
 * before receiving feedback. Supplying no detector disables drift handling.
 * Prequential metrics count only first feedback, not corrections. */
gf_status gf_service_monitor(gf_service *service, gf_prequential *prequential,
                              gf_page_hinkley *page_hinkley, gf_adwin *adwin,
                              const gf_event_drift_config *drift_config);
/* A reference scorer takes precedence over the rolling holdout. Pass NULL to
 * use holdout scoring again. The callback and context must remain valid and
 * must not modify the service while called. */
gf_status gf_service_reference(gf_service *service, gf_event_score scorer, void *user);
/* Forward a request to live and park it for delayed feedback. IDs are supplied
 * by the caller and must be unique among pending, replay and holdout. */
gf_status gf_service_predict(gf_service *service, uint64_t id, double now,
                              const double *input, size_t input_count, double *output, size_t output_count,
                              double *scratch, size_t scratch_count, int *evicted, uint64_t *evicted_id);
/* Apply one feedback to replay or holdout, optionally train shadow, and run a
 * guardrail every publish_every training updates (zero disables automatic
 * publication). Classification targets use the same one-hot vector as dense
 * network training. Prediction storage needs one network output vector; train
 * and scorer workspaces are as required by the event APIs. All buffers must be
 * distinct. If a later stage fails, earlier changes remain; in particular a
 * feedback may already be consumed. A rejected outlier is reported with
 * accepted=0 and remains pending. Correction events do not increment the
 * first-feedback count or contribute a prequential error. This orchestration
 * does not include event callbacks or concurrency. */
gf_status gf_service_feedback(gf_service *service, uint64_t id, double now,
                               const double *target, size_t target_count,
                               double *prediction, size_t prediction_count,
                               double *train_scratch, size_t train_scratch_count,
                               double *score_scratch, size_t score_scratch_count,
                               gf_service_update *update);
/* Run the guardrail now. A reference callback is preferred; otherwise a
 * holdout with at least minimum_holdout entries is scored. With neither,
 * only parameter finiteness is checked. On publication the version advances;
 * on rejection shadow and optimizer are reset. */
gf_status gf_service_publish(gf_service *service, double *score_scratch, size_t score_scratch_count,
                              gf_guard_result *result);
/* Restore the preceding published version and clear shadow optimizer state.
 * One previous version is retained; a second rollback requires another
 * publication. GF_END means there is no previous published version. */
gf_status gf_service_rollback(gf_service *service);
#ifdef __cplusplus
}
#endif
#endif
