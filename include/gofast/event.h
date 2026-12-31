/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_EVENT_H
#define GOFAST_EVENT_H
#include "gofast/nn.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct { uint64_t id, sequence; double expires; unsigned char active; } gf_pending_slot;
typedef struct {
    gf_pending_slot *slots; double *data;
    size_t capacity, inputs, outputs, count;
    uint64_t sequence; double ttl, last_time; int has_time;
} gf_pending_events;
/* Caller-owned pending storage: slots has capacity entries, data has
 * capacity*(inputs+outputs) doubles. Time is supplied by the caller in
 * monotonic seconds; ttl must be positive. IDs are caller-provided, not
 * generated. Do not modify object fields directly. All mutable storage and
 * input/output buffers must be distinct. This object is not thread-safe. */
gf_status gf_pending_init(gf_pending_events *pending, size_t capacity, size_t inputs, size_t outputs,
                           double ttl, gf_pending_slot *slots, size_t slot_capacity,
                           double *data, size_t data_capacity);
/* Expire events at or before now. Time must not move backwards. */
gf_status gf_pending_expire(gf_pending_events *pending, double now, size_t *expired);
/* Reject duplicate live IDs; when full, evict the oldest event. Input and
 * prediction are finite and copied. evicted_id changes only if evicted=1. */
gf_status gf_pending_add(gf_pending_events *pending, uint64_t id, double now,
                          const double *input, size_t input_count, const double *prediction, size_t output_count,
                          int *evicted, uint64_t *evicted_id);
/* Pointers are borrowed until the next mutation. GF_END means unknown or
 * expired. get does not expire other entries or update the clock. */
gf_status gf_pending_get(const gf_pending_events *pending, uint64_t id, double now,
                          const double **input, const double **prediction);
gf_status gf_pending_remove(gf_pending_events *pending, uint64_t id, double now);
/* Predict with live and park the input/output for later feedback. Scratch is
 * the dense prediction workspace. If parking fails, output can already hold
 * the prediction. All buffers and model/pending storage must be distinct. */
gf_status gf_event_predict(const gf_dense_network *live, gf_pending_events *pending,
                            uint64_t id, double now, const double *input, size_t input_count,
                            double *output, size_t output_count, double *scratch, size_t scratch_count,
                            int *evicted, uint64_t *evicted_id);
typedef struct { uint64_t id; } gf_replay_slot;
typedef struct {
    gf_replay_slot *slots; double *data;
    size_t capacity, inputs, outputs, length, next;
    uint64_t random_state;
} gf_event_replay;
/* data has capacity*(inputs+outputs) doubles. Slots contain input followed by
 * target. Corrections update the target in place and preserve FIFO order. */
gf_status gf_event_replay_init(gf_event_replay *replay, size_t capacity, size_t inputs, size_t outputs,
                                gf_replay_slot *slots, size_t slot_capacity,
                                double *data, size_t data_capacity, uint64_t seed);
gf_status gf_event_replay_put(gf_event_replay *replay, uint64_t id,
                               const double *input, size_t input_count, const double *target, size_t target_count,
                               int *corrected, int *evicted, uint64_t *evicted_id);
gf_status gf_event_replay_get(const gf_event_replay *replay, uint64_t id,
                               const double **input, const double **target);
/* Draw with replacement, reproducibly within C. outputs have batch*inputs
 * and batch*outputs values; RNG state changes only after success. */
gf_status gf_event_replay_sample(gf_event_replay *replay, size_t batch,
                                  double *inputs, size_t input_capacity, double *targets, size_t target_capacity);
/* Discard all but the newest `keep` samples, preserving chronological order
 * and RNG state. No additional storage is needed. */
gf_status gf_event_replay_keep_recent(gf_event_replay *replay, size_t keep, size_t *dropped);
/* Accept delayed feedback, or correct a retained replay target. For a first
 * feedback, prediction receives the parked output and the event is removed
 * only after it has entered replay. Corrections leave prediction untouched.
 * Unknown/expired IDs return GF_END. This is a storage primitive, not a
 * complete online-learning service or concurrency implementation. */
gf_status gf_event_feedback(gf_pending_events *pending, gf_event_replay *replay, uint64_t id, double now,
                             const double *target, size_t target_count, double *prediction, size_t prediction_count,
                             int *corrected, int *evicted, uint64_t *evicted_id);
/* Route every holdout_every-th first feedback to holdout instead of replay;
 * corrections stay in their original buffer and do not increment the count.
 * Both buffers must be distinct and have the same input/target dimensions.
 * feedback_count is caller-owned and initially zero; holdout_every >= 2.
 * The returned holdout flag identifies the selected buffer. As in
 * gf_event_feedback, prediction is untouched on correction. */
gf_status gf_event_feedback_routed(gf_pending_events *pending, gf_event_replay *replay,
                                    gf_event_replay *holdout, uint64_t holdout_every,
                                    uint64_t *feedback_count, uint64_t id, double now,
                                    const double *target, size_t target_count,
                                    double *prediction, size_t prediction_count,
                                    int *corrected, int *is_holdout, int *evicted, uint64_t *evicted_id);
/* Train a dense shadow network on a retained event plus replay_batch draws
 * with replacement. This does not publish the shadow or apply a guardrail.
 * Scratch and model/replay/optimizer storage must be distinct. Earlier steps
 * and RNG draws remain if a later operation fails. loss is the first step's
 * mean loss. */
gf_status gf_event_replay_train_workspace(const gf_dense_network *network, const gf_event_replay *replay,
                                           size_t replay_batch, size_t *scratch_doubles);
gf_status gf_event_replay_train(gf_event_replay *replay, uint64_t id, gf_dense_network *network,
                                 gf_optimizer *optimizer, size_t replay_batch, size_t steps, double learning_rate,
                                 double *loss, double *scratch, size_t scratch_count);
/* A reference scorer evaluates one network and writes a metric. Returning an
 * error has the same effect as a NaN score. It must not change the networks.
 * If scorer is NULL, only the candidate's parameters are checked for finiteness. */
typedef gf_status (*gf_event_score)(const gf_dense_network *network, void *user, double *score);
typedef struct { int published; double candidate_score, live_score; } gf_guard_result;
typedef enum { GF_EVENT_ACCURACY, GF_EVENT_MAE, GF_EVENT_RMSE, GF_EVENT_R2 } gf_event_metric;
typedef struct {
    const gf_event_replay *samples;
    gf_event_metric metric;
    double *scratch; size_t scratch_count;
} gf_event_score_context;
/* Ready-to-use guard scorer for a nonempty replay/holdout buffer. Accuracy
 * compares argmax target and output; regression metrics require one output.
 * Scratch needs predict_doubles plus output width; it is reused for each row.
 * The callback returns GF_END for an empty buffer; only pass it to the guard
 * once the caller's desired minimum holdout size has been reached. */
gf_status gf_event_score_samples(const gf_dense_network *network, void *context, double *score);
/* Check shadow against live with the reference service's relative tolerance.
 * On success, copy live to previous and publish shadow to live. On rejection,
 * reset shadow from live and clear optimizer state. `previous` becomes a valid
 * rollback snapshot only after publication. Networks must have identical
 * architecture and entirely separate caller-owned parameter storage. An
 * optional optimizer belongs to shadow and also has separate storage. This
 * operation is not atomic across threads; callers must synchronize readers. */
gf_status gf_event_guard(gf_dense_network *live, gf_dense_network *shadow, gf_dense_network *previous,
                          gf_optimizer *optimizer, double tolerance, int higher_is_better,
                          gf_event_score scorer, void *user, gf_guard_result *result);
/* Restore a previously published snapshot to live and shadow and reset the
 * optimizer. Snapshot availability and history are managed by the caller. */
gf_status gf_event_rollback(gf_dense_network *live, gf_dense_network *shadow,
                             const gf_dense_network *previous, gf_optimizer *optimizer);
typedef struct { uint64_t version; double score; gf_dense_network network; } gf_event_version;
typedef struct { gf_event_version *versions; size_t capacity, length, next; } gf_event_history;
/* Fixed-capacity version history. Each entry must already contain a writable
 * network with the same architecture as the source, backed by separate
 * parameter arrays. Entry arrays, networks and model/optimizer storage must
 * all be distinct. The oldest entry is overwritten when full. */
gf_status gf_event_history_init(gf_event_history *history, gf_event_version *versions, size_t capacity);
gf_status gf_event_history_push(gf_event_history *history, uint64_t version, double score,
                                 const gf_dense_network *source);
/* Remove the newest version and restore the preceding version to live and
 * shadow. At least two versions are required; optimizer state is cleared.
 * GF_END means no preceding version. No version is added by rollback. */
gf_status gf_event_history_rollback(gf_event_history *history, gf_dense_network *live,
                                     gf_dense_network *shadow, gf_optimizer *optimizer,
                                     uint64_t *version, double *score);
/* Regression feedback plausibility. Initialize statistics to zero. A positive
 * z_limit enables the exponentially weighted robust filter; zero disables it.
 * If has_range is set, min_value and max_value are inclusive raw-unit limits.
 * Only first feedback updates statistics, including rejected z-score outliers
 * (which enter clamped after warmup); corrections leave statistics unchanged.
 * Range rejection happens before any statistics change. */
typedef struct { uint64_t count; double mean, deviation; } gf_event_value_stats;
typedef struct {
    double z_limit, min_value, max_value;
    uint64_t warmup;
    int has_range;
} gf_event_value_filter;
gf_status gf_event_value_check(gf_event_value_stats *stats, const gf_event_value_filter *filter,
                                double value, int first_feedback, int *accepted, double *z_score);
/* On detected drift, retain the mean and deviation but shorten warmup. */
gf_status gf_event_value_drift(gf_event_value_stats *stats, const gf_event_value_filter *filter);
/* A detector-independent service drift response. Initialize state to zero.
 * Every detection forgets replay samples, shortens the value-filter warmup
 * and restarts the rate boost; `reported` is suppressed during cooldown.
 * feedback is the total number of first feedbacks and must not go backwards.
 * stats/filter may both be NULL. Detector choice and event callbacks belong to
 * the caller. */
typedef struct {
    uint64_t boost_updates, cooldown;
    double multiplier;
} gf_event_drift_config;
typedef struct {
    uint64_t boost_left, last_feedback, last_report;
    int has_feedback, has_report;
} gf_event_drift_state;
gf_status gf_event_drift_detected(gf_event_drift_state *state, const gf_event_drift_config *config,
                                   gf_event_replay *replay, size_t keep, uint64_t feedback,
                                   gf_event_value_stats *stats, const gf_event_value_filter *filter,
                                   size_t *dropped, int *reported);
/* Query the current learning rate before each training update. Call completed
 * after a successful update to fade the boost. */
gf_status gf_event_drift_rate(const gf_event_drift_state *state, const gf_event_drift_config *config,
                               double base_rate, double *rate);
gf_status gf_event_drift_completed(gf_event_drift_state *state, const gf_event_drift_config *config);
/* Native binary checkpoint for pending predictions, replay, holdout, feedback
 * count and regression value statistics. It is not Go's service-state JSON and
 * does not contain model parameters, optimizer, drift detectors or history.
 * Models and optimizer must be saved separately. The format uses little-endian
 * IEEE binary64 and requires an IEEE-compatible 64-bit double implementation.
 * All storage and input/output buffers must be distinct and access synchronized.
 * `now` is monotonic time at save; expired pending events are omitted without
 * modifying the source. Size/write validate source state and unique event IDs. */
gf_status gf_event_state_size(const gf_pending_events *pending, const gf_event_replay *replay,
                               const gf_event_replay *holdout, uint64_t feedback_count,
                               const gf_event_value_stats *values, double now, size_t *bytes);
gf_status gf_event_state_write(const gf_pending_events *pending, const gf_event_replay *replay,
                                const gf_event_replay *holdout, uint64_t feedback_count,
                                const gf_event_value_stats *values, double now,
                                void *output, size_t capacity, size_t *written);
/* Restore to initialized, distinct destination buffers with matching dimensions
 * and sufficient capacity. `elapsed` is nonnegative time since the snapshot;
 * remaining lifetimes are rebased onto the new monotonic `now`. Events expired
 * during elapsed time are discarded. Input must be a complete checkpoint.
 * All validation precedes mutation, including capacity and duplicate IDs.
 * The caller must validate its task and class mapping separately. */
gf_status gf_event_state_read(const void *input, size_t length, double now, double elapsed,
                               gf_pending_events *pending, gf_event_replay *replay,
                               gf_event_replay *holdout, uint64_t *feedback_count,
                               gf_event_value_stats *values);
#ifdef __cplusplus
}
#endif
#endif
