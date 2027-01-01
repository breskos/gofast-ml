/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_SERVICE_H
#define GOFAST_SERVICE_H
#include "gofast/anomaly.h"
#include "gofast/drift.h"
#include "gofast/evaluation.h"
#include "gofast/event.h"
#include "gofast/hoeffding.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Online learning in production: predict now, learn when the outcome is known,
 * and never let bad feedback reach the live model. Feedback trains a shadow
 * copy, a network together with replayed samples or a forest one sample at a
 * time. The shadow only goes live if it does as well as the live model on
 * reference data, and earlier versions can be restored.
 *
 * The caller owns all storage and serializes the calls. Predictions of several
 * threads need a lock too, since they park their event. */
typedef enum { GF_SERVICE_REGRESSION, GF_SERVICE_CLASSIFICATION } gf_service_task;
/* Exactly one of the two is set. */
typedef struct { gf_dense_network *network; gf_hoeffding_forest *forest; } gf_service_model;
/* A published version; the caller provides model with storage of its own. */
typedef struct { gf_service_model model; uint64_t number, updates; double score; } gf_service_version;
typedef struct { uint64_t feedback; size_t kept, forgotten; double learning_rate; } gf_service_drift;
typedef struct { uint64_t live, discarded; double score, baseline; } gf_service_rejection;
typedef struct {
    gf_service_task task;
    gf_event_metric metric;          /* accuracy, or a regression metric */
    size_t replay_batch, steps;      /* networks only */
    double learning_rate, clip_norm; /* networks only; clip_norm 0 disables */
    size_t publish_every;            /* updates between guardrail checks, 0: only by hand */
    double tolerance;                /* relative loss of quality that may go live */
    uint64_t holdout_every;          /* every n-th feedback, with a holdout buffer */
    size_t minimum_holdout;
    gf_event_value_filter value_filter; /* regression, in the units of the caller */
    gf_event_drift_config drift;     /* used with a detector */
    uint64_t seed;                   /* replay draws and exploration */
    /* Optional scaling (v-offset)*factor of the inputs and the target. */
    const double *input_offsets, *input_factors;
    double target_offset, target_factor; /* factor 0 disables */
    /* Optional ranges; an input outside is refused. */
    const double *input_min, *input_max;
    double epsilon;                  /* share of predictions that try another class */
    /* Optional hooks. check may refuse a scaled sample by returning 0. */
    int (*check)(const double *input, const double *target, void *user);
    void (*on_publish)(const gf_service_version *version, void *user);
    void (*on_rejection)(const gf_service_rejection *rejection, void *user);
    void (*on_drift)(const gf_service_drift *drift, void *user);
    void *user;
} gf_service_config;
/* holdout, detectors, metrics and history are optional. At most one detector.
 * history holds earlier versions for a rollback, the oldest is overwritten. */
typedef struct {
    gf_service_model live, shadow;
    gf_optimizer *optimizer;         /* of the shadow network, NULL: SGD */
    gf_pending_events *pending;
    gf_event_replay *replay, *holdout;
    gf_prequential *prequential;
    gf_page_hinkley *page_hinkley;
    gf_adwin *adwin;
    gf_hst *anomaly;                 /* sees unscaled inputs and learns them */
    gf_service_version *history; size_t history_capacity;
} gf_service_parts;
typedef struct {
    uint64_t feedback, corrections, rejected, expired, evicted, updates, skipped;
    uint64_t drifts, anomalies, published, rollbacks;
} gf_service_stats;
/* Scores a network or forest on data of the caller for the guardrail. It takes
 * precedence over the holdout; NULL goes back to it. An error counts as NaN. */
typedef gf_status (*gf_service_score)(const gf_service_model *model, void *user, double *score);
typedef struct {
    gf_service_config config; gf_service_parts parts;
    size_t inputs, outputs, history_length;
    gf_service_version live;         /* number, score and updates of the live model */
    gf_event_value_stats values;
    gf_event_drift_state drift_state;
    gf_random explore;
    uint64_t next_id; size_t updates_since_check;
    gf_service_stats stats;
    gf_service_score reference; void *reference_user;
} gf_service;
typedef struct {
    size_t label;                    /* classification: the class to act on */
    int explored;                    /* label was drawn at random */
    double value;                    /* regression, in the units of the caller */
    double anomaly; int anomalous;   /* NaN until the detector is ready */
    uint64_t version;
} gf_service_prediction;
typedef struct {
    int accepted, corrected, holdout, skipped, published, rejected;
    int drift_detected, drift_reported;
    uint64_t version;
    double error, loss, z_score, learning_rate, candidate_score, live_score;
    size_t forgotten;
} gf_service_update;
/* Doubles of scratch for every function below. */
gf_status gf_service_workspace(const gf_service_config *config, const gf_service_parts *parts, size_t *doubles);
/* live and shadow must have the same shape; shadow is set to a copy of live.
 * The live model becomes version 1. Buffers may already hold restored events. */
gf_status gf_service_init(gf_service *service, const gf_service_config *config,
                          const gf_service_parts *parts, double now);
/* An event ID that was not used before. */
uint64_t gf_service_next_id(gf_service *service);
/* Predicts with the live model and parks the event for its feedback. output
 * receives the model's output. GF_END reports an input outside its range,
 * GF_INVALID_ARGUMENT an ID in use. now never goes backwards. */
gf_status gf_service_predict(gf_service *service, uint64_t id, double now, const double *input, size_t input_count,
                             double *output, size_t output_count, gf_service_prediction *prediction,
                             double *scratch, size_t scratch_count);
/* The outcome of an event: a class, or a value in the units of the caller. A
 * second call with the same ID corrects the sample. GF_END: unknown or expired.
 * An implausible outcome returns GF_OK with accepted 0 and stays pending. */
gf_status gf_service_feedback(gf_service *service, uint64_t id, double now, size_t label, double value,
                              gf_service_update *update, double *scratch, size_t scratch_count);
/* Runs the guardrail now: publishes the shadow, or resets it to live. */
gf_status gf_service_publish(gf_service *service, gf_guard_result *result, double *scratch, size_t scratch_count);
/* Back to the version before; GF_END if there is none. */
gf_status gf_service_rollback(gf_service *service);
gf_status gf_service_reference(gf_service *service, gf_service_score score, void *user);
gf_status gf_service_learning_rate(const gf_service *service, double *rate);
/* Pending events, replay, holdout, value statistics and counters in the format
 * of docs/event-state.md. Save live, shadow and optimizer separately. Restore
 * into a new service of the same shape; see gf_event_state_read for the times.
 * Restored samples are ordered by age, so once the replay buffer has wrapped,
 * later random draws pick other samples than without the restart. */
gf_status gf_service_state_size(const gf_service *service, double now, size_t *bytes);
gf_status gf_service_state_write(const gf_service *service, double now, void *output, size_t capacity, size_t *written);
gf_status gf_service_state_read(gf_service *service, const void *input, size_t length, double now, double elapsed);
#ifdef __cplusplus
}
#endif
#endif
