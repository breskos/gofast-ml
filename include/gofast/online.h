/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_ONLINE_H
#define GOFAST_ONLINE_H
#include "gofast/gofast.h"
#include "gofast/nn.h"
#include "gofast/evaluation.h"
#include "gofast/drift.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef enum { GF_MEMORY_WINDOW, GF_MEMORY_RESERVOIR } gf_memory_mode;
typedef struct {
    double *storage;
    size_t capacity, inputs, outputs, length, next;
    uint64_t seen, random_state;
    gf_memory_mode mode;
} gf_sample_memory;
typedef struct { uint64_t sample; size_t kept, forgotten; } gf_drift_event;
typedef struct {
    uint64_t learned, drifts, last_drift, cooldown;
    void (*on_drift)(const gf_drift_event *event, void *user);
    void *user;
} gf_online_drift_control;
/* A detection always applies forgetting, including during cooldown. Reporting
 * and callbacks are limited to one event per cooldown+1 learned samples. */
gf_status gf_online_drift_control_init(gf_online_drift_control *control, uint64_t cooldown,
                                        void (*on_drift)(const gf_drift_event *, void *), void *user);
/* storage has capacity*(inputs+outputs) doubles; rows hold input then target.
 * It is borrowed and must not overlap memory. No heap is used. Do not modify
 * the memory object's fields directly after initialization. */
gf_status gf_sample_memory_init(gf_sample_memory *memory, gf_memory_mode mode,
                                 size_t capacity, size_t inputs, size_t outputs,
                                 double *storage, size_t storage_count, uint64_t seed);
/* Adds a finite sample. On success, kept tells whether it was retained and
 * slot identifies its physical row if retained. Sample buffers must not
 * overlap storage. Reservoir selection is uniform and seed-deterministic,
 * but its random sequence differs from gopher-learn's Go implementation. */
gf_status gf_sample_memory_add(gf_sample_memory *memory,
                                const double *input, size_t input_count,
                                const double *target, size_t target_count,
                                int *kept, size_t *slot);
/* Returns borrowed physical-row pointers, valid until the next mutation.
 * Physical order need not be chronological; no copies are made. */
gf_status gf_sample_memory_get(const gf_sample_memory *memory, size_t slot,
                                const double **input, const double **target);
/* Forget old window samples after a drift, retaining up to keep most recent
 * rows. scratch has inputs+outputs doubles and must not overlap storage.
 * Reservoir samples have no chronological order and are cleared instead. */
gf_status gf_sample_memory_keep_recent(gf_sample_memory *memory, size_t keep,
                                        double *scratch, size_t scratch_count);
/* Clear retained rows and seen count; the random generator is not reset. */
gf_status gf_sample_memory_clear(gf_sample_memory *memory);
/* Regression test-then-train step: predicts first, records prequential error,
 * stores the sample and performs `hotshots` single-sample SGD updates. The
 * network must have one output and memory/prequential must be configured for
 * it. Scratch needs train_doubles from gf_dense_requirements. Drift detection,
 * forgetting and batch replay are not part of this function. Earlier state
 * changes remain if a later operation fails. All mutable storage is distinct. */
gf_status gf_online_regression_step(gf_dense_network *network, gf_sample_memory *memory,
                                    gf_prequential *prequential, const double *input,
                                    size_t input_count, double target, size_t hotshots,
                                    double learning_rate, double *prediction, double *error,
                                    double *scratch, size_t scratch_count);
/* As above, also detect rising error with Page-Hinkley before retaining the
 * new sample. On drift, a window retains `keep_recent` rows and a reservoir
 * is cleared. Scratch must have at least max(train_doubles, inputs+outputs)
 * doubles. This does not implement drift cooldown or batch replay. */
gf_status gf_online_regression_step_drift(gf_dense_network *network, gf_sample_memory *memory,
                                          gf_prequential *prequential, gf_page_hinkley *detector,
                                          size_t keep_recent, const double *input, size_t input_count,
                                          double target, size_t hotshots, double learning_rate,
                                          double *prediction, double *error, int *drifted,
                                          double *scratch, size_t scratch_count);
/* ADWIN regression variant. Only increases in error cause forgetting; the
 * retained window is bounded by the current ADWIN width. */
gf_status gf_online_regression_step_adwin(gf_dense_network *network, gf_sample_memory *memory,
                                          gf_prequential *prequential, gf_adwin *detector,
                                          const double *input, size_t input_count, double target,
                                          size_t hotshots, double learning_rate,
                                          double *prediction, double *error, int *drifted,
                                          double *scratch, size_t scratch_count);
/* Controlled variants accept either one detector or neither. Earlier state
 * changes remain on later failure; callbacks must not mutate these objects. */
gf_status gf_online_regression_step_controlled(gf_dense_network *network, gf_sample_memory *memory,
                                                gf_prequential *prequential, gf_online_drift_control *control,
                                                gf_page_hinkley *page_hinkley, gf_adwin *adwin,
                                                size_t keep_recent, const double *input, size_t input_count,
                                                double target, size_t hotshots, double learning_rate,
                                                double *prediction, double *error, int *drifted,
                                                double *scratch, size_t scratch_count);
/* Classification test-then-train using argmax and one-hot targets. Network
 * outputs, memory targets and prequential classes must match and be >= 2.
 * An optional Page-Hinkley detector causes window forgetting as above.
 * Scratch needs train_doubles+outputs doubles. Probability history, cooldown,
 * replay and iterative retraining are not included. Earlier state changes
 * remain if a later operation fails. All mutable storage is distinct. */
gf_status gf_online_classification_step(gf_dense_network *network, gf_sample_memory *memory,
                                        gf_prequential *prequential, gf_page_hinkley *detector,
                                        size_t keep_recent, const double *input, size_t input_count,
                                        size_t actual_class, size_t hotshots, double learning_rate,
                                        size_t *predicted_class, double *error, int *drifted,
                                        double *scratch, size_t scratch_count);
/* ADWIN classification variant. Rising error causes a window to retain at
 * most the current ADWIN width; reservoir samples are cleared. Detections
 * are not subject to a cooldown. */
gf_status gf_online_classification_step_adwin(gf_dense_network *network, gf_sample_memory *memory,
                                              gf_prequential *prequential, gf_adwin *detector,
                                              const double *input, size_t input_count,
                                              size_t actual_class, size_t hotshots, double learning_rate,
                                              size_t *predicted_class, double *error, int *drifted,
                                              double *scratch, size_t scratch_count);
gf_status gf_online_classification_step_controlled(gf_dense_network *network, gf_sample_memory *memory,
                                                    gf_prequential *prequential, gf_online_drift_control *control,
                                                    gf_page_hinkley *page_hinkley, gf_adwin *adwin,
                                                    size_t keep_recent, const double *input, size_t input_count,
                                                    size_t actual_class, size_t hotshots, double learning_rate,
                                                    size_t *predicted_class, double *error, int *drifted,
                                                    double *scratch, size_t scratch_count);
/* Retrain a regression network on a seeded random train/validation split of
 * retained samples. This is a bounded building block, not the complete Go
 * Iterate policy. The memory and network must have matching input sizes and
 * one output; at least two samples are required. No arrays may overlap. */
gf_status gf_online_retrain_workspace(const gf_dense_network *network, const gf_sample_memory *memory,
                                      double train_ratio, size_t batch_size, size_t *scratch_doubles);
gf_status gf_online_retrain_regression(gf_dense_network *network, const gf_sample_memory *memory,
                                       double train_ratio, const gf_fit_config *config,
                                       gf_optimizer *optimizer, gf_fit_report *report,
                                       double *scratch, size_t scratch_count,
                                       size_t *indices, size_t index_count);
/* Classification retraining uses a stratified split and one-hot targets.
 * indices requires 3*retained_rows + 2*classes entries; workspace returns the
 * double and index capacities. This is not the complete Go Iterate policy. */
gf_status gf_online_retrain_classification_workspace(const gf_dense_network *network,
                                                      const gf_sample_memory *memory, size_t batch_size,
                                                      size_t *scratch_doubles, size_t *scratch_indices);
gf_status gf_online_retrain_classification(gf_dense_network *network, const gf_sample_memory *memory,
                                           double train_ratio, const gf_fit_config *config,
                                           gf_optimizer *optimizer, gf_fit_report *report,
                                           double *scratch, size_t scratch_count,
                                           size_t *indices, size_t index_count);
#ifdef __cplusplus
}
#endif
#endif
