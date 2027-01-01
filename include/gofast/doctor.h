/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_DOCTOR_H
#define GOFAST_DOCTOR_H
#include "gofast/nn.h"
#ifdef __cplusplus
extern "C" {
#endif
/* The training doctor: looks for the usual reasons why a network does not
 * learn, in its data, its losses and its neurons. */
typedef enum {
    GF_FINDING_NON_FINITE,  /* count of total inputs hold NaN or infinity */
    GF_FINDING_UNSCALED,    /* feature index with mean value and deviation other */
    GF_FINDING_CONSTANT,    /* feature index never changes from value */
    GF_FINDING_IMBALANCED,  /* class index has count of total samples */
    GF_FINDING_DIVERGED,    /* the loss is no number after count epochs */
    GF_FINDING_UNSTABLE,    /* the loss rose in count of total epochs, from other to value */
    GF_FINDING_STAGNANT,    /* the loss only fell from other to value in total epochs */
    GF_FINDING_OVERFITTING, /* the validation loss rose from other (epoch index) to value */
    GF_FINDING_NOT_CONVERGED, /* it still fell by the share value in the last 5 of total epochs */
    GF_FINDING_SATURATED,   /* count of total neurons of layer index are saturated */
    GF_FINDING_DEAD         /* count of total ReLU neurons of layer index are always 0 */
} gf_finding_kind;
typedef struct { gf_finding_kind kind; size_t index, count, total; double value, other; } gf_finding;
/* Every part is optional: leave its pointers NULL and its counts 0. */
typedef struct {
    const gf_dense_network *network;
    const double *inputs; size_t rows, features; /* as the network sees them */
    const size_t *classes; size_t class_count;   /* one class per row */
    const double *train_losses, *validation_losses; size_t epochs, best_epoch; /* best_epoch counts from 0 */
    int stopped_early;
} gf_doctor_data;
/* scratch needs predict_doubles of gf_dense_requirements, plus the outputs,
 * plus 2 doubles per hidden neuron, and at least class_count. Findings beyond capacity are
 * counted but not written: count receives the number found. */
gf_status gf_doctor(const gf_doctor_data *data, gf_finding *findings, size_t capacity, size_t *count,
                    double *scratch, size_t scratch_count);
const char *gf_finding_name(gf_finding_kind kind);
/* What to do about it, in English. */
const char *gf_finding_hint(gf_finding_kind kind);

/* Repeated training from new weights: every try goes through falling learning
 * rates, epochs_per_rate epochs each, and the best network on a validation
 * part is kept, whichever try and rate it came from. Equal to the engine of the
 * reference for the same seed. */
/* ACCURACY is the share of correct rows, CLASS_ACCURACY the mean over the
 * classes of one against all others; BALANCED_ACCURACY and F1 are means over
 * the classes too. DISTANCE is the sum of half squared errors of the outputs,
 * and LOSS the mean loss. */
typedef enum { GF_BEST_ACCURACY, GF_BEST_BALANCED_ACCURACY, GF_BEST_F1, GF_BEST_LOSS, GF_BEST_CLASS_ACCURACY, GF_BEST_DISTANCE } gf_best;
typedef struct {
    size_t tries, epochs_per_rate, batch_size;  /* (1, 100, 1) */
    double learning_rate, decay;                /* (0.4, 0.005): rate, rate-decay, ... while positive */
    double training_share;                      /* (0.7) */
    double weight_decay, dropout;
    gf_optimizer_kind optimizer;                /* (SGD) */
    gf_best best;                               /* values: DISTANCE, or else the loss */
    uint64_t seed;
    int (*should_stop)(void *user); void *user;
} gf_restart_config;
typedef struct { size_t tries, rounds, best_try; double best_rate, best_score; } gf_restart_report;
/* classes has rows entries for networks with softmax or one output per class,
 * and is NULL for values, with targets rows x outputs. best has the shape of
 * network and storage of its own; it receives the winner. GF_CANCELLED stops
 * with the best so far, if report->rounds is not 0. */
gf_status gf_restart_workspace(const gf_dense_network *network, size_t rows, const gf_restart_config *config,
                               size_t *doubles, size_t *indices);
gf_status gf_restart_fit(gf_dense_network *network, gf_dense_network *best, const double *inputs, const double *targets,
                         const size_t *classes, size_t rows, const gf_restart_config *config, gf_restart_report *report,
                         double *scratch, size_t scratch_count, size_t *indices, size_t index_count);
#ifdef __cplusplus
}
#endif
#endif
