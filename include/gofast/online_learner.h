/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_ONLINE_LEARNER_H
#define GOFAST_ONLINE_LEARNER_H
#include "gofast/drift.h"
#include "gofast/evaluation.h"
#include "gofast/nn.h"
#ifdef __cplusplus
extern "C" {
#endif
/* A network that learns from a stream: every sample is predicted and scored
 * before it is learned (test then train), a bounded memory keeps samples for
 * retraining, and a drift detector makes it forget those of an old concept.
 * online.h has the single steps for callers that bring their own parts; for
 * feedback that arrives later, guardrails and versions see service.h. Equal
 * settings, seeds and samples give equal networks. */
typedef enum {
    GF_ONLINE_WINDOW,                 /* the latest samples */
    GF_ONLINE_RESERVOIR,              /* a uniform sample of the stream */
    GF_ONLINE_KEEP_ALL                /* all; GF_BUFFER_TOO_SMALL once memory_size is reached */
} gf_online_memory;
typedef enum { GF_ONLINE_ADWIN, GF_ONLINE_PAGE_HINKLEY, GF_ONLINE_NO_DETECTOR } gf_online_detector;
typedef struct {
    size_t hot_shots; double hot_shot_rate;          /* steps on every new sample */
    double training_split;                           /* share of the memory that iterate trains on */
    size_t minimum_samples;                          /* in the memory before iterate trains */
    size_t min_epochs, max_epochs;                   /* drawn at random per iteration, */
    double min_learning_rate, max_learning_rate;     /* like the learning rate */
    size_t batch_size;
    gf_optimizer_kind optimizer;                     /* of iterate, started anew every time */
    gf_activation hidden_activation, output_activation;
    double target_score; size_t max_loops;           /* of settle */
    double regression_threshold;                     /* largest error of a correct value */
    gf_online_memory memory; size_t memory_size;
    gf_online_detector detector; double drift_delta; /* confidence of ADWIN, threshold of Page-Hinkley; 0: default */
    size_t prequential_window;
    uint64_t drift_cooldown;                         /* one change is reported once */
    uint64_t seed;
    void (*on_drift)(uint64_t sample, size_t kept, size_t forgotten, void *user); /* optional */
    int (*should_stop)(void *user);                  /* optional, ends iterate with GF_CANCELLED */
    void *user;
} gf_online_config;
/* 5 steps at .5, split .7, 10 samples, 10 to 30 epochs at .2 to .5 with plain
 * gradient descent, sigmoid, score .7 in 5 loops, threshold .05, a window of
 * 5000 samples, ADWIN, 500 results and a cooldown of 200 samples. */
gf_status gf_online_config_default(gf_online_config *config);

/* Points into the memory given to init or read. Do not change or copy it. */
typedef struct {
    gf_online_config config;
    size_t inputs, outputs, classes;                 /* classes is 0 for values */
    gf_dense_network network;
    double *samples; size_t first, length;           /* rings of input and target */
    gf_prequential prequential;
    gf_adwin *adwin; gf_page_hinkley page_hinkley;
    gf_confusion last_confusion; double last_score; size_t last_tested; /* of the last iterate */
    uint64_t seen;                                   /* offered to the memory since it was cleared */
    uint64_t learned, drifts, last_drift;
    gf_random random; gf_optimizer optimizer;
    double *scratch; size_t scratch_count; size_t *indices;
    size_t bytes;
} gf_online_learner;
/* hidden has the sizes of hidden_count layers, at most 15. */
gf_status gf_online_learner_memory(const gf_online_config *config, size_t inputs, const size_t *hidden, size_t hidden_count,
                                   size_t classes, size_t *bytes);
/* memory is aligned for double and size_t and stays with the learner. */
gf_status gf_online_learner_init(gf_online_learner *learner, const gf_online_config *config, size_t inputs, const size_t *hidden,
                                 size_t hidden_count, size_t classes, void *memory, size_t bytes);
typedef struct {
    size_t label;                                    /* predicted class */
    double error;                                    /* 0 or 1, or the absolute error */
    int drift; size_t kept, forgotten;
} gf_online_result;
/* Test then train. target is a class index or a value; output receives the
 * prediction made before. A step whose gradient is not finite is skipped. */
gf_status gf_online_learner_learn(gf_online_learner *learner, const double *input, size_t input_count, double target,
                                  double *output, size_t output_count, gf_online_result *result);
/* Stores and trains without scoring. GF_END: the same input is stored already
 * and force is 0; nothing changed. */
gf_status gf_online_learner_inject(gf_online_learner *learner, const double *input, size_t input_count, double target, int force);
typedef struct { double score, learning_rate; size_t epochs, trained, tested; gf_fit_report fit; } gf_online_iteration;
/* Trains on a random part of the memory, keeps the weights of the best epoch on
 * the rest and scores them there: macro F1, or the share of values within the
 * threshold. GF_END: too few samples. GF_OVERFLOW: the loss was not finite in
 * the first epoch. */
gf_status gf_online_learner_iterate(gf_online_learner *learner, gf_online_iteration *iteration);
/* Iterates until target_score, at most max_loops times. */
gf_status gf_online_learner_settle(gf_online_learner *learner, gf_online_iteration *last);
gf_status gf_online_learner_predict(gf_online_learner *learner, const double *input, size_t input_count, double *output, size_t output_count);
/* A file with the network, the samples and the state of detector, scores and
 * random numbers: a learner read back goes on exactly like the saved one.
 * Little-endian with a checksum. Callbacks are not saved; set them in
 * learner->config after reading. open reports the memory that read needs. */
gf_status gf_online_learner_size(const gf_online_learner *learner, size_t *bytes);
gf_status gf_online_learner_write(const gf_online_learner *learner, void *output, size_t capacity, size_t *written);
gf_status gf_online_learner_open(const void *input, size_t length, size_t *memory_bytes);
gf_status gf_online_learner_read(const void *input, size_t length, void *memory, size_t bytes, gf_online_learner *learner);
#ifdef __cplusplus
}
#endif
#endif
