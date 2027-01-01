/* SPDX-License-Identifier: Apache-2.0 */
/* Shared by the ways to train a network. */
#ifndef GOFAST_NN_INTERNAL_H
#define GOFAST_NN_INTERNAL_H
#include "gofast/batch_network.h"
#include "gofast/nn.h"
#include <math.h>
/* Eight sums side by side, which a compiler can put into vector registers. */
static inline double gf_nn_dot(const double *a, const double *b, size_t n) {
    double s[8]={0,0,0,0,0,0,0,0}; size_t i=0,k;
    for (;i+8<=n;i+=8) for (k=0;k<8;++k) s[k]+=a[i+k]*b[i+k];
    for (;i<n;++i) s[0]+=a[i]*b[i];
    return ((s[0]+s[1])+(s[2]+s[3]))+((s[4]+s[5])+(s[6]+s[7]));
}
static inline double gf_nn_derivative(gf_activation a, double y) {
    if (a==GF_SIGMOID) return y*(1-y);
    if (a==GF_TANH) return 1-y*y;
    if (a==GF_RELU) return y>0 ? 1 : 0;
    return 1;
}
static inline void gf_nn_adam_factors(const gf_optimizer *opt, double *c1, double *c2) {
    *c1=*c2=1;
    if (opt && opt->kind==GF_OPT_ADAM) { *c1=1-pow(opt->beta1,(double)(opt->step+1)); *c2=1-pow(opt->beta2,(double)(opt->step+1)); }
}
/* The new value of one parameter; without commit it is only checked. */
static inline gf_status gf_nn_update(double *parameter, double gradient, double rate, double decay,
                                     gf_optimizer *opt, size_t index, int commit, double c1, double c2) {
    double result, first=0, second=0, base;
    if (!isfinite(*parameter) || !isfinite(gradient)) return GF_OVERFLOW;
    base=*parameter*(1-rate*decay);
    if (!opt || opt->kind==GF_OPT_SGD) result=base-rate*gradient;
    else if (opt->kind==GF_OPT_MOMENTUM) {
        first=opt->beta1*opt->first[index]-rate*gradient;
        result=base+first;
    } else {
        first=opt->beta1*opt->first[index]+(1-opt->beta1)*gradient;
        second=opt->beta2*opt->second[index]+(1-opt->beta2)*gradient*gradient;
        result=base-rate*(first/c1)/(sqrt(second/c2)+opt->epsilon);
    }
    if (!isfinite(result) || !isfinite(first) || !isfinite(second) || second<0) return GF_OVERFLOW;
    if (commit) {
        *parameter=result;
        if (opt && opt->kind!=GF_OPT_SGD) opt->first[index]=first;
        if (opt && opt->kind==GF_OPT_ADAM) opt->second[index]=second;
    }
    return GF_OK;
}
/* Masks are drawn for row sample of batch from a copy of stream. */
typedef struct { double *masks; double drop; const gf_random *stream; size_t batch, sample; } gf_nn_dropout;
gf_status gf_nn_forward(const gf_dense_network *net, const double *input, double *activations, const gf_nn_dropout *dropout);
gf_status gf_nn_check_optimizer(const gf_optimizer *optimizer, size_t parameters);

/* One update from a batch, which several threads can share: the rows pass
 * through the network, every neuron sums its gradient over the rows in their
 * order, and the parameters change. The result has the same bits as that of
 * gf_dense_train_with for every number of workers. */
typedef struct {
    gf_dense_network *net; const double *inputs; size_t batch;
    const double *targets, *weights;             /* squared error or cross-entropy; weights may be NULL */
    gf_dense_loss_gradient callback; void *user; /* or this, called by all workers */
    double rate, dropout; gf_random *random; gf_optimizer *optimizer; const gf_parallel *parallel;
} gf_nn_step;
gf_status gf_nn_step_size(const gf_dense_network *net, size_t batch, size_t *doubles);
gf_status gf_nn_step_run(const gf_nn_step *step, double *loss, double *scratch, size_t count);
/* Outputs of many rows; scratch has the activations of one row per worker. */
gf_status gf_nn_outputs(const gf_dense_network *net, const double *inputs, size_t rows, const gf_parallel *parallel, double *outputs, double *scratch);
/* parallel, or NULL if starting tasks takes longer than it saves. */
const gf_parallel *gf_nn_worth(const gf_dense_network *net, size_t rows, const gf_parallel *parallel);
#define GF_NN_OUTPUT_ROWS 512 /* computed at once with several workers */
gf_status gf_batch_network_step(gf_batch_network *network, const double *inputs, size_t input_values, size_t rows, double rate, gf_optimizer *optimizer,
                                gf_dense_batch_loss_gradient callback, void *user, const gf_parallel *parallel, double *mean_loss, double *scratch, size_t scratch_count,
                                size_t *offsets, size_t offset_count, gf_batchnorm_cache *caches, size_t cache_count);
#endif
