/* SPDX-License-Identifier: Apache-2.0 */
/* Bounded regression service: cc -std=c99 -Iinclude examples/online_service.c
 * build/libgofast.a -lm -o online_service */
#include "gofast/service.h"
#include <stdio.h>
#include <string.h>

int main(void) {
    double live_w[1]={0},live_b[1]={0},shadow_w[1]={0},shadow_b[1]={0},previous_w[1]={0},previous_b[1]={0};
    gf_dense_layer live_layer={1,1,live_w,live_b,GF_LINEAR,NULL,NULL};
    gf_dense_layer shadow_layer={1,1,shadow_w,shadow_b,GF_LINEAR,NULL,NULL};
    gf_dense_layer previous_layer={1,1,previous_w,previous_b,GF_LINEAR,NULL,NULL};
    gf_dense_network live={&live_layer,1},shadow={&shadow_layer,1},previous={&previous_layer,1};
    gf_pending_slot pending_slots[4]; double pending_data[8]; gf_pending_events pending;
    gf_replay_slot replay_slots[8],holdout_slots[4]; double replay_data[16],holdout_data[8];
    gf_event_replay replay,holdout; gf_optimizer optimizer; gf_service service; gf_service_config cfg;
    gf_service_update update; double input[1],output[1],target[1],prediction[1];
    double predict_scratch[1],train_scratch[8],score_scratch[2];
    int evicted; uint64_t evicted_id; size_t i; gf_status status;
#define CHECK(call) do { status=(call); if (status!=GF_OK) { \
    fprintf(stderr,"%s failed: %s\n",#call,gf_status_string(status)); return 1; } } while (0)
    CHECK(gf_optimizer_init(&optimizer,GF_OPT_SGD,2,NULL,NULL));
    CHECK(gf_pending_init(&pending,4,1,1,30,pending_slots,4,pending_data,8));
    CHECK(gf_event_replay_init(&replay,8,1,1,replay_slots,8,replay_data,16,1));
    CHECK(gf_event_replay_init(&holdout,4,1,1,holdout_slots,4,holdout_data,8,2));
    memset(&cfg,0,sizeof cfg);
    cfg.task=GF_SERVICE_REGRESSION; cfg.metric=GF_EVENT_RMSE;
    cfg.replay_batch=1; cfg.steps=1; cfg.learning_rate=.01;
    cfg.holdout_every=2; cfg.minimum_holdout=1; cfg.publish_every=1; cfg.tolerance=.1;
    CHECK(gf_service_init(&service,&cfg,&live,&shadow,&previous,&optimizer,&pending,&replay,&holdout,0));
    for (i=0;i<6;++i) {
        double now=(double)i;
        input[0]=(double)i/5; target[0]=2*input[0];
        CHECK(gf_service_predict(&service,(uint64_t)i,now,input,1,output,1,predict_scratch,1,&evicted,&evicted_id));
        CHECK(gf_service_feedback(&service,(uint64_t)i,now,target,1,prediction,1,train_scratch,8,
                                   score_scratch,2,&update));
        printf("id=%zu predicted=%.4f target=%.4f holdout=%d published=%d version=%llu\n",
               i,output[0],target[0],update.holdout,update.published,(unsigned long long)update.version);
    }
#undef CHECK
    return 0;
}
