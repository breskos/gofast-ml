/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/online.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)
static void learner(void) {
    double w=0,b=0,x=1,storage[10],ring[3],scratch[8],pred,error; size_t i;
    gf_dense_layer layer={1,1,&w,&b,GF_LINEAR,NULL,NULL}; gf_dense_network net={&layer,1};
    gf_sample_memory memory; gf_prequential stats;
    CHECK(gf_sample_memory_init(&memory,GF_MEMORY_WINDOW,5,1,1,storage,10,1)==GF_OK);
    CHECK(gf_prequential_init(&stats,ring,3,0,NULL,0)==GF_OK);
    CHECK(gf_online_regression_step(&net,&memory,&stats,&x,1,1,1,.1,&pred,&error,scratch,8)==GF_OK);
    CHECK(pred==0 && error==1 && fabs(w-.1)<1e-14 && fabs(b-.1)<1e-14);
    for (i=0;i<100;++i) CHECK(gf_online_regression_step(&net,&memory,&stats,&x,1,1,1,.1,&pred,&error,scratch,8)==GF_OK);
    CHECK(fabs(pred-1)<1e-9 && memory.length==5 && stats.regression.count==101);
    CHECK(gf_online_regression_step(&net,&memory,&stats,&x,1,NAN,1,.1,&pred,&error,scratch,8)==GF_INVALID_ARGUMENT);
    CHECK(gf_online_regression_step(&net,&memory,&stats,&x,0,1,1,.1,&pred,&error,scratch,8)==GF_DIMENSION_MISMATCH);
    CHECK(gf_online_regression_step(&net,&memory,&stats,&x,1,1,1,.1,&pred,&error,scratch,1)==GF_BUFFER_TOO_SMALL);
    {
        gf_page_hinkley detector; int drifted=0;
        w=0; b=0;
        CHECK(gf_sample_memory_init(&memory,GF_MEMORY_WINDOW,5,1,1,storage,10,1)==GF_OK);
        CHECK(gf_prequential_init(&stats,ring,3,0,NULL,0)==GF_OK);
        CHECK(gf_page_hinkley_init(&detector)==GF_OK); detector.threshold=.1; detector.min_samples=2;
        for (i=0;i<10;++i) CHECK(gf_online_regression_step_drift(&net,&memory,&stats,&detector,2,&x,1,0,0,0,&pred,&error,&drifted,scratch,8)==GF_OK && !drifted);
        CHECK(memory.length==5);
        CHECK(gf_online_regression_step_drift(&net,&memory,&stats,&detector,2,&x,1,1,0,0,&pred,&error,&drifted,scratch,8)==GF_OK && drifted);
        CHECK(memory.length==3 && memory.seen==11 && error==1);
        CHECK(gf_online_regression_step_drift(&net,&memory,&stats,NULL,2,&x,1,1,0,0,&pred,&error,&drifted,scratch,8)==GF_INVALID_ARGUMENT);
    }
    {
        static gf_adwin detector; int drifted=0,detected=0; w=0; b=0;
        CHECK(gf_sample_memory_init(&memory,GF_MEMORY_RESERVOIR,5,1,1,storage,10,1)==GF_OK);
        CHECK(gf_prequential_init(&stats,ring,3,0,NULL,0)==GF_OK);
        CHECK(gf_adwin_init(&detector,.002,5,5,1)==GF_OK);
        for (i=0;i<1100;++i) {
            CHECK(gf_online_regression_step_adwin(&net,&memory,&stats,&detector,&x,1,i<1000?0:2,0,0,&pred,&error,&drifted,scratch,8)==GF_OK);
            if (drifted && !detected) { CHECK(i==1005); detected=1; }
        }
        CHECK(detected);
    }
}
static void classification(void) {
    double w[]={0,0},b[]={0,0},x=1,storage[15],ring[3],scratch[16],error;
    uint64_t cells[4]; size_t predicted,i; int changed;
    gf_dense_layer layer={1,2,w,b,GF_SOFTMAX,NULL,NULL}; gf_dense_network net={&layer,1};
    gf_sample_memory memory; gf_prequential stats;
    CHECK(gf_sample_memory_init(&memory,GF_MEMORY_WINDOW,5,1,2,storage,15,1)==GF_OK);
    CHECK(gf_prequential_init(&stats,ring,3,2,cells,4)==GF_OK);
    CHECK(gf_online_classification_step(&net,&memory,&stats,NULL,2,&x,1,1,1,.1,&predicted,&error,&changed,scratch,16)==GF_OK);
    CHECK(predicted==0 && error==1 && !changed);
    for (i=0;i<30;++i) CHECK(gf_online_classification_step(&net,&memory,&stats,NULL,2,&x,1,1,1,.1,&predicted,&error,&changed,scratch,16)==GF_OK);
    CHECK(predicted==1 && error==0 && memory.length==5 && stats.classification.count==31);
    CHECK(gf_online_classification_step(&net,&memory,&stats,NULL,2,&x,1,2,1,.1,&predicted,&error,&changed,scratch,16)==GF_DIMENSION_MISMATCH);
    CHECK(gf_online_classification_step(&net,&memory,&stats,NULL,2,&x,1,1,1,.1,&predicted,&error,&changed,scratch,1)==GF_BUFFER_TOO_SMALL);
    {
        gf_page_hinkley detector; w[0]=w[1]=b[0]=b[1]=0;
        CHECK(gf_sample_memory_init(&memory,GF_MEMORY_WINDOW,5,1,2,storage,15,1)==GF_OK);
        CHECK(gf_prequential_init(&stats,ring,3,2,cells,4)==GF_OK);
        CHECK(gf_page_hinkley_init(&detector)==GF_OK); detector.threshold=.1; detector.min_samples=2;
        for (i=0;i<10;++i) CHECK(gf_online_classification_step(&net,&memory,&stats,&detector,2,&x,1,0,0,0,&predicted,&error,&changed,scratch,16)==GF_OK && !changed);
        CHECK(gf_online_classification_step(&net,&memory,&stats,&detector,2,&x,1,1,0,0,&predicted,&error,&changed,scratch,16)==GF_OK && changed);
        CHECK(memory.length==3 && error==1);
    }
    {
        static gf_adwin detector; int detected=0; w[0]=w[1]=b[0]=b[1]=0;
        CHECK(gf_sample_memory_init(&memory,GF_MEMORY_RESERVOIR,5,1,2,storage,15,1)==GF_OK);
        CHECK(gf_prequential_init(&stats,ring,3,2,cells,4)==GF_OK);
        CHECK(gf_adwin_init(&detector,.002,5,5,1)==GF_OK);
        for (i=0;i<6000;++i) {
            size_t actual=(i>=2000 && i<4000) ? 1 : 0;
            CHECK(gf_online_classification_step_adwin(&net,&memory,&stats,&detector,&x,1,actual,0,0,&predicted,&error,&changed,scratch,16)==GF_OK);
            if (changed) { CHECK(i<4000); if (!detected) CHECK(i==2008); detected=1; }
        }
        CHECK(detected);
        CHECK(gf_online_classification_step_adwin(&net,&memory,&stats,NULL,&x,1,0,0,0,&predicted,&error,&changed,scratch,16)==GF_INVALID_ARGUMENT);
    }
}
static void window_retention(void) {
    size_t capacity,total,keep,i,slot; int kept; double storage[16],tmp[2],x,y;
    const double *px,*py; gf_sample_memory memory;
    for (capacity=1;capacity<=8;++capacity) for (total=0;total<=18;++total) for (keep=0;keep<=capacity;++keep) {
        size_t expected=total<capacity ? total : capacity;
        CHECK(gf_sample_memory_init(&memory,GF_MEMORY_WINDOW,capacity,1,1,storage,16,1)==GF_OK);
        for (i=0;i<total;++i) { x=(double)i; y=x+1; CHECK(gf_sample_memory_add(&memory,&x,1,&y,1,&kept,&slot)==GF_OK); }
        if (expected>keep) expected=keep;
        CHECK(gf_sample_memory_keep_recent(&memory,keep,tmp,2)==GF_OK && memory.length==expected && memory.seen==total);
        for (i=0;i<expected;++i) {
            size_t first=memory.length==memory.capacity ? memory.next : 0;
            CHECK(gf_sample_memory_get(&memory,(first+i)%memory.capacity,&px,&py)==GF_OK);
            CHECK(*px==(double)(total-expected+i) && *py==*px+1);
        }
    }
}
static void retrain(void) {
    double w=0,b=0,storage[20],work[128],x,y,first[2],second[2]; size_t i,slot,need,indices[10]; int kept;
    gf_dense_layer layer={1,1,&w,&b,GF_LINEAR,NULL,NULL}; gf_dense_network net={&layer,1};
    gf_sample_memory memory; gf_optimizer opt; gf_fit_report report;
    gf_fit_config config={500,4,0,0,.03,0,0,GF_RATE_CONSTANT,42,0,NULL};
    CHECK(gf_sample_memory_init(&memory,GF_MEMORY_WINDOW,10,1,1,storage,20,1)==GF_OK);
    CHECK(gf_online_retrain_workspace(&net,&memory,.8,4,&need)==GF_INVALID_ARGUMENT);
    for (i=0;i<10;++i) {
        x=((double)i-4.5)/4.5; y=2*x+1;
        CHECK(gf_sample_memory_add(&memory,&x,1,&y,1,&kept,&slot)==GF_OK);
    }
    CHECK(gf_online_retrain_workspace(&net,&memory,.8,4,&need)==GF_OK && need<=128);
    CHECK(gf_online_retrain_workspace(&net,&memory,1,4,&need)==GF_INVALID_ARGUMENT);
    CHECK(gf_optimizer_init(&opt,GF_OPT_ADAM,2,first,second)==GF_OK);
    CHECK(gf_online_retrain_regression(&net,&memory,.8,&config,&opt,&report,work,1,indices,10)==GF_BUFFER_TOO_SMALL);
    CHECK(gf_online_retrain_regression(&net,&memory,.8,&config,&opt,&report,work,128,indices,10)==GF_OK);
    CHECK(fabs(w-2)<.01 && fabs(b-1)<.01 && report.epochs_completed==500);
}
static void retrain_classification(void) {
    double w[]={0,0},b[]={0,0},storage[60],scratch[256],first[4],second[4],x,y[2],prediction[2];
    size_t i,slot,nd,ni,indices[80]; int kept; gf_sample_memory memory; gf_optimizer opt; gf_fit_report report;
    gf_dense_layer layer={1,2,w,b,GF_SOFTMAX,NULL,NULL}; gf_dense_network net={&layer,1};
    gf_fit_config config={200,4,0,0,.05,0,0,GF_RATE_CONSTANT,42,0,NULL};
    CHECK(gf_sample_memory_init(&memory,GF_MEMORY_WINDOW,20,1,2,storage,60,1)==GF_OK);
    for (i=0;i<20;++i) {
        x=i<10 ? -1 : 1; y[0]=i<10 ? 1 : 0; y[1]=1-y[0];
        CHECK(gf_sample_memory_add(&memory,&x,1,y,2,&kept,&slot)==GF_OK);
    }
    CHECK(gf_online_retrain_classification_workspace(&net,&memory,4,&nd,&ni)==GF_OK && nd<=256 && ni==64);
    CHECK(gf_optimizer_init(&opt,GF_OPT_ADAM,4,first,second)==GF_OK);
    CHECK(gf_online_retrain_classification(&net,&memory,.8,&config,&opt,&report,scratch,1,indices,80)==GF_BUFFER_TOO_SMALL);
    CHECK(gf_online_retrain_classification(&net,&memory,.8,&config,&opt,&report,scratch,256,indices,80)==GF_OK);
    x=1; CHECK(gf_dense_predict(&net,&x,1,prediction,2,scratch,256)==GF_OK && prediction[1]>.95);
    x=-1; CHECK(gf_dense_predict(&net,&x,1,prediction,2,scratch,256)==GF_OK && prediction[0]>.95);
    storage[1]=.5;
    CHECK(gf_online_retrain_classification(&net,&memory,.8,&config,&opt,&report,scratch,256,indices,80)==GF_INVALID_ARGUMENT);
}
int main(void) {
    double data[10],data2[10],tmp[2],x,y; const double *px,*py; gf_sample_memory a,b;
    int kept,kept2; size_t slot=0,slot2=0,i,drops=0;
    CHECK(gf_sample_memory_init(NULL,GF_MEMORY_WINDOW,5,1,1,data,10,1)==GF_INVALID_ARGUMENT);
    CHECK(gf_sample_memory_init(&a,GF_MEMORY_WINDOW,5,SIZE_MAX,1,data,10,1)==GF_OVERFLOW);
    CHECK(gf_sample_memory_init(&a,GF_MEMORY_WINDOW,5,1,1,data,9,1)==GF_BUFFER_TOO_SMALL);
    CHECK(gf_sample_memory_init(&a,GF_MEMORY_WINDOW,5,1,1,data,10,1)==GF_OK);
    CHECK(gf_sample_memory_get(&a,0,&px,&py)==GF_DIMENSION_MISMATCH);
    for (i=0;i<8;++i) {
        x=(double)i; y=2*x;
        CHECK(gf_sample_memory_add(&a,&x,1,&y,1,&kept,&slot)==GF_OK && kept);
    }
    CHECK(a.length==5 && a.seen==8 && a.next==3);
    CHECK(gf_sample_memory_get(&a,0,&px,&py)==GF_OK && *px==5 && *py==10);
    CHECK(gf_sample_memory_get(&a,3,&px,&py)==GF_OK && *px==3 && *py==6);
    CHECK(gf_sample_memory_keep_recent(&a,2,tmp,1)==GF_BUFFER_TOO_SMALL);
    CHECK(gf_sample_memory_keep_recent(&a,2,tmp,2)==GF_OK && a.length==2 && a.seen==8);
    CHECK(gf_sample_memory_get(&a,0,&px,&py)==GF_OK && *px==6 && *py==12);
    CHECK(gf_sample_memory_get(&a,1,&px,&py)==GF_OK && *px==7 && *py==14);
    x=8; y=16; CHECK(gf_sample_memory_add(&a,&x,1,&y,1,&kept,&slot)==GF_OK && slot==2);
    CHECK(gf_sample_memory_keep_recent(&a,5,tmp,2)==GF_OK && a.length==3);
    CHECK(gf_sample_memory_get(NULL,0,&px,&py)==GF_INVALID_ARGUMENT);
    x=NAN; CHECK(gf_sample_memory_add(&a,&x,1,&y,1,&kept,&slot)==GF_INVALID_ARGUMENT && a.seen==9);
    x=1; CHECK(gf_sample_memory_add(&a,&x,0,&y,1,&kept,&slot)==GF_DIMENSION_MISMATCH);
    a.seen=UINT64_MAX; CHECK(gf_sample_memory_add(&a,&x,1,&y,1,&kept,&slot)==GF_OVERFLOW);
    CHECK(gf_sample_memory_init(&a,GF_MEMORY_RESERVOIR,5,1,1,data,10,9)==GF_OK);
    CHECK(gf_sample_memory_init(&b,GF_MEMORY_RESERVOIR,5,1,1,data2,10,9)==GF_OK);
    for (i=0;i<200;++i) {
        x=(double)i; y=x+1;
        CHECK(gf_sample_memory_add(&a,&x,1,&y,1,&kept,&slot)==GF_OK);
        CHECK(gf_sample_memory_add(&b,&x,1,&y,1,&kept2,&slot2)==GF_OK && kept==kept2);
        if (kept) CHECK(slot==slot2); else ++drops;
    }
    CHECK(drops>100 && a.seen==200 && a.length==5);
    for (i=0;i<10;++i) CHECK(data[i]==data2[i]);
    CHECK(gf_sample_memory_keep_recent(&a,2,tmp,2)==GF_OK && a.length==0 && a.seen==0);
    CHECK(gf_sample_memory_clear(NULL)==GF_INVALID_ARGUMENT);
    learner(); classification(); window_retention(); retrain(); retrain_classification(); puts("online tests passed"); return 0;
}
