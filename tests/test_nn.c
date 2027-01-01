/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/nn.h"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)
typedef struct { size_t epochs, polls; } hook_state;
static int epoch_hook(const gf_fit_report *report, void *user) {
    hook_state *state=(hook_state *)user; ++state->epochs;
    CHECK(report->epochs_completed==state->epochs && report->last_learning_rate>0);
    return state->epochs<2;
}
static int cancel_hook(void *user) { hook_state *state=(hook_state *)user; return ++state->polls==2; }
static double cost(gf_dense_network *n, const double *x, double target) {
    double output, scratch[16];
    CHECK(gf_dense_predict(n,x,2,&output,1,scratch,16)==GF_OK);
    return 0.5*(output-target)*(output-target);
}
static void gradient(void) {
    double w1[]={.1,.2,-.3,.4},b1[]={.01,-.02},w2[]={.5,-.6},b2[]={.03};
    gf_dense_layer l[]={{2,2,w1,b1,GF_TANH,NULL,NULL},{2,1,w2,b2,GF_SIGMOID,NULL,NULL}};
    gf_dense_network n={l,2}; double *params[]={w1,w1+1,w1+2,w1+3,b1,b1+1,w2,w2+1,b2};
    double x[]={.7,-.2}, target[]={.4}, scratch[64], expected[9], loss; size_t i,p,t;
    CHECK(gf_dense_requirements(&n,&p,&t)==GF_OK && p==3 && t==15);
    for (i=0;i<9;++i) {
        double old=*params[i],hi,lo;
        *params[i]=old+1e-6; hi=cost(&n,x,target[0]);
        *params[i]=old-1e-6; lo=cost(&n,x,target[0]);
        *params[i]=old; expected[i]=(hi-lo)/2e-6;
    }
    {
        double before[9]; for (i=0;i<9;++i) before[i]=*params[i];
        CHECK(gf_dense_train(&n,x,2,target,1,1,0.01,&loss,scratch,64)==GF_OK);
        for (i=0;i<9;++i) CHECK(fabs((before[i]-*params[i])/0.01-expected[i])<1e-7);
    }
}
static void activations(void) {
    double w[]={1,-1},b[]={0,0},x[]={2},out[2],work[16]; size_t i;
    gf_dense_layer layer={1,2,w,b,GF_LINEAR,NULL,NULL}; gf_dense_network net={&layer,1};
    for (i=0;i<=GF_SOFTMAX;++i) {
        layer.activation=(gf_activation)i;
        CHECK(gf_dense_predict(&net,x,1,out,2,work,16)==GF_OK);
        if (i==GF_SIGMOID) CHECK(fabs(out[0]-1/(1+exp(-2)))<1e-12);
        if (i==GF_TANH) CHECK(fabs(out[1]-tanh(-2))<1e-12);
        if (i==GF_RELU) CHECK(out[0]==2 && out[1]==0);
        if (i==GF_LINEAR) CHECK(out[0]==2 && out[1]==-2);
        if (i==GF_SOFTMAX) CHECK(fabs(out[0]+out[1]-1)<1e-12);
    }
    {
        double labels[]={1,0,0,1}, inputs[]={2,-2},loss;
        CHECK(gf_dense_loss(&net,inputs,2,labels,4,2,&loss,work,16)==GF_OK && loss>0);
        CHECK(gf_dense_train(&net,inputs,2,labels,4,2,0.1,&loss,work,16)==GF_OK && loss>0);
    }
}
static void reference_batch(void) {
    double w1[]={.1,.2,-.3,.4},b1[]={.01,-.02},w2[]={.5,-.6},b2[]={.03};
    gf_dense_layer l[]={{2,2,w1,b1,GF_TANH,NULL,NULL},{2,1,w2,b2,GF_SIGMOID,NULL,NULL}};
    gf_dense_network n={l,2}; double x[]={.7,-.2,-.1,.8}, y[]={.4,.6}, scratch[64],loss;
    CHECK(gf_dense_loss(&n,x,4,y,2,2,&loss,scratch,64)==GF_OK);
    CHECK(fabs(loss-0.0098127906546592869)<1e-14);
    CHECK(gf_dense_train(&n,x,4,y,2,2,.01,&loss,scratch,64)==GF_OK);
    CHECK(fabs(loss-0.0098127906546592869)<1e-14);
    CHECK(fabs(w1[0]-0.099924864122594631)<1e-14 && fabs(w1[3]-0.39991399379057696)<1e-14);
    CHECK(fabs(b1[0]-0.0099763832151471537)<1e-14 && fabs(b1[1]-(-0.019975104072869714))<1e-14);
    CHECK(fabs(w2[0]-0.50001608575077383)<1e-14 && fabs(w2[1]-(-0.59989382749117537))<1e-14);
    CHECK(fabs(b2[0]-0.029956239054013668)<1e-14);
    l[0].activation=GF_RELU;
    CHECK(gf_dense_train(&n,x,4,y,2,2,.01,&loss,scratch,64)==GF_OK);
    l[0].activation=GF_LINEAR;
    CHECK(gf_dense_train(&n,x,4,y,2,2,.01,&loss,scratch,64)==GF_OK);
}
static void learn_xor(void) {
    double w1[]={.7,.2,.3,-.6,-.8,.7,-.4,-.3},b1[]={0,0,0,0};
    double w2[]={.5,-.8,.8,-.5},b2[]={0};
    double x[]={0,0,0,1,1,0,1,1}, y[]={0,1,1,0},work[64],out,loss; size_t i;
    gf_dense_layer l[]={{2,4,w1,b1,GF_TANH,NULL,NULL},{4,1,w2,b2,GF_SIGMOID,NULL,NULL}};
    gf_dense_network n={l,2};
    for (i=0;i<8000;++i) CHECK(gf_dense_train(&n,x,8,y,4,4,.8,&loss,work,64)==GF_OK);
    for (i=0;i<4;++i) {
        CHECK(gf_dense_predict(&n,x+2*i,2,&out,1,work,64)==GF_OK);
        CHECK(y[i] ? out>.9 : out<.1);
    }
}
static void optimizers(void) {
    double w=1,b=0,x=2,y=3,loss,work[8],first[2],second[2]; size_t i;
    const double expected_w[]={1.3,1.48,1.1975720490151049};
    const double expected_b[]={.15,.24,.19757204794983674};
    gf_dense_layer layer={1,1,&w,&b,GF_LINEAR,NULL,NULL}; gf_dense_network n={&layer,1}; gf_optimizer opt;
    CHECK(gf_optimizer_init(NULL,GF_OPT_SGD,2,NULL,NULL)==GF_INVALID_ARGUMENT);
    CHECK(gf_optimizer_init(&opt,GF_OPT_MOMENTUM,2,NULL,NULL)==GF_INVALID_ARGUMENT);
    CHECK(gf_optimizer_init(&opt,GF_OPT_ADAM,2,first,first)==GF_INVALID_ARGUMENT);
    CHECK(gf_optimizer_init(&opt,GF_OPT_SGD,SIZE_MAX,NULL,NULL)==GF_OVERFLOW);
    CHECK(gf_dense_train_with(&n,&x,1,&y,1,1,.1,NULL,&loss,work,8)==GF_INVALID_ARGUMENT);
    for (i=0;i<3;++i) {
        w=1; b=0;
        CHECK(gf_optimizer_init(&opt,(gf_optimizer_kind)i,2,first,second)==GF_OK);
        CHECK(gf_dense_train_with(&n,&x,1,&y,1,1,.1,&opt,&loss,work,8)==GF_OK && fabs(loss-.5)<1e-14);
        CHECK(gf_dense_train_with(&n,&x,1,&y,1,1,.1,&opt,&loss,work,8)==GF_OK && opt.step==2);
        CHECK(fabs(w-expected_w[i])<1e-13 && fabs(b-expected_b[i])<1e-13);
    }
    w=1; b=0;
    CHECK(gf_optimizer_init(&opt,GF_OPT_SGD,2,NULL,NULL)==GF_OK);
    opt.clip_norm=1; opt.weight_decay=.2;
    CHECK(gf_dense_train_with(&n,&x,1,&y,1,1,.1,&opt,&loss,work,8)==GF_OK);
    CHECK(fabs(w-(.98+.2/sqrt(5)))<1e-13 && fabs(b-.1/sqrt(5))<1e-13);
    opt.clip_norm=-1; CHECK(gf_dense_train_with(&n,&x,1,&y,1,1,.1,&opt,&loss,work,8)==GF_INVALID_ARGUMENT);
    CHECK(gf_optimizer_init(&opt,GF_OPT_ADAM,2,first,second)==GF_OK);
    opt.parameters=1; CHECK(gf_dense_train_with(&n,&x,1,&y,1,1,.1,&opt,&loss,work,8)==GF_INVALID_ARGUMENT); opt.parameters=2;
    opt.beta1=1; CHECK(gf_dense_train_with(&n,&x,1,&y,1,1,.1,&opt,&loss,work,8)==GF_INVALID_ARGUMENT); opt.beta1=.9;
    opt.beta2=1; CHECK(gf_dense_train_with(&n,&x,1,&y,1,1,.1,&opt,&loss,work,8)==GF_INVALID_ARGUMENT); opt.beta2=.999;
    opt.step=UINT64_MAX; CHECK(gf_dense_train_with(&n,&x,1,&y,1,1,.1,&opt,&loss,work,8)==GF_OVERFLOW); opt.step=0;
    {
        double before_w=w,before_b=b; first[1]=NAN;
        CHECK(gf_dense_train_with(&n,&x,1,&y,1,1,.1,&opt,&loss,work,8)==GF_OVERFLOW);
        CHECK(w==before_w && b==before_b && opt.step==0 && first[0]==0 && second[0]==0);
    }
}
static void initialize(void) {
    double w[8],b[4],copy[8]; size_t i,j; gf_dense_layer layer={2,4,w,b,GF_RELU,NULL,NULL};
    gf_dense_network n={&layer,1};
    CHECK(gf_dense_initialize(NULL,GF_INIT_AUTO,1)==GF_INVALID_ARGUMENT);
    CHECK(gf_dense_initialize(&n,(gf_initializer)99,1)==GF_INVALID_ARGUMENT);
    for (i=GF_INIT_AUTO;i<=GF_HE_NORMAL;++i) {
        gf_initializer init=(gf_initializer)i;
        CHECK(gf_dense_initialize(&n,init,123)==GF_OK);
        for (j=0;j<8;++j) { CHECK(isfinite(w[j])); copy[j]=w[j]; }
        for (j=0;j<4;++j) CHECK(b[j]==0);
        CHECK(gf_dense_initialize(&n,init,123)==GF_OK);
        for (j=0;j<8;++j) CHECK(w[j]==copy[j]);
        if (init==GF_INIT_AUTO || init==GF_HE_UNIFORM)
            for (j=0;j<8;++j) CHECK(fabs(w[j])<=sqrt(3));
    }
    layer.activation=GF_TANH;
    CHECK(gf_dense_initialize(&n,GF_INIT_AUTO,123)==GF_OK);
    for (j=0;j<8;++j) CHECK(fabs(w[j])<=1);
}
static void export32(void) {
    double w[]={.5,-1,2,.25},b[]={.2,-.3};
    gf_dense_layer layer={2,2,w,b,GF_SOFTMAX,NULL,NULL}; gf_dense_network n={&layer,1};
    gf_label labels[]={{"up",2},{"down",4}}; uint8_t bytes[128],reference[128];
    size_t size=0,written=0,got; FILE *f; gf_network32 model;
    CHECK(gf_dense_export32_size(&n,labels,2,&size)==GF_OK && size==66);
    CHECK(gf_dense_export32(&n,labels,2,bytes,size-1,&written)==GF_BUFFER_TOO_SMALL);
    CHECK(gf_dense_export32(&n,labels,2,bytes,sizeof bytes,&written)==GF_OK && written==size);
    f=fopen("tests/fixtures/dense_export.gln","rb"); CHECK(f!=NULL); got=fread(reference,1,sizeof reference,f);
    CHECK(!ferror(f)); CHECK(fclose(f)==0); CHECK(got==size && !memcmp(bytes,reference,size));
    CHECK(gf_network32_open(&model,bytes,size)==GF_OK && model.labels==2);
    CHECK(gf_dense_export32_size(&n,NULL,1,&size)==GF_INVALID_ARGUMENT);
    CHECK(gf_dense_export32_size(&n,labels,1,&size)==GF_DIMENSION_MISMATCH);
    CHECK(gf_dense_export32_size(&n,NULL,0,&size)==GF_OK && size==52);
    CHECK(gf_dense_export32(&n,NULL,0,bytes,sizeof bytes,&written)==GF_OK && written==52);
    labels[0].length=65537; CHECK(gf_dense_export32_size(&n,labels,2,&size)==GF_OVERFLOW); labels[0].length=2;
    labels[0].data=NULL; CHECK(gf_dense_export32_size(&n,labels,2,&size)==GF_INVALID_ARGUMENT); labels[0].data="up";
    w[0]=DBL_MAX; CHECK(gf_dense_export32_size(&n,labels,2,&size)==GF_OVERFLOW); w[0]=.5;
    b[0]=NAN; CHECK(gf_dense_export32_size(&n,labels,2,&size)==GF_OVERFLOW);
    CHECK(gf_dense_export32(&n,labels,2,NULL,sizeof bytes,&written)==GF_INVALID_ARGUMENT);
}
static void fit(void) {
    double w=0,b=0,x[]={-2,-1,0,1,2}, y[]={-3,-1,1,3,5},scratch[64],first[2],second[2];
    size_t indices[5],needed; gf_optimizer opt; gf_fit_report report;
    gf_dense_layer layer={1,1,&w,&b,GF_LINEAR,NULL,NULL}; gf_dense_network net={&layer,1};
    gf_fit_config cfg={500,3,0,10,.03,0,.8,GF_RATE_CONSTANT,42,0,NULL};
    CHECK(gf_dense_fit_workspace(NULL,5,3,&needed)==GF_INVALID_ARGUMENT);
    CHECK(gf_dense_fit_workspace(&net,0,3,&needed)==GF_INVALID_ARGUMENT);
    CHECK(gf_dense_fit_workspace(&net,5,3,&needed)==GF_OK && needed==13);
    CHECK(gf_optimizer_init(&opt,GF_OPT_ADAM,2,first,second)==GF_OK);
    CHECK(gf_dense_fit(&net,x,y,5,NULL,NULL,0,&cfg,&opt,&report,scratch,64,indices,5)==GF_OK);
    CHECK(fabs(w-2)<.01 && fabs(b-1)<.01 && report.epochs_completed==500 && report.stop==GF_FIT_EPOCHS);
    w=0; b=0; cfg.epochs=20; cfg.patience=2; cfg.min_delta=100; cfg.schedule=GF_RATE_STEP;
    CHECK(gf_optimizer_init(&opt,GF_OPT_SGD,2,NULL,NULL)==GF_OK);
    CHECK(gf_dense_fit(&net,x,y,5,x,y,5,&cfg,&opt,&report,scratch,64,indices,5)==GF_OK);
    CHECK(report.epochs_completed==3 && report.best_epoch==0 && report.stop==GF_FIT_PATIENCE);
    {
        double restored_w=w, restored_b=b;
        w=0; b=0; cfg.epochs=1;
        CHECK(gf_optimizer_init(&opt,GF_OPT_SGD,2,NULL,NULL)==GF_OK);
        CHECK(gf_dense_fit(&net,x,y,5,x,y,5,&cfg,&opt,&report,scratch,64,indices,5)==GF_OK);
        CHECK(fabs(w-restored_w)<1e-14 && fabs(b-restored_b)<1e-14);
    }
    cfg.epochs=2; cfg.patience=0; cfg.min_delta=0; cfg.schedule=GF_RATE_COSINE;
    CHECK(gf_dense_fit(&net,x,y,5,NULL,NULL,0,&cfg,&opt,&report,scratch,64,indices,5)==GF_OK);
    CHECK(report.epochs_completed==2);
    CHECK(gf_dense_fit(&net,x,y,5,NULL,NULL,0,&cfg,&opt,&report,scratch,1,indices,5)==GF_BUFFER_TOO_SMALL);
    cfg.patience=1; CHECK(gf_dense_fit(&net,x,y,5,NULL,NULL,0,&cfg,&opt,&report,scratch,64,indices,5)==GF_INVALID_ARGUMENT);
    cfg.patience=0; cfg.schedule=GF_RATE_STEP; cfg.step_every=0;
    CHECK(gf_dense_fit(&net,x,y,5,NULL,NULL,0,&cfg,&opt,&report,scratch,64,indices,5)==GF_INVALID_ARGUMENT);
}
static void fit_hooks(void) {
    double w=0,b=0,x[]={-1,1},y[]={-1,1},work[32]; size_t indices[2];
    gf_dense_layer layer={1,1,&w,&b,GF_LINEAR,NULL,NULL}; gf_dense_network n={&layer,1};
    gf_fit_config config={5,1,0,0,.1,0,0,GF_RATE_CONSTANT,42,0,NULL};
    gf_optimizer opt; gf_fit_report report; hook_state state={0,0}; gf_fit_hooks hooks={epoch_hook,NULL,&state};
    CHECK(gf_optimizer_init(&opt,GF_OPT_SGD,2,NULL,NULL)==GF_OK);
    CHECK(gf_dense_fit_with_hooks(&n,x,y,2,NULL,NULL,0,&config,&opt,&hooks,&report,work,32,indices,2)==GF_OK);
    CHECK(report.epochs_completed==2 && report.stop==GF_FIT_CALLBACK && state.epochs==2);
    hooks.on_epoch=NULL; hooks.cancelled=cancel_hook; state.polls=0;
    CHECK(gf_dense_fit_with_hooks(&n,x,y,2,NULL,NULL,0,&config,&opt,&hooks,&report,work,32,indices,2)==GF_CANCELLED);
    CHECK(report.epochs_completed==0 && state.polls==2);
}
static void weighted(void) {
    double w=1,b=0,x[]={2,1},y[]={3,0},weights[]={1.5,.5},work[8],loss;
    gf_dense_layer layer={1,1,&w,&b,GF_LINEAR,NULL,NULL}; gf_dense_network net={&layer,1}; gf_optimizer opt;
    CHECK(gf_optimizer_init(&opt,GF_OPT_SGD,2,NULL,NULL)==GF_OK);
    CHECK(gf_dense_train_weighted(&net,x,2,y,2,weights,2,2,.1,&opt,&loss,work,8)==GF_OK);
    CHECK(fabs(loss-.5)<1e-14 && fabs(w-1.125)<1e-14 && fabs(b-.05)<1e-14);
    CHECK(gf_dense_train_weighted(&net,x,2,y,2,weights,1,2,.1,&opt,&loss,work,8)==GF_DIMENSION_MISMATCH);
    weights[1]=-1; CHECK(gf_dense_train_weighted(&net,x,2,y,2,weights,2,2,.1,&opt,&loss,work,8)==GF_INVALID_ARGUMENT);
    CHECK(w==1.125 && opt.step==1);
}
static void weighted_fit(void) {
    double w=0,b=0,x[]={0,1},y[]={0,2},weights[]={1,3},batch_weights[2],work[32],loss;
    size_t indices[2]; gf_optimizer opt; gf_fit_report report;
    gf_fit_config config={1,2,0,0,.1,0,0,GF_RATE_CONSTANT,42,0,NULL};
    gf_dense_layer layer={1,1,&w,&b,GF_LINEAR,NULL,NULL}; gf_dense_network n={&layer,1};
    CHECK(gf_optimizer_init(&opt,GF_OPT_SGD,2,NULL,NULL)==GF_OK);
    CHECK(gf_dense_loss_weighted(&n,x,2,y,2,weights,2,2,&loss,work,32)==GF_OK && fabs(loss-1.5)<1e-14);
    CHECK(gf_dense_loss_weighted(&n,x,2,y,2,weights,1,2,&loss,work,32)==GF_DIMENSION_MISMATCH);
    CHECK(gf_dense_fit_weighted(&n,x,y,weights,2,2,x,y,weights,2,2,&config,&opt,NULL,&report,work,32,indices,2,batch_weights,2)==GF_OK);
    CHECK(fabs(w-.15)<1e-14 && fabs(b-.15)<1e-14 && fabs(report.last_train_loss-1.5)<1e-14);
    CHECK(fabs(report.last_validation_loss-1.0865625)<1e-14 && report.has_validation);
    weights[0]=0; weights[1]=0;
    CHECK(gf_dense_loss_weighted(&n,x,2,y,2,weights,2,2,&loss,work,32)==GF_OK);
    CHECK(gf_dense_fit_weighted(&n,x,y,weights,2,2,NULL,NULL,NULL,0,0,&config,&opt,NULL,&report,work,32,indices,2,batch_weights,2)==GF_INVALID_ARGUMENT);
    weights[1]=1; weights[0]=-1;
    CHECK(gf_dense_fit_weighted(&n,x,y,weights,2,2,NULL,NULL,NULL,0,0,&config,&opt,NULL,&report,work,32,indices,2,batch_weights,2)==GF_INVALID_ARGUMENT);
    CHECK(gf_dense_fit_weighted(&n,x,y,weights,1,2,NULL,NULL,NULL,0,0,&config,&opt,NULL,&report,work,32,indices,2,batch_weights,2)==GF_DIMENSION_MISMATCH);
    weights[0]=1; config.dropout=.5;
    CHECK(gf_optimizer_init(&opt,GF_OPT_SGD,2,NULL,NULL)==GF_OK);
    CHECK(gf_dense_fit_weighted(&n,x,y,weights,2,2,NULL,NULL,NULL,0,0,&config,&opt,NULL,&report,work,32,indices,2,batch_weights,2)==GF_OK);
    {
        double sw[]={0,0},sb[]={0,0},targets[]={1,0,0,1};
        gf_dense_layer soft={1,2,sw,sb,GF_SOFTMAX,NULL,NULL}; gf_dense_network sn={&soft,1};
        CHECK(gf_dense_loss_weighted(&sn,x,2,targets,4,weights,2,2,&loss,work,32)==GF_OK);
        CHECK(fabs(loss-log(2))<1e-14);
    }
}
static void layer_norm(void) {
    double w1[]={.1,.2,-.3,.4,.7,-.5},b1[]={.01,-.02,.08},g[]={1.1,.7,1.3},sh[]={.1,-.2,.3};
    double w2[]={.5,-.6,.8},b2[]={.03},x[]={.7,-.2,-.1,.8},y[]={.4,.6},work[64],out,loss;
    double *params[]={w1,w1+1,w1+2,w1+3,w1+4,w1+5,b1,b1+1,b1+2,g,g+1,g+2,sh,sh+1,sh+2,w2,w2+1,w2+2,b2};
    double expected[19],before[19]; size_t i,p,t;
    gf_dense_layer layers[]={{2,3,w1,b1,GF_TANH,g,sh},{3,1,w2,b2,GF_SIGMOID,NULL,NULL}};
    gf_dense_network n={layers,2};
    CHECK(gf_dense_requirements(&n,&p,&t)==GF_OK && p==4 && t==27);
    CHECK(gf_dense_predict(&n,x,2,&out,1,work,64)==GF_OK && fabs(out-.76392862745362422)<1e-14);
    for (i=0;i<19;++i) {
        double original=*params[i],hi,lo;
        *params[i]=original+1e-6; hi=cost(&n,x,y[0]);
        *params[i]=original-1e-6; lo=cost(&n,x,y[0]);
        *params[i]=original; before[i]=original; expected[i]=(hi-lo)/2e-6;
    }
    CHECK(gf_dense_train(&n,x,2,y,1,1,.01,&loss,work,64)==GF_OK);
    for (i=0;i<19;++i) { CHECK(fabs((before[i]-*params[i])/.01-expected[i])<1e-7); *params[i]=before[i]; }
    CHECK(gf_dense_train(&n,x,4,y,2,2,.01,&loss,work,64)==GF_OK);
    CHECK(fabs(loss-.051299666571927208)<1e-14);
    CHECK(fabs(w1[0]-.099730880555539192)<1e-14 && fabs(b1[1]-(-.020068868000237716))<1e-14);
    CHECK(fabs(g[0]-1.1000828141860945)<1e-14 && fabs(sh[1]-(-.20005674961168401))<1e-14);
    CHECK(fabs(w2[2]-.79941366165204208)<1e-14 && fabs(b2[0]-.029970153140605429)<1e-14);
    {
        double first[19],second[19]; gf_optimizer opt;
        for (i=0;i<19;++i) *params[i]=before[i];
        CHECK(gf_optimizer_init(&opt,GF_OPT_ADAM,19,first,second)==GF_OK);
        CHECK(gf_dense_train_with(&n,x,4,y,2,2,.01,&opt,&loss,work,64)==GF_OK);
        CHECK(gf_dense_train_with(&n,x,4,y,2,2,.01,&opt,&loss,work,64)==GF_OK);
        CHECK(fabs(w1[0]-.080002518853853177)<1e-13 && fabs(b1[1]-(-.040013529512443503))<1e-13);
        CHECK(fabs(g[0]-1.1200108396616024)<1e-13 && fabs(sh[1]-(-.22000221218066351))<1e-13);
        CHECK(fabs(w2[2]-.78000414077360958)<1e-13 && fabs(b2[0]-.01002341418463655)<1e-13);
    }
    layers[0].shift=NULL; CHECK(gf_dense_requirements(&n,&p,&t)==GF_INVALID_ARGUMENT); layers[0].shift=sh;
    layers[1].gain=g; layers[1].shift=sh; CHECK(gf_dense_requirements(&n,&p,&t)==GF_INVALID_ARGUMENT);
    layers[1].gain=NULL; layers[1].shift=NULL;
    CHECK(gf_dense_initialize(&n,GF_INIT_AUTO,3)==GF_OK);
    for (i=0;i<3;++i) CHECK(g[i]==1 && sh[i]==0);
}
static void layer_norm_export(void) {
    double w1[]={1,2,-1,.5,.25,-2},b1[]={.1,-.2,.3},gain[]={1,2,.5},shift[]={.1,0,.2};
    double w2[]={1,2,3,-2,.5,1},b2[]={.4,-.6};
    gf_dense_layer layers[]={{2,3,w1,b1,GF_TANH,gain,shift},{3,2,w2,b2,GF_SOFTMAX,NULL,NULL}};
    gf_dense_network n={layers,2}; gf_label labels[]={{"first",5},{"second",6}};
    unsigned char output[256],reference[256]; size_t size,got; FILE *f;
    CHECK(gf_dense_export32(&n,labels,2,output,sizeof output,&size)==GF_OK);
    f=fopen("tests/fixtures/network.gln","rb"); CHECK(f!=NULL); got=fread(reference,1,sizeof reference,f);
    CHECK(!ferror(f)); CHECK(fclose(f)==0); CHECK(got==size && !memcmp(output,reference,size));
}
static void layer_norm_stacked_and_fit(void) {
    double w1[]={.1,.2,-.3,.4},b1[]={.01,-.02},g1[]={1.1,.7},s1[]={.1,-.2};
    double w2[]={.7,-.5,.4,.9},b2[]={.08,-.03},g2[]={1.3,.8},s2[]={.3,.05};
    double w3[]={.5,-.6},b3[]={.03},x[]={.7,-.2,-.1,.8},y[]={.4,.6},work[128],loss;
    double *params[]={w1,w1+1,w1+2,w1+3,b1,b1+1,g1,g1+1,s1,s1+1,
                      w2,w2+1,w2+2,w2+3,b2,b2+1,g2,g2+1,s2,s2+1,w3,w3+1,b3};
    double before[23],gradient[23],restored[23]; size_t i,indices[2]; gf_optimizer opt; gf_fit_report report;
    gf_fit_config config={4,2,2,0,.01,100,0,GF_RATE_CONSTANT,7,0,NULL};
    gf_dense_layer layers[]={{2,2,w1,b1,GF_TANH,g1,s1},{2,2,w2,b2,GF_TANH,g2,s2},{2,1,w3,b3,GF_SIGMOID,NULL,NULL}};
    gf_dense_network n={layers,3};
    for (i=0;i<23;++i) {
        double v=*params[i],hi,lo;
        *params[i]=v+1e-6; hi=cost(&n,x,y[0]);
        *params[i]=v-1e-6; lo=cost(&n,x,y[0]);
        *params[i]=v; before[i]=v; gradient[i]=(hi-lo)/2e-6;
    }
    CHECK(gf_dense_train(&n,x,2,y,1,1,.01,&loss,work,128)==GF_OK);
    for (i=0;i<23;++i) { CHECK(fabs((before[i]-*params[i])/.01-gradient[i])<1e-7); *params[i]=before[i]; }
    CHECK(gf_optimizer_init(&opt,GF_OPT_SGD,23,NULL,NULL)==GF_OK);
    CHECK(gf_dense_fit(&n,x,y,2,x,y,2,&config,&opt,&report,work,128,indices,2)==GF_OK);
    CHECK(report.best_epoch==0 && report.epochs_completed==3);
    for (i=0;i<23;++i) { restored[i]=*params[i]; *params[i]=before[i]; }
    config.epochs=1;
    CHECK(gf_optimizer_init(&opt,GF_OPT_SGD,23,NULL,NULL)==GF_OK);
    CHECK(gf_dense_fit(&n,x,y,2,x,y,2,&config,&opt,&report,work,128,indices,2)==GF_OK);
    for (i=0;i<23;++i) CHECK(fabs(restored[i]-*params[i])<1e-14);
}
/* A stream whose first draw keeps (or drops) at a dropout rate of one half. */
static gf_random stream(int keep) {
    gf_random r,probe; uint64_t seed=0;
    do { gf_random_init(&r,seed++); probe=r; } while ((gf_random_uniform(&probe)>=.5)!=keep);
    return r;
}
static void dropout(void) {
    double w1=1,b1=0,w2=1,b2=0,x=1,y=0,work[32],loss; gf_random rng=stream(1),before=rng; gf_optimizer opt;
    gf_dense_layer layers[]={{1,1,&w1,&b1,GF_LINEAR,NULL,NULL},{1,1,&w2,&b2,GF_LINEAR,NULL,NULL}};
    gf_dense_network n={layers,2};
    CHECK(gf_optimizer_init(&opt,GF_OPT_SGD,4,NULL,NULL)==GF_OK);
    CHECK(gf_dense_train_dropout(&n,&x,1,&y,1,1,.1,.5,&rng,&opt,&loss,work,32)==GF_OK);
    CHECK(fabs(loss-2)<1e-14 && fabs(w1-.6)<1e-14 && fabs(b1-(-.4))<1e-14);
    CHECK(fabs(w2-.6)<1e-14 && fabs(b2-(-.2))<1e-14 && memcmp(&rng,&before,sizeof rng));
    w1=w2=1; b1=b2=0; rng=stream(0);
    CHECK(gf_optimizer_init(&opt,GF_OPT_SGD,4,NULL,NULL)==GF_OK);
    CHECK(gf_dense_train_dropout(&n,&x,1,&y,1,1,.1,.5,&rng,&opt,&loss,work,32)==GF_OK);
    CHECK(loss==0 && w1==1 && w2==1 && b1==0 && b2==0);
    rng=before; y=DBL_MAX;
    CHECK(gf_dense_train_dropout(&n,&x,1,&y,1,1,.1,.5,&rng,&opt,&loss,work,32)==GF_OVERFLOW);
    CHECK(!memcmp(&rng,&before,sizeof rng) && w1==1 && w2==1 && opt.step==1);
    y=0;
    CHECK(gf_dense_train_dropout(&n,&x,1,&y,1,1,.1,1,&rng,&opt,&loss,work,32)==GF_INVALID_ARGUMENT);
    CHECK(gf_dense_train_dropout(&n,&x,1,&y,1,1,.1,.5,&rng,&opt,&loss,work,7)==GF_BUFFER_TOO_SMALL);
    {
        double inputs[]={0,1},targets[]={0,1}; size_t indices[2]; gf_fit_report report;
        gf_fit_config config={2,1,0,0,.01,0,0,GF_RATE_CONSTANT,42,.5,NULL};
        CHECK(gf_optimizer_init(&opt,GF_OPT_SGD,4,NULL,NULL)==GF_OK);
        CHECK(gf_dense_fit(&n,inputs,targets,2,NULL,NULL,0,&config,&opt,&report,work,32,indices,2)==GF_OK);
        CHECK(report.epochs_completed==2 && opt.step==4);
    }
}
static void dropout_norm_gradient(void) {
    double w1[]={.1,.2,-.3,.4,.7,-.5},b1[]={.01,-.02,.08},g[]={1.1,.7,1.3},sh[]={.1,-.2,.3};
    double w2[]={.5,-.6,.8},b2[]={.03},x[]={.7,-.2},y[]={.4},work[64],loss;
    double *params[]={w1,w1+1,w1+2,w1+3,w1+4,w1+5,b1,b1+1,b1+2,g,g+1,g+2,sh,sh+1,sh+2,w2,w2+1,w2+2,b2};
    double original[19],gradient[19]; size_t i,j; gf_random rng; gf_optimizer opt;
    gf_dense_layer layers[]={{2,3,w1,b1,GF_TANH,g,sh},{3,1,w2,b2,GF_SIGMOID,NULL,NULL}};
    gf_dense_network n={layers,2};
    for (i=0;i<19;++i) original[i]=*params[i];
    for (i=0;i<19;++i) {
        double high,low;
        *params[i]=original[i]+1e-6; gf_random_init(&rng,0); CHECK(gf_optimizer_init(&opt,GF_OPT_SGD,19,NULL,NULL)==GF_OK);
        CHECK(gf_dense_train_dropout(&n,x,2,y,1,1,.01,.4,&rng,&opt,&high,work,64)==GF_OK);
        for (j=0;j<19;++j) *params[j]=original[j];
        *params[i]=original[i]-1e-6; gf_random_init(&rng,0); CHECK(gf_optimizer_init(&opt,GF_OPT_SGD,19,NULL,NULL)==GF_OK);
        CHECK(gf_dense_train_dropout(&n,x,2,y,1,1,.01,.4,&rng,&opt,&low,work,64)==GF_OK);
        for (j=0;j<19;++j) *params[j]=original[j];
        gradient[i]=(high-low)/2e-6;
    }
    gf_random_init(&rng,0); CHECK(gf_optimizer_init(&opt,GF_OPT_SGD,19,NULL,NULL)==GF_OK);
    CHECK(gf_dense_train_dropout(&n,x,2,y,1,1,.01,.4,&rng,&opt,&loss,work,64)==GF_OK);
    for (i=0;i<19;++i) CHECK(fabs((original[i]-*params[i])/.01-gradient[i])<1e-7);
}
static void errors(void) {
    double w[]={1},b[]={0},x[]={1},y[]={2},out=0,work[8],loss=0; size_t p,t;
    gf_dense_layer l={1,1,w,b,GF_LINEAR,NULL,NULL}; gf_dense_network n={&l,1};
    CHECK(gf_dense_requirements(NULL,&p,&t)==GF_INVALID_ARGUMENT);
    CHECK(gf_dense_requirements(&n,NULL,&t)==GF_INVALID_ARGUMENT);
    CHECK(gf_dense_requirements(&n,&p,&t)==GF_OK && p==1 && t==4);
    CHECK(gf_dense_predict(&n,x,0,&out,1,work,8)==GF_DIMENSION_MISMATCH);
    CHECK(gf_dense_predict(&n,x,1,&out,1,work,0)==GF_BUFFER_TOO_SMALL);
    CHECK(gf_dense_predict(&n,NULL,1,&out,1,work,8)==GF_INVALID_ARGUMENT);
    CHECK(gf_dense_loss(&n,x,1,y,1,0,&loss,work,8)==GF_INVALID_ARGUMENT);
    CHECK(gf_dense_loss(&n,x,0,y,1,1,&loss,work,8)==GF_DIMENSION_MISMATCH);
    CHECK(gf_dense_loss(&n,x,1,y,1,1,&loss,work,0)==GF_BUFFER_TOO_SMALL);
    CHECK(gf_dense_train(&n,x,1,y,1,0,1,&loss,work,8)==GF_INVALID_ARGUMENT);
    CHECK(gf_dense_train(&n,x,1,y,1,1,1,&loss,work,3)==GF_BUFFER_TOO_SMALL);
    CHECK(gf_dense_train(&n,x,0,y,1,1,1,&loss,work,8)==GF_DIMENSION_MISMATCH);
    y[0]=NAN; CHECK(gf_dense_train(&n,x,1,y,1,1,1,&loss,work,8)==GF_INVALID_ARGUMENT && w[0]==1); y[0]=2;
    x[0]=DBL_MAX; w[0]=2; CHECK(gf_dense_train(&n,x,1,y,1,1,1,&loss,work,8)==GF_OVERFLOW && w[0]==2); x[0]=1; w[0]=1;
    l.activation=(gf_activation)5; CHECK(gf_dense_requirements(&n,&p,&t)==GF_INVALID_ARGUMENT);
    l.activation=GF_LINEAR; l.inputs=SIZE_MAX; l.outputs=2; CHECK(gf_dense_requirements(&n,&p,&t)==GF_OVERFLOW);
}
int main(void) { gradient(); activations(); reference_batch(); learn_xor(); optimizers(); initialize(); export32(); fit(); fit_hooks(); weighted(); weighted_fit(); layer_norm(); layer_norm_export(); layer_norm_stacked_and_fit(); dropout(); dropout_norm_gradient(); errors(); puts("neural network tests passed"); return 0; }
