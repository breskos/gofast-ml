/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/online.h"
#include "gofast/split.h"
#include <math.h>
#include <string.h>

static uint64_t random64(uint64_t *state) {
    uint64_t z=(*state+=UINT64_C(0x9e3779b97f4a7c15));
    z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9);
    z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb);
    return z^(z>>31);
}
static uint64_t bounded(uint64_t *state, uint64_t bound) {
    uint64_t value,threshold=(uint64_t)(-bound)%bound;
    do { value=random64(state); } while (value<threshold);
    return value%bound;
}
gf_status gf_sample_memory_init(gf_sample_memory *m, gf_memory_mode mode,
                                 size_t capacity, size_t inputs, size_t outputs,
                                 double *storage, size_t count, uint64_t seed) {
    gf_sample_memory n; size_t width;
    if (!m || !storage || !capacity || !inputs || !outputs ||
        (mode!=GF_MEMORY_WINDOW && mode!=GF_MEMORY_RESERVOIR)) return GF_INVALID_ARGUMENT;
    if (inputs>SIZE_MAX-outputs) return GF_OVERFLOW;
    width=inputs+outputs;
    if (capacity>SIZE_MAX/width || capacity*width>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    if (count<capacity*width) return GF_BUFFER_TOO_SMALL;
    memset(&n,0,sizeof n); n.storage=storage; n.capacity=capacity; n.inputs=inputs;
    n.outputs=outputs; n.mode=mode; n.random_state=seed; *m=n; return GF_OK;
}
gf_status gf_sample_memory_add(gf_sample_memory *m, const double *input, size_t ni,
                                const double *target, size_t no, int *kept, size_t *slot) {
    size_t i,index; uint64_t next_seen,random_state; double *row;
    if (!m || !m->storage || !m->capacity || !input || !target || !kept || !slot) return GF_INVALID_ARGUMENT;
    if (ni!=m->inputs || no!=m->outputs) return GF_DIMENSION_MISMATCH;
    for (i=0;i<ni;++i) if (!isfinite(input[i])) return GF_INVALID_ARGUMENT;
    for (i=0;i<no;++i) if (!isfinite(target[i])) return GF_INVALID_ARGUMENT;
    if (m->seen==UINT64_MAX) return GF_OVERFLOW;
    next_seen=m->seen+1; random_state=m->random_state;
    if (m->length<m->capacity) index=m->length;
    else if (m->mode==GF_MEMORY_WINDOW) index=m->next;
    else {
        uint64_t choice=bounded(&random_state,next_seen);
        if (choice>=m->capacity) { m->seen=next_seen; m->random_state=random_state; *kept=0; return GF_OK; }
        index=(size_t)choice;
    }
    row=m->storage+index*(m->inputs+m->outputs);
    memcpy(row,input,ni*sizeof(*row)); memcpy(row+ni,target,no*sizeof(*row));
    if (m->length<m->capacity) ++m->length;
    else if (m->mode==GF_MEMORY_WINDOW) m->next=(m->next+1)%m->capacity;
    m->seen=next_seen; m->random_state=random_state; *slot=index; *kept=1; return GF_OK;
}
gf_status gf_sample_memory_get(const gf_sample_memory *m, size_t slot,
                                const double **input, const double **target) {
    if (!m || !m->storage || !input || !target) return GF_INVALID_ARGUMENT;
    if (slot>=m->length) return GF_DIMENSION_MISMATCH;
    *input=m->storage+slot*(m->inputs+m->outputs); *target=*input+m->inputs; return GF_OK;
}
gf_status gf_sample_memory_clear(gf_sample_memory *m) {
    if (!m || !m->storage || !m->capacity) return GF_INVALID_ARGUMENT;
    m->length=0; m->next=0; m->seen=0; return GF_OK;
}
static void reverse_rows(double *data, size_t begin, size_t end, size_t width, double *tmp) {
    while (begin<end && begin<--end) {
        memcpy(tmp,data+begin*width,width*sizeof(double));
        memcpy(data+begin*width,data+end*width,width*sizeof(double));
        memcpy(data+end*width,tmp,width*sizeof(double)); ++begin;
    }
}
gf_status gf_sample_memory_keep_recent(gf_sample_memory *m, size_t keep, double *scratch, size_t ns) {
    size_t width,drop;
    if (!m || !m->storage || !m->capacity || !scratch) return GF_INVALID_ARGUMENT;
    width=m->inputs+m->outputs;
    if (ns<width) return GF_BUFFER_TOO_SMALL;
    if (m->mode==GF_MEMORY_RESERVOIR) return gf_sample_memory_clear(m);
    if (keep>=m->length) return GF_OK;
    if (m->length==m->capacity && m->next) {
        reverse_rows(m->storage,0,m->next,width,scratch);
        reverse_rows(m->storage,m->next,m->capacity,width,scratch);
        reverse_rows(m->storage,0,m->capacity,width,scratch);
    }
    drop=m->length-keep;
    memmove(m->storage,m->storage+drop*width,keep*width*sizeof(double));
    m->length=keep; m->next=0; return GF_OK;
}
gf_status gf_online_drift_control_init(gf_online_drift_control *control,uint64_t cooldown,
                                        void (*callback)(const gf_drift_event *,void *),void *user) {
    if (!control) return GF_INVALID_ARGUMENT;
    memset(control,0,sizeof(*control)); control->cooldown=cooldown; control->on_drift=callback; control->user=user;
    return GF_OK;
}
static gf_status report_drift(gf_online_drift_control *control,size_t before,size_t after,int *changed) {
    gf_drift_event event;
    if (!control || !*changed) return GF_OK;
    if (control->drifts && control->learned-control->last_drift<=control->cooldown) { *changed=0; return GF_OK; }
    if (control->drifts==UINT64_MAX) return GF_OVERFLOW;
    ++control->drifts; control->last_drift=control->learned;
    event.sample=control->learned; event.kept=after; event.forgotten=before-after;
    if (control->on_drift) control->on_drift(&event,control->user);
    return GF_OK;
}
static gf_status regression_step(gf_dense_network *net, gf_sample_memory *memory,
                                  gf_prequential *stats, gf_page_hinkley *detector, gf_adwin *adwin,
                                  gf_online_drift_control *control, size_t keep_recent,
                                  const double *input, size_t ni, double target, size_t hotshots,
                                  double rate, double *prediction, double *error, int *drifted,
                                  double *scratch, size_t ns) {
    size_t pred_size,train_size,slot,i,before; int kept,changed=0; double pred,err,loss; gf_status status;
    if (!net || !memory || !stats || !input || !prediction || !error || !scratch ||
        !isfinite(target) || (hotshots && (!isfinite(rate) || rate<=0))) return GF_INVALID_ARGUMENT;
    status=gf_dense_requirements(net,&pred_size,&train_size); if (status!=GF_OK) return status;
    if (net->layers[net->count-1].outputs!=1 || ni!=net->layers[0].inputs ||
        memory->inputs!=ni || memory->outputs!=1) return GF_DIMENSION_MISMATCH;
    if (ns<train_size || ((detector || adwin) && ns<memory->inputs+memory->outputs)) return GF_BUFFER_TOO_SMALL;
    if (control && control->learned==UINT64_MAX) return GF_OVERFLOW;
    status=gf_dense_predict(net,input,ni,&pred,1,scratch,ns); if (status!=GF_OK) return status;
    if (control) ++control->learned;
    status=gf_prequential_add_regression(stats,target,pred,&err); if (status!=GF_OK) return status;
    before=memory->length;
    if (detector) {
        status=gf_page_hinkley_add(detector,err,&changed); if (status!=GF_OK) return status;
        if (changed) {
            status=gf_sample_memory_keep_recent(memory,keep_recent,scratch,ns);
            if (status!=GF_OK) return status;
        }
    }
    if (adwin) {
        status=gf_adwin_add(adwin,err,&changed); if (status!=GF_OK) return status;
        if (changed && adwin->change>0) {
            size_t retain=adwin->width>memory->length ? memory->length : (size_t)adwin->width;
            status=gf_sample_memory_keep_recent(memory,retain,scratch,ns);
            if (status!=GF_OK) return status;
        } else changed=0;
    }
    status=report_drift(control,before,memory->length,&changed); if (status!=GF_OK) return status;
    status=gf_sample_memory_add(memory,input,ni,&target,1,&kept,&slot); if (status!=GF_OK) return status;
    for (i=0;i<hotshots;++i) {
        status=gf_dense_train(net,input,ni,&target,1,1,rate,&loss,scratch,ns);
        if (status!=GF_OK) return status;
    }
    *prediction=pred; *error=err; if (drifted) *drifted=changed; return GF_OK;
}
gf_status gf_online_regression_step(gf_dense_network *net, gf_sample_memory *memory,
                                    gf_prequential *stats, const double *input,
                                    size_t ni, double target, size_t hotshots,
                                    double rate, double *prediction, double *error,
                                    double *scratch, size_t ns) {
    return regression_step(net,memory,stats,NULL,NULL,NULL,0,input,ni,target,hotshots,rate,prediction,error,NULL,scratch,ns);
}
gf_status gf_online_regression_step_drift(gf_dense_network *net, gf_sample_memory *memory,
                                          gf_prequential *stats, gf_page_hinkley *detector,
                                          size_t keep, const double *input, size_t ni,
                                          double target, size_t hotshots, double rate,
                                          double *prediction, double *error, int *drifted,
                                          double *scratch, size_t ns) {
    if (!detector || !drifted) return GF_INVALID_ARGUMENT;
    return regression_step(net,memory,stats,detector,NULL,NULL,keep,input,ni,target,hotshots,rate,prediction,error,drifted,scratch,ns);
}
gf_status gf_online_regression_step_adwin(gf_dense_network *net, gf_sample_memory *memory,
                                          gf_prequential *stats, gf_adwin *detector,
                                          const double *input, size_t ni, double target,
                                          size_t hotshots, double rate, double *prediction,
                                          double *error, int *drifted, double *scratch, size_t ns) {
    if (!detector || !drifted) return GF_INVALID_ARGUMENT;
    return regression_step(net,memory,stats,NULL,detector,NULL,0,input,ni,target,hotshots,rate,prediction,error,drifted,scratch,ns);
}
gf_status gf_online_regression_step_controlled(gf_dense_network *net,gf_sample_memory *memory,
                                                gf_prequential *stats,gf_online_drift_control *control,
                                                gf_page_hinkley *detector,gf_adwin *adwin,size_t keep,
                                                const double *input,size_t ni,double target,size_t hotshots,
                                                double rate,double *prediction,double *error,int *drifted,
                                                double *scratch,size_t ns) {
    if (!control || !drifted || (detector && adwin)) return GF_INVALID_ARGUMENT;
    return regression_step(net,memory,stats,detector,adwin,control,keep,input,ni,target,hotshots,rate,prediction,error,drifted,scratch,ns);
}
static gf_status classification_step(gf_dense_network *net, gf_sample_memory *memory,
                                      gf_prequential *stats, gf_page_hinkley *detector, gf_adwin *adwin,
                                      gf_online_drift_control *control, size_t keep, const double *input, size_t ni,
                                      size_t actual, size_t hotshots, double rate,
                                      size_t *predicted, double *error, int *drifted,
                                      double *scratch, size_t ns) {
    size_t pred_size,train_size,outputs,i,best=0,slot,before; int kept,changed=0;
    double *target,err,loss; gf_status status;
    if (!net || !memory || !stats || !input || !predicted || !error || !drifted || !scratch ||
        (hotshots && (!isfinite(rate) || rate<=0))) return GF_INVALID_ARGUMENT;
    status=gf_dense_requirements(net,&pred_size,&train_size); if (status!=GF_OK) return status;
    outputs=net->layers[net->count-1].outputs;
    if (outputs<2 || ni!=net->layers[0].inputs || memory->inputs!=ni || memory->outputs!=outputs ||
        stats->classification.classes!=outputs || actual>=outputs) return GF_DIMENSION_MISMATCH;
    if (train_size>SIZE_MAX-outputs || train_size+outputs>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    if (ns<train_size+outputs) return GF_BUFFER_TOO_SMALL;
    if (control && control->learned==UINT64_MAX) return GF_OVERFLOW;
    target=scratch+train_size;
    status=gf_dense_predict(net,input,ni,target,outputs,scratch,train_size); if (status!=GF_OK) return status;
    if (control) ++control->learned;
    for (i=1;i<outputs;++i) if (target[i]>target[best]) best=i;
    status=gf_prequential_add_class(stats,actual,best,&err); if (status!=GF_OK) return status;
    before=memory->length;
    if (detector) {
        status=gf_page_hinkley_add(detector,err,&changed); if (status!=GF_OK) return status;
        if (changed) {
            status=gf_sample_memory_keep_recent(memory,keep,scratch,train_size);
            if (status!=GF_OK) return status;
        }
    }
    if (adwin) {
        status=gf_adwin_add(adwin,err,&changed); if (status!=GF_OK) return status;
        if (changed && adwin->change>0) {
            size_t retain=adwin->width>memory->length ? memory->length : (size_t)adwin->width;
            status=gf_sample_memory_keep_recent(memory,retain,scratch,train_size);
            if (status!=GF_OK) return status;
        } else changed=0;
    }
    status=report_drift(control,before,memory->length,&changed); if (status!=GF_OK) return status;
    for (i=0;i<outputs;++i) target[i]=i==actual ? 1 : 0;
    status=gf_sample_memory_add(memory,input,ni,target,outputs,&kept,&slot); if (status!=GF_OK) return status;
    for (i=0;i<hotshots;++i) {
        status=gf_dense_train(net,input,ni,target,outputs,1,rate,&loss,scratch,train_size);
        if (status!=GF_OK) return status;
    }
    *predicted=best; *error=err; *drifted=changed; return GF_OK;
}
gf_status gf_online_classification_step(gf_dense_network *net, gf_sample_memory *memory,
                                        gf_prequential *stats, gf_page_hinkley *detector,
                                        size_t keep, const double *input, size_t ni,
                                        size_t actual, size_t hotshots, double rate,
                                        size_t *predicted, double *error, int *drifted,
                                        double *scratch, size_t ns) {
    return classification_step(net,memory,stats,detector,NULL,NULL,keep,input,ni,actual,hotshots,rate,predicted,error,drifted,scratch,ns);
}
gf_status gf_online_classification_step_adwin(gf_dense_network *net, gf_sample_memory *memory,
                                              gf_prequential *stats, gf_adwin *detector,
                                              const double *input, size_t ni,
                                              size_t actual, size_t hotshots, double rate,
                                              size_t *predicted, double *error, int *drifted,
                                              double *scratch, size_t ns) {
    if (!detector) return GF_INVALID_ARGUMENT;
    return classification_step(net,memory,stats,NULL,detector,NULL,0,input,ni,actual,hotshots,rate,predicted,error,drifted,scratch,ns);
}
gf_status gf_online_classification_step_controlled(gf_dense_network *net,gf_sample_memory *memory,
                                                    gf_prequential *stats,gf_online_drift_control *control,
                                                    gf_page_hinkley *detector,gf_adwin *adwin,size_t keep,
                                                    const double *input,size_t ni,size_t actual,size_t hotshots,
                                                    double rate,size_t *predicted,double *error,int *drifted,
                                                    double *scratch,size_t ns) {
    if (!control || !drifted || (detector && adwin)) return GF_INVALID_ARGUMENT;
    return classification_step(net,memory,stats,detector,adwin,control,keep,input,ni,actual,hotshots,rate,predicted,error,drifted,scratch,ns);
}
static gf_status retrain_sizes(const gf_dense_network *net, const gf_sample_memory *m,
                               double ratio, size_t batch, size_t *train_count, size_t *needed) {
    size_t pred,train,copy,fit; gf_status status;
    if (!m || !m->storage || m->length<2 || !isfinite(ratio) || ratio<=0 || ratio>=1 || !batch) return GF_INVALID_ARGUMENT;
    status=gf_dense_requirements(net,&pred,&train); if (status!=GF_OK) return status;
    if (m->outputs!=1 || net->layers[net->count-1].outputs!=1 || m->inputs!=net->layers[0].inputs) return GF_DIMENSION_MISMATCH;
    *train_count=(size_t)round((double)m->length*ratio);
    if (!*train_count || *train_count>=m->length) return GF_INVALID_ARGUMENT;
    status=gf_dense_fit_workspace(net,*train_count,batch,&fit); if (status!=GF_OK) return status;
    if (m->inputs==SIZE_MAX || m->length>SIZE_MAX/(m->inputs+1)) return GF_OVERFLOW;
    copy=m->length*(m->inputs+1);
    if (copy>SIZE_MAX-fit || copy+fit>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    *needed=copy+fit; return GF_OK;
}
gf_status gf_online_retrain_workspace(const gf_dense_network *net, const gf_sample_memory *m,
                                      double ratio, size_t batch, size_t *needed) {
    size_t count;
    if (!needed) return GF_INVALID_ARGUMENT;
    return retrain_sizes(net,m,ratio,batch,&count,needed);
}
gf_status gf_online_retrain_regression(gf_dense_network *net, const gf_sample_memory *m,
                                       double ratio, const gf_fit_config *cfg,
                                       gf_optimizer *opt, gf_fit_report *report,
                                       double *scratch, size_t ns, size_t *indices, size_t ni) {
    size_t ntrain,needed,i,d,n; double *x,*y,*fit; uint64_t rng; gf_status status;
    if (!cfg || !opt || !report || !scratch || !indices) return GF_INVALID_ARGUMENT;
    status=retrain_sizes(net,m,ratio,cfg->batch_size,&ntrain,&needed); if (status!=GF_OK) return status;
    n=m->length; d=m->inputs;
    if (ns<needed || ni<n) return GF_BUFFER_TOO_SMALL;
    x=scratch; y=x+n*d; fit=y+n; rng=cfg->seed;
    for (i=0;i<n;++i) indices[i]=i;
    for (i=n;i>1;--i) { size_t k=(size_t)bounded(&rng,(uint64_t)i),v=indices[i-1]; indices[i-1]=indices[k]; indices[k]=v; }
    for (i=0;i<n;++i) {
        const double *row=m->storage+indices[i]*(d+1);
        memcpy(x+i*d,row,d*sizeof(double)); y[i]=row[d];
    }
    return gf_dense_fit(net,x,y,ntrain,x+ntrain*d,y+ntrain,n-ntrain,cfg,opt,report,
                        fit,ns-(size_t)(fit-scratch),indices,ni);
}
gf_status gf_online_retrain_classification_workspace(const gf_dense_network *net,
                                                      const gf_sample_memory *m, size_t batch,
                                                      size_t *doubles, size_t *indices) {
    size_t pred,train,fit,d,o,n,copy; gf_status status;
    if (!m || !m->storage || m->length<2 || !batch || !doubles || !indices) return GF_INVALID_ARGUMENT;
    status=gf_dense_requirements(net,&pred,&train); if (status!=GF_OK) return status;
    n=m->length; d=m->inputs; o=m->outputs;
    if (o<2 || net->layers[0].inputs!=d || net->layers[net->count-1].outputs!=o) return GF_DIMENSION_MISMATCH;
    status=gf_dense_fit_workspace(net,n,batch,&fit); if (status!=GF_OK) return status;
    if (d>SIZE_MAX-o || n>SIZE_MAX/(d+o) || n>SIZE_MAX/3 || o>(SIZE_MAX-3*n)/2) return GF_OVERFLOW;
    copy=n*(d+o);
    if (copy>SIZE_MAX-fit || copy+fit>SIZE_MAX/sizeof(double) || 3*n+2*o>SIZE_MAX/sizeof(size_t)) return GF_OVERFLOW;
    *doubles=copy+fit; *indices=3*n+2*o; return GF_OK;
}
gf_status gf_online_retrain_classification(gf_dense_network *net, const gf_sample_memory *m,
                                           double ratio, const gf_fit_config *cfg,
                                           gf_optimizer *opt, gf_fit_report *report,
                                           double *scratch, size_t ns, size_t *indices, size_t ni) {
    size_t nd,nn,n,d,o,i,j,ntrain=0,train_pos=0,val_pos; size_t *labels,*flags,*order,*group;
    double *x,*y,*fit; gf_status status;
    if (!cfg || !opt || !report || !scratch || !indices || !isfinite(ratio) || ratio<=0 || ratio>=1) return GF_INVALID_ARGUMENT;
    status=gf_online_retrain_classification_workspace(net,m,cfg->batch_size,&nd,&nn); if (status!=GF_OK) return status;
    if (ns<nd || ni<nn) return GF_BUFFER_TOO_SMALL;
    n=m->length; d=m->inputs; o=m->outputs;
    labels=indices; flags=labels+n; order=flags+n; group=order+n;
    for (i=0;i<n;++i) {
        const double *target=m->storage+i*(d+o)+d; size_t found=o;
        for (j=0;j<o;++j) {
            if (target[j]==1 && found==o) found=j;
            else if (target[j]!=0) return GF_INVALID_ARGUMENT;
        }
        if (found==o) return GF_INVALID_ARGUMENT;
        labels[i]=found;
    }
    status=gf_stratified_split(labels,n,o,ratio,cfg->seed,flags,n,order,n,group,2*o);
    if (status!=GF_OK) return status;
    for (i=0;i<n;++i) if (!flags[i]) ++ntrain;
    if (!ntrain || ntrain==n) return GF_INVALID_ARGUMENT;
    x=scratch; y=x+n*d; fit=y+n*o; val_pos=ntrain;
    for (i=0;i<n;++i) {
        size_t dest=flags[i] ? val_pos++ : train_pos++; const double *row=m->storage+i*(d+o);
        memcpy(x+dest*d,row,d*sizeof(double)); memcpy(y+dest*o,row+d,o*sizeof(double));
    }
    return gf_dense_fit(net,x,y,ntrain,x+ntrain*d,y+ntrain*o,n-ntrain,cfg,opt,report,
                        fit,ns-(size_t)(fit-scratch),indices,ni);
}
