/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/gbdt.h"
#include "gofast/random.h"
#include <math.h>
#include <string.h>

static double sigmoid(double x) {
    if (x>=0) return 1/(1+exp(-x));
    { double e=exp(x); return e/(1+e); }
}
static void leaf(gf_tree_node *node,double value) {
    memset(node,0,sizeof(*node)); node->feature=GF_TREE_LEAF; node->value=value;
}
gf_status gf_gbdt_train_workspace(size_t rows,size_t bins,size_t depth,size_t classes,
                                   size_t *doubles,size_t *indices,size_t *frames) {
    size_t outputs=classes>2?classes:1,matrix,extra;
    if (!rows || !doubles || !indices || !frames) return GF_INVALID_ARGUMENT;
    if (!bins) bins=256;
    if (!depth) depth=6;
    if (bins<2 || bins>256 || depth>30 || classes==1 || classes>UINT32_MAX) return GF_INVALID_ARGUMENT;
    if (rows>SIZE_MAX/outputs || rows>(SIZE_MAX-2*bins)/2 || rows>SIZE_MAX-bins) return GF_OVERFLOW;
    matrix=rows*outputs; extra=2*rows+2*bins;
    if (matrix>SIZE_MAX-extra || (classes>2 && matrix>SIZE_MAX-extra-matrix)) return GF_OVERFLOW;
    *doubles=matrix+extra+(classes>2?matrix:0); *indices=rows+bins; *frames=depth+1;
    if (*doubles>SIZE_MAX/sizeof(double) || *indices>SIZE_MAX/sizeof(size_t) ||
        *frames>SIZE_MAX/sizeof(gf_gbdt_train_frame)) return GF_OVERFLOW;
    return GF_OK;
}
gf_status gf_gbdt_train_workspace_ex(size_t rows,size_t features,size_t bins,size_t depth,size_t classes,
                                      size_t *doubles,size_t *indices,size_t *frames) {
    gf_status status;
    if (!features) return GF_INVALID_ARGUMENT;
    status=gf_gbdt_train_workspace(rows,bins,depth,classes,doubles,indices,frames); if (status!=GF_OK) return status;
    if (features>SIZE_MAX-*indices || *indices+features>SIZE_MAX/sizeof(size_t)) return GF_OVERFLOW;
    *indices+=features; return GF_OK;
}
gf_status gf_gbdt_train_workspace_categorical(size_t rows,size_t features,size_t depth,size_t classes,
                                               size_t *doubles,size_t *indices,size_t *frames) {
    return gf_gbdt_train_workspace_ex(rows,features,256,depth,classes,doubles,indices,frames);
}
static void sift(size_t *values,size_t root,size_t n) {
    for (;;) {
        size_t child,tmp;
        if (root>=n/2) return;
        child=2*root+1;
        if (child+1<n && values[child+1]>values[child]) ++child;
        if (values[child]<=values[root]) return;
        tmp=values[root]; values[root]=values[child]; values[child]=tmp; root=child;
    }
}
/* The first chosen entries of a random permutation, in increasing order. */
static void sample(size_t *values,size_t population,size_t chosen,gf_random *rng) {
    size_t i;
    gf_random_permutation(rng,values,population);
    for (i=chosen/2;i>0;--i) sift(values,i-1,chosen);
    for (i=chosen;i>1;--i) { size_t tmp=values[0]; values[0]=values[i-1]; values[i-1]=tmp; sift(values,0,i-1); }
}
static double residual(const double *targets,const double *scores,size_t row) {
    return targets[row]-(scores?scores[row]:0);
}
static int residual_later(const double *targets,const double *scores,size_t a,size_t b) {
    double x=residual(targets,scores,a),y=residual(targets,scores,b);
    return x>y || (x==y && a>b);
}
static void residual_sift(size_t *order,size_t root,size_t n,const double *targets,const double *scores) {
    for (;;) {
        size_t child,tmp;
        if (root>=n/2) return;
        child=2*root+1;
        if (child+1<n && residual_later(targets,scores,order[child+1],order[child])) ++child;
        if (!residual_later(targets,scores,order[child],order[root])) return;
        tmp=order[root]; order[root]=order[child]; order[child]=tmp; root=child;
    }
}
static gf_status quantile(size_t *order,size_t count,const double *targets,const double *scores,
                          const double *weights,double alpha,double *out) {
    size_t i; double total=0,cumulative=0;
    if (!count) return GF_INVALID_ARGUMENT;
    for (i=0;i<count;++i) {
        double w=weights?weights[order[i]]:1;
        if (!isfinite(residual(targets,scores,order[i]))) return GF_OVERFLOW;
        total+=w==0?1:w;
    }
    if (!isfinite(total)) return GF_OVERFLOW;
    for (i=count/2;i>0;--i) residual_sift(order,i-1,count,targets,scores);
    for (i=count;i>1;--i) {
        size_t tmp=order[0]; order[0]=order[i-1]; order[i-1]=tmp;
        residual_sift(order,0,i-1,targets,scores);
    }
    for (i=0;i<count;++i) {
        double w=weights?weights[order[i]]:1; cumulative+=w==0?1:w;
        if (cumulative>=alpha*total) break;
    }
    if (i==count) --i;
    *out=residual(targets,scores,order[i]); return GF_OK;
}
static double split_score(double g,double h,double l2) { return g*g/(h+l2); }
static double clip(double value,double low,double high) { return fmax(low,fmin(high,value)); }
static double clipped_score(double g,double h,double l2,double value) {
    return -(2*g*value+(h+l2)*value*value);
}
static double boundary(double low,double high,double fraction) {
    double span=high-low;
    return isfinite(span)?low+span*fraction:low*(1-fraction)+high*fraction;
}
static double tree_value(const gf_tree_node *nodes,const int32_t *categories,const double *x) {
    size_t index=0;
    for (;;) {
        const gf_tree_node *n=&nodes[index]; double value; int goes_left;
        if (n->feature==GF_TREE_LEAF) return n->value;
        value=x[n->feature];
        if (isnan(value)) goes_left=n->missing_left;
        else if (n->categorical) {
            size_t lo=n->category_offset,hi=lo+n->category_count;
            while (lo<hi) { size_t mid=lo+(hi-lo)/2; if ((double)categories[mid]<value) lo=mid+1; else hi=mid; }
            goes_left=lo<n->category_offset+n->category_count && (double)categories[lo]==value;
        } else goes_left=value<=n->threshold;
        index=goes_left?n->left:n->right;
    }
}
static gf_status validation_loss(const gf_gbdt_validation *v,size_t outputs,size_t classes,
                                  gf_gbdt_loss mode,double alpha,double *result) {
    size_t i,c; double total=0,sum=0;
    for (i=0;i<v->rows;++i) {
        double weight=v->weights?v->weights[i]:1,loss;
        if (weight==0) weight=1;
        if (!classes) {
            double delta=v->targets[i]-v->scores[i];
            if (mode==GF_GBDT_QUANTILE) loss=delta>0?alpha*delta:(alpha-1)*delta;
            else loss=delta*delta;
        } else if (classes==2) {
            double probability=sigmoid(v->scores[i]);
            loss=-log(fmax(v->targets[i]==1?probability:1-probability,1e-15));
        } else {
            double max=v->scores[i*outputs],denominator=0,probability;
            for (c=1;c<outputs;++c) if (v->scores[i*outputs+c]>max) max=v->scores[i*outputs+c];
            for (c=0;c<outputs;++c) denominator+=exp(v->scores[i*outputs+c]-max);
            probability=exp(v->scores[i*outputs+(size_t)v->targets[i]]-max)/denominator;
            loss=-log(fmax(probability,1e-15));
        }
        sum+=weight*loss; total+=weight;
        if (!isfinite(sum) || !isfinite(total)) return GF_OVERFLOW;
    }
    *result=sum/total; return isfinite(*result)?GF_OK:GF_OVERFLOW;
}
static size_t bin_for(double value,double low,double high,size_t bins) {
    double span=high-low,unit;
    if (isfinite(span)) unit=(value-low)/span;
    else unit=(value*.5-low*.5)/(high*.5-low*.5);
    if (unit<=0) return 0;
    if (unit>=1) return bins-1;
    return (size_t)ceil(unit*(double)bins)-1;
}
static int feature_has_missing(const gf_gbdt_bin_map *map,const double *data,size_t rows,size_t features,size_t feature) {
    size_t i;
    if (map && map->has_missing) return map->has_missing[feature]!=0;
    for (i=0;i<rows;++i) if (isnan(data[i*features+feature])) return 1;
    return 0;
}
static size_t quantile_bin(double value,const double *edges,size_t count) {
    size_t lo=0,hi=count;
    while (lo<hi) { size_t mid=lo+(hi-lo)/2; if (edges[mid]<value) lo=mid+1; else hi=mid; }
    return lo;
}
/* ---- work shared out among threads ---- */
#define MAX_TASKS 64
#define WORTHWHILE 40000 /* steps of about a nanosecond that pay for waking a thread */
typedef struct { const gf_parallel *parallel; size_t tasks, count; } share;
static share shared_out(const gf_parallel *p,size_t count,size_t steps_each) {
    share s; size_t workers=gf_parallel_workers(p),most; s.parallel=p; s.count=count; s.tasks=1;
    if (workers<2 || !count) return s;
    most=steps_each>=WORTHWHILE?count:(size_t)((double)count*(double)steps_each/WORTHWHILE);
    s.tasks=most<2*workers?most:2*workers; if (s.tasks>MAX_TASKS) s.tasks=MAX_TASKS;
    if (s.tasks>count) s.tasks=count;
    if (!s.tasks) s.tasks=1;
    return s;
}
static size_t part(const share *s,size_t task) { return s->count/s->tasks*task+(task<s->count%s->tasks?task:s->count%s->tasks); }
#define BUCKETS ((size_t)256*3) /* gradient, hessian and count per bin; 255 is missing */
#define SCAN ((size_t)256*4) /* sums and gains of one feature */
gf_status gf_gbdt_histogram_workspace(size_t rows,size_t d,size_t depth,size_t *doubles) {
    if (!rows || !d || !doubles) return GF_INVALID_ARGUMENT;
    if (!depth) depth=6;
    if (depth>30) return GF_INVALID_ARGUMENT;
    if (d>SIZE_MAX/sizeof(double)/2/BUCKETS/(depth+2) || rows>SIZE_MAX/sizeof(double)/4-SCAN) return GF_OVERFLOW;
    *doubles=d*BUCKETS*(depth+2)+rows+SCAN; return GF_OK;
}
typedef struct { share s; double *hist; const uint8_t *binned; size_t rows; const size_t *selected,*order; size_t n; const float *near; } histogram_job;
static void histogram_task(void *context,size_t task,size_t worker) {
    const histogram_job *w=(const histogram_job *)context; size_t i,j,n=w->n,end=part(&w->s,task+1); (void)worker;
    for (j=part(&w->s,task);j<end;++j) {
        size_t feature=w->selected?w->selected[j]:j; const uint8_t *column=w->binned+feature*w->rows; double *h=w->hist+feature*BUCKETS;
        memset(h,0,BUCKETS*sizeof(*h));
        for (i=0;i<n;++i) { double *b=h+3*(size_t)column[w->order[i]]; b[0]+=w->near[2*i]; b[1]+=w->near[2*i+1]; b[2]+=1; }
    }
}
/* Gradients in the order of the rows, so that features read them in line. */
typedef struct { share s; float *near; const size_t *order; const double *grad,*hess; } near_job;
static void near_task(void *context,size_t task,size_t worker) { const near_job *w=(const near_job *)context; size_t i,end=part(&w->s,task+1); (void)worker; for (i=part(&w->s,task);i<end;++i) { w->near[2*i]=(float)w->grad[w->order[i]]; w->near[2*i+1]=(float)w->hess[w->order[i]]; } }
static void build_histogram(const gf_parallel *parallel,double *hist,const uint8_t *binned,size_t rows,const size_t *selected,size_t count,
                            const size_t *order,size_t n,const double *grad,const double *hess,float *near) {
    histogram_job w; /* gradients are rounded to float already */
    { near_job c; c.s=shared_out(parallel,n,2); c.near=near; c.order=order; c.grad=grad; c.hess=hess; gf_parallel_run(parallel,c.s.tasks,near_task,&c); }
    w.s=shared_out(parallel,count,n); w.hist=hist; w.binned=binned; w.rows=rows; w.selected=selected; w.order=order; w.n=n; w.near=near;
    gf_parallel_run(parallel,w.s.tasks,histogram_task,&w);
}
/* The best split of numeric features without constraints, from histograms. */
typedef struct { double gain; size_t feature,bin; int found,missing,overflow; } split;
typedef struct {
    share s; const double *hist; const gf_gbdt_bin_map *map; const unsigned char *categorical; const size_t *selected;
    double g,h,l2,parent,min_gain,min_hessian; size_t n,min_leaf; double *room; split *best;
} scan_job;
static void scan_feature(const scan_job *w,size_t feature,double *room,split *best) {
    const double *t=w->hist+feature*BUCKETS; size_t b,side,last=w->map->counts[feature]; /* splits are after bins 0 to last-1 */
    int gaps=w->map->has_missing[feature] && t[767]>0; double *left_g=room,*left_h=room+256,lg=0,lh=0;
    for (b=0;b<last;++b) { lg+=t[3*b]; lh+=t[3*b+1]; left_g[b]=lg; left_h[b]=lh; }
    for (side=0;side<=(size_t)gaps;++side) { /* plain loops, which compilers turn into vector instructions */
        double mg=side?t[765]:0,mh=side?t[766]:0,g=w->g,h=w->h,l2=w->l2,parent=w->parent,*gains=room+512+side*256;
        if (side) for (b=0;b<last;++b) { double gl=left_g[b]+mg,hl=left_h[b]+mh,gr=g-gl,hr=h-hl; gains[b]=gl*gl/(hl+l2)+gr*gr/(hr+l2)-parent; }
        else for (b=0;b<last;++b) { double gl=left_g[b],hl=left_h[b],gr=g-gl,hr=h-hl; gains[b]=gl*gl/(hl+l2)+gr*gr/(hr+l2)-parent; }
    }
    for (b=0;b<last;++b) for (side=0;side<=(size_t)gaps;++side) {
        double gain=room[512+side*256+b],limit=best->gain>w->min_gain?best->gain:w->min_gain,hl; size_t left=0,nl,k;
        if (gain<=limit) continue; /* but not for numbers that overflow */
        for (k=0;k<=b;++k) left+=(size_t)t[3*k+2];
        nl=left+(side?(size_t)t[767]:0); hl=left_h[b]+(side?t[766]:0);
        if (nl<w->min_leaf || w->n-nl<w->min_leaf || hl<w->min_hessian || w->h-hl<w->min_hessian) continue;
        if (!isfinite(gain)) { best->overflow=1; return; }
        best->found=1; best->gain=gain; best->feature=feature; best->bin=b; best->missing=gaps?(int)side:left>=w->n-left && w->map->has_missing[feature];
    }
}
static void scan_range(const scan_job *w,size_t task,double *room) {
    size_t j,end=part(&w->s,task+1); split *best=&w->best[task]; memset(best,0,sizeof *best);
    for (j=part(&w->s,task);j<end && !best->overflow;++j) { size_t feature=w->selected?w->selected[j]:j; if (!w->categorical || !w->categorical[feature]) scan_feature(w,feature,room,best); }
}
static void scan_task(void *context,size_t task,size_t worker) { const scan_job *w=(const scan_job *)context; (void)worker; if (w->s.tasks==1) scan_range(w,task,w->room); else { double room[SCAN]; scan_range(w,task,room); } }
/* Turns a parent into its other child; empty bins become exact zeros. */
static void subtract_histogram(double *parent,const double *child,const size_t *selected,size_t count) {
    size_t i,j;
    for (j=0;j<count;++j) {
        size_t at=(selected?selected[j]:j)*BUCKETS;
        for (i=at;i<at+BUCKETS;i+=3) {
            parent[i+2]-=child[i+2];
            if (parent[i+2]>0) { parent[i]-=child[i]; parent[i+1]-=child[i+1]; } else parent[i]=parent[i+1]=0;
        }
    }
}
typedef struct { share s; const gf_tree_node *nodes; const int32_t *categories; const double *data; double *scores; size_t d,outputs; unsigned char failed[MAX_TASKS]; } score_job;
static void score_task(void *context,size_t task,size_t worker) {
    score_job *w=(score_job *)context; size_t i,end=part(&w->s,task+1); (void)worker; w->failed[task]=0;
    for (i=part(&w->s,task);i<end;++i) { double *to=&w->scores[i*w->outputs]; *to+=tree_value(w->nodes,w->categories,w->data+i*w->d); if (!isfinite(*to)) { w->failed[task]=1; return; } }
}
typedef struct { share s; const double *weights,*targets,*probs,*scores; double *grad,*hess,alpha; size_t classes,outputs,c; int quantile; unsigned char failed[MAX_TASKS]; } gradient_job;
static void gradient_task(void *context,size_t task,size_t worker) {
    gradient_job *t=(gradient_job *)context; size_t i,end=part(&t->s,task+1); (void)worker; t->failed[task]=0;
    for (i=part(&t->s,task);i<end;++i) {
        double w=t->weights?t->weights[i]:1,grad,hess; if (w==0) w=1;
        if (t->classes>2) { double p=t->probs[i*t->outputs+t->c]; grad=w*(p-(t->targets[i]==(double)t->c?1:0)); hess=w*fmax(p*(1-p),1e-16); }
        else if (t->classes==2) { double p=sigmoid(t->scores[i]); grad=w*(p-t->targets[i]); hess=w*fmax(p*(1-p),1e-16); }
        else if (t->quantile) { grad=w*(t->targets[i]>t->scores[i]?-t->alpha:1-t->alpha); hess=w; }
        else { grad=w*(t->scores[i]-t->targets[i]); hess=w; }
        /* Single precision keeps the choice between nearly equal splits the same. */
        t->grad[i]=(float)grad; t->hess[i]=(float)hess; if (!isfinite(t->grad[i]) || !isfinite(t->hess[i])) { t->failed[task]=1; return; }
    }
}
/* Adds a tree to one output of the scores of all rows. */
static gf_status add_tree(const gf_parallel *parallel,const gf_tree *tree,const double *data,size_t rows,size_t d,double *scores,size_t outputs) {
    score_job w; size_t i; w.s=shared_out(parallel,rows,20); w.nodes=tree->nodes; w.categories=tree->categories; w.data=data; w.scores=scores; w.d=d; w.outputs=outputs;
    gf_parallel_run(parallel,w.s.tasks,score_task,&w); for (i=0;i<w.s.tasks;++i) if (w.failed[i]) return GF_OVERFLOW;
    return GF_OK;
}
gf_status gf_gbdt_train(gf_gbdt *model,const double *data,const double *targets,
                         const double *weights,size_t rows,size_t d,size_t classes,
                         const gf_gbdt_train_config *config,double *base,gf_tree *trees,size_t tree_capacity,
                         gf_tree_node *nodes,size_t node_capacity,double *scratch,size_t scratch_count,
                         size_t *indices,size_t index_count,gf_gbdt_train_frame *frames,size_t frame_count) {
    size_t bins,hist_bins,depth,min_leaf,rounds,need,ineed,fneed,i,j,iteration,c,outputs,matrix,used=0,category_used=0;
    size_t best_round=0,patience=0;
    size_t *order,*counts,*feature_order,slots[32],slot_count=0; double *hist=NULL; float *near=NULL; double *room=NULL; gradient_job gradients; const gf_parallel *parallel=config?config->parallel:NULL;
    double rate,l2,min_hessian,min_gain,subsample,column_sample,alpha,total=0,target_sum=0,*scores,*probs,*grad,*hess,*hg,*hh;
    double best_loss=INFINITY; gf_random rng; const gf_gbdt_validation *validation;
    gf_status status;
    if (!model || !data || !targets || !d || classes==1 || !config || !base ||
        !trees || !nodes || !scratch || !indices || !frames) return GF_INVALID_ARGUMENT;
    bins=config->bins?config->bins:256; depth=config->max_depth?config->max_depth:6;
    min_leaf=config->min_leaf?config->min_leaf:20; rounds=config->rounds?config->rounds:200;
    rate=config->learning_rate?config->learning_rate:.1; l2=config->l2?config->l2:1;
    min_hessian=config->min_hessian?config->min_hessian:1e-3; min_gain=config->min_gain;
    subsample=config->subsample?config->subsample:1; column_sample=config->column_sample?config->column_sample:1;
    alpha=config->loss==GF_GBDT_QUANTILE?(config->quantile_alpha?config->quantile_alpha:.5):0;
    if (bins<2 || bins>256 || !isfinite(rate) || rate<=0 || rate>1 || !isfinite(l2) || l2<0 ||
        !isfinite(min_hessian) || min_hessian<0 || !isfinite(min_gain) || min_gain<0 || d>UINT32_MAX ||
        !isfinite(subsample) || subsample<=0 || subsample>1 ||
        !isfinite(column_sample) || column_sample<=0 || column_sample>1 ||
        (config->loss!=GF_GBDT_SQUARED_ERROR && config->loss!=GF_GBDT_QUANTILE) ||
        (config->loss==GF_GBDT_SQUARED_ERROR && config->quantile_alpha!=0) ||
        (config->loss==GF_GBDT_QUANTILE && (classes || !isfinite(alpha) || alpha<=0 || alpha>=1)))
        return GF_INVALID_ARGUMENT;
    hist_bins=config->categorical?256:bins;
    status=gf_gbdt_train_workspace(rows,hist_bins,depth,classes,&need,&ineed,&fneed); if (status!=GF_OK) return status;
    if (column_sample<1) {
        if (d>SIZE_MAX-ineed || ineed+d>SIZE_MAX/sizeof(size_t)) return GF_OVERFLOW;
        ineed+=d;
    }
    outputs=classes>2?classes:1; matrix=rows*outputs;
    validation=config->validation;
    if (config->monotone) {
        if (outputs!=1 || config->monotone_count!=d) return GF_INVALID_ARGUMENT;
        for (i=0;i<d;++i) if (config->monotone[i]<-1 || config->monotone[i]>1) return GF_INVALID_ARGUMENT;
    } else if (config->monotone_count) return GF_INVALID_ARGUMENT;
    if (config->categorical) {
        if (config->categorical_count!=d || (config->category_capacity && !config->category_storage)) return GF_INVALID_ARGUMENT;
        if (config->category_capacity>SIZE_MAX/sizeof(int32_t)) return GF_OVERFLOW;
        for (i=0;i<d;++i) if (config->categorical[i]>1 ||
            (config->categorical[i] && config->monotone && config->monotone[i])) return GF_INVALID_ARGUMENT;
    } else if (config->categorical_count || config->category_capacity || config->category_storage) return GF_INVALID_ARGUMENT;
    if (config->bin_map) {
        const gf_gbdt_bin_map *map=config->bin_map;
        if (!map->edges || !map->counts || map->features!=d || map->edge_stride!=bins-1 ||
            (map->binned && map->binned_rows!=rows) || (!map->binned && (map->binned_rows || map->binned_count)))
            return GF_INVALID_ARGUMENT;
        if (map->binned && (rows>SIZE_MAX/d || map->binned_count!=rows*d)) return GF_DIMENSION_MISMATCH;
        if (d>SIZE_MAX/map->edge_stride || d*map->edge_stride>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
        for (i=0;i<d;++i) {
            size_t k,n=map->counts[i]; const double *e=map->edges+i*map->edge_stride;
            if (n>map->edge_stride || (map->has_missing && map->has_missing[i]>1) ||
                (config->categorical && config->categorical[i] && n)) return GF_INVALID_ARGUMENT;
            for (k=0;k<n;++k) if (!isfinite(e[k]) || (k && e[k]<e[k-1])) return GF_INVALID_ARGUMENT;
        }
    }
    if (config->histograms) {
        size_t wanted; status=gf_gbdt_histogram_workspace(rows,d,depth,&wanted); if (status!=GF_OK) return status;
        if (!config->bin_map || !config->bin_map->binned || !config->bin_map->has_missing) return GF_INVALID_ARGUMENT;
        if (config->histogram_count<wanted) return GF_BUFFER_TOO_SMALL;
        hist=config->histograms; near=(float *)(void *)(hist+wanted-rows-SCAN); room=hist+wanted-SCAN;
    }
    if (rows>SIZE_MAX/d || rows*d>SIZE_MAX/sizeof(double) || node_capacity>SIZE_MAX/sizeof(*nodes) ||
        tree_capacity>SIZE_MAX/sizeof(*trees)) return GF_OVERFLOW;
    if (rounds>SIZE_MAX/outputs) return GF_OVERFLOW;
    if (scratch_count<need || index_count<ineed || frame_count<fneed || tree_capacity<rounds*outputs) return GF_BUFFER_TOO_SMALL;
    if (validation) {
        if (!validation->data || !validation->targets || !validation->scores || !validation->rows) return GF_INVALID_ARGUMENT;
        if (validation->rows>SIZE_MAX/d || validation->rows*d>SIZE_MAX/sizeof(double) ||
            validation->rows>SIZE_MAX/outputs || validation->rows*outputs>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
        if (validation->score_capacity<validation->rows*outputs) return GF_BUFFER_TOO_SMALL;
        patience=validation->patience?validation->patience:20;
        for (i=0;i<validation->rows*d;++i) {
            double x=validation->data[i];
            if (isinf(x) || (config->categorical && config->categorical[i%d] && !isnan(x) &&
                (x<0 || x>254 || trunc(x)!=x))) return GF_INVALID_ARGUMENT;
        }
        for (i=0;i<validation->rows;++i) {
            double target=validation->targets[i],weight=validation->weights?validation->weights[i]:1;
            if (!isfinite(weight) || weight<0 || !isfinite(target) ||
                (classes && (target<0 || target>=(double)classes || trunc(target)!=target))) return GF_INVALID_ARGUMENT;
        }
    }
    scores=scratch; probs=classes>2?scores+matrix:NULL;
    grad=scores+matrix+(classes>2?matrix:0); hess=grad+rows; hg=hess+rows; hh=hg+hist_bins;
    order=indices; counts=indices+rows; feature_order=column_sample<1?counts+hist_bins:NULL;
    gf_random_seed(&rng,config->seed,config->seed^0x9bd7);
    memset(&gradients,0,sizeof gradients); gradients.s=shared_out(parallel,rows,classes==2?8:3); gradients.weights=weights; gradients.targets=targets; gradients.probs=probs; gradients.scores=scores; gradients.grad=grad; gradients.hess=hess; gradients.alpha=alpha; gradients.classes=classes; gradients.outputs=outputs; gradients.quantile=config->loss==GF_GBDT_QUANTILE;
    for (i=0;i<rows*d;++i) {
        double x=data[i];
        if (isinf(x)) return GF_INVALID_ARGUMENT;
        if (config->categorical && config->categorical[i%d] && !isnan(x) &&
            (x<0 || x>254 || trunc(x)!=x)) return GF_INVALID_ARGUMENT;
    }
    if (config->bin_map && config->bin_map->binned) {
        const gf_gbdt_bin_map *map=config->bin_map;
        for (i=0;i<d;++i) {
            size_t row,n=map->counts[i]; const double *edges=map->edges+i*map->edge_stride; int missing=0;
            for (row=0;row<rows;++row) {
                double x=data[row*d+i]; uint8_t code=map->binned[i*rows+row];
                if (isnan(x)) { if (code!=255) return GF_INVALID_ARGUMENT; missing=1; }
                else if (config->categorical && config->categorical[i]) {
                    if (code!=(uint8_t)x) return GF_INVALID_ARGUMENT;
                } else if (code>n || (code && !(edges[code-1]<x)) || (code<n && edges[code]<x)) return GF_INVALID_ARGUMENT;
            }
            if ((missing && !(config->categorical && config->categorical[i]) && n>254) ||
                (map->has_missing && map->has_missing[i]!=(unsigned char)missing)) return GF_INVALID_ARGUMENT;
        }
    }
    for (i=0;i<rows;++i) {
        double w=weights?weights[i]:1;
        if (!isfinite(w) || w<0 || !isfinite(targets[i]) ||
            (classes && (targets[i]<0 || targets[i]>=(double)classes || trunc(targets[i])!=targets[i])))
            return GF_INVALID_ARGUMENT;
        if (w==0) w=1;
        total+=w; target_sum+=w*targets[i];
    }
    if (!isfinite(total) || !isfinite(target_sum)) return GF_OVERFLOW;
    if (classes>2) {
        for (c=0;c<classes;++c) base[c]=0;
        for (i=0;i<rows;++i) { double w=weights?weights[i]:1; if (w==0) w=1; base[(size_t)targets[i]]+=w; }
        for (c=0;c<classes;++c) base[c]=log(fmin(fmax(base[c]/total,1e-6),1-1e-6));
    } else {
        base[0]=target_sum/total;
        if (classes==2) { double p=fmin(fmax(base[0],1e-6),1-1e-6); base[0]=log(p/(1-p)); }
        else if (config->loss==GF_GBDT_QUANTILE) {
            for (i=0;i<rows;++i) order[i]=i;
            status=quantile(order,rows,targets,NULL,weights,alpha,base); if (status!=GF_OK) return status;
        }
    }
    for (i=0;i<rows;++i) for (c=0;c<outputs;++c) scores[i*outputs+c]=base[c];
    if (validation) for (i=0;i<validation->rows;++i) for (c=0;c<outputs;++c)
        validation->scores[i*outputs+c]=base[c];
    for (iteration=0;iteration<rounds;++iteration) {
        size_t selected_rows=(size_t)round(subsample*(double)rows);
        size_t selected_features=(size_t)round(column_sample*(double)d);
        gf_random row_stream=rng;
        if (!selected_rows) selected_rows=1;
        if (selected_rows>rows) selected_rows=rows;
        if (!selected_features) selected_features=1;
        if (selected_features>d) selected_features=d;
        /* Every output's tree of a round uses the same rows: draw them here to
         * advance the stream, and again from its saved state per tree. */
        if (selected_rows<rows) sample(order,rows,selected_rows,&rng);
        if (feature_order) sample(feature_order,d,selected_features,&rng);
        if (classes>2) for (i=0;i<rows;++i) {
            double max=scores[i*outputs],sum=0;
            for (c=1;c<outputs;++c) if (scores[i*outputs+c]>max) max=scores[i*outputs+c];
            for (c=0;c<outputs;++c) { probs[i*outputs+c]=exp(scores[i*outputs+c]-max); sum+=probs[i*outputs+c]; }
            for (c=0;c<outputs;++c) probs[i*outputs+c]/=sum;
        }
        for (c=0;c<outputs;++c) {
        size_t tree_start=used,category_start=category_used,local_count=1,stack_size=1;
        if (used==node_capacity) return GF_BUFFER_TOO_SMALL;
        leaf(nodes+used++,0);
        gradients.c=c; gf_parallel_run(parallel,gradients.s.tasks,gradient_task,&gradients);
        for (i=0;i<gradients.s.tasks;++i) if (gradients.failed[i]) return GF_OVERFLOW;
        for (i=0;i<rows;++i) {
            order[i]=i;
        }
        if (selected_rows<rows) { gf_random stream=row_stream; sample(order,rows,selected_rows,&stream); }
        frames[0].node=0; frames[0].begin=0; frames[0].end=selected_rows; frames[0].depth=0;
        frames[0].lower_bound=-INFINITY; frames[0].upper_bound=INFINITY; frames[0].histogram=SIZE_MAX;
        if (hist) for (slot_count=0;slot_count<depth+2;++slot_count) slots[slot_count]=slot_count;
        while (stack_size) {
            gf_gbdt_train_frame frame=frames[--stack_size]; size_t n=frame.end-frame.begin;
            size_t best_feature=0; double g=0,h=0,cover=0,best_gain=0,best_threshold=0,best_left=0,best_right=0;
            uint64_t best_mask[4]={0,0,0,0}; int best_missing=0,best_categorical=0,found=0;
            double *own=NULL; size_t slot=SIZE_MAX,best_bin=0;
            if (!weights && classes==0) { for (i=frame.begin;i<frame.end;++i) g+=grad[order[i]]; h=cover=(double)n; } /* every row counts one */
            else if (!weights) { for (i=frame.begin;i<frame.end;++i) { g+=grad[order[i]]; h+=hess[order[i]]; } cover=(double)n; }
            else for (i=frame.begin;i<frame.end;++i) { double w=weights[order[i]]; g+=grad[order[i]]; h+=hess[order[i]]; cover+=w==0?1:w; }
            if (!isfinite(g) || !isfinite(h) || !isfinite(cover) || !isfinite(g/(h+l2)*rate)) return GF_OVERFLOW;
            leaf(nodes+tree_start+frame.node,clip(-g/(h+l2),frame.lower_bound,frame.upper_bound)*rate);
            nodes[tree_start+frame.node].cover=cover;
#define LEAF_DONE() do { if (selected_rows==rows) { double v_=nodes[tree_start+frame.node].value; for (i=frame.begin;i<frame.end;++i) { double *t_=&scores[order[i]*outputs+c]; *t_+=v_; if (!isfinite(*t_)) return GF_OVERFLOW; } } } while (0)
            if (frame.depth>=depth || min_leaf>n/2) {
                if (config->loss==GF_GBDT_QUANTILE) {
                    double value; status=quantile(order+frame.begin,n,targets,scores,weights,alpha,&value);
                    if (status!=GF_OK) return status;
                    nodes[tree_start+frame.node].value=clip(value,frame.lower_bound,frame.upper_bound)*rate;
                }
                LEAF_DONE(); continue;
            }
            if (hist) {
                slot=frame.histogram;
                if (slot==SIZE_MAX) {
                    slot=slots[--slot_count];
                    build_histogram(parallel,hist+slot*d*BUCKETS,config->bin_map->binned,rows,feature_order,selected_features,order+frame.begin,n,grad,hess,near);
                }
                own=hist+slot*d*BUCKETS;
            }
            if (own && !config->monotone) { /* numeric features, fast */
                split bests[MAX_TASKS]; scan_job w; double parent=split_score(g,h,l2); if (!isfinite(parent)) return GF_OVERFLOW;
                w.s=shared_out(parallel,selected_features,400); w.hist=own; w.map=config->bin_map; w.categorical=config->categorical; w.selected=feature_order; w.g=g; w.h=h; w.l2=l2; w.parent=parent; w.min_gain=min_gain; w.min_hessian=min_hessian; w.n=n; w.min_leaf=min_leaf; w.room=room; w.best=bests;
                gf_parallel_run(parallel,w.s.tasks,scan_task,&w);
                for (i=0;i<w.s.tasks;++i) { const split *b=&bests[i]; if (b->overflow) return GF_OVERFLOW; if (b->found && (b->gain>best_gain || (b->gain==best_gain && b->feature<best_feature))) { found=1; best_gain=b->gain; best_feature=b->feature; best_bin=b->bin; best_missing=b->missing; best_threshold=config->bin_map->edges[b->feature*config->bin_map->edge_stride+b->bin]; } }
            }
            for (j=0;j<selected_features;++j) {
                size_t feature=feature_order?feature_order[j]:j;
                if (own && !config->monotone && !(config->categorical && config->categorical[feature])) continue;
                if (config->categorical && config->categorical[feature]) {
                    uint16_t categories[255]; size_t k=0,missing=0,b,index,direction;
                    double mg=0,mh=0,parent,penalty=config->monotone?l2:l2+10;
                    memset(hg,0,255*sizeof(*hg)); memset(hh,0,255*sizeof(*hh)); memset(counts,0,255*sizeof(*counts));
                    if (own) {
                        const double *t=own+feature*BUCKETS;
                        for (b=0;b<255;++b) { hg[b]=t[3*b]; hh[b]=t[3*b+1]; counts[b]=(size_t)t[3*b+2]; }
                        mg=t[765]; mh=t[766]; missing=(size_t)t[767];
                    } else for (i=frame.begin;i<frame.end;++i) {
                        size_t row=order[i]; double x=data[row*d+feature];
                        if (isnan(x)) { ++missing; mg+=grad[row]; mh+=hess[row]; }
                        else { size_t code=(size_t)x; hg[code]+=grad[row]; hh[code]+=hess[row]; ++counts[code]; }
                    }
                    for (b=0;b<255;++b) if (counts[b]>=10) categories[k++]=(uint16_t)b;
                    if (k<2) continue;
                    if (k>4) for (index=1;index<k;++index) {
                        uint16_t code=categories[index]; double ratio=hg[code]/(hh[code]+10); size_t at=index;
                        while (at && hg[categories[at-1]]/(hh[categories[at-1]]+10)>ratio) {
                            categories[at]=categories[at-1]; --at;
                        }
                        categories[at]=code;
                    }
                    parent=config->monotone?clipped_score(g,h,l2,clip(-g/(h+l2),frame.lower_bound,frame.upper_bound)):
                        split_score(g,h,penalty);
                    if (!isfinite(parent)) return GF_OVERFLOW;
                    for (direction=0;direction<(k<=4?1u:2u);++direction) {
                        size_t left_count=0,limit=k<=4?k:(k-1<32?k-1:32);
                        double lg=0,lh=0; uint64_t mask[4]={0,0,0,0};
                        for (index=0;index<limit;++index) {
                            size_t code=categories[direction?k-1-index:index]; int side;
                            if (k<=4) { lg=0; lh=0; left_count=0; memset(mask,0,sizeof mask); }
                            lg+=hg[code]; lh+=hh[code]; left_count+=counts[code];
                            mask[code/64]|=UINT64_C(1)<<(code%64);
                            for (side=0;side<=(missing?1:0);++side) {
                                size_t nl=left_count+(side?missing:0);
                                double gl=lg+(side?mg:0),hl=lh+(side?mh:0),hr=h-hl,gain,wl,wr;
                                if (nl<min_leaf || n-nl<min_leaf || hl<min_hessian || hr<min_hessian) continue;
                                wl=clip(-gl/(hl+l2),frame.lower_bound,frame.upper_bound);
                                wr=clip(-(g-gl)/(hr+l2),frame.lower_bound,frame.upper_bound);
                                gain=config->monotone?clipped_score(gl,hl,l2,wl)+clipped_score(g-gl,hr,l2,wr)-parent:
                                    split_score(gl,hl,penalty)+split_score(g-gl,hr,penalty)-parent;
                                if (!isfinite(gain)) return GF_OVERFLOW;
                                /* on a tie the feature that comes first, as if all had been tried in order */
                                if ((gain>best_gain || (gain==best_gain && found && !best_categorical && feature<best_feature)) && gain>min_gain) {
                                    found=1; best_gain=gain; best_feature=feature; best_threshold=0;
                                    best_missing=missing?side:(left_count>=n-left_count &&
                                        feature_has_missing(config->bin_map,data,rows,d,feature));
                                    best_categorical=1; best_left=wl; best_right=wr;
                                    memcpy(best_mask,mask,sizeof best_mask);
                                }
                            }
                        }
                    }
                    continue;
                }
                double low=INFINITY,high=-INFINITY,mg=0,mh=0,lg=0,lh=0,parent;
                const double *edges=config->bin_map?config->bin_map->edges+feature*config->bin_map->edge_stride:NULL;
                size_t value_bins=config->bin_map?config->bin_map->counts[feature]+1:bins;
                size_t missing=0,left=0,b;
                if (!own) for (i=frame.begin;i<frame.end;++i) {
                    size_t row=order[i]; double x=data[row*d+feature];
                    if (isnan(x)) { ++missing; mg+=grad[row]; mh+=hess[row]; }
                    else { if (x<low) low=x; if (x>high) high=x; }
                }
                if (value_bins<2 || (!edges && !(low<high))) continue;
                if (own) {
                    const double *t=own+feature*BUCKETS;
                    for (b=0;b<value_bins;++b) { hg[b]=t[3*b]; hh[b]=t[3*b+1]; counts[b]=(size_t)t[3*b+2]; }
                    if (config->bin_map->has_missing[feature]) { mg=t[765]; mh=t[766]; missing=(size_t)t[767]; }
                } else {
                memset(hg,0,value_bins*sizeof(*hg)); memset(hh,0,value_bins*sizeof(*hh)); memset(counts,0,value_bins*sizeof(*counts));
                for (i=frame.begin;i<frame.end;++i) {
                    size_t row=order[i],bin; double x=data[row*d+feature];
                    if (isnan(x)) continue;
                    bin=edges?(config->bin_map->binned?config->bin_map->binned[feature*rows+row]:
                               quantile_bin(x,edges,value_bins-1)):bin_for(x,low,high,bins);
                    hg[bin]+=grad[row]; hh[bin]+=hess[row]; ++counts[bin];
                }
                }
                parent=config->monotone?clipped_score(g,h,l2,clip(-g/(h+l2),frame.lower_bound,frame.upper_bound)):
                    split_score(g,h,l2);
                if (!isfinite(parent)) return GF_OVERFLOW;
                for (b=0;b+1<value_bins;++b) {
                    int side; if (!counts[b] && b) continue; /* the same split as the bin before; the first may part off the missing values */
                    lg+=hg[b]; lh+=hh[b]; left+=counts[b];
                    for (side=0;side<=(missing?1:0);++side) {
                        size_t nl=left+(side?missing:0);
                        double gl=lg+(side?mg:0),hl=lh+(side?mh:0),hr=h-hl,gain,wl,wr;
                        if (nl<min_leaf || n-nl<min_leaf || hl<min_hessian || hr<min_hessian) continue;
                        wl=wr=0;
                        if (config->monotone) {
                            wl=clip(-gl/(hl+l2),frame.lower_bound,frame.upper_bound);
                            wr=clip(-(g-gl)/(hr+l2),frame.lower_bound,frame.upper_bound);
                            if ((config->monotone[feature]>0 && wl>wr) || (config->monotone[feature]<0 && wl<wr)) continue;
                            gain=clipped_score(gl,hl,l2,wl)+clipped_score(g-gl,hr,l2,wr)-parent;
                        } else gain=split_score(gl,hl,l2)+split_score(g-gl,hr,l2)-parent;
                        if (!isfinite(gain)) return GF_OVERFLOW;
                        if (gain>best_gain && gain>min_gain) {
                            found=1; best_gain=gain; best_feature=feature; best_bin=b;
                            best_threshold=edges?edges[b]:boundary(low,high,(double)(b+1)/(double)bins);
                            best_missing=missing?side:(left>=n-left && feature_has_missing(config->bin_map,data,rows,d,feature));
                            best_left=wl; best_right=wr; best_categorical=0;
                        }
                    }
                }
            }
            if (!found && hist) slots[slot_count++]=slot;
            if (!found && config->loss==GF_GBDT_QUANTILE) {
                double value; status=quantile(order+frame.begin,n,targets,scores,weights,alpha,&value);
                if (status!=GF_OK) return status;
                nodes[tree_start+frame.node].value=clip(value,frame.lower_bound,frame.upper_bound)*rate;
            }
            if (!found) LEAF_DONE();
            if (found) {
                size_t left=frame.begin,right=frame.end,cut,left_node,right_node;
                gf_tree_node *node;
                if (own && !best_categorical) { /* the codes lie closer together than the data */
                    const uint8_t *column=config->bin_map->binned+best_feature*rows; int gaps=config->bin_map->has_missing[best_feature];
                    while (left<right) {
                        size_t row=order[left],code=column[row],other=order[right-1]; int goes_left=gaps && code==255?best_missing:code<=best_bin;
                        order[left]=goes_left?row:other; order[right-1]=goes_left?other:row; left+=(size_t)goes_left; right-=(size_t)!goes_left;
                    }
                }
                while (left<right) {
                    size_t row=order[left]; double x=data[row*d+best_feature];
                    int goes_left;
                    if (isnan(x)) goes_left=best_missing;
                    else if (best_categorical) {
                        size_t code=(size_t)x; goes_left=(int)((best_mask[code/64]>>(code%64))&1);
                    } else goes_left=x<=best_threshold;
                    if (goes_left) ++left;
                    else { size_t tmp=order[--right]; order[right]=row; order[left]=tmp; }
                }
                cut=left;
                if (cut-frame.begin<min_leaf || frame.end-cut<min_leaf) {
                    if (hist) slots[slot_count++]=slot;
                    if (config->loss==GF_GBDT_QUANTILE) {
                        double value; status=quantile(order+frame.begin,n,targets,scores,weights,alpha,&value);
                        if (status!=GF_OK) return status;
                        nodes[tree_start+frame.node].value=clip(value,frame.lower_bound,frame.upper_bound)*rate;
                    }
                    LEAF_DONE(); continue;
                }
                if (node_capacity-used<2) return GF_BUFFER_TOO_SMALL;
                if (local_count>UINT32_MAX-2) return GF_OVERFLOW;
                left_node=local_count++; right_node=local_count++;
                leaf(nodes+used++,0); leaf(nodes+used++,0);
                node=nodes+tree_start+frame.node; node->feature=(uint32_t)best_feature;
                node->left=(uint32_t)left_node; node->right=(uint32_t)right_node;
                node->threshold=best_threshold; node->missing_left=(unsigned char)best_missing; node->gain=best_gain;
                if (best_categorical) {
                    size_t code,needed_codes=0;
                    for (code=0;code<255;++code) if ((best_mask[code/64]>>(code%64))&1) ++needed_codes;
                    if (!config->category_storage || needed_codes>config->category_capacity-category_used)
                        return GF_BUFFER_TOO_SMALL;
                    node->categorical=1; node->category_offset=(uint32_t)(category_used-category_start); node->category_count=(uint32_t)needed_codes;
                    for (code=0;code<255;++code) if ((best_mask[code/64]>>(code%64))&1)
                        config->category_storage[category_used++]=(int32_t)code;
                }
                frames[stack_size].histogram=frames[stack_size+1].histogram=SIZE_MAX;
                if (hist) { /* children that can split: count the smaller one, derive the other */
                    size_t nl=cut-frame.begin,nr=frame.end-cut; int left_smaller=nl<=nr,deeper=frame.depth+1<depth,l=deeper && min_leaf<=nl/2,r=deeper && min_leaf<=nr/2;
                    if (l || r) {
                        size_t small=slots[--slot_count]; double *t=hist+small*d*BUCKETS;
                        build_histogram(parallel,t,config->bin_map->binned,rows,feature_order,selected_features,order+(left_smaller?frame.begin:cut),left_smaller?nl:nr,grad,hess,near);
                        if (left_smaller?r:l) { subtract_histogram(own,t,feature_order,selected_features); frames[stack_size+(left_smaller?0:1)].histogram=slot; } else slots[slot_count++]=slot;
                        if (left_smaller?l:r) frames[stack_size+(left_smaller?1:0)].histogram=small; else slots[slot_count++]=small;
                    } else slots[slot_count++]=slot;
                }
                frames[stack_size].node=right_node; frames[stack_size].begin=cut;
                frames[stack_size].end=frame.end; frames[stack_size].depth=frame.depth+1;
                frames[stack_size].lower_bound=frame.lower_bound; frames[stack_size].upper_bound=frame.upper_bound;
                if (config->monotone) {
                    double mid=best_left*.5+best_right*.5;
                    if (config->monotone[best_feature]>0) frames[stack_size].lower_bound=mid;
                    else if (config->monotone[best_feature]<0) frames[stack_size].upper_bound=mid;
                }
                ++stack_size;
                frames[stack_size].node=left_node; frames[stack_size].begin=frame.begin;
                frames[stack_size].end=cut; frames[stack_size].depth=frame.depth+1;
                frames[stack_size].lower_bound=frame.lower_bound; frames[stack_size].upper_bound=frame.upper_bound;
                if (config->monotone) {
                    double mid=best_left*.5+best_right*.5;
                    if (config->monotone[best_feature]>0) frames[stack_size].upper_bound=mid;
                    else if (config->monotone[best_feature]<0) frames[stack_size].lower_bound=mid;
                }
                ++stack_size;
            }
        }
        trees[iteration*outputs+c].nodes=nodes+tree_start; trees[iteration*outputs+c].node_count=local_count;
        trees[iteration*outputs+c].categories=category_used>category_start?config->category_storage+category_start:NULL;
        trees[iteration*outputs+c].category_count=category_used-category_start;
        /* without a sample the leaves have added their value already */
        if (selected_rows!=rows) { status=add_tree(parallel,&trees[iteration*outputs+c],data,rows,d,scores+c,outputs); if (status!=GF_OK) return status; }
        if (validation) { status=add_tree(parallel,&trees[iteration*outputs+c],validation->data,validation->rows,d,validation->scores+c,outputs); if (status!=GF_OK) return status; }
        }
        if (validation) {
            double loss;
            status=validation_loss(validation,outputs,classes,config->loss,alpha,&loss); if (status!=GF_OK) return status;
            if (loss<best_loss) { best_loss=loss; best_round=iteration+1; }
            else if (iteration+1-best_round>=patience) break;
        }
    }
#undef LEAF_DONE
    model->inputs=d; model->outputs=outputs; model->classes=classes; model->base=base;
    model->trees=trees; model->tree_count=(validation?best_round:rounds)*outputs; model->loss=config->loss;
    model->quantile_alpha=alpha; model->best_loss=validation?best_loss:0;
    return GF_OK;
}
