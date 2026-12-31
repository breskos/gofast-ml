/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/gbdt.h"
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
static uint64_t random64(uint64_t *state) {
    uint64_t z=(*state+=UINT64_C(0x9e3779b97f4a7c15));
    z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9);
    z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb);
    return z^(z>>31);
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
static void sample(size_t *values,size_t population,size_t chosen,uint64_t seed) {
    size_t i;
    if (chosen>population) chosen=population;
    for (i=0;i<population;++i) values[i]=i;
    for (i=0;i<chosen;++i) {
        uint64_t bound=(uint64_t)(population-i),threshold,r;
        size_t j,tmp;
        if (!bound) return;
        threshold=(uint64_t)(0-bound)%bound;
        do { r=random64(&seed); } while (r<threshold);
        j=i+(size_t)(r%bound); tmp=values[i]; values[i]=values[j]; values[j]=tmp;
    }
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
gf_status gf_gbdt_train(gf_gbdt *model,const double *data,const double *targets,
                         const double *weights,size_t rows,size_t d,size_t classes,
                         const gf_gbdt_train_config *config,double *base,gf_tree *trees,size_t tree_capacity,
                         gf_tree_node *nodes,size_t node_capacity,double *scratch,size_t scratch_count,
                         size_t *indices,size_t index_count,gf_gbdt_train_frame *frames,size_t frame_count) {
    size_t bins,hist_bins,depth,min_leaf,rounds,need,ineed,fneed,i,j,iteration,c,outputs,matrix,used=0,category_used=0;
    size_t best_round=0,patience=0;
    size_t *order,*counts,*feature_order;
    double rate,l2,min_hessian,min_gain,subsample,column_sample,alpha,total=0,target_sum=0,*scores,*probs,*grad,*hess,*hg,*hh;
    double best_loss=INFINITY; uint64_t rng; const gf_gbdt_validation *validation;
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
    rng=config->seed?config->seed:1;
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
                } else if (code!=quantile_bin(x,edges,n)) return GF_INVALID_ARGUMENT;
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
        uint64_t row_seed=random64(&rng),column_seed=random64(&rng);
        if (!selected_rows) selected_rows=1;
        if (selected_rows>rows) selected_rows=rows;
        if (!selected_features) selected_features=1;
        if (selected_features>d) selected_features=d;
        if (feature_order) sample(feature_order,d,selected_features,column_seed);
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
        for (i=0;i<rows;++i) {
            double w=weights?weights[i]:1;
            if (w==0) w=1;
            if (classes>2) {
                double p=probs[i*outputs+c]; grad[i]=w*(p-(targets[i]==(double)c?1:0)); hess[i]=w*fmax(p*(1-p),1e-16);
            } else if (classes==2) {
                double p=sigmoid(scores[i]); grad[i]=w*(p-targets[i]); hess[i]=w*fmax(p*(1-p),1e-16);
            } else if (config->loss==GF_GBDT_QUANTILE) {
                grad[i]=w*(targets[i]>scores[i]?-alpha:1-alpha); hess[i]=w;
            } else { grad[i]=w*(scores[i]-targets[i]); hess[i]=w; }
            if (!isfinite(grad[i]) || !isfinite(hess[i])) return GF_OVERFLOW;
            order[i]=i;
        }
        if (selected_rows<rows) sample(order,rows,selected_rows,row_seed);
        frames[0].node=0; frames[0].begin=0; frames[0].end=selected_rows; frames[0].depth=0;
        frames[0].lower_bound=-INFINITY; frames[0].upper_bound=INFINITY;
        while (stack_size) {
            gf_gbdt_train_frame frame=frames[--stack_size]; size_t n=frame.end-frame.begin;
            size_t best_feature=0; double g=0,h=0,cover=0,best_gain=0,best_threshold=0,best_left=0,best_right=0;
            uint64_t best_mask[4]={0,0,0,0}; int best_missing=0,best_categorical=0,found=0;
            for (i=frame.begin;i<frame.end;++i) {
                double w=weights?weights[order[i]]:1;
                g+=grad[order[i]]; h+=hess[order[i]]; cover+=w==0?1:w;
            }
            if (!isfinite(g) || !isfinite(h) || !isfinite(cover) || !isfinite(g/(h+l2)*rate)) return GF_OVERFLOW;
            leaf(nodes+tree_start+frame.node,clip(-g/(h+l2),frame.lower_bound,frame.upper_bound)*rate);
            nodes[tree_start+frame.node].cover=cover;
            if (frame.depth>=depth || min_leaf>n/2) {
                if (config->loss==GF_GBDT_QUANTILE) {
                    double value; status=quantile(order+frame.begin,n,targets,scores,weights,alpha,&value);
                    if (status!=GF_OK) return status;
                    nodes[tree_start+frame.node].value=clip(value,frame.lower_bound,frame.upper_bound)*rate;
                }
                continue;
            }
            for (j=0;j<selected_features;++j) {
                size_t feature=feature_order?feature_order[j]:j;
                if (config->categorical && config->categorical[feature]) {
                    uint16_t categories[255]; size_t k=0,missing=0,b,index,direction;
                    double mg=0,mh=0,parent,penalty=config->monotone?l2:l2+10;
                    memset(hg,0,255*sizeof(*hg)); memset(hh,0,255*sizeof(*hh)); memset(counts,0,255*sizeof(*counts));
                    for (i=frame.begin;i<frame.end;++i) {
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
                                if (gain>best_gain && gain>min_gain) {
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
                for (i=frame.begin;i<frame.end;++i) {
                    size_t row=order[i]; double x=data[row*d+feature];
                    if (isnan(x)) { ++missing; mg+=grad[row]; mh+=hess[row]; }
                    else { if (x<low) low=x; if (x>high) high=x; }
                }
                if (!(low<high) || value_bins<2) continue;
                memset(hg,0,value_bins*sizeof(*hg)); memset(hh,0,value_bins*sizeof(*hh)); memset(counts,0,value_bins*sizeof(*counts));
                for (i=frame.begin;i<frame.end;++i) {
                    size_t row=order[i],bin; double x=data[row*d+feature];
                    if (isnan(x)) continue;
                    bin=edges?(config->bin_map->binned?config->bin_map->binned[feature*rows+row]:
                               quantile_bin(x,edges,value_bins-1)):bin_for(x,low,high,bins);
                    hg[bin]+=grad[row]; hh[bin]+=hess[row]; ++counts[bin];
                }
                parent=config->monotone?clipped_score(g,h,l2,clip(-g/(h+l2),frame.lower_bound,frame.upper_bound)):
                    split_score(g,h,l2);
                if (!isfinite(parent)) return GF_OVERFLOW;
                for (b=0;b+1<value_bins;++b) {
                    int side; lg+=hg[b]; lh+=hh[b]; left+=counts[b];
                    for (side=0;side<=(missing?1:0);++side) {
                        size_t nl=left+(side?missing:0);
                        double gl=lg+(side?mg:0),hl=lh+(side?mh:0),hr=h-hl,gain,wl,wr;
                        if (nl<min_leaf || n-nl<min_leaf || hl<min_hessian || hr<min_hessian) continue;
                        wl=clip(-gl/(hl+l2),frame.lower_bound,frame.upper_bound);
                        wr=clip(-(g-gl)/(hr+l2),frame.lower_bound,frame.upper_bound);
                        if (config->monotone && ((config->monotone[feature]>0 && wl>wr) ||
                            (config->monotone[feature]<0 && wl<wr))) continue;
                        gain=config->monotone?clipped_score(gl,hl,l2,wl)+clipped_score(g-gl,hr,l2,wr)-parent:
                            split_score(gl,hl,l2)+split_score(g-gl,hr,l2)-parent;
                        if (!isfinite(gain)) return GF_OVERFLOW;
                        if (gain>best_gain && gain>min_gain) {
                            found=1; best_gain=gain; best_feature=feature;
                            best_threshold=edges?edges[b]:boundary(low,high,(double)(b+1)/(double)bins);
                            best_missing=missing?side:(left>=n-left && feature_has_missing(config->bin_map,data,rows,d,feature));
                            best_left=wl; best_right=wr; best_categorical=0;
                        }
                    }
                }
            }
            if (!found && config->loss==GF_GBDT_QUANTILE) {
                double value; status=quantile(order+frame.begin,n,targets,scores,weights,alpha,&value);
                if (status!=GF_OK) return status;
                nodes[tree_start+frame.node].value=clip(value,frame.lower_bound,frame.upper_bound)*rate;
            }
            if (found) {
                size_t left=frame.begin,right=frame.end,cut,left_node,right_node;
                gf_tree_node *node;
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
                    if (config->loss==GF_GBDT_QUANTILE) {
                        double value; status=quantile(order+frame.begin,n,targets,scores,weights,alpha,&value);
                        if (status!=GF_OK) return status;
                        nodes[tree_start+frame.node].value=clip(value,frame.lower_bound,frame.upper_bound)*rate;
                    }
                    continue;
                }
                if (node_capacity-used<2) return GF_BUFFER_TOO_SMALL;
                if (local_count>UINT32_MAX-2) return GF_OVERFLOW;
                left_node=local_count++; right_node=local_count++;
                leaf(nodes+used++,0); leaf(nodes+used++,0);
                node=nodes+tree_start+frame.node; node->feature=(uint32_t)best_feature;
                node->left=(uint32_t)left_node; node->right=(uint32_t)right_node;
                node->threshold=best_threshold; node->missing_left=best_missing; node->gain=best_gain;
                if (best_categorical) {
                    size_t code,needed_codes=0;
                    for (code=0;code<255;++code) if ((best_mask[code/64]>>(code%64))&1) ++needed_codes;
                    if (!config->category_storage || needed_codes>config->category_capacity-category_used)
                        return GF_BUFFER_TOO_SMALL;
                    node->categorical=1; node->category_offset=category_used-category_start; node->category_count=needed_codes;
                    for (code=0;code<255;++code) if ((best_mask[code/64]>>(code%64))&1)
                        config->category_storage[category_used++]=(int32_t)code;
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
        for (i=0;i<rows;++i) {
            scores[i*outputs+c]+=tree_value(nodes+tree_start,trees[iteration*outputs+c].categories,data+i*d);
            if (!isfinite(scores[i*outputs+c])) return GF_OVERFLOW;
        }
        if (validation) for (i=0;i<validation->rows;++i) {
            validation->scores[i*outputs+c]+=tree_value(nodes+tree_start,trees[iteration*outputs+c].categories,validation->data+i*d);
            if (!isfinite(validation->scores[i*outputs+c])) return GF_OVERFLOW;
        }
        }
        if (validation) {
            double loss;
            status=validation_loss(validation,outputs,classes,config->loss,alpha,&loss); if (status!=GF_OK) return status;
            if (loss<best_loss) { best_loss=loss; best_round=iteration+1; }
            else if (iteration+1-best_round>=patience) break;
        }
    }
    model->inputs=d; model->outputs=outputs; model->classes=classes; model->base=base;
    model->trees=trees; model->tree_count=(validation?best_round:rounds)*outputs; model->loss=config->loss;
    model->quantile_alpha=alpha; model->best_loss=validation?best_loss:0;
    return GF_OK;
}
