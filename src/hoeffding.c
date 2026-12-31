/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/hoeffding.h"
#include <math.h>
#include <string.h>

static void sift(double *a,size_t root,size_t n) {
    while (root<n/2) {
        size_t child=root*2+1; double tmp;
        if (child+1<n && a[child]<a[child+1]) ++child;
        if (a[root]>=a[child]) break;
        tmp=a[root]; a[root]=a[child]; a[child]=tmp; root=child;
    }
}
static void sort(double *a,size_t n) {
    size_t i;
    for (i=n/2;i>0;--i) sift(a,i-1,n);
    for (i=n;i>1;--i) { double t=a[0]; a[0]=a[i-1]; a[i-1]=t; sift(a,0,i-1); }
}
gf_status gf_hoeffding_quantile_edges(const double *v,size_t rows,size_t bins,double *scratch,size_t ns,
                                       double *edges,size_t ne,size_t *count,int *discrete) {
    size_t i,unique=1,n=0;
    if (!v || !rows || bins<2 || !scratch || !edges || !count || !discrete) return GF_INVALID_ARGUMENT;
    if (rows>SIZE_MAX/sizeof(double) || bins-1>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    if (ns<rows || ne<bins-1) return GF_BUFFER_TOO_SMALL;
    for (i=0;i<rows;++i) { if (!isfinite(v[i])) return GF_INVALID_ARGUMENT; scratch[i]=v[i]; }
    sort(scratch,rows);
    for (i=1;i<rows;++i) if (scratch[i]!=scratch[i-1]) ++unique;
    if (unique<=bins) {
        for (i=1;i<rows;++i) if (scratch[i]!=scratch[i-1]) {
            double e=scratch[i-1]/2+scratch[i]/2;
            if (!isfinite(e)) return GF_OVERFLOW;
            if (!n || e>edges[n-1]) edges[n++]=e;
        }
        *discrete=1;
    } else {
        for (i=1;i<bins;++i) {
            size_t q=rows/bins,rem=rows%bins,index;
            /* Compute floor(i*rows/bins) without integer overflow. */
            if (i && rem>SIZE_MAX/i) {
                /* i*rem/bins via long division, bounded by rows. */
                size_t a=i,b=rem,quot=0,r=0,bit;
                for (bit=sizeof(size_t)*8;bit>0;--bit) {
                    size_t add=(a>>(bit-1))&1u;
                    if (r>=bins-r) { r-=bins-r; quot=quot*2+1; }
                    else { r*=2; quot*=2; }
                    if (add) {
                        if (r>=bins-b) { r-=bins-b; ++quot; } else r+=b;
                    }
                }
                index=i*q+quot;
            } else index=i*q+(i*rem)/bins;
            if (scratch[index]<scratch[rows-1] && (!n || scratch[index]>edges[n-1])) edges[n++]=scratch[index];
        }
        *discrete=0;
    }
    *count=n; return GF_OK;
}
static gf_status hist_valid(const gf_hoeffding_histogram *h,size_t *stride,size_t *total) {
    size_t i;
    if (!h || !h->counts || (h->edge_count && !h->edges) ||
        (h->task!=GF_HOEFFDING_CLASSIFICATION && h->task!=GF_HOEFFDING_REGRESSION) ||
        (h->task==GF_HOEFFDING_CLASSIFICATION && h->classes<2)) return GF_INVALID_ARGUMENT;
    *stride=h->task==GF_HOEFFDING_CLASSIFICATION?h->classes:3;
    if (h->edge_count==SIZE_MAX || h->edge_count+1>SIZE_MAX/ *stride ||
        (h->edge_count+1)* *stride>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    *total=(h->edge_count+1)* *stride;
    for (i=0;i<h->edge_count;++i)
        if (!isfinite(h->edges[i]) || (i && h->edges[i]<=h->edges[i-1])) return GF_INVALID_ARGUMENT;
    return GF_OK;
}
gf_status gf_hoeffding_histogram_init(gf_hoeffding_histogram *h,gf_hoeffding_task task,size_t classes,
                                       const double *edges,size_t edge_count,double *counts,size_t capacity) {
    gf_hoeffding_histogram tmp; size_t stride,total; gf_status status;
    if (!h) return GF_INVALID_ARGUMENT;
    tmp.task=task; tmp.classes=classes; tmp.edges=edges; tmp.edge_count=edge_count; tmp.counts=counts;
    status=hist_valid(&tmp,&stride,&total); if (status!=GF_OK) return status;
    if (capacity<total) return GF_BUFFER_TOO_SMALL;
    memset(counts,0,total*sizeof(double)); *h=tmp; return GF_OK;
}
gf_status gf_hoeffding_histogram_add(gf_hoeffding_histogram *h,double x,size_t cls,double y,double weight) {
    size_t stride,total,lo=0,hi,base,j; double add[3]; gf_status status=hist_valid(h,&stride,&total);
    (void)total; if (status!=GF_OK) return status;
    if (!isfinite(x) || !isfinite(weight) || weight<=0 ||
        (h->task==GF_HOEFFDING_CLASSIFICATION && cls>=h->classes) ||
        (h->task==GF_HOEFFDING_REGRESSION && !isfinite(y))) return GF_INVALID_ARGUMENT;
    hi=h->edge_count; while (lo<hi) { size_t mid=lo+(hi-lo)/2; if (h->edges[mid]<x) lo=mid+1; else hi=mid; }
    base=lo*stride;
    if (h->task==GF_HOEFFDING_CLASSIFICATION) {
        if (!isfinite(h->counts[base+cls]+weight)) return GF_OVERFLOW;
        h->counts[base+cls]+=weight;
    } else {
        add[0]=weight; add[1]=weight*y; add[2]=weight*y*y;
        for (j=0;j<3;++j) if (!isfinite(add[j]) || !isfinite(h->counts[base+j]+add[j])) return GF_OVERFLOW;
        for (j=0;j<3;++j) h->counts[base+j]+=add[j];
    }
    return GF_OK;
}
static double entropy(const double *v,size_t n,double total) {
    size_t i; double e=0;
    if (total<=0) return 0;
    for (i=0;i<n;++i) if (v[i]>0) { double p=v[i]/total; e-=p*(log(p)/log(2.0)); }
    return e;
}
static double variance(double n,double sum,double sq) {
    double mean; if (n<=0) return 0; mean=sum/n; return fmax(0,sq/n-mean*mean);
}
gf_status gf_hoeffding_histogram_best(const gf_hoeffding_histogram *h,double branch,double *scratch,size_t cap,
                                       gf_hoeffding_split *split,int *found) {
    size_t stride,total,i,j; gf_status status=hist_valid(h,&stride,&total);
    double best=-INFINITY; gf_hoeffding_split result={0,0,0}; int have=0;
    if (status!=GF_OK) return status;
    if (!split || !found || !isfinite(branch) || branch<=0 || branch>=.5) return GF_INVALID_ARGUMENT;
    for (i=0;i<total;++i) if (!isfinite(h->counts[i]) ||
        ((h->task==GF_HOEFFDING_CLASSIFICATION || i%3!=1) && h->counts[i]<0)) return GF_INVALID_ARGUMENT;
    if (h->task==GF_HOEFFDING_CLASSIFICATION) {
        double *left=scratch,*right; double n=0,parent,nl=0;
        if (h->classes>SIZE_MAX/2) return GF_OVERFLOW;
        if (!scratch || cap<2*h->classes) return GF_BUFFER_TOO_SMALL;
        right=left+h->classes; memset(left,0,h->classes*sizeof(double)); memset(right,0,h->classes*sizeof(double));
        for (i=0;i<=h->edge_count;++i) for (j=0;j<stride;++j) right[j]+=h->counts[i*stride+j];
        for (j=0;j<stride;++j) n+=right[j];
        if (!isfinite(n)) return GF_OVERFLOW;
        parent=entropy(right,stride,n);
        for (i=0;i<h->edge_count;++i) {
            double nr,m;
            for (j=0;j<stride;++j) { double x=h->counts[i*stride+j]; left[j]+=x; right[j]-=x; nl+=x; }
            nr=n-nl; if (nl<branch*n || nr<branch*n || nl<=0 || nr<=0) continue;
            m=parent-(nl*entropy(left,stride,nl)+nr*entropy(right,stride,nr))/n;
            if (m>best) { best=m; result.cut=i; result.threshold=h->edges[i]; result.merit=m; have=1; }
        }
    } else {
        double n=0,sum=0,sq=0,nl=0,sl=0,sql=0,parent;
        for (i=0;i<=h->edge_count;++i) { n+=h->counts[i*3]; sum+=h->counts[i*3+1]; sq+=h->counts[i*3+2]; }
        if (!isfinite(n) || !isfinite(sum) || !isfinite(sq)) return GF_OVERFLOW;
        parent=variance(n,sum,sq);
        if (n>0 && parent>1e-12*fmax(1,sq/n)) for (i=0;i<h->edge_count;++i) {
            double nr,m,within;
            nl+=h->counts[i*3]; sl+=h->counts[i*3+1]; sql+=h->counts[i*3+2]; nr=n-nl;
            if (nl<branch*n || nr<branch*n || nl<=0 || nr<=0) continue;
            within=(nl*variance(nl,sl,sql)+nr*variance(nr,sum-sl,sq-sql))/n;
            m=(parent-within)/parent;
            if (m>best) { best=m; result.cut=i; result.threshold=h->edges[i]; result.merit=m; have=1; }
        }
    }
    if (have && !isfinite(result.merit)) return GF_OVERFLOW;
    if (have) *split=result;
    *found=have; return GF_OK;
}
gf_status gf_hoeffding_should_split(gf_hoeffding_task task,size_t classes,size_t samples,double delta,double tie,
                                     double best,double second,int *split) {
    double r,eps;
    if (!split || !samples || (task!=GF_HOEFFDING_CLASSIFICATION && task!=GF_HOEFFDING_REGRESSION) ||
        (task==GF_HOEFFDING_CLASSIFICATION && classes<2) || !isfinite(delta) || delta<=0 || delta>=1 ||
        !isfinite(tie) || tie<0 || tie>=1 || !isfinite(best) || !isfinite(second) || best<second) return GF_INVALID_ARGUMENT;
    r=task==GF_HOEFFDING_CLASSIFICATION?log((double)classes)/log(2.0):1;
    eps=sqrt(r*r*(-log(delta))/(2*(double)samples));
    *split=best>0 && (best-second>eps || eps<tie); return GF_OK;
}

static gf_status tree_dimensions(const gf_hoeffding_tree_config *c,size_t *edges,size_t *counts,
                                  size_t *totals,size_t *scratch) {
    size_t stride,bins,x;
    if (!c || !c->features || !c->max_nodes || !c->grace || !c->max_depth || c->split_features>c->features ||
        (c->task!=GF_HOEFFDING_CLASSIFICATION && c->task!=GF_HOEFFDING_REGRESSION) ||
        (c->task==GF_HOEFFDING_CLASSIFICATION && c->classes<2) ||
        c->leaf_mode<GF_HOEFFDING_MEAN || c->leaf_mode>GF_HOEFFDING_ADAPTIVE ||
        (c->task==GF_HOEFFDING_REGRESSION && c->leaf_mode!=GF_HOEFFDING_MEAN) ||
        !isfinite(c->delta) || c->delta<=0 || c->delta>=1 || !isfinite(c->tie) || c->tie<0 || c->tie>=1 ||
        !isfinite(c->min_branch) || c->min_branch<=0 || c->min_branch>=.5) return GF_INVALID_ARGUMENT;
    stride=c->task==GF_HOEFFDING_CLASSIFICATION?c->classes:3;
    if (c->edges_per_feature==SIZE_MAX) return GF_OVERFLOW;
    bins=c->edges_per_feature+1;
    if (c->features>SIZE_MAX/bins || c->features>SIZE_MAX/(c->edges_per_feature?c->edges_per_feature:1) ||
        c->max_nodes>SIZE_MAX/stride || c->max_nodes>SIZE_MAX/sizeof(gf_hoeffding_node)) return GF_OVERFLOW;
    x=c->features*bins;
    if (x>SIZE_MAX/stride || x*stride>SIZE_MAX/c->max_nodes) return GF_OVERFLOW;
    *edges=c->features*c->edges_per_feature; *counts=x*stride*c->max_nodes; *totals=c->max_nodes*stride;
    if (*counts>SIZE_MAX/sizeof(double) || *totals>SIZE_MAX/sizeof(double) || *edges>SIZE_MAX/sizeof(double) ||
        (c->task==GF_HOEFFDING_CLASSIFICATION && c->classes>SIZE_MAX/2)) return GF_OVERFLOW;
    *scratch=c->task==GF_HOEFFDING_CLASSIFICATION?2*c->classes:0;
    return GF_OK;
}
gf_status gf_hoeffding_tree_requirements(const gf_hoeffding_tree_config *c,size_t *e,size_t *n,size_t *t,size_t *s) {
    size_t ee,nn,tt,ss; gf_status status;
    if (!e || !n || !t || !s) return GF_INVALID_ARGUMENT;
    status=tree_dimensions(c,&ee,&nn,&tt,&ss); if (status!=GF_OK) return status;
    *e=ee; *n=nn; *t=tt; *s=ss; return GF_OK;
}
static gf_status tree_init(gf_hoeffding_tree *tree,const gf_hoeffding_tree_config *c,
                           gf_hoeffding_node *nodes,size_t nc,const double *edges,size_t ec,
                           const size_t *feature_edges,size_t feature_capacity,
                           double *counts,size_t cc,double *totals,size_t tc) {
    size_t ne,nh,nt,ns,i,j; gf_status status;
    if (!tree || !nodes || !counts || !totals) return GF_INVALID_ARGUMENT;
    status=tree_dimensions(c,&ne,&nh,&nt,&ns); if (status!=GF_OK) return status;
    if (ne && !edges) return GF_INVALID_ARGUMENT;
    if (nc<c->max_nodes || ec<ne || cc<nh || tc<nt || (feature_edges && feature_capacity<c->features)) return GF_BUFFER_TOO_SMALL;
    for (i=0;i<c->features;++i) {
        size_t used=feature_edges?feature_edges[i]:c->edges_per_feature;
        if (used>c->edges_per_feature) return GF_INVALID_ARGUMENT;
        for (j=0;j<used;++j) {
            double v=edges[i*c->edges_per_feature+j];
            if (!isfinite(v) || (j && v<=edges[i*c->edges_per_feature+j-1])) return GF_INVALID_ARGUMENT;
        }
    }
    memset(nodes,0,c->max_nodes*sizeof(*nodes)); memset(counts,0,nh*sizeof(double)); memset(totals,0,nt*sizeof(double));
    nodes[0].left=SIZE_MAX; nodes[0].right=SIZE_MAX;
    tree->config=*c; tree->nodes=nodes; tree->edges=edges; tree->feature_edge_counts=feature_edges; tree->counts=counts; tree->totals=totals; tree->node_count=1;
    return GF_OK;
}
gf_status gf_hoeffding_tree_init(gf_hoeffding_tree *tree,const gf_hoeffding_tree_config *c,
                                 gf_hoeffding_node *nodes,size_t nc,const double *edges,size_t ec,
                                 double *counts,size_t cc,double *totals,size_t tc) {
    return tree_init(tree,c,nodes,nc,edges,ec,NULL,0,counts,cc,totals,tc);
}
gf_status gf_hoeffding_tree_init_variable(gf_hoeffding_tree *tree,const gf_hoeffding_tree_config *c,
                                          gf_hoeffding_node *nodes,size_t nc,const double *edges,size_t ec,
                                          const size_t *feature_edges,size_t feature_capacity,
                                          double *counts,size_t cc,double *totals,size_t tc) {
    if (!feature_edges) return GF_INVALID_ARGUMENT;
    return tree_init(tree,c,nodes,nc,edges,ec,feature_edges,feature_capacity,counts,cc,totals,tc);
}
static size_t tree_edges(const gf_hoeffding_tree *t,size_t feature) {
    return t->feature_edge_counts?t->feature_edge_counts[feature]:t->config.edges_per_feature;
}
static gf_status tree_leaf(const gf_hoeffding_tree *t,const double *input,size_t count,size_t *leaf) {
    size_t e,n,tot,s,i,node=0; gf_status status;
    if (!t || !input || !leaf || !t->nodes || !t->counts || !t->totals) return GF_INVALID_ARGUMENT;
    status=tree_dimensions(&t->config,&e,&n,&tot,&s); if (status!=GF_OK) return status;
    if ((e && !t->edges) || !t->node_count || t->node_count>t->config.max_nodes) return GF_INVALID_ARGUMENT;
    if (count!=t->config.features) return GF_DIMENSION_MISMATCH;
    for (i=0;i<count;++i) if (!isfinite(input[i])) return GF_INVALID_ARGUMENT;
    for (i=0;i<t->node_count;++i) {
        const gf_hoeffding_node *p=t->nodes+node;
        if (p->left==SIZE_MAX) { *leaf=node; return GF_OK; }
        if (p->feature>=count || p->left>=t->node_count || p->right>=t->node_count || !isfinite(p->threshold)) return GF_INVALID_ARGUMENT;
        node=input[p->feature]<=p->threshold?p->left:p->right;
    }
    return GF_INVALID_ARGUMENT;
}
gf_status gf_hoeffding_tree_predict(const gf_hoeffding_tree *t,const double *input,size_t count,double *output,size_t no) {
    size_t node,stride,i; double n=0; gf_status status;
    if (!output) return GF_INVALID_ARGUMENT;
    status=tree_leaf(t,input,count,&node); if (status!=GF_OK) return status;
    stride=t->config.task==GF_HOEFFDING_CLASSIFICATION?t->config.classes:3;
    if (no!=(t->config.task==GF_HOEFFDING_CLASSIFICATION?stride:1)) return GF_DIMENSION_MISMATCH;
    if (t->config.task==GF_HOEFFDING_CLASSIFICATION &&
        (t->config.leaf_mode==GF_HOEFFDING_BAYES ||
         (t->config.leaf_mode==GF_HOEFFDING_ADAPTIVE && t->nodes[node].model_error<t->nodes[node].mean_error)))
        return gf_hoeffding_tree_predict_bayes(t,input,count,output,no);
    if (t->config.task==GF_HOEFFDING_CLASSIFICATION) {
        for (i=0;i<stride;++i) n+=t->totals[node*stride+i];
        if (!isfinite(n) || n<0) return GF_OVERFLOW;
        for (i=0;i<stride;++i) output[i]=n?t->totals[node*stride+i]/n:1.0/(double)stride;
    } else output[0]=t->totals[node*stride]?t->totals[node*stride+1]/t->totals[node*stride]:0;
    return GF_OK;
}
/* Rank keyed feature hashes, breaking collisions by feature index. This
 * provides a stable exact-size subset without per-node allocation. */
static uint64_t feature_hash(uint64_t seed,size_t node,size_t feature) {
    uint64_t z=seed+UINT64_C(0x9e3779b97f4a7c15)*((uint64_t)node+1)+
               UINT64_C(0xd1b54a32d192ed03)*((uint64_t)feature+1);
    z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9);
    z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb); return z^(z>>31);
}
static int selected_feature(const gf_hoeffding_tree_config *c,size_t node,size_t feature) {
    size_t i,rank=0; uint64_t h;
    if (!c->split_features || c->split_features==c->features) return 1;
    h=feature_hash(c->feature_seed,node,feature);
    for (i=0;i<c->features;++i) {
        uint64_t other=feature_hash(c->feature_seed,node,i);
        if ((other<h || (other==h && i<feature)) && ++rank>=c->split_features) return 0;
    }
    return 1;
}
gf_status gf_hoeffding_tree_learn(gf_hoeffding_tree *t,const double *input,size_t count,size_t cls,
                                  double target,double weight,double *scratch,size_t cap) {
    size_t node,stride,bins,f,j,ne,nh,nt,ns,best_feature=0; double add[3],best=0,second=0;
    gf_hoeffding_split selected={0,0,0}; int found=0,decision=0; gf_status status;
    status=tree_leaf(t,input,count,&node); if (status!=GF_OK) return status;
    status=tree_dimensions(&t->config,&ne,&nh,&nt,&ns); if (status!=GF_OK) return status;
    if ((ns && !scratch) || cap<ns) return GF_BUFFER_TOO_SMALL;
    if (!isfinite(weight) || weight<=0 ||
        (t->config.task==GF_HOEFFDING_CLASSIFICATION && cls>=t->config.classes) ||
        (t->config.task==GF_HOEFFDING_REGRESSION && !isfinite(target))) return GF_INVALID_ARGUMENT;
    if (t->nodes[node].count==SIZE_MAX || t->nodes[node].since_split==SIZE_MAX) return GF_OVERFLOW;
    stride=t->config.task==GF_HOEFFDING_CLASSIFICATION?t->config.classes:3; bins=t->config.edges_per_feature+1;
    if (t->config.task==GF_HOEFFDING_CLASSIFICATION && t->config.leaf_mode==GF_HOEFFDING_ADAPTIVE &&
        t->nodes[node].count) {
        size_t mean_class=0,model_class=0;
        for (j=1;j<stride;++j) if (t->totals[node*stride+j]>t->totals[node*stride+mean_class]) mean_class=j;
        status=gf_hoeffding_tree_predict_bayes(t,input,count,scratch,stride); if (status!=GF_OK) return status;
        for (j=1;j<stride;++j) if (scratch[j]>scratch[model_class]) model_class=j;
        if ((mean_class!=cls && !isfinite(t->nodes[node].mean_error+weight)) ||
            (model_class!=cls && !isfinite(t->nodes[node].model_error+weight))) return GF_OVERFLOW;
        if (mean_class!=cls) t->nodes[node].mean_error+=weight;
        if (model_class!=cls) t->nodes[node].model_error+=weight;
    }
    if (t->config.task==GF_HOEFFDING_CLASSIFICATION) {
        if (!isfinite(t->totals[node*stride+cls]+weight)) return GF_OVERFLOW;
    } else {
        add[0]=weight; add[1]=weight*target; add[2]=weight*target*target;
        for (j=0;j<3;++j) if (!isfinite(add[j]) || !isfinite(t->totals[node*stride+j]+add[j])) return GF_OVERFLOW;
    }
    for (f=0;f<t->config.features;++f) {
        gf_hoeffding_histogram h;
        h.task=t->config.task; h.classes=t->config.classes; h.edge_count=tree_edges(t,f);
        h.edges=h.edge_count?t->edges+f*t->config.edges_per_feature:NULL;
        h.counts=t->counts+(node*t->config.features+f)*bins*stride;
        status=gf_hoeffding_histogram_add(&h,input[f],cls,target,weight); if (status!=GF_OK) return status;
    }
    if (t->config.task==GF_HOEFFDING_CLASSIFICATION) t->totals[node*stride+cls]+=weight;
    else for (j=0;j<3;++j) t->totals[node*stride+j]+=add[j];
    ++t->nodes[node].count; ++t->nodes[node].since_split;
    if (t->nodes[node].since_split<t->config.grace || t->nodes[node].depth>=t->config.max_depth ||
        t->config.max_nodes-t->node_count<2) return GF_OK;
    t->nodes[node].since_split=0;
    for (f=0;f<t->config.features;++f) {
        gf_hoeffding_histogram h; gf_hoeffding_split candidate; int valid;
        if (!selected_feature(&t->config,node,f)) continue;
        h.task=t->config.task; h.classes=t->config.classes; h.edge_count=tree_edges(t,f);
        h.edges=h.edge_count?t->edges+f*t->config.edges_per_feature:NULL;
        h.counts=t->counts+(node*t->config.features+f)*bins*stride;
        status=gf_hoeffding_histogram_best(&h,t->config.min_branch,scratch,cap,&candidate,&valid);
        if (status!=GF_OK) return status;
        if (valid && candidate.merit>best) {
            if (found) second=best;
            best=candidate.merit; best_feature=f; selected=candidate; found=1;
        } else if (valid && candidate.merit>second) second=candidate.merit;
    }
    if (!found) return GF_OK;
    status=gf_hoeffding_should_split(t->config.task,t->config.classes,t->nodes[node].count,
                                      t->config.delta,t->config.tie,best,second,&decision);
    if (status!=GF_OK || !decision) return status;
    {
        size_t left=t->node_count,right=left+1,b; double *hist=t->counts+(node*t->config.features+best_feature)*bins*stride;
        t->nodes[left].left=t->nodes[left].right=SIZE_MAX; t->nodes[left].depth=t->nodes[node].depth+1;
        t->nodes[right].left=t->nodes[right].right=SIZE_MAX; t->nodes[right].depth=t->nodes[node].depth+1;
        t->nodes[left].mean_error=t->nodes[right].mean_error=t->nodes[node].mean_error/2;
        t->nodes[left].model_error=t->nodes[right].model_error=t->nodes[node].model_error/2;
        for (b=0;b<=tree_edges(t,best_feature);++b) for (j=0;j<stride;++j)
            t->totals[(b<=selected.cut?left:right)*stride+j]+=hist[b*stride+j];
        t->nodes[node].feature=best_feature; t->nodes[node].threshold=selected.threshold;
        t->nodes[node].left=left; t->nodes[node].right=right; t->node_count+=2;
    }
    return GF_OK;
}

gf_status gf_hoeffding_tree_predict_bayes(const gf_hoeffding_tree *t,const double *input,size_t count,
                                          double *output,size_t no) {
    size_t node,classes,bins,f,c,b; double total=0; gf_status status;
    if (!output) return GF_INVALID_ARGUMENT;
    status=tree_leaf(t,input,count,&node); if (status!=GF_OK) return status;
    if (t->config.task!=GF_HOEFFDING_CLASSIFICATION) return GF_INVALID_ARGUMENT;
    classes=t->config.classes; bins=t->config.edges_per_feature+1;
    if (no!=classes) return GF_DIMENSION_MISMATCH;
    for (c=0;c<classes;++c) total+=t->totals[node*classes+c];
    if (!isfinite(total)) return GF_OVERFLOW;
    for (c=0;c<classes;++c) output[c]=(t->totals[node*classes+c]+1)/(total+(double)classes);
    for (f=0;f<t->config.features;++f) {
        const double *hist=t->counts+(node*t->config.features+f)*bins*classes;
        const double *edges=t->config.edges_per_feature?t->edges+f*t->config.edges_per_feature:NULL;
        size_t lo=0,hi=tree_edges(t,f),used_bins=hi+1; double largest=0;
        if (!selected_feature(&t->config,node,f)) continue;
        while (lo<hi) { size_t mid=lo+(hi-lo)/2; if (edges[mid]<input[f]) lo=mid+1; else hi=mid; }
        for (c=0;c<classes;++c) {
            double sum=0;
            for (b=0;b<used_bins;++b) sum+=hist[b*classes+c];
            if (!isfinite(sum) || sum<0) return GF_OVERFLOW;
            output[c]*=(hist[lo*classes+c]+1)/(sum+(double)used_bins);
            largest=fmax(largest,output[c]);
        }
        if (largest>0 && largest<1e-150) for (c=0;c<classes;++c) output[c]/=largest;
    }
    total=0; for (c=0;c<classes;++c) total+=output[c];
    if (!isfinite(total)) return GF_OVERFLOW;
    for (c=0;c<classes;++c) output[c]=total>0?output[c]/total:1.0/(double)classes;
    return GF_OK;
}

static gf_status forest_shape(const gf_hoeffding_forest *forest,size_t *outputs,size_t *scratch) {
    size_t i,e,n,t,s,max_s=0; const gf_hoeffding_tree_config *first;
    if (!forest || !forest->members || !forest->count || !forest->members[0].tree ||
        !isfinite(forest->lambda) || forest->lambda<=0 || forest->lambda>100) return GF_INVALID_ARGUMENT;
    first=&forest->members[0].tree->config;
    for (i=0;i<forest->count;++i) {
        const gf_hoeffding_tree *tree=forest->members[i].tree; gf_status status;
        if (!tree || !tree->nodes || !tree->counts || !tree->totals || !tree->node_count ||
            tree->node_count>tree->config.max_nodes || tree->config.task!=first->task ||
            tree->config.features!=first->features || tree->config.classes!=first->classes ||
            !isfinite(forest->members[i].error) || forest->members[i].error<0) return GF_INVALID_ARGUMENT;
        status=tree_dimensions(&tree->config,&e,&n,&t,&s); if (status!=GF_OK) return status;
        if (e && !tree->edges) return GF_INVALID_ARGUMENT;
        if (s>max_s) max_s=s;
    }
    *outputs=first->task==GF_HOEFFDING_CLASSIFICATION?first->classes:1; *scratch=max_s; return GF_OK;
}
gf_status gf_hoeffding_forest_init(gf_hoeffding_forest *forest,gf_hoeffding_member *members,
                                   size_t count,double lambda,uint64_t seed) {
    gf_hoeffding_forest temp; size_t i,outputs,scratch; gf_status status;
    if (!forest || !members || !count || !isfinite(lambda) || lambda<=0 || lambda>100) return GF_INVALID_ARGUMENT;
    /* Existing error fields are not inputs to initialization. */
    for (i=0;i<count;++i) { members[i].seen=0; members[i].error=0; }
    temp.members=members; temp.count=count; temp.lambda=lambda; temp.random_state=seed;
    status=forest_shape(&temp,&outputs,&scratch); if (status!=GF_OK) return status;
    *forest=temp; return GF_OK;
}
gf_status gf_hoeffding_forest_predict(const gf_hoeffding_forest *forest,const double *input,size_t count,
                                      double *output,size_t no,double *scratch,size_t cap) {
    size_t outputs,need,i,j; double sum_weight=0; gf_status status=forest_shape(forest,&outputs,&need);
    if (status!=GF_OK) return status;
    if (!output || !scratch) return GF_INVALID_ARGUMENT;
    if (no!=outputs) return GF_DIMENSION_MISMATCH;
    if (cap<outputs) return GF_BUFFER_TOO_SMALL;
    for (j=0;j<outputs;++j) output[j]=0;
    for (i=0;i<forest->count;++i) {
        const gf_hoeffding_member *m=forest->members+i;
        double w=m->tree->config.task==GF_HOEFFDING_CLASSIFICATION && m->seen?fmax(1-m->error,1e-3):1;
        status=gf_hoeffding_tree_predict(m->tree,input,count,scratch,outputs); if (status!=GF_OK) return status;
        for (j=0;j<outputs;++j) output[j]+=w*scratch[j];
        sum_weight+=w;
    }
    if (!isfinite(sum_weight) || sum_weight<=0) return GF_OVERFLOW;
    for (j=0;j<outputs;++j) { output[j]/=sum_weight; if (!isfinite(output[j])) return GF_OVERFLOW; }
    return GF_OK;
}
static uint64_t forest_random(uint64_t *state) {
    uint64_t z; *state+=UINT64_C(0x9e3779b97f4a7c15); z=*state;
    z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9);
    z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb); return z^(z>>31);
}
static size_t forest_poisson(gf_hoeffding_forest *forest) {
    double limit=exp(-forest->lambda),p=1; size_t k=0;
    for (;;) {
        double u=((double)(forest_random(&forest->random_state)>>11)+.5)/9007199254740992.0;
        p*=u; if (p<=limit) return k; ++k;
    }
}
gf_status gf_hoeffding_forest_learn(gf_hoeffding_forest *forest,const double *input,size_t count,
                                    size_t cls,double target,double weight,double *output,size_t no,
                                    double *scratch,size_t cap) {
    size_t outputs,need,i; gf_status status=forest_shape(forest,&outputs,&need);
    if (status!=GF_OK) return status;
    if (!output || !scratch || !isfinite(weight) || weight<=0 ||
        (forest->members[0].tree->config.task==GF_HOEFFDING_CLASSIFICATION && cls>=outputs) ||
        (forest->members[0].tree->config.task==GF_HOEFFDING_REGRESSION && !isfinite(target))) return GF_INVALID_ARGUMENT;
    if (no!=outputs) return GF_DIMENSION_MISMATCH;
    if (need>SIZE_MAX-outputs || cap<outputs+need) return GF_BUFFER_TOO_SMALL;
    status=gf_hoeffding_forest_predict(forest,input,count,output,no,scratch,outputs); if (status!=GF_OK) return status;
    for (i=0;i<forest->count;++i) {
        gf_hoeffding_member *m=forest->members+i; double error; size_t k,j,best=0;
        if (m->seen==UINT64_MAX) return GF_OVERFLOW;
        status=gf_hoeffding_tree_predict(m->tree,input,count,scratch,outputs); if (status!=GF_OK) return status;
        if (m->tree->config.task==GF_HOEFFDING_CLASSIFICATION) {
            for (j=1;j<outputs;++j) if (scratch[j]>scratch[best]) best=j;
            error=best==cls?0:1;
        } else error=fabs(scratch[0]-target);
        if (!isfinite(error)) return GF_OVERFLOW;
        ++m->seen; m->error+=(error-m->error)/(double)(m->seen<500?m->seen:500);
        k=forest_poisson(forest);
        if (k) {
            double sample_weight=weight*(double)k; if (!isfinite(sample_weight)) return GF_OVERFLOW;
            status=gf_hoeffding_tree_learn(m->tree,input,count,cls,target,sample_weight,scratch+outputs,cap-outputs);
            if (status!=GF_OK) return status;
        }
    }
    return GF_OK;
}

static gf_status reset_tree(gf_hoeffding_tree *tree) {
    size_t e,n,t,s; gf_status status=tree_dimensions(&tree->config,&e,&n,&t,&s);
    if (status!=GF_OK) return status;
    return tree_init(tree,&tree->config,tree->nodes,tree->config.max_nodes,tree->edges,e,
                     tree->feature_edge_counts,tree->config.features,tree->counts,n,tree->totals,t);
}
gf_status gf_hoeffding_adaptive_init(gf_hoeffding_adaptive_forest *adaptive,gf_hoeffding_forest *forest,
                                      gf_hoeffding_adaptive_member *members,size_t count) {
    size_t i,outputs,need,e,n,t,s; gf_status status=forest_shape(forest,&outputs,&need);
    if (status!=GF_OK) return status;
    if (!adaptive || !members) return GF_INVALID_ARGUMENT;
    if (count!=forest->count) return GF_DIMENSION_MISMATCH;
    for (i=0;i<count;++i) {
        const gf_hoeffding_tree *front=forest->members[i].tree,*back=members[i].background;
        if (!back || back==front || !members[i].warning || members[i].warning==members[i].drift ||
            !back->nodes || !back->counts || !back->totals || back->config.task!=front->config.task ||
            back->config.features!=front->config.features || back->config.classes!=front->config.classes)
            return GF_INVALID_ARGUMENT;
        status=tree_dimensions(&back->config,&e,&n,&t,&s); if (status!=GF_OK) return status;
        if (e && !back->edges) return GF_INVALID_ARGUMENT;
    }
    for (i=0;i<count;++i) {
        status=gf_adwin_reset(members[i].warning); if (status!=GF_OK) return status;
        if (members[i].drift) { status=gf_adwin_reset(members[i].drift); if (status!=GF_OK) return status; }
        members[i].active=0; members[i].pending=0; members[i].background_seen=0;
        members[i].background_error=members[i].active_error=0;
    }
    adaptive->forest=forest; adaptive->members=members; return GF_OK;
}
static double prediction_error(const gf_hoeffding_tree *tree,const double *prediction,size_t cls,double target) {
    size_t i,best=0;
    if (tree->config.task==GF_HOEFFDING_REGRESSION) return fabs(prediction[0]-target);
    for (i=1;i<tree->config.classes;++i) if (prediction[i]>prediction[best]) best=i;
    return best==cls?0:1;
}
static gf_status start_background(gf_hoeffding_adaptive_member *m) {
    gf_status status=reset_tree(m->background); if (status!=GF_OK) return status;
    m->active=1; m->background_seen=0; m->background_error=0; m->active_error=0; return GF_OK;
}
gf_status gf_hoeffding_adaptive_learn(gf_hoeffding_adaptive_forest *a,const double *input,size_t count,
                                       size_t cls,double target,double weight,double *output,size_t no,size_t *replaced,
                                       double *scratch,size_t cap) {
    size_t outputs,need,i,replacements=0; gf_hoeffding_forest *forest; gf_status status;
    if (!a || !a->members || !a->forest || !replaced) return GF_INVALID_ARGUMENT;
    forest=a->forest; status=forest_shape(forest,&outputs,&need); if (status!=GF_OK) return status;
    if (!output || !scratch || !isfinite(weight) || weight<=0 ||
        (forest->members[0].tree->config.task==GF_HOEFFDING_CLASSIFICATION && cls>=outputs) ||
        (forest->members[0].tree->config.task==GF_HOEFFDING_REGRESSION && !isfinite(target))) return GF_INVALID_ARGUMENT;
    if (no!=outputs) return GF_DIMENSION_MISMATCH;
    for (i=0;i<forest->count;++i) {
        gf_hoeffding_adaptive_member *m=a->members+i; size_t e,n,t,s;
        if (!m->background || !m->warning) return GF_INVALID_ARGUMENT;
        status=tree_dimensions(&m->background->config,&e,&n,&t,&s); if (status!=GF_OK) return status;
        if (s>need) need=s;
    }
    if (need>SIZE_MAX-outputs || cap<outputs+need) return GF_BUFFER_TOO_SMALL;
    status=gf_hoeffding_forest_predict(forest,input,count,output,no,scratch,outputs); if (status!=GF_OK) return status;
    for (i=0;i<forest->count;++i) {
        gf_hoeffding_member *front=forest->members+i; gf_hoeffding_adaptive_member *m=a->members+i;
        size_t k,grace=front->tree->config.grace; double err; int changed;
        if (front->seen==UINT64_MAX) return GF_OVERFLOW;
        status=gf_hoeffding_tree_predict(front->tree,input,count,scratch,outputs); if (status!=GF_OK) return status;
        err=prediction_error(front->tree,scratch,cls,target); if (!isfinite(err)) return GF_OVERFLOW;
        ++front->seen; front->error+=(err-front->error)/(double)(front->seen<500?front->seen:500);
        if (m->active) {
            double e;
            if (m->background_seen==SIZE_MAX) return GF_OVERFLOW;
            status=gf_hoeffding_tree_predict(m->background,input,count,scratch,outputs); if (status!=GF_OK) return status;
            e=prediction_error(m->background,scratch,cls,target);
            if (!isfinite(m->background_error+e) || !isfinite(m->active_error+err)) return GF_OVERFLOW;
            m->background_error+=e; m->active_error+=err; ++m->background_seen;
        }
        status=gf_adwin_add(m->warning,err,&changed); if (status!=GF_OK) return status;
        if (changed && m->warning->change>0 && !m->active) { status=start_background(m); if (status!=GF_OK) return status; }
        if (m->drift) {
            status=gf_adwin_add(m->drift,err,&changed); if (status!=GF_OK) return status;
            if (changed && m->drift->change>0) {
                m->pending=1;
                if (!m->active) { status=start_background(m); if (status!=GF_OK) return status; }
            }
        }
        if (m->pending && m->active && m->background_seen>=grace && m->background_error<m->active_error) {
            gf_hoeffding_tree *old=front->tree;
            front->tree=m->background; m->background=old; front->seen=0; front->error=0;
            status=gf_adwin_reset(m->warning); if (status!=GF_OK) return status;
            if (m->drift) { status=gf_adwin_reset(m->drift); if (status!=GF_OK) return status; }
            m->active=0; m->pending=0; ++replacements;
        } else if (m->active && grace<=SIZE_MAX/20 && m->background_seen>=20*grace) {
            m->active=0; m->pending=0;
        }
        k=forest_poisson(forest);
        if (k) {
            double w=weight*(double)k; if (!isfinite(w)) return GF_OVERFLOW;
            status=gf_hoeffding_tree_learn(front->tree,input,count,cls,target,w,scratch+outputs,cap-outputs);
            if (status!=GF_OK) return status;
            if (m->active) {
                status=gf_hoeffding_tree_learn(m->background,input,count,cls,target,w,scratch+outputs,cap-outputs);
                if (status!=GF_OK) return status;
            }
        }
    }
    *replaced=replacements; return GF_OK;
}

gf_status gf_hoeffding_quantile_matrix(const double *values,size_t rows,size_t features,size_t bins,
                                        double *scratch,size_t scratch_count,double *edges,size_t edge_capacity,
                                        size_t *feature_edges,int *discrete,size_t feature_capacity) {
    size_t f,r; gf_status status;
    if (!values || !rows || !features || bins<2 || !scratch || !edges || !feature_edges || !discrete)
        return GF_INVALID_ARGUMENT;
    if (rows>SIZE_MAX/features || rows*features>SIZE_MAX/sizeof(double) || rows>SIZE_MAX/2 ||
        rows*2>SIZE_MAX/sizeof(double) || features>SIZE_MAX/(bins-1) ||
        features*(bins-1)>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    if (scratch_count<2*rows || edge_capacity<features*(bins-1) || feature_capacity<features)
        return GF_BUFFER_TOO_SMALL;
    for (f=0;f<features;++f) {
        for (r=0;r<rows;++r) scratch[r]=values[r*features+f];
        status=gf_hoeffding_quantile_edges(scratch,rows,bins,scratch+rows,rows,
                                           edges+f*(bins-1),bins-1,feature_edges+f,discrete+f);
        if (status!=GF_OK) return status;
    }
    return GF_OK;
}
