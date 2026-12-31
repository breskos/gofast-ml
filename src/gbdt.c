/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/gbdt.h"
#include <math.h>
#include <string.h>

static gf_status shape(const gf_gbdt *m) {
    size_t i;
    if (!m || !m->inputs || !m->outputs || !m->base || (m->tree_count && !m->trees)) return GF_INVALID_ARGUMENT;
    if (m->outputs>SIZE_MAX/sizeof(*m->base) || m->tree_count>SIZE_MAX/sizeof(*m->trees)) return GF_OVERFLOW;
    if ((m->classes==0 && m->outputs!=1) || (m->classes==1) ||
        (m->classes==2 && m->outputs!=1) || (m->classes>2 && m->outputs!=m->classes)) return GF_DIMENSION_MISMATCH;
    if ((m->loss!=GF_GBDT_SQUARED_ERROR && m->loss!=GF_GBDT_QUANTILE) ||
        (m->loss==GF_GBDT_SQUARED_ERROR && m->quantile_alpha!=0) ||
        (m->loss==GF_GBDT_QUANTILE && (m->classes!=0 || !isfinite(m->quantile_alpha) ||
                                       m->quantile_alpha<=0 || m->quantile_alpha>=1))) return GF_INVALID_ARGUMENT;
    for (i=0;i<m->outputs;++i) if (!isfinite(m->base[i])) return GF_INVALID_ARGUMENT;
    return GF_OK;
}
gf_status gf_gbdt_validate(const gf_gbdt *m, unsigned char *colors,
                            gf_tree_frame *stack, size_t capacity) {
    size_t i,j; gf_status status=shape(m);
    if (status!=GF_OK) return status;
    if (m->tree_count && (!colors || !stack)) return GF_INVALID_ARGUMENT;
    for (i=0;i<m->tree_count;++i) {
        const gf_tree *t=&m->trees[i];
        if (!t->nodes || !t->node_count || t->node_count>UINT32_MAX ||
            (t->category_count && !t->categories)) return GF_INVALID_FORMAT;
        if (t->node_count>SIZE_MAX/sizeof(*t->nodes) || t->node_count>SIZE_MAX/sizeof(*stack) ||
            t->category_count>SIZE_MAX/sizeof(*t->categories)) return GF_OVERFLOW;
        if (capacity<t->node_count) return GF_BUFFER_TOO_SMALL;
        for (j=0;j<t->node_count;++j) {
            const gf_tree_node *n=&t->nodes[j]; size_t c;
            if (!isfinite(n->gain) || n->gain<0 || !isfinite(n->cover) || n->cover<0) return GF_INVALID_FORMAT;
            if (n->feature==GF_TREE_LEAF) { if (!isfinite(n->value)) return GF_INVALID_FORMAT; continue; }
            if (n->feature>=m->inputs || n->left>=t->node_count || n->right>=t->node_count ||
                !isfinite(n->threshold) || (n->missing_left!=0 && n->missing_left!=1) ||
                (n->categorical!=0 && n->categorical!=1) || n->category_offset>t->category_count ||
                n->category_count>t->category_count-n->category_offset || (!n->categorical && n->category_count))
                return GF_INVALID_FORMAT;
            for (c=1;c<n->category_count;++c)
                if (t->categories[n->category_offset+c-1]>=t->categories[n->category_offset+c]) return GF_INVALID_FORMAT;
        }
        memset(colors,0,t->node_count);
        for (j=0;j<t->node_count;++j) if (!colors[j]) {
            size_t depth=1; stack[0].node=j; stack[0].stage=0;
            while (depth) {
                gf_tree_frame *frame=&stack[depth-1]; const gf_tree_node *n=&t->nodes[frame->node];
                size_t child;
                if (!frame->stage) colors[frame->node]=1;
                if (n->feature==GF_TREE_LEAF || frame->stage==2) {
                    colors[frame->node]=2; --depth; continue;
                }
                child=frame->stage++?n->right:n->left;
                if (colors[child]==1) return GF_INVALID_FORMAT;
                if (!colors[child]) { stack[depth].node=child; stack[depth].stage=0; ++depth; }
            }
        }
    }
    return GF_OK;
}
static int left_for(const gf_tree *t,const gf_tree_node *n,double x) {
    size_t lo,hi;
    if (isnan(x)) return n->missing_left;
    if (!n->categorical) return x<=n->threshold;
    if (!isfinite(x) || x<(double)INT32_MIN || x>(double)INT32_MAX || trunc(x)!=x) return 0;
    lo=n->category_offset; hi=lo+n->category_count;
    while (lo<hi) { size_t mid=lo+(hi-lo)/2; if ((double)t->categories[mid]<x) lo=mid+1; else hi=mid; }
    return lo<n->category_offset+n->category_count && (double)t->categories[lo]==x;
}
gf_status gf_gbdt_scores(const gf_gbdt *m,const double *input,size_t ni,double *output,size_t no) {
    size_t i; gf_status status=shape(m);
    if (status!=GF_OK) return status;
    if (!input || !output) return GF_INVALID_ARGUMENT;
    if (ni!=m->inputs || no!=m->outputs) return GF_DIMENSION_MISMATCH;
    memcpy(output,m->base,no*sizeof(*output));
    for (i=0;i<m->tree_count;++i) {
        const gf_tree *t=&m->trees[i]; const gf_tree_node *nodes=t->nodes,*n; size_t node=0,steps=0,count=t->node_count,slot=no>1?i%no:0;
        if (!nodes || !count) return GF_INVALID_FORMAT;
        for (n=nodes;n->feature!=GF_TREE_LEAF;n=nodes+node) {
            double x;
            if (n->feature>=ni || steps++>=count) return GF_INVALID_FORMAT;
            x=input[n->feature];
            if (!n->categorical) node=(x<=n->threshold)|((x!=x)&n->missing_left)?n->left:n->right; /* no branch to mispredict */
            else {
                if (n->category_offset>t->category_count || n->category_count>t->category_count-n->category_offset ||
                    (n->category_count && !t->categories)) return GF_INVALID_FORMAT;
                node=left_for(t,n,x)?n->left:n->right;
            }
            if (node>=count) return GF_INVALID_FORMAT;
        }
        output[slot]+=n->value;
    }
    for (i=0;i<no;++i) if (!isfinite(output[i])) return GF_OVERFLOW;
    return GF_OK;
}
gf_status gf_gbdt_probabilities(const gf_gbdt *m,const double *input,size_t ni,double *output,size_t no) {
    size_t i; double max,sum=0; gf_status status=shape(m);
    if (status!=GF_OK) return status;
    if (m->classes<2 || !output) return GF_INVALID_ARGUMENT;
    if (no!=m->classes) return GF_DIMENSION_MISMATCH;
    if (m->classes==2) {
        double score,p;
        status=gf_gbdt_scores(m,input,ni,&score,1); if (status!=GF_OK) return status;
        if (score>=0) p=1/(1+exp(-score)); else { double e=exp(score); p=e/(1+e); }
        output[0]=1-p; output[1]=p; return GF_OK;
    }
    status=gf_gbdt_scores(m,input,ni,output,no); if (status!=GF_OK) return status;
    max=output[0]; for (i=1;i<no;++i) if (output[i]>max) max=output[i];
    for (i=0;i<no;++i) { output[i]=exp(output[i]-max); sum+=output[i]; }
    for (i=0;i<no;++i) output[i]/=sum;
    return GF_OK;
}
gf_status gf_gbdt_importance(const gf_gbdt *m,gf_gbdt_feature_gain *output,size_t count) {
    size_t i,j; double total=0; gf_status status=shape(m);
    if (status!=GF_OK) return status;
    if (!output) return GF_INVALID_ARGUMENT;
    if (count!=m->inputs) return GF_DIMENSION_MISMATCH;
    if (count>SIZE_MAX/sizeof(*output)) return GF_OVERFLOW;
    for (i=0;i<count;++i) { output[i].feature=i; output[i].gain=0; output[i].share=0; }
    for (i=0;i<m->tree_count;++i) {
        const gf_tree *t=&m->trees[i];
        if (!t->nodes || !t->node_count) return GF_INVALID_FORMAT;
        for (j=0;j<t->node_count;++j) {
            const gf_tree_node *n=&t->nodes[j];
            if (n->feature==GF_TREE_LEAF) continue;
            if (n->feature>=count || !isfinite(n->gain) || n->gain<0) return GF_INVALID_FORMAT;
            output[n->feature].gain+=n->gain; total+=n->gain;
            if (!isfinite(output[n->feature].gain) || !isfinite(total)) return GF_OVERFLOW;
        }
    }
    for (i=0;i<count;++i) if (total>0) output[i].share=output[i].gain/total;
    for (i=1;i<count;++i) {
        gf_gbdt_feature_gain item=output[i]; j=i;
        while (j && output[j-1].gain<item.gain) { output[j]=output[j-1]; --j; }
        output[j]=item;
    }
    return GF_OK;
}
