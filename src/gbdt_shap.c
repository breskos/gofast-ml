/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/gbdt.h"
#include <math.h>
#include <string.h>

gf_status gf_gbdt_shap_workspace(size_t depth,size_t *paths,size_t *frames) {
    size_t a,b,total;
    if (!paths || !frames) return GF_INVALID_ARGUMENT;
    if (depth>SIZE_MAX-2) return GF_OVERFLOW;
    a=depth+1; b=depth+2;
    if (a%2==0) a/=2; else b/=2;
    if (a>SIZE_MAX/b || a*b>SIZE_MAX/sizeof(gf_gbdt_shap_path) ||
        depth+1>SIZE_MAX/sizeof(gf_gbdt_shap_frame)) return GF_OVERFLOW;
    total=a*b; *paths=total; *frames=depth+1; return GF_OK;
}
/* Offset of the path row for a call-stack level. The workspace query has
 * already checked the triangular allocation size for this level. */
static size_t path_offset(size_t level) {
    size_t a=level,b=level+1;
    if (a%2==0) a/=2; else b/=2;
    return a*b;
}
static void extend(gf_gbdt_shap_path *path,size_t depth,double zero,double one,size_t feature) {
    size_t i; double d=(double)depth+1;
    path[depth].feature=feature; path[depth].zero=zero; path[depth].one=one; path[depth].weight=depth?0:1;
    for (i=depth;i>0;--i) {
        size_t j=i-1;
        path[j+1].weight+=one*path[j].weight*(double)(j+1)/d;
        path[j].weight=zero*path[j].weight*(double)(depth-j)/d;
    }
}
static gf_status unwind(gf_gbdt_shap_path *path,size_t depth,size_t k) {
    size_t i; double one=path[k].one,zero=path[k].zero,next=path[depth].weight,d=(double)depth+1;
    if (one==0 && zero==0) return GF_INVALID_FORMAT;
    for (i=depth;i>0;--i) {
        size_t j=i-1;
        if (one!=0) {
            double previous=path[j].weight;
            path[j].weight=next*d/((double)(j+1)*one);
            next=previous-path[j].weight*zero*(double)(depth-j)/d;
        } else path[j].weight=path[j].weight*d/(zero*(double)(depth-j));
        if (!isfinite(path[j].weight) || !isfinite(next)) return GF_OVERFLOW;
    }
    for (i=k;i<depth;++i) {
        path[i].feature=path[i+1].feature; path[i].zero=path[i+1].zero; path[i].one=path[i+1].one;
    }
    return GF_OK;
}
static gf_status unwound_sum(const gf_gbdt_shap_path *path,size_t depth,size_t k,double *out) {
    size_t i; double one=path[k].one,zero=path[k].zero,next=path[depth].weight,d=(double)depth+1,total=0;
    for (i=depth;i>0;--i) {
        size_t j=i-1;
        if (one!=0) {
            double temp=next*d/((double)(j+1)*one);
            total+=temp; next=path[j].weight-temp*zero*(double)(depth-j)/d;
        } else if (zero!=0) total+=path[j].weight/zero/((double)(depth-j)/d);
        if (!isfinite(total) || !isfinite(next)) return GF_OVERFLOW;
    }
    *out=total; return GF_OK;
}
static int goes_left(const gf_tree *tree,const gf_tree_node *node,double value) {
    size_t lo,hi;
    if (isnan(value)) return node->missing_left;
    if (!node->categorical) return value<=node->threshold;
    if (!isfinite(value) || value<(double)INT32_MIN || value>(double)INT32_MAX || trunc(value)!=value) return 0;
    lo=node->category_offset; hi=lo+node->category_count;
    while (lo<hi) { size_t mid=lo+(hi-lo)/2; if ((double)tree->categories[mid]<value) lo=mid+1; else hi=mid; }
    return lo<node->category_offset+node->category_count && (double)tree->categories[lo]==value;
}
static gf_status shap_tree(const gf_tree *tree,const double *input,size_t inputs,double *base,double *phi,
                            size_t depth_limit,gf_gbdt_shap_path *paths,gf_gbdt_shap_frame *frames) {
    size_t sp=1; gf_status status;
    if (!tree->nodes || !tree->node_count || !isfinite(tree->nodes[0].cover) || tree->nodes[0].cover<=0)
        return GF_INVALID_FORMAT;
    memset(frames,0,sizeof(*frames)); frames[0].node=0; frames[0].feature=SIZE_MAX;
    frames[0].zero=1; frames[0].one=1; frames[0].probability=1;
    while (sp) {
        gf_gbdt_shap_frame *f=frames+sp-1; const gf_tree_node *node;
        gf_gbdt_shap_path *path=paths+path_offset(sp-1);
        if (f->node>=tree->node_count || f->depth>sp-1 || f->stage>3) return GF_INVALID_FORMAT;
        node=tree->nodes+f->node;
        if (f->stage==0) {
            size_t i;
            if (sp>1 && f->depth) memcpy(path,paths+path_offset(sp-2),f->depth*sizeof(*path));
            extend(path,f->depth,f->zero,f->one,f->feature);
            for (i=0;i<=f->depth;++i) if (!isfinite(path[i].weight) || !isfinite(path[i].zero) || !isfinite(path[i].one)) return GF_OVERFLOW;
            if (node->feature==GF_TREE_LEAF) {
                if (!isfinite(node->value)) return GF_INVALID_FORMAT;
                *base+=f->probability*node->value; if (!isfinite(*base)) return GF_OVERFLOW;
                for (i=1;i<=f->depth;++i) {
                    double w,delta; size_t feature=path[i].feature;
                    if (feature>=inputs) return GF_INVALID_FORMAT;
                    status=unwound_sum(path,f->depth,i,&w); if (status!=GF_OK) return status;
                    delta=w*(path[i].one-path[i].zero)*node->value;
                    phi[feature]+=delta; if (!isfinite(phi[feature])) return GF_OVERFLOW;
                }
                --sp; continue;
            }
            if (node->feature>=inputs || node->left>=tree->node_count || node->right>=tree->node_count ||
                !isfinite(node->cover) || node->cover<=0 || node->category_offset>tree->category_count ||
                node->category_count>tree->category_count-node->category_offset ||
                (node->category_count && !tree->categories)) return GF_INVALID_FORMAT;
            if (!isfinite(tree->nodes[node->left].cover) || tree->nodes[node->left].cover<=0 ||
                !isfinite(tree->nodes[node->right].cover) || tree->nodes[node->right].cover<=0) return GF_INVALID_FORMAT;
            f->hot=goes_left(tree,node,input[node->feature])?node->left:node->right;
            f->cold=f->hot==node->left?node->right:node->left;
            f->incoming_zero=1; f->incoming_one=1;
            for (i=0;i<=f->depth;++i) if (path[i].feature==node->feature) break;
            if (i<=f->depth) {
                f->incoming_zero=path[i].zero; f->incoming_one=path[i].one;
                status=unwind(path,f->depth,i); if (status!=GF_OK) return status;
                --f->depth;
            }
            f->stage=1;
        }
        if (f->stage==1 || f->stage==2) {
            size_t child; double cover_sum,zero,one,prob;
            if (f->stage==1) { child=f->hot; one=f->incoming_one; f->stage=2; }
            else { child=f->cold; one=0; f->stage=3; }
            if (sp>depth_limit) return GF_BUFFER_TOO_SMALL;
            cover_sum=tree->nodes[node->left].cover+tree->nodes[node->right].cover;
            if (!isfinite(cover_sum) || cover_sum<=0) return GF_OVERFLOW;
            zero=f->incoming_zero*tree->nodes[child].cover/node->cover;
            prob=f->probability*(tree->nodes[child].cover/cover_sum);
            if (!isfinite(zero) || !isfinite(prob)) return GF_OVERFLOW;
            frames[sp].node=child; frames[sp].depth=f->depth+1; frames[sp].feature=node->feature;
            frames[sp].zero=zero; frames[sp].one=one; frames[sp].probability=prob; frames[sp].stage=0;
            ++sp; continue;
        }
        if (f->stage==3) { --sp; continue; }
    }
    return GF_OK;
}
gf_status gf_gbdt_contributions(const gf_gbdt *model,const double *input,size_t count,size_t output_index,
                                  double *base,double *contributions,size_t contribution_count,size_t depth_limit,
                                  gf_gbdt_shap_path *paths,size_t path_capacity,gf_gbdt_shap_frame *frames,size_t frame_capacity) {
    size_t np,nf,i; double result; gf_status status;
    if (!model || !input || !base || !contributions || !paths || !frames || !model->inputs || !model->outputs ||
        !model->base || (model->tree_count && !model->trees)) return GF_INVALID_ARGUMENT;
    if (count!=model->inputs || contribution_count!=model->inputs || output_index>=model->outputs) return GF_DIMENSION_MISMATCH;
    status=gf_gbdt_shap_workspace(depth_limit,&np,&nf); if (status!=GF_OK) return status;
    if (path_capacity<np || frame_capacity<nf) return GF_BUFFER_TOO_SMALL;
    if (model->inputs>SIZE_MAX/sizeof(*contributions)) return GF_OVERFLOW;
    result=model->base[output_index]; if (!isfinite(result)) return GF_INVALID_FORMAT;
    memset(contributions,0,model->inputs*sizeof(*contributions));
    for (i=output_index;i<model->tree_count;) {
        status=shap_tree(model->trees+i,input,count,&result,contributions,depth_limit,paths,frames);
        if (status!=GF_OK) return status;
        if (model->tree_count-i<=model->outputs) break;
        i+=model->outputs;
    }
    *base=result; return GF_OK;
}

gf_status gf_gbdt_tree_set_cover(gf_tree_node *nodes,size_t n,const int32_t *categories,size_t nc,
                                  size_t features,const double *data,size_t rows,const double *weights,
                                  double *cover,unsigned char *colors,gf_tree_frame *stack,size_t capacity) {
    size_t i,sp; double total=0,epsilon; gf_tree tree;
    if (!nodes || !n || !features || !data || !rows || !cover || !colors || !stack || (nc && !categories))
        return GF_INVALID_ARGUMENT;
    if (n>UINT32_MAX || n>SIZE_MAX/sizeof(*nodes) || n>SIZE_MAX/sizeof(*cover) ||
        n>SIZE_MAX/sizeof(*stack) || rows>SIZE_MAX/features || rows*features>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    if (capacity<n) return GF_BUFFER_TOO_SMALL;
    tree.nodes=nodes; tree.node_count=n; tree.categories=categories; tree.category_count=nc;
    memset(colors,0,n); sp=1; stack[0].node=0; stack[0].stage=0;
    while (sp) {
        gf_tree_frame *frame=stack+sp-1; const gf_tree_node *node=nodes+frame->node; size_t child;
        if (!frame->stage) {
            if (colors[frame->node]) return GF_INVALID_FORMAT;
            colors[frame->node]=1;
            if (node->feature!=GF_TREE_LEAF && (node->feature>=features || node->left>=n || node->right>=n ||
                !isfinite(node->threshold) || (node->missing_left!=0 && node->missing_left!=1) ||
                (node->categorical!=0 && node->categorical!=1) || node->category_offset>nc ||
                node->category_count>nc-node->category_offset || (!node->categorical && node->category_count))) return GF_INVALID_FORMAT;
        }
        if (node->feature==GF_TREE_LEAF || frame->stage==2) { colors[frame->node]=2; --sp; continue; }
        child=frame->stage++?node->right:node->left;
        if (colors[child] || sp>=n) return GF_INVALID_FORMAT;
        stack[sp].node=child; stack[sp].stage=0; ++sp;
    }
    for (i=0;i<n;++i) if (!colors[i]) return GF_INVALID_FORMAT;
    memset(cover,0,n*sizeof(*cover));
    for (i=0;i<rows;++i) {
        size_t node=0; double w=weights?weights[i]:1;
        if (!isfinite(w) || w<0) return GF_INVALID_ARGUMENT;
        total+=w; if (!isfinite(total)) return GF_OVERFLOW;
        while (nodes[node].feature!=GF_TREE_LEAF) {
            const gf_tree_node *split=nodes+node;
            node=goes_left(&tree,split,data[i*features+split->feature])?split->left:split->right;
        }
        cover[node]+=w; if (!isfinite(cover[node])) return GF_OVERFLOW;
    }
    if (total<=0) return GF_INVALID_ARGUMENT;
    epsilon=1e-9*total; if (epsilon<=0 || !isfinite(epsilon)) return GF_OVERFLOW;
    sp=1; stack[0].node=0; stack[0].stage=0;
    while (sp) {
        gf_tree_frame *frame=stack+sp-1; const gf_tree_node *node=nodes+frame->node;
        if (node->feature==GF_TREE_LEAF) {
            if (cover[frame->node]==0) cover[frame->node]=epsilon;
            --sp; continue;
        }
        if (frame->stage==2) {
            cover[frame->node]=cover[node->left]+cover[node->right];
            if (!isfinite(cover[frame->node])) return GF_OVERFLOW;
            --sp; continue;
        }
        stack[sp].node=frame->stage++?node->right:node->left; stack[sp].stage=0; ++sp;
    }
    for (i=0;i<n;++i) nodes[i].cover=cover[i];
    return GF_OK;
}

gf_status gf_gbdt_cover_workspace(const gf_gbdt *model,size_t *trees,size_t *total_nodes,size_t *workspace_nodes) {
    size_t i,total=0,max=0;
    if (!model || !trees || !total_nodes || !workspace_nodes || !model->inputs || !model->outputs || !model->base ||
        (model->tree_count && !model->trees)) return GF_INVALID_ARGUMENT;
    for (i=0;i<model->tree_count;++i) {
        const gf_tree *tree=model->trees+i;
        if (!tree->nodes || !tree->node_count || (tree->category_count && !tree->categories)) return GF_INVALID_FORMAT;
        if (tree->node_count>SIZE_MAX-total) return GF_OVERFLOW;
        total+=tree->node_count; if (tree->node_count>max) max=tree->node_count;
    }
    if (model->tree_count>SIZE_MAX/sizeof(gf_tree) || total>SIZE_MAX/sizeof(gf_tree_node)) return GF_OVERFLOW;
    *trees=model->tree_count; *total_nodes=total; *workspace_nodes=max; return GF_OK;
}
gf_status gf_gbdt_copy_with_cover(const gf_gbdt *source,gf_gbdt *out,const double *data,size_t rows,const double *weights,
                                   gf_tree *trees,size_t tree_capacity,gf_tree_node *nodes,size_t node_capacity,
                                   double *cover,unsigned char *colors,gf_tree_frame *stack,size_t workspace_count) {
    size_t nt,nn,need,i,used=0; gf_status status; gf_gbdt result;
    if (!out || !data || !rows) return GF_INVALID_ARGUMENT;
    status=gf_gbdt_cover_workspace(source,&nt,&nn,&need); if (status!=GF_OK) return status;
    if (nt && (!trees || !nodes || !cover || !colors || !stack)) return GF_INVALID_ARGUMENT;
    if (tree_capacity<nt || node_capacity<nn || workspace_count<need) return GF_BUFFER_TOO_SMALL;
    for (i=0;i<nt;++i) {
        const gf_tree *tree=source->trees+i;
        memcpy(nodes+used,tree->nodes,tree->node_count*sizeof(*nodes));
        status=gf_gbdt_tree_set_cover(nodes+used,tree->node_count,tree->categories,tree->category_count,
                                       source->inputs,data,rows,weights,cover,colors,stack,workspace_count);
        if (status!=GF_OK) return status;
        trees[i]=*tree; trees[i].nodes=nodes+used; used+=tree->node_count;
    }
    result=*source; result.trees=nt?trees:NULL; *out=result; return GF_OK;
}

gf_status gf_gbdt_shap_model_workspace(const gf_gbdt *model,size_t output,unsigned char *colors,
                                         gf_tree_frame *stack,size_t capacity,size_t *depth_out,
                                         size_t *paths_out,size_t *frames_out) {
    size_t i,depth=0,paths,frames; gf_status status;
    if (!model || !model->outputs || !model->inputs || !model->base || (model->tree_count && !model->trees) ||
        !depth_out || !paths_out || !frames_out) return GF_INVALID_ARGUMENT;
    if (output>=model->outputs) return GF_DIMENSION_MISMATCH;
    for (i=output;i<model->tree_count;) {
        const gf_tree *tree=model->trees+i; size_t sp=1,j;
        if (!tree->nodes || !tree->node_count || !colors || !stack) return GF_INVALID_ARGUMENT;
        if (tree->node_count>SIZE_MAX/sizeof(*stack)) return GF_OVERFLOW;
        if (capacity<tree->node_count) return GF_BUFFER_TOO_SMALL;
        memset(colors,0,tree->node_count); stack[0].node=0; stack[0].stage=0;
        while (sp) {
            gf_tree_frame *frame=stack+sp-1; const gf_tree_node *node; size_t child;
            if (frame->node>=tree->node_count) return GF_INVALID_FORMAT;
            node=tree->nodes+frame->node;
            if (!frame->stage) {
                if (colors[frame->node]) return GF_INVALID_FORMAT;
                colors[frame->node]=1;
                if (sp-1>depth) depth=sp-1;
            }
            if (node->feature==GF_TREE_LEAF || frame->stage==2) { colors[frame->node]=2; --sp; continue; }
            if (node->feature>=model->inputs || node->left>=tree->node_count || node->right>=tree->node_count) return GF_INVALID_FORMAT;
            child=frame->stage++?node->right:node->left;
            if (colors[child] || sp>=tree->node_count) return GF_INVALID_FORMAT;
            stack[sp].node=child; stack[sp].stage=0; ++sp;
        }
        for (j=0;j<tree->node_count;++j) if (!colors[j]) return GF_INVALID_FORMAT;
        if (model->tree_count-i<=model->outputs) break;
        i+=model->outputs;
    }
    status=gf_gbdt_shap_workspace(depth,&paths,&frames); if (status!=GF_OK) return status;
    *depth_out=depth; *paths_out=paths; *frames_out=frames; return GF_OK;
}
