/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/onnx.h"
#include <float.h>
#include <math.h>
#include <string.h>

typedef char gf_onnx_binary32[(sizeof(float)==4 && FLT_RADIX==2 && FLT_MANT_DIG==24 && FLT_MAX_EXP==128)?1:-1];
typedef struct { unsigned char *data; size_t length; } pb_writer;
typedef gf_status (*pb_encode)(pb_writer *,const void *);
static gf_status raw(pb_writer *w,const void *data,size_t size) {
    if (size>SIZE_MAX-w->length) return GF_OVERFLOW;
    if (w->data && size) memcpy(w->data+w->length,data,size);
    w->length+=size; return GF_OK;
}
static gf_status vint(pb_writer *w,uint64_t value) {
    unsigned char bytes[10]; size_t n=0;
    do { bytes[n]=(unsigned char)(value&127); value>>=7; if (value) bytes[n]|=128; ++n; } while (value);
    return raw(w,bytes,n);
}
static gf_status key(pb_writer *w,unsigned field,unsigned wire) { return vint(w,((uint64_t)field<<3)|wire); }
static gf_status field_uint(pb_writer *w,unsigned field,uint64_t value) {
    gf_status s=key(w,field,0); return s==GF_OK?vint(w,value):s;
}
static gf_status field_bytes(pb_writer *w,unsigned field,const void *data,size_t n) {
    gf_status s=key(w,field,2); if (s!=GF_OK) return s;
    s=vint(w,(uint64_t)n); return s==GF_OK?raw(w,data,n):s;
}
static gf_status field_string(pb_writer *w,unsigned field,const char *s) { return field_bytes(w,field,s,strlen(s)); }
static gf_status field_message(pb_writer *w,unsigned field,pb_encode encode,const void *context) {
    pb_writer measure={NULL,0}; gf_status s=encode(&measure,context);
    if (s!=GF_OK) return s;
    s=key(w,field,2); if (s!=GF_OK) return s;
    s=vint(w,(uint64_t)measure.length); if (s!=GF_OK) return s;
    return encode(w,context);
}
static gf_status indexed(char *out,size_t cap,const char *prefix,size_t index) {
    char digits[3*sizeof(size_t)+1]; size_t n=0,p=strlen(prefix),i;
    do { digits[n++]=(char)('0'+index%10); index/=10; } while (index);
    if (p>=cap || n>=cap-p) return GF_OVERFLOW;
    memcpy(out,prefix,p);
    for (i=0;i<n;++i) out[p+i]=digits[n-1-i];
    out[p+n]='\0'; return GF_OK;
}
typedef struct { const char *name; uint64_t value; } pb_int_attr;
static gf_status int_attribute(pb_writer *w,const void *arg) {
    const pb_int_attr *a=(const pb_int_attr *)arg; gf_status s;
    s=field_string(w,1,a->name); if (s!=GF_OK) return s;
    s=field_uint(w,3,a->value); if (s!=GF_OK) return s;
    return field_uint(w,20,2);
}
typedef struct { const char *op,*input,*input2,*input3,*output; int trans_b; } pb_node;
static gf_status encode_node(pb_writer *w,const void *arg) {
    const pb_node *n=(const pb_node *)arg; gf_status s;
    s=field_string(w,1,n->input); if (s!=GF_OK) return s;
    if (n->input2) { s=field_string(w,1,n->input2); if (s!=GF_OK) return s; }
    if (n->input3) { s=field_string(w,1,n->input3); if (s!=GF_OK) return s; }
    s=field_string(w,2,n->output); if (s!=GF_OK) return s;
    s=field_string(w,4,n->op); if (s!=GF_OK) return s;
    if (n->trans_b) { pb_int_attr a={"transB",1}; return field_message(w,5,int_attribute,&a); }
    return GF_OK;
}
typedef struct { const char *name; const double *values; size_t n,dim1,dim2; } pb_tensor;
static gf_status encode_tensor(pb_writer *w,const void *arg) {
    const pb_tensor *t=(const pb_tensor *)arg; gf_status s; size_t i;
    /* The dimensions field may be emitted unpacked (protobuf repeated int64). */
    s=field_uint(w,1,(uint64_t)t->dim1); if (s!=GF_OK) return s;
    if (t->dim2) { s=field_uint(w,1,(uint64_t)t->dim2); if (s!=GF_OK) return s; }
    s=field_uint(w,2,1); if (s!=GF_OK) return s;
    if (t->n>SIZE_MAX/4) return GF_OVERFLOW;
    s=key(w,4,2); if (s!=GF_OK) return s;
    s=vint(w,(uint64_t)(t->n*4)); if (s!=GF_OK) return s;
    for (i=0;i<t->n;++i) {
        float value; uint32_t bits; unsigned char le[4];
        if (!isfinite(t->values[i]) || fabs(t->values[i])>FLT_MAX) return GF_INVALID_ARGUMENT;
        value=(float)t->values[i]; memcpy(&bits,&value,4);
        le[0]=(unsigned char)bits; le[1]=(unsigned char)(bits>>8); le[2]=(unsigned char)(bits>>16); le[3]=(unsigned char)(bits>>24);
        s=raw(w,le,4); if (s!=GF_OK) return s;
    }
    return field_string(w,8,t->name);
}
typedef struct { size_t width; int batch; } pb_dimension;
static gf_status encode_dimension(pb_writer *w,const void *arg) {
    const pb_dimension *d=(const pb_dimension *)arg;
    return d->batch?field_string(w,2,"N"):field_uint(w,1,(uint64_t)d->width);
}
static gf_status encode_shape(pb_writer *w,const void *arg) {
    const pb_dimension *width=(const pb_dimension *)arg; pb_dimension batch={0,1}; gf_status s;
    s=field_message(w,1,encode_dimension,&batch); return s==GF_OK?field_message(w,1,encode_dimension,width):s;
}
static gf_status encode_tensor_type(pb_writer *w,const void *arg) {
    gf_status s=field_uint(w,1,1); return s==GF_OK?field_message(w,2,encode_shape,arg):s;
}
static gf_status encode_type(pb_writer *w,const void *arg) { return field_message(w,1,encode_tensor_type,arg); }
typedef struct { const char *name; pb_dimension width; } pb_value;
static gf_status encode_value(pb_writer *w,const void *arg) {
    const pb_value *v=(const pb_value *)arg; gf_status s=field_string(w,1,v->name);
    return s==GF_OK?field_message(w,2,encode_type,&v->width):s;
}
static gf_status emit_nodes(pb_writer *w,const gf_dense_network *net) {
    static const char *const activations[]={"Sigmoid","Tanh","Relu","Identity","Softmax"};
    size_t i; gf_status s; char previous[32]="input";
    for (i=0;i<net->count;++i) {
        const gf_dense_layer *l=net->layers+i; char a[32],v[32],b[32],weight[32],gain[32],shift[32],normalized[32];
        pb_node node;
        s=indexed(a,sizeof a,"affine_",i); if (s!=GF_OK) return s;
        s=indexed(v,sizeof v,"layer_",i); if (s!=GF_OK) return s;
        s=indexed(b,sizeof b,"bias_",i); if (s!=GF_OK) return s;
        s=indexed(weight,sizeof weight,"weight_",i); if (s!=GF_OK) return s;
        node.op="Gemm"; node.input=previous; node.input2=weight; node.input3=b; node.output=a; node.trans_b=1;
        s=field_message(w,1,encode_node,&node); if (s!=GF_OK) return s;
        if (l->gain) {
            s=indexed(gain,sizeof gain,"gain_",i); if (s!=GF_OK) return s;
            s=indexed(shift,sizeof shift,"shift_",i); if (s!=GF_OK) return s;
            s=indexed(normalized,sizeof normalized,"normalized_",i); if (s!=GF_OK) return s;
            node.op="LayerNormalization"; node.input=a; node.input2=gain; node.input3=shift; node.output=normalized; node.trans_b=0;
            s=field_message(w,1,encode_node,&node); if (s!=GF_OK) return s;
        }
        node.op=activations[l->activation]; node.input=l->gain?normalized:a; node.input2=NULL; node.input3=NULL;
        node.output=v; node.trans_b=0; s=field_message(w,1,encode_node,&node); if (s!=GF_OK) return s;
        memcpy(previous,v,strlen(v)+1);
    }
    { pb_node n={"Identity",previous,NULL,NULL,"output",0}; return field_message(w,1,encode_node,&n); }
}
static gf_status emit_tensors(pb_writer *w,const gf_dense_network *net) {
    size_t i; gf_status s;
    for (i=0;i<net->count;++i) {
        const gf_dense_layer *l=net->layers+i; char name[32]; pb_tensor tensor;
        s=indexed(name,sizeof name,"weight_",i); if (s!=GF_OK) return s;
        tensor.name=name; tensor.values=l->weights; tensor.n=l->inputs*l->outputs; tensor.dim1=l->outputs; tensor.dim2=l->inputs;
        s=field_message(w,5,encode_tensor,&tensor); if (s!=GF_OK) return s;
        s=indexed(name,sizeof name,"bias_",i); if (s!=GF_OK) return s;
        tensor.values=l->biases; tensor.n=l->outputs; tensor.dim1=l->outputs; tensor.dim2=0;
        s=field_message(w,5,encode_tensor,&tensor); if (s!=GF_OK) return s;
        if (l->gain) {
            s=indexed(name,sizeof name,"gain_",i); if (s!=GF_OK) return s;
            tensor.values=l->gain; s=field_message(w,5,encode_tensor,&tensor); if (s!=GF_OK) return s;
            s=indexed(name,sizeof name,"shift_",i); if (s!=GF_OK) return s;
            tensor.values=l->shift; s=field_message(w,5,encode_tensor,&tensor); if (s!=GF_OK) return s;
        }
    }
    return GF_OK;
}
static gf_status encode_graph(pb_writer *w,const void *arg) {
    const gf_dense_network *net=(const gf_dense_network *)arg; gf_status s;
    pb_value input={"input",{net->layers[0].inputs,0}},output={"output",{net->layers[net->count-1].outputs,0}};
    s=emit_nodes(w,net); if (s!=GF_OK) return s;
    s=field_string(w,2,"gofast-ml"); if (s!=GF_OK) return s;
    s=emit_tensors(w,net); if (s!=GF_OK) return s;
    s=field_message(w,11,encode_value,&input); if (s!=GF_OK) return s;
    return field_message(w,12,encode_value,&output);
}
static gf_status encode_opset(pb_writer *w,const void *arg) {
    gf_status s; (void)arg; s=field_string(w,1,""); return s==GF_OK?field_uint(w,2,17):s;
}
static gf_status encode_metadata(pb_writer *w,const void *arg) {
    gf_status s; (void)arg;
    s=field_string(w,1,"gofast-ml"); return s==GF_OK?field_string(w,2,"network"):s;
}
static gf_status encode_model(pb_writer *w,const void *arg) {
    const gf_dense_network *net=(const gf_dense_network *)arg; size_t pred,train,i; gf_status s;
    s=gf_dense_requirements(net,&pred,&train); if (s!=GF_OK) return s;
    for (i=0;i<net->count;++i) if ((uint64_t)net->layers[i].inputs>INT64_MAX || (uint64_t)net->layers[i].outputs>INT64_MAX) return GF_OVERFLOW;
    s=field_uint(w,1,8); if (s!=GF_OK) return s;
    s=field_string(w,2,"gofast-ml"); if (s!=GF_OK) return s;
    s=field_message(w,8,encode_opset,NULL); if (s!=GF_OK) return s;
    s=field_message(w,7,encode_graph,net); if (s!=GF_OK) return s;
    return field_message(w,14,encode_metadata,NULL);
}
gf_status gf_onnx_dense_size(const gf_dense_network *net,size_t *size) {
    pb_writer w={NULL,0}; gf_status status;
    if (!size) return GF_INVALID_ARGUMENT;
    status=encode_model(&w,net); if (status!=GF_OK) return status; *size=w.length; return GF_OK;
}
gf_status gf_onnx_dense_write(const gf_dense_network *net,void *output,size_t capacity,size_t *written) {
    pb_writer w; size_t size; gf_status status;
    if (!output || !written) return GF_INVALID_ARGUMENT;
    status=gf_onnx_dense_size(net,&size); if (status!=GF_OK) return status;
    if (capacity<size) return GF_BUFFER_TOO_SMALL;
    w.data=(unsigned char *)output; w.length=0; status=encode_model(&w,net); if (status!=GF_OK) return status;
    *written=w.length; return GF_OK;
}

static gf_dense_network linear_network(gf_dense_layer *layer,const double *weights,const double *biases,
                                        size_t inputs,size_t outputs,gf_activation activation) {
    gf_dense_network network;
    layer->inputs=inputs; layer->outputs=outputs;
    /* The encoder reads the arrays and never modifies them. */
    layer->weights=(double *)weights; layer->biases=(double *)biases; layer->activation=activation;
    layer->gain=NULL; layer->shift=NULL; network.layers=layer; network.count=1; return network;
}
gf_status gf_onnx_linear_size(const double *weights,size_t features,double bias,size_t *size) {
    gf_dense_layer layer; gf_dense_network network=linear_network(&layer,weights,&bias,features,1,GF_LINEAR);
    return gf_onnx_dense_size(&network,size);
}
gf_status gf_onnx_linear_write(const double *weights,size_t features,double bias,void *output,size_t capacity,size_t *written) {
    gf_dense_layer layer; gf_dense_network network=linear_network(&layer,weights,&bias,features,1,GF_LINEAR);
    return gf_onnx_dense_write(&network,output,capacity,written);
}
gf_status gf_onnx_logistic_size(const double *weights,const double *biases,size_t classes,size_t features,size_t *size) {
    gf_dense_layer layer; gf_dense_network network;
    if (classes<2) return GF_INVALID_ARGUMENT;
    network=linear_network(&layer,weights,biases,features,classes,GF_SOFTMAX); return gf_onnx_dense_size(&network,size);
}
gf_status gf_onnx_logistic_write(const double *weights,const double *biases,size_t classes,size_t features,
                                   void *output,size_t capacity,size_t *written) {
    gf_dense_layer layer; gf_dense_network network;
    if (classes<2) return GF_INVALID_ARGUMENT;
    network=linear_network(&layer,weights,biases,features,classes,GF_SOFTMAX); return gf_onnx_dense_write(&network,output,capacity,written);
}

gf_status gf_onnx_batch_network_size(const gf_batch_network *net,gf_dense_layer *layers,size_t layer_capacity,
                                       double *parameters,size_t parameter_capacity,size_t *size) {
    gf_dense_network folded; gf_status status;
    if (!size) return GF_INVALID_ARGUMENT;
    status=gf_batch_network_fold(net,&folded,layers,layer_capacity,parameters,parameter_capacity);
    if (status!=GF_OK) return status;
    return gf_onnx_dense_size(&folded,size);
}
gf_status gf_onnx_batch_network_write(const gf_batch_network *net,gf_dense_layer *layers,size_t layer_capacity,
                                        double *parameters,size_t parameter_capacity,void *output,size_t capacity,size_t *written) {
    gf_dense_network folded; gf_status status;
    if (!output || !written) return GF_INVALID_ARGUMENT;
    status=gf_batch_network_fold(net,&folded,layers,layer_capacity,parameters,parameter_capacity);
    if (status!=GF_OK) return status;
    return gf_onnx_dense_write(&folded,output,capacity,written);
}

typedef enum {
    A_TREE_IDS,A_NODE_IDS,A_FEATURE_IDS,A_MODES,A_VALUES,A_TRUE_IDS,A_FALSE_IDS,A_MISSING,
    A_TARGET_TREE,A_TARGET_NODE,A_TARGET_ID,A_TARGET_WEIGHT,A_TARGET_COUNT,A_BASE,A_AGGREGATE,A_POST
} tree_attribute_kind;
typedef struct { const gf_gbdt *model; tree_attribute_kind kind; } tree_attribute;
static gf_status field_float(pb_writer *w,unsigned field,double value) {
    float f; uint32_t bits; unsigned char bytes[4]; gf_status status;
    if (!isfinite(value) || fabs(value)>FLT_MAX) return GF_INVALID_ARGUMENT;
    f=(float)value; memcpy(&bits,&f,4);
    bytes[0]=(unsigned char)bits; bytes[1]=(unsigned char)(bits>>8); bytes[2]=(unsigned char)(bits>>16); bytes[3]=(unsigned char)(bits>>24);
    status=key(w,field,5); return status==GF_OK?raw(w,bytes,4):status;
}
static gf_status encode_tree_attribute(pb_writer *w,const void *arg) {
    static const char *const names[]={"nodes_treeids","nodes_nodeids","nodes_featureids","nodes_modes","nodes_values",
        "nodes_truenodeids","nodes_falsenodeids","nodes_missing_value_tracks_true","target_treeids","target_nodeids",
        "target_ids","target_weights","n_targets","base_values","aggregate_function","post_transform"};
    const tree_attribute *a=(const tree_attribute *)arg; const gf_gbdt *model=a->model; size_t t,j; unsigned kind=7; gf_status status;
    status=field_string(w,1,names[a->kind]); if (status!=GF_OK) return status;
    if (a->kind==A_TARGET_COUNT) { status=field_uint(w,3,model->outputs); kind=2; }
    else if (a->kind==A_AGGREGATE || a->kind==A_POST) {
        status=field_string(w,4,a->kind==A_AGGREGATE?"SUM":"NONE"); kind=3;
    } else if (a->kind==A_BASE) {
        kind=6;
        for (j=0;j<model->outputs;++j) { status=field_float(w,7,model->base[j]); if (status!=GF_OK) return status; }
    } else {
        if (a->kind==A_MODES) kind=8;
        else if (a->kind==A_VALUES || a->kind==A_TARGET_WEIGHT) kind=6;
        for (t=0;t<model->tree_count;++t) {
            const gf_tree *tree=model->trees+t;
            for (j=0;j<tree->node_count;++j) {
                const gf_tree_node *node=tree->nodes+j; int leaf=node->feature==GF_TREE_LEAF; uint64_t value=0;
                if (a->kind>=A_TARGET_TREE && a->kind<=A_TARGET_WEIGHT && !leaf) continue;
                switch (a->kind) {
                case A_TREE_IDS: case A_TARGET_TREE: value=t; break;
                case A_NODE_IDS: case A_TARGET_NODE: value=j; break;
                case A_FEATURE_IDS: value=leaf?0:node->feature; break;
                case A_TRUE_IDS: value=leaf?0:node->left; break;
                case A_FALSE_IDS: value=leaf?0:node->right; break;
                case A_MISSING: value=leaf?0:(uint64_t)node->missing_left; break;
                case A_TARGET_ID: value=t%model->outputs; break;
                case A_MODES:
                    status=field_string(w,9,leaf?"LEAF":"BRANCH_LEQ"); if (status!=GF_OK) return status; continue;
                case A_VALUES:
                    status=field_float(w,7,leaf?0:node->threshold); if (status!=GF_OK) return status; continue;
                case A_TARGET_WEIGHT:
                    status=field_float(w,7,node->value); if (status!=GF_OK) return status; continue;
                default: return GF_INVALID_ARGUMENT;
                }
                status=field_uint(w,8,value); if (status!=GF_OK) return status;
            }
        }
        status=GF_OK;
    }
    if (status!=GF_OK) return status;
    return field_uint(w,20,kind);
}
static gf_status encode_tree_node(pb_writer *w,const void *arg) {
    const gf_gbdt *model=(const gf_gbdt *)arg; size_t i; gf_status status;
    status=field_string(w,1,"input"); if (status!=GF_OK) return status;
    status=field_string(w,2,"scores"); if (status!=GF_OK) return status;
    status=field_string(w,4,"TreeEnsembleRegressor"); if (status!=GF_OK) return status;
    for (i=A_TREE_IDS;i<=A_POST;++i) {
        tree_attribute a; a.model=model; a.kind=(tree_attribute_kind)i;
        status=field_message(w,5,encode_tree_attribute,&a); if (status!=GF_OK) return status;
    }
    return field_string(w,7,"ai.onnx.ml");
}
static gf_status encode_gbdt_graph(pb_writer *w,const void *arg) {
    const gf_gbdt *model=(const gf_gbdt *)arg; pb_value input={"input",{model->inputs,0}},output={"scores",{model->outputs,0}};
    gf_status status=field_message(w,1,encode_tree_node,model); if (status!=GF_OK) return status;
    status=field_string(w,2,"gofast-ml-gbdt"); if (status!=GF_OK) return status;
    status=field_message(w,11,encode_value,&input); if (status!=GF_OK) return status;
    return field_message(w,12,encode_value,&output);
}
static gf_status encode_ml_opset(pb_writer *w,const void *arg) {
    gf_status status; (void)arg;
    status=field_string(w,1,"ai.onnx.ml"); return status==GF_OK?field_uint(w,2,3):status;
}
static gf_status encode_tree_metadata(pb_writer *w,const void *arg) {
    gf_status status; (void)arg;
    status=field_string(w,1,"gofast-ml"); return status==GF_OK?field_string(w,2,"gbdt"):status;
}
static gf_status validate_gbdt_model(const gf_gbdt *model) {
    size_t i,j;
    if (!model || !model->inputs || !model->outputs || !model->base || !model->tree_count || !model->trees ||
        model->tree_count%model->outputs || (uint64_t)model->inputs>INT64_MAX || (uint64_t)model->outputs>INT64_MAX || (uint64_t)model->tree_count>INT64_MAX ||
        (model->classes==0 && model->outputs!=1) || model->classes==1 ||
        (model->classes==2 && model->outputs!=1) || (model->classes>2 && model->outputs!=model->classes)) return GF_INVALID_ARGUMENT;
    for (i=0;i<model->outputs;++i) if (!isfinite(model->base[i]) || fabs(model->base[i])>FLT_MAX) return GF_INVALID_ARGUMENT;
    for (i=0;i<model->tree_count;++i) {
        const gf_tree *tree=model->trees+i;
        if (!tree->nodes || !tree->node_count || (uint64_t)tree->node_count>INT64_MAX) return GF_INVALID_FORMAT;
        for (j=0;j<tree->node_count;++j) {
            const gf_tree_node *node=tree->nodes+j;
            if (node->feature==GF_TREE_LEAF) { if (!isfinite(node->value) || fabs(node->value)>FLT_MAX) return GF_INVALID_FORMAT; }
            else if (node->feature>=model->inputs || node->left>=tree->node_count || node->right>=tree->node_count ||
                     node->categorical || node->category_count || !isfinite(node->threshold) || fabs(node->threshold)>FLT_MAX ||
                     (node->missing_left!=0 && node->missing_left!=1)) return GF_INVALID_FORMAT;
        }
    }
    return GF_OK;
}
static gf_status encode_gbdt_model(pb_writer *w,const void *arg) {
    const gf_gbdt *model=(const gf_gbdt *)arg; gf_status status=validate_gbdt_model(model);
    if (status!=GF_OK) return status;
    status=field_uint(w,1,8); if (status!=GF_OK) return status;
    status=field_string(w,2,"gofast-ml"); if (status!=GF_OK) return status;
    status=field_message(w,8,encode_opset,NULL); if (status!=GF_OK) return status;
    status=field_message(w,8,encode_ml_opset,NULL); if (status!=GF_OK) return status;
    status=field_message(w,7,encode_gbdt_graph,model); if (status!=GF_OK) return status;
    return field_message(w,14,encode_tree_metadata,NULL);
}
gf_status gf_onnx_gbdt_size(const gf_gbdt *model,size_t *size) {
    pb_writer w={NULL,0}; gf_status status;
    if (!size) return GF_INVALID_ARGUMENT;
    status=encode_gbdt_model(&w,model); if (status!=GF_OK) return status;
    *size=w.length; return GF_OK;
}
gf_status gf_onnx_gbdt_write(const gf_gbdt *model,void *output,size_t capacity,size_t *written) {
    pb_writer w; size_t size; gf_status status;
    if (!output || !written) return GF_INVALID_ARGUMENT;
    status=gf_onnx_gbdt_size(model,&size); if (status!=GF_OK) return status;
    if (capacity<size) return GF_BUFFER_TOO_SMALL;
    w.data=(unsigned char *)output; w.length=0; status=encode_gbdt_model(&w,model); if (status!=GF_OK) return status;
    *written=w.length; return GF_OK;
}

typedef struct { const char *name; int element; size_t width; } onnx_output_info;
static gf_status encode_output_shape(pb_writer *w,const void *arg) {
    const onnx_output_info *info=(const onnx_output_info *)arg; pb_dimension dim={0,1}; gf_status status;
    status=field_message(w,1,encode_dimension,&dim); if (status!=GF_OK) return status;
    if (info->width) { dim.width=info->width; dim.batch=0; return field_message(w,1,encode_dimension,&dim); }
    return GF_OK;
}
static gf_status encode_output_tensor_type(pb_writer *w,const void *arg) {
    const onnx_output_info *info=(const onnx_output_info *)arg; gf_status status=field_uint(w,1,(uint64_t)info->element);
    return status==GF_OK?field_message(w,2,encode_output_shape,info):status;
}
static gf_status encode_output_type(pb_writer *w,const void *arg) { return field_message(w,1,encode_output_tensor_type,arg); }
static gf_status encode_output_info(pb_writer *w,const void *arg) {
    const onnx_output_info *info=(const onnx_output_info *)arg; gf_status status=field_string(w,1,info->name);
    return status==GF_OK?field_message(w,2,encode_output_type,info):status;
}
typedef struct { const char *op,*input,*input2,*output; int axis,keepdims; } classification_node;
static gf_status encode_classification_node(pb_writer *w,const void *arg) {
    const classification_node *node=(const classification_node *)arg; gf_status status; pb_int_attr a;
    status=field_string(w,1,node->input); if (status!=GF_OK) return status;
    if (node->input2) { status=field_string(w,1,node->input2); if (status!=GF_OK) return status; }
    status=field_string(w,2,node->output); if (status!=GF_OK) return status;
    status=field_string(w,4,node->op); if (status!=GF_OK) return status;
    if (node->axis) {
        a.name="axis"; a.value=1; status=field_message(w,5,int_attribute,&a); if (status!=GF_OK) return status;
    }
    if (node->keepdims) {
        a.name="keepdims"; a.value=0; status=field_message(w,5,int_attribute,&a); if (status!=GF_OK) return status;
    }
    return GF_OK;
}
static gf_status encode_gbdt_classification_graph(pb_writer *w,const void *arg) {
    const gf_gbdt *model=(const gf_gbdt *)arg; gf_status status; classification_node node;
    onnx_output_info probabilities={"probabilities",1,model->classes},label={"label",7,0};
    pb_value input={"input",{model->inputs,0}};
    status=field_message(w,1,encode_tree_node,model); if (status!=GF_OK) return status;
    if (model->classes==2) {
        double one=1; pb_tensor constant={"one",&one,1,1,0};
        node.op="Sigmoid"; node.input="scores"; node.input2=NULL; node.output="positive"; node.axis=0; node.keepdims=0;
        status=field_message(w,1,encode_classification_node,&node); if (status!=GF_OK) return status;
        node.op="Sub"; node.input="one"; node.input2="positive"; node.output="negative";
        status=field_message(w,1,encode_classification_node,&node); if (status!=GF_OK) return status;
        node.op="Concat"; node.input="negative"; node.input2="positive"; node.output="probabilities"; node.axis=1;
        status=field_message(w,1,encode_classification_node,&node); if (status!=GF_OK) return status;
        status=field_message(w,5,encode_tensor,&constant); if (status!=GF_OK) return status;
    } else {
        node.op="Softmax"; node.input="scores"; node.input2=NULL; node.output="probabilities"; node.axis=1; node.keepdims=0;
        status=field_message(w,1,encode_classification_node,&node); if (status!=GF_OK) return status;
    }
    node.op="ArgMax"; node.input="probabilities"; node.input2=NULL; node.output="label"; node.axis=1; node.keepdims=1;
    status=field_message(w,1,encode_classification_node,&node); if (status!=GF_OK) return status;
    status=field_string(w,2,"gofast-ml-gbdt-classification"); if (status!=GF_OK) return status;
    status=field_message(w,11,encode_value,&input); if (status!=GF_OK) return status;
    status=field_message(w,12,encode_output_info,&probabilities); if (status!=GF_OK) return status;
    return field_message(w,12,encode_output_info,&label);
}
static gf_status encode_gbdt_classification_model(pb_writer *w,const void *arg) {
    const gf_gbdt *model=(const gf_gbdt *)arg; gf_status status;
    if (!model || model->classes<2) return GF_INVALID_ARGUMENT;
    status=validate_gbdt_model(model); if (status!=GF_OK) return status;
    status=field_uint(w,1,8); if (status!=GF_OK) return status;
    status=field_string(w,2,"gofast-ml"); if (status!=GF_OK) return status;
    status=field_message(w,8,encode_opset,NULL); if (status!=GF_OK) return status;
    status=field_message(w,8,encode_ml_opset,NULL); if (status!=GF_OK) return status;
    status=field_message(w,7,encode_gbdt_classification_graph,model); if (status!=GF_OK) return status;
    return field_message(w,14,encode_tree_metadata,NULL);
}
gf_status gf_onnx_gbdt_probabilities_size(const gf_gbdt *model,size_t *size) {
    pb_writer w={NULL,0}; gf_status status;
    if (!size) return GF_INVALID_ARGUMENT;
    status=encode_gbdt_classification_model(&w,model); if (status!=GF_OK) return status;
    *size=w.length; return GF_OK;
}
gf_status gf_onnx_gbdt_probabilities_write(const gf_gbdt *model,void *output,size_t capacity,size_t *written) {
    pb_writer w; size_t size; gf_status status;
    if (!output || !written) return GF_INVALID_ARGUMENT;
    status=gf_onnx_gbdt_probabilities_size(model,&size); if (status!=GF_OK) return status;
    if (capacity<size) return GF_BUFFER_TOO_SMALL;
    w.data=(unsigned char *)output; w.length=0; status=encode_gbdt_classification_model(&w,model);
    if (status!=GF_OK) return status;
    *written=w.length; return GF_OK;
}
