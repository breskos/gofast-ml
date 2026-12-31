/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/persist.h"
#include "gofast/parse.h"
#include "gofast/batchnorm.h"
#include "gofast/model.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

typedef struct { const char *s; size_t length, pos; } json_reader;
static void ws(json_reader *r) {
    while (r->pos<r->length && (r->s[r->pos]==' ' || r->s[r->pos]=='\t' || r->s[r->pos]=='\r' || r->s[r->pos]=='\n')) ++r->pos;
}
static int take(json_reader *r, char ch) {
    ws(r); if (r->pos==r->length || r->s[r->pos]!=ch) return 0;
    ++r->pos; return 1;
}
static int hex(unsigned char c) {
    if (c>='0' && c<='9') return c-'0';
    if (c>='a' && c<='f') return c-'a'+10;
    if (c>='A' && c<='F') return c-'A'+10;
    return -1;
}
/* Decode ASCII escapes needed for field names; non-ASCII is represented by a
 * non-ASCII byte and therefore cannot match any recognized field/value. */
static int string(json_reader *r, char *out, size_t cap, size_t *length) {
    size_t n=0; int closed=0;
    if (!take(r,'"')) return 0;
    while (r->pos<r->length) {
        unsigned char c=(unsigned char)r->s[r->pos++];
        if (c=='"') { closed=1; break; }
        if (c<0x20) return 0;
        if (c=='\\') {
            if (r->pos==r->length) return 0;
            c=(unsigned char)r->s[r->pos++];
            if (c=='u') {
                unsigned value=0; size_t i;
                if (r->length-r->pos<4) return 0;
                for (i=0;i<4;++i) { int h=hex((unsigned char)r->s[r->pos++]); if (h<0) return 0; value=value*16+(unsigned)h; }
                c=value<128 ? (unsigned char)value : 0x80;
            } else if (c=='b') c='\b';
            else if (c=='f') c='\f';
            else if (c=='n') c='\n';
            else if (c=='r') c='\r';
            else if (c=='t') c='\t';
            else if (c!='"' && c!='\\' && c!='/') return 0;
        }
        if (out && n+1<cap) out[n]=(char)c;
        ++n;
    }
    if (!closed) return 0;
    if (out && cap) out[n<cap ? n : cap-1]='\0';
    if (length) *length=n;
    return 1;
}
static int codepoint(json_reader *r, unsigned *out) {
    size_t i; unsigned v=0;
    if (r->length-r->pos<4) return 0;
    for (i=0;i<4;++i) { int h=hex((unsigned char)r->s[r->pos++]); if (h<0) return 0; v=v*16+(unsigned)h; }
    *out=v; return 1;
}
static gf_status label_string(json_reader *r, char *out, size_t capacity, size_t *length) {
    size_t n=0; int closed=0;
    if (!take(r,'"')) return GF_INVALID_FORMAT;
    while (r->pos<r->length) {
        unsigned char c=(unsigned char)r->s[r->pos++],encoded[4]; size_t count=0,i;
        if (c=='"') { closed=1; break; }
        if (c<0x20) return GF_INVALID_FORMAT;
        if (c=='\\') {
            unsigned cp;
            if (r->pos==r->length) return GF_INVALID_FORMAT;
            c=(unsigned char)r->s[r->pos++];
            if (c=='u') {
                if (!codepoint(r,&cp)) return GF_INVALID_FORMAT;
                if (cp>=0xd800 && cp<=0xdbff) {
                    unsigned low;
                    if (r->length-r->pos<2 || r->s[r->pos]!='\\' || r->s[r->pos+1]!='u') return GF_INVALID_FORMAT;
                    r->pos+=2;
                    if (!codepoint(r,&low) || low<0xdc00 || low>0xdfff) return GF_INVALID_FORMAT;
                    cp=0x10000+((cp-0xd800)<<10)+(low-0xdc00);
                } else if (cp>=0xdc00 && cp<=0xdfff) return GF_INVALID_FORMAT;
                if (cp<0x80) encoded[count++]=(unsigned char)cp;
                else if (cp<0x800) { encoded[count++]=(unsigned char)(0xc0|(cp>>6)); encoded[count++]=(unsigned char)(0x80|(cp&63)); }
                else if (cp<0x10000) { encoded[count++]=(unsigned char)(0xe0|(cp>>12)); encoded[count++]=(unsigned char)(0x80|((cp>>6)&63)); encoded[count++]=(unsigned char)(0x80|(cp&63)); }
                else { encoded[count++]=(unsigned char)(0xf0|(cp>>18)); encoded[count++]=(unsigned char)(0x80|((cp>>12)&63)); encoded[count++]=(unsigned char)(0x80|((cp>>6)&63)); encoded[count++]=(unsigned char)(0x80|(cp&63)); }
            } else {
                if (c=='b') c='\b'; else if (c=='f') c='\f'; else if (c=='n') c='\n';
                else if (c=='r') c='\r'; else if (c=='t') c='\t';
                else if (c!='"' && c!='\\' && c!='/') return GF_INVALID_FORMAT;
                encoded[count++]=c;
            }
        } else if (c<0x80) encoded[count++]=c;
        else {
            unsigned cp; size_t extra;
            if (c>=0xc2 && c<=0xdf) { cp=c&31; extra=1; }
            else if (c>=0xe0 && c<=0xef) { cp=c&15; extra=2; }
            else if (c>=0xf0 && c<=0xf4) { cp=c&7; extra=3; }
            else return GF_INVALID_FORMAT;
            if (r->length-r->pos<extra) return GF_INVALID_FORMAT;
            encoded[count++]=c;
            for (i=0;i<extra;++i) {
                unsigned char next=(unsigned char)r->s[r->pos++];
                if ((next&0xc0)!=0x80) return GF_INVALID_FORMAT;
                encoded[count++]=next; cp=(cp<<6)|(next&63);
            }
            if ((extra==1 && cp<0x80) || (extra==2 && cp<0x800) || (extra==3 && cp<0x10000) ||
                cp>0x10ffff || (cp>=0xd800 && cp<=0xdfff)) return GF_INVALID_FORMAT;
        }
        if (n>capacity || count>capacity-n) return GF_BUFFER_TOO_SMALL;
        if (count) memcpy(out+n,encoded,count);
        n+=count;
    }
    if (!closed) return GF_INVALID_FORMAT;
    *length=n; return GF_OK;
}
static int digit(char c) { return c>='0' && c<='9'; }
static gf_status number(json_reader *r, double *value) {
    size_t start; gf_status status;
    ws(r); start=r->pos;
    if (r->pos<r->length && r->s[r->pos]=='-') ++r->pos;
    if (r->pos==r->length) return GF_INVALID_FORMAT;
    if (r->s[r->pos]=='0') ++r->pos;
    else {
        if (r->s[r->pos]<'1' || r->s[r->pos]>'9') return GF_INVALID_FORMAT;
        while (r->pos<r->length && digit(r->s[r->pos])) ++r->pos;
    }
    if (r->pos<r->length && r->s[r->pos]=='.') {
        ++r->pos; if (r->pos==r->length || !digit(r->s[r->pos])) return GF_INVALID_FORMAT;
        while (r->pos<r->length && digit(r->s[r->pos])) ++r->pos;
    }
    if (r->pos<r->length && (r->s[r->pos]=='e' || r->s[r->pos]=='E')) {
        ++r->pos;
        if (r->pos<r->length && (r->s[r->pos]=='+' || r->s[r->pos]=='-')) ++r->pos;
        if (r->pos==r->length || !digit(r->s[r->pos])) return GF_INVALID_FORMAT;
        while (r->pos<r->length && digit(r->s[r->pos])) ++r->pos;
    }
    if (!value) return GF_OK;
    status=gf_parse_float(r->s+start,r->pos-start,value);
    return status==GF_INVALID_ARGUMENT ? status : (status==GF_OK ? GF_OK : GF_INVALID_FORMAT);
}
static gf_status skip(json_reader *r, unsigned depth) {
    gf_status status; char c;
    if (depth>32) return GF_INVALID_FORMAT;
    ws(r); if (r->pos==r->length) return GF_INVALID_FORMAT;
    c=r->s[r->pos];
    if (c=='"') return string(r,NULL,0,NULL) ? GF_OK : GF_INVALID_FORMAT;
    if (c=='{' || c=='[') {
        char close=c=='{' ? '}' : ']'; ++r->pos; ws(r);
        if (take(r,close)) return GF_OK;
        for (;;) {
            if (c=='{' && (!string(r,NULL,0,NULL) || !take(r,':'))) return GF_INVALID_FORMAT;
            status=skip(r,depth+1); if (status!=GF_OK) return status;
            if (take(r,close)) return GF_OK;
            if (!take(r,',')) return GF_INVALID_FORMAT;
        }
    }
    if (c=='t' && r->length-r->pos>=4 && !memcmp(r->s+r->pos,"true",4)) { r->pos+=4; return GF_OK; }
    if (c=='f' && r->length-r->pos>=5 && !memcmp(r->s+r->pos,"false",5)) { r->pos+=5; return GF_OK; }
    if (c=='n' && r->length-r->pos>=4 && !memcmp(r->s+r->pos,"null",4)) { r->pos+=4; return GF_OK; }
    return number(r,NULL);
}
static gf_status array(json_reader *r, double *out, size_t capacity, size_t *count) {
    size_t n=0; gf_status status;
    if (!take(r,'[')) return GF_INVALID_FORMAT;
    if (take(r,']')) { *count=0; return GF_OK; }
    for (;;) {
        double value;
        status=number(r,&value); if (status!=GF_OK) return status;
        if (n==capacity) return GF_BUFFER_TOO_SMALL;
        out[n++]=value;
        if (take(r,']')) break;
        if (!take(r,',')) return GF_INVALID_FORMAT;
    }
    *count=n; return GF_OK;
}
static gf_status scaler_data(json_reader *r, gf_scale_method *method, double *offsets,
                             double *factors, size_t capacity, size_t *dims) {
    unsigned seen=0; size_t n=0,m=0,keylen; char key[32],value[32]; gf_status status;
    *method=GF_STANDARDIZE;
    if (!take(r,'{')) return GF_INVALID_FORMAT;
    if (take(r,'}')) return GF_INVALID_FORMAT;
    for (;;) {
        if (!string(r,key,sizeof key,&keylen) || !take(r,':')) return GF_INVALID_FORMAT;
        if (keylen==6 && !strcmp(key,"method")) {
            size_t len;
            if (seen&1 || !string(r,value,sizeof value,&len)) return GF_INVALID_FORMAT;
            if (len==11 && !strcmp(value,"standardize")) *method=GF_STANDARDIZE;
            else if (len==7 && !strcmp(value,"min-max")) *method=GF_MIN_MAX;
            else return GF_INVALID_FORMAT;
            seen|=1;
        } else if (keylen==6 && !strcmp(key,"offset")) {
            if (seen&2) return GF_INVALID_FORMAT;
            status=array(r,offsets,capacity,&n); if (status!=GF_OK) return status; seen|=2;
        } else if (keylen==6 && !strcmp(key,"factor")) {
            if (seen&4) return GF_INVALID_FORMAT;
            status=array(r,factors,capacity,&m); if (status!=GF_OK) return status; seen|=4;
        } else { status=skip(r,0); if (status!=GF_OK) return status; }
        if (take(r,'}')) break;
        if (!take(r,',')) return GF_INVALID_FORMAT;
    }
    if ((seen&6)!=6 || !n || n!=m) return GF_INVALID_FORMAT;
    for (m=0;m<n;++m) if (!isfinite(offsets[m]) || !isfinite(factors[m]) || factors[m]==0) return GF_INVALID_FORMAT;
    *dims=n; return GF_OK;
}
gf_status gf_scaler_json_read(const char *json, size_t length, gf_scale_method *method,
                              double *offsets, double *factors, size_t capacity, size_t *dimensions) {
    json_reader r; unsigned seen=0; size_t dims=0,keylen; char key[32],value[32];
    gf_scale_method parsed=GF_STANDARDIZE; gf_status status;
    if (!json || !method || !offsets || !factors || !dimensions) return GF_INVALID_ARGUMENT;
    r.s=json; r.length=length; r.pos=0;
    if (!take(&r,'{') || take(&r,'}')) return GF_INVALID_FORMAT;
    for (;;) {
        if (!string(&r,key,sizeof key,&keylen) || !take(&r,':')) return GF_INVALID_FORMAT;
        if (keylen==4 && !strcmp(key,"kind")) {
            size_t len;
            if (seen&1 || !string(&r,value,sizeof value,&len) || len!=6 || strcmp(value,"scaler")) return GF_INVALID_FORMAT;
            seen|=1;
        } else if (keylen==7 && !strcmp(key,"version")) {
            double version; size_t begin;
            if (seen&2) return GF_INVALID_FORMAT;
            ws(&r); begin=r.pos;
            status=number(&r,&version); if (status!=GF_OK) return status;
            if (r.pos-begin!=1 || (version!=2 && version!=3)) return GF_INVALID_FORMAT;
            seen|=2;
        } else if (keylen==4 && !strcmp(key,"data")) {
            if (seen&4) return GF_INVALID_FORMAT;
            status=scaler_data(&r,&parsed,offsets,factors,capacity,&dims); if (status!=GF_OK) return status; seen|=4;
        } else { status=skip(&r,0); if (status!=GF_OK) return status; }
        if (take(&r,'}')) break;
        if (!take(&r,',')) return GF_INVALID_FORMAT;
    }
    ws(&r); if (seen!=7 || r.pos!=r.length) return GF_INVALID_FORMAT;
    *method=parsed; *dimensions=dims; return GF_OK;
}

static gf_status positive_size(json_reader *r, size_t *out) {
    size_t begin,i; double value; gf_status status;
    ws(r); begin=r->pos; status=number(r,&value); if (status!=GF_OK) return status;
    if (value<1 || value>(double)((size_t)1<<28)) return GF_INVALID_FORMAT;
    for (i=begin;i<r->pos;++i) if (!digit(r->s[i])) return GF_INVALID_FORMAT;
    *out=(size_t)value; return GF_OK;
}
static gf_status boolean(json_reader *r, int *out) {
    ws(r);
    if (r->length-r->pos>=4 && !memcmp(r->s+r->pos,"true",4)) { r->pos+=4; *out=1; return GF_OK; }
    if (r->length-r->pos>=5 && !memcmp(r->s+r->pos,"false",5)) { r->pos+=5; *out=0; return GF_OK; }
    return GF_INVALID_FORMAT;
}
static gf_status nonnegative_size(json_reader *r, size_t *out);
typedef struct {
    gf_batchnorm state;
    size_t gain_count,shift_count,mean_count,variance_count;
    int inputs;
} json_batchnorm;
static gf_status network_batchnorm(json_reader *r,gf_network_json_storage *s,size_t *used,
                                    json_batchnorm *out) {
    unsigned seen=0; size_t keylen; char key[32]; json_batchnorm b; gf_status status;
    memset(&b,0,sizeof b);
    if (!take(r,'{') || take(r,'}')) return GF_INVALID_FORMAT;
    for (;;) {
        if (!string(r,key,sizeof key,&keylen) || !take(r,':')) return GF_INVALID_FORMAT;
        if (keylen==6 && !strcmp(key,"inputs")) {
            if (seen&1) return GF_INVALID_FORMAT;
            status=boolean(r,&b.inputs); if (status!=GF_OK) return status; seen|=1;
        } else if ((keylen==4 && !strcmp(key,"gain")) || (keylen==5 && !strcmp(key,"shift")) ||
                   (keylen==4 && !strcmp(key,"mean")) || (keylen==3 && !strcmp(key,"var"))) {
            unsigned bit=key[0]=='g'?2u:key[0]=='s'?4u:key[0]=='m'?8u:16u;
            size_t n; double *start=s->parameters+*used;
            if (seen&bit) return GF_INVALID_FORMAT;
            status=array(r,start,s->parameter_capacity-*used,&n); if (status!=GF_OK) return status;
            *used+=n; seen|=bit;
            if (bit==2) { b.state.gain=start; b.gain_count=n; }
            else if (bit==4) { b.state.shift=start; b.shift_count=n; }
            else if (bit==8) { b.state.mean=start; b.mean_count=n; }
            else { b.state.variance=start; b.variance_count=n; }
        } else if ((keylen==8 && !strcmp(key,"momentum")) || (keylen==3 && !strcmp(key,"eps")) ||
                   (keylen==5 && !strcmp(key,"r_max")) || (keylen==5 && !strcmp(key,"d_max"))) {
            unsigned bit=key[0]=='m'?32u:key[0]=='e'?64u:key[0]=='r'?128u:256u; double value;
            if (seen&bit) return GF_INVALID_FORMAT;
            status=number(r,&value); if (status!=GF_OK) return status; seen|=bit;
            if (bit==32) b.state.config.momentum=value;
            else if (bit==64) b.state.config.epsilon=value;
            else if (bit==128) b.state.config.r_max=value;
            else b.state.config.d_max=value;
        } else if ((keylen==6 && !strcmp(key,"warmup")) || (keylen==5 && !strcmp(key,"steps"))) {
            unsigned bit=key[0]=='w'?512u:1024u; size_t value;
            if (seen&bit) return GF_INVALID_FORMAT;
            status=nonnegative_size(r,&value); if (status!=GF_OK) return status; seen|=bit;
            if (bit==512) b.state.config.warmup=(uint64_t)value; else b.state.steps=(uint64_t)value;
        } else { status=skip(r,0); if (status!=GF_OK) return status; }
        if (take(r,'}')) break;
        if (!take(r,',')) return GF_INVALID_FORMAT;
    }
    if ((seen&30)!=30) return GF_INVALID_FORMAT;
    *out=b; return GF_OK;
}
static gf_status network_layer(json_reader *r, gf_network_json_storage *s,
                               size_t *used, gf_dense_layer *layer, int mode,
                               gf_batch_layer *batch_layer, gf_batchnorm *batch_state) {
    unsigned seen=0; size_t keylen,nw=0,nb=0,ng=0,ns=0; int norm=0;
    char key[32],value[32]; gf_dense_layer l; json_batchnorm batchnorm; double dropout=0;
    int has_batchnorm=0; gf_status status;
    memset(&l,0,sizeof l); memset(&batchnorm,0,sizeof batchnorm);
    if (!take(r,'{') || take(r,'}')) return GF_INVALID_FORMAT;
    for (;;) {
        if (!string(r,key,sizeof key,&keylen) || !take(r,':')) return GF_INVALID_FORMAT;
        if (keylen==6 && !strcmp(key,"inputs")) {
            if (seen&1) return GF_INVALID_FORMAT;
            status=positive_size(r,&l.inputs); if (status!=GF_OK) return status; seen|=1;
        } else if (keylen==7 && !strcmp(key,"outputs")) {
            if (seen&2) return GF_INVALID_FORMAT;
            status=positive_size(r,&l.outputs); if (status!=GF_OK) return status; seen|=2;
        } else if ((keylen==7 && !strcmp(key,"weights")) || (keylen==6 && !strcmp(key,"biases")) ||
                   (keylen==4 && !strcmp(key,"gain")) || (keylen==5 && !strcmp(key,"shift"))) {
            unsigned bit=key[0]=='w' ? 4u : key[0]=='b' ? 8u : key[0]=='g' ? 64u : 128u;
            size_t count; double *start=s->parameters+*used;
            if (seen&bit) return GF_INVALID_FORMAT;
            status=array(r,start,s->parameter_capacity-*used,&count); if (status!=GF_OK) return status;
            *used+=count; seen|=bit;
            if (bit==4) { l.weights=start; nw=count; }
            else if (bit==8) { l.biases=start; nb=count; }
            else if (bit==64) { l.gain=start; ng=count; }
            else { l.shift=start; ns=count; }
        } else if (keylen==10 && !strcmp(key,"activation")) {
            size_t len;
            if (seen&16 || !string(r,value,sizeof value,&len)) return GF_INVALID_FORMAT;
            if (len==7 && !strcmp(value,"sigmoid")) l.activation=GF_SIGMOID;
            else if (len==4 && !strcmp(value,"tanh")) l.activation=GF_TANH;
            else if (len==4 && !strcmp(value,"relu")) l.activation=GF_RELU;
            else if (len==6 && !strcmp(value,"linear")) l.activation=GF_LINEAR;
            else if (len==7 && !strcmp(value,"softmax")) l.activation=GF_SOFTMAX;
            else return GF_INVALID_FORMAT;
            seen|=16;
        } else if (keylen==4 && !strcmp(key,"norm")) {
            if (seen&32) return GF_INVALID_FORMAT;
            status=boolean(r,&norm); if (status!=GF_OK) return status; seen|=32;
        } else if (keylen==7 && !strcmp(key,"dropout")) {
            if (seen&256) return GF_INVALID_FORMAT;
            status=number(r,&dropout); if (status!=GF_OK) return status;
            if (dropout<0 || dropout>=1 || (!mode && dropout!=0)) return GF_INVALID_FORMAT;
            seen|=256;
        } else if (keylen==10 && !strcmp(key,"batch_norm")) {
            if (seen&512) return GF_INVALID_FORMAT;
            ws(r);
            if (r->length-r->pos>=4 && !memcmp(r->s+r->pos,"null",4)) r->pos+=4;
            else {
                if (!mode) return GF_INVALID_FORMAT;
                status=network_batchnorm(r,s,used,&batchnorm); if (status!=GF_OK) return status;
                has_batchnorm=1;
            }
            seen|=512;
        } else { status=skip(r,0); if (status!=GF_OK) return status; }
        if (take(r,'}')) break;
        if (!take(r,',')) return GF_INVALID_FORMAT;
    }
    if ((seen&15)!=15 || l.inputs>SIZE_MAX/l.outputs || nw!=l.inputs*l.outputs || nb!=l.outputs) return GF_INVALID_FORMAT;
    if (norm) { if ((seen&192)!=192 || ng!=l.outputs || ns!=l.outputs) return GF_INVALID_FORMAT; }
    else if (seen&192) return GF_INVALID_FORMAT;
    if (mode==2 && norm) return GF_INVALID_FORMAT;
    if (has_batchnorm) {
        size_t dimensions=batchnorm.inputs?l.inputs:l.outputs;
        if (norm || batchnorm.gain_count!=dimensions || batchnorm.shift_count!=dimensions ||
            batchnorm.mean_count!=dimensions || batchnorm.variance_count!=dimensions) return GF_INVALID_FORMAT;
        batchnorm.state.dimensions=dimensions;
        status=gf_batchnorm_validate(&batchnorm.state); if (status!=GF_OK) return status;
        if (mode==1) {
            status=gf_batchnorm_fold(&batchnorm.state,&l,batchnorm.inputs,&l);
            if (status!=GF_OK) return status;
        }
    }
    if (mode==2) {
        memset(batch_layer,0,sizeof(*batch_layer)); memset(batch_state,0,sizeof(*batch_state));
        batch_layer->dropout=dropout;
        if (has_batchnorm) {
            *batch_state=batchnorm.state; batch_layer->state=batch_state; batch_layer->normalize_inputs=batchnorm.inputs;
        }
    }
    *layer=l; return GF_OK;
}
static gf_status network_layers(json_reader *r, gf_network_json_storage *s, size_t *count, size_t *used,int mode,
                                 gf_batch_layer *batch_layers,gf_batchnorm *batch_states) {
    size_t n=0; gf_status status;
    if (!take(r,'[') || take(r,']')) return GF_INVALID_FORMAT;
    for (;;) {
        if (n==s->layer_capacity) return GF_BUFFER_TOO_SMALL;
        status=network_layer(r,s,used,&s->layers[n],mode,mode==2?batch_layers+n:NULL,
                             mode==2?batch_states+n:NULL); if (status!=GF_OK) return status;
        ++n;
        if (take(r,']')) break;
        if (!take(r,',')) return GF_INVALID_FORMAT;
    }
    *count=n; return GF_OK;
}
static gf_status network_labels(json_reader *r, gf_network_json_storage *s, size_t *count) {
    size_t n=0,used=0; gf_status status;
    ws(r);
    if (r->length-r->pos>=4 && !memcmp(r->s+r->pos,"null",4)) { r->pos+=4; *count=0; return GF_OK; }
    if (!take(r,'[')) return GF_INVALID_FORMAT;
    if (take(r,']')) { *count=0; return GF_OK; }
    for (;;) {
        size_t length;
        if (n==s->label_capacity || !s->labels || !s->label_bytes) return GF_BUFFER_TOO_SMALL;
        status=label_string(r,s->label_bytes+used,s->label_byte_capacity-used,&length); if (status!=GF_OK) return status;
        s->labels[n].data=s->label_bytes+used; s->labels[n].length=length; used+=length; ++n;
        if (take(r,']')) break;
        if (!take(r,',')) return GF_INVALID_FORMAT;
    }
    *count=n; return GF_OK;
}
static gf_status network_data(json_reader *r, gf_network_json_storage *s, size_t *layers, size_t *labels,int mode,
                               gf_batch_layer *batch_layers,gf_batchnorm *batch_states) {
    unsigned seen=0; size_t used=0,keylen; char key[32]; gf_status status;
    if (!take(r,'{') || take(r,'}')) return GF_INVALID_FORMAT;
    for (;;) {
        if (!string(r,key,sizeof key,&keylen) || !take(r,':')) return GF_INVALID_FORMAT;
        if (keylen==6 && !strcmp(key,"layers")) {
            if (seen&1) return GF_INVALID_FORMAT;
            status=network_layers(r,s,layers,&used,mode,batch_layers,batch_states); if (status!=GF_OK) return status; seen|=1;
        } else if (keylen==6 && !strcmp(key,"labels")) {
            if (seen&2) return GF_INVALID_FORMAT;
            status=network_labels(r,s,labels); if (status!=GF_OK) return status; seen|=2;
        } else { status=skip(r,0); if (status!=GF_OK) return status; }
        if (take(r,'}')) break;
        if (!take(r,',')) return GF_INVALID_FORMAT;
    }
    return seen&1 ? GF_OK : GF_INVALID_FORMAT;
}
static gf_status network_json_read(const char *json, size_t length, gf_network_json_storage *storage,
                                   gf_dense_network *network, size_t *label_count,int mode,
                                   gf_batch_layer *batch_layers,gf_batchnorm *batch_states) {
    json_reader r; unsigned seen=0; size_t layers=0,labels=0,keylen,pred,train; char key[32],value[32];
    gf_dense_network parsed; gf_status status;
    if (!json || !storage || !storage->layers || !storage->parameters || !network || !label_count) return GF_INVALID_ARGUMENT;
    if (storage->layer_capacity>SIZE_MAX/sizeof(*storage->layers) || storage->parameter_capacity>SIZE_MAX/sizeof(double) ||
        storage->label_capacity>SIZE_MAX/sizeof(*storage->labels)) return GF_OVERFLOW;
    r.s=json; r.length=length; r.pos=0;
    if (!take(&r,'{') || take(&r,'}')) return GF_INVALID_FORMAT;
    for (;;) {
        if (!string(&r,key,sizeof key,&keylen) || !take(&r,':')) return GF_INVALID_FORMAT;
        if (keylen==4 && !strcmp(key,"kind")) {
            size_t len;
            if (seen&1 || !string(&r,value,sizeof value,&len) || len!=7 || strcmp(value,"network")) return GF_INVALID_FORMAT;
            seen|=1;
        } else if (keylen==7 && !strcmp(key,"version")) {
            double version; size_t begin;
            if (seen&2) return GF_INVALID_FORMAT;
            ws(&r); begin=r.pos; status=number(&r,&version); if (status!=GF_OK) return status;
            if (r.pos-begin!=1 || (version!=1 && version!=2 && version!=3)) return GF_INVALID_FORMAT;
            seen|=2;
        } else if (keylen==4 && !strcmp(key,"data")) {
            if (seen&4) return GF_INVALID_FORMAT;
            status=network_data(&r,storage,&layers,&labels,mode,batch_layers,batch_states); if (status!=GF_OK) return status; seen|=4;
        } else { status=skip(&r,0); if (status!=GF_OK) return status; }
        if (take(&r,'}')) break;
        if (!take(&r,',')) return GF_INVALID_FORMAT;
    }
    ws(&r); if (seen!=7 || r.pos!=r.length) return GF_INVALID_FORMAT;
    parsed.layers=storage->layers; parsed.count=layers;
    status=gf_dense_requirements(&parsed,&pred,&train);
    if (status!=GF_OK || (labels && labels!=parsed.layers[layers-1].outputs)) return GF_INVALID_FORMAT;
    if (mode==2) {
        gf_batch_network candidate; size_t doubles,offsets,caches;
        candidate.network=&parsed; candidate.layers=batch_layers; candidate.count=layers; gf_random_init(&candidate.random,0);
        status=gf_batch_network_workspace(&candidate,2,&doubles,&offsets,&caches);
        if (status!=GF_OK) return status;
    }
    *network=parsed; *label_count=labels; return GF_OK;
}
gf_status gf_network_json_read(const char *json,size_t length,gf_network_json_storage *storage,
                               gf_dense_network *network,size_t *label_count) {
    return network_json_read(json,length,storage,network,label_count,0,NULL,NULL);
}
gf_status gf_network_json_read_inference(const char *json,size_t length,gf_network_json_storage *storage,
                                         gf_dense_network *network,size_t *label_count) {
    return network_json_read(json,length,storage,network,label_count,1,NULL,NULL);
}
gf_status gf_batch_network_json_read(const char *json,size_t length,gf_network_json_storage *storage,
                                      gf_batch_layer *batch_layers,gf_batchnorm *batch_states,size_t capacity,
                                      uint64_t random_seed,gf_dense_network *network,gf_batch_network *out,
                                      size_t *label_count) {
    gf_status status; gf_batch_network result;
    if (!storage || !batch_layers || !batch_states || !network || !out || !label_count) return GF_INVALID_ARGUMENT;
    if (capacity<storage->layer_capacity) return GF_BUFFER_TOO_SMALL;
    if (capacity>SIZE_MAX/sizeof(*batch_layers) || capacity>SIZE_MAX/sizeof(*batch_states)) return GF_OVERFLOW;
    status=network_json_read(json,length,storage,network,label_count,2,batch_layers,batch_states);
    if (status!=GF_OK) return status;
    result.network=network; result.layers=batch_layers; result.count=network->count; gf_random_init(&result.random,random_seed);
    *out=result; return GF_OK;
}
typedef struct { char *out; size_t count; } json_writer;
static gf_status emit(json_writer *w, const char *text, size_t n) {
    if (w->count>SIZE_MAX-n) return GF_OVERFLOW;
    if (w->out) memcpy(w->out+w->count,text,n);
    w->count+=n; return GF_OK;
}
static gf_status scaler_write(json_writer *w, gf_scale_method method, const double *offsets,
                              const double *factors, size_t dims) {
    size_t i,j; double dummy; gf_status status;
    const char *name=method==GF_STANDARDIZE ? "standardize" : "min-max";
    const char *prefix="{\"kind\":\"scaler\",\"version\":2,\"data\":{\"method\":\"";
    if (!offsets || !factors || !dims || (method!=GF_STANDARDIZE && method!=GF_MIN_MAX)) return GF_INVALID_ARGUMENT;
    if (dims>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    status=gf_parse_float("0",1,&dummy); if (status!=GF_OK) return status;
    status=emit(w,prefix,strlen(prefix)); if (status!=GF_OK) return status;
    status=emit(w,name,strlen(name)); if (status!=GF_OK) return status;
    status=emit(w,"\",\"offset\":[",12); if (status!=GF_OK) return status;
    for (j=0;j<2;++j) {
        const double *values=j ? factors : offsets;
        if (j) { status=emit(w,"],\"factor\":[",12); if (status!=GF_OK) return status; }
        for (i=0;i<dims;++i) {
            char buffer[64]; int len;
            if (!isfinite(values[i]) || (j && values[i]==0)) return GF_INVALID_ARGUMENT;
            if (i) { status=emit(w,",",1); if (status!=GF_OK) return status; }
            len=snprintf(buffer,sizeof buffer,"%.17g",values[i]);
            if (len<0 || (size_t)len>=sizeof buffer) return GF_OVERFLOW;
            status=emit(w,buffer,(size_t)len); if (status!=GF_OK) return status;
        }
    }
    return emit(w,"]}}\n",4);
}
gf_status gf_scaler_json_size(gf_scale_method method, const double *offsets, const double *factors,
                              size_t dimensions, size_t *size) {
    json_writer w={NULL,0}; gf_status status;
    if (!size) return GF_INVALID_ARGUMENT;
    status=scaler_write(&w,method,offsets,factors,dimensions); if (status!=GF_OK) return status;
    *size=w.count; return GF_OK;
}
gf_status gf_scaler_json_write(gf_scale_method method, const double *offsets, const double *factors,
                               size_t dimensions, char *output, size_t capacity, size_t *written) {
    size_t size; json_writer w; gf_status status;
    if (!output || !written) return GF_INVALID_ARGUMENT;
    status=gf_scaler_json_size(method,offsets,factors,dimensions,&size); if (status!=GF_OK) return status;
    if (capacity<size) return GF_BUFFER_TOO_SMALL;
    w.out=output; w.count=0; status=scaler_write(&w,method,offsets,factors,dimensions);
    if (status!=GF_OK) return status;
    *written=w.count; return GF_OK;
}

static gf_status literal(json_writer *w, const char *text) { return emit(w,text,strlen(text)); }
static gf_status integer(json_writer *w, size_t value) {
    char buffer[32]; int n=snprintf(buffer,sizeof buffer,"%zu",value);
    if (n<0 || (size_t)n>=sizeof buffer) return GF_OVERFLOW;
    return emit(w,buffer,(size_t)n);
}
static gf_status values(json_writer *w, const double *data, size_t count) {
    size_t i; gf_status status=literal(w,"["); if (status!=GF_OK) return status;
    for (i=0;i<count;++i) {
        char buffer[64]; int n;
        if (!isfinite(data[i])) return GF_INVALID_ARGUMENT;
        if (i) { status=literal(w,","); if (status!=GF_OK) return status; }
        n=snprintf(buffer,sizeof buffer,"%.17g",data[i]);
        if (n<0 || (size_t)n>=sizeof buffer) return GF_OVERFLOW;
        status=emit(w,buffer,(size_t)n); if (status!=GF_OK) return status;
    }
    return literal(w,"]");
}
static gf_status output_string(json_writer *w, const char *text, size_t length) {
    size_t i=0; gf_status status;
    static const char digits[]="0123456789abcdef";
    if (!text && length) return GF_INVALID_ARGUMENT;
    status=literal(w,"\""); if (status!=GF_OK) return status;
    while (i<length) {
        unsigned char c=(unsigned char)text[i];
        if (c=='"' || c=='\\') {
            char pair[2]={'\\',(char)c}; status=emit(w,pair,2); ++i;
        } else if (c<0x20) {
            char escaped[6]={'\\','u','0','0',digits[c>>4],digits[c&15]};
            status=emit(w,escaped,6); ++i;
        } else if (c<0x80) { status=emit(w,text+i,1); ++i; }
        else {
            unsigned cp; size_t extra,j;
            if (c>=0xc2 && c<=0xdf) { cp=c&31; extra=1; }
            else if (c>=0xe0 && c<=0xef) { cp=c&15; extra=2; }
            else if (c>=0xf0 && c<=0xf4) { cp=c&7; extra=3; }
            else return GF_INVALID_ARGUMENT;
            if (length-i-1<extra) return GF_INVALID_ARGUMENT;
            for (j=1;j<=extra;++j) {
                unsigned char next=(unsigned char)text[i+j];
                if ((next&0xc0)!=0x80) return GF_INVALID_ARGUMENT;
                cp=(cp<<6)|(next&63);
            }
            if ((extra==1 && cp<0x80) || (extra==2 && cp<0x800) || (extra==3 && cp<0x10000) ||
                cp>0x10ffff || (cp>=0xd800 && cp<=0xdfff)) return GF_INVALID_ARGUMENT;
            status=emit(w,text+i,extra+1); i+=extra+1;
        }
        if (status!=GF_OK) return status;
    }
    return literal(w,"\"");
}
static gf_status network_write(json_writer *w, const gf_dense_network *net,
                               const gf_label *labels, size_t label_count) {
    static const char *const activation_names[]={"sigmoid","tanh","relu","linear","softmax"};
    size_t i,pred,train; double dummy; gf_status status;
    if (label_count && !labels) return GF_INVALID_ARGUMENT;
    status=gf_dense_requirements(net,&pred,&train); if (status!=GF_OK) return status;
    if (label_count && label_count!=net->layers[net->count-1].outputs) return GF_DIMENSION_MISMATCH;
    status=gf_parse_float("0",1,&dummy); if (status!=GF_OK) return status;
    status=literal(w,"{\"kind\":\"network\",\"version\":2,\"data\":{\"layers\":["); if (status!=GF_OK) return status;
    for (i=0;i<net->count;++i) {
        const gf_dense_layer *l=net->layers+i;
        if (l->inputs>((size_t)1<<28) || l->outputs>((size_t)1<<28)) return GF_OVERFLOW;
        if (i) { status=literal(w,","); if (status!=GF_OK) return status; }
        status=literal(w,"{\"inputs\":"); if (status!=GF_OK) return status;
        status=integer(w,l->inputs); if (status!=GF_OK) return status;
        status=literal(w,",\"outputs\":"); if (status!=GF_OK) return status;
        status=integer(w,l->outputs); if (status!=GF_OK) return status;
        status=literal(w,",\"weights\":"); if (status!=GF_OK) return status;
        status=values(w,l->weights,l->inputs*l->outputs); if (status!=GF_OK) return status;
        status=literal(w,",\"biases\":"); if (status!=GF_OK) return status;
        status=values(w,l->biases,l->outputs); if (status!=GF_OK) return status;
        status=literal(w,",\"activation\":"); if (status!=GF_OK) return status;
        status=output_string(w,activation_names[l->activation],strlen(activation_names[l->activation])); if (status!=GF_OK) return status;
        if (l->gain) {
            status=literal(w,",\"norm\":true,\"gain\":"); if (status!=GF_OK) return status;
            status=values(w,l->gain,l->outputs); if (status!=GF_OK) return status;
            status=literal(w,",\"shift\":"); if (status!=GF_OK) return status;
            status=values(w,l->shift,l->outputs); if (status!=GF_OK) return status;
        }
        status=literal(w,"}"); if (status!=GF_OK) return status;
    }
    status=literal(w,"]"); if (status!=GF_OK) return status;
    if (label_count) {
        status=literal(w,",\"labels\":["); if (status!=GF_OK) return status;
        for (i=0;i<label_count;++i) {
            if (i) { status=literal(w,","); if (status!=GF_OK) return status; }
            status=output_string(w,labels[i].data,labels[i].length); if (status!=GF_OK) return status;
        }
        status=literal(w,"]"); if (status!=GF_OK) return status;
    }
    return literal(w,"}}\n");
}
gf_status gf_network_json_size(const gf_dense_network *network, const gf_label *labels,
                               size_t label_count, size_t *size) {
    json_writer w={NULL,0}; gf_status status;
    if (!size) return GF_INVALID_ARGUMENT;
    status=network_write(&w,network,labels,label_count); if (status!=GF_OK) return status;
    *size=w.count; return GF_OK;
}
gf_status gf_network_json_write(const gf_dense_network *network, const gf_label *labels,
                                size_t label_count, char *output, size_t capacity, size_t *written) {
    size_t size; json_writer w; gf_status status;
    if (!output || !written) return GF_INVALID_ARGUMENT;
    status=gf_network_json_size(network,labels,label_count,&size); if (status!=GF_OK) return status;
    if (capacity<size) return GF_BUFFER_TOO_SMALL;
    w.out=output; w.count=0; status=network_write(&w,network,labels,label_count); if (status!=GF_OK) return status;
    *written=w.count; return GF_OK;
}

static gf_status nonnegative_size(json_reader *r,size_t *out) {
    size_t value=0,start; ws(r); start=r->pos;
    if (r->pos==r->length || !digit(r->s[r->pos])) return GF_INVALID_FORMAT;
    if (r->s[r->pos]=='0') ++r->pos;
    else while (r->pos<r->length && digit(r->s[r->pos])) {
        unsigned digit_value=(unsigned)(r->s[r->pos++]-'0');
        if (value>(SIZE_MAX-digit_value)/10) return GF_OVERFLOW;
        value=value*10+digit_value;
    }
    if (r->pos==start) return GF_INVALID_FORMAT;
    *out=value; return GF_OK;
}
static gf_status kmeans_matrix(json_reader *r,double *centroids,size_t capacity,size_t *clusters,size_t *features) {
    size_t rows=0,columns=0,used=0,n; gf_status status;
    if (!take(r,'[') || take(r,']')) return GF_INVALID_FORMAT;
    for (;;) {
        status=array(r,centroids+used,capacity-used,&n); if (status!=GF_OK) return status;
        if (!n || (rows && n!=columns)) return GF_INVALID_FORMAT;
        columns=n; used+=n; ++rows;
        if (take(r,']')) break;
        if (!take(r,',')) return GF_INVALID_FORMAT;
    }
    *clusters=rows; *features=columns; return GF_OK;
}
static gf_status kmeans_data(json_reader *r,double *centroids,size_t capacity,size_t *clusters,size_t *features,
                              gf_kmeans_report *report) {
    size_t keylen; unsigned seen=0; char key[32]; gf_status status; gf_kmeans_report tmp={0,0,0};
    if (!take(r,'{') || take(r,'}')) return GF_INVALID_FORMAT;
    for (;;) {
        if (!string(r,key,sizeof key,&keylen) || !take(r,':')) return GF_INVALID_FORMAT;
        if (keylen==9 && !strcmp(key,"centroids")) {
            if (seen&1) return GF_INVALID_FORMAT;
            status=kmeans_matrix(r,centroids,capacity,clusters,features); if (status!=GF_OK) return status; seen|=1;
        } else if (keylen==7 && !strcmp(key,"inertia")) {
            if (seen&2) return GF_INVALID_FORMAT;
            status=number(r,&tmp.inertia); if (status!=GF_OK) return status; seen|=2;
        } else if (keylen==10 && !strcmp(key,"iterations")) {
            if (seen&4) return GF_INVALID_FORMAT;
            status=nonnegative_size(r,&tmp.iterations); if (status!=GF_OK) return status; seen|=4;
        } else if (keylen==9 && !strcmp(key,"converged")) {
            if (seen&8) return GF_INVALID_FORMAT;
            status=boolean(r,&tmp.converged); if (status!=GF_OK) return status; seen|=8;
        } else { status=skip(r,0); if (status!=GF_OK) return status; }
        if (take(r,'}')) break;
        if (!take(r,',')) return GF_INVALID_FORMAT;
    }
    if (!(seen&1)) return GF_INVALID_FORMAT;
    *report=tmp; return GF_OK;
}
gf_status gf_kmeans_json_read(const char *json,size_t length,double *centroids,size_t capacity,
                               size_t *clusters,size_t *features,gf_kmeans_report *report) {
    json_reader r; unsigned seen=0; size_t k=0,d=0,keylen; char key[32],value[32];
    gf_kmeans_report parsed; gf_status status;
    if (!json || !centroids || !clusters || !features || !report) return GF_INVALID_ARGUMENT;
    if (capacity>SIZE_MAX/sizeof(*centroids)) return GF_OVERFLOW;
    r.s=json; r.length=length; r.pos=0;
    if (!take(&r,'{') || take(&r,'}')) return GF_INVALID_FORMAT;
    for (;;) {
        if (!string(&r,key,sizeof key,&keylen) || !take(&r,':')) return GF_INVALID_FORMAT;
        if (keylen==4 && !strcmp(key,"kind")) {
            size_t len;
            if (seen&1 || !string(&r,value,sizeof value,&len) || len!=6 || strcmp(value,"kmeans")) return GF_INVALID_FORMAT;
            seen|=1;
        } else if (keylen==7 && !strcmp(key,"version")) {
            double version; size_t start;
            if (seen&2) return GF_INVALID_FORMAT;
            ws(&r); start=r.pos; status=number(&r,&version); if (status!=GF_OK) return status;
            if (r.pos-start!=1 || (version!=2 && version!=3)) return GF_INVALID_FORMAT;
            seen|=2;
        } else if (keylen==4 && !strcmp(key,"data")) {
            if (seen&4) return GF_INVALID_FORMAT;
            status=kmeans_data(&r,centroids,capacity,&k,&d,&parsed); if (status!=GF_OK) return status; seen|=4;
        } else { status=skip(&r,0); if (status!=GF_OK) return status; }
        if (take(&r,'}')) break;
        if (!take(&r,',')) return GF_INVALID_FORMAT;
    }
    ws(&r); if (seen!=7 || r.pos!=r.length) return GF_INVALID_FORMAT;
    *clusters=k; *features=d; *report=parsed; return GF_OK;
}
static gf_status write_number(json_writer *w,double x) {
    char buffer[64]; int n;
    if (!isfinite(x)) return GF_INVALID_ARGUMENT;
    n=snprintf(buffer,sizeof buffer,"%.17g",x);
    if (n<0 || (size_t)n>=sizeof buffer) return GF_OVERFLOW;
    return emit(w,buffer,(size_t)n);
}
static gf_status kmeans_write(json_writer *w,const double *centroids,size_t k,size_t d,const gf_kmeans_report *report) {
    size_t i; double dummy; gf_status status;
    if (!centroids || !k || !d || !report || !isfinite(report->inertia) ||
        (report->converged!=0 && report->converged!=1)) return GF_INVALID_ARGUMENT;
    if (k>SIZE_MAX/d || k*d>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    status=gf_parse_float("0",1,&dummy); if (status!=GF_OK) return status;
    status=literal(w,"{\"kind\":\"kmeans\",\"version\":2,\"data\":{\"centroids\":["); if (status!=GF_OK) return status;
    for (i=0;i<k;++i) {
        if (i) { status=literal(w,","); if (status!=GF_OK) return status; }
        status=values(w,centroids+i*d,d); if (status!=GF_OK) return status;
    }
    status=literal(w,"],\"inertia\":"); if (status!=GF_OK) return status;
    status=write_number(w,report->inertia); if (status!=GF_OK) return status;
    status=literal(w,",\"iterations\":"); if (status!=GF_OK) return status;
    status=integer(w,report->iterations); if (status!=GF_OK) return status;
    status=literal(w,report->converged?",\"converged\":true}}\n":",\"converged\":false}}\n"); return status;
}
gf_status gf_kmeans_json_size(const double *centroids,size_t k,size_t d,const gf_kmeans_report *report,size_t *size) {
    json_writer w={NULL,0}; gf_status status;
    if (!size) return GF_INVALID_ARGUMENT;
    status=kmeans_write(&w,centroids,k,d,report); if (status!=GF_OK) return status;
    *size=w.count; return GF_OK;
}
gf_status gf_kmeans_json_write(const double *centroids,size_t k,size_t d,const gf_kmeans_report *report,
                                char *output,size_t capacity,size_t *written) {
    size_t size; json_writer w; gf_status status;
    if (!output || !written) return GF_INVALID_ARGUMENT;
    status=gf_kmeans_json_size(centroids,k,d,report,&size); if (status!=GF_OK) return status;
    if (capacity<size) return GF_BUFFER_TOO_SMALL;
    w.out=output; w.count=0; status=kmeans_write(&w,centroids,k,d,report); if (status!=GF_OK) return status;
    *written=w.count; return GF_OK;
}

static gf_status pca_data(json_reader *r,gf_pca *result,double *mean,double *scale,size_t feature_capacity,
                           double *directions,size_t direction_capacity,double *variance,size_t variance_capacity) {
    size_t keylen,nmean=0,nscale=0,ncomponents=0,nfeatures=0,nvariance=0,i;
    unsigned seen=0; char key[32]; gf_pca p; gf_status status;
    memset(&p,0,sizeof p);
    if (!take(r,'{') || take(r,'}')) return GF_INVALID_FORMAT;
    for (;;) {
        if (!string(r,key,sizeof key,&keylen) || !take(r,':')) return GF_INVALID_FORMAT;
        if (keylen==4 && !strcmp(key,"mean")) {
            if (seen&1) return GF_INVALID_FORMAT;
            status=array(r,mean,feature_capacity,&nmean); if (status!=GF_OK) return status; seen|=1;
        } else if (keylen==5 && !strcmp(key,"scale")) {
            if (seen&2) return GF_INVALID_FORMAT;
            status=array(r,scale,feature_capacity,&nscale); if (status!=GF_OK) return status; seen|=2;
        } else if (keylen==10 && !strcmp(key,"components")) {
            if (seen&4) return GF_INVALID_FORMAT;
            status=kmeans_matrix(r,directions,direction_capacity,&ncomponents,&nfeatures); if (status!=GF_OK) return status; seen|=4;
        } else if (keylen==8 && !strcmp(key,"variance")) {
            if (seen&8) return GF_INVALID_FORMAT;
            status=array(r,variance,variance_capacity,&nvariance); if (status!=GF_OK) return status; seen|=8;
        } else if (keylen==14 && !strcmp(key,"total_variance")) {
            if (seen&16) return GF_INVALID_FORMAT;
            status=number(r,&p.total_variance); if (status!=GF_OK) return status; seen|=16;
        } else if (keylen==6 && !strcmp(key,"whiten")) {
            if (seen&32) return GF_INVALID_FORMAT;
            status=boolean(r,&p.whiten); if (status!=GF_OK) return status; seen|=32;
        } else { status=skip(r,0); if (status!=GF_OK) return status; }
        if (take(r,'}')) break;
        if (!take(r,',')) return GF_INVALID_FORMAT;
    }
    if ((seen&13)!=13 || !nmean || nmean!=nfeatures || !ncomponents || ncomponents>nmean ||
        nvariance!=ncomponents || ((seen&2) && nscale!=nmean) || p.total_variance<0) return GF_INVALID_FORMAT;
    for (i=0;i<nmean;++i) {
        if (!(seen&2)) scale[i]=1;
        if (scale[i]<=0) return GF_INVALID_FORMAT;
    }
    for (i=0;i<ncomponents;++i) if (variance[i]<0) return GF_INVALID_FORMAT;
    p.features=nmean; p.components=ncomponents; p.mean=mean; p.scale=scale;
    p.directions=directions; p.variance=variance; *result=p; return GF_OK;
}
gf_status gf_pca_json_read(const char *json,size_t length,gf_pca *model,double *mean,double *scale,size_t fc,
                            double *directions,size_t dc,double *variance,size_t vc) {
    json_reader r; unsigned seen=0; size_t keylen; char key[32],value[32]; gf_pca parsed; gf_status status;
    if (!json || !model || !mean || !scale || !directions || !variance) return GF_INVALID_ARGUMENT;
    if (fc>SIZE_MAX/sizeof(double) || dc>SIZE_MAX/sizeof(double) || vc>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    r.s=json; r.length=length; r.pos=0;
    if (!take(&r,'{') || take(&r,'}')) return GF_INVALID_FORMAT;
    for (;;) {
        if (!string(&r,key,sizeof key,&keylen) || !take(&r,':')) return GF_INVALID_FORMAT;
        if (keylen==4 && !strcmp(key,"kind")) {
            size_t len;
            if (seen&1 || !string(&r,value,sizeof value,&len) || len!=3 || strcmp(value,"pca")) return GF_INVALID_FORMAT;
            seen|=1;
        } else if (keylen==7 && !strcmp(key,"version")) {
            double version; size_t start;
            if (seen&2) return GF_INVALID_FORMAT;
            ws(&r); start=r.pos; status=number(&r,&version); if (status!=GF_OK) return status;
            if (r.pos-start!=1 || (version!=2 && version!=3)) return GF_INVALID_FORMAT;
            seen|=2;
        } else if (keylen==4 && !strcmp(key,"data")) {
            if (seen&4) return GF_INVALID_FORMAT;
            status=pca_data(&r,&parsed,mean,scale,fc,directions,dc,variance,vc); if (status!=GF_OK) return status;
            seen|=4;
        } else { status=skip(&r,0); if (status!=GF_OK) return status; }
        if (take(&r,'}')) break;
        if (!take(&r,',')) return GF_INVALID_FORMAT;
    }
    ws(&r); if (seen!=7 || r.pos!=r.length) return GF_INVALID_FORMAT;
    *model=parsed; return GF_OK;
}
static gf_status pca_write(json_writer *w,const gf_pca *p) {
    size_t i; double dummy; gf_status status;
    if (!p || !p->features || !p->components || p->components>p->features || !p->mean || !p->scale ||
        !p->directions || !p->variance || !isfinite(p->total_variance) || p->total_variance<0 ||
        (p->whiten!=0 && p->whiten!=1)) return GF_INVALID_ARGUMENT;
    if (p->features>SIZE_MAX/p->components || p->features*p->components>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    for (i=0;i<p->features;++i) if (!isfinite(p->scale[i]) || p->scale[i]<=0) return GF_INVALID_ARGUMENT;
    for (i=0;i<p->components;++i) if (!isfinite(p->variance[i]) || p->variance[i]<0) return GF_INVALID_ARGUMENT;
    status=gf_parse_float("0",1,&dummy); if (status!=GF_OK) return status;
    status=literal(w,"{\"kind\":\"pca\",\"version\":2,\"data\":{\"mean\":"); if (status!=GF_OK) return status;
    status=values(w,p->mean,p->features); if (status!=GF_OK) return status;
    status=literal(w,",\"scale\":"); if (status!=GF_OK) return status;
    status=values(w,p->scale,p->features); if (status!=GF_OK) return status;
    status=literal(w,",\"components\":["); if (status!=GF_OK) return status;
    for (i=0;i<p->components;++i) {
        if (i) { status=literal(w,","); if (status!=GF_OK) return status; }
        status=values(w,p->directions+i*p->features,p->features); if (status!=GF_OK) return status;
    }
    status=literal(w,"],\"variance\":"); if (status!=GF_OK) return status;
    status=values(w,p->variance,p->components); if (status!=GF_OK) return status;
    status=literal(w,",\"total_variance\":"); if (status!=GF_OK) return status;
    status=write_number(w,p->total_variance); if (status!=GF_OK) return status;
    return literal(w,p->whiten?",\"whiten\":true}}\n":",\"whiten\":false}}\n");
}
gf_status gf_pca_json_size(const gf_pca *model,size_t *size) {
    json_writer w={NULL,0}; gf_status status;
    if (!size) return GF_INVALID_ARGUMENT;
    status=pca_write(&w,model); if (status!=GF_OK) return status;
    *size=w.count; return GF_OK;
}
gf_status gf_pca_json_write(const gf_pca *model,char *output,size_t capacity,size_t *written) {
    size_t size; json_writer w; gf_status status;
    if (!output || !written) return GF_INVALID_ARGUMENT;
    status=gf_pca_json_size(model,&size); if (status!=GF_OK) return status;
    if (capacity<size) return GF_BUFFER_TOO_SMALL;
    w.out=output; w.count=0; status=pca_write(&w,model); if (status!=GF_OK) return status;
    *written=w.count; return GF_OK;
}

static gf_status linear_data(json_reader *r,double *weights,size_t capacity,size_t *features,double *bias) {
    size_t keylen,n=0; unsigned seen=0; char key[32]; double b=0; gf_status status;
    if (!take(r,'{') || take(r,'}')) return GF_INVALID_FORMAT;
    for (;;) {
        if (!string(r,key,sizeof key,&keylen) || !take(r,':')) return GF_INVALID_FORMAT;
        if (keylen==7 && !strcmp(key,"weights")) {
            if (seen&1) return GF_INVALID_FORMAT;
            status=array(r,weights,capacity,&n); if (status!=GF_OK) return status; seen|=1;
        } else if (keylen==4 && !strcmp(key,"bias")) {
            if (seen&2) return GF_INVALID_FORMAT;
            status=number(r,&b); if (status!=GF_OK) return status; seen|=2;
        } else { status=skip(r,0); if (status!=GF_OK) return status; }
        if (take(r,'}')) break;
        if (!take(r,',')) return GF_INVALID_FORMAT;
    }
    if (!(seen&1) || !n) return GF_INVALID_FORMAT;
    *features=n; *bias=b; return GF_OK;
}
gf_status gf_linear_json_read(const char *json,size_t length,double *weights,size_t capacity,
                               size_t *features,double *bias) {
    json_reader r; unsigned seen=0; size_t d=0,keylen; double b=0; char key[32],value[32]; gf_status status;
    if (!json || !weights || !features || !bias) return GF_INVALID_ARGUMENT;
    if (capacity>SIZE_MAX/sizeof(*weights)) return GF_OVERFLOW;
    r.s=json; r.length=length; r.pos=0;
    if (!take(&r,'{') || take(&r,'}')) return GF_INVALID_FORMAT;
    for (;;) {
        if (!string(&r,key,sizeof key,&keylen) || !take(&r,':')) return GF_INVALID_FORMAT;
        if (keylen==4 && !strcmp(key,"kind")) {
            size_t len;
            if (seen&1 || !string(&r,value,sizeof value,&len) || len!=17 || strcmp(value,"linear-regression")) return GF_INVALID_FORMAT;
            seen|=1;
        } else if (keylen==7 && !strcmp(key,"version")) {
            double version; size_t start;
            if (seen&2) return GF_INVALID_FORMAT;
            ws(&r); start=r.pos; status=number(&r,&version); if (status!=GF_OK) return status;
            if (r.pos-start!=1 || (version!=2 && version!=3)) return GF_INVALID_FORMAT;
            seen|=2;
        } else if (keylen==4 && !strcmp(key,"data")) {
            if (seen&4) return GF_INVALID_FORMAT;
            status=linear_data(&r,weights,capacity,&d,&b); if (status!=GF_OK) return status; seen|=4;
        } else { status=skip(&r,0); if (status!=GF_OK) return status; }
        if (take(&r,'}')) break;
        if (!take(&r,',')) return GF_INVALID_FORMAT;
    }
    ws(&r); if (seen!=7 || r.pos!=r.length) return GF_INVALID_FORMAT;
    *features=d; *bias=b; return GF_OK;
}
static gf_status linear_write(json_writer *w,const double *weights,size_t d,double bias) {
    double dummy; gf_status status;
    if (!weights || !d || !isfinite(bias)) return GF_INVALID_ARGUMENT;
    if (d>SIZE_MAX/sizeof(*weights)) return GF_OVERFLOW;
    status=gf_parse_float("0",1,&dummy); if (status!=GF_OK) return status;
    status=literal(w,"{\"kind\":\"linear-regression\",\"version\":2,\"data\":{\"weights\":"); if (status!=GF_OK) return status;
    status=values(w,weights,d); if (status!=GF_OK) return status;
    status=literal(w,",\"bias\":"); if (status!=GF_OK) return status;
    status=write_number(w,bias); if (status!=GF_OK) return status;
    return literal(w,"}}\n");
}
gf_status gf_linear_json_size(const double *weights,size_t d,double bias,size_t *size) {
    json_writer w={NULL,0}; gf_status status;
    if (!size) return GF_INVALID_ARGUMENT;
    status=linear_write(&w,weights,d,bias); if (status!=GF_OK) return status;
    *size=w.count; return GF_OK;
}
gf_status gf_linear_json_write(const double *weights,size_t d,double bias,char *output,size_t capacity,size_t *written) {
    size_t size; json_writer w; gf_status status;
    if (!output || !written) return GF_INVALID_ARGUMENT;
    status=gf_linear_json_size(weights,d,bias,&size); if (status!=GF_OK) return status;
    if (capacity<size) return GF_BUFFER_TOO_SMALL;
    w.out=output; w.count=0; status=linear_write(&w,weights,d,bias); if (status!=GF_OK) return status;
    *written=w.count; return GF_OK;
}

static gf_status logistic_data(json_reader *r,gf_logistic_json_storage *s,size_t *classes,size_t *features,
                                gf_logistic_report *report) {
    size_t keylen,nlabels=0,nrows=0,nfeatures=0,nbias=0; unsigned seen=0; char key[32];
    gf_network_json_storage names; gf_logistic_report result={0,0,0}; gf_status status;
    memset(&names,0,sizeof names); names.labels=s->labels; names.label_capacity=s->label_capacity;
    names.label_bytes=s->label_bytes; names.label_byte_capacity=s->label_byte_capacity;
    if (!take(r,'{') || take(r,'}')) return GF_INVALID_FORMAT;
    for (;;) {
        if (!string(r,key,sizeof key,&keylen) || !take(r,':')) return GF_INVALID_FORMAT;
        if (keylen==6 && !strcmp(key,"labels")) {
            if (seen&1) return GF_INVALID_FORMAT;
            status=network_labels(r,&names,&nlabels); if (status!=GF_OK) return status; seen|=1;
        } else if (keylen==7 && !strcmp(key,"weights")) {
            if (seen&2) return GF_INVALID_FORMAT;
            status=kmeans_matrix(r,s->weights,s->weight_capacity,&nrows,&nfeatures); if (status!=GF_OK) return status; seen|=2;
        } else if (keylen==6 && !strcmp(key,"biases")) {
            if (seen&4) return GF_INVALID_FORMAT;
            status=array(r,s->biases,s->bias_capacity,&nbias); if (status!=GF_OK) return status; seen|=4;
        } else if (keylen==10 && !strcmp(key,"iterations")) {
            if (seen&8) return GF_INVALID_FORMAT;
            status=nonnegative_size(r,&result.iterations); if (status!=GF_OK) return status; seen|=8;
        } else if (keylen==9 && !strcmp(key,"converged")) {
            if (seen&16) return GF_INVALID_FORMAT;
            status=boolean(r,&result.converged); if (status!=GF_OK) return status; seen|=16;
        } else { status=skip(r,0); if (status!=GF_OK) return status; }
        if (take(r,'}')) break;
        if (!take(r,',')) return GF_INVALID_FORMAT;
    }
    if ((seen&7)!=7 || nlabels<2 || nrows!=nlabels || nbias!=nlabels || !nfeatures) return GF_INVALID_FORMAT;
    *classes=nlabels; *features=nfeatures; *report=result; return GF_OK;
}
gf_status gf_logistic_json_read(const char *json,size_t length,gf_logistic_json_storage *storage,
                                 size_t *classes,size_t *features,gf_logistic_report *report) {
    json_reader r; unsigned seen=0; size_t k=0,d=0,keylen; char key[32],value[32];
    gf_logistic_report parsed; gf_status status;
    if (!json || !storage || !storage->weights || !storage->biases || !storage->labels ||
        !storage->label_bytes || !classes || !features || !report) return GF_INVALID_ARGUMENT;
    if (storage->weight_capacity>SIZE_MAX/sizeof(double) || storage->bias_capacity>SIZE_MAX/sizeof(double) ||
        storage->label_capacity>SIZE_MAX/sizeof(gf_label)) return GF_OVERFLOW;
    r.s=json; r.length=length; r.pos=0;
    if (!take(&r,'{') || take(&r,'}')) return GF_INVALID_FORMAT;
    for (;;) {
        if (!string(&r,key,sizeof key,&keylen) || !take(&r,':')) return GF_INVALID_FORMAT;
        if (keylen==4 && !strcmp(key,"kind")) {
            size_t len;
            if (seen&1 || !string(&r,value,sizeof value,&len) || len!=19 || strcmp(value,"logistic-regression")) return GF_INVALID_FORMAT;
            seen|=1;
        } else if (keylen==7 && !strcmp(key,"version")) {
            double version; size_t start;
            if (seen&2) return GF_INVALID_FORMAT;
            ws(&r); start=r.pos; status=number(&r,&version); if (status!=GF_OK) return status;
            if (r.pos-start!=1 || (version!=2 && version!=3)) return GF_INVALID_FORMAT;
            seen|=2;
        } else if (keylen==4 && !strcmp(key,"data")) {
            if (seen&4) return GF_INVALID_FORMAT;
            status=logistic_data(&r,storage,&k,&d,&parsed); if (status!=GF_OK) return status; seen|=4;
        } else { status=skip(&r,0); if (status!=GF_OK) return status; }
        if (take(&r,'}')) break;
        if (!take(&r,',')) return GF_INVALID_FORMAT;
    }
    ws(&r); if (seen!=7 || r.pos!=r.length) return GF_INVALID_FORMAT;
    *classes=k; *features=d; *report=parsed; return GF_OK;
}
static gf_status logistic_write(json_writer *w,const double *weights,const double *biases,const gf_label *labels,
                                 size_t k,size_t d,const gf_logistic_report *report) {
    size_t i; double dummy; gf_status status;
    if (!weights || !biases || !labels || !report || k<2 || !d || (report->converged!=0 && report->converged!=1))
        return GF_INVALID_ARGUMENT;
    if (k>SIZE_MAX/d || k*d>SIZE_MAX/sizeof(double) || k>SIZE_MAX/sizeof(*labels)) return GF_OVERFLOW;
    status=gf_parse_float("0",1,&dummy); if (status!=GF_OK) return status;
    status=literal(w,"{\"kind\":\"logistic-regression\",\"version\":2,\"data\":{\"labels\":["); if (status!=GF_OK) return status;
    for (i=0;i<k;++i) {
        if (i) { status=literal(w,","); if (status!=GF_OK) return status; }
        status=output_string(w,labels[i].data,labels[i].length); if (status!=GF_OK) return status;
    }
    status=literal(w,"],\"weights\":["); if (status!=GF_OK) return status;
    for (i=0;i<k;++i) {
        if (i) { status=literal(w,","); if (status!=GF_OK) return status; }
        status=values(w,weights+i*d,d); if (status!=GF_OK) return status;
    }
    status=literal(w,"],\"biases\":"); if (status!=GF_OK) return status;
    status=values(w,biases,k); if (status!=GF_OK) return status;
    status=literal(w,",\"iterations\":"); if (status!=GF_OK) return status;
    status=integer(w,report->iterations); if (status!=GF_OK) return status;
    return literal(w,report->converged?",\"converged\":true}}\n":",\"converged\":false}}\n");
}
gf_status gf_logistic_json_size(const double *weights,const double *biases,const gf_label *labels,
                                 size_t k,size_t d,const gf_logistic_report *report,size_t *size) {
    json_writer w={NULL,0}; gf_status status;
    if (!size) return GF_INVALID_ARGUMENT;
    status=logistic_write(&w,weights,biases,labels,k,d,report); if (status!=GF_OK) return status;
    *size=w.count; return GF_OK;
}
gf_status gf_logistic_json_write(const double *weights,const double *biases,const gf_label *labels,
                                  size_t k,size_t d,const gf_logistic_report *report,char *output,size_t capacity,size_t *written) {
    size_t size; json_writer w; gf_status status;
    if (!output || !written) return GF_INVALID_ARGUMENT;
    status=gf_logistic_json_size(weights,biases,labels,k,d,report,&size); if (status!=GF_OK) return status;
    if (capacity<size) return GF_BUFFER_TOO_SMALL;
    w.out=output; w.count=0; status=logistic_write(&w,weights,biases,labels,k,d,report); if (status!=GF_OK) return status;
    *written=w.count; return GF_OK;
}

static gf_status gbdt_writable(const gf_gbdt *m,const gf_label *labels,size_t count) {
    size_t i,j,k;
    if (!m || !m->inputs || !m->outputs || !m->base || (m->tree_count && !m->trees)) return GF_INVALID_ARGUMENT;
    if ((m->classes==0 && (m->outputs!=1 || count)) || m->classes==1 ||
        (m->classes==2 && (m->outputs!=1 || count!=2)) ||
        (m->classes>2 && (m->outputs!=m->classes || count!=m->classes)) ||
        (count && !labels) || m->tree_count%m->outputs) return GF_INVALID_ARGUMENT;
    if (!isfinite(m->best_loss) || (m->loss!=GF_GBDT_SQUARED_ERROR && m->loss!=GF_GBDT_QUANTILE) ||
        (m->loss==GF_GBDT_SQUARED_ERROR && m->quantile_alpha!=0) ||
        (m->loss==GF_GBDT_QUANTILE && (m->classes || !isfinite(m->quantile_alpha) ||
                                      m->quantile_alpha<=0 || m->quantile_alpha>=1))) return GF_INVALID_ARGUMENT;
    if (m->inputs>INT32_MAX || m->outputs>SIZE_MAX/sizeof(double) ||
        m->tree_count>SIZE_MAX/sizeof(gf_tree)) return GF_OVERFLOW;
    for (i=0;i<m->outputs;++i) if (!isfinite(m->base[i])) return GF_INVALID_ARGUMENT;
    for (i=0;i<m->tree_count;++i) {
        const gf_tree *t=&m->trees[i];
        if (!t->nodes || !t->node_count || t->node_count>INT32_MAX ||
            (t->category_count && !t->categories)) return GF_INVALID_FORMAT;
        for (j=0;j<t->node_count;++j) {
            const gf_tree_node *n=&t->nodes[j];
            if (!isfinite(n->gain) || n->gain<0 || !isfinite(n->cover) || n->cover<0 ||
                (n->missing_left!=0 && n->missing_left!=1) || (n->categorical!=0 && n->categorical!=1))
                return GF_INVALID_FORMAT;
            if (n->feature==GF_TREE_LEAF) {
                if (!isfinite(n->value) || n->categorical) return GF_INVALID_FORMAT;
            } else {
                if (n->feature>=m->inputs || !isfinite(n->threshold) || n->left<=j || n->right<=j ||
                    n->left>=t->node_count || n->right>=t->node_count ||
                    n->category_offset>t->category_count || n->category_count>t->category_count-n->category_offset ||
                    (n->categorical && !n->category_count) || (!n->categorical && n->category_count)) return GF_INVALID_FORMAT;
                for (k=0;k<n->category_count;++k) {
                    int32_t code=t->categories[n->category_offset+k];
                    if (code<0 || code>254 || (k && t->categories[n->category_offset+k-1]>=code)) return GF_INVALID_FORMAT;
                }
            }
        }
        for (j=1;j<t->node_count;++j) {
            size_t parents=0;
            for (k=0;k<j;++k) if (t->nodes[k].feature!=GF_TREE_LEAF) {
                if (t->nodes[k].left==j) ++parents;
                if (t->nodes[k].right==j) ++parents;
            }
            if (parents!=1) return GF_INVALID_FORMAT;
        }
    }
    return GF_OK;
}
static int gbdt_has_category(const gf_gbdt *m,size_t feature) {
    size_t i,j;
    for (i=0;i<m->tree_count;++i) for (j=0;j<m->trees[i].node_count;++j) {
        const gf_tree_node *n=&m->trees[i].nodes[j];
        if (n->feature==feature && n->categorical) return 1;
    }
    return 0;
}
static gf_status gbdt_array(json_writer *w,const gf_tree *t,unsigned field) {
    size_t i,j; gf_status status=literal(w,"["); if (status!=GF_OK) return status;
    for (i=0;i<t->node_count;++i) {
        const gf_tree_node *n=&t->nodes[i];
        if (i) { status=literal(w,","); if (status!=GF_OK) return status; }
        switch (field) {
        case 0: status=n->feature==GF_TREE_LEAF?literal(w,"-1"):integer(w,n->feature); break;
        case 1: status=write_number(w,n->feature==GF_TREE_LEAF?0:n->threshold); break;
        case 2: status=integer(w,n->feature==GF_TREE_LEAF?0:n->left); break;
        case 3: status=integer(w,n->feature==GF_TREE_LEAF?0:n->right); break;
        case 4: status=write_number(w,n->feature==GF_TREE_LEAF?n->value:0); break;
        case 5: status=write_number(w,n->gain); break;
        case 6: status=write_number(w,n->cover); break;
        case 7: status=literal(w,n->missing_left?"true":"false"); break;
        default:
            if (!n->categorical) status=literal(w,"null");
            else {
                status=literal(w,"["); if (status!=GF_OK) return status;
                for (j=0;j<n->category_count;++j) {
                    if (j) { status=literal(w,","); if (status!=GF_OK) return status; }
                    status=integer(w,(size_t)t->categories[n->category_offset+j]); if (status!=GF_OK) return status;
                }
                status=literal(w,"]");
            }
        }
        if (status!=GF_OK) return status;
    }
    return literal(w,"]");
}
static gf_status gbdt_write(json_writer *w,const gf_gbdt *m,const gf_label *labels,size_t label_count) {
    static const char *names[]={"\"feature\":","\"threshold\":","\"left\":","\"right\":","\"value\":",
                                "\"gain\":","\"cover\":","\"missing_left\":","\"categories\":"};
    size_t i,j,k; int any=0; double dummy; gf_status status=gbdt_writable(m,labels,label_count);
    if (status!=GF_OK) return status;
    status=gf_parse_float("0",1,&dummy); if (status!=GF_OK) return status;
    status=literal(w,m->classes?"{\"kind\":\"gbdt\",\"version\":2,\"data\":{\"task\":\"classification\",\"labels\":[":
                               "{\"kind\":\"gbdt\",\"version\":2,\"data\":{\"task\":\"regression\",\"labels\":[");
    if (status!=GF_OK) return status;
    for (i=0;i<label_count;++i) {
        if (i) { status=literal(w,","); if (status!=GF_OK) return status; }
        status=output_string(w,labels[i].data,labels[i].length); if (status!=GF_OK) return status;
    }
    status=literal(w,"],\"inputs\":"); if (status!=GF_OK) return status;
    status=integer(w,m->inputs); if (status!=GF_OK) return status;
    status=literal(w,",\"outputs\":"); if (status!=GF_OK) return status;
    status=integer(w,m->outputs); if (status!=GF_OK) return status;
    status=literal(w,",\"base\":"); if (status!=GF_OK) return status;
    status=values(w,m->base,m->outputs); if (status!=GF_OK) return status;
    status=literal(w,",\"gain\":["); if (status!=GF_OK) return status;
    for (i=0;i<m->inputs;++i) {
        double gain=0;
        for (j=0;j<m->tree_count;++j) for (k=0;k<m->trees[j].node_count;++k)
            if (m->trees[j].nodes[k].feature==i) gain+=m->trees[j].nodes[k].gain;
        if (!isfinite(gain)) return GF_OVERFLOW;
        if (i) { status=literal(w,","); if (status!=GF_OK) return status; }
        status=write_number(w,gain); if (status!=GF_OK) return status;
    }
    status=literal(w,"],\"categorical\":["); if (status!=GF_OK) return status;
    for (i=0;i<m->inputs;++i) if (gbdt_has_category(m,i)) {
        if (any) { status=literal(w,","); if (status!=GF_OK) return status; }
        status=integer(w,i); if (status!=GF_OK) return status; any=1;
    }
    status=literal(w,"],\"rounds\":"); if (status!=GF_OK) return status;
    status=integer(w,m->tree_count/m->outputs); if (status!=GF_OK) return status;
    status=literal(w,",\"best_loss\":"); if (status!=GF_OK) return status;
    status=write_number(w,m->best_loss); if (status!=GF_OK) return status;
    if (m->loss==GF_GBDT_QUANTILE) {
        status=literal(w,",\"loss\":\"quantile\",\"alpha\":"); if (status!=GF_OK) return status;
        status=write_number(w,m->quantile_alpha); if (status!=GF_OK) return status;
    }
    status=literal(w,",\"trees\":["); if (status!=GF_OK) return status;
    for (i=0;i<m->tree_count;++i) {
        if (i) { status=literal(w,","); if (status!=GF_OK) return status; }
        status=literal(w,"{"); if (status!=GF_OK) return status;
        for (j=0;j<9;++j) {
            if (j) { status=literal(w,","); if (status!=GF_OK) return status; }
            status=literal(w,names[j]); if (status!=GF_OK) return status;
            status=gbdt_array(w,&m->trees[i],(unsigned)j); if (status!=GF_OK) return status;
        }
        status=literal(w,"}"); if (status!=GF_OK) return status;
    }
    return literal(w,"]}}\n");
}
gf_status gf_gbdt_json_size(const gf_gbdt *model,const gf_label *labels,size_t label_count,size_t *size) {
    json_writer w={NULL,0}; gf_status status;
    if (!size) return GF_INVALID_ARGUMENT;
    status=gbdt_write(&w,model,labels,label_count); if (status!=GF_OK) return status;
    *size=w.count; return GF_OK;
}
gf_status gf_gbdt_json_write(const gf_gbdt *model,const gf_label *labels,size_t label_count,
                              char *output,size_t capacity,size_t *written) {
    size_t size; json_writer w; gf_status status;
    if (!output || !written) return GF_INVALID_ARGUMENT;
    status=gf_gbdt_json_size(model,labels,label_count,&size); if (status!=GF_OK) return status;
    if (capacity<size) return GF_BUFFER_TOO_SMALL;
    w.out=output; w.count=0; status=gbdt_write(&w,model,labels,label_count); if (status!=GF_OK) return status;
    *written=w.count; return GF_OK;
}

static int json_null(json_reader *r) {
    ws(r);
    if (r->length-r->pos>=4 && !memcmp(r->s+r->pos,"null",4)) { r->pos+=4; return 1; }
    return 0;
}
static gf_status gbdt_read_categories(json_reader *r,gf_gbdt_json_storage *s,size_t node_base,
                                       size_t category_base,size_t *category_used,size_t *count) {
    size_t n=0; gf_status status;
    if (json_null(r)) { *count=0; return GF_OK; }
    if (!take(r,'[')) return GF_INVALID_FORMAT;
    if (take(r,']')) { *count=0; return GF_OK; }
    for (;;) {
        gf_tree_node *node;
        if (n>=s->node_capacity-node_base) return GF_BUFFER_TOO_SMALL;
        node=&s->nodes[node_base+n];
        if (!json_null(r)) {
            size_t start=*category_used;
            if (!take(r,'[') || take(r,']')) return GF_INVALID_FORMAT;
            for (;;) {
                size_t value;
                status=nonnegative_size(r,&value); if (status!=GF_OK) return status;
                if (value>254) return GF_INVALID_FORMAT;
                if (*category_used>=s->category_capacity || !s->categories) return GF_BUFFER_TOO_SMALL;
                s->categories[(*category_used)++]=(int32_t)value;
                if (take(r,']')) break;
                if (!take(r,',')) return GF_INVALID_FORMAT;
            }
            node->categorical=1; node->category_offset=start-category_base; node->category_count=*category_used-start;
        }
        ++n;
        if (take(r,']')) break;
        if (!take(r,',')) return GF_INVALID_FORMAT;
    }
    *count=n; return GF_OK;
}
static gf_status gbdt_read_array(json_reader *r,gf_gbdt_json_storage *s,size_t base,
                                  unsigned field,size_t *count) {
    size_t n=0; gf_status status;
    if (field>=5 && json_null(r)) { *count=0; return GF_OK; }
    if (!take(r,'[')) return GF_INVALID_FORMAT;
    if (take(r,']')) { *count=0; return GF_OK; }
    for (;;) {
        gf_tree_node *node;
        if (n>=s->node_capacity-base) return GF_BUFFER_TOO_SMALL;
        node=&s->nodes[base+n];
        if (field==0 || field==2 || field==3) {
            size_t value;
            ws(r);
            if (field==0 && r->length-r->pos>=2 && r->s[r->pos]=='-' && r->s[r->pos+1]=='1') {
                r->pos+=2; node->feature=GF_TREE_LEAF;
            } else {
                status=nonnegative_size(r,&value); if (status!=GF_OK) return status;
                if (value>INT32_MAX) return GF_INVALID_FORMAT;
                if (field==0) node->feature=(uint32_t)value;
                else if (field==2) node->left=(uint32_t)value;
                else node->right=(uint32_t)value;
            }
        } else if (field==7) {
            status=boolean(r,&node->missing_left); if (status!=GF_OK) return status;
        } else {
            double value;
            status=number(r,&value); if (status!=GF_OK) return status;
            if (field==1) node->threshold=value;
            else if (field==4) node->value=value;
            else if (field==5) node->gain=value;
            else node->cover=value;
        }
        ++n;
        if (take(r,']')) break;
        if (!take(r,',')) return GF_INVALID_FORMAT;
    }
    *count=n; return GF_OK;
}
static gf_status gbdt_read_tree(json_reader *r,gf_gbdt_json_storage *s,size_t *node_used,
                                 size_t *category_used,gf_tree *tree) {
    static const char *names[]={"feature","threshold","left","right","value","gain","cover","missing_left","categories"};
    size_t lengths[9]={0,0,0,0,0,0,0,0,0},keylen,field,base=*node_used,catbase=*category_used;
    unsigned seen=0; char key[32]; gf_status status;
    if (!take(r,'{') || take(r,'}')) return GF_INVALID_FORMAT;
    for (;;) {
        if (!string(r,key,sizeof key,&keylen) || !take(r,':')) return GF_INVALID_FORMAT;
        for (field=0;field<9;++field) if (keylen==strlen(names[field]) && !strcmp(key,names[field])) break;
        if (field<9) {
            if (seen&(1u<<field)) return GF_INVALID_FORMAT;
            if (field==8) status=gbdt_read_categories(r,s,base,catbase,category_used,&lengths[field]);
            else status=gbdt_read_array(r,s,base,(unsigned)field,&lengths[field]);
            if (status!=GF_OK) return status;
            seen|=1u<<field;
        } else { status=skip(r,0); if (status!=GF_OK) return status; }
        if (take(r,'}')) break;
        if (!take(r,',')) return GF_INVALID_FORMAT;
    }
    if ((seen&31)!=31 || !lengths[0]) return GF_INVALID_FORMAT;
    for (field=1;field<9;++field)
        if ((field<5 || lengths[field]) && lengths[field]!=lengths[0]) return GF_INVALID_FORMAT;
    tree->nodes=s->nodes+base; tree->node_count=lengths[0];
    tree->categories=*category_used>catbase?s->categories+catbase:NULL;
    tree->category_count=*category_used-catbase; *node_used+=lengths[0];
    return GF_OK;
}
static gf_status gbdt_read_trees(json_reader *r,gf_gbdt_json_storage *s,size_t *count) {
    size_t n=0,nodes=0,categories=0; gf_status status;
    if (json_null(r)) { *count=0; return GF_OK; }
    if (!take(r,'[')) return GF_INVALID_FORMAT;
    if (take(r,']')) { *count=0; return GF_OK; }
    for (;;) {
        if (n==s->tree_capacity) return GF_BUFFER_TOO_SMALL;
        status=gbdt_read_tree(r,s,&nodes,&categories,&s->trees[n]); if (status!=GF_OK) return status;
        ++n;
        if (take(r,']')) break;
        if (!take(r,',')) return GF_INVALID_FORMAT;
    }
    *count=n; return GF_OK;
}
static gf_status gbdt_read_data(json_reader *r,gf_gbdt_json_storage *s,gf_gbdt *model,size_t *label_count) {
    unsigned seen=0; size_t keylen,labels=0,bases=0,trees=0,inputs=0,outputs=0; int classification=-1;
    gf_gbdt_loss loss=GF_GBDT_SQUARED_ERROR; double alpha=0,best_loss=0;
    char key[32],value[32]; gf_network_json_storage names; gf_status status;
    memset(&names,0,sizeof names); names.labels=s->labels; names.label_capacity=s->label_capacity;
    names.label_bytes=s->label_bytes; names.label_byte_capacity=s->label_byte_capacity;
    if (!take(r,'{') || take(r,'}')) return GF_INVALID_FORMAT;
    for (;;) {
        if (!string(r,key,sizeof key,&keylen) || !take(r,':')) return GF_INVALID_FORMAT;
        if (keylen==4 && !strcmp(key,"task")) {
            size_t len;
            if (seen&1 || !string(r,value,sizeof value,&len)) return GF_INVALID_FORMAT;
            if (len==10 && !strcmp(value,"regression")) classification=0;
            else if (len==14 && !strcmp(value,"classification")) classification=1;
            else return GF_INVALID_FORMAT;
            seen|=1;
        } else if (keylen==6 && !strcmp(key,"labels")) {
            if (seen&2) return GF_INVALID_FORMAT;
            status=network_labels(r,&names,&labels); if (status!=GF_OK) return status; seen|=2;
        } else if (keylen==6 && !strcmp(key,"inputs")) {
            if (seen&4) return GF_INVALID_FORMAT;
            status=positive_size(r,&inputs); if (status!=GF_OK) return status; seen|=4;
        } else if (keylen==7 && !strcmp(key,"outputs")) {
            if (seen&8) return GF_INVALID_FORMAT;
            status=positive_size(r,&outputs); if (status!=GF_OK) return status; seen|=8;
        } else if (keylen==4 && !strcmp(key,"base")) {
            if (seen&16) return GF_INVALID_FORMAT;
            status=array(r,s->base,s->base_capacity,&bases); if (status!=GF_OK) return status; seen|=16;
        } else if (keylen==5 && !strcmp(key,"trees")) {
            if (seen&32) return GF_INVALID_FORMAT;
            status=gbdt_read_trees(r,s,&trees); if (status!=GF_OK) return status; seen|=32;
        } else if (keylen==4 && !strcmp(key,"loss")) {
            size_t len;
            if (seen&64 || !string(r,value,sizeof value,&len)) return GF_INVALID_FORMAT;
            if (len==8 && !strcmp(value,"quantile")) loss=GF_GBDT_QUANTILE;
            else if (len==13 && !strcmp(value,"squared-error")) loss=GF_GBDT_SQUARED_ERROR;
            else return GF_INVALID_FORMAT;
            seen|=64;
        } else if (keylen==5 && !strcmp(key,"alpha")) {
            if (seen&128) return GF_INVALID_FORMAT;
            status=number(r,&alpha); if (status!=GF_OK) return status; seen|=128;
        } else if (keylen==9 && !strcmp(key,"best_loss")) {
            if (seen&256) return GF_INVALID_FORMAT;
            status=number(r,&best_loss); if (status!=GF_OK) return status; seen|=256;
        } else { status=skip(r,0); if (status!=GF_OK) return status; }
        if (take(r,'}')) break;
        if (!take(r,',')) return GF_INVALID_FORMAT;
    }
    if ((seen&61)!=61 || bases!=outputs || (classification==0 && labels) ||
        (classification==1 && labels<2)) return GF_INVALID_FORMAT;
    model->inputs=inputs; model->outputs=outputs; model->classes=classification?labels:0;
    model->base=s->base; model->trees=s->trees; model->tree_count=trees;
    model->loss=loss; model->quantile_alpha=alpha; model->best_loss=best_loss; *label_count=labels;
    return GF_OK;
}
gf_status gf_gbdt_json_read(const char *json,size_t length,gf_gbdt_json_storage *s,
                             gf_gbdt *model,size_t *label_count) {
    json_reader r; gf_gbdt parsed; size_t labels=0,keylen; unsigned seen=0;
    char key[32],value[32]; gf_status status;
    if (!json || !s || !model || !label_count || !s->trees || !s->nodes || !s->base) return GF_INVALID_ARGUMENT;
    if (s->tree_capacity>SIZE_MAX/sizeof(*s->trees) || s->node_capacity>SIZE_MAX/sizeof(*s->nodes) ||
        s->category_capacity>SIZE_MAX/sizeof(*s->categories) || s->base_capacity>SIZE_MAX/sizeof(*s->base) ||
        s->label_capacity>SIZE_MAX/sizeof(*s->labels)) return GF_OVERFLOW;
    memset(s->nodes,0,s->node_capacity*sizeof(*s->nodes));
    r.s=json; r.length=length; r.pos=0;
    if (!take(&r,'{') || take(&r,'}')) return GF_INVALID_FORMAT;
    for (;;) {
        if (!string(&r,key,sizeof key,&keylen) || !take(&r,':')) return GF_INVALID_FORMAT;
        if (keylen==4 && !strcmp(key,"kind")) {
            size_t len;
            if (seen&1 || !string(&r,value,sizeof value,&len) || len!=4 || strcmp(value,"gbdt")) return GF_INVALID_FORMAT;
            seen|=1;
        } else if (keylen==7 && !strcmp(key,"version")) {
            size_t start; double version;
            if (seen&2) return GF_INVALID_FORMAT;
            ws(&r); start=r.pos; status=number(&r,&version); if (status!=GF_OK) return status;
            if (r.pos-start!=1 || (version!=2 && version!=3)) return GF_INVALID_FORMAT;
            seen|=2;
        } else if (keylen==4 && !strcmp(key,"data")) {
            if (seen&4) return GF_INVALID_FORMAT;
            status=gbdt_read_data(&r,s,&parsed,&labels); if (status!=GF_OK) return status; seen|=4;
        } else { status=skip(&r,0); if (status!=GF_OK) return status; }
        if (take(&r,'}')) break;
        if (!take(&r,',')) return GF_INVALID_FORMAT;
    }
    ws(&r); if (seen!=7 || r.pos!=r.length) return GF_INVALID_FORMAT;
    status=gbdt_writable(&parsed,s->labels,labels); if (status!=GF_OK) return status;
    *model=parsed; *label_count=labels; return GF_OK;
}

static gf_status unsigned64(json_writer *w,uint64_t value) {
    char buffer[32]; int n=snprintf(buffer,sizeof buffer,"%llu",(unsigned long long)value);
    if (n<0 || (size_t)n>=sizeof buffer) return GF_OVERFLOW;
    return emit(w,buffer,(size_t)n);
}
static gf_status batch_network_write(json_writer *w,const gf_batch_network *bn,const gf_label *labels,size_t label_count) {
    static const char *const activations[]={"sigmoid","tanh","relu","linear","softmax"};
    size_t i,doubles,offsets,caches; double dummy; gf_status status;
    if (!bn || (label_count && !labels)) return GF_INVALID_ARGUMENT;
    status=gf_batch_network_workspace(bn,2,&doubles,&offsets,&caches); if (status!=GF_OK) return status;
    if (label_count && label_count!=bn->network->layers[bn->count-1].outputs) return GF_DIMENSION_MISMATCH;
    status=gf_parse_float("0",1,&dummy); if (status!=GF_OK) return status;
    status=literal(w,"{\"kind\":\"network\",\"version\":3,\"data\":{\"layers\":["); if (status!=GF_OK) return status;
    for (i=0;i<bn->count;++i) {
        const gf_dense_layer *layer=&bn->network->layers[i]; const gf_batch_layer *setting=&bn->layers[i];
        if (i) { status=literal(w,","); if (status!=GF_OK) return status; }
        status=literal(w,"{\"inputs\":"); if (status!=GF_OK) return status;
        status=integer(w,layer->inputs); if (status!=GF_OK) return status;
        status=literal(w,",\"outputs\":"); if (status!=GF_OK) return status;
        status=integer(w,layer->outputs); if (status!=GF_OK) return status;
        status=literal(w,",\"weights\":"); if (status!=GF_OK) return status;
        status=values(w,layer->weights,layer->inputs*layer->outputs); if (status!=GF_OK) return status;
        status=literal(w,",\"biases\":"); if (status!=GF_OK) return status;
        status=values(w,layer->biases,layer->outputs); if (status!=GF_OK) return status;
        status=literal(w,",\"activation\":"); if (status!=GF_OK) return status;
        status=output_string(w,activations[layer->activation],strlen(activations[layer->activation])); if (status!=GF_OK) return status;
        if (setting->dropout>0) {
            status=literal(w,",\"dropout\":"); if (status!=GF_OK) return status;
            status=write_number(w,setting->dropout); if (status!=GF_OK) return status;
        }
        if (setting->state) {
            const gf_batchnorm *b=setting->state;
            status=gf_batchnorm_validate(b); if (status!=GF_OK) return status;
            if (b->steps>INT64_MAX || b->config.warmup>INT64_MAX) return GF_OVERFLOW;
            status=literal(w,setting->normalize_inputs?",\"batch_norm\":{\"inputs\":true,\"momentum\":" :
                                                          ",\"batch_norm\":{\"momentum\":"); if (status!=GF_OK) return status;
            status=write_number(w,b->config.momentum); if (status!=GF_OK) return status;
            status=literal(w,",\"eps\":"); if (status!=GF_OK) return status;
            status=write_number(w,b->config.epsilon); if (status!=GF_OK) return status;
            status=literal(w,",\"r_max\":"); if (status!=GF_OK) return status;
            status=write_number(w,b->config.r_max); if (status!=GF_OK) return status;
            status=literal(w,",\"d_max\":"); if (status!=GF_OK) return status;
            status=write_number(w,b->config.d_max); if (status!=GF_OK) return status;
            status=literal(w,",\"warmup\":"); if (status!=GF_OK) return status;
            status=unsigned64(w,b->config.warmup); if (status!=GF_OK) return status;
            status=literal(w,",\"gain\":"); if (status!=GF_OK) return status;
            status=values(w,b->gain,b->dimensions); if (status!=GF_OK) return status;
            status=literal(w,",\"shift\":"); if (status!=GF_OK) return status;
            status=values(w,b->shift,b->dimensions); if (status!=GF_OK) return status;
            status=literal(w,",\"mean\":"); if (status!=GF_OK) return status;
            status=values(w,b->mean,b->dimensions); if (status!=GF_OK) return status;
            status=literal(w,",\"var\":"); if (status!=GF_OK) return status;
            status=values(w,b->variance,b->dimensions); if (status!=GF_OK) return status;
            status=literal(w,",\"steps\":"); if (status!=GF_OK) return status;
            status=unsigned64(w,b->steps); if (status!=GF_OK) return status;
            status=literal(w,"}"); if (status!=GF_OK) return status;
        }
        status=literal(w,"}"); if (status!=GF_OK) return status;
    }
    status=literal(w,"],\"labels\":["); if (status!=GF_OK) return status;
    for (i=0;i<label_count;++i) {
        if (i) { status=literal(w,","); if (status!=GF_OK) return status; }
        status=output_string(w,labels[i].data,labels[i].length); if (status!=GF_OK) return status;
    }
    return literal(w,"]}}\n");
}
gf_status gf_batch_network_json_size(const gf_batch_network *network,const gf_label *labels,size_t label_count,size_t *size) {
    json_writer w={NULL,0}; gf_status status;
    if (!size) return GF_INVALID_ARGUMENT;
    status=batch_network_write(&w,network,labels,label_count); if (status!=GF_OK) return status;
    *size=w.count; return GF_OK;
}
gf_status gf_batch_network_json_write(const gf_batch_network *network,const gf_label *labels,size_t label_count,
                                       char *output,size_t capacity,size_t *written) {
    size_t size; json_writer w; gf_status status;
    if (!output || !written) return GF_INVALID_ARGUMENT;
    status=gf_batch_network_json_size(network,labels,label_count,&size); if (status!=GF_OK) return status;
    if (capacity<size) return GF_BUFFER_TOO_SMALL;
    w.out=output; w.count=0; status=batch_network_write(&w,network,labels,label_count); if (status!=GF_OK) return status;
    *written=w.count; return GF_OK;
}

/* Native optimizer checkpoints retain the flattened C parameter order. */
static gf_status optimizer_valid(const gf_optimizer *o) {
    size_t i;
    if (!o || !o->parameters || o->kind<GF_OPT_SGD || o->kind>GF_OPT_ADAM ||
        !isfinite(o->beta1) || o->beta1<0 || o->beta1>=1 ||
        !isfinite(o->beta2) || o->beta2<0 || o->beta2>=1 ||
        !isfinite(o->epsilon) || o->epsilon<=0 ||
        !isfinite(o->clip_norm) || o->clip_norm<0 ||
        !isfinite(o->weight_decay) || o->weight_decay<0 ||
        (o->kind!=GF_OPT_SGD && !o->first) ||
        (o->kind==GF_OPT_ADAM && (!o->second || o->first==o->second))) return GF_INVALID_ARGUMENT;
    if (o->parameters>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    if (o->kind!=GF_OPT_SGD) for (i=0;i<o->parameters;++i) {
        if (!isfinite(o->first[i]) || (o->kind==GF_OPT_ADAM &&
            (!isfinite(o->second[i]) || o->second[i]<0))) return GF_INVALID_ARGUMENT;
    }
    return GF_OK;
}
static gf_status read_uint64(json_reader *r,uint64_t *out) {
    uint64_t value=0; ws(r);
    if (r->pos==r->length || !digit(r->s[r->pos])) return GF_INVALID_FORMAT;
    if (r->s[r->pos]=='0') ++r->pos;
    else while (r->pos<r->length && digit(r->s[r->pos])) {
        unsigned d=(unsigned)(r->s[r->pos++]-'0');
        if (value>(UINT64_MAX-d)/10) return GF_OVERFLOW;
        value=value*10+d;
    }
    *out=value; return GF_OK;
}
gf_status gf_optimizer_json_read(const char *json,size_t length,gf_optimizer *optimizer,
                                 double *first,double *second,size_t capacity) {
    json_reader r; gf_optimizer o; size_t nfirst=0,nsecond=0,n; unsigned seen=0;
    gf_status status; char key[32],kind[16]; uint64_t version=0;
    if (!json || !optimizer || (first && first==second)) return GF_INVALID_ARGUMENT;
    memset(&o,0,sizeof o); o.first=first; o.second=second;
    r.s=json; r.length=length; r.pos=0;
    if (!take(&r,'{') || take(&r,'}')) return GF_INVALID_FORMAT;
    for (;;) {
        unsigned bit=0;
        if (!string(&r,key,sizeof key,&n) || !take(&r,':')) return GF_INVALID_FORMAT;
        if (!strcmp(key,"version")) bit=1u;
        else if (!strcmp(key,"kind")) bit=2u;
        else if (!strcmp(key,"parameters")) bit=4u;
        else if (!strcmp(key,"step")) bit=8u;
        else if (!strcmp(key,"beta1")) bit=16u;
        else if (!strcmp(key,"beta2")) bit=32u;
        else if (!strcmp(key,"epsilon")) bit=64u;
        else if (!strcmp(key,"clip_norm")) bit=128u;
        else if (!strcmp(key,"weight_decay")) bit=256u;
        else if (!strcmp(key,"first")) bit=512u;
        else if (!strcmp(key,"second")) bit=1024u;
        if (bit && (seen&bit)) return GF_INVALID_FORMAT;
        seen|=bit;
        switch (bit) {
        case 1: status=read_uint64(&r,&version); break;
        case 2:
            if (!string(&r,kind,sizeof kind,&n) || n>=sizeof kind) return GF_INVALID_FORMAT;
            if (!strcmp(kind,"sgd")) o.kind=GF_OPT_SGD;
            else if (!strcmp(kind,"momentum")) o.kind=GF_OPT_MOMENTUM;
            else if (!strcmp(kind,"adam")) o.kind=GF_OPT_ADAM;
            else return GF_INVALID_FORMAT;
            status=GF_OK; break;
        case 4: status=nonnegative_size(&r,&o.parameters); break;
        case 8: status=read_uint64(&r,&o.step); break;
        case 16: status=number(&r,&o.beta1); break;
        case 32: status=number(&r,&o.beta2); break;
        case 64: status=number(&r,&o.epsilon); break;
        case 128: status=number(&r,&o.clip_norm); break;
        case 256: status=number(&r,&o.weight_decay); break;
        case 512: status=array(&r,first,first?capacity:0,&nfirst); break;
        case 1024: status=array(&r,second,second?capacity:0,&nsecond); break;
        default: status=skip(&r,0); break;
        }
        if (status!=GF_OK) return status;
        if (take(&r,'}')) break;
        if (!take(&r,',')) return GF_INVALID_FORMAT;
    }
    ws(&r);
    if (r.pos!=r.length || seen!=2047u || version!=1 ||
        nfirst!=(o.kind==GF_OPT_SGD?0:o.parameters) ||
        nsecond!=(o.kind==GF_OPT_ADAM?o.parameters:0)) return GF_INVALID_FORMAT;
    status=optimizer_valid(&o); if (status!=GF_OK) return status==GF_OVERFLOW?status:GF_INVALID_FORMAT;
    *optimizer=o; return GF_OK;
}
static gf_status optimizer_write(json_writer *w,const gf_optimizer *o) {
    static const char *const names[]={"sgd","momentum","adam"};
    gf_status status; double dummy;
    status=optimizer_valid(o); if (status!=GF_OK) return status;
    status=gf_parse_float("0",1,&dummy); if (status!=GF_OK) return status;
#define OPT_EMIT(call) do { status=(call); if (status!=GF_OK) return status; } while (0)
    OPT_EMIT(literal(w,"{\"version\":1,\"kind\":\""));
    OPT_EMIT(literal(w,names[o->kind])); OPT_EMIT(literal(w,"\",\"parameters\":"));
    OPT_EMIT(integer(w,o->parameters)); OPT_EMIT(literal(w,",\"step\":"));
    OPT_EMIT(unsigned64(w,o->step)); OPT_EMIT(literal(w,",\"beta1\":"));
    OPT_EMIT(write_number(w,o->beta1)); OPT_EMIT(literal(w,",\"beta2\":"));
    OPT_EMIT(write_number(w,o->beta2)); OPT_EMIT(literal(w,",\"epsilon\":"));
    OPT_EMIT(write_number(w,o->epsilon)); OPT_EMIT(literal(w,",\"clip_norm\":"));
    OPT_EMIT(write_number(w,o->clip_norm)); OPT_EMIT(literal(w,",\"weight_decay\":"));
    OPT_EMIT(write_number(w,o->weight_decay)); OPT_EMIT(literal(w,",\"first\":"));
    OPT_EMIT(values(w,o->first,o->kind==GF_OPT_SGD?0:o->parameters));
    OPT_EMIT(literal(w,",\"second\":"));
    OPT_EMIT(values(w,o->second,o->kind==GF_OPT_ADAM?o->parameters:0));
    OPT_EMIT(literal(w,"}\n"));
#undef OPT_EMIT
    return GF_OK;
}
gf_status gf_optimizer_json_size(const gf_optimizer *optimizer,size_t *size) {
    json_writer w={NULL,0}; gf_status status;
    if (!size) return GF_INVALID_ARGUMENT;
    status=optimizer_write(&w,optimizer); if (status!=GF_OK) return status;
    *size=w.count; return GF_OK;
}
gf_status gf_optimizer_json_write(const gf_optimizer *optimizer,char *output,size_t capacity,size_t *written) {
    size_t size; json_writer w; gf_status status;
    if (!output || !written) return GF_INVALID_ARGUMENT;
    status=gf_optimizer_json_size(optimizer,&size); if (status!=GF_OK) return status;
    if (capacity<size) return GF_BUFFER_TOO_SMALL;
    w.out=output; w.count=0; status=optimizer_write(&w,optimizer); if (status!=GF_OK) return status;
    *written=w.count; return GF_OK;
}

/* The Go optimizer groups state by parameter slice; dense C state is flat. */
static gf_status go_optimizer_layout(const gf_dense_network *net,size_t key,size_t *offset,size_t *count) {
    size_t i,base=0,layer,kind,keys;
    if (net->count>SIZE_MAX/4) return GF_OVERFLOW;
    keys=4*net->count; if (key>=keys) return GF_INVALID_FORMAT;
    if (key<2*net->count) { layer=key/2; kind=key%2; }
    else { key-=2*net->count; layer=key/2; kind=2+key%2; }
    for (i=0;i<layer;++i) {
        const gf_dense_layer *l=net->layers+i;
        base+=l->inputs*l->outputs+l->outputs+(l->gain?2*l->outputs:0);
    }
    {
        const gf_dense_layer *l=net->layers+layer; size_t weights=l->inputs*l->outputs;
        if (kind>=2 && !l->gain) return GF_INVALID_FORMAT;
        if (kind==0) { *offset=base; *count=weights; }
        else if (kind==1) { *offset=base+weights; *count=l->outputs; }
        else { *offset=base+weights+l->outputs+(kind-2)*l->outputs; *count=l->outputs; }
    }
    return GF_OK;
}
static gf_status go_map_key(json_reader *r,size_t *out) {
    char text[32]; size_t len,i,v=0;
    if (!string(r,text,sizeof text,&len) || !len || len>=sizeof text || (len>1 && text[0]=='0'))
        return GF_INVALID_FORMAT;
    for (i=0;i<len;++i) {
        unsigned digit_value;
        if (!digit(text[i])) return GF_INVALID_FORMAT;
        digit_value=(unsigned)(text[i]-'0');
        if (v>(SIZE_MAX-digit_value)/10) return GF_OVERFLOW;
        v=v*10+digit_value;
    }
    *out=v; return GF_OK;
}
static gf_status go_optimizer_map(json_reader *r,const gf_dense_network *net,double *storage,size_t capacity,
                                   unsigned char *marks,unsigned char bit,uint64_t *step,int *has_step) {
    size_t key,offset,count,n; gf_status status;
    ws(r);
    if (r->length-r->pos>=4 && !memcmp(r->s+r->pos,"null",4)) { r->pos+=4; return GF_OK; }
    if (!take(r,'{')) return GF_INVALID_FORMAT;
    if (take(r,'}')) return GF_OK;
    for (;;) {
        status=go_map_key(r,&key); if (status!=GF_OK) return status;
        status=go_optimizer_layout(net,key,&offset,&count); if (status!=GF_OK) return status;
        if ((marks[key]&bit) || !take(r,':')) return GF_INVALID_FORMAT;
        marks[key]|=bit;
        if (bit==8) {
            uint64_t value;
            status=read_uint64(r,&value); if (status!=GF_OK) return status;
            if (!value || value>INT64_MAX || (*has_step && value!=*step)) return GF_INVALID_FORMAT;
            *step=value; *has_step=1;
        } else {
            if (!storage || offset>capacity || count>capacity-offset) return GF_BUFFER_TOO_SMALL;
            status=array(r,storage+offset,count,&n); if (status!=GF_OK) return status;
            if (n!=count) return GF_INVALID_FORMAT;
        }
        if (take(r,'}')) return GF_OK;
        if (!take(r,',')) return GF_INVALID_FORMAT;
    }
}
static gf_status go_optimizer_data(json_reader *r,const gf_dense_network *net,gf_optimizer *o,
                                    double *first,double *second,size_t capacity,unsigned char *marks) {
    size_t n,i,offset,count; unsigned seen=0; uint64_t step=0; int has_step=0; gf_status status;
    char key[32],kind[16];
    if (!take(r,'{') || take(r,'}')) return GF_INVALID_FORMAT;
    for (;;) {
        unsigned bit=0;
        if (!string(r,key,sizeof key,&n) || !take(r,':')) return GF_INVALID_FORMAT;
        if (!strcmp(key,"kind")) bit=1;
        else if (!strcmp(key,"beta")) bit=2;
        else if (!strcmp(key,"beta1")) bit=4;
        else if (!strcmp(key,"beta2")) bit=8;
        else if (!strcmp(key,"eps")) bit=16;
        else if (!strcmp(key,"velocity")) bit=32;
        else if (!strcmp(key,"m")) bit=64;
        else if (!strcmp(key,"v")) bit=128;
        else if (!strcmp(key,"t")) bit=256;
        if (bit && (seen&bit)) return GF_INVALID_FORMAT;
        seen|=bit;
        switch (bit) {
        case 1:
            if (!string(r,kind,sizeof kind,&n) || n>=sizeof kind) return GF_INVALID_FORMAT;
            if (!strcmp(kind,"sgd")) o->kind=GF_OPT_SGD;
            else if (!strcmp(kind,"momentum")) o->kind=GF_OPT_MOMENTUM;
            else if (!strcmp(kind,"adam")) o->kind=GF_OPT_ADAM;
            else return GF_INVALID_FORMAT;
            status=GF_OK; break;
        case 2: case 4: status=number(r,&o->beta1); break;
        case 8: status=number(r,&o->beta2); break;
        case 16: status=number(r,&o->epsilon); break;
        case 32: status=go_optimizer_map(r,net,first,capacity,marks,1,&step,&has_step); break;
        case 64: status=go_optimizer_map(r,net,first,capacity,marks,2,&step,&has_step); break;
        case 128: status=go_optimizer_map(r,net,second,capacity,marks,4,&step,&has_step); break;
        case 256: status=go_optimizer_map(r,net,NULL,0,marks,8,&step,&has_step); break;
        default: status=skip(r,0); break;
        }
        if (status!=GF_OK) return status;
        if (take(r,'}')) break;
        if (!take(r,',')) return GF_INVALID_FORMAT;
    }
    if (!(seen&1) || ((seen&2) && (seen&4))) return GF_INVALID_FORMAT;
    if (o->kind==GF_OPT_SGD && (seen&(2|4|8|16|32|64|128|256))) return GF_INVALID_FORMAT;
    if (o->kind==GF_OPT_MOMENTUM && (seen&(4|8|16|64|128|256))) return GF_INVALID_FORMAT;
    if (o->kind==GF_OPT_ADAM && (seen&(2|32))) return GF_INVALID_FORMAT;
    if (o->kind==GF_OPT_ADAM && !(seen&16)) return GF_INVALID_FORMAT;
    for (i=0;i<4*net->count;++i) {
        status=go_optimizer_layout(net,i,&offset,&count);
        if (status==GF_INVALID_FORMAT) { if (marks[i]) return GF_INVALID_FORMAT; continue; }
        if (status!=GF_OK) return status;
        if (o->kind==GF_OPT_ADAM && marks[i] && marks[i]!=14) return GF_INVALID_FORMAT;
        if (o->kind==GF_OPT_ADAM && has_step && marks[i]!=14) return GF_INVALID_FORMAT;
    }
    o->step=step; status=optimizer_valid(o);
    return status==GF_OK ? GF_OK : (status==GF_OVERFLOW?status:GF_INVALID_FORMAT);
}
gf_status gf_optimizer_go_json_read(const char *json,size_t length,const gf_dense_network *net,
                                     gf_optimizer *optimizer,double *first,double *second,size_t capacity,
                                     unsigned char *marks,size_t mark_capacity) {
    json_reader r; gf_optimizer o; size_t pred,train,parameters,n; unsigned seen=0; gf_status status; char key[32],kind[24];
    if (!json || !optimizer || !marks || (first && first==second)) return GF_INVALID_ARGUMENT;
    status=gf_dense_requirements(net,&pred,&train); if (status!=GF_OK) return status;
    if (net->count>SIZE_MAX/4) return GF_OVERFLOW;
    if (mark_capacity<4*net->count) return GF_BUFFER_TOO_SMALL;
    parameters=train-2*pred;
    if ((first || second) && capacity<parameters) return GF_BUFFER_TOO_SMALL;
    if (first) memset(first,0,parameters*sizeof(double));
    if (second) memset(second,0,parameters*sizeof(double));
    memset(marks,0,4*net->count); memset(&o,0,sizeof o);
    o.parameters=parameters; o.first=first; o.second=second; o.epsilon=1e-8;
    r.s=json; r.length=length; r.pos=0;
    if (!take(&r,'{') || take(&r,'}')) return GF_INVALID_FORMAT;
    for (;;) {
        unsigned bit=0; uint64_t version;
        if (!string(&r,key,sizeof key,&n) || !take(&r,':')) return GF_INVALID_FORMAT;
        if (!strcmp(key,"kind")) bit=1; else if (!strcmp(key,"version")) bit=2; else if (!strcmp(key,"data")) bit=4;
        if (bit && seen&bit) return GF_INVALID_FORMAT;
        seen|=bit;
        if (bit==1) {
            if (!string(&r,kind,sizeof kind,&n) || n!=9 || strcmp(kind,"optimizer")) return GF_INVALID_FORMAT;
            status=GF_OK;
        } else if (bit==2) {
            status=read_uint64(&r,&version); if (status==GF_OK && version!=2 && version!=3) return GF_INVALID_FORMAT;
        } else if (bit==4) status=go_optimizer_data(&r,net,&o,first,second,capacity,marks);
        else status=skip(&r,0);
        if (status!=GF_OK) return status;
        if (take(&r,'}')) break;
        if (!take(&r,',')) return GF_INVALID_FORMAT;
    }
    ws(&r); if (r.pos!=r.length || seen!=7) return GF_INVALID_FORMAT;
    *optimizer=o; return GF_OK;
}
static gf_status go_optimizer_write_map(json_writer *w,const gf_dense_network *net,const gf_optimizer *o,
                                         const double *data,int steps) {
    size_t i,offset,count; int first_entry=1; gf_status status;
    status=literal(w,"{"); if (status!=GF_OK) return status;
    for (i=0;i<4*net->count;++i) {
        status=go_optimizer_layout(net,i,&offset,&count);
        if (status==GF_INVALID_FORMAT) continue;
        if (status!=GF_OK) return status;
        if (!first_entry) { status=literal(w,","); if (status!=GF_OK) return status; }
        first_entry=0;
        status=literal(w,"\""); if (status!=GF_OK) return status;
        status=integer(w,i); if (status!=GF_OK) return status;
        status=literal(w,"\":"); if (status!=GF_OK) return status;
        status=steps?unsigned64(w,o->step):values(w,data+offset,count);
        if (status!=GF_OK) return status;
    }
    return literal(w,"}");
}
static gf_status go_optimizer_write(json_writer *w,const gf_dense_network *net,const gf_optimizer *o) {
    size_t pred,train,i; double dummy; gf_status status;
    status=gf_dense_requirements(net,&pred,&train); if (status!=GF_OK) return status;
    if (net->count>SIZE_MAX/4) return GF_OVERFLOW;
    status=optimizer_valid(o); if (status!=GF_OK) return status;
    if (o->parameters!=train-2*pred) return GF_DIMENSION_MISMATCH;
    if (o->kind==GF_OPT_ADAM && o->step>INT64_MAX) return GF_OVERFLOW;
    if (o->kind==GF_OPT_ADAM && !o->step) for (i=0;i<o->parameters;++i)
        if (o->first[i]!=0 || o->second[i]!=0) return GF_INVALID_ARGUMENT;
    status=gf_parse_float("0",1,&dummy); if (status!=GF_OK) return status;
#define GO_OPT_EMIT(call) do { status=(call); if (status!=GF_OK) return status; } while (0)
    GO_OPT_EMIT(literal(w,"{\"kind\":\"optimizer\",\"version\":2,\"data\":{\"kind\":\""));
    GO_OPT_EMIT(literal(w,o->kind==GF_OPT_SGD?"sgd":(o->kind==GF_OPT_MOMENTUM?"momentum":"adam")));
    GO_OPT_EMIT(literal(w,"\""));
    if (o->kind==GF_OPT_MOMENTUM) {
        GO_OPT_EMIT(literal(w,",\"beta\":")); GO_OPT_EMIT(write_number(w,o->beta1));
        GO_OPT_EMIT(literal(w,",\"velocity\":")); GO_OPT_EMIT(go_optimizer_write_map(w,net,o,o->first,0));
    } else if (o->kind==GF_OPT_ADAM) {
        GO_OPT_EMIT(literal(w,",\"beta1\":")); GO_OPT_EMIT(write_number(w,o->beta1));
        GO_OPT_EMIT(literal(w,",\"beta2\":")); GO_OPT_EMIT(write_number(w,o->beta2));
        GO_OPT_EMIT(literal(w,",\"eps\":")); GO_OPT_EMIT(write_number(w,o->epsilon));
        if (o->step) {
            GO_OPT_EMIT(literal(w,",\"m\":")); GO_OPT_EMIT(go_optimizer_write_map(w,net,o,o->first,0));
            GO_OPT_EMIT(literal(w,",\"v\":")); GO_OPT_EMIT(go_optimizer_write_map(w,net,o,o->second,0));
            GO_OPT_EMIT(literal(w,",\"t\":")); GO_OPT_EMIT(go_optimizer_write_map(w,net,o,NULL,1));
        }
    }
    GO_OPT_EMIT(literal(w,"}}\n"));
#undef GO_OPT_EMIT
    return GF_OK;
}
gf_status gf_optimizer_go_json_size(const gf_dense_network *net,const gf_optimizer *o,size_t *size) {
    json_writer w={NULL,0}; gf_status status;
    if (!size) return GF_INVALID_ARGUMENT;
    status=go_optimizer_write(&w,net,o); if (status==GF_OK) *size=w.count;
    return status;
}
gf_status gf_optimizer_go_json_write(const gf_dense_network *net,const gf_optimizer *o,
                                      char *output,size_t capacity,size_t *written) {
    size_t size; json_writer w; gf_status status;
    if (!output || !written) return GF_INVALID_ARGUMENT;
    status=gf_optimizer_go_json_size(net,o,&size); if (status!=GF_OK) return status;
    if (capacity<size) return GF_BUFFER_TOO_SMALL;
    w.out=output; w.count=0; status=go_optimizer_write(&w,net,o);
    if (status==GF_OK) *written=w.count;
    return status;
}

static const char *const raw_family_names[]={"","mass","length","volume","data","power","energy","voltage","current","frequency","speed"};
static const char *const raw_family_bases[]={"","g","m","l","b","w","wh","v","a","hz","m/s"};
static gf_status raw_go_model_write(json_writer *w,const gf_raw_model *m,
                                    const gf_label *names,size_t name_count,gf_label target,
                                    gf_scale_method scale_method) {
    size_t i,j,n,cols; gf_status status; double locale_check;
    const gf_pipeline *p;
#define MODEL_EMIT(call) do { status=(call); if (status!=GF_OK) return status; } while (0)
    status=gf_raw_model_validate(m); if (status!=GF_OK) return status;
    if (!names || !name_count || !target.data || !target.length || m->feature_order ||
        m->calibration || m->has_threshold || m->has_target_scaler ||
        (m->kind!=GF_MODEL_LINEAR && m->kind!=GF_MODEL_LOGISTIC)) return GF_INVALID_ARGUMENT;
    p=m->pipeline; n=p->feature_count; cols=p->column_count;
    if (name_count>SIZE_MAX/sizeof(*names)) return GF_OVERFLOW;
    if (m->kind==GF_MODEL_LOGISTIC &&
        (m->label_count>SIZE_MAX/n || m->label_count*n>SIZE_MAX/sizeof(double))) return GF_OVERFLOW;
    if (p->offsets && scale_method!=GF_STANDARDIZE && scale_method!=GF_MIN_MAX) return GF_INVALID_ARGUMENT;
    for (i=0;i<cols;) {
        const gf_pipeline_column *c=p->columns+i;
        size_t base=i;
        if (c->input_column>=name_count ||
            (c->kind==GF_COLUMN_COORDINATES ? c->width!=5 : c->kind!=GF_COLUMN_VECTOR && c->width!=1) ||
            (c->kind!=GF_COLUMN_NUMBER && c->kind!=GF_COLUMN_FORMATTED_NUMBER &&
             c->kind!=GF_COLUMN_BOOLEAN && c->kind!=GF_COLUMN_DURATION && c->kind!=GF_COLUMN_VECTOR &&
             c->kind!=GF_COLUMN_COORDINATES) ||
            (c->kind!=GF_COLUMN_FORMATTED_NUMBER && c->kind!=GF_COLUMN_VECTOR &&
             c->kind!=GF_COLUMN_COORDINATES && c->encoder) ||
            (c->impute_empty && !c->impute_missing)) return GF_INVALID_ARGUMENT;
        if (c->kind==GF_COLUMN_VECTOR) {
            const gf_pipeline_vector *vector=(const gf_pipeline_vector *)c->encoder;
            if (!vector || (vector->fills!=NULL)!=c->impute_missing) return GF_INVALID_ARGUMENT;
        } else if (c->kind==GF_COLUMN_COORDINATES && (c->encoder!=NULL)!=c->impute_missing) {
            return GF_INVALID_ARGUMENT;
        }
        if (!names[c->input_column].data || !names[c->input_column].length ||
            (names[c->input_column].length==target.length &&
             !memcmp(names[c->input_column].data,target.data,target.length))) return GF_INVALID_ARGUMENT;
        if (i+1<cols && p->columns[i+1].kind==GF_COLUMN_MISSING_INDICATOR) {
            const gf_pipeline_column *indicator=p->columns+i+1;
            if (indicator->input_column!=c->input_column || indicator->width!=1 || indicator->encoder ||
                indicator->impute_empty || indicator->impute_missing) return GF_INVALID_ARGUMENT;
            i+=2;
        } else ++i;
        for (j=0;j<base;++j) if (p->columns[j].kind!=GF_COLUMN_MISSING_INDICATOR &&
            (p->columns[j].input_column==c->input_column ||
             (names[p->columns[j].input_column].length==names[c->input_column].length &&
              !memcmp(names[p->columns[j].input_column].data,names[c->input_column].data,
                      names[c->input_column].length)))) return GF_INVALID_ARGUMENT;
    }
    MODEL_EMIT(gf_parse_float("0",1,&locale_check));
    MODEL_EMIT(literal(w,"{\"kind\":\"model\",\"version\":2,\"data\":{\"task\":\""));
    MODEL_EMIT(literal(w,m->task==GF_MODEL_REGRESSION?"regression":"classification"));
    MODEL_EMIT(literal(w,"\",\"target\":")); MODEL_EMIT(output_string(w,target.data,target.length));
    MODEL_EMIT(literal(w,",\"columns\":["));
    for (i=0,j=0;i<cols;) {
        const gf_pipeline_column *c=p->columns+i; int indicator=i+1<cols && p->columns[i+1].kind==GF_COLUMN_MISSING_INDICATOR;
        const char *kind=(c->kind==GF_COLUMN_NUMBER || c->kind==GF_COLUMN_FORMATTED_NUMBER)?
                         "numeric":c->kind==GF_COLUMN_BOOLEAN?"boolean":c->kind==GF_COLUMN_VECTOR?"vector":
                         c->kind==GF_COLUMN_COORDINATES?"coordinates":"duration";
        if (j++) MODEL_EMIT(literal(w,","));
        MODEL_EMIT(literal(w,"{\"name\":"));
        MODEL_EMIT(output_string(w,names[c->input_column].data,names[c->input_column].length));
        MODEL_EMIT(literal(w,",\"kind\":")); MODEL_EMIT(output_string(w,kind,strlen(kind)));
        if (c->kind==GF_COLUMN_FORMATTED_NUMBER) {
            const gf_number_format *format=(const gf_number_format *)c->encoder;
            MODEL_EMIT(literal(w,",\"decimal\":")); MODEL_EMIT(output_string(w,&format->decimal,1));
            if (format->family!=GF_UNIT_NONE) {
                const char *base=raw_family_bases[format->family],*family=raw_family_names[format->family];
                MODEL_EMIT(literal(w,",\"unit\":")); MODEL_EMIT(output_string(w,base,strlen(base)));
                MODEL_EMIT(literal(w,",\"family\":")); MODEL_EMIT(output_string(w,family,strlen(family)));
            } else if (format->unit_length) {
                MODEL_EMIT(literal(w,",\"unit\":"));
                MODEL_EMIT(output_string(w,format->unit,format->unit_length));
            }
        }
        if (c->kind==GF_COLUMN_VECTOR) {
            const gf_pipeline_vector *vector=(const gf_pipeline_vector *)c->encoder;
            MODEL_EMIT(literal(w,",\"size\":")); MODEL_EMIT(integer(w,c->width));
            if (vector->fills) {
                MODEL_EMIT(literal(w,",\"fills\":")); MODEL_EMIT(values(w,vector->fills,c->width));
            }
        } else if (c->kind==GF_COLUMN_COORDINATES && c->impute_missing) {
            const gf_pipeline_coordinates *coordinate=(const gf_pipeline_coordinates *)c->encoder;
            const double fills[2]={coordinate->latitude,coordinate->longitude};
            MODEL_EMIT(literal(w,",\"fills\":")); MODEL_EMIT(values(w,fills,2));
        } else if (c->impute_missing) {
            MODEL_EMIT(literal(w,",\"fill\":")); MODEL_EMIT(write_number(w,c->imputed_value));
        }
        if (indicator) MODEL_EMIT(literal(w,",\"indicator\":true"));
        MODEL_EMIT(literal(w,"}")); i+=1+(size_t)indicator;
    }
    MODEL_EMIT(literal(w,"]"));
    if (p->offsets) {
        MODEL_EMIT(literal(w,",\"scaler\":{\"method\":\""));
        MODEL_EMIT(literal(w,scale_method==GF_STANDARDIZE?"standardize":"min-max"));
        MODEL_EMIT(literal(w,"\",\"offset\":")); MODEL_EMIT(values(w,p->offsets,n));
        MODEL_EMIT(literal(w,",\"factor\":")); MODEL_EMIT(values(w,p->factors,n));
        MODEL_EMIT(literal(w,"}"));
    }
    if (m->kind==GF_MODEL_LINEAR) {
        MODEL_EMIT(literal(w,",\"linear\":{\"weights\":"));
        MODEL_EMIT(values(w,m->predictor.linear.weights,n));
        MODEL_EMIT(literal(w,",\"bias\":")); MODEL_EMIT(write_number(w,m->predictor.linear.bias));
        MODEL_EMIT(literal(w,"}"));
    } else {
        size_t classes=m->label_count;
        MODEL_EMIT(literal(w,",\"logistic\":{\"labels\":["));
        for (i=0;i<classes;++i) {
            if (i) MODEL_EMIT(literal(w,","));
            MODEL_EMIT(output_string(w,m->labels[i].data,m->labels[i].length));
        }
        MODEL_EMIT(literal(w,"],\"weights\":["));
        for (i=0;i<classes;++i) {
            if (i) MODEL_EMIT(literal(w,","));
            MODEL_EMIT(values(w,m->predictor.logistic.weights+i*n,n));
        }
        MODEL_EMIT(literal(w,"],\"biases\":")); MODEL_EMIT(values(w,m->predictor.logistic.biases,classes));
        MODEL_EMIT(literal(w,",\"iterations\":0,\"converged\":false}"));
    }
    MODEL_EMIT(literal(w,"}}\n"));
#undef MODEL_EMIT
    return GF_OK;
}
gf_status gf_raw_model_go_json_size(const gf_raw_model *model,const gf_label *field_names,
                                     size_t field_name_count,gf_label target_name,gf_scale_method scaler_method,
                                     size_t *bytes) {
    json_writer writer={NULL,0}; gf_status status;
    if (!bytes) return GF_INVALID_ARGUMENT;
    status=raw_go_model_write(&writer,model,field_names,field_name_count,target_name,scaler_method);
    if (status==GF_OK) *bytes=writer.count;
    return status;
}
gf_status gf_raw_model_go_json_write(const gf_raw_model *model,const gf_label *field_names,
                                      size_t field_name_count,gf_label target_name,gf_scale_method scaler_method,
                                      char *output,size_t capacity,size_t *written) {
    json_writer writer; size_t required; gf_status status;
    if (!output || !written) return GF_INVALID_ARGUMENT;
    status=gf_raw_model_go_json_size(model,field_names,field_name_count,target_name,scaler_method,&required);
    if (status!=GF_OK) return status;
    if (capacity<required) return GF_BUFFER_TOO_SMALL;
    writer.out=output; writer.count=0;
    status=raw_go_model_write(&writer,model,field_names,field_name_count,target_name,scaler_method);
    if (status==GF_OK) *written=writer.count;
    return status;
}

static gf_status raw_go_column(json_reader *r,gf_raw_model_go_json_storage *s,
                                size_t field,size_t *name_bytes,size_t *unit_bytes,size_t *fill_used,
                                size_t *columns,size_t *features) {
    gf_pipeline_column column,missing; gf_label name={NULL,0};
    gf_number_format format; size_t keylen,used=*name_bytes,unit_used=*unit_bytes,width,decimal_len=0,family_len=0;
    gf_label unit={NULL,0}; unsigned seen=0; int indicator=0,has_fill=0;
    size_t vector_size=0,fill_count=0,fill_start=*fill_used;
    char key[32],kind[32],decimal[8]={0},family[32]={0}; gf_status status;
    if (!take(r,'{') || take(r,'}')) return GF_INVALID_FORMAT;
    memset(&column,0,sizeof column); column.input_column=field; column.width=1;
    for (;;) {
        if (!string(r,key,sizeof key,&keylen) || !take(r,':')) return GF_INVALID_FORMAT;
        if (keylen==4 && !strcmp(key,"name")) {
            if (seen&1) return GF_INVALID_FORMAT;
            status=label_string(r,s->field_name_bytes+used,s->field_name_byte_capacity-used,&width);
            if (status!=GF_OK) return status;
            if (!width) return GF_INVALID_FORMAT;
            name.data=s->field_name_bytes+used; name.length=width; used+=width; seen|=1;
        } else if (keylen==4 && !strcmp(key,"kind")) {
            if (seen&2 || !string(r,kind,sizeof kind,&width)) return GF_INVALID_FORMAT;
            if (width==7 && !strcmp(kind,"numeric")) column.kind=GF_COLUMN_NUMBER;
            else if (width==7 && !strcmp(kind,"boolean")) column.kind=GF_COLUMN_BOOLEAN;
            else if (width==8 && !strcmp(kind,"duration")) column.kind=GF_COLUMN_DURATION;
            else if (width==6 && !strcmp(kind,"vector")) column.kind=GF_COLUMN_VECTOR;
            else if (width==11 && !strcmp(kind,"coordinates")) column.kind=GF_COLUMN_COORDINATES;
            else return GF_INVALID_FORMAT;
            seen|=2;
        } else if (keylen==4 && !strcmp(key,"fill")) {
            if (seen&4) return GF_INVALID_FORMAT;
            status=number(r,&column.imputed_value); if (status!=GF_OK) return status;
            has_fill=1; seen|=4;
        } else if (keylen==9 && !strcmp(key,"indicator")) {
            if (seen&8) return GF_INVALID_FORMAT;
            status=boolean(r,&indicator); if (status!=GF_OK) return status;
            seen|=8;
        } else if (keylen==7 && !strcmp(key,"decimal")) {
            if (seen&16 || !string(r,decimal,sizeof decimal,&decimal_len)) return GF_INVALID_FORMAT;
            if (decimal_len && (decimal_len!=1 || (decimal[0]!='.' && decimal[0]!=','))) return GF_INVALID_FORMAT;
            seen|=16;
        } else if (keylen==4 && !strcmp(key,"unit")) {
            if (seen&32) return GF_INVALID_FORMAT;
            if (!s->format_units) return GF_BUFFER_TOO_SMALL;
            status=label_string(r,s->format_units+unit_used,s->format_unit_capacity-unit_used,&width);
            if (status!=GF_OK) return status;
            unit.data=s->format_units+unit_used; unit.length=width; unit_used+=width; seen|=32;
        } else if (keylen==6 && !strcmp(key,"family")) {
            if (seen&64 || !string(r,family,sizeof family,&family_len)) return GF_INVALID_FORMAT;
            seen|=64;
        } else if (keylen==4 && !strcmp(key,"size")) {
            if (seen&128) return GF_INVALID_FORMAT;
            status=positive_size(r,&vector_size); if (status!=GF_OK) return status;
            seen|=128;
        } else if (keylen==5 && !strcmp(key,"fills")) {
            if (seen&256) return GF_INVALID_FORMAT;
            if (!s->vector_fills) return GF_BUFFER_TOO_SMALL;
            status=array(r,s->vector_fills+fill_start,s->vector_fill_capacity-fill_start,&fill_count);
            if (status!=GF_OK) return status;
            seen|=256;
        } else return GF_INVALID_FORMAT;
        if (take(r,'}')) break;
        if (!take(r,',')) return GF_INVALID_FORMAT;
    }
    if ((seen&3)!=3) return GF_INVALID_FORMAT;
    if (field>=s->field_name_capacity || *columns>=s->column_capacity ||
        (indicator && s->column_capacity-*columns<2)) return GF_BUFFER_TOO_SMALL;
    if (column.kind==GF_COLUMN_VECTOR) {
        if (!(seen&128) || vector_size<2 || has_fill || (fill_count && fill_count!=vector_size) ||
            ((seen&256) && !fill_count)) return GF_INVALID_FORMAT;
        if (!s->vectors || field>=s->vector_capacity) return GF_BUFFER_TOO_SMALL;
        column.width=vector_size;
        s->vectors[field].size=vector_size;
        s->vectors[field].fills=fill_count?s->vector_fills+fill_start:NULL;
        column.encoder=s->vectors+field;
        if (fill_count) column.impute_empty=column.impute_missing=1;
    } else if (column.kind==GF_COLUMN_COORDINATES) {
        if ((seen&128) || has_fill || (fill_count && fill_count!=2) || ((seen&256) && !fill_count))
            return GF_INVALID_FORMAT;
        column.width=5;
        if (fill_count) {
            if (!s->coordinates || field>=s->coordinate_capacity) return GF_BUFFER_TOO_SMALL;
            s->coordinates[field].latitude=s->vector_fills[fill_start];
            s->coordinates[field].longitude=s->vector_fills[fill_start+1];
            column.encoder=s->coordinates+field;
            column.impute_empty=column.impute_missing=1;
        }
    } else if (seen&(128u|256u)) return GF_INVALID_FORMAT;
    if (column.width>SIZE_MAX-*features || (indicator && column.width==SIZE_MAX-*features)) return GF_OVERFLOW;
    if (decimal_len || unit.length || family_len) {
        size_t index;
        if (column.kind!=GF_COLUMN_NUMBER) return GF_INVALID_FORMAT;
        if (!s->formats || field>=s->format_capacity) return GF_BUFFER_TOO_SMALL;
        memset(&format,0,sizeof format); format.decimal=decimal_len?decimal[0]:'.';
        format.unit=unit.length?unit.data:NULL; format.unit_length=unit.length;
        if (family_len) {
            for (index=1;index<=GF_UNIT_SPEED;++index) if (!strcmp(family,raw_family_names[index])) break;
            if (index>GF_UNIT_SPEED || unit.length!=strlen(raw_family_bases[index]) ||
                memcmp(unit.data,raw_family_bases[index],unit.length)) return GF_INVALID_FORMAT;
            format.family=(gf_unit_family)index;
        }
        s->formats[field]=format; column.kind=GF_COLUMN_FORMATTED_NUMBER;
        column.encoder=s->formats+field;
    }
    if (has_fill) column.impute_empty=column.impute_missing=1;
    s->field_names[field]=name; s->columns[*columns]=column; ++*columns;
    *features+=column.width;
    if (indicator) {
        memset(&missing,0,sizeof missing); missing.input_column=field;
        missing.kind=GF_COLUMN_MISSING_INDICATOR; missing.width=1;
        s->columns[*columns]=missing; ++*columns; ++*features;
    }
    *name_bytes=used; *unit_bytes=unit_used; *fill_used+=fill_count; return GF_OK;
}
static gf_status raw_go_columns(json_reader *r,gf_raw_model_go_json_storage *s,
                                 size_t *field_count,size_t *column_count,size_t *feature_count) {
    size_t fields=0,columns=0,features=0,bytes=0,units=0,fills=0; gf_status status;
    if (!take(r,'[') || take(r,']')) return GF_INVALID_FORMAT;
    for (;;) {
        if (fields==s->field_name_capacity) return GF_BUFFER_TOO_SMALL;
        status=raw_go_column(r,s,fields,&bytes,&units,&fills,&columns,&features); if (status!=GF_OK) return status;
        ++fields;
        if (take(r,']')) break;
        if (!take(r,',')) return GF_INVALID_FORMAT;
    }
    *field_count=fields; *column_count=columns; *feature_count=features; return GF_OK;
}
static gf_status raw_go_model_data(json_reader *r,gf_raw_model_go_json_storage *s,
                                    gf_pipeline *pipeline,gf_raw_model *model,
                                    gf_label *target_name,size_t *field_count,gf_scale_method *scaler_method) {
    unsigned seen=0; size_t keylen,fields=0,columns=0,features=0,scale_dims=0,model_features=0,classes=0,i,j;
    char key[32],task[32]; gf_label target={NULL,0}; gf_scale_method method=GF_STANDARDIZE;
    gf_pipeline parsed; gf_raw_model result; gf_logistic_report report; gf_status status;
    double bias=0; gf_logistic_json_storage logistic;
    if (!take(r,'{') || take(r,'}')) return GF_INVALID_FORMAT;
    memset(&logistic,0,sizeof logistic); logistic.weights=s->weights; logistic.weight_capacity=s->weight_capacity;
    logistic.biases=s->biases; logistic.bias_capacity=s->bias_capacity;
    logistic.labels=s->labels; logistic.label_capacity=s->label_capacity;
    logistic.label_bytes=s->label_bytes; logistic.label_byte_capacity=s->label_byte_capacity;
    for (;;) {
        if (!string(r,key,sizeof key,&keylen) || !take(r,':')) return GF_INVALID_FORMAT;
        if (keylen==4 && !strcmp(key,"task")) {
            if (seen&1 || !string(r,task,sizeof task,NULL) ||
                (strcmp(task,"regression") && strcmp(task,"classification"))) return GF_INVALID_FORMAT;
            seen|=1;
        } else if (keylen==6 && !strcmp(key,"target")) {
            if (seen&2) return GF_INVALID_FORMAT;
            status=label_string(r,s->target_bytes,s->target_capacity,&target.length);
            if (status!=GF_OK) return status;
            target.data=s->target_bytes; if (!target.length) return GF_INVALID_FORMAT;
            seen|=2;
        } else if (keylen==7 && !strcmp(key,"columns")) {
            if (seen&4) return GF_INVALID_FORMAT;
            status=raw_go_columns(r,s,&fields,&columns,&features); if (status!=GF_OK) return status;
            seen|=4;
        } else if (keylen==6 && !strcmp(key,"scaler")) {
            if (seen&8) return GF_INVALID_FORMAT;
            if (!s->offsets || !s->factors) return GF_BUFFER_TOO_SMALL;
            status=scaler_data(r,&method,s->offsets,s->factors,s->scaler_capacity,&scale_dims);
            if (status!=GF_OK) return status;
            seen|=8;
        } else if (keylen==6 && !strcmp(key,"linear")) {
            if (seen&16) return GF_INVALID_FORMAT;
            status=linear_data(r,s->weights,s->weight_capacity,&model_features,&bias);
            if (status!=GF_OK) return status;
            seen|=16;
        } else if (keylen==8 && !strcmp(key,"logistic")) {
            if (seen&32) return GF_INVALID_FORMAT;
            if (!s->biases || !s->labels || !s->label_bytes) return GF_BUFFER_TOO_SMALL;
            status=logistic_data(r,&logistic,&classes,&model_features,&report);
            if (status!=GF_OK) return status;
            seen|=32;
        } else return GF_INVALID_FORMAT;
        if (take(r,'}')) break;
        if (!take(r,',')) return GF_INVALID_FORMAT;
    }
    if ((seen&7)!=7 || ((seen&16)!=0)==((seen&32)!=0) || features!=model_features ||
        ((seen&8) && scale_dims!=features) ||
        ((seen&16) && strcmp(task,"regression")) ||
        ((seen&32) && strcmp(task,"classification"))) return GF_INVALID_FORMAT;
    for (i=0;i<fields;++i) {
        gf_label name=s->field_names[i];
        if (name.length==target.length && !memcmp(name.data,target.data,name.length)) return GF_INVALID_FORMAT;
        for (j=0;j<i;++j) if (name.length==s->field_names[j].length &&
            !memcmp(name.data,s->field_names[j].data,name.length)) return GF_INVALID_FORMAT;
    }
    parsed.columns=s->columns; parsed.column_count=columns; parsed.feature_count=features;
    parsed.offsets=(seen&8)?s->offsets:NULL; parsed.factors=(seen&8)?s->factors:NULL;
    memset(&result,0,sizeof result); result.pipeline=&parsed;
    if (seen&16) {
        result.task=GF_MODEL_REGRESSION; result.kind=GF_MODEL_LINEAR;
        result.predictor.linear.weights=s->weights; result.predictor.linear.features=features;
        result.predictor.linear.bias=bias;
    } else {
        result.task=GF_MODEL_CLASSIFICATION; result.kind=GF_MODEL_LOGISTIC;
        result.predictor.logistic.weights=s->weights; result.predictor.logistic.biases=s->biases;
        result.predictor.logistic.features=features; result.predictor.logistic.classes=classes;
        result.labels=s->labels; result.label_count=classes;
    }
    status=gf_raw_model_validate(&result); if (status!=GF_OK) return GF_INVALID_FORMAT;
    result.pipeline=pipeline; *pipeline=parsed; *model=result;
    *target_name=target; *field_count=fields; *scaler_method=method; return GF_OK;
}
gf_status gf_raw_model_go_json_read(const char *json,size_t length,gf_raw_model_go_json_storage *s,
                                     gf_pipeline *pipeline,gf_raw_model *model,gf_label *target_name,
                                     size_t *field_count,gf_scale_method *scaler_method) {
    json_reader r; unsigned seen=0; size_t keylen; char key[32],kind[32]; gf_status status;
    gf_pipeline parsed; gf_raw_model result; gf_label target; size_t fields=0; gf_scale_method method=GF_STANDARDIZE;
    if (!json || !s || !s->columns || !s->weights || !s->field_names || !s->field_name_bytes ||
        !s->target_bytes || !pipeline || !model || !target_name || !field_count || !scaler_method)
        return GF_INVALID_ARGUMENT;
    r.s=json; r.length=length; r.pos=0;
    if (!take(&r,'{') || take(&r,'}')) return GF_INVALID_FORMAT;
    for (;;) {
        if (!string(&r,key,sizeof key,&keylen) || !take(&r,':')) return GF_INVALID_FORMAT;
        if (keylen==4 && !strcmp(key,"kind")) {
            if (seen&1 || !string(&r,kind,sizeof kind,NULL) || strcmp(kind,"model")) return GF_INVALID_FORMAT;
            seen|=1;
        } else if (keylen==7 && !strcmp(key,"version")) {
            size_t version;
            if (seen&2) return GF_INVALID_FORMAT;
            status=nonnegative_size(&r,&version); if (status!=GF_OK) return status;
            if (version!=2 && version!=3) return GF_INVALID_FORMAT;
            seen|=2;
        } else if (keylen==4 && !strcmp(key,"data")) {
            if (seen&4) return GF_INVALID_FORMAT;
            /* The output descriptors must remain unchanged if a trailing
             * envelope field or extra bytes invalidate the document. */
            status=raw_go_model_data(&r,s,&parsed,&result,&target,&fields,&method);
            if (status!=GF_OK) return status;
            seen|=4;
        } else { status=skip(&r,0); if (status!=GF_OK) return status; }
        if (take(&r,'}')) break;
        if (!take(&r,',')) return GF_INVALID_FORMAT;
    }
    ws(&r); if (seen!=7 || r.pos!=r.length) return GF_INVALID_FORMAT;
    result.pipeline=pipeline; *pipeline=parsed; *model=result;
    *target_name=target; *field_count=fields; *scaler_method=method;
    return GF_OK;
}
