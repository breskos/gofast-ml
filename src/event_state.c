/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/event.h"
#include <float.h>
#include <math.h>
#include <string.h>

#define HEADER 136u
static const unsigned char magic[8]={'G','F','E','S',2,0,0,0};
static int binary64(void) { return sizeof(double)==8 && DBL_MANT_DIG==53 && DBL_MAX_EXP==1024 && FLT_RADIX==2; }
static void put64(unsigned char *p,uint64_t v) { size_t i; for (i=0;i<8;++i) p[i]=(unsigned char)(v>>(8*i)); }
static uint64_t get64(const unsigned char *p) { size_t i; uint64_t v=0; for (i=0;i<8;++i) v|=(uint64_t)p[i]<<(8*i); return v; }
static void putdouble(unsigned char *p,double v) { uint64_t bits; memcpy(&bits,&v,8); put64(p,bits); }
static double getdouble(const unsigned char *p) { uint64_t bits=get64(p); double v; memcpy(&v,&bits,8); return v; }
static int finite_values(const double *v,size_t n) { size_t i; for (i=0;i<n;++i) if (!isfinite(v[i])) return 0; return 1; }
static int buffer_shape(size_t capacity,size_t inputs,size_t outputs) {
    size_t stride;
    if (!capacity || !inputs || !outputs || inputs>SIZE_MAX-outputs) return 0;
    stride=inputs+outputs; return capacity<=SIZE_MAX/stride && capacity*stride<=SIZE_MAX/sizeof(double);
}
static int pending_ok(const gf_pending_events *p,double now) {
    return p && p->slots && p->data && buffer_shape(p->capacity,p->inputs,p->outputs) &&
        p->capacity<=SIZE_MAX/sizeof(*p->slots) && p->count<=p->capacity && isfinite(p->ttl) && p->ttl>0 &&
        (p->has_time==0 || p->has_time==1) && (!p->has_time || (isfinite(p->last_time) && now>=p->last_time));
}
static int replay_ok(const gf_event_replay *r) {
    return r && r->slots && r->data && buffer_shape(r->capacity,r->inputs,r->outputs) &&
        r->capacity<=SIZE_MAX/sizeof(*r->slots) && r->length<=r->capacity && r->next<r->capacity &&
        (r->length==r->capacity || r->next==0);
}
static int value_ok(const gf_event_value_stats *v) {
    return v && isfinite(v->mean) && isfinite(v->deviation) && v->deviation>=0;
}
static gf_status layout(size_t inputs,size_t predictions,size_t targets,size_t pc,size_t rc,size_t hc,
                         size_t *precord,size_t *rrecord,size_t *total) {
    size_t a,b,n=HEADER;
    if (inputs>SIZE_MAX-predictions || inputs>SIZE_MAX-targets) return GF_OVERFLOW;
    a=inputs+predictions; b=inputs+targets;
    if (a>(SIZE_MAX-24)/8 || b>(SIZE_MAX-8)/8) return GF_OVERFLOW;
    a=24+8*a; b=8+8*b;
    if (pc>(SIZE_MAX-n)/a) return GF_OVERFLOW;
    n+=pc*a;
    if (rc>(SIZE_MAX-n)/b) return GF_OVERFLOW;
    n+=rc*b;
    if (hc>(SIZE_MAX-n)/b) return GF_OVERFLOW;
    n+=hc*b; *precord=a; *rrecord=b; *total=n; return GF_OK;
}
static gf_status source_check(const gf_pending_events *p,const gf_event_replay *r,const gf_event_replay *h,
                              const gf_event_value_stats *v,double now,size_t *count) {
    size_t i,j,n=0,active=0,ps,rs; const gf_event_replay *sets[2];
    if (!binary64() || !isfinite(now) || !pending_ok(p,now) || !replay_ok(r) || !replay_ok(h) ||
        r==h || !value_ok(v)) return GF_INVALID_ARGUMENT;
    if (p->inputs!=r->inputs || p->inputs!=h->inputs || r->outputs!=h->outputs) return GF_DIMENSION_MISMATCH;
    ps=p->inputs+p->outputs; rs=r->inputs+r->outputs; sets[0]=r; sets[1]=h;
    for (i=0;i<p->capacity;++i) if (p->slots[i].active) {
        double rem=p->slots[i].expires-now;
        ++active;
        if (p->slots[i].active!=1 || !isfinite(p->slots[i].expires) || !p->slots[i].sequence ||
            p->slots[i].sequence>p->sequence || !finite_values(p->data+i*ps,ps)) return GF_INVALID_ARGUMENT;
        if (p->slots[i].expires<=now) continue;
        if (!isfinite(rem) || rem<=0) return GF_OVERFLOW;
        ++n;
        for (j=0;j<i;++j) if (p->slots[j].active && p->slots[j].expires>now &&
             (p->slots[i].id==p->slots[j].id || p->slots[i].sequence==p->slots[j].sequence)) return GF_INVALID_ARGUMENT;
        for (j=0;j<r->length;++j) if (p->slots[i].id==r->slots[j].id) return GF_INVALID_ARGUMENT;
        for (j=0;j<h->length;++j) if (p->slots[i].id==h->slots[j].id) return GF_INVALID_ARGUMENT;
    }
    if (active!=p->count) return GF_INVALID_ARGUMENT;
    for (i=0;i<2;++i) {
        const gf_event_replay *s=sets[i]; size_t k;
        for (j=0;j<s->length;++j) {
            if (!finite_values(s->data+j*rs,rs)) return GF_INVALID_ARGUMENT;
            for (k=0;k<j;++k) if (s->slots[j].id==s->slots[k].id) return GF_INVALID_ARGUMENT;
            if (i==1) for (k=0;k<r->length;++k) if (s->slots[j].id==r->slots[k].id) return GF_INVALID_ARGUMENT;
        }
    }
    *count=n; return GF_OK;
}
gf_status gf_event_state_size(const gf_pending_events *p,const gf_event_replay *r,const gf_event_replay *h,
                               uint64_t feedback,const gf_event_value_stats *v,double now,size_t *bytes) {
    size_t count,a,b,total; gf_status status; (void)feedback;
    if (!bytes) return GF_INVALID_ARGUMENT;
    status=source_check(p,r,h,v,now,&count); if (status!=GF_OK) return status;
    status=layout(p->inputs,p->outputs,r->outputs,count,r->length,h->length,&a,&b,&total);
    if (status==GF_OK) *bytes=total;
    return status;
}
static void write_replay(unsigned char *p,const gf_event_replay *r,size_t record) {
    size_t i,j,stride=r->inputs+r->outputs;
    for (i=0;i<r->length;++i) {
        size_t slot=r->length==r->capacity ? (r->next+i)%r->capacity : i;
        put64(p,r->slots[slot].id);
        for (j=0;j<stride;++j) putdouble(p+8+8*j,r->data[slot*stride+j]);
        p+=record;
    }
}
gf_status gf_event_state_write(const gf_pending_events *p,const gf_event_replay *r,const gf_event_replay *h,
                                uint64_t feedback,const gf_event_value_stats *v,double now,
                                void *output,size_t capacity,size_t *written) {
    size_t count,a,b,total,i,j,stride; unsigned char *bytes=(unsigned char *)output,*cursor; gf_status status;
    if (!output || !written) return GF_INVALID_ARGUMENT;
    status=source_check(p,r,h,v,now,&count); if (status!=GF_OK) return status;
    status=layout(p->inputs,p->outputs,r->outputs,count,r->length,h->length,&a,&b,&total);
    if (status!=GF_OK) return status;
    if (capacity<total) return GF_BUFFER_TOO_SMALL;
    memcpy(bytes,magic,8); put64(bytes+8,(uint64_t)p->inputs); put64(bytes+16,(uint64_t)p->outputs);
    put64(bytes+24,(uint64_t)r->outputs); put64(bytes+32,(uint64_t)count); put64(bytes+40,(uint64_t)r->length);
    put64(bytes+48,(uint64_t)h->length); put64(bytes+56,p->sequence); putdouble(bytes+64,p->ttl);
    put64(bytes+72,r->random.hi); put64(bytes+80,r->random.lo); put64(bytes+88,h->random.hi); put64(bytes+96,h->random.lo);
    put64(bytes+104,feedback); put64(bytes+112,v->count); putdouble(bytes+120,v->mean); putdouble(bytes+128,v->deviation);
    cursor=bytes+HEADER; stride=p->inputs+p->outputs;
    for (i=0;i<p->capacity;++i) if (p->slots[i].active && p->slots[i].expires>now) {
        put64(cursor,p->slots[i].id); put64(cursor+8,p->slots[i].sequence); putdouble(cursor+16,p->slots[i].expires-now);
        for (j=0;j<stride;++j) putdouble(cursor+24+8*j,p->data[i*stride+j]);
        cursor+=a;
    }
    write_replay(cursor,r,b); cursor+=r->length*b; write_replay(cursor,h,b);
    *written=total; return GF_OK;
}
static const unsigned char *record_at(const unsigned char *bytes,size_t index,size_t pc,size_t rc,
                                       size_t precord,size_t rrecord) {
    if (index<pc) return bytes+HEADER+index*precord;
    index-=pc;
    if (index<rc) return bytes+HEADER+pc*precord+index*rrecord;
    return bytes+HEADER+pc*precord+rc*rrecord+(index-rc)*rrecord;
}
gf_status gf_event_state_read(const void *input,size_t length,double now,double elapsed,
                               gf_pending_events *p,gf_event_replay *r,gf_event_replay *h,
                               uint64_t *feedback,gf_event_value_stats *values) {
    const unsigned char *bytes=(const unsigned char *)input,*entry; uint64_t fields[16];
    size_t i,j,pc,rc,hc,a,b,total,n,retained=0,ps,rs,slot; double ttl,mean,dev;
    gf_status status;
    if (!binary64() || !input || !isfinite(now) || !isfinite(elapsed) || elapsed<0 || !feedback || !values ||
        !pending_ok(p,now) || !replay_ok(r) || !replay_ok(h) || r==h) return GF_INVALID_ARGUMENT;
    if (length<HEADER || memcmp(bytes,magic,8)) return GF_INVALID_FORMAT;
    for (i=0;i<16;++i) fields[i]=get64(bytes+8+8*i);
    for (i=0;i<6;++i) if (fields[i]>SIZE_MAX) return GF_OVERFLOW;
    if ((size_t)fields[0]!=p->inputs || (size_t)fields[0]!=r->inputs || (size_t)fields[0]!=h->inputs ||
        (size_t)fields[1]!=p->outputs || (size_t)fields[2]!=r->outputs || (size_t)fields[2]!=h->outputs)
        return GF_DIMENSION_MISMATCH;
    pc=(size_t)fields[3]; rc=(size_t)fields[4]; hc=(size_t)fields[5];
    status=layout(p->inputs,p->outputs,r->outputs,pc,rc,hc,&a,&b,&total); if (status!=GF_OK) return status;
    if (total!=length) return GF_INVALID_FORMAT;
    if (rc>r->capacity || hc>h->capacity) return GF_BUFFER_TOO_SMALL;
    if (pc>SIZE_MAX-rc || pc+rc>SIZE_MAX-hc) return GF_OVERFLOW;
    n=pc+rc+hc; ps=p->inputs+p->outputs; rs=r->inputs+r->outputs;
    ttl=getdouble(bytes+64); mean=getdouble(bytes+120); dev=getdouble(bytes+128);
    if (!isfinite(ttl) || ttl<=0 || !isfinite(mean) || !isfinite(dev) || dev<0) return GF_INVALID_FORMAT;
    for (i=0;i<n;++i) {
        double remaining=0; size_t off=i<pc?24:8,amount=i<pc?ps:rs;
        entry=record_at(bytes,i,pc,rc,a,b);
        if (i<pc) {
            uint64_t sequence=get64(entry+8);
            remaining=getdouble(entry+16);
            if (!sequence || sequence>fields[6] || !isfinite(remaining) || remaining<=0) return GF_INVALID_FORMAT;
            if (remaining>elapsed) {
                double expiration=now+(remaining-elapsed);
                if (!isfinite(expiration) || expiration<=now) return GF_OVERFLOW;
                ++retained;
            }
        }
        for (j=0;j<amount;++j) if (!isfinite(getdouble(entry+off+8*j))) return GF_INVALID_FORMAT;
        for (j=0;j<i;++j) {
            const unsigned char *earlier=record_at(bytes,j,pc,rc,a,b);
            if (get64(earlier)==get64(entry) || (i<pc && j<pc && get64(earlier+8)==get64(entry+8)))
                return GF_INVALID_FORMAT;
        }
    }
    if (retained>p->capacity) return GF_BUFFER_TOO_SMALL;
    for (i=0;i<p->capacity;++i) p->slots[i].active=0;
    slot=0;
    for (i=0;i<pc;++i) {
        double remaining; entry=record_at(bytes,i,pc,rc,a,b); remaining=getdouble(entry+16);
        if (remaining<=elapsed) continue;
        p->slots[slot].id=get64(entry); p->slots[slot].sequence=get64(entry+8);
        p->slots[slot].expires=now+(remaining-elapsed); p->slots[slot].active=1;
        for (j=0;j<ps;++j) p->data[slot*ps+j]=getdouble(entry+24+8*j);
        ++slot;
    }
    p->count=retained; p->sequence=fields[6]; p->ttl=ttl; p->last_time=now; p->has_time=1;
    for (i=0;i<rc;++i) {
        entry=record_at(bytes,pc+i,pc,rc,a,b); r->slots[i].id=get64(entry);
        for (j=0;j<rs;++j) r->data[i*rs+j]=getdouble(entry+8+8*j);
    }
    for (i=0;i<hc;++i) {
        entry=record_at(bytes,pc+rc+i,pc,rc,a,b); h->slots[i].id=get64(entry);
        for (j=0;j<rs;++j) h->data[i*rs+j]=getdouble(entry+8+8*j);
    }
    r->length=rc; r->next=0; r->random.hi=fields[8]; r->random.lo=fields[9];
    h->length=hc; h->next=0; h->random.hi=fields[10]; h->random.lo=fields[11];
    *feedback=fields[12]; values->count=fields[13]; values->mean=mean; values->deviation=dev;
    return GF_OK;
}
