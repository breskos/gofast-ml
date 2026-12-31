/* SPDX-License-Identifier: Apache-2.0 */
/* JSON reading and writing shared by the persistence sources. Not installed. */
#ifndef GOFAST_JSON_INTERNAL_H
#define GOFAST_JSON_INTERNAL_H
#include "gofast/gofast.h"
#include "gofast/parse.h"
#include "gofast/random.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
#if defined(__GNUC__) || defined(__clang__)
#define JSON_HELPER __attribute__((unused))
#else
#define JSON_HELPER
#endif

typedef struct { const char *s; size_t length, pos; } json_reader;
static JSON_HELPER void ws(json_reader *r) {
    while (r->pos<r->length && (r->s[r->pos]==' ' || r->s[r->pos]=='\t' || r->s[r->pos]=='\r' || r->s[r->pos]=='\n')) ++r->pos;
}
static JSON_HELPER int take(json_reader *r, char ch) {
    ws(r); if (r->pos==r->length || r->s[r->pos]!=ch) return 0;
    ++r->pos; return 1;
}
static JSON_HELPER int hex(unsigned char c) {
    if (c>='0' && c<='9') return c-'0';
    if (c>='a' && c<='f') return c-'a'+10;
    if (c>='A' && c<='F') return c-'A'+10;
    return -1;
}
/* Decode ASCII escapes needed for field names; non-ASCII is represented by a
 * non-ASCII byte and therefore cannot match any recognized field/value. */
static JSON_HELPER int string(json_reader *r, char *out, size_t cap, size_t *length) {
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
static JSON_HELPER int codepoint(json_reader *r, unsigned *out) {
    size_t i; unsigned v=0;
    if (r->length-r->pos<4) return 0;
    for (i=0;i<4;++i) { int h=hex((unsigned char)r->s[r->pos++]); if (h<0) return 0; v=v*16+(unsigned)h; }
    *out=v; return 1;
}
static JSON_HELPER gf_status label_string(json_reader *r, char *out, size_t capacity, size_t *length) {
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
static JSON_HELPER int digit(char c) { return c>='0' && c<='9'; }
static JSON_HELPER gf_status number(json_reader *r, double *value) {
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
static JSON_HELPER gf_status skip(json_reader *r, unsigned depth) {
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
static JSON_HELPER gf_status array(json_reader *r, double *out, size_t capacity, size_t *count) {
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
static JSON_HELPER gf_status boolean(json_reader *r, int *out) {
    ws(r);
    if (r->length-r->pos>=4 && !memcmp(r->s+r->pos,"true",4)) { r->pos+=4; *out=1; return GF_OK; }
    if (r->length-r->pos>=5 && !memcmp(r->s+r->pos,"false",5)) { r->pos+=5; *out=0; return GF_OK; }
    return GF_INVALID_FORMAT;
}
typedef struct { char *out; size_t count; } json_writer;
static JSON_HELPER gf_status emit(json_writer *w, const char *text, size_t n) {
    if (w->count>SIZE_MAX-n) return GF_OVERFLOW;
    if (w->out) memcpy(w->out+w->count,text,n);
    w->count+=n; return GF_OK;
}
static JSON_HELPER gf_status literal(json_writer *w, const char *text) { return emit(w,text,strlen(text)); }
static JSON_HELPER gf_status integer(json_writer *w, size_t value) {
    char buffer[32]; int n=snprintf(buffer,sizeof buffer,"%zu",value);
    if (n<0 || (size_t)n>=sizeof buffer) return GF_OVERFLOW;
    return emit(w,buffer,(size_t)n);
}
static JSON_HELPER gf_status values(json_writer *w, const double *data, size_t count) {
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
static JSON_HELPER gf_status output_string(json_writer *w, const char *text, size_t length) {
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
static JSON_HELPER gf_status nonnegative_size(json_reader *r,size_t *out) {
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
static JSON_HELPER gf_status write_number(json_writer *w,double x) {
    char buffer[64]; int n;
    if (!isfinite(x)) return GF_INVALID_ARGUMENT;
    n=snprintf(buffer,sizeof buffer,"%.17g",x);
    if (n<0 || (size_t)n>=sizeof buffer) return GF_OVERFLOW;
    return emit(w,buffer,(size_t)n);
}
static JSON_HELPER int json_null(json_reader *r) {
    ws(r);
    if (r->length-r->pos>=4 && !memcmp(r->s+r->pos,"null",4)) { r->pos+=4; return 1; }
    return 0;
}
static JSON_HELPER gf_status unsigned64(json_writer *w,uint64_t value) {
    char buffer[32]; int n=snprintf(buffer,sizeof buffer,"%llu",(unsigned long long)value);
    if (n<0 || (size_t)n>=sizeof buffer) return GF_OVERFLOW;
    return emit(w,buffer,(size_t)n);
}
static JSON_HELPER gf_status read_uint64(json_reader *r,uint64_t *out) {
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
/* Moves to the value of a key of the object at the reader's position, without
 * changing the position if the object has no such key (GF_END). Later parts of
 * a file may use any order of keys. */
static JSON_HELPER gf_status json_find(const json_reader *object, const char *key, json_reader *value) {
    json_reader r = *object; char name[48]; size_t length; gf_status status;
    if (!take(&r, '{')) return GF_INVALID_FORMAT;
    if (take(&r, '}')) return GF_END;
    for (;;) {
        if (!string(&r, name, sizeof name, &length) || !take(&r, ':')) return GF_INVALID_FORMAT;
        if (length < sizeof name && !strcmp(name, key)) { ws(&r); *value = r; return GF_OK; }
        status = skip(&r, 0); if (status != GF_OK) return status;
        if (take(&r, '}')) return GF_END;
        if (!take(&r, ',')) return GF_INVALID_FORMAT;
    }
}
static JSON_HELPER gf_status json_get_number(const json_reader *object, const char *key, double *out) {
    json_reader r; gf_status status = json_find(object, key, &r); return status == GF_OK ? number(&r, out) : status;
}
static JSON_HELPER gf_status json_get_size(const json_reader *object, const char *key, size_t *out) {
    json_reader r; gf_status status = json_find(object, key, &r); return status == GF_OK ? nonnegative_size(&r, out) : status;
}
static JSON_HELPER gf_status json_get_uint64(const json_reader *object, const char *key, uint64_t *out) {
    json_reader r; gf_status status = json_find(object, key, &r); return status == GF_OK ? read_uint64(&r, out) : status;
}
/* An array of exactly count numbers. */
static JSON_HELPER gf_status json_get_array(const json_reader *object, const char *key, double *out, size_t count) {
    json_reader r; size_t n; gf_status status = json_find(object, key, &r); if (status != GF_OK) return status;
    status = array(&r, out, count, &n); if (status == GF_BUFFER_TOO_SMALL) return GF_INVALID_FORMAT;
    return status == GF_OK && n != count ? GF_INVALID_FORMAT : status;
}
/* Checks {"kind":...,"version":...,"data":...} and moves to the data. */
static JSON_HELPER gf_status json_open(const char *json, size_t length, const char *kind, json_reader *data) {
    json_reader r = {json, length, 0}, end = {json, length, 0}, at; char name[32]; size_t n, version; gf_status status;
    status = skip(&end, 0); if (status != GF_OK) return status;
    ws(&end); if (end.pos != length) return GF_INVALID_FORMAT;
    status = json_find(&r, "kind", &at); if (status != GF_OK || !string(&at, name, sizeof name, &n) || strcmp(name, kind)) return GF_INVALID_FORMAT;
    status = json_get_size(&r, "version", &version); if (status != GF_OK || version < 1 || version > 3) return GF_INVALID_FORMAT;
    return json_find(&r, "data", data) == GF_OK ? GF_OK : GF_INVALID_FORMAT;
}
static JSON_HELPER gf_status json_field(json_writer *w, const char *name, double value) {
    gf_status status = literal(w, name); return status == GF_OK ? write_number(w, value) : status;
}
static JSON_HELPER gf_status json_count(json_writer *w, const char *name, uint64_t value) {
    gf_status status = literal(w, name); return status == GF_OK ? unsigned64(w, value) : status;
}
static JSON_HELPER gf_status json_values(json_writer *w, const char *name, const double *v, size_t n) {
    gf_status status = literal(w, name); return status == GF_OK ? values(w, v, n) : status;
}
/* The state of a random stream: its two words. */
static JSON_HELPER gf_status json_random(json_writer *w, const gf_random *random) {
    gf_status status = json_count(w, "[", random->hi); if (status != GF_OK) return status;
    status = json_count(w, ",", random->lo); return status == GF_OK ? literal(w, "]") : status;
}
static JSON_HELPER gf_status json_get_random(const json_reader *object, const char *key, gf_random *random) {
    json_reader r; gf_random out; gf_status status = json_find(object, key, &r); if (status != GF_OK) return status;
    if (!take(&r, '[')) return GF_INVALID_FORMAT;
    status = read_uint64(&r, &out.hi); if (status != GF_OK) return status;
    if (!take(&r, ',')) return GF_INVALID_FORMAT;
    status = read_uint64(&r, &out.lo); if (status != GF_OK) return status;
    if (!take(&r, ']')) return GF_INVALID_FORMAT;
    *random = out; return GF_OK;
}
#endif
