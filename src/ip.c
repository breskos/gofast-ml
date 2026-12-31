/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/ip.h"
#include <string.h>
static int space(unsigned char c) { return c==' ' || c=='\t' || c=='\r' || c=='\n' || c=='\v' || c=='\f'; }
static int hex(unsigned char c) {
    if (c>='0' && c<='9') return c-'0';
    if (c>='a' && c<='f') return c-'a'+10;
    if (c>='A' && c<='F') return c-'A'+10;
    return -1;
}
static int ipv4(const char *s,size_t start,size_t end,unsigned char *out) {
    size_t i,p=start;
    for (i=0;i<4;++i) {
        unsigned value=0; size_t begin=p;
        while (p<end && s[p]>='0' && s[p]<='9') {
            value=value*10+(unsigned)(s[p++]-'0');
            if (value>255 || p-begin>3) return 0;
        }
        if (p==begin || (p-begin>1 && s[begin]=='0')) return 0;
        out[i]=(unsigned char)value;
        if (i<3) { if (p==end || s[p++]!='.') return 0; }
    }
    return p==end;
}
static int ipv6(const char *s,size_t start,size_t end,unsigned char *out) {
    unsigned words[8]={0,0,0,0,0,0,0,0}; size_t p=start,n=0,gap=SIZE_MAX,i;
    if (p<end && s[p]==':') {
        if (end-p<2 || s[p+1]!=':') return 0;
        gap=0; p+=2;
    }
    while (p<end) {
        size_t begin=p; unsigned v=0; int h;
        if (n>=8) return 0;
        while (p<end && (h=hex((unsigned char)s[p]))>=0) {
            v=v*16+(unsigned)h; if (p-begin>=4) return 0; ++p;
        }
        if (p<end && s[p]=='.') {
            unsigned char ip[4];
            if (n>6 || !ipv4(s,begin,end,ip)) return 0;
            words[n++]=(unsigned)ip[0]*256+ip[1]; words[n++]=(unsigned)ip[2]*256+ip[3]; break;
        }
        if (p==begin) return 0;
        words[n++]=v;
        if (p==end) break;
        if (s[p++]!=':' || p==end) return 0;
        if (s[p]==':') { if (gap!=SIZE_MAX) return 0; gap=n; ++p; }
    }
    if (gap!=SIZE_MAX) {
        size_t missing;
        if (n>=8) return 0;
        missing=8-n;
        for (i=n;i>gap;--i) words[i+missing-1]=words[i-1];
        for (i=0;i<missing;++i) words[gap+i]=0;
    } else if (n!=8) return 0;
    for (i=0;i<8;++i) { out[2*i]=(unsigned char)(words[i]>>8); out[2*i+1]=(unsigned char)words[i]; }
    return 1;
}
static int private4(const unsigned char *a) {
    return a[0]==10 || a[0]==127 || (a[0]==172 && a[1]>=16 && a[1]<=31) ||
           (a[0]==192 && a[1]==168) || (a[0]==169 && a[1]==254) ||
           (!a[0] && !a[1] && !a[2] && !a[3]);
}
static int private6(const unsigned char *a) {
    size_t i; int zero=1;
    if ((a[0]&0xfe)==0xfc || (a[0]==0xfe && (a[1]&0xc0)==0x80)) return 1;
    for (i=0;i<15;++i) if (a[i]) zero=0;
    return zero && (a[15]==0 || a[15]==1);
}
gf_status gf_ip_parse(const char *text,size_t length,gf_ip_address *out) {
    size_t start=0,end=length,i; int has_colon=0,mapped=1; gf_ip_address v;
    if (!text || !out) return GF_INVALID_ARGUMENT;
    while (start<end && space((unsigned char)text[start])) ++start;
    while (end>start && space((unsigned char)text[end-1])) --end;
    if (start==end) return GF_INVALID_FORMAT;
    memset(&v,0,sizeof v);
    for (i=start;i<end;++i) if (text[i]==':') has_colon=1;
    if (!has_colon) {
        if (!ipv4(text,start,end,v.bytes)) return GF_INVALID_FORMAT;
        v.private_address=private4(v.bytes);
    } else {
        if (!ipv6(text,start,end,v.bytes)) return GF_INVALID_FORMAT;
        for (i=0;i<10;++i) if (v.bytes[i]) mapped=0;
        if (v.bytes[10]!=255 || v.bytes[11]!=255) mapped=0;
        if (mapped) { memmove(v.bytes,v.bytes+12,4); memset(v.bytes+4,0,12); v.private_address=private4(v.bytes); }
        else { v.ipv6=1; v.private_address=private6(v.bytes); }
    }
    *out=v; return GF_OK;
}
static void decimal(char *s,size_t *pos,unsigned v) {
    char digits[3]; size_t n=0;
    do { digits[n++]=(char)('0'+v%10); v/=10; } while (v);
    while (n) s[(*pos)++]=digits[--n];
}
static void hexadecimal(char *s,size_t *pos,unsigned v) {
    static const char digits[]="0123456789abcdef"; char temp[4]; size_t n=0;
    do { temp[n++]=digits[v&15]; v>>=4; } while (v);
    while (n) s[(*pos)++]=temp[--n];
}
gf_status gf_ip_network(const gf_ip_address *a,char *output,size_t capacity,size_t *written) {
    char temp[64]; size_t n=0,i;
    if (!a || !output || !written || (a->ipv6!=0 && a->ipv6!=1)) return GF_INVALID_ARGUMENT;
    if (!a->ipv6) {
        for (i=0;i<3;++i) { if (i) temp[n++]='.'; decimal(temp,&n,a->bytes[i]); }
        memcpy(temp+n,".0/24",5); n+=5;
    } else {
        unsigned words[8]; size_t best=0,best_len=0;
        for (i=0;i<8;++i) words[i]=i<3?(unsigned)a->bytes[i*2]*256+a->bytes[i*2+1]:0;
        for (i=0;i<8;) {
            size_t j=i; while (j<8 && !words[j]) ++j;
            if (j-i>best_len && j-i>=2) { best=i; best_len=j-i; }
            i=j==i?i+1:j;
        }
        for (i=0;i<8;) {
            if (best_len && i==best) { temp[n++]=':'; temp[n++]=':'; i+=best_len; continue; }
            if (n && temp[n-1]!=':') temp[n++]=':';
            hexadecimal(temp,&n,words[i++]);
        }
        memcpy(temp+n,"/48",3); n+=3;
    }
    if (capacity<n) return GF_BUFFER_TOO_SMALL;
    memcpy(output,temp,n); *written=n; return GF_OK;
}
