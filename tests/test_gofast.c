/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/gofast.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)
static void put32(unsigned char *p, unsigned v) {
    p[0]=(unsigned char)v; p[1]=(unsigned char)(v>>8); p[2]=(unsigned char)(v>>16); p[3]=(unsigned char)(v>>24);
}
static void putf(unsigned char *p, float f) { uint32_t v; memcpy(&v,&f,4); put32(p,v); }
static size_t simple(unsigned char *b, unsigned act, unsigned flags) {
    size_t i, n = 0; memcpy(b,"GLN1",4); put32(b+4,1); put32(b+8,0);
    put32(b+12,1); put32(b+16,2); put32(b+20,act); put32(b+24,flags);
    putf(b+28,1); putf(b+32,-1); putf(b+36,0); putf(b+40,0); n=44;
    if (flags) { for(i=0;i<2;++i) putf(b+n+4*i,1); n+=8; for(i=0;i<2;++i) putf(b+n+4*i,0); n+=8; }
    return n;
}
static void activations(void) {
    unsigned char b[80]; float x=2, y[2], scratch[4]; gf_network32 n; unsigned a;
    for (a=0; a<5; ++a) {
        size_t size=simple(b,a,0);
        CHECK(gf_network32_open(&n,b,size)==GF_OK);
        CHECK(gf_network32_predict(&n,&x,1,y,2,scratch,4)==GF_OK);
        if (a==0) CHECK(fabs(y[0]-0.88079708)<1e-6 && fabs(y[1]-0.11920292)<1e-6);
        if (a==1) CHECK(fabs(y[0]-tanh(2))<1e-6 && fabs(y[1]+tanh(2))<1e-6);
        if (a==2) CHECK(y[0]==2 && y[1]==0);
        if (a==3) CHECK(y[0]==2 && y[1]==-2);
        if (a==4) CHECK(fabs(y[0]-0.98201379)<1e-6 && fabs(y[0]+y[1]-1)<1e-6);
    }
    CHECK(gf_network32_open(&n,b,simple(b,3,1))==GF_OK);
    CHECK(gf_network32_predict(&n,&x,1,y,2,scratch,4)==GF_OK);
    CHECK(fabs(y[0]-0.99999875)<1e-6 && fabs(y[1]+0.99999875)<1e-6);
}
static void long_dot(void) {
    unsigned char b[80] = {0}; gf_network32 n; float x[9], y, scratch[2]; size_t i;
    memcpy(b,"GLN1",4); put32(b+4,1); put32(b+12,9); put32(b+16,1); put32(b+20,3);
    for (i=0;i<9;++i) { putf(b+28+4*i,(float)(i+1)); x[i]=1; }
    putf(b+64,2);
    CHECK(gf_network32_open(&n,b,68)==GF_OK);
    CHECK(gf_network32_predict(&n,x,9,&y,1,scratch,2)==GF_OK && y==47);
}
static void errors(void) {
    unsigned char b[100]; gf_network32 n, before; float x=1,y[2],scratch[4]; size_t i, size; const char *label; size_t len;
    size=simple(b,3,0); memset(&n,0,sizeof n); before=n;
    CHECK(gf_network32_open(NULL,b,size)==GF_INVALID_ARGUMENT);
    CHECK(gf_network32_open(&n,NULL,size)==GF_INVALID_ARGUMENT);
    for(i=0;i<size;++i) { CHECK(gf_network32_open(&n,b,i)==GF_INVALID_FORMAT); CHECK(!memcmp(&n,&before,sizeof n)); }
    CHECK(gf_network32_open(&n,b,size)==GF_OK);
    CHECK(gf_network32_predict(NULL,&x,1,y,2,scratch,4)==GF_INVALID_ARGUMENT);
    CHECK(gf_network32_predict(&n,&x,2,y,2,scratch,4)==GF_DIMENSION_MISMATCH);
    CHECK(gf_network32_predict(&n,&x,1,y,1,scratch,4)==GF_DIMENSION_MISMATCH);
    CHECK(gf_network32_predict(&n,&x,1,y,2,scratch,3)==GF_BUFFER_TOO_SMALL);
    CHECK(gf_network32_predict(&n,&x,1,NULL,2,scratch,4)==GF_INVALID_ARGUMENT);
    CHECK(gf_network32_label(&n,0,&label,&len)==GF_NO_LABELS);
    CHECK(gf_network32_classify(&n,&x,1,&i,scratch,4)==GF_NO_LABELS);
    CHECK(!strcmp(gf_status_string(GF_OK),"ok"));
    CHECK(!strcmp(gf_status_string((gf_status)999),"unknown status"));
    b[size]=0; CHECK(gf_network32_open(&n,b,size+1)==GF_INVALID_FORMAT);
    b[0]='X'; CHECK(gf_network32_open(&n,b,size)==GF_INVALID_FORMAT); b[0]='G';
    put32(b+4,0); CHECK(gf_network32_open(&n,b,size)==GF_INVALID_FORMAT); put32(b+4,1);
    put32(b+12,0); CHECK(gf_network32_open(&n,b,size)==GF_INVALID_FORMAT); put32(b+12,1);
    put32(b+20,5); CHECK(gf_network32_open(&n,b,size)==GF_INVALID_FORMAT); put32(b+20,3);
    put32(b+24,2); CHECK(gf_network32_open(&n,b,size)==GF_INVALID_FORMAT); put32(b+24,0);
    put32(b+8,1); CHECK(gf_network32_open(&n,b,size)==GF_INVALID_FORMAT);
}
static void go_fixture(void) {
    unsigned char b[512], mutated[512]; FILE *f=fopen("tests/fixtures/network.gln","rb"); size_t size,i,index,len; gf_network32 n;
    float x[2]={0.7f,-1.2f}, y[2], scratch[6]; const char *label;
    CHECK(f!=NULL); size=fread(b,1,sizeof b,f); CHECK(!ferror(f)); CHECK(fclose(f)==0);
    CHECK(gf_network32_open(&n,b,size)==GF_OK);
    CHECK(n.inputs==2 && n.outputs==2 && n.layers==2 && n.labels==2 && n.scratch_floats==6);
    CHECK(gf_network32_predict(&n,x,2,y,2,scratch,6)==GF_OK);
    CHECK(fabs(y[0]-0.36507404)<1e-6 && fabs(y[1]-0.63492596)<1e-6);
    CHECK(gf_network32_classify(&n,x,2,&index,scratch,6)==GF_OK && index==1);
    CHECK(gf_network32_label(&n,1,&label,&len)==GF_OK && len==6 && !memcmp(label,"second",6));
    CHECK(gf_network32_label(&n,2,&label,&len)==GF_DIMENSION_MISMATCH);
    CHECK(gf_network32_label(&n,0,NULL,&len)==GF_INVALID_ARGUMENT);
    CHECK(gf_network32_classify(&n,x,2,&index,scratch,5)==GF_BUFFER_TOO_SMALL);
    CHECK(gf_network32_classify(&n,x,1,&index,scratch,6)==GF_DIMENSION_MISMATCH);
    for(i=0;i<size;++i) { memcpy(mutated,b,size); mutated[i]^=0xff; if(gf_network32_open(&n,mutated,size)==GF_OK) (void)gf_network32_predict(&n,x,2,y,2,scratch,6); }
}
int main(void) { activations(); long_dot(); errors(); go_fixture(); puts("all tests passed"); return 0; }
