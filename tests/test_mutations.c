/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/gofast.h"
#include "gofast/csv.h"
#include "gofast/persist.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)
static uint32_t random_value(uint32_t *s) { *s=*s*1664525u+1013904223u; return *s; }
static void csv_mutations(void) {
    uint32_t rng=123; size_t run,i;
    for (run=0;run<10000;++run) {
        unsigned char bytes[128]; char scratch[128]; gf_csv_field fields[32];
        size_t length=random_value(&rng)%sizeof(bytes),pos=0,steps=0,count;
        for (i=0;i<length;++i) {
            static const unsigned char chars[]="abcXYZ09,\"\r\n ";
            bytes[i]=chars[random_value(&rng)%(sizeof(chars)-1)];
        }
        while (steps++<=length+1) {
            size_t before=pos; gf_status status=gf_csv_next(bytes,length,&pos,',',scratch,sizeof scratch,fields,32,&count);
            if (status==GF_END) { CHECK(pos==length); break; }
            if (status!=GF_OK) { CHECK(pos==before); break; }
            CHECK(pos>before && pos<=length && count<=32);
            for (i=0;i<count;++i) CHECK(fields[i].offset<=sizeof scratch && fields[i].length<=sizeof scratch-fields[i].offset);
        }
        CHECK(steps<=length+2);
    }
}
static void network_mutations(void) {
    uint32_t rng=456; unsigned char original[256],bytes[256]; size_t size,run,i; FILE *f=fopen("tests/fixtures/network.gln","rb");
    CHECK(f!=NULL); size=fread(original,1,sizeof original,f); CHECK(!ferror(f)); CHECK(fclose(f)==0 && size>0);
    for (run=0;run<10000;++run) {
        gf_network32 n; size_t length=size; float input[32]={0},output[32],scratch[64];
        memcpy(bytes,original,size);
        for (i=0;i<1+run%4;++i) { size_t p=random_value(&rng)%size; bytes[p]^=(unsigned char)(1u<<(random_value(&rng)%8)); }
        if (run%5==0) length=random_value(&rng)%(size+1);
        if (gf_network32_open(&n,bytes,length)==GF_OK && n.inputs<=32 && n.outputs<=32 && n.scratch_floats<=64)
            CHECK(gf_network32_predict(&n,input,n.inputs,output,n.outputs,scratch,64)==GF_OK);
    }
}
static void json_mutations(void) {
    static const char original[]="{\"kind\":\"scaler\",\"version\":2,\"data\":{\"method\":\"standardize\",\"offset\":[1.25,-2],\"factor\":[0.5,2]}}\n";
    uint32_t rng=789; char data[sizeof original],encoded[256]; size_t run,i;
    for (run=0;run<10000;++run) {
        double off[8],fac[8],off2[8],fac2[8]; gf_scale_method method,method2; size_t len=sizeof(original)-1,n,n2,written;
        memcpy(data,original,sizeof original);
        for (i=0;i<1+run%4;++i) { size_t p=random_value(&rng)%len; data[p]^=(char)(1u<<(random_value(&rng)%8)); }
        if (run%5==0) len=random_value(&rng)%(len+1);
        if (gf_scaler_json_read(data,len,&method,off,fac,8,&n)==GF_OK) {
            CHECK(n>0 && n<=8);
            CHECK(gf_scaler_json_write(method,off,fac,n,encoded,sizeof encoded,&written)==GF_OK);
            CHECK(gf_scaler_json_read(encoded,written,&method2,off2,fac2,8,&n2)==GF_OK && method==method2 && n==n2);
            for (i=0;i<n;++i) CHECK(off[i]==off2[i] && fac[i]==fac2[i]);
        }
    }
}
static void network_json_mutations(void) {
    static const char original[]="{\"kind\":\"network\",\"version\":2,\"data\":{\"layers\":[{\"inputs\":2,\"outputs\":2,\"weights\":[1,-2,0.25,0.5],\"biases\":[0.1,-0.2],\"activation\":\"tanh\",\"norm\":true,\"gain\":[1,2],\"shift\":[0.3,-0.4]},{\"inputs\":2,\"outputs\":2,\"weights\":[0.1,0.2,0.3,0.4],\"biases\":[0,1],\"activation\":\"softmax\"}],\"labels\":[\"hello\",\"world\"]}}";
    uint32_t rng=321; char data[sizeof original],encoded[8192]; size_t run,i;
    for (run=0;run<10000;++run) {
        gf_dense_layer layers[4],layers2[4]; double params[64],params2[64]; gf_label labels[8],labels2[8];
        char text[512],text2[512]; gf_dense_network net,net2; size_t len=sizeof(original)-1,n,n2,written;
        gf_network_json_storage a={layers,4,params,64,labels,8,text,sizeof text};
        gf_network_json_storage b={layers2,4,params2,64,labels2,8,text2,sizeof text2};
        memcpy(data,original,sizeof original);
        for (i=0;i<1+run%4;++i) { size_t p=random_value(&rng)%len; data[p]^=(char)(1u<<(random_value(&rng)%8)); }
        if (run%5==0) len=random_value(&rng)%(len+1);
        if (gf_network_json_read(data,len,&a,&net,&n)==GF_OK) {
            CHECK(gf_network_json_write(&net,labels,n,encoded,sizeof encoded,&written)==GF_OK);
            CHECK(gf_network_json_read(encoded,written,&b,&net2,&n2)==GF_OK && n==n2 && net.count==net2.count);
            for (i=0;i<n;++i) CHECK(labels[i].length==labels2[i].length && !memcmp(labels[i].data,labels2[i].data,labels[i].length));
        }
    }
}
int main(void) { csv_mutations(); network_mutations(); json_mutations(); network_json_mutations(); puts("mutation tests passed"); return 0; }
