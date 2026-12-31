/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/persist.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)
static gf_status read_json(const char *json, gf_scale_method *method, double *off, double *fac, size_t cap, size_t *n) {
    return gf_scaler_json_read(json,strlen(json),method,off,fac,cap,n);
}
static void network(void) {
    static const char ref[]="{\"kind\":\"network\",\"version\":2,\"data\":{\"layers\":[{\"inputs\":2,\"outputs\":2,\"weights\":[1,-2,0.25,0.5],\"biases\":[0.1,-0.2],\"activation\":\"tanh\",\"norm\":true,\"gain\":[1,2],\"shift\":[0.3,-0.4]},{\"inputs\":2,\"outputs\":2,\"weights\":[0.1,0.2,0.3,0.4],\"biases\":[0,1],\"activation\":\"softmax\"}],\"labels\":[\"M\\u00fcller\",\"yes\"]}}";
    static const char legacy[]="{\"kind\":\"network\",\"version\":1,\"data\":{\"layers\":[{\"inputs\":1,\"outputs\":1,\"weights\":[2],\"biases\":[1],\"activation\":\"linear\"}]}}";
    gf_dense_layer layers[4],layers2[4]; double params[64],params2[64],input[]={.5,-1},out[2],scratch[8]; gf_label labels[4],labels2[4]; char bytes[64],bytes2[64],encoded[2048];
    gf_network_json_storage storage={layers,4,params,64,labels,4,bytes,64},storage2={layers2,4,params2,64,labels2,4,bytes2,64};
    gf_dense_network net,net2; size_t count,i,size,written,count2;
    CHECK(gf_network_json_read(ref,strlen(ref),&storage,&net,&count)==GF_OK && net.count==2 && count==2);
    CHECK(labels[0].length==7 && !memcmp(labels[0].data,"M\xc3\xbcller",7));
    CHECK(labels[1].length==3 && !memcmp(labels[1].data,"yes",3));
    CHECK(gf_dense_predict(&net,input,2,out,2,scratch,8)==GF_OK);
    CHECK(fabs(out[0]-.27376380627689589)<1e-14 && fabs(out[1]-.72623619372310411)<1e-14);
    CHECK(gf_network_json_size(&net,labels,count,&size)==GF_OK && size<sizeof encoded);
    CHECK(gf_network_json_write(&net,labels,count,encoded,size-1,&written)==GF_BUFFER_TOO_SMALL);
    CHECK(gf_network_json_write(&net,labels,count,encoded,sizeof encoded,&written)==GF_OK && written==size);
    CHECK(gf_network_json_read(encoded,written,&storage2,&net2,&count2)==GF_OK && count2==count);
    CHECK(labels2[0].length==labels[0].length && !memcmp(labels2[0].data,labels[0].data,labels[0].length));
    CHECK(gf_dense_predict(&net2,input,2,out,2,scratch,8)==GF_OK && fabs(out[0]-.27376380627689589)<1e-14);
    CHECK(gf_network_json_size(&net,labels,1,&size)==GF_DIMENSION_MISMATCH);
    CHECK(gf_network_json_read(legacy,strlen(legacy),&storage,&net,&count)==GF_OK && net.count==1 && count==0);
    input[0]=3; CHECK(gf_dense_predict(&net,input,1,out,1,scratch,8)==GF_OK && out[0]==7);
    for (i=0;i<strlen(ref);++i) CHECK(gf_network_json_read(ref,i,&storage,&net,&count)!=GF_OK);
    storage.layer_capacity=1; CHECK(gf_network_json_read(ref,strlen(ref),&storage,&net,&count)==GF_BUFFER_TOO_SMALL); storage.layer_capacity=4;
    storage.parameter_capacity=2; CHECK(gf_network_json_read(ref,strlen(ref),&storage,&net,&count)==GF_BUFFER_TOO_SMALL); storage.parameter_capacity=64;
    storage.label_byte_capacity=1; CHECK(gf_network_json_read(ref,strlen(ref),&storage,&net,&count)==GF_BUFFER_TOO_SMALL); storage.label_byte_capacity=64;
    {
        const char *unsupported="{\"kind\":\"network\",\"version\":2,\"data\":{\"layers\":[{\"inputs\":1,\"outputs\":1,\"weights\":[1],\"biases\":[0],\"dropout\":0.2}]}}";
        CHECK(gf_network_json_read(unsupported,strlen(unsupported),&storage,&net,&count)==GF_INVALID_FORMAT);
    }
    {
        const char *emoji="{\"kind\":\"network\",\"version\":2,\"data\":{\"layers\":[{\"outputs\":1,\"weights\":[1],\"inputs\":1,\"biases\":[0]}],\"labels\":[\"\\ud83d\\ude00\"]}}";
        CHECK(gf_network_json_read(emoji,strlen(emoji),&storage,&net,&count)==GF_OK && count==1);
        CHECK(labels[0].length==4 && !memcmp(labels[0].data,"\xf0\x9f\x98\x80",4));
        CHECK(gf_network_json_write(&net,NULL,0,encoded,sizeof encoded,&written)==GF_OK);
        CHECK(gf_network_json_read(encoded,written,&storage2,&net2,&count2)==GF_OK && count2==0);
        {
            gf_label bad={"\xc0\x80",2},empty={NULL,0};
            CHECK(gf_network_json_size(&net,&bad,1,&size)==GF_INVALID_ARGUMENT);
            CHECK(gf_network_json_write(&net,&empty,1,encoded,sizeof encoded,&written)==GF_OK);
            CHECK(gf_network_json_read(encoded,written,&storage2,&net2,&count2)==GF_OK && count2==1 && labels2[0].length==0);
        }
    }
    {
        const char *utf8="{\"kind\":\"network\",\"version\":2,\"data\":{\"layers\":[{\"inputs\":1,\"outputs\":3,\"weights\":[1,2,3],\"biases\":[0,0,0],\"batch_norm\":null,\"unknown\":[true]}],\"labels\":[\"\xc3\xa9\",\"\xe2\x82\xac\",\"\xf0\x9f\x98\x80\"]}}";
        CHECK(gf_network_json_read(utf8,strlen(utf8),&storage,&net,&count)==GF_OK && count==3);
        CHECK(labels[0].length==2 && !memcmp(labels[0].data,"\xc3\xa9",2));
        CHECK(labels[1].length==3 && !memcmp(labels[1].data,"\xe2\x82\xac",3));
        CHECK(labels[2].length==4 && !memcmp(labels[2].data,"\xf0\x9f\x98\x80",4));
    }
    {
        const char *escapes="{\"kind\":\"network\",\"version\":2,\"data\":{\"layers\":[{\"inputs\":1,\"outputs\":1,\"weights\":[1],\"biases\":[0]}],\"labels\":[\"\\u00FC\\n\\t\\\"\\\\\"]}}";
        CHECK(gf_network_json_read(escapes,strlen(escapes),&storage,&net,&count)==GF_OK && count==1);
        CHECK(labels[0].length==6 && !memcmp(labels[0].data,"\xc3\xbc\n\t\"\\",6));
        CHECK(gf_network_json_write(&net,labels,count,encoded,sizeof encoded,&written)==GF_OK);
        CHECK(gf_network_json_read(encoded,written,&storage2,&net2,&count2)==GF_OK && count2==1);
        CHECK(labels2[0].length==6 && !memcmp(labels2[0].data,labels[0].data,6));
    }
    {
        const char *invalid="{\"kind\":\"network\",\"version\":2,\"data\":{\"layers\":[{\"inputs\":1,\"outputs\":1,\"weights\":[1],\"biases\":[0]}],\"labels\":[\"\\u00G0\"]}}";
        CHECK(gf_network_json_read(invalid,strlen(invalid),&storage,&net,&count)==GF_INVALID_FORMAT);
    }
}
int main(void) {
    const char *reference="{\"kind\":\"scaler\",\"version\":2,\"data\":{\"method\":\"standardize\",\"offset\":[1.25,-2],\"factor\":[0.5,2]}}\n";
    const char *reordered="{\"extra\":[true,false,null,{\"x\":\"\\u00e4\",\"y\":1e3}],\"data\":{\"factor\":[.5,2],\"offset\":[1.25,-2],\"method\":\"min-max\"},\"version\":3,\"kind\":\"scaler\"}";
    double off[4],fac[4],src_off[]={1.25,-2},src_fac[]={.5,2}; size_t n=0,size=0,written=0; gf_scale_method method; char out[256];
    CHECK(read_json(reference,&method,off,fac,4,&n)==GF_OK && method==GF_STANDARDIZE && n==2);
    CHECK(off[0]==1.25 && off[1]==-2 && fac[0]==.5 && fac[1]==2);
    CHECK(gf_scaler_json_size(method,src_off,src_fac,2,&size)==GF_OK && size==strlen(reference));
    CHECK(gf_scaler_json_write(method,src_off,src_fac,2,out,size-1,&written)==GF_BUFFER_TOO_SMALL);
    CHECK(gf_scaler_json_write(method,src_off,src_fac,2,out,sizeof out,&written)==GF_OK);
    CHECK(written==size && !memcmp(out,reference,size));
    CHECK(read_json(reordered,&method,off,fac,4,&n)==GF_INVALID_FORMAT); /* .5 is not JSON */
    {
        const char *valid="{\"extra\":[true,false,null,{\"x\":\"\\u00e4\",\"y\":1e3}],\"data\":{\"factor\":[0.5,2],\"offset\":[1.25,-2],\"method\":\"min-max\"},\"version\":3,\"k\\u0069nd\":\"scaler\"}";
        CHECK(read_json(valid,&method,off,fac,4,&n)==GF_OK && method==GF_MIN_MAX && n==2);
    }
    CHECK(read_json(reference,&method,off,fac,1,&n)==GF_BUFFER_TOO_SMALL);
    CHECK(read_json("{\"kind\":\"scaler\",\"version\":1,\"data\":{\"offset\":[1],\"factor\":[2]}}",&method,off,fac,4,&n)==GF_INVALID_FORMAT);
    CHECK(read_json("{\"kind\":\"scaler\",\"version\":2.0,\"data\":{\"offset\":[1],\"factor\":[2]}}",&method,off,fac,4,&n)==GF_INVALID_FORMAT);
    CHECK(read_json("{\"kind\":\"x\",\"version\":2,\"data\":{}}",&method,off,fac,4,&n)==GF_INVALID_FORMAT);
    CHECK(read_json("{\"kind\":\"scaler\",\"version\":2,\"data\":{\"offset\":[1],\"factor\":[0]}}",&method,off,fac,4,&n)==GF_INVALID_FORMAT);
    CHECK(read_json("{\"kind\":\"scaler\",\"version\":2,\"data\":{\"offset\":[1,2],\"factor\":[1]}}",&method,off,fac,4,&n)==GF_INVALID_FORMAT);
    CHECK(read_json("{\"kind\":\"scaler\",\"version\":2,\"data\":{\"offset\":[01],\"factor\":[1]}}",&method,off,fac,4,&n)==GF_INVALID_FORMAT);
    CHECK(read_json("{\"kind\":\"scaler\",\"version\":2,\"version\":2,\"data\":{}}",&method,off,fac,4,&n)==GF_INVALID_FORMAT);
    CHECK(read_json("{\"kind\":\"scaler\",\"version\":2,\"data\":{\"offset\":[1],\"factor\":[1]}} garbage",&method,off,fac,4,&n)==GF_INVALID_FORMAT);
    CHECK(gf_scaler_json_read(NULL,0,&method,off,fac,4,&n)==GF_INVALID_ARGUMENT);
    src_fac[0]=0; CHECK(gf_scaler_json_size(GF_STANDARDIZE,src_off,src_fac,2,&size)==GF_INVALID_ARGUMENT);
    src_fac[0]=NAN; CHECK(gf_scaler_json_size(GF_MIN_MAX,src_off,src_fac,2,&size)==GF_INVALID_ARGUMENT);
    network(); puts("persistence tests passed"); return 0;
}
