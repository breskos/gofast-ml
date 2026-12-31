/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/csv.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)
int main(void) {
    const char data[]="\n\r\nname,value,empty\r\n\"a,\"\"b\"\"\r\nc\",42,\r\nlast,x,y";
    char scratch[64]; gf_csv_field f[4]; size_t pos=0,n=99;
    CHECK(gf_csv_next(data,sizeof(data)-1,&pos,',',scratch,sizeof scratch,f,4,&n)==GF_OK && n==3);
    CHECK(f[0].length==4 && !memcmp(scratch+f[0].offset,"name",4));
    CHECK(gf_csv_next(data,sizeof(data)-1,&pos,',',scratch,sizeof scratch,f,4,&n)==GF_OK && n==3);
    CHECK(f[0].length==7 && !memcmp(scratch+f[0].offset,"a,\"b\"\nc",7));
    CHECK(f[1].length==2 && !memcmp(scratch+f[1].offset,"42",2) && f[2].length==0);
    CHECK(gf_csv_next(data,sizeof(data)-1,&pos,',',scratch,sizeof scratch,f,4,&n)==GF_OK && n==3);
    CHECK(gf_csv_next(data,sizeof(data)-1,&pos,',',scratch,sizeof scratch,f,4,&n)==GF_END && n==0);
    pos=0; n=99; CHECK(gf_csv_next("a,b",3,&pos,',',scratch,1,f,4,&n)==GF_BUFFER_TOO_SMALL && pos==0 && n==99);
    CHECK(gf_csv_next("a,b",3,&pos,',',scratch,64,f,1,&n)==GF_BUFFER_TOO_SMALL && pos==0);
    CHECK(gf_csv_next("\"bad",4,&pos,',',scratch,64,f,4,&n)==GF_INVALID_FORMAT && pos==0);
    CHECK(gf_csv_next("a\"b",3,&pos,',',scratch,64,f,4,&n)==GF_INVALID_FORMAT);
    CHECK(gf_csv_next("\"x\"z",4,&pos,',',scratch,64,f,4,&n)==GF_INVALID_FORMAT);
    CHECK(gf_csv_next("a",1,&pos,'"',scratch,64,f,4,&n)==GF_INVALID_ARGUMENT);
    CHECK(gf_csv_next(NULL,0,&pos,',',scratch,64,f,4,&n)==GF_INVALID_ARGUMENT);
    CHECK(gf_csv_next("a;",2,&pos,';',scratch,64,f,4,&n)==GF_OK && n==2 && f[1].length==0);
    puts("csv tests passed"); return 0;
}
