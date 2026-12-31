/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/parse.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)
int main(void) {
    double values[3],number=0; gf_csv_field label={99,99}; const char *line="+1 1:0.5 3:1 1:2.5";
    {
        const char csv[]=" id , -1.5 , class A , 2e1 \n";
        char scratch[64]; gf_csv_field fields[4]; size_t pos=0, nf=0, features=99;
        unsigned char ignored[]={1,0,0,0};
        CHECK(gf_csv_next(csv,strlen(csv),&pos,',',scratch,sizeof scratch,fields,4,&nf)==GF_OK && nf==4);
        CHECK(gf_csv_numeric_record(scratch,sizeof scratch,fields,nf,2,ignored,values,3,&features,&label)==GF_OK);
        CHECK(features==2 && values[0]==-1.5 && values[1]==20 && label.length==7 && !memcmp(scratch+label.offset,"class A",7));
        CHECK(gf_csv_numeric_record(scratch,sizeof scratch,fields,nf,2,ignored,values,1,&features,&label)==GF_BUFFER_TOO_SMALL);
        CHECK(gf_csv_numeric_record(NULL,0,fields,nf,2,ignored,values,3,&features,&label)==GF_INVALID_ARGUMENT);
        CHECK(gf_csv_numeric_record(scratch,sizeof scratch,fields,nf,0,ignored,values,3,&features,&label)==GF_INVALID_ARGUMENT);
        CHECK(gf_csv_numeric_record(scratch,1,fields,nf,2,ignored,values,3,&features,&label)==GF_INVALID_FORMAT);
        fields[3].length=0;
        CHECK(gf_csv_numeric_record(scratch,sizeof scratch,fields,nf,2,ignored,values,3,&features,&label)==GF_INVALID_FORMAT);
        fields[3].length=1; scratch[fields[3].offset]='x';
        CHECK(gf_csv_numeric_record(scratch,sizeof scratch,fields,nf,2,ignored,values,3,&features,&label)==GF_INVALID_FORMAT);
        ignored[1]=ignored[3]=1;
        CHECK(gf_csv_numeric_record(scratch,sizeof scratch,fields,nf,2,ignored,values,3,&features,&label)==GF_DIMENSION_MISMATCH);
    }
    {
        const char csv[]="id,x,label\n9,1,A\n8,2,B\n";
        gf_csv_numeric_reader reader; gf_csv_field fields[3]; char scratch[64];
        unsigned char ignored[]={1,0,0}; size_t count=0;
        CHECK(gf_csv_numeric_reader_init(NULL,1)==GF_INVALID_ARGUMENT);
        CHECK(gf_csv_numeric_reader_init(&reader,2)==GF_INVALID_ARGUMENT);
        CHECK(gf_csv_numeric_reader_init(&reader,1)==GF_OK);
        CHECK(gf_csv_numeric_next(&reader,csv,strlen(csv),',',SIZE_MAX,ignored,2,scratch,sizeof scratch,fields,3,values,3,&count,&label)==GF_BUFFER_TOO_SMALL);
        CHECK(reader.position==0 && reader.header_pending==1);
        CHECK(gf_csv_numeric_next(&reader,csv,strlen(csv),',',SIZE_MAX,ignored,3,scratch,sizeof scratch,fields,3,values,3,&count,&label)==GF_OK);
        CHECK(reader.columns==3 && !reader.header_pending && count==1 && values[0]==1 && label.length==1 && scratch[label.offset]=='A');
        CHECK(gf_csv_numeric_next(&reader,csv,strlen(csv),',',SIZE_MAX,ignored,3,scratch,sizeof scratch,fields,3,values,3,&count,&label)==GF_OK);
        CHECK(values[0]==2 && scratch[label.offset]=='B');
        CHECK(gf_csv_numeric_next(&reader,csv,strlen(csv),',',SIZE_MAX,ignored,3,scratch,sizeof scratch,fields,3,values,3,&count,&label)==GF_END);
        CHECK(gf_csv_numeric_reader_init(&reader,1)==GF_OK);
        CHECK(gf_csv_numeric_next(&reader,"",0,',',SIZE_MAX,NULL,0,scratch,sizeof scratch,fields,3,values,3,&count,&label)==GF_INVALID_FORMAT);
        CHECK(gf_csv_numeric_next(&reader,"a,b\n1\n",6,',',SIZE_MAX,NULL,0,scratch,sizeof scratch,fields,3,values,3,&count,&label)==GF_DIMENSION_MISMATCH);
        CHECK(gf_csv_numeric_next(&reader,"a,b\n",4,',',SIZE_MAX,NULL,0,scratch,sizeof scratch,fields,3,values,3,&count,&label)==GF_END && reader.columns==2);
        CHECK(gf_csv_numeric_reader_init(&reader,0)==GF_OK);
        CHECK(gf_csv_numeric_next(&reader,"1,A\n",4,',',SIZE_MAX,NULL,0,scratch,sizeof scratch,fields,3,values,3,&count,&label)==GF_OK && values[0]==1);
        CHECK(gf_csv_numeric_next(NULL,csv,strlen(csv),',',0,NULL,0,scratch,sizeof scratch,fields,3,values,3,&count,&label)==GF_INVALID_ARGUMENT);
        CHECK(gf_csv_numeric_reader_init(&reader,0)==GF_OK);
        CHECK(gf_csv_numeric_next(&reader,"1,\"broken",9,',',SIZE_MAX,NULL,0,scratch,sizeof scratch,fields,3,values,3,&count,&label)==GF_INVALID_FORMAT);
        reader.header_pending=1;
        CHECK(gf_csv_numeric_next(&reader,"\"broken",7,',',SIZE_MAX,NULL,0,scratch,sizeof scratch,fields,3,values,3,&count,&label)==GF_INVALID_FORMAT);
    }
    CHECK(gf_parse_float("-1.25e2",7,&number)==GF_OK && number==-125);
    CHECK(gf_parse_float("NaN",3,&number)==GF_INVALID_FORMAT);
    CHECK(gf_parse_float("1x",2,&number)==GF_INVALID_FORMAT);
    CHECK(gf_parse_float(NULL,1,&number)==GF_INVALID_ARGUMENT);
    CHECK(gf_parse_float("1",128,&number)==GF_OVERFLOW);
    CHECK(gf_libsvm_parse_line(line,strlen(line),values,3,&label)==GF_OK);
    CHECK(label.offset==0 && label.length==2 && !memcmp(line+label.offset,"+1",2));
    CHECK(values[0]==2.5 && values[1]==0 && values[2]==1);
    CHECK(gf_libsvm_parse_line(" # comment",10,values,3,&label)==GF_END);
    CHECK(gf_libsvm_parse_line(" \t",2,values,3,&label)==GF_END);
    CHECK(gf_libsvm_parse_line("1 0:2",5,values,3,&label)==GF_INVALID_FORMAT);
    CHECK(gf_libsvm_parse_line("1 4:2",5,values,3,&label)==GF_DIMENSION_MISMATCH);
    CHECK(gf_libsvm_parse_line("1 x:2",5,values,3,&label)==GF_INVALID_FORMAT);
    CHECK(gf_libsvm_parse_line("1 1:no",6,values,3,&label)==GF_INVALID_FORMAT);
    CHECK(gf_libsvm_parse_line("1 1:",4,values,3,&label)==GF_INVALID_FORMAT);
    CHECK(gf_libsvm_parse_line("1",1,values,3,&label)==GF_INVALID_FORMAT);
    CHECK(gf_libsvm_parse_line("1 1048577:2",11,values,3,&label)==GF_OVERFLOW);
    CHECK(gf_libsvm_parse_line("a +2:3",6,values,3,&label)==GF_OK && values[1]==3);
    CHECK(gf_libsvm_parse_line(NULL,0,values,3,&label)==GF_INVALID_ARGUMENT);
    puts("numeric parsing tests passed"); return 0;
}
