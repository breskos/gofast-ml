/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/split.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)
int main(void) {
    size_t classes[]={0,0,0,0,0,0,1,1,1,1,1,2},out[12],out2[12],order[12],scratch[6];
    size_t i,counts[3][3]={{0}};
    CHECK(gf_stratified_kfold(classes,12,3,3,12,out,12,order,12,scratch,6)==GF_OK);
    for (i=0;i<12;++i) { CHECK(out[i]<3); ++counts[classes[i]][out[i]]; }
    CHECK(counts[0][0]==2 && counts[0][1]==2 && counts[0][2]==2);
    CHECK(counts[1][0]+counts[1][1]+counts[1][2]==5 && counts[2][2]==1);
    CHECK(gf_stratified_kfold(classes,12,3,3,12,out2,12,order,12,scratch,6)==GF_OK);
    for (i=0;i<12;++i) CHECK(out[i]==out2[i]);
    CHECK(gf_stratified_split(classes,12,3,.99,42,out,12,order,12,scratch,6)==GF_OK);
    for (i=0;i<6;++i) out2[i]=0;
    for (i=0;i<12;++i) ++out2[2*classes[i]+out[i]];
    CHECK(out2[0]==5 && out2[1]==1 && out2[2]==4 && out2[3]==1 && out2[4]==1);
    CHECK(gf_stratified_split(classes,12,3,.01,42,out,12,order,12,scratch,6)==GF_OK);
    for (i=0;i<6;++i) out2[i]=0;
    for (i=0;i<12;++i) ++out2[2*classes[i]+out[i]];
    CHECK(out2[0]==1 && out2[1]==5 && out2[2]==1 && out2[3]==4 && out2[5]==1);
    CHECK(gf_stratified_kfold(classes,12,3,1,12,out,12,order,12,scratch,6)==GF_INVALID_ARGUMENT);
    CHECK(gf_stratified_split(classes,12,3,NAN,42,out,12,order,12,scratch,6)==GF_INVALID_ARGUMENT);
    CHECK(gf_stratified_split(classes,12,3,.5,42,out,11,order,12,scratch,6)==GF_BUFFER_TOO_SMALL);
    CHECK(gf_stratified_kfold(classes,12,SIZE_MAX,3,12,out,12,order,12,scratch,6)==GF_OVERFLOW);
    classes[0]=3; CHECK(gf_stratified_kfold(classes,12,3,3,12,out,12,order,12,scratch,6)==GF_DIMENSION_MISMATCH);
    CHECK(gf_stratified_kfold(NULL,12,3,3,12,out,12,order,12,scratch,6)==GF_INVALID_ARGUMENT);
    puts("split tests passed"); return 0;
}
