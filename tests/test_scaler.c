/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/scaler.h"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)
int main(void) {
    double x[]={1,5,3,5,5,5}, off[2], fac[2], y[2]={3,5};
    CHECK(gf_scaler_fit(x,3,2,GF_STANDARDIZE,off,fac)==GF_OK);
    CHECK(off[0]==3 && off[1]==5 && fabs(fac[0]-sqrt(3.0/8))<1e-12 && fac[1]==1);
    CHECK(gf_scaler_apply(off,fac,y,y,2,0)==GF_OK && y[0]==0 && y[1]==0);
    CHECK(gf_scaler_apply(off,fac,y,y,2,1)==GF_OK && y[0]==3 && y[1]==5);
    CHECK(gf_scaler_fit(x,3,2,GF_MIN_MAX,off,fac)==GF_OK);
    CHECK(off[0]==1 && off[1]==5 && fac[0]==0.25 && fac[1]==1);
    CHECK(gf_scaler_fit(NULL,3,2,GF_MIN_MAX,off,fac)==GF_INVALID_ARGUMENT);
    CHECK(gf_scaler_fit(x,3,2,(gf_scale_method)4,off,fac)==GF_INVALID_ARGUMENT);
    CHECK(gf_scaler_fit(x,SIZE_MAX,2,GF_MIN_MAX,off,fac)==GF_OVERFLOW);
    x[0]=NAN; CHECK(gf_scaler_fit(x,3,2,GF_MIN_MAX,off,fac)==GF_INVALID_ARGUMENT); x[0]=1;
    x[2]=NAN; CHECK(gf_scaler_fit(x,3,2,GF_MIN_MAX,off,fac)==GF_INVALID_ARGUMENT); x[2]=3;
    x[0]=DBL_MAX; x[2]=-DBL_MAX; CHECK(gf_scaler_fit(x,3,2,GF_MIN_MAX,off,fac)==GF_OVERFLOW);
    CHECK(gf_scaler_apply(NULL,fac,y,y,2,0)==GF_INVALID_ARGUMENT);
    off[0]=0; fac[0]=0; CHECK(gf_scaler_apply(off,fac,y,y,2,0)==GF_INVALID_ARGUMENT);
    fac[0]=DBL_MAX; y[0]=2; CHECK(gf_scaler_apply(off,fac,y,y,2,0)==GF_OVERFLOW);
    puts("scaler tests passed"); return 0;
}
