/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/linear.h"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)
static void fit(void) {
    double x[]={1,2,2,-1,3,0,4,3,-1,4}, y[]={2,3,6,5,-2};
    double w[2]={-99,-99},bias=-99,work[32]; size_t need;
    CHECK(gf_linear_fit_workspace(0,&need)==GF_INVALID_ARGUMENT);
    CHECK(gf_linear_fit_workspace(2,NULL)==GF_INVALID_ARGUMENT);
    CHECK(gf_linear_fit_workspace(SIZE_MAX,&need)==GF_OVERFLOW);
    CHECK(gf_linear_fit_workspace(2,&need)==GF_OK && need==14);
    CHECK(gf_linear_fit(x,10,y,5,5,2,0,w,&bias,work,32)==GF_OK);
    CHECK(fabs(w[0]-1.404494382022472)<1e-12 && fabs(w[1]-(-.3146067415730337))<1e-12);
    CHECK(fabs(bias-.77528089887640406)<1e-12);
    CHECK(gf_linear_fit(x,10,y,5,5,2,.2,w,&bias,work,32)==GF_OK);
    CHECK(fabs(w[0]-1.1622375972953847)<1e-12 && fabs(w[1]-(-.33729066750530712))<1e-12);
    CHECK(fabs(bias-1.2476373928767988)<1e-12);
    CHECK(gf_linear_fit(NULL,10,y,5,5,2,0,w,&bias,work,32)==GF_INVALID_ARGUMENT);
    CHECK(gf_linear_fit(x,10,y,5,5,2,-1,w,&bias,work,32)==GF_INVALID_ARGUMENT);
    CHECK(gf_linear_fit(x,10,y,5,SIZE_MAX,2,0,w,&bias,work,32)==GF_OVERFLOW);
    CHECK(gf_linear_fit(x,9,y,5,5,2,0,w,&bias,work,32)==GF_DIMENSION_MISMATCH);
    CHECK(gf_linear_fit(x,10,y,5,5,2,0,w,&bias,work,13)==GF_BUFFER_TOO_SMALL);
    y[0]=NAN; CHECK(gf_linear_fit(x,10,y,5,5,2,0,w,&bias,work,32)==GF_INVALID_ARGUMENT); y[0]=2;
    {
        double duplicate[]={1,1,2,2,3,3}, v[]={2,4,6};
        CHECK(gf_linear_fit(duplicate,6,v,3,3,2,0,w,&bias,work,32)==GF_OK);
        CHECK(fabs(w[0]+w[1]-2)<1e-8 && fabs(bias)<1e-8);
    }
    {
        double huge[]={DBL_MAX,DBL_MAX,DBL_MAX};
        double tiny[]={1,2,3};
        w[0]=-99; bias=-99;
        CHECK(gf_linear_fit(tiny,3,huge,3,3,1,0,w,&bias,work,32)==GF_OVERFLOW);
        CHECK(w[0]==-99 && bias==-99);
    }
}
int main(void) {
    double w[]={2,-1,-2,1}, b[]={1,-1}, x[]={3,4}, y=0, p[2];
    CHECK(gf_linear_predict(w,2,1,x,2,&y)==GF_OK && y==3);
    CHECK(gf_linear_predict(NULL,2,1,x,2,&y)==GF_INVALID_ARGUMENT);
    CHECK(gf_linear_predict(w,2,1,x,1,&y)==GF_DIMENSION_MISMATCH);
    CHECK(gf_linear_predict(w,2,NAN,x,2,&y)==GF_INVALID_ARGUMENT);
    x[0]=NAN; CHECK(gf_linear_predict(w,2,1,x,2,&y)==GF_INVALID_ARGUMENT); x[0]=3;
    x[0]=DBL_MAX; CHECK(gf_linear_predict(w,2,1,x,2,&y)==GF_OVERFLOW); x[0]=3;
    CHECK(gf_logistic_probabilities(w,b,2,2,x,2,p,2)==GF_OK);
    CHECK(fabs(p[0]-1.0/(1+exp(-6)))<1e-12 && fabs(p[0]+p[1]-1)<1e-12);
    CHECK(gf_logistic_probabilities(NULL,b,2,2,x,2,p,2)==GF_INVALID_ARGUMENT);
    CHECK(gf_logistic_probabilities(w,b,1,2,x,2,p,2)==GF_INVALID_ARGUMENT);
    CHECK(gf_logistic_probabilities(w,b,2,SIZE_MAX,x,2,p,2)==GF_OVERFLOW);
    CHECK(gf_logistic_probabilities(w,b,2,2,x,2,p,1)==GF_DIMENSION_MISMATCH);
    b[1]=NAN; CHECK(gf_logistic_probabilities(w,b,2,2,x,2,p,2)==GF_INVALID_ARGUMENT);
    fit();
    puts("linear tests passed"); return 0;
}
