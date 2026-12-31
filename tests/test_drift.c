/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/drift.h"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)
static void adwin(void) {
    static gf_adwin a; size_t i,hits=0; int drift; double sum=0,variance=0,mean;
    /* gopher-learn v0.21.1: 2,000 zeros, 2,000 ones, 2,000 zeros. */
    static const size_t expected[]={2008,2009,2010,2011,2012,2013,2014,2015,2016,2017,2020,2023,2027,2038,2085,
                                    4008,4009,4010,4011,4012,4013,4014,4015,4016,4017,4020,4023,4027,4038,4085};
    CHECK(gf_adwin_init(NULL,.002,5,5,1)==GF_INVALID_ARGUMENT);
    CHECK(gf_adwin_init(&a,0,5,5,1)==GF_INVALID_ARGUMENT);
    CHECK(gf_adwin_init(&a,.002,5,1,1)==GF_INVALID_ARGUMENT);
    CHECK(gf_adwin_init(&a,.002,5,5,1)==GF_OK && gf_adwin_mean(&a)==0);
    CHECK(gf_adwin_add(&a,NAN,&drift)==GF_INVALID_ARGUMENT);
    CHECK(gf_adwin_add(&a,2,&drift)==GF_OK && gf_adwin_mean(&a)==2);
    CHECK(gf_adwin_reset(&a)==GF_OK);
    for (i=0;i<6000;++i) {
        CHECK(gf_adwin_add(&a,(i>=2000 && i<4000)?1:0,&drift)==GF_OK);
        if (drift) { CHECK(hits<sizeof expected/sizeof expected[0] && expected[hits]==i); ++hits; }
    }
    CHECK(hits==sizeof expected/sizeof expected[0] && a.width==2000 && a.total==0 && a.variance==0 && a.change<0);
    CHECK(gf_adwin_reset(&a)==GF_OK && a.width==0 && a.delta==.002);
    CHECK(gf_adwin_reset(NULL)==GF_INVALID_ARGUMENT);
    CHECK(gf_adwin_init(&a,1e-9,5,2,7)==GF_OK);
    for (i=0;i<1000;++i) { double x=(double)(i%10)/9; sum+=x; CHECK(gf_adwin_add(&a,x,&drift)==GF_OK && !drift); }
    mean=sum/1000; for (i=0;i<1000;++i) { double d=(double)(i%10)/9-mean; variance+=d*d; }
    CHECK(a.width==1000 && fabs(a.total-sum)<1e-9 && fabs(a.variance-variance)<1e-7);
    CHECK(gf_adwin_init(&a,.002,5,5,32)==GF_OK);
    for (i=0;i<4000;++i) { CHECK(gf_adwin_add(&a,i<2000?0:1,&drift)==GF_OK); if (drift) CHECK(i%32==31); }
    a.width=UINT64_MAX; CHECK(gf_adwin_add(&a,0,&drift)==GF_OVERFLOW);
    CHECK(gf_adwin_init(&a,.002,5,5,1)==GF_OK);
    for (i=0;i<1100;++i) {
        CHECK(gf_adwin_add(&a,i<1000 ? -2 : 3,&drift)==GF_OK);
        if (drift) { CHECK(i==1002 && a.width==555 && fabs(a.change-.7894736842105263)<1e-12); break; }
    }
    CHECK(i==1002);
    CHECK(gf_adwin_reset(&a)==GF_OK);
    CHECK(gf_adwin_add(&a,DBL_MAX,&drift)==GF_OK);
    CHECK(gf_adwin_add(&a,DBL_MAX,&drift)==GF_OVERFLOW && a.width==1 && a.total==DBL_MAX);
}
int main(void) {
    gf_page_hinkley p; int drift=0; size_t i;
    CHECK(gf_page_hinkley_init(NULL)==GF_INVALID_ARGUMENT);
    CHECK(gf_page_hinkley_reset(NULL)==GF_INVALID_ARGUMENT);
    CHECK(gf_page_hinkley_init(&p)==GF_OK);
    CHECK(p.delta==0.005 && p.threshold==50 && p.alpha==0.9999 && p.min_samples==30);
    CHECK(gf_page_hinkley_add(NULL,0,&drift)==GF_INVALID_ARGUMENT);
    CHECK(gf_page_hinkley_add(&p,NAN,&drift)==GF_INVALID_ARGUMENT);
    p.alpha=0; CHECK(gf_page_hinkley_add(&p,0,&drift)==GF_INVALID_ARGUMENT); p.alpha=1;
    p.threshold=0.5; p.min_samples=3;
    for (i=0;i<20;i++) CHECK(gf_page_hinkley_add(&p,0,&drift)==GF_OK && !drift);
    CHECK(gf_page_hinkley_add(&p,1,&drift)==GF_OK && drift && p.count==0 && p.threshold==0.5);
    p.count=UINT64_MAX; CHECK(gf_page_hinkley_add(&p,0,&drift)==GF_OVERFLOW);
    CHECK(gf_page_hinkley_reset(&p)==GF_OK);
    p.mean=-DBL_MAX; CHECK(gf_page_hinkley_add(&p,DBL_MAX,&drift)==GF_OVERFLOW);
    adwin(); puts("drift tests passed"); return 0;
}
