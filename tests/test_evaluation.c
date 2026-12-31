/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/evaluation.h"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)
#define NEAR(a,b) (fabs((a)-(b)) < 1e-12)

static void confusion(void) {
    uint64_t cells[9]; gf_confusion m; gf_class_metrics s; gf_class_summary summary; size_t i;
    CHECK(gf_confusion_init(NULL,2,cells,9)==GF_INVALID_ARGUMENT);
    CHECK(gf_confusion_init(&m,2,NULL,9)==GF_INVALID_ARGUMENT);
    CHECK(gf_confusion_init(&m,0,cells,9)==GF_INVALID_ARGUMENT);
    CHECK(gf_confusion_init(&m,SIZE_MAX,cells,9)==GF_OVERFLOW);
    CHECK(gf_confusion_init(&m,3,cells,8)==GF_BUFFER_TOO_SMALL);
    CHECK(gf_confusion_init(&m,3,cells,9)==GF_OK);
    CHECK(gf_confusion_class(&m,0,&s)==GF_OK && s.f1==0 && s.accuracy==0);
    CHECK(gf_confusion_add(NULL,0,0)==GF_INVALID_ARGUMENT);
    CHECK(gf_confusion_add(&m,3,0)==GF_DIMENSION_MISMATCH);
    CHECK(gf_confusion_add(&m,0,3)==GF_DIMENSION_MISMATCH);
    for (i=0;i<4;i++) CHECK(gf_confusion_add(&m,0,0)==GF_OK);
    for (i=0;i<2;i++) CHECK(gf_confusion_add(&m,0,1)==GF_OK);
    for (i=0;i<3;i++) CHECK(gf_confusion_add(&m,1,0)==GF_OK);
    CHECK(gf_confusion_add(&m,1,1)==GF_OK);
    CHECK(gf_confusion_add(&m,2,2)==GF_OK);
    CHECK(gf_confusion_class(&m,0,&s)==GF_OK);
    CHECK(s.tp==4 && s.fn==2 && s.fp==3 && s.tn==2);
    CHECK(NEAR(s.accuracy,6.0/11) && NEAR(s.recall,4.0/6));
    CHECK(NEAR(s.specificity,2.0/5) && NEAR(s.precision,4.0/7));
    CHECK(NEAR(s.f1,8.0/13) && NEAR(s.balanced_accuracy,(4.0/6+2.0/5)/2));
    CHECK(NEAR(s.fallout,3.0/5) && NEAR(s.false_discovery_rate,3.0/7));
    CHECK(NEAR(s.negative_predictive_value,.5) && NEAR(s.informedness,4.0/6+2.0/5-1));
    CHECK(NEAR(s.markedness,4.0/7+.5-1));
    CHECK(gf_confusion_summary(&m,&summary)==GF_OK);
    CHECK(NEAR(summary.accuracy,6.0/11) && NEAR(summary.macro_f1,(8.0/13+2.0/7+1)/3));
    CHECK(gf_confusion_summary(NULL,&summary)==GF_INVALID_ARGUMENT);
    CHECK(gf_confusion_class(&m,3,&s)==GF_DIMENSION_MISMATCH);
    CHECK(gf_confusion_class(&m,0,NULL)==GF_INVALID_ARGUMENT);
    m.count=UINT64_MAX; CHECK(gf_confusion_add(&m,0,0)==GF_OVERFLOW);
}
static void regression(void) {
    gf_regression_metrics m={0};
    CHECK(gf_regression_mae(NULL)==0 && gf_regression_rmse(NULL)==0 && gf_regression_r2(NULL)==0);
    CHECK(gf_regression_mae(&m)==0 && gf_regression_rmse(&m)==0 && gf_regression_r2(&m)==0);
    CHECK(gf_regression_add(NULL,1,1)==GF_INVALID_ARGUMENT);
    CHECK(gf_regression_add(&m,NAN,1)==GF_INVALID_ARGUMENT);
    CHECK(gf_regression_add(&m,1,INFINITY)==GF_INVALID_ARGUMENT);
    CHECK(gf_regression_add(&m,1,2)==GF_OK);
    CHECK(gf_regression_r2(&m)==0);
    CHECK(gf_regression_add(&m,2,2)==GF_OK);
    CHECK(gf_regression_add(&m,3,2)==GF_OK);
    CHECK(NEAR(gf_regression_mae(&m),2.0/3));
    CHECK(NEAR(gf_regression_rmse(&m),sqrt(2.0/3)));
    CHECK(NEAR(gf_regression_r2(&m),0));
    CHECK(gf_regression_add(&m,DBL_MAX,-DBL_MAX)==GF_OVERFLOW && m.count==3);
    m.count=UINT64_MAX; CHECK(gf_regression_add(&m,1,1)==GF_OVERFLOW);
}
static void scores(void) {
    double values[]={.1,.9,.6,.4,.6,.4,.9,.1}; size_t labels[]={1,1,0,0};
    gf_score_item items[4]; gf_score_metrics m;
    CHECK(gf_score_evaluate(values,8,labels,4,2,1,items,4,&m)==GF_OK);
    CHECK(NEAR(m.auc,.875) && NEAR(m.brier,.27) && NEAR(m.log_loss,-log(.9*.4*.6*.9)/4));
    CHECK(gf_score_evaluate(NULL,0,NULL,0,2,1,NULL,0,&m)==GF_OK && m.auc==0);
    CHECK(gf_score_evaluate(NULL,0,labels,4,2,1,items,4,&m)==GF_INVALID_ARGUMENT);
    CHECK(gf_score_evaluate(values,8,labels,4,2,2,items,4,&m)==GF_INVALID_ARGUMENT);
    CHECK(gf_score_evaluate(values,7,labels,4,2,1,items,4,&m)==GF_DIMENSION_MISMATCH);
    CHECK(gf_score_evaluate(values,8,labels,4,2,1,items,3,&m)==GF_BUFFER_TOO_SMALL);
    labels[0]=2; CHECK(gf_score_evaluate(values,8,labels,4,2,1,items,4,&m)==GF_DIMENSION_MISMATCH); labels[0]=1;
    values[0]=NAN; CHECK(gf_score_evaluate(values,8,labels,4,2,1,items,4,&m)==GF_INVALID_ARGUMENT); values[0]=.1;
    values[0]=DBL_MAX; values[1]=DBL_MAX; CHECK(gf_score_evaluate(values,8,labels,4,2,1,items,4,&m)==GF_OVERFLOW);
    values[0]=-1; values[1]=0; labels[0]=0;
    CHECK(gf_score_evaluate(values,2,labels,1,2,1,items,4,&m)==GF_OK && NEAR(m.log_loss,log(2)) && m.auc==0);
}
static void prequential(void) {
    gf_prequential p; double ring[3],err; uint64_t cells[4]; gf_class_metrics metrics;
    CHECK(gf_prequential_init(NULL,ring,3,0,NULL,0)==GF_INVALID_ARGUMENT);
    CHECK(gf_prequential_init(&p,ring,0,0,NULL,0)==GF_INVALID_ARGUMENT);
    CHECK(gf_prequential_init(&p,ring,3,2,cells,3)==GF_BUFFER_TOO_SMALL);
    CHECK(gf_prequential_init(&p,ring,3,2,cells,4)==GF_OK);
    CHECK(gf_prequential_accuracy(&p)==0 && gf_prequential_accuracy(NULL)==0);
    CHECK(gf_prequential_add_class(&p,0,2,&err)==GF_DIMENSION_MISMATCH);
    CHECK(gf_prequential_add_class(&p,0,0,&err)==GF_OK && err==0);
    CHECK(gf_prequential_add_class(&p,1,0,&err)==GF_OK && err==1);
    CHECK(gf_prequential_add_class(&p,1,1,&err)==GF_OK);
    CHECK(gf_prequential_add_class(&p,0,1,&err)==GF_OK && err==1);
    CHECK(NEAR(gf_prequential_accuracy(&p),1.0/3));
    CHECK(gf_confusion_class(&p.classification,0,&metrics)==GF_OK && metrics.tp==1 && metrics.fn==1);
    CHECK(gf_prequential_add_regression(&p,1,2,&err)==GF_INVALID_ARGUMENT);
    p.classification.count=UINT64_MAX; CHECK(gf_prequential_add_class(&p,0,0,&err)==GF_OVERFLOW);
    CHECK(gf_prequential_init(&p,ring,3,0,NULL,0)==GF_OK);
    CHECK(gf_prequential_add_class(&p,0,0,&err)==GF_INVALID_ARGUMENT);
    CHECK(gf_prequential_add_regression(&p,0,1,&err)==GF_OK && err==1);
    CHECK(gf_prequential_add_regression(&p,0,2,&err)==GF_OK && err==2);
    CHECK(gf_prequential_add_regression(&p,0,0,&err)==GF_OK);
    CHECK(gf_prequential_add_regression(&p,0,3,&err)==GF_OK);
    CHECK(NEAR(gf_prequential_mae(&p),5.0/3) && NEAR(gf_prequential_rmse(&p),sqrt(13.0/3)));
    CHECK(NEAR(gf_regression_mae(&p.regression),1.5));
    CHECK(gf_prequential_add_regression(&p,NAN,0,&err)==GF_INVALID_ARGUMENT);
    CHECK(gf_prequential_mae(NULL)==0 && gf_prequential_rmse(NULL)==0);
}
int main(void) { confusion(); regression(); scores(); prequential(); puts("evaluation tests passed"); return 0; }
