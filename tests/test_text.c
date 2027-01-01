/* SPDX-License-Identifier: Apache-2.0 */
/* Tables as text, character by character as the reference prints them. */
#include "support.h"
#include "gofast/text.h"
static void same(size_t n, const char *got, const char *want) { if (n != strlen(want) || strcmp(got, want)) { fprintf(stderr, "got:\n%s\nwant:\n%s\n", got, want); exit(1); } }
int main(void) {
    static const gf_label labels[] = {{"cat",3},{"gr\xc3\xb6\xc3\x9f" "e",7},{"x",1}}; uint64_t cells[9] = {1200,30,4, 7,88,0, 1,2,3}; gf_confusion m; gf_regression_metrics r = {0,0,0,0,0}; char out[2000], cut[20]; size_t n; gf_dense_layer l[3]; gf_dense_network net; static double v[5000];
    m.cells = cells; m.classes = 3; m.count = 1335;
    n = gf_confusion_text(&m, labels, out, sizeof out); same(n, out, "  actual \\ predicted   cat  gr\xc3\xb6\xc3\x9f" "e  x\n                 cat  1200     30  4\n               gr\xc3\xb6\xc3\x9f" "e     7     88  0\n                   x     1      2  3\n");
    CHECK(gf_confusion_text(&m, labels, NULL, 0) == n && gf_confusion_text(&m, labels, cut, sizeof cut) == n && !memcmp(cut, out, 19) && !cut[19]); CHECK(!gf_confusion_text(NULL, labels, out, 9));
    n = gf_class_text(&m, 1, labels[1], .95, out, sizeof out); same(n, out, "summary for class gr\xc3\xb6\xc3\x9f" "e\n  TP: 88  TN: 1208  FP: 32  FN: 7\n  recall:              0.926\n  precision:           0.733\n  fallout:             0.026\n  false discovery:     0.267\n  neg. predictive:     0.994\n  accuracy:            0.971\n  F1:                  0.819\n  balanced accuracy:   0.950\n  informedness:        0.901\n  markedness:          0.728\n  ROC-AUC:             0.950\n");
    CHECK(gf_class_text(&m, 1, labels[1], NAN, out, sizeof out) < n && !gf_class_text(&m, 3, labels[1], 0, out, sizeof out));
    CHECK_OK(gf_regression_add(&r, 1, 2)); CHECK_OK(gf_regression_add(&r, 3, 3)); n = gf_regression_text(&r, out, sizeof out); same(n, out, "MAE: 0.5000  RMSE: 0.7071  R\xc2\xb2: 0.500\n");
    memset(l, 0, sizeof l); l[0].inputs = 20; l[0].outputs = l[1].inputs = 128; l[1].outputs = l[2].inputs = 8; l[2].outputs = 3; l[0].activation = l[1].activation = GF_RELU; l[2].activation = GF_SOFTMAX; l[0].weights = v; l[0].biases = v+2560; l[0].gain = v+2700; l[0].shift = v+2900; l[1].weights = v+3100; l[1].biases = v+4200; l[1].gain = v+4210; l[1].shift = v+4220; l[2].weights = v+4230; l[2].biases = v+4260; net.layers = l; net.count = 3;
    n = gf_dense_text(&net, 0, labels, out, sizeof out); same(n, out, "layer  inputs  outputs  activation  parameters  \n1      20      128      relu        2944        layer norm\n2      128     8        relu        1048        layer norm\n3      8       3        softmax     27          \n4019 parameters: 31.4 KB as float64, 15.7 KB as float32\nlabels: cat, gr\xc3\xb6\xc3\x9f" "e, x\n");
    gf_dense_text(&net, .25, NULL, out, sizeof out); CHECK(strstr(out, "2944        dropout 0.25, layer norm\n") && !strstr(out, "labels")); CHECK(!gf_dense_text(NULL, 0, NULL, out, 5)); puts("text tests passed"); return 0;
}
