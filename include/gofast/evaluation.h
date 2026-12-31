/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_EVALUATION_H
#define GOFAST_EVALUATION_H

#include "gofast/gofast.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Row-major matrix indexed by [actual * classes + predicted]. The caller
 * owns the cells, which must remain writable for the life of the object.
 * Do not change cells or fields directly after initialization. */
typedef struct {
    uint64_t *cells;
    size_t classes;
    uint64_t count;
} gf_confusion;

typedef struct {
    uint64_t tp, tn, fp, fn;
    double accuracy, recall, specificity, precision, f1, balanced_accuracy;
    double fallout, false_discovery_rate, negative_predictive_value, informedness, markedness;
} gf_class_metrics;
typedef struct {
    double accuracy, macro_one_vs_rest_accuracy, macro_precision, macro_recall, macro_f1, macro_balanced_accuracy;
} gf_class_summary;

/* Clears exactly classes * classes entries. Storage must not alias matrix. */
gf_status gf_confusion_init(gf_confusion *matrix, size_t classes,
                            uint64_t *storage, size_t storage_count);
gf_status gf_confusion_add(gf_confusion *matrix, size_t actual, size_t predicted);
gf_status gf_confusion_class(const gf_confusion *matrix, size_t class_index,
                             gf_class_metrics *metrics);
/* accuracy is the overall share of correct predictions; the macro fields
 * average one-vs-rest metrics over all configured classes. */
gf_status gf_confusion_summary(const gf_confusion *matrix, gf_class_summary *summary);

/* Streaming, unweighted regression metrics. Initialize to all-zero before use.
 * R2 is zero when actual values have zero variance, as in gopher-learn. */
typedef struct {
    uint64_t count;
    double mean_actual, m2_actual, sum_abs_error, sum_sq_error;
} gf_regression_metrics;
gf_status gf_regression_add(gf_regression_metrics *metrics, double actual, double predicted);
double gf_regression_mae(const gf_regression_metrics *metrics);
double gf_regression_rmse(const gf_regression_metrics *metrics);
double gf_regression_r2(const gf_regression_metrics *metrics);

typedef struct { double score; int positive; } gf_score_item;
typedef struct { double log_loss, brier, auc; } gf_score_metrics;
/* Row-major class scores, actual class indices, and one-vs-rest AUC for
 * class_index. Nonnegative scores are normalized per row; an all-zero row is
 * uniform, matching gopher-learn. Requires rows scratch items; arrays and
 * outputs must not overlap. Scores must be finite. AUC is 0 when either
 * class group is absent; all metrics are 0 for an empty dataset. */
gf_status gf_score_evaluate(const double *scores, size_t score_count,
                            const size_t *actual, size_t rows, size_t classes,
                            size_t class_index, gf_score_item *scratch, size_t scratch_count,
                            gf_score_metrics *metrics);

typedef struct {
    double low, high;
    size_t count;
    double predicted, observed;
} gf_reliability_bin;
/* Equal-width one-vs-rest reliability bins and expected calibration error.
 * Scores use the same normalization as gf_score_evaluate. out needs bins
 * entries; nonempty bins are compacted in order. All buffers must be distinct.
 * out may be modified on failure; written and error change only on success. */
gf_status gf_reliability_evaluate(const double *scores, size_t score_count,
                                   const size_t *actual, size_t rows, size_t classes,
                                   size_t class_index, size_t bins, gf_reliability_bin *out,
                                   size_t capacity, size_t *written, double *error);

/* Test-then-train accounting. The caller supplies the error ring and, for
 * classification, a class_count squared confusion matrix. Initialize with
 * class_count=0 for regression. State and storage must not overlap. Scores,
 * persistence and automatic model training are not part of this interface. */
typedef struct {
    double *errors;
    size_t window, length, next;
    double sum, sum_sq;
    gf_confusion classification;
    gf_regression_metrics regression;
} gf_prequential;
gf_status gf_prequential_init(gf_prequential *prequential, double *errors, size_t window,
                              size_t class_count, uint64_t *cells, size_t cell_count);
gf_status gf_prequential_add_class(gf_prequential *prequential, size_t actual,
                                   size_t predicted, double *error);
gf_status gf_prequential_add_regression(gf_prequential *prequential, double actual,
                                        double predicted, double *error);
double gf_prequential_accuracy(const gf_prequential *prequential);
double gf_prequential_mae(const gf_prequential *prequential);
double gf_prequential_rmse(const gf_prequential *prequential);

#ifdef __cplusplus
}
#endif
#endif
