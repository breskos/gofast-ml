/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_TEXT_H
#define GOFAST_TEXT_H
#include "gofast/evaluation.h"
#include "gofast/nn.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Results as text for people. Like snprintf, every function returns the
 * length of the whole text and writes what fits, with a NUL if capacity is not
 * 0; output may then be NULL. Invalid arguments give 0. Labels are UTF-8.
 * Hosted profile.
 *
 * Actual classes in rows, predicted ones in columns. */
size_t gf_confusion_text(const gf_confusion *matrix, const gf_label *labels, char *output, size_t capacity);
/* All metrics of a class; auc from gf_score_evaluate, or NaN to leave it out. */
size_t gf_class_text(const gf_confusion *matrix, size_t class_index, gf_label label, double auc, char *output, size_t capacity);
size_t gf_regression_text(const gf_regression_metrics *metrics, char *output, size_t capacity);
/* A line per layer with its size, activation and parameters, and the memory of
 * all. labels may be NULL, otherwise one per output. */
size_t gf_dense_text(const gf_dense_network *network, double dropout, const gf_label *labels, char *output, size_t capacity);
#ifdef __cplusplus
}
#endif
#endif
