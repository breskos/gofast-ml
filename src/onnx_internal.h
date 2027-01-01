/* SPDX-License-Identifier: Apache-2.0 */
/* Writes ONNX graphs, which are protocol buffers, in one pass. */
#ifndef GOFAST_ONNX_INTERNAL_H
#define GOFAST_ONNX_INTERNAL_H
#include "gofast/onnx.h"
/* Without data only the length is counted. After an error the calls do nothing
 * more; when the buffer is full they go on counting. */
typedef struct {
    unsigned char *data; size_t capacity, length, begun[8], depth, count; int full;
    gf_status status;
} gf_onnx_writer;
typedef struct { char text[40]; } gf_onnx_name;
typedef struct { const char *name; int value; } gf_onnx_attribute; /* an integer */
/* The columns of a learner: x becomes (x - mean) * factor. NULL leaves them. */
typedef struct { const double *mean, *factor; } gf_onnx_scaling;
typedef enum { GF_ONNX_STANDARD, GF_ONNX_ML3, GF_ONNX_ML5 } gf_onnx_operators;
void gf_onnx_begin(gf_onnx_writer *w, void *output, size_t capacity, const char *graph, gf_onnx_operators operators, size_t inputs);
/* Closes the graph, adds the names and returns the status; written is the
 * length, also for GF_BUFFER_TOO_SMALL. kind is the kind of the model. */
gf_status gf_onnx_end(gf_onnx_writer *w, const char *kind, size_t inputs, size_t classes, const gf_onnx_names *names, const gf_onnx_attribute *notes, const char *scores, size_t *written);
/* A constant of 32-bit numbers: dimensions of 0 are left out, and begin is
 * followed by one call of number per element and end. */
gf_onnx_name gf_onnx_constant_begin(gf_onnx_writer *w, const char *name, int numbered, size_t rows, size_t columns);
void gf_onnx_number(gf_onnx_writer *w, double value);
void gf_onnx_constant_end(gf_onnx_writer *w, const char *name);
gf_onnx_name gf_onnx_constant(gf_onnx_writer *w, const char *name, int numbered, const double *values, size_t rows, size_t columns);
/* One operator; output may be NULL for a new name, b and c for no input. */
gf_onnx_name gf_onnx_node(gf_onnx_writer *w, const char *operation, const char *output, const char *a, const char *b, const char *c, const gf_onnx_attribute *attributes, size_t count);
/* An output of the graph: element 1 is float, 7 is int64; width 0 for one
 * number per row. */
void gf_onnx_output(gf_onnx_writer *w, const char *name, int element, size_t width);
/* Learners; they return the name of their result. */
gf_onnx_name gf_onnx_layers(gf_onnx_writer *w, const gf_dense_network *network, const gf_onnx_scaling *inputs, double target_mean, double target_scale);
gf_onnx_operators gf_onnx_tree_operators(const gf_gbdt *model);
gf_status gf_onnx_check_trees(const gf_gbdt *model);
gf_onnx_name gf_onnx_trees(gf_onnx_writer *w, const gf_gbdt *model, const gf_onnx_scaling *inputs, const char *output);
gf_onnx_name gf_onnx_tree_probabilities(gf_onnx_writer *w, const gf_gbdt *model, const gf_onnx_scaling *inputs);
/* The outputs "probabilities" and "label", the most probable class of decide. */
void gf_onnx_classes(gf_onnx_writer *w, const char *probabilities, const char *decide, size_t classes);
#endif
