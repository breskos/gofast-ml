/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_GOFAST_H
#define GOFAST_GOFAST_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    GF_OK = 0, GF_INVALID_ARGUMENT, GF_INVALID_FORMAT,
    GF_DIMENSION_MISMATCH, GF_BUFFER_TOO_SMALL, GF_NO_LABELS, GF_OVERFLOW, GF_END, GF_CANCELLED
} gf_status;

/* A validated, borrowed GLN1 byte sequence. Keep the bytes immutable and alive. */
typedef struct {
    const uint8_t *data;
    size_t size, inputs, outputs, scratch_floats;
    uint32_t layers, labels;
} gf_network32;

/* GLN1 is the float32 network format of gopher-learn. No memory is allocated. */
gf_status gf_network32_open(gf_network32 *network, const void *data, size_t size);

/* scratch must hold network->scratch_floats floats and must not overlap input,
 * output, or model bytes. Input and output must not overlap. The model may be
 * shared across threads when each call has its own output and scratch. */
gf_status gf_network32_predict(const gf_network32 *network,
    const float *input, size_t input_count, float *output, size_t output_count,
    float *scratch, size_t scratch_count);

/* Label is a borrowed UTF-8 byte span, not a NUL-terminated string. */
gf_status gf_network32_label(const gf_network32 *network, size_t index,
    const char **label, size_t *length);
gf_status gf_network32_classify(const gf_network32 *network,
    const float *input, size_t input_count, size_t *index,
    float *scratch, size_t scratch_count);
const char *gf_status_string(gf_status status);

#ifdef __cplusplus
}
#endif
#endif
