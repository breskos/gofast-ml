/* SPDX-License-Identifier: Apache-2.0
 * GLN1 interoperability follows gopher-learn by Alexander Bresk, Apache-2.0. */
#include "gofast/gofast.h"
#include <float.h>
#include <math.h>
#include <string.h>

#define GF_MAX_VALUES ((size_t)1 << 28)
#define GF_MAX_LAYERS 1024u
#define GF_MAX_LABEL_LENGTH 65536u
typedef char gf_requires_32bit_float[(sizeof(float) == 4) ? 1 : -1];
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128
#error "gofast requires IEEE 754 binary32-compatible float"
#endif

typedef struct { const uint8_t *p; size_t left; } reader;

static int take(reader *r, size_t n, const uint8_t **out) {
    if (n > r->left) return 0;
    *out = r->p; r->p += n; r->left -= n; return 1;
}
static uint32_t u32(const uint8_t *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 |
           (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}
static float f32(const uint8_t *p) {
    uint32_t bits = u32(p); float value;
    memcpy(&value, &bits, sizeof value); return value;
}
typedef struct { uint32_t in, out, act, flags; const uint8_t *values; } layer;

static int read_layer(reader *r, layer *l, size_t *total) {
    const uint8_t *p; size_t n;
    if (!take(r, 16, &p)) return 0;
    l->in = u32(p); l->out = u32(p+4); l->act = u32(p+8); l->flags = u32(p+12);
    if (!l->in || !l->out || l->in > GF_MAX_VALUES / l->out ||
        l->act > 4 || l->flags > 1) return 0;
    n = (size_t)l->in * l->out + l->out;
    if (l->flags) n += (size_t)2 * l->out;
    if (n > GF_MAX_VALUES || *total > GF_MAX_VALUES - n) return 0;
    *total += n;
    return take(r, n * 4, &l->values);
}

gf_status gf_network32_open(gf_network32 *net, const void *data, size_t size) {
    reader r; const uint8_t *p; gf_network32 n; layer l;
    size_t total = 0, max = 0, previous = 0; uint32_t i;
    if (!net || !data) return GF_INVALID_ARGUMENT;
    memset(&n, 0, sizeof n); r.p = (const uint8_t *)data; r.left = size;
    if (!take(&r, 12, &p) || memcmp(p, "GLN1", 4)) return GF_INVALID_FORMAT;
    n.layers = u32(p+4); n.labels = u32(p+8);
    if (!n.layers || n.layers > GF_MAX_LAYERS || n.labels > GF_MAX_VALUES) return GF_INVALID_FORMAT;
    for (i = 0; i < n.layers; ++i) {
        if (!read_layer(&r, &l, &total) || (i && l.in != previous) ||
            (l.act == 4 && i + 1 != n.layers)) return GF_INVALID_FORMAT;
        if (!i) n.inputs = l.in;
        previous = l.out; if (l.out > max) max = l.out;
    }
    n.outputs = previous;
    if (n.labels && n.labels != n.outputs) return GF_INVALID_FORMAT;
    for (i = 0; i < n.labels; ++i) {
        uint32_t len;
        if (!take(&r, 4, &p)) return GF_INVALID_FORMAT;
        len = u32(p);
        if (len > GF_MAX_LABEL_LENGTH || !take(&r, len, &p)) return GF_INVALID_FORMAT;
    }
    if (r.left || max > SIZE_MAX / 2) return GF_INVALID_FORMAT;
    n.data = (const uint8_t *)data; n.size = size; n.scratch_floats = 2 * max;
    *net = n; return GF_OK;
}

static void forward(const layer *l, const float *in, float *out) {
    size_t i, j; const uint8_t *weights = l->values;
    const uint8_t *bias = weights + (size_t)l->in * l->out * 4;
    for (i = 0; i < l->out; ++i) {
        float s[8] = {0};
        for (j = 0; j + 8 <= l->in; j += 8) {
            size_t k; for (k = 0; k < 8; ++k)
                s[k] += f32(weights + 4*(i*l->in+j+k)) * in[j+k];
        }
        for (; j < l->in; ++j) s[0] += f32(weights + 4*(i*l->in+j))*in[j];
        out[i] = f32(bias + 4*i) + (((s[0]+s[1])+(s[2]+s[3]))+((s[4]+s[5])+(s[6]+s[7])));
    }
    if (l->flags) {
        double mean = 0, var = 0, inv; const uint8_t *gain = bias + 4*l->out;
        const uint8_t *shift = gain + 4*l->out;
        for (i = 0; i < l->out; ++i) mean += out[i];
        mean /= l->out;
        for (i = 0; i < l->out; ++i) { double d = out[i]-mean; var += d*d; }
        inv = 1.0 / sqrt(var/l->out + 1e-5);
        for (i = 0; i < l->out; ++i) out[i] = f32(gain+4*i)*(float)((out[i]-mean)*inv)+f32(shift+4*i);
    }
    if (l->act == 4) {
        float max = out[0]; double sum = 0;
        for (i = 1; i < l->out; ++i) if (out[i] > max) max = out[i];
        for (i = 0; i < l->out; ++i) { double e = exp((double)(out[i]-max)); out[i] = (float)e; sum += e; }
        for (i = 0; i < l->out; ++i) out[i] = (float)(out[i]/sum);
    } else for (i = 0; i < l->out; ++i) {
        if (l->act == 0) out[i] = (float)(1.0/(1.0+exp(-(double)out[i])));
        else if (l->act == 1) out[i] = (float)tanh((double)out[i]);
        else if (l->act == 2 && out[i] < 0) out[i] = 0;
    }
}

gf_status gf_network32_predict(const gf_network32 *n, const float *input, size_t ni,
    float *output, size_t no, float *scratch, size_t ns) {
    reader r; layer l; size_t total = 0, i, stride; const float *in = input;
    if (!n || !n->data || !input || !output || !scratch) return GF_INVALID_ARGUMENT;
    if (ni != n->inputs || no != n->outputs) return GF_DIMENSION_MISMATCH;
    if (ns < n->scratch_floats) return GF_BUFFER_TOO_SMALL;
    r.p = n->data + 12; r.left = n->size - 12; stride = n->scratch_floats / 2;
    for (i = 0; i < n->layers; ++i) {
        float *out = scratch + (i % 2)*stride;
        if (!read_layer(&r, &l, &total)) return GF_INVALID_FORMAT;
        forward(&l, in, out); in = out;
    }
    memcpy(output, in, n->outputs * sizeof(float)); return GF_OK;
}

gf_status gf_network32_label(const gf_network32 *n, size_t index, const char **label, size_t *length) {
    reader r; layer l; const uint8_t *p; size_t total = 0, i;
    if (!n || !n->data || !label || !length) return GF_INVALID_ARGUMENT;
    if (!n->labels) return GF_NO_LABELS;
    if (index >= n->labels) return GF_DIMENSION_MISMATCH;
    r.p = n->data + 12; r.left = n->size - 12;
    for (i = 0; i < n->layers; ++i) if (!read_layer(&r, &l, &total)) return GF_INVALID_FORMAT;
    for (i = 0; i <= index; ++i) {
        uint32_t len;
        if (!take(&r, 4, &p)) return GF_INVALID_FORMAT;
        len = u32(p); if (!take(&r, len, &p)) return GF_INVALID_FORMAT;
        if (i == index) { *label = (const char *)p; *length = len; }
    }
    return GF_OK;
}

gf_status gf_network32_classify(const gf_network32 *n, const float *input, size_t ni,
    size_t *index, float *scratch, size_t ns) {
    gf_status status; size_t i, best = 0, stride; float *result;
    if (!n || !n->data || !input || !index || !scratch) return GF_INVALID_ARGUMENT;
    if (!n->labels) return GF_NO_LABELS;
    if (ni != n->inputs) return GF_DIMENSION_MISMATCH;
    if (ns < n->scratch_floats) return GF_BUFFER_TOO_SMALL;
    /* The unused half is an output buffer only after the forward pass. */
    stride = n->scratch_floats / 2;
    result = scratch + ((n->layers - 1) % 2)*stride;
    {
        reader r = {n->data + 12, n->size - 12}; layer l; size_t total = 0;
        const float *in = input;
        for (i = 0; i < n->layers; ++i) {
            float *out = scratch + (i % 2)*stride;
            if (!read_layer(&r, &l, &total)) return GF_INVALID_FORMAT;
            forward(&l, in, out); in = out;
        }
    }
    status = GF_OK;
    for (i = 1; i < n->outputs; ++i) if (result[i] > result[best]) best = i;
    *index = best; return status;
}

const char *gf_status_string(gf_status s) {
    static const char *const strings[] = {"ok", "invalid argument", "invalid format", "dimension mismatch", "buffer too small", "no labels", "overflow", "end of input", "cancelled"};
    return (unsigned)s < sizeof strings / sizeof strings[0] ? strings[s] : "unknown status";
}
