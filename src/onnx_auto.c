/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/onnx.h"
#include "auto_internal.h"
#include <string.h>
gf_status gf_onnx_auto_write(const gf_auto_model *model, void *memory, size_t bytes, void *output, size_t capacity, size_t *written) {
    const gf_auto_member *m; arena block, *a = &block; size_t i, j, k; if (!model || !memory || !output || !written || !model->member_count) return GF_INVALID_ARGUMENT;
    m = model->members; k = model->classes ? model->classes : 1; if (model->member_count > 1 || model->calibrated || model->has_threshold || m->width != model->features) return GF_INVALID_FORMAT;
    if (m->learner > GF_AUTO_NETWORK) return GF_INVALID_FORMAT; /* no such operator for online forests */
    if (!m->native) for (i = 0; i < m->inputs; ++i) if (m->codes[i] || m->indicator[i]) return GF_INVALID_FORMAT;
    a->base = (unsigned char *)memory; a->low = 0; a->high = bytes/sizeof(unit)*sizeof(unit);
    if (m->learner == GF_AUTO_TREES) {
        gf_gbdt g = m->trees; gf_tree *trees; NEW(trees, g.tree_count); memcpy(trees, g.trees, g.tree_count*sizeof *trees); g.trees = trees;
        for (i = 0; i < g.tree_count; ++i) { gf_tree_node *v; NEW(v, trees[i].node_count); memcpy(v, trees[i].nodes, trees[i].node_count*sizeof *v); trees[i].nodes = v; for (j = 0; j < trees[i].node_count; ++j) if (v[j].feature != GF_TREE_LEAF) { if (v[j].categorical) return GF_INVALID_FORMAT; if (!m->native) v[j].threshold = v[j].threshold/m->factor[v[j].feature]+m->mean[v[j].feature]; } }
        return model->classes ? gf_onnx_gbdt_probabilities_write(&g, output, capacity, written) : gf_onnx_gbdt_write(&g, output, capacity, written);
    }
    { gf_dense_network net; gf_dense_layer *l, one, *last; double *w, *b; const double *from, *bias; size_t rows;
      if (m->learner == GF_AUTO_LINEAR) { memset(&one, 0, sizeof one); one.inputs = m->width; one.outputs = k; one.activation = model->classes ? GF_SOFTMAX : GF_LINEAR; net.layers = &one; net.count = 1; from = m->weights; bias = m->biases; }
      else { NEW(l, m->network.count); memcpy(l, m->network.layers, m->network.count*sizeof *l); net.layers = l; net.count = m->network.count; from = l->weights; bias = l->biases; }
      l = net.layers; rows = l->outputs; NEW(w, rows*l->inputs); NEW(b, rows);
      for (i = 0; i < rows; ++i) { b[i] = bias[i]; for (j = 0; j < l->inputs; ++j) { w[i*l->inputs+j] = from[i*l->inputs+j]*m->factor[j]; b[i] -= w[i*l->inputs+j]*m->mean[j]; } }
      l->weights = w; l->biases = b; last = &l[net.count-1];
      if (!model->classes && m->learner == GF_AUTO_NETWORK) { double *lw, *lb; if (last == l || last->activation != GF_LINEAR) return GF_INVALID_FORMAT; NEW(lw, last->inputs); NEW(lb, 1); for (j = 0; j < last->inputs; ++j) lw[j] = last->weights[j]*m->target_scale; *lb = *last->biases*m->target_scale+m->target_mean; last->weights = lw; last->biases = lb; }
      return gf_onnx_dense_write(&net, output, capacity, written); }
}
