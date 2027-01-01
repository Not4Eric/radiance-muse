// r4d_attn_gate_quant.h -- host-side reader of the gate, codes and scales operands of
// attn_paged_gate_quant / attn_paged_gate_had_quant and attn_paged_tree_gate_had_quant.
//
// Included after r4d_attn_decode_h256_gqa6.hip (struct R4DGateQuant) and r4d_attn_args.h.
// The gate is a [T, n_head, head_dim] column view or a flat [T, q_dim] row of the [q|gate]
// projection; its (token, head) rows are one pitch apart.
#ifndef R4D_ATTN_GATE_QUANT_H
#define R4D_ATTN_GATE_QUANT_H

#include "r4d.h"
#include "r4d_attn_args.h"

/* attn_paged_gate_quant's first extra operand; attn_paged_tree_gate_had_quant inserts the tree's
 * `spec_parent` at AP_OUT + 1 and moves the gate to AP_OUT + 2. */
enum { R4D_AP_GQ_G = AP_OUT + 1, R4D_AP_GQ_Q, R4D_AP_GQ_S };

static inline long long r4d_gq_row_pitch(const RadTensor* t, long long width) {
    if (!t || t->rank < 1) return -1;
    if (t->shape[t->rank - 1] != width) return r4d_contig(t) ? width : -1;
    if (t->stride[t->rank - 1] != 1) return -1;
    if (t->rank == 1) return width;
    for (int i = (int)t->rank - 2; i >= 1; --i)
        if (t->stride[i - 1] != t->shape[i] * t->stride[i]) return -1;
    return t->stride[t->rank - 2];
}

/* `rot`: attn_paged_gate_had_quant, whose codes are in the rotated domain.
 * `gate_opd`: operand index of the gate (R4D_AP_GQ_G, or AP_OUT + 2 for a tree verify). */
static inline int r4d_attn_gate_quant_args(const RadArgs* a, const R4DArgs& r, R4DGateQuant* gq,
                                           bool rot = false, int gate_opd = R4D_AP_GQ_G) {
    const RadTensor* g = r4d_opt(a, gate_opd);
    const RadTensor* q = r4d_opt(a, gate_opd + 1);
    const RadTensor* s = r4d_opt(a, gate_opd + 2);
    if (!g || !q || !s) return R4D_NO(RAD_E_INVAL);
    /* The codes' dtype picks the quantiser: E4M3, or int8 for an int8 out projection. */
    if (g->dtype != RAD_BF16 || (q->dtype != RAD_F8E4M3 && q->dtype != RAD_I8) ||
        s->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);
    if (rot && q->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
    const char* act = r4d_gets(a, "act");
    if (!act || std::strcmp(act, "sigmoid")) return R4D_NO(RAD_E_UNSUPPORTED);
    if (r4d_geti_or(a, "group", kGqGroup) != kGqGroup) return R4D_NO(RAD_E_SHAPE);
    const long long n = r.head_dim;
    if (n % kGqGroup) return R4D_NO(RAD_E_SHAPE);
    const long long nkb  = n / kGqGroup;
    const long long rows = (long long)r4d_q_total(r) * r.q_heads;
    if (r4d_numel(g) < rows * n || r4d_numel(q) < rows * n || r4d_numel(s) < rows * nkb)
        return R4D_NO(RAD_E_SHAPE);
    const long long gp = r4d_gq_row_pitch(g, n), qp = r4d_gq_row_pitch(q, n),
                    sp = r4d_gq_row_pitch(s, nkb);
    if (gp < 0 || qp < 0 || sp < 0) return R4D_NO(RAD_E_STRIDE);
    /* The vector merge reads a lane's gate in one 16-byte access and stores its codes in one
     * 8-byte access. */
    if ((r4d_addr(g) & 15) || (gp % 8) || (r4d_addr(q) & 7) || (qp % 8))
        return R4D_NO(RAD_E_STRIDE);
    gq->g    = (const uint16_t*)r4d_addr(g);
    gq->q    = (uint8_t*)r4d_addr(q);
    gq->s    = (float*)r4d_addr(s);
    gq->g_ld = (unsigned)gp;
    gq->q_ld = (unsigned)qp;
    gq->s_ld = (unsigned)sp;
    gq->i8   = q->dtype == RAD_I8 ? 1 : 0;
    gq->rot  = rot ? 1 : 0;
    return RAD_OK;
}

#endif /* R4D_ATTN_GATE_QUANT_H */
