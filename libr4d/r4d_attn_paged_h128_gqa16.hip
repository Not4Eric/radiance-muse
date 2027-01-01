// R4D attention at sixteen queries per KV head, head_dim 128: Nemotron-H's attention layers (32
// query heads over 2 KV heads) at one and two ranks. Geometry only; r4d_attn_paged_gqa8.hip is the
// body. The ratio changes two bounds, both stated in the row table:
//
//   decode verify width   256 / gqa = 16 (a workgroup of up to sixteen waves holds 256 (query, head) rows).
//   prefill block width   384 / gqa = 24 query positions.
//
// The verify width covers both LiLiCorr (7 drafted tokens -> 8 verify rows) and Muse Glimmer 1.5's
// DFlash2 drafter (15 drafted tokens -> 16 verify rows). At 64 rows (q_len <= 4) or 128 rows
// (q_len <= 8) wider verify steps fell through to the query-tiled prefill kernel (NWARPS=24,
// 33% idle waves at q_len=16, coarse prefill split law) while a plain decode runs this split-KV
// kernel. A wave holds one query's 16 heads in both launches.
//
// No head_dim 256 leg (R4D_ATTN_H256 0): nothing in scope is gqa 16 at 256. Page size 16.
#define R4D_ATTN_GQA  16
#define G8_MAX_DECODE_ROWS 256
#define R4D_ATTN_H128 1
#define R4D_ATTN_H128_SPLIT 1
#define R4D_ATTN_H256 0

#include "r4d_attn_paged_gqa8.hip"

// Glimmer tree verification. One wave owns all 16 query heads of a row for this
// KV head. Wider trees keep the whole sequence in one workgroup per KV split,
// so the LDS parent table and every qrow stay sequence-relative. A spare wave
// still stages V and participates in the barriers, but never emits a partial.
namespace {
template<int OPT, int NW, int SPARSE>
static int tree_h128_partial(const R4DArgs& r, RadStream s, int splits) {
    const dim3 grid(splits, r.kv_heads, r.num_seqs);
    // WIN=1 also covers window=0. All key loads, the split bounds and the
    // merge use the same page floor, including when a ragged slot is shorter.
    if (r.chain)
        return R4D_EMIT(s, (r4dchain_attn_decode<NW, 16, 128, 16, 16, 0, OPT, 1, SPARSE>),
                        grid, dim3(NW * 32), 0, r, splits);
    return R4D_EMIT(s, (r4d_attn_decode_kernel<NW, 16, 128, 16, 16, 0, OPT, 1, SPARSE>),
                    grid, dim3(NW * 32), 0, r, splits);
}

template<int OPT>
static int tree_h128_launch(const R4DArgs& r, RadStream s, const R4DGateQuant* gq = nullptr) {
    static_assert(G8_D_TILE == 16 && G8_BLOCK_SIZE == 16 && G8_GQA == 16 &&
                  (OPT & O_PF16), "tree decode and merge must agree on their layout");
    constexpr int ROT = (OPT & O_I4R) ? 1 : 0;
    constexpr int SPARSE = (OPT & O_I4R) ? 1 : 0;
    // The GQA16 scratch declaration bounds the full-context split law. Only
    // reduce that count for a sliding layer. A pinned split overrides both.
    int splits = r4d_decode_splits(&r, G8_D_TILE);
    if (r.window > 0) splits = std::min(splits, r4d_decode_splits_win(&r, G8_D_TILE));
    const int rc = r.q_len == 1 ? tree_h128_partial<OPT, 1, SPARSE>(r, s, splits)
                 : r.q_len == 2 ? tree_h128_partial<OPT, 2, SPARSE>(r, s, splits)
                 : r.q_len <= 4 ? tree_h128_partial<OPT, 4, SPARSE>(r, s, splits)
                 : r.q_len <= 8 ? tree_h128_partial<OPT, 8, SPARSE>(r, s, splits)
                 : r.q_len <= 12 ? tree_h128_partial<OPT, 12, SPARSE>(r, s, splits)
                                 : tree_h128_partial<OPT, 16, SPARSE>(r, s, splits);
    if (rc != RAD_OK) return rc;
    const int jobs = r4d_q_total(r) * r.q_heads;
    if (splits <= 64 && jobs >= G8_D_VECMIN) {
        const dim3 grid((jobs + G8_D_JPB - 1) / G8_D_JPB);
        if (gq) {
            if (r.chain)
                return R4D_EMIT(s, (r4dchain_attn_splitkv_combine_vec_gq<128, 4, 1, G8_D_JPB, 1, 3,
                                                                      ROT>),
                                grid, dim3(32 * G8_D_JPB), 0, r, splits, G8_D_TILE, *gq);
            return R4D_EMIT(s, (r4d_attn_splitkv_combine_vec_gq_kernel<128, 4, 1, G8_D_JPB, 1, 3,
                                                                      ROT>),
                            grid, dim3(32 * G8_D_JPB), 0, r, splits, G8_D_TILE, *gq);
        }
        if (r.chain)
            return R4D_EMIT(s, (r4dchain_attn_splitkv_combine_vec<128, 4, 1, G8_D_JPB, 1, ROT>),
                            grid, dim3(32 * G8_D_JPB), 0, r, splits, G8_D_TILE);
        return R4D_EMIT(s, (r4d_attn_splitkv_combine_vec_kernel<128, 4, 1, G8_D_JPB, 1, 0, ROT>),
                        grid, dim3(32 * G8_D_JPB), 0, r, splits, G8_D_TILE);
    }
    if (gq) {
        if (r.chain)
            return R4D_EMIT(s, (r4dchain_attn_splitkv_combine_gq<128, 4, 1, 1, 3, ROT>),
                            dim3(jobs), dim3(128), splits * sizeof(float), r, splits, G8_D_TILE,
                            *gq);
        return R4D_EMIT(s, (r4d_attn_splitkv_combine_gq_kernel<128, 4, 1, 1, 3, ROT>),
                        dim3(jobs), dim3(128), splits * sizeof(float), r, splits, G8_D_TILE, *gq);
    }
    if (r.chain)
        return R4D_EMIT(s, (r4dchain_attn_splitkv_combine<128, 4, 1, 1, ROT>),
                        dim3(jobs), dim3(128), splits * sizeof(float), r, splits, G8_D_TILE);
    return R4D_EMIT(s, (r4d_attn_splitkv_combine_kernel<128, 4, 1, 1, 0, ROT>),
                    dim3(jobs), dim3(128), splits * sizeof(float), r, splits, G8_D_TILE);
}

static int tree_h128_geometry(const RadArgs* a) {
    if (!a) return R4D_NO(RAD_E_INVAL);
    if (r4d_geti_or(a, "causal", 1) != 1) return R4D_NO(RAD_E_UNSUPPORTED);
    const auto w = r4d_geti_or(a, "window", 0);
    const auto n = r4d_geti_or(a, "q_len", 16);
    const auto ctx = r4d_geti_or(a, "max_ctx", 0);
    const auto splits = r4d_geti_or(a, "splits", 0);
    if (w < 0 || w > (1ll << 30) || n < 1 || n > 16 ||
        r4d_geti_or(a, "head_dim", 128) != 128 || r4d_geti_or(a, "gqa", 16) != 16 ||
        r4d_geti_or(a, "block_size", 16) != 16 || ctx < 0 || ctx > (1ll << 30) ||
        splits < 0 || splits > 256)
        return R4D_NO(RAD_E_SHAPE);
    return RAD_OK;
}
}  // namespace

template<int OPT, int ROWB>
static int64_t tree_h128_scratch_t(const RadArgs* a) {
    const int rc = tree_h128_geometry(a);
    if (rc != RAD_OK) return rc;
    const auto heads = r4d_geti_or(a, "n_head", 0), slots = r4d_geti_or(a, "max_seqs", 0);
    if (heads > 0 && slots > 0) {
        // Parameter-only sizing needs the actual band and ratio. The generic
        // helper defaults missing values to one, which may under-size a tree.
        const auto band = r4d_geti_or(a, "q_len", 0);
        if (band < 1 || r4d_geti_or(a, "gqa", 0) != 16 || heads % 16 ||
            heads / 16 > 65535 || slots > 65535 || band * heads * slots >= (1ll << 31))
            return R4D_NO(RAD_E_SHAPE);
    }
    return g8_decode_scratch(a, 128, ROWB);
}

template<int OPT, int ROWB>
static int tree_h128_prepare(const RadArgs* a, uint32_t dtype, R4DArgs* rp) {
    int rc = tree_h128_geometry(a);
    if (rc != RAD_OK) return rc;
    const RadTensor *q = r4d_opt(a, AP_Q), *kv = r4d_opt(a, AP_KV), *bt = r4d_opt(a, AP_BT);
    const RadTensor *su = r4d_opt(a, AP_SEQ), *cu = r4d_opt(a, AP_CU), *out = r4d_opt(a, AP_OUT);
    const RadTensor* tp = r4d_opt(a, 8);
    if (!q || !kv || !bt || !su || !out || !tp) return R4D_NO(RAD_E_INVAL);
    if (q->dtype != RAD_BF16 || out->dtype != RAD_BF16 || kv->dtype != dtype ||
        bt->dtype != RAD_I32 || su->dtype != RAD_I32 || tp->dtype != RAD_I32 ||
        (cu && cu->dtype != RAD_I32)) return R4D_NO(RAD_E_DTYPE);
    if (kv->rank != 4 || kv->shape[0] < 1 || kv->shape[2] != 16 ||
        kv->shape[1] < 1 || kv->shape[1] > 65535 ||
        bt->rank != 2 || bt->shape[0] < 1 || bt->shape[0] > 65535 ||
        bt->shape[1] < 1 || bt->shape[1] > (1ll << 26) || su->rank != 1 ||
        tp->rank != 1 || tp->shape[0] < q->shape[0]) return R4D_NO(RAD_E_SHAPE);
    const int64_t heads = 16 * kv->shape[1];
    const auto dense = [heads](const RadTensor* t) {
        return (t->rank == 2 && t->shape[1] == heads * 128) ||
               (t->rank == 3 && t->shape[1] == heads && t->shape[2] == 128);
    };
    if (!dense(q) || !dense(out) || q->shape[0] < 1 || q->shape[0] > 16 * bt->shape[0] ||
        q->shape[0] * heads >= (1ll << 31)) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(tp) || (kv->shape[0] > 1 && kv->stride[0] < 16 * ROWB) ||
        (kv->shape[1] > 1 && kv->stride[1] < 16 * ROWB)) return R4D_NO(RAD_E_STRIDE);
    if (!r4d_aligned(tp->data, 4) || !r4d_aligned(bt->data, 4) || !r4d_aligned(su->data, 4) ||
        (cu && !r4d_aligned(cu->data, 4)) || !r4d_aligned(a->scratch, 16) ||
        ((kv->stride[0] | kv->stride[1]) & 3)) return R4D_NO(RAD_E_ALIGN);

    R4DArgs& r = *rp;
    rc = g8_decode_common(a, &r, 128, ROWB);
    if (rc != RAD_OK) return rc;
    const int band = (int)r4d_geti_or(a, "q_len", 16);
    if (r.q_len < 1 || r.q_len > band || r.total_q > r.num_seqs * r.q_len)
        return R4D_NO(RAD_E_SHAPE);
    // Each cache carries both scales in each key. Ignore optional tensor descales
    // just as libref does. The parents follow dense query order even with cu.
    r.k_descale = r.v_descale = nullptr;
    r.spec_parent = (const int*)tp->data;
    if constexpr ((OPT & O_I4R) != 0) r.i4r_rot = rad_kv_i4r_rot_mask();
    return RAD_OK;
}

template<int OPT, int ROWB>
static int tree_h128_entry(const RadArgs* a, RadStream s, uint32_t dtype) {
    R4DArgs r;
    const int rc = tree_h128_prepare<OPT, ROWB>(a, dtype, &r);
    if (rc != RAD_OK) return rc;
#if G8_QUEST
    if constexpr ((OPT & O_I4R) != 0)
        r4d_quest::r4d_glimmer_quest_prepare(&r, s, (OPT & O_R6) ? 6 : 4);
#endif
    return tree_h128_launch<OPT>(r, s);
}

template<int OPT, int ROWB>
static int tree_h128_ghq_entry(const RadArgs* a, RadStream s, uint32_t dtype) {
    R4DArgs r;
    const int rc = tree_h128_prepare<OPT, ROWB>(a, dtype, &r);
    if (rc != RAD_OK) return rc;
    R4DGateQuant gq{};
    const int gc = r4d_attn_gate_quant_args(a, r, &gq, true, AP_OUT + 2);
    if (gc != RAD_OK) return gc;
#if G8_QUEST
    if constexpr ((OPT & O_I4R) != 0)
        r4d_quest::r4d_glimmer_quest_prepare(&r, s, (OPT & O_R6) ? 6 : 4);
#endif
    return tree_h128_launch<OPT>(r, s, &gq);
}

constexpr int kTreeH128I8  = G8_D_OPT | O_KVI8  | O_TREE;
constexpr int kTreeH128I4r = G8_D_OPT | O_KVI4R | O_TREE;
constexpr int kTreeH128I6r = G8_D_OPT | O_KVI6R | O_TREE;

extern "C" int64_t r4d_rad_attn_tree_decode_h128_gqa16_i8_scratch(const RadArgs* a) {
    return tree_h128_scratch_t<kTreeH128I8, 260>(a);
}
extern "C" int r4d_rad_attn_tree_decode_h128_gqa16_i8(const RadArgs* a, RadStream s) {
    return tree_h128_entry<kTreeH128I8, 260>(a, s, RAD_I8);
}
extern "C" int64_t r4d_rad_attn_tree_decode_h128_gqa16_i4r_scratch(const RadArgs* a) {
    return tree_h128_scratch_t<kTreeH128I4r, 132>(a);
}
extern "C" int r4d_rad_attn_tree_decode_h128_gqa16_i4r(const RadArgs* a, RadStream s) {
    return tree_h128_entry<kTreeH128I4r, 132>(a, s, RAD_I4R);
}
extern "C" int64_t r4d_rad_attn_tree_decode_h128_gqa16_i6r_scratch(const RadArgs* a) {
    return tree_h128_scratch_t<kTreeH128I6r, 196>(a);
}
extern "C" int r4d_rad_attn_tree_decode_h128_gqa16_i6r(const RadArgs* a, RadStream s) {
    return tree_h128_entry<kTreeH128I6r, 196>(a, s, RAD_I6R);
}
/* The tree verify with gate_had_quant_i8g's epilogue in the merge (attn_paged_tree_gate_had_quant):
 * the merge un-rotates each row where the cache is rotated, then gates, runs the width-128
 * Hadamard and quantises. Same scratch as the plain tree rows. */
extern "C" int r4d_rad_attn_tree_decode_ghq_h128_gqa16_i8(const RadArgs* a, RadStream s) {
    return tree_h128_ghq_entry<kTreeH128I8, 260>(a, s, RAD_I8);
}
extern "C" int r4d_rad_attn_tree_decode_ghq_h128_gqa16_i4r(const RadArgs* a, RadStream s) {
    return tree_h128_ghq_entry<kTreeH128I4r, 132>(a, s, RAD_I4R);
}
extern "C" int r4d_rad_attn_tree_decode_ghq_h128_gqa16_i6r(const RadArgs* a, RadStream s) {
    return tree_h128_ghq_entry<kTreeH128I6r, 196>(a, s, RAD_I6R);
}
