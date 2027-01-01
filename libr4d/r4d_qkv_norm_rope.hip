// r4d_qkv_norm_rope.hip -- Muse Glimmer's QKV prologue (per-head q/k norms, the weightless value
// norm, NeoX rotary of q and k) with the rotated-int4/int6 paged cache store folded in, for the
// full-attention layers' long context (kv-cache-dtype i4r / i6r).
//
// Backend-only: the rotated caches' codec (r4d_kv_i4r.h) is device code built on gfx12 wave
// operations, so the hardware-neutral qkv_norm_rope_kv_store rows (bf16, fp8 and int8 caches)
// remain in libgeneric. Byte-identical to qkv_norm_rope + kv_store_i4r / kv_store_i6r: the
// prologue's arithmetic and the bf16 values it stores are copied from libgeneric/gen_qkv_norm_rope
// and the cache bytes come from the same r4d_i4r::store_head the standalone store calls.
//
// One workgroup per (token, head), head_dim threads (128 or 256). Q and K heads normalise and
// rotate in place; a K head stages its rotated bf16 K (and, under v_from_k, its value-normed bf16
// V) in LDS and two waves call store_head; a separate V head (without v_from_k) stages its bf16 V
// and one wave stores it. LDS holds HD bf16 values so the bytes stored are exactly the bytes the
// prologue writes to the q/k/v tensors.
#include "r4d.h"
#include "r4d_args.h"
#include "r4d_emit.h"
#include "r4d_common.h"
#include "r4d_chain.h"
#include "r4d_kv_i4r.h"
#include "rad_kv_i4r.h"
#include "rad_yarn.h"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

/* The cache operands and geometry; passed by value like r4d_qk_norm_rope_gate's QkKvStore. */
struct QkvKvStore {
    const int32_t* slot;
    uint8_t*       cache;
    int            n_slot;
    int            block_size;
    int            n_blocks;
    int            kv_heads;
    float          nrm;       /* 1 / sqrtf(head_dim), as rad_kv_i4r_norm */
    int            rot;       /* rad_kv_i4r_rot_mask(): bit 0 K, bit 1 V */
};

/* The prologue's sum of squares, over HD threads: its waves' partials summed in ascending wave
 * order as libgeneric's head_ss does (matching r4d_wave_sum, bit-identical to the generic
 * gen_wave_sum32). */
template <int HD>
__device__ __forceinline__ float head_ss(const uint16_t* __restrict__ x, float* lds) {
    const int t = threadIdx.x;
    float ss = 0.0f;
    if (t < HD) {
        for (int i = t; i < HD; i += HD) {
            const float v = bf16_to_f32(x[i]);
            ss += v * v;
        }
    }
    ss = r4d_wave_sum(ss);
    const int lane = t & 31, wave = t >> 5;
    if (lane == 0) lds[wave] = ss;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < HD / 32; ++w) s += lds[w];
    return s;
}

/* NeoX rotary of one HD-wide row, as libgeneric's rotate: the first rot/2 channels exchange with
 * their partners `half` away; channels past `rot` are copied. `st` receives the stored bf16
 * values when the row is K. */
template <int HD>
__device__ __forceinline__ void rotate(const uint16_t* __restrict__ nb, uint16_t* __restrict__ out,
                                       float p0, uint32_t rot, uint32_t nfreq, int den, float theta,
                                       RadYarn yarn, uint16_t* __restrict__ st) {
    const uint32_t half = rot / 2, t = threadIdx.x;
    if (t < half) {
        float inv = 1.0f / powf(theta, (float)(2 * t) / (float)den);
        if (t >= nfreq) inv = 0.0f;
        else inv = yarn.frequency(inv, (int)t);
        const float ang = p0 * inv;
        float c, s;
        sincosf(ang, &s, &c);
        if (yarn.factor != 0.0f) { c *= yarn.magnitude; s *= yarn.magnitude; }
        const float x0 = bf16_to_f32(nb[t]), x1 = bf16_to_f32(nb[t + half]);
        const uint16_t y0 = f32_to_bf16(x0 * c - x1 * s), y1 = f32_to_bf16(x0 * s + x1 * c);
        out[t]        = y0;
        out[t + half] = y1;
        if (st) { st[t] = y0; st[t + half] = y1; }
    }
    for (uint32_t i = rot + t; i < HD; i += HD) {
        out[i] = nb[i];
        if (st) st[i] = nb[i];
    }
}

template <int HD, int BITS>
__device__ __forceinline__ void qkv_body(
    uint16_t* __restrict__ q, uint16_t* __restrict__ k, uint16_t* __restrict__ v,
    const int32_t* __restrict__ pos, const void* __restrict__ qw, const void* __restrict__ kw,
    int nq, int nkv, int q_ld, int k_ld, int v_ld, float eps, float wadd, float q_mult,
    int rot, int nfreq, int den, float theta, float rscale, RadYarn yarn, int n_pos, int m_rows,
    int wf32, int vk, int vn, QkvKvStore kv) {
    constexpr int VPL = HD / 32;
    __shared__ float l1[HD / 32], l2[HD / 32];
    __shared__ uint16_t nb[HD];
    __shared__ uint16_t sb[HD];   /* the prologue's stored bf16 K (or V in a V block) */
    __shared__ uint16_t vb[HD];   /* the v_from_k value norm's bf16 V */

    const int heads = nq + nkv + (vk ? 0 : nkv);
    const int m = (int)blockIdx.x / heads, hh = (int)blockIdx.x % heads;
    if (m >= m_rows) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;

    const float div = rscale != 0.0f ? rscale : 1.0f;
    const float p0 = (pos && m < n_pos) ? (float)pos[m] / div : 0.0f;
    constexpr size_t ROWB = (size_t)HD * BITS / 4 + 4;
    size_t base = 0;
    bool put = false;
    if (m < kv.n_slot) {
        const int32_t sl = kv.slot[m];
        if (sl >= 0 && (uint32_t)sl / (uint32_t)kv.block_size < (uint32_t)kv.n_blocks) {
            put = true;
            base = ((size_t)((uint32_t)sl / (uint32_t)kv.block_size) * (size_t)kv.kv_heads * (size_t)kv.block_size +
                    (size_t)((uint32_t)sl % (uint32_t)kv.block_size)) * ROWB;
        }
    }
    const size_t head_step = (size_t)kv.block_size * ROWB;

    if (hh >= nq + nkv) {
        // A V head block: normalize V if asked, stage the bf16 values, store V's half.
        const int h = hh - nq - nkv;
        uint16_t* __restrict__ x = v + (size_t)m * v_ld + (size_t)h * HD;
        if (vn) {
            const float s = rsqrtf(head_ss<HD>(x, l1) / (float)HD + eps);
            __syncthreads();
            for (int i = t; i < HD; i += HD) {
                const uint16_t y = f32_to_bf16(bf16_to_f32(x[i]) * s);
                x[i] = y;
                sb[i] = y;
            }
        } else {
            for (int i = t; i < HD; i += HD) sb[i] = x[i];
        }
        if (put) {
            __syncthreads();
            if (warp == 0) {
                float xv[VPL];
#pragma unroll
                for (int j = 0; j < VPL; ++j) xv[j] = bf16_to_f32(sb[lane * VPL + j]);
                const size_t r0 = base + (size_t)h * head_step;
                r4d_i4r::store_head<HD, BITS>(xv, lane, 1, kv.nrm, (kv.rot >> 1) & 1,
                                              kv.cache + r0, nullptr);
            }
        }
        return;
    }

    const bool isq = hh < nq;
    const int h = isq ? hh : hh - nq;
    uint16_t* __restrict__ x = isq ? q + (size_t)m * q_ld + (size_t)h * HD
                                   : k + (size_t)m * k_ld + (size_t)h * HD;
    const void* __restrict__ w = isq ? qw : kw;

    if (vk && !isq) {
        // v_from_k: the V row is the weightless norm of the raw K projection.
        uint16_t* __restrict__ vo = v + (size_t)m * v_ld + (size_t)h * HD;
        const float sv = rsqrtf(head_ss<HD>(x, l2) / (float)HD + eps);
        for (int i = t; i < HD; i += HD) {
            const uint16_t y = f32_to_bf16(bf16_to_f32(x[i]) * sv);
            vo[i] = y;
            vb[i] = y;
        }
    }
    const float s = rsqrtf(head_ss<HD>(x, l1) / (float)HD + eps);
    const float mult = isq ? q_mult : 1.0f;
    for (int i = t; i < HD; i += HD) {
        const float g = w ? ((wf32 ? ((const float*)w)[i] : bf16_to_f32(((const uint16_t*)w)[i])) +
                             wadd) : 1.0f;
        nb[i] = f32_to_bf16(bf16_to_f32(x[i]) * s * g * mult);
    }
    __syncthreads();
    uint16_t* const st = (!isq) ? sb : nullptr;
    if (rot > 0 && pos && m < n_pos)
        rotate<HD>(nb, x, p0, (uint32_t)rot, (uint32_t)nfreq, den, theta, yarn, st);
    else
        for (int i = t; i < HD; i += HD) { x[i] = nb[i]; if (st) st[i] = nb[i]; }

    if (!isq && put) {
        __syncthreads();
        const size_t r0 = base + (size_t)h * head_step;
        if (warp == 0) {
            float xv[VPL];
#pragma unroll
            for (int j = 0; j < VPL; ++j) xv[j] = bf16_to_f32(sb[lane * VPL + j]);
            r4d_i4r::store_head<HD, BITS>(xv, lane, 0, kv.nrm, kv.rot & 1, kv.cache + r0, nullptr);
        }
        if (vk && warp == 1) {
            float xv[VPL];
#pragma unroll
            for (int j = 0; j < VPL; ++j) xv[j] = bf16_to_f32(vb[lane * VPL + j]);
            r4d_i4r::store_head<HD, BITS>(xv, lane, 1, kv.nrm, (kv.rot >> 1) & 1,
                                          kv.cache + r0, nullptr);
        }
    }
}

template <int HD, int BITS>
__global__ __launch_bounds__(HD) void r4d_qkv_norm_rope_kv_store_kernel(
    uint16_t* __restrict__ q, uint16_t* __restrict__ k, uint16_t* __restrict__ v,
    const int32_t* __restrict__ pos, const void* __restrict__ qw, const void* __restrict__ kw,
    int nq, int nkv, int q_ld, int k_ld, int v_ld, float eps, float wadd, float q_mult,
    int rot, int nfreq, int den, float theta, float rscale, RadYarn yarn, int n_pos, int m_rows,
    int wf32, int vk, int vn, QkvKvStore kv) {
    qkv_body<HD, BITS>(q, k, v, pos, qw, kw, nq, nkv, q_ld, k_ld, v_ld, eps, wadd, q_mult, rot,
                       nfreq, den, theta, rscale, yarn, n_pos, m_rows, wf32, vk, vn, kv);
}
template <int HD, int BITS>
__global__ __launch_bounds__(HD) void r4dchain_qkv_norm_rope_kv_store_kernel(
    uint16_t* __restrict__ q, uint16_t* __restrict__ k, uint16_t* __restrict__ v,
    const int32_t* __restrict__ pos, const void* __restrict__ qw, const void* __restrict__ kw,
    int nq, int nkv, int q_ld, int k_ld, int v_ld, float eps, float wadd, float q_mult,
    int rot, int nfreq, int den, float theta, float rscale, RadYarn yarn, int n_pos, int m_rows,
    int wf32, int vk, int vn, QkvKvStore kv) {
    r4d_chain_wait();
    qkv_body<HD, BITS>(q, k, v, pos, qw, kw, nq, nkv, q_ld, k_ld, v_ld, eps, wadd, q_mult, rot,
                       nfreq, den, theta, rscale, yarn, n_pos, m_rows, wf32, vk, vn, kv);
    r4d_chain_done();
}

}  // namespace

enum { QK_Q = 0, QK_K, QK_V, QK_POS, QK_QW, QK_KW, QK_SLOT, QK_CACHE };

extern "C" int r4d_rad_qkv_norm_rope_kv_store(const RadArgs* a, RadStream stream) {
    const RadTensor* q  = r4d_opt(a, QK_Q);
    const RadTensor* k  = r4d_opt(a, QK_K);
    const RadTensor* v  = r4d_opt(a, QK_V);
    const RadTensor* ps = r4d_opt(a, QK_POS);
    const RadTensor* qw = r4d_opt(a, QK_QW);
    const RadTensor* kw = r4d_opt(a, QK_KW);
    if (!q || !k || !v) return R4D_NO(RAD_E_INVAL);
    if (q->dtype != RAD_BF16 || k->dtype != RAD_BF16 || v->dtype != RAD_BF16)
        return R4D_NO(RAD_E_DTYPE);
    const long long hd  = r4d_geti_or(a, "head_dim", 0);
    const long long nq  = r4d_geti_or(a, "n_head", 0);
    const long long nkv = r4d_geti_or(a, "n_head_kv", 0);
    const long long rot = r4d_geti_or(a, "rotary_dim", hd);
    const long long vk  = r4d_geti_or(a, "v_from_k", 0);
    const long long vn  = r4d_geti_or(a, "v_norm", 1);
    if (hd != 128 && hd != 256) return R4D_NO(RAD_E_SHAPE);
    if (vk && !vn) return R4D_NO(RAD_E_INVAL);
    if (nq < 0 || nkv <= 0 || rot < 0 || rot > hd || (rot & 1)) return R4D_NO(RAD_E_SHAPE);
    if (rot > 0 && !ps) return R4D_NO(RAD_E_INVAL);
    if (ps && (ps->dtype != RAD_I32 || ps->rank != 1 || !r4d_contig(ps)))
        return R4D_NO(RAD_E_SHAPE);
    if ((qw != nullptr) != (kw != nullptr)) return R4D_NO(RAD_E_INVAL);
    int wf32 = 1;
    if (qw) {
        if (qw->dtype != kw->dtype || (qw->dtype != RAD_BF16 && qw->dtype != RAD_F32))
            return R4D_NO(RAD_E_DTYPE);
        if (r4d_numel(qw) != hd || r4d_numel(kw) != hd) return R4D_NO(RAD_E_SHAPE);
        wf32 = qw->dtype == RAD_F32;
    }
    const char* mode = r4d_gets(a, "mode");
    if (mode && std::strcmp(mode, "neox")) return R4D_NO(RAD_E_UNSUPPORTED);
    const RadYarn yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(yarn)) return R4D_NO(RAD_E_INVAL);
    const float q_mult = (float)r4d_getf(a, "q_mult", 1.0);
    if (!std::isfinite(q_mult)) return R4D_NO(RAD_E_INVAL);
    const char* lad = r4d_gets(a, "ladder");
    long long den = rot;
    if (lad) {
        if (!std::strcmp(lad, "head")) den = hd;
        else if (std::strcmp(lad, "rotary")) return R4D_NO(RAD_E_UNSUPPORTED);
    }
    const long long nfreq = rot / 2;
    const long long rot_l = (den == hd && rot < hd) ? hd : rot;

    long long M = 0, Mk = 0, Mv = 0;
    const long long q_ld = nq ? r4d_rows_pitch(q, nq * hd, &M) : 0;
    const long long k_ld = r4d_rows_pitch(k, nkv * hd, &Mk);
    const long long v_ld = r4d_rows_pitch(v, nkv * hd, &Mv);
    if (q_ld < 0 || k_ld < 0 || v_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (!nq) M = Mk;
    const long long Mp = ps ? r4d_numel(ps) : 0;
    if (M <= 0 || Mk != M || Mv != M || (ps && (Mp <= 0 || M < Mp)))
        return R4D_NO(RAD_E_SHAPE);

    const RadTensor* sm = r4d_opt(a, QK_SLOT);
    const RadTensor* kvt = r4d_opt(a, QK_CACHE);
    if (!sm || !kvt) return R4D_NO(RAD_E_INVAL);
    const int bits = kvt->dtype == RAD_I4R ? 4 : kvt->dtype == RAD_I6R ? 6 : 0;
    if (!bits) return R4D_NO(RAD_E_DTYPE);
    const char* kvd = r4d_gets(a, "kv_dtype");
    if (kvd && rad_dtype_parse(kvd) != kvt->dtype) return R4D_NO(RAD_E_DTYPE);
    if (sm->dtype != RAD_I32 || !r4d_contig(sm) || !r4d_contig(kvt))
        return R4D_NO(RAD_E_STRIDE);
    const long long bs = r4d_geti_or(a, "block_size", 0);
    const long long rowe = rad_kvr_row_bytes((int)hd, bits);
    if (bs <= 0 || kvt->rank != 4 || kvt->shape[1] != nkv || kvt->shape[2] != bs ||
        kvt->shape[3] != rowe)
        return R4D_NO(RAD_E_SHAPE);
    const long long nblk = kvt->shape[0];
    const long long nslot = r4d_numel(sm);
    if (nslot <= 0 || nslot > M) return R4D_NO(RAD_E_SHAPE);

    const float eps    = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd   = (float)r4d_getf(a, "wadd", 0.0);
    const float theta  = (float)r4d_getf(a, "theta", 10000.0);
    const float rscale = (float)r4d_getf(a, "scale", 1.0);

    QkvKvStore kv{};
    kv.slot       = (const int32_t*)r4d_p(sm);
    kv.cache      = (uint8_t*)r4d_wp(kvt);
    kv.n_slot     = (int)nslot;
    kv.block_size = (int)bs;
    kv.n_blocks   = (int)nblk;
    kv.kv_heads   = (int)nkv;
    kv.nrm        = 1.0f / sqrtf((float)hd);
    kv.rot        = rad_kv_i4r_rot_mask();

    const int heads = (int)(nq + nkv + (vk ? 0 : nkv));
    const dim3 grid((uint32_t)(M * heads));
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && M <= 64;
    int emit_rc = RAD_OK;
#define R4D_QKV_E(H, B, CH)                                                                       \
    emit_rc = R4D_EMIT(stream,                                                                    \
        (CH ? r4dchain_qkv_norm_rope_kv_store_kernel<H, B>                                        \
            : r4d_qkv_norm_rope_kv_store_kernel<H, B>),                                           \
        grid, dim3(H), 0, (uint16_t*)r4d_wp(q), (uint16_t*)r4d_wp(k), (uint16_t*)r4d_wp(v),       \
        (const int32_t*)(ps ? r4d_p(ps) : nullptr), qw ? r4d_p(qw) : nullptr,                     \
        kw ? r4d_p(kw) : nullptr, (int)nq, (int)nkv, (int)q_ld, (int)k_ld, (int)v_ld, eps, wadd,  \
        q_mult, (int)rot_l, (int)nfreq, (int)den, theta, rscale, yarn, (int)Mp, (int)M, wf32,     \
        (int)vk, (int)vn, kv)
#define R4D_QKV_L(H)                                                                              \
    do { if (bits == 6) { if (chain) R4D_QKV_E(H, 6, true); else R4D_QKV_E(H, 6, false); }       \
         else            { if (chain) R4D_QKV_E(H, 4, true); else R4D_QKV_E(H, 4, false); }       \
    } while (0)
    if (hd == 128) R4D_QKV_L(128);
    else           R4D_QKV_L(256);
#undef R4D_QKV_L
#undef R4D_QKV_E
    return emit_rc;
}
