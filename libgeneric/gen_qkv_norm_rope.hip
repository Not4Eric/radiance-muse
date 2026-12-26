/* gen_qkv_norm_rope.hip -- per-head norms, rotary, and optional paged KV store in one dispatch.
 * Hardware-neutral GPU kernel shared across gfx9/gfx11/gfx12 (supports E4M3, bf16, and int8 KV). */
#include "gen_common.h"
#include "gen_chain.h"
#include "rad_yarn.h"
#include <cstdint>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace {

constexpr uint32_t kWave = 32;

template <uint32_t HD>
__device__ __forceinline__ float head_ss(const uint16_t* __restrict__ x, uint32_t P, float* lds) {
    float ss = 0.0f;
    if (threadIdx.x < P)
        for (uint32_t i = threadIdx.x; i < HD; i += P) { const float v = bf2f(x[i]); ss += v * v; }
    ss = gen_wave_sum32(ss);
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    if (lane == 0) lds[wave] = ss;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < HD / kWave; ++w) s += lds[w];
    return s;
}

template <uint32_t HD>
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
        const float x0 = bf2f(nb[t]), x1 = bf2f(nb[t + half]);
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

/* KV 1: E4M3 cache (portable software conversion), KV 2: bf16 cache, KV 3: int8 cache + f16 scale. */
template <uint32_t HD, int KV>
__device__ __forceinline__ void kv_put(void* __restrict__ kv, size_t off,
                                       const uint16_t* __restrict__ src, float inv,
                                       size_t soff = 0, float* red = nullptr) {
    const uint32_t t = threadIdx.x;
    if (KV == 3) {
        (void)inv;
        const float f = bf2f(src[t]);
        float am = gen_wave_max32(fabsf(f));
        if ((t & 31u) == 0u) red[t >> 5] = am;
        __syncthreads();
        am = 0.0f;
#pragma unroll
        for (uint32_t w = 0; w < HD / kWave; ++w) am = fmaxf(am, red[w]);
        const __fp16 s16 = (__fp16)fminf(am / 127.0f, 515.0f);
        const float sc = (float)s16;
        const float r = sc > 0.0f ? rintf(f / sc) : 0.0f;
        ((uint8_t*)kv)[off + t] = (uint8_t)(int8_t)(int)fminf(fmaxf(r, -127.0f), 127.0f);
        if (t == 0u) *(uint16_t*)((uint8_t*)kv + soff) = __builtin_bit_cast(uint16_t, s16);
    } else if (KV == 1) {
        if (t < HD / 4) {
            const uint32_t d = t * 4u;
            const uint32_t b0 = gen_f32_to_e4m3(fminf(fmaxf(bf2f(src[d + 0u]) * inv, -448.0f), 448.0f));
            const uint32_t b1 = gen_f32_to_e4m3(fminf(fmaxf(bf2f(src[d + 1u]) * inv, -448.0f), 448.0f));
            const uint32_t b2 = gen_f32_to_e4m3(fminf(fmaxf(bf2f(src[d + 2u]) * inv, -448.0f), 448.0f));
            const uint32_t b3 = gen_f32_to_e4m3(fminf(fmaxf(bf2f(src[d + 3u]) * inv, -448.0f), 448.0f));
            *(uint32_t*)((uint8_t*)kv + off + d) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    } else if (KV == 2) {
        for (uint32_t i = t; i < HD; i += HD) ((uint16_t*)kv)[off + i] = src[i];
    }
}

template <uint32_t HD, bool WF32, bool VK, int KV>
__device__ __forceinline__ void qkv_norm_rope_body(
    uint16_t* __restrict__ q, uint16_t* __restrict__ k, uint16_t* __restrict__ v,
    const int32_t* __restrict__ pos, const void* __restrict__ qw, const void* __restrict__ kw,
    uint32_t nq, uint32_t nkv, uint32_t pq, uint32_t pk, uint32_t pv,
    uint32_t q_ld, uint32_t k_ld, uint32_t v_ld, float eps, float wadd, float q_mult,
    uint32_t rot, uint32_t nfreq, int den, float theta, float rscale, RadYarn yarn, uint32_t n_pos,
    uint32_t m_rows, const int32_t* __restrict__ slot, void* __restrict__ kvc, uint32_t n_slot,
    uint32_t block_size, uint32_t n_blocks, float k_inv, float v_inv, uint32_t vnorm) {
    __shared__ float l1[HD / kWave], l2[HD / kWave];
    __shared__ uint16_t nb[HD];
    __shared__ uint16_t sb[KV ? HD : 1];
    __shared__ uint16_t vb[(KV && VK) ? HD : 1];
    /* 1-D grid over (m, hh): avoids blockIdx.y on gfx12 where CWSR restores TTMP7 upper bits. */
    const uint32_t heads = nq + nkv + ((VK || (!vnorm && !KV)) ? 0u : nkv);
    const uint32_t m = blockIdx.x / heads, hh = blockIdx.x % heads, t = threadIdx.x;
    if (m >= m_rows) return;
    const float div = rscale != 0.0f ? rscale : 1.0f;
    const float p0 = (pos && m < n_pos) ? (float)pos[m] / div : 0.0f;
    constexpr size_t ROW = KV == 3 ? 2 * HD + 4 : 2 * HD;
    size_t base = 0;
    bool put = false;
    if (KV && m < n_slot) {
        const int32_t sl = slot[m];
        if (sl >= 0 && (uint32_t)sl / block_size < n_blocks) {
            put = true;
            base = ((size_t)((uint32_t)sl / block_size) * nkv * block_size +
                    (size_t)((uint32_t)sl % block_size)) * ROW;
        }
    }
    const size_t head_step = (size_t)block_size * ROW;

    if (hh >= nq + nkv) {
        const uint32_t h = hh - nq - nkv;
        uint16_t* __restrict__ x = v + (size_t)m * v_ld + (size_t)h * HD;
        if (vnorm) {
            const float s = rsqrtf(head_ss<HD>(x, pv, l1) / (float)HD + eps);
            __syncthreads();
            for (uint32_t i = t; i < HD; i += HD) {
                const uint16_t y = f32_to_bf16(bf2f(x[i]) * s);
                x[i] = y;
                if (KV) sb[i] = y;
            }
        } else if (KV) {
            for (uint32_t i = t; i < HD; i += HD) sb[i] = x[i];
        }
        if (KV && put) {
            __syncthreads();
            const size_t r0 = base + (size_t)h * head_step;
            kv_put<HD, KV>(kvc, r0 + HD, sb, v_inv, r0 + 2 * HD + 2, l1);
        }
        return;
    }
    const bool isq = hh < nq;
    const uint32_t h = isq ? hh : hh - nq;
    uint16_t* __restrict__ x = isq ? q + (size_t)m * q_ld + (size_t)h * HD
                                   : k + (size_t)m * k_ld + (size_t)h * HD;
    const void* __restrict__ w = isq ? qw : kw;

    if (VK && !isq) {
        uint16_t* __restrict__ vo = v + (size_t)m * v_ld + (size_t)h * HD;
        const float sv = rsqrtf(head_ss<HD>(x, pv, l2) / (float)HD + eps);
        for (uint32_t i = t; i < HD; i += HD) {
            const uint16_t y = f32_to_bf16(bf2f(x[i]) * sv);
            vo[i] = y;
            if (KV && VK) vb[i] = y;
        }
    }
    const float s = rsqrtf(head_ss<HD>(x, isq ? pq : pk, l1) / (float)HD + eps);
    const float mult = isq ? q_mult : 1.0f;
    for (uint32_t i = t; i < HD; i += HD) {
        const float g = w ? ((WF32 ? ((const float*)w)[i] : bf2f(((const uint16_t*)w)[i])) + wadd)
                          : 1.0f;
        nb[i] = f32_to_bf16(bf2f(x[i]) * s * g * mult);
    }
    __syncthreads();
    uint16_t* const st = (KV && !isq) ? sb : nullptr;
    if (rot > 0 && pos && m < n_pos) rotate<HD>(nb, x, p0, rot, nfreq, den, theta, yarn, st);
    else for (uint32_t i = t; i < HD; i += HD) { x[i] = nb[i]; if (st) st[i] = nb[i]; }
    if (KV && !isq && put) {
        __syncthreads();
        const size_t r0 = base + (size_t)h * head_step;
        kv_put<HD, KV>(kvc, r0, sb, k_inv, r0 + 2 * HD, l1);
        if (VK) kv_put<HD, KV>(kvc, r0 + HD, vb, v_inv, r0 + 2 * HD + 2, l2);
    }
}

#define GEN_QNR_PARAMS uint16_t* __restrict__ q, uint16_t* __restrict__ k, uint16_t* __restrict__ v, \
    const int32_t* __restrict__ pos, const void* __restrict__ qw, const void* __restrict__ kw,        \
    uint32_t nq, uint32_t nkv, uint32_t pq, uint32_t pk, uint32_t pv,                                \
    uint32_t q_ld, uint32_t k_ld, uint32_t v_ld, float eps, float wadd, float q_mult,                \
    uint32_t rot, uint32_t nfreq, int den, float theta, float rscale, RadYarn yarn, uint32_t n_pos,  \
    uint32_t m_rows, const int32_t* __restrict__ slot, void* __restrict__ kvc, uint32_t n_slot,      \
    uint32_t block_size, uint32_t n_blocks, float k_inv, float v_inv, uint32_t vnorm
#define GEN_QNR_ARGS q, k, v, pos, qw, kw, nq, nkv, pq, pk, pv, q_ld, k_ld, v_ld, eps, wadd, q_mult, \
    rot, nfreq, den, theta, rscale, yarn, n_pos, m_rows, slot, kvc, n_slot, block_size, n_blocks,    \
    k_inv, v_inv, vnorm

template <uint32_t HD, bool WF32, bool VK, int KV>
__global__ __launch_bounds__(HD) void qkv_norm_rope_kernel(GEN_QNR_PARAMS) {
    qkv_norm_rope_body<HD, WF32, VK, KV>(GEN_QNR_ARGS);
}
template <uint32_t HD, bool WF32, bool VK, int KV>
__global__ __launch_bounds__(HD) void r4dchain_qkv_norm_rope(GEN_QNR_PARAMS) {
    gen_chain_wait();
    qkv_norm_rope_body<HD, WF32, VK, KV>(GEN_QNR_ARGS);
    gen_chain_done();
}
#undef GEN_QNR_ARGS
#undef GEN_QNR_PARAMS

/* A prefill step's form for head_dim 128 over the int8 cache with plain-gain norms (no gain operand,
 * v stored as it is, no YaRN): the same bytes as the kernel above, from one block a token instead of
 * one a head. A wave takes every fourth head and a lane four consecutive columns, so a head stays in
 * registers (its norm, its rotary partner, sixteen lanes away, and its absmax meet across the wave, with
 * no LDS and no barrier) and the token's 64 angles are computed once a wave, not once a head. The sum
 * of squares keeps the order of head_ss (32 columns by butterfly from offset 16 down, then the four
 * sums in order). */
#if defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__)
template <uint32_t MASK> __device__ __forceinline__ float qp_xor(float v) {   /* MASK 1..15 */
    return __uint_as_float(__builtin_amdgcn_update_dpp(0u, __float_as_uint(v), 0x160 | MASK, 15, 15, true));
}
__device__ __forceinline__ float qp_xor16(float v) {
    const uint32_t u = __float_as_uint(v);
    return __uint_as_float(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, true, false));
}
#else
template <uint32_t MASK> __device__ __forceinline__ float qp_xor(float v) { return __shfl_xor(v, MASK, 32); }
__device__ __forceinline__ float qp_xor16(float v) { return __shfl_xor(v, 16, 32); }
#endif
__device__ __forceinline__ float qp_max(float m) {
    m = fmaxf(m, qp_xor<1>(m)); m = fmaxf(m, qp_xor<2>(m)); m = fmaxf(m, qp_xor<4>(m));
    m = fmaxf(m, qp_xor<8>(m));
    return fmaxf(m, qp_xor16(m));
}
__device__ __forceinline__ void qp_load(const uint16_t* __restrict__ x, uint32_t c, float (&v)[4]) {
    const uint2 u = *(const uint2*)(x + c);
    v[0] = bf16w_lo(u.x); v[1] = bf16w_hi(u.x); v[2] = bf16w_lo(u.y); v[3] = bf16w_hi(u.y);
}
/* kv_put's KV 3 over a head held four columns a lane. */
__device__ __forceinline__ void qp_put(uint8_t* __restrict__ row, uint16_t* __restrict__ scale,
                                       const float (&v)[4], uint32_t lane) {
    const float am = qp_max(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
    const __fp16 s16 = (__fp16)fminf(am / 127.0f, 515.0f);
    const float sc = (float)s16;
    uint32_t w = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float r = sc > 0.0f ? rintf(v[j] / sc) : 0.0f;
        w |= ((uint32_t)(int)fminf(fmaxf(r, -127.0f), 127.0f) & 0xffu) << (8 * j);
    }
    *(uint32_t*)(row + lane * 4u) = w;
    if (lane == 0u) *scale = __builtin_bit_cast(uint16_t, s16);
}

template <bool ROPE>
__global__ __launch_bounds__(128) void qkv_norm_rope_token_kernel(
    uint16_t* __restrict__ q, uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ pos, uint32_t nq, uint32_t nkv, uint32_t q_ld, uint32_t k_ld,
    uint32_t v_ld, float eps, float q_mult, uint32_t rot, int den, float theta, float rscale,
    uint32_t n_pos, uint32_t m_rows, const int32_t* __restrict__ slot, uint8_t* __restrict__ kvc,
    uint32_t n_slot, uint32_t block_size, uint32_t n_blocks) {
    constexpr uint32_t HD = 128, NW = HD / kWave;
    constexpr size_t ROW = 2 * HD + 4;
    const uint32_t m = blockIdx.x, lane = threadIdx.x & 31u, c0 = lane * 4u;
    if (m >= m_rows) return;
    const bool turn = ROPE && m < n_pos;
    float co[4], si[4];
    if (turn) {
        const float p0 = (float)pos[m] / (rscale != 0.0f ? rscale : 1.0f);
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t t = (lane & 15u) * 4u + j;
            const float inv = 1.0f / powf(theta, (float)(2 * t) / (float)den);
            sincosf(p0 * inv, &si[j], &co[j]);
        }
    }
    size_t base = 0;
    bool put = false;
    if (m < n_slot) {
        const int32_t sl = slot[m];
        if (sl >= 0 && (uint32_t)sl / block_size < n_blocks) {
            put = true;
            base = ((size_t)((uint32_t)sl / block_size) * nkv * block_size +
                    (size_t)((uint32_t)sl % block_size)) * ROW;
        }
    }
    const size_t head_step = (size_t)block_size * ROW;
    for (uint32_t hh = threadIdx.x >> 5; hh < nq + 2u * nkv; hh += NW) {
        float x[4];
        if (hh >= nq + nkv) {
            if (!put) break;
            const uint32_t h = hh - nq - nkv;
            qp_load(v + (size_t)m * v_ld + (size_t)h * HD, c0, x);
            uint8_t* const r0 = kvc + base + (size_t)h * head_step;
            qp_put(r0 + HD, (uint16_t*)(r0 + 2 * HD + 2), x, lane);
            continue;
        }
        const bool isq = hh < nq;
        const uint32_t h = isq ? hh : hh - nq;
        uint16_t* const xr = isq ? q + (size_t)m * q_ld + (size_t)h * HD : k + (size_t)m * k_ld + (size_t)h * HD;
        qp_load(xr, c0, x);
        float a[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            a[j] = x[j] * x[j];
            a[j] += qp_xor<4>(a[j]);
            a[j] += qp_xor<2>(a[j]);
            a[j] += qp_xor<1>(a[j]);
        }
        const float g = (a[0] + a[2]) + (a[1] + a[3]);
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            ss += __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(g), 8 * i));
        const float s = rsqrtf(ss / (float)HD + eps), mult = isq ? q_mult : 1.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            x[j] = __uint_as_float(bf16_hi_rne_nan(x[j] * s * 1.0f * mult) & 0xffff0000u);
        if (turn) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float o = qp_xor16(x[j]);
                const float y = lane < 16u ? x[j] * co[j] - o * si[j] : o * si[j] + x[j] * co[j];
                x[j] = __uint_as_float(bf16_hi_rne_nan(y) & 0xffff0000u);
            }
        }
        *(uint2*)(xr + c0) = make_uint2(bf16_pack_hi(__float_as_uint(x[0]), __float_as_uint(x[1])),
                                        bf16_pack_hi(__float_as_uint(x[2]), __float_as_uint(x[3])));
        if (!isq && put) {
            uint8_t* const r0 = kvc + base + (size_t)h * head_step;
            qp_put(r0, (uint16_t*)(r0 + 2 * HD), x, lane);
        }
    }
}

}  // namespace

enum { QN_Q = 0, QN_K, QN_V, QN_POS, QN_QW, QN_KW, QN_SLOT, QN_CACHE };

static int qkv_norm_rope_launch(const RadArgs* a, RadStream stream, bool store) {
    int emit_rc = RAD_OK;
    const RadTensor* q  = gen_opt(a, QN_Q);
    const RadTensor* k  = gen_opt(a, QN_K);
    const RadTensor* v  = gen_opt(a, QN_V);
    const RadTensor* ps = gen_opt(a, QN_POS);
    const RadTensor* qw = gen_opt(a, QN_QW);
    const RadTensor* kw = gen_opt(a, QN_KW);
    if (!q || !k || !v) return GEN_NO(RAD_E_INVAL);
    if (q->dtype != RAD_BF16 || k->dtype != RAD_BF16 || v->dtype != RAD_BF16) return GEN_NO(RAD_E_DTYPE);
    const long long hd  = gen_geti_or(a, "head_dim", 0);
    const long long nq  = gen_geti_or(a, "n_head", 0);
    const long long nkv = gen_geti_or(a, "n_head_kv", 0);
    const long long rot = gen_geti_or(a, "rotary_dim", hd);
    const long long vk  = gen_geti_or(a, "v_from_k", 0);
    const long long vn  = gen_geti_or(a, "v_norm", 1);
    if (hd != 128 && hd != 256 && hd != 512) return GEN_NO(RAD_E_SHAPE);
    if (vk && !vn) return GEN_NO(RAD_E_INVAL);
    if (nq < 0 || nkv <= 0 || rot < 0 || rot > hd || (rot & 1)) return GEN_NO(RAD_E_SHAPE);
    if (rot > 0 && !ps) return GEN_NO(RAD_E_INVAL);
    if (ps && (ps->dtype != RAD_I32 || ps->rank != 1 || !gen_contig(ps))) return GEN_NO(RAD_E_SHAPE);
    if ((qw != nullptr) != (kw != nullptr)) return GEN_NO(RAD_E_INVAL);
    bool wf32 = true;
    if (qw) {
        if (qw->dtype != kw->dtype || (qw->dtype != RAD_BF16 && qw->dtype != RAD_F32))
            return GEN_NO(RAD_E_DTYPE);
        if (gen_numel(qw) != hd || gen_numel(kw) != hd) return GEN_NO(RAD_E_SHAPE);
        wf32 = qw->dtype == RAD_F32;
    }
    const char* mode = gen_gets(a, "mode");
    if (mode && std::strcmp(mode, "neox")) return GEN_NO(RAD_E_UNSUPPORTED);
    const RadYarn yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(yarn)) return GEN_NO(RAD_E_INVAL);
    const float q_mult = (float)gen_getf(a, "q_mult", 1.0);
    if (!std::isfinite(q_mult)) return GEN_NO(RAD_E_INVAL);
    const char* lad = gen_gets(a, "ladder");
    long long den = rot;
    if (lad) {
        if (!std::strcmp(lad, "head")) den = hd;
        else if (std::strcmp(lad, "rotary")) return GEN_NO(RAD_E_UNSUPPORTED);
    }
    const long long nfreq = rot / 2;
    const long long rot_l = (den == hd && rot < hd) ? hd : rot;

    long long M = 0, Mk = 0, Mv = 0;
    const long long q_ld = nq ? gen_rows_pitch(q, nq * hd, &M) : 0;
    const long long k_ld = gen_rows_pitch(k, nkv * hd, &Mk);
    const long long v_ld = gen_rows_pitch(v, nkv * hd, &Mv);
    if (q_ld < 0 || k_ld < 0 || v_ld < 0) return GEN_NO(RAD_E_STRIDE);
    if (!nq) M = Mk;
    const long long Mp = ps ? gen_numel(ps) : 0;
    if (M <= 0 || Mk != M || Mv != M || (ps && (Mp <= 0 || M < Mp))) return GEN_NO(RAD_E_SHAPE);

    const uint32_t pq = nq ? (uint32_t)std::min<long long>(kGenSumLanes, hd) : (uint32_t)hd;
    const uint32_t pk = (uint32_t)std::min<long long>(kGenSumLanes, hd);
    const uint32_t pv = (uint32_t)std::min<long long>(256, hd);
    const float eps   = (float)gen_getf(a, "eps", 1e-6);
    const float wadd  = (float)gen_getf(a, "wadd", 0.0);
    const float theta = (float)gen_getf(a, "theta", 10000.0);
    const float rsc   = (float)gen_getf(a, "scale", 1.0);
    const uint32_t heads = (uint32_t)(nq + nkv + ((vk || (!vn && !store)) ? 0 : nkv));
    const uint32_t grid_rows = gen_cliff_rows((uint32_t)M, heads, (uint32_t)(hd / kWave));
    const dim3 grid(grid_rows * heads);
    const bool chain = gen_geti_or(a, "chain", 0) != 0 && M <= 64;

    int kvw = 0;   // 0 none, 1 E4M3, 2 bf16, 3 int8
    const RadTensor* sm = nullptr;
    const RadTensor* kv = nullptr;
    long long bs = 0, nblk = 0, nslot = 0;
    float kinv = 1.0f, vinv = 1.0f;
    if (store) {
        sm = gen_opt(a, QN_SLOT);
        kv = gen_opt(a, QN_CACHE);
        if (!sm || !kv) return GEN_NO(RAD_E_INVAL);
        if (sm->dtype != RAD_I32 || !gen_contig(sm) || !gen_contig(kv)) return GEN_NO(RAD_E_STRIDE);
        bs = gen_geti_or(a, "block_size", 0);
        if (bs <= 0 || kv->rank != 4 || kv->shape[1] != nkv || kv->shape[2] != bs ||
            kv->shape[3] != (kv->dtype == RAD_I8 ? 2 * hd + 4 : 2 * hd))
            return GEN_NO(RAD_E_SHAPE);
        nblk  = kv->shape[0];
        nslot = gen_numel(sm);
        if (nslot <= 0 || nslot > M) return GEN_NO(RAD_E_SHAPE);
        if (kv->dtype == RAD_F8E4M3) {
            const double ks = gen_getf(a, "k_scale", 1.0), vs = gen_getf(a, "v_scale", 1.0);
            if (!(ks > 0.0) || !(vs > 0.0)) return GEN_NO(RAD_E_INVAL);
            kinv = 1.0f / (float)ks;
            vinv = 1.0f / (float)vs;
            kvw = 1;
        } else if (kv->dtype == RAD_BF16) {
            kvw = 2;
        } else if (kv->dtype == RAD_I8) {
            kvw = 3;
        } else {
            return GEN_NO(RAD_E_DTYPE);
        }
    }

    /* Many rows over the int8 cache: one block a token (qkv_norm_rope_token_kernel), the same bytes. */
    static const bool token_form = [] { const char* e = getenv("RADIANCE_QKV_TOKEN"); return !(e && e[0] == '0'); }();
    const bool al8 = !(((uintptr_t)(nq ? gen_p(q) : nullptr) | (uintptr_t)gen_p(k) | (uintptr_t)gen_p(v)) & 7u) &&
                     !((q_ld | k_ld | v_ld) & 3);
    if (token_form && kvw == 3 && hd == 128 && !qw && !vk && !vn && M > 64 && al8 && yarn.factor == 0.0f &&
        (rot == 0 || rot == hd)) {
        const dim3 g((uint32_t)gen_cliff_rows((uint32_t)M, 1u, 4u));
#define GEN_QNR_TOK(R)                                                                                  \
    GEN_EMIT(stream, (qkv_norm_rope_token_kernel<R>), g, dim3(128), 0, (uint16_t*)(nq ? gen_wp(q) : nullptr), \
             (uint16_t*)gen_wp(k), (const uint16_t*)gen_p(v), (const int32_t*)(ps ? gen_p(ps) : nullptr), \
             (uint32_t)nq, (uint32_t)nkv, (uint32_t)q_ld, (uint32_t)k_ld, (uint32_t)v_ld, eps, q_mult,    \
             (uint32_t)rot_l, (int)den, theta, rsc, (uint32_t)Mp, (uint32_t)M, (const int32_t*)gen_p(sm), \
             (uint8_t*)gen_wp(kv), (uint32_t)nslot, (uint32_t)bs, (uint32_t)nblk)
        return rot > 0 ? GEN_QNR_TOK(true) : GEN_QNR_TOK(false);
#undef GEN_QNR_TOK
    }

#define GEN_QNR_T(HD, WF, VK, KV) emit_rc = chain ? GEN_QNR_C(HD, WF, VK, KV, true) : GEN_QNR_C(HD, WF, VK, KV, false)
#define GEN_QNR_C(HD, WF, VK, KV, CH) GEN_EMIT(stream, (CH ? r4dchain_qkv_norm_rope<HD, WF, VK, KV> : qkv_norm_rope_kernel<HD, WF, VK, KV>), grid, dim3(HD), 0, \
    (uint16_t*)gen_wp(q), (uint16_t*)gen_wp(k), (uint16_t*)gen_wp(v), (const int32_t*)(ps ? gen_p(ps) : nullptr), \
    qw ? gen_p(qw) : nullptr, kw ? gen_p(kw) : nullptr, (uint32_t)nq, (uint32_t)nkv, pq, pk, pv,          \
    (uint32_t)q_ld, (uint32_t)k_ld, (uint32_t)v_ld, eps, wadd, q_mult, (uint32_t)rot_l, (uint32_t)nfreq,  \
    (int)den, theta, rsc, yarn, (uint32_t)Mp, (uint32_t)M,                                                \
    (const int32_t*)(sm ? gen_p(sm) : nullptr), (void*)(kv ? gen_wp(kv) : nullptr),                       \
    (uint32_t)nslot, (uint32_t)bs, (uint32_t)nblk, kinv, vinv, (uint32_t)(vn ? 1 : 0))
#define GEN_QNR_KV(HD, WF, VK)                                                                          \
    do { if (kvw == 1) GEN_QNR_T(HD, WF, VK, 1); else if (kvw == 2) GEN_QNR_T(HD, WF, VK, 2);           \
         else if (kvw == 3) GEN_QNR_T(HD, WF, VK, 3); else GEN_QNR_T(HD, WF, VK, 0); } while (0)
#define GEN_QNR(HD)                                                                                     \
    do { if (wf32) { if (vk) GEN_QNR_KV(HD, true, true);  else GEN_QNR_KV(HD, true, false); }           \
         else      { if (vk) GEN_QNR_KV(HD, false, true); else GEN_QNR_KV(HD, false, false); } } while (0)
    if (hd == 128)      GEN_QNR(128);
    else if (hd == 256) GEN_QNR(256);
    else                GEN_QNR(512);
#undef GEN_QNR
#undef GEN_QNR_KV
#undef GEN_QNR_T
#undef GEN_QNR_C
    return emit_rc;
}

extern "C" int gen_rad_qkv_norm_rope(const RadArgs* a, RadStream stream) {
    return qkv_norm_rope_launch(a, stream, false);
}

extern "C" int gen_rad_qkv_norm_rope_kv_store(const RadArgs* a, RadStream stream) {
    return qkv_norm_rope_launch(a, stream, true);
}
