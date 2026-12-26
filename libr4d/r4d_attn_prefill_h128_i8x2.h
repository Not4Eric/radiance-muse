// R4D prefill attention for the i8 KV cache at head_dim 128 and 16 queries per KV head (Muse Glimmer
// 1.5: 32 query heads over 2), all on the 8-bit matrix cores. Full and sliding-window layers.
//
// Against r4d_attn_prefill_h256_gqa6.hip, whose transposed core this keeps (S^T = K.Q^T, a lane owns
// one query row, lazy softmax against a reference max):
//
//   QK   int8 x int8 (v_wmma_i32_iu8), twice the f16 rate. The cache's K codes are used as they are;
//        each query row is rounded once to int8 with its own absmax scale. The int32 score is exact,
//        then multiplied by (key scale * row scale).
//   PV   e4m3 x e5m2, twice the f16 rate. V's int8 codes are rounded once to e4m3 at staging, under
//        one power-of-two gain; P is rounded to e5m2, which has f16's exponent range, so small
//        weights over a long context are not flushed as e4m3 would. The denominator sums the
//        rounded P, so a row's weights still add up to one.
//   x2   A wave holds two query positions (all 16 heads of each), so every K and V fragment read
//        from LDS feeds two WMMAs. One 8-bit WMMA a fragment needs the whole LDS bandwidth of a
//        compute unit; two need half of it.
//
// With both rows sets of a wave at a fixed position, the causal and window limits are wave-uniform:
// tiles wholly outside are skipped and the masks apply only to the tiles that straddle a limit.
//
// A workgroup is NW waves and serves 2 * NW query positions of one KV head.
#pragma once
#include "r4d.h"
#include "r4d_common.h"
#include "r4d_dt16.h"

#ifndef R4D_I8X2_WAVES
#define R4D_I8X2_WAVES 4
#endif

namespace r4d_i8x2 {

typedef int   i2v __attribute__((ext_vector_type(2)));
typedef int   i8v __attribute__((ext_vector_type(8)));

constexpr int kHD = 128, kGQA = 16, kBS = 16, kNKS = kHD / 16;
constexpr int kROWB = 2 * kHD + 4, kVOFF = kHD, kKSOFF = 2 * kHD, kVSOFF = 2 * kHD + 2;
// P = 2^(s - m_ref + kShift); m_ref moves when a row's max passes it by kGrow octaves. e5m2 holds
// 2^-16 .. 57344, so weights down to 2^-(16 + kShift) of the reference survive.
constexpr float kShift = 6.0f, kGrow = 9.0f;

__device__ __forceinline__ uint32_t pk_bf8x4(float a, float b, float c, float d) {
    uint32_t u;   // left undefined: the two converts write both halves
    const uint32_t w = __builtin_amdgcn_cvt_pk_bf8_f32(a, b, u, false);
    return __builtin_amdgcn_cvt_pk_bf8_f32(c, d, w, true);
}
__device__ __forceinline__ uint32_t pk_f8x4(float a, float b, float c, float d) {
    uint32_t u;
    const uint32_t w = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, u, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(c, d, w, true);
}
__device__ __forceinline__ float f16_lo(uint32_t w) {
    return (float)__builtin_bit_cast(_Float16, (uint16_t)w);
}
// Sum of four e5m2 bytes: an e5m2 byte is the high byte of an f16, so two masks and two dot products.
__device__ __forceinline__ float sum_bf8x4(uint32_t w, float l) {
    const v2hf one = {(__fp16)1.0f, (__fp16)1.0f};
    l = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2hf, w & 0xff00ff00u), one, l, false);
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(v2hf, __builtin_amdgcn_perm(0u, w, 0x020c000cu)),
                                  one, l, false);
}

template <int NW, int TILE, int WIN>
__global__ __launch_bounds__(NW * 32) R4D_WAVES(R4D_I8X2_WAVES)
void r4d_attn_prefill_i8x2_kernel(const R4DArgs a, float vgain)
{
    constexpr int NTHR = NW * 32, BQ = 2 * NW, MT = TILE / 16, NB = TILE / kBS;
    constexpr int KSTR = kHD + 8, VSTR = TILE + 8;
    constexpr int KPASS = TILE * (kHD / 16) / NTHR;           // 16-byte K loads a thread
    constexpr int VPASS = (TILE / 8) * (kHD / 16) / (NW * 4); // 16-byte V loads a thread
    static_assert(TILE * (kHD / 16) % NTHR == 0 && KPASS >= 1, "K staging is whole passes");
    static_assert((TILE / 8) * (kHD / 16) % (NW * 4) == 0 && VPASS >= 1, "V staging is whole passes");

    __shared__ __attribute__((aligned(16))) uint8_t sK[2 * TILE * KSTR];
    __shared__ __attribute__((aligned(16))) uint8_t sV[2 * kHD * VSTR];
    __shared__ __attribute__((aligned(16))) float   sS[2 * TILE];   // K scale of each key

    const int tid = threadIdx.x;
    __builtin_assume(tid < NTHR);
    const int lane = tid & 31, warp = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int c = lane & 15, h = lane >> 4;

    const int qb = blockIdx.x, kvh = blockIdx.y, seq = blockIdx.z;
    const int ctx = a.seqused_k[seq];
    if (ctx <= 0) return;
    const int qoff = r4d_q_off(a.cu_q, seq, a.q_len);
    const int qlen = r4d_q_len(a.cu_q, seq, a.q_len);
    if (qb * BQ >= qlen) return;

    const int qpos0 = qb * BQ + 2 * warp;
    const int* __restrict__ bt = a.block_table + (size_t)seq * a.max_blocks;
    const float kdesc = a.k_descale ? a.k_descale[seq * a.kv_heads + kvh] : 1.0f;
    const float vdesc = a.v_descale ? a.v_descale[seq * a.kv_heads + kvh] : 1.0f;
    const float mul   = a.scale * kdesc * 1.44269504089f;

    // ---- the queries: int8, one absmax scale for the two rows a lane owns (one head at two
    // neighbouring positions; the query is RMS-normalised, so their ranges are alike) --------------
    i2v   q8[2][kNKS];
    float qs;
    {
        r4d_u32x4 w[2][kNKS];
        float am = 0.0f;
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int qrow = min(qpos0 + r, qlen - 1);
            const uint16_t* qp = (const uint16_t*)a.q
                               + ((size_t)(qoff + qrow) * a.q_heads + kvh * kGQA + c) * kHD;
            #pragma unroll
            for (int t = 0; t < kNKS; ++t) w[r][t] = *(const r4d_u32x4*)(qp + 16 * t + 8 * h);
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r)
            #pragma unroll
            for (int t = 0; t < kNKS; ++t)
                #pragma unroll
                for (int e = 0; e < 4; ++e)
                    am = fmaxf(am, fmaxf(fabsf(bf16w_lo(w[r][t][e])), fabsf(bf16w_hi(w[r][t][e]))));
        am = fmaxf(am, swap16_fi(am));
        const float inv = am > 0.0f ? 127.0f / am : 0.0f;
        qs = am * (1.0f / 127.0f) * mul;
        #pragma unroll
        for (int r = 0; r < 2; ++r)
            #pragma unroll
            for (int t = 0; t < kNKS; ++t) {
                uint32_t b[2];
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const uint32_t w0 = w[r][t][2 * e], w1 = w[r][t][2 * e + 1];
                    const int i0 = (int)rintf(bf16w_lo(w0) * inv), i1 = (int)rintf(bf16w_hi(w0) * inv);
                    const int i2 = (int)rintf(bf16w_lo(w1) * inv), i3 = (int)rintf(bf16w_hi(w1) * inv);
                    b[e] = ((uint32_t)i0 & 0xffu) | (((uint32_t)i1 & 0xffu) << 8)
                         | (((uint32_t)i2 & 0xffu) << 16) | ((uint32_t)i3 << 24);
                }
                q8[r][t] = (i2v){(int)b[0], (int)b[1]};
            }
    }

    // ---- limits, one per query position: wave-uniform ----------------------------------------------
    int klim[2], wlo[2];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int p = ctx - qlen + qpos0 + r;
        klim[r] = __builtin_amdgcn_readfirstlane(qpos0 + r >= qlen ? -1 : a.causal ? p : ctx - 1);
        const int lo = (WIN && a.window > 0) ? p - a.window + 1 : 0;
        wlo[r] = __builtin_amdgcn_readfirstlane(lo > 0 ? lo : 0);
    }
    const int klim_min = min(klim[0], klim[1]), klim_max = max(klim[0], klim[1]);

    v8f acc[2][kNKS];
    #pragma unroll
    for (int r = 0; r < 2; ++r)
        #pragma unroll
        for (int t = 0; t < kNKS; ++t) acc[r][t] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
    float mref[2] = {-3.0e38f, -3.0e38f}, off[2] = {kShift + 3.0e38f, kShift + 3.0e38f};
    float ls[2] = {0.0f, 0.0f};

    // ---- the tile walk of the workgroup --------------------------------------------------------------
    const int qmax_wg = min(qb * BQ + BQ - 1, qlen - 1);
    const int klim_wg = a.causal ? (ctx - qlen + qmax_wg) : (ctx - 1);
    const int ntiles  = (min(klim_wg + 1, ctx) + TILE - 1) / TILE;
    const int wlo_wg  = (WIN && a.window > 0) ? (ctx - qlen + qb * BQ - a.window + 1) : 0;
    const int tstart  = wlo_wg > 0 ? wlo_wg / TILE : 0;
    const int lastb   = (ctx - 1) / kBS;

    auto load_bt = [&](int t0, int* out) {
        if (t0 + NB - 1 > lastb) {
            #pragma unroll
            for (int i = 0; i < NB; ++i) out[i] = bt[min(t0 + i, lastb)];
        } else {
            #pragma unroll
            for (int i = 0; i < NB; ++i) out[i] = bt[t0 + i];
        }
    };
    auto row_of = [&](int kk, int blk) -> const uint8_t* {
        return (const uint8_t*)a.kv + (size_t)(blk < 0 ? 0 : blk) * a.kv_block_stride
             + (size_t)kvh * a.kv_head_stride + (size_t)(kk % kBS) * kROWB;
    };

    // Fetched a tile ahead: codes and scales in registers across the previous tile's WMMAs.
    r4d_u32x4 kreg[KPASS], vreg[VPASS];
    uint32_t  ksr[KPASS], vsr[VPASS];
    auto fetch = [&](int k0, const int* blks) {
        #pragma unroll
        for (int p = 0; p < KPASS; ++p) {
            const int i = tid + p * NTHR, kk = min(k0 + (i >> 3), ctx - 1);
            const uint8_t* rp = row_of(kk, blks[(kk - k0) / kBS]);
            kreg[p] = *(const r4d_u32x4*)(rp + (i & 7) * 16);
            ksr[p]  = ldg_u16((const uint16_t*)(rp + kKSOFF));
        }
        #pragma unroll
        for (int p = 0; p < VPASS; ++p) {
            const int g = warp * 4 + (lane >> 3) + p * NW * 4;
            const int kk = min(k0 + (g >> 3) * 8 + (lane & 7), ctx - 1);
            const uint8_t* rp = row_of(kk, blks[(kk - k0) / kBS]);
            vreg[p] = __builtin_bit_cast(r4d_u32x4, load_tr_b128(rp + kVOFF + (g & 7) * 16));
            vsr[p]  = ldg_u16((const uint16_t*)(rp + kVSOFF));
        }
    };
    // Buffer `buf` of the LDS pair takes the tile in the registers.
    auto stage = [&](int buf) {
        uint8_t* const dK = &sK[buf * TILE * KSTR];
        uint8_t* const dV = &sV[buf * kHD * VSTR];
        #pragma unroll
        for (int p = 0; p < VPASS; ++p) {
            const int g = warp * 4 + (lane >> 3) + p * NW * 4, d0 = (g & 7) * 16, vj = lane & 7;
            // The eight keys' scales, each held by the lane that loaded its key.
            const uint32_t sb = __float_as_uint(f16_lo(vsr[p]) * vgain);
            float sc[8];
            sc[0] = __uint_as_float(__builtin_amdgcn_mov_dpp8(sb, 0));
            sc[1] = __uint_as_float(__builtin_amdgcn_mov_dpp8(sb, 011111111));
            sc[2] = __uint_as_float(__builtin_amdgcn_mov_dpp8(sb, 022222222));
            sc[3] = __uint_as_float(__builtin_amdgcn_mov_dpp8(sb, 033333333));
            sc[4] = __uint_as_float(__builtin_amdgcn_mov_dpp8(sb, 044444444));
            sc[5] = __uint_as_float(__builtin_amdgcn_mov_dpp8(sb, 055555555));
            sc[6] = __uint_as_float(__builtin_amdgcn_mov_dpp8(sb, 066666666));
            sc[7] = __uint_as_float(__builtin_amdgcn_mov_dpp8(sb, 077777777));
            float va[8], vb[8];
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                // keys 2d and 2d + 1, dims (2 vj, 2 vj + 1) each, offset binary
                const uint32_t u = vreg[p][d] ^ 0x80808080u;
                const float s0 = sc[2 * d], s1 = sc[2 * d + 1];
                const float b0 = s0 * -128.0f, b1 = s1 * -128.0f;
                va[2 * d]     = fmaf((float)(u & 0xffu), s0, b0);
                vb[2 * d]     = fmaf((float)((u >> 8) & 0xffu), s0, b0);
                va[2 * d + 1] = fmaf((float)((u >> 16) & 0xffu), s1, b1);
                vb[2 * d + 1] = fmaf((float)(u >> 24), s1, b1);
            }
            *(uint2*)&dV[(d0 + 2 * vj) * VSTR + (g >> 3) * 8] =
                make_uint2(pk_f8x4(va[0], va[1], va[2], va[3]), pk_f8x4(va[4], va[5], va[6], va[7]));
            *(uint2*)&dV[(d0 + 2 * vj + 1) * VSTR + (g >> 3) * 8] =
                make_uint2(pk_f8x4(vb[0], vb[1], vb[2], vb[3]), pk_f8x4(vb[4], vb[5], vb[6], vb[7]));
        }
        #pragma unroll
        for (int p = 0; p < KPASS; ++p) {
            const int i = tid + p * NTHR;
            *(r4d_u32x4*)&dK[(i >> 3) * KSTR + (i & 7) * 16] = kreg[p];
            if ((i & 7) == 0) sS[buf * TILE + (i >> 3)] = f16_lo(ksr[p]);
        }
    };

    // Two LDS buffers: while tile ti is worked on in one, ti + 1 is staged into the other from
    // registers and ti + 2 is on its way from memory, so a tile costs one barrier and no wave waits
    // on a load of its own.
    auto missing = [&](const int* b) {
        int m = 0;
        #pragma unroll
        for (int i = 0; i < NB; ++i) m |= b[i];
        return m < 0;
    };
    bool miss0 = false, miss1 = false;     // a missing page in tile ti, in ti + 1
    if (ntiles > tstart) {
        int b[NB];
        load_bt(tstart * NB, b);
        miss1 = missing(b);
        fetch(tstart * TILE, b);
        stage(tstart & 1);
        if (tstart + 1 < ntiles) { load_bt((tstart + 1) * NB, b); fetch((tstart + 1) * TILE, b); }
        miss0 = miss1;
        miss1 = missing(b);
        lds_barrier();
    }

    for (int ti = tstart; ti < ntiles; ++ti) {
        const int k0 = ti * TILE, buf = ti & 1;
        bool miss2 = false;
        if (ti + 1 < ntiles) {
            stage(buf ^ 1);
            if (ti + 2 < ntiles) {
                int b[NB];
                load_bt((ti + 2) * NB, b);
                miss2 = missing(b);
                fetch(k0 + 2 * TILE, b);
            }
        }

        #pragma unroll 1
        for (int mt = 0; mt < MT; ++mt) {
            const int km = k0 + mt * 16;
            if (km > klim_max) break;
            if (WIN && km + 15 < wlo[0]) continue;

            i2v kf[kNKS], vf[kNKS];
            const uint8_t* kp = &sK[(buf * TILE + mt * 16 + c) * KSTR + 8 * h];
            #pragma unroll
            for (int t = 0; t < kNKS; ++t) kf[t] = *(const i2v*)(kp + 16 * t);
            const float* sp = &sS[buf * TILE + mt * 16 + 8 * h];
            const r4d_u32x4 k4a = *(const r4d_u32x4*)sp, k4b = *(const r4d_u32x4*)(sp + 4);
            sched_barrier();
            i8v s[2] = {(i8v){0, 0, 0, 0, 0, 0, 0, 0}, (i8v){0, 0, 0, 0, 0, 0, 0, 0}};
            #pragma unroll
            for (int t = 0; t < kNKS; ++t)
                #pragma unroll
                for (int r = 0; r < 2; ++r)
                    s[r] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, kf[t], true, q8[r][t],
                                                                             s[r], false);
            sched_barrier();
            const uint8_t* vp = &sV[(buf * kHD + c) * VSTR + mt * 16 + 8 * h];
            #pragma unroll
            for (int t = 0; t < kNKS; ++t) vf[t] = *(const i2v*)(vp + (size_t)t * 16 * VSTR);

            // Scores to weights. The exponentials are formed before the checks below, which almost
            // never fire, so they overlap the score arithmetic.
            float ks[8], p[2][8], xm[2];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                ks[e]     = __uint_as_float(k4a[e]) * qs;
                ks[e + 4] = __uint_as_float(k4b[e]) * qs;
            }
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                float m = -INFINITY;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float x = fmaf((float)s[r][e], ks[e], off[r]);
                    p[r][e] = ex2(x);
                    m = e ? fmaxf(m, x) : x;
                }
                xm[r] = m;
            }
            const bool edge = miss0 || km + 15 > klim_min || (WIN && km < wlo[1]);
            if (__builtin_expect(edge || wave_any(fmaxf(xm[0], xm[1]) > kShift + kGrow), 0)) {
                // A tile astride a limit or with a missing page, or a row whose reference must move.
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    float raw[8], m = -INFINITY;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int kk = km + 8 * h + e;
                        bool vis = kk <= klim[r] && kk >= wlo[r];
                        if (miss0) vis = vis && bt[min(kk, ctx - 1) / kBS] >= 0;
                        raw[e] = vis ? (float)s[r][e] * ks[e] : -INFINITY;
                        m = fmaxf(m, raw[e]);
                    }
                    m = fmaxf(m, swap16_fi(m));
                    // Each row moves its reference on its own threshold, so its rounding does not
                    // depend on the other rows of the wave.
                    const bool grow = m > mref[r] + kGrow;
                    const float mnew = grow ? m : mref[r];
                    const float alpha = grow ? ex2(mref[r] - mnew) : 1.0f;
                    #pragma unroll
                    for (int t = 0; t < kNKS; ++t) acc[r][t] *= alpha;
                    ls[r] *= alpha;
                    mref[r] = mnew;
                    off[r]  = kShift - mnew;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) p[r][e] = ex2(raw[e] + off[r]);
                }
            }
            i2v p8[2];
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const uint32_t w0 = pk_bf8x4(p[r][0], p[r][1], p[r][2], p[r][3]);
                const uint32_t w1 = pk_bf8x4(p[r][4], p[r][5], p[r][6], p[r][7]);
                ls[r] = sum_bf8x4(w1, sum_bf8x4(w0, ls[r]));
                p8[r] = (i2v){(int)w0, (int)w1};
            }
            sched_barrier();
            #pragma unroll
            for (int t = 0; t < kNKS; ++t)
                #pragma unroll
                for (int r = 0; r < 2; ++r)
                    acc[r][t] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_bf8_w32_gfx12(vf[t], p8[r],
                                                                                    acc[r][t]);
        }
        miss0 = miss1;
        miss1 = miss2;
        lds_barrier();
    }

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const float l = ls[r] + swap16_fi(ls[r]);
        if (qpos0 + r >= qlen) continue;
        const float inv = l > 0.0f ? vdesc / (l * vgain) : 0.0f;
        uint16_t* op = (uint16_t*)a.out
                     + ((size_t)(qoff + qpos0 + r) * a.q_heads + kvh * kGQA + c) * kHD;
        #pragma unroll
        for (int t = 0; t < kNKS; ++t) {
            r4d_u32x4 w;
            #pragma unroll
            for (int e = 0; e < 4; ++e)
                w[e] = bf16x2_rne(acc[r][t][2 * e] * inv, acc[r][t][2 * e + 1] * inv);
            *(r4d_u32x4*)(op + 16 * t + 8 * h) = w;
        }
    }
}

}  // namespace r4d_i8x2
