// r4d_norm_junction.hip - the residual junction of a sandwich-norm trunk on one card, in one launch:
//
//     h = rmsnorm(h; w_post, post_eps)      the branch's own norm
//     x = x + h                             the residual stream, written back
//     q, s = had_quant_i8g(rmsnorm(x; w, eps))   the next branch's rotated int8 input
//
// As three launches it reads the branch twice and the stream twice and leaves two bf16 planes the
// next launch only reads back; here a row stays in registers from its two loads to its two stores.
// Every value the chain stores in bf16 is rounded to bf16 here too. The sums of squares fold in this
// kernel's own order, so a norm's factor can differ from the chain's in its last f32 bits.
//
// A block owns a row; a wave 256-column segments of it, a lane eight consecutive columns, so a half
// wave holds a 128-wide rotation (r4d_fwht_part<8, 16>). Two shapes: few rows take thirteen waves a
// row, two segments each with the gains loaded ahead of the chain's wait; many rows take two waves,
// thirteen segments each, so the card holds more rows at once.
#include "r4d_chain.h"
#include "r4d.h"
#include "r4d_args.h"
#include "r4d_emit.h"
#include "r4d_common.h"
#include "r4d_fwht.h"
#include "r4d_q8.h"
#include <cstdint>

namespace {

constexpr uint32_t kWave = 32, kSeg = 256;
typedef uint32_t nj_u4 __attribute__((ext_vector_type(4)));
typedef uint32_t nj_u2 __attribute__((ext_vector_type(2)));
typedef float    nj_f4 __attribute__((ext_vector_type(4)));
typedef __attribute__((address_space(1))) const nj_u4* nj_gu4;
typedef __attribute__((address_space(1))) const nj_f4* nj_gf4;

struct Gains { float g[8]; };
__device__ __forceinline__ Gains gains(const void* w, bool f32, uint32_t c, float wadd) {
    Gains r;
    if (f32) {
        const nj_f4 a = *(nj_gf4)((const float*)w + c), b = *(nj_gf4)((const float*)w + c + 4u);
#pragma unroll
        for (int j = 0; j < 4; ++j) { r.g[j] = a[j] + wadd; r.g[4 + j] = b[j] + wadd; }
    } else {
        const nj_u4 a = *(nj_gu4)((const uint16_t*)w + c);
#pragma unroll
        for (int j = 0; j < 4; ++j) { r.g[2 * j] = bf16w_lo(a[j]) + wadd; r.g[2 * j + 1] = bf16w_hi(a[j]) + wadd; }
    }
    return r;
}
__device__ __forceinline__ float at(const nj_u4& v, int j) { return j & 1 ? bf16w_hi(v[j >> 1]) : bf16w_lo(v[j >> 1]); }

/* The block's sum: each wave's by the butterfly, the waves' through LDS in order. */
template <uint32_t NW>
__device__ __forceinline__ float block_sum(float v, uint32_t lane, uint32_t wave, float* lds) {
    v = r4d_wave_sum(v);
    if (lane == 0u) lds[wave] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < NW; ++w) s += lds[w];
    return s;
}

template <uint32_t NW, uint32_t R, bool WF32, class CH>
__global__ __launch_bounds__(NW * kWave) void norm_junction_kernel(
    const uint16_t* __restrict__ h, uint16_t* __restrict__ x, const void* __restrict__ wp,
    const void* __restrict__ w, uint8_t* __restrict__ q, float* __restrict__ s, uint32_t nseg,
    float inv_n, float post_eps, float eps, float wadd, uint32_t h_ld, uint32_t x_ld, uint32_t q_ld,
    uint32_t s_ld) {
    __shared__ float l1[NW], l2[NW];
    const uint32_t lane = threadIdx.x & 31u, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const uint32_t row = blockIdx.x, l8 = lane * 8u;
    constexpr bool kPre = R <= 2u;   /* the gains held from the start */
    Gains gp[kPre ? R : 1u], gw[kPre ? R : 1u];
    if constexpr (kPre) {
#pragma unroll
        for (uint32_t r = 0; r < R; ++r) {
            const uint32_t sg = min(wave + r * NW, nseg - 1u);
            gp[r] = gains(wp, WF32, sg * kSeg + l8, wadd);
            gw[r] = gains(w, WF32, sg * kSeg + l8, wadd);
        }
    }
    if (CH::on) r4d_chain_wait_vec();

    const uint16_t* const hr = h + (size_t)row * h_ld;
    uint16_t* const xr = x + (size_t)row * x_ld;
    nj_u4 hv[R], xv[R];
    float ss = 0.0f;
#pragma unroll
    for (uint32_t r = 0; r < R; ++r) {
        const uint32_t sg = wave + r * NW;
        hv[r] = nj_u4{ 0u, 0u, 0u, 0u };
        xv[r] = nj_u4{ 0u, 0u, 0u, 0u };
        if (sg < nseg) {
            hv[r] = *(nj_gu4)(hr + sg * kSeg + l8);
            xv[r] = *(nj_gu4)(xr + sg * kSeg + l8);
        }
    }
#pragma unroll
    for (uint32_t r = 0; r < R; ++r)
#pragma unroll
        for (int j = 0; j < 8; ++j) { const float v = at(hv[r], j); ss = fmaf(v, v, ss); }
    const float s1 = rsqrtf(block_sum<NW>(ss, lane, wave, l1) * inv_n + post_eps);

    ss = 0.0f;
#pragma unroll
    for (uint32_t r = 0; r < R; ++r) {
        const uint32_t sg = wave + r * NW;
        if (sg >= nseg) continue;
        const Gains g = kPre ? gp[kPre ? r : 0u] : gains(wp, WF32, sg * kSeg + l8, wadd);
        uint32_t o[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float d = __uint_as_float(bf16_hi_rne(at(hv[r], j) * s1 * g.g[j]) & 0xFFFF0000u);
            o[j] = bf16_hi_rne(at(xv[r], j) + d);
            const float v = __uint_as_float(o[j] & 0xFFFF0000u);
            ss = fmaf(v, v, ss);
        }
        xv[r] = nj_u4{ bf16_pack_hi(o[0], o[1]), bf16_pack_hi(o[2], o[3]), bf16_pack_hi(o[4], o[5]),
                       bf16_pack_hi(o[6], o[7]) };
        *(nj_u4*)(xr + sg * kSeg + l8) = xv[r];
    }
    const float s2 = rsqrtf(block_sum<NW>(ss, lane, wave, l2) * inv_n + eps);

#pragma unroll
    for (uint32_t r = 0; r < R; ++r) {
        const uint32_t sg = wave + r * NW;
        if (sg >= nseg) continue;
        const Gains g = kPre ? gw[kPre ? r : 0u] : gains(w, WF32, sg * kSeg + l8, wadd);
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = __uint_as_float(bf16_hi_rne(at(xv[r], j) * s2 * g.g[j]) & 0xFFFF0000u);
        r4d_fwht_part<8, 16>(v, (int)lane);
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) m = fmaxf(m, fabsf(v[j]));
        m = r4d_xor_max<16>(m);
        const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f, isc = 1.0f / sc;
        if ((lane & 15u) == 0u) s[(size_t)row * s_ld + sg * 2u + (lane >> 4)] = sc;
        *(nj_u2*)(q + (size_t)row * q_ld + sg * kSeg + l8) =
            nj_u2{ q8_pack4<true>(v[0], v[1], v[2], v[3], isc), q8_pack4<true>(v[4], v[5], v[6], v[7], isc) };
    }
    if (CH::on) r4d_chain_done();
}

enum { NJ_X = 0, NJ_RES, NJ_W, NJ_Q, NJ_S, NJ_Y, NJ_WP };
constexpr long long kMaxN = 26 * 256;   /* what either shape's waves hold */

}  // namespace

extern "C" int r4d_rad_rmsnorm_post_had_quant_i8g(const RadArgs* a, RadStream st) {
    const RadTensor *h = r4d_opt(a, NJ_X), *x = r4d_opt(a, NJ_RES), *w = r4d_opt(a, NJ_W),
                    *q = r4d_opt(a, NJ_Q), *s = r4d_opt(a, NJ_S), *wp = r4d_opt(a, NJ_WP);
    if (!h || !x || !w || !q || !s || !wp) return R4D_NO(RAD_E_INVAL);
    if (r4d_opt(a, NJ_Y)) return R4D_NO(RAD_E_UNSUPPORTED);
    if (h->dtype != RAD_BF16 || x->dtype != RAD_BF16 || q->dtype != RAD_I8 || s->dtype != RAD_F32 ||
        w->dtype != wp->dtype || (w->dtype != RAD_F32 && w->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);
    if (h->rank != 2 || x->rank != 2 || q->rank != 2 || s->rank != 2) return R4D_NO(RAD_E_SHAPE);
    const long long M = h->shape[0], n = h->shape[1];
    if (M < 1 || n < 256 || n % 256 || n > kMaxN || r4d_geti_or(a, "group", 128) != 128)
        return R4D_NO(RAD_E_SHAPE);
    if (x->shape[0] != M || x->shape[1] != n || q->shape[0] != M || q->shape[1] != n ||
        s->shape[0] != M || s->shape[1] != n / 128 || r4d_numel(w) != n || r4d_numel(wp) != n)
        return R4D_NO(RAD_E_SHAPE);
    const long long hp = r4d_row_pitch(h), xp = r4d_row_pitch(x), qp = r4d_row_pitch(q), sp = r4d_row_pitch(s);
    if (hp < n || xp < n || qp < n || sp < n / 128 || hp % 8 || xp % 8 || qp % 8) return R4D_NO(RAD_E_STRIDE);
    if (!r4d_aligned(h->data, 16) || !r4d_aligned(x->data, 16) || !r4d_aligned(q->data, 8) ||
        !r4d_aligned(w->data, 16) || !r4d_aligned(wp->data, 16))
        return R4D_NO(RAD_E_ALIGN);
    const float eps = (float)r4d_getf(a, "eps", 1e-6), peps = (float)r4d_getf(a, "post_eps", 1e-6),
                wadd = (float)r4d_getf(a, "wadd", 0.0);
    const bool f32 = w->dtype == RAD_F32, few = M <= 64;
    const bool ch = few && r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(M);
#define NJ_GO(NW, R, WF, CH_)                                                                    \
    R4D_EMIT(st, (norm_junction_kernel<NW, R, WF, CH_>), dim3((uint32_t)M), dim3(NW * kWave), 0,  \
             (const uint16_t*)h->data, (uint16_t*)x->data, (const void*)wp->data,                 \
             (const void*)w->data, (uint8_t*)q->data, (float*)s->data, (uint32_t)(n / 256),       \
             1.0f / (float)n, peps, eps, wadd, (uint32_t)hp, (uint32_t)xp, (uint32_t)qp, (uint32_t)sp)
#define NJ_WF(NW, R, CH_) (f32 ? NJ_GO(NW, R, true, CH_) : NJ_GO(NW, R, false, CH_))
    const int rc = ch ? NJ_WF(13u, 2u, r4dchain) : few ? NJ_WF(13u, 2u, R4dUnchained) : NJ_WF(2u, 13u, R4dUnchained);
#undef NJ_WF
#undef NJ_GO
    return rc == RAD_OK && hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}
