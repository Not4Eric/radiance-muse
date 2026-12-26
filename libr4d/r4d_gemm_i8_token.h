// r4d_gemm_i8_token.h -- the int8 prefill GEMM with one activation scale a token, for r4d_gemm_iqr.hip's
// weights under one f32 scale a row (kRowF32). Included inside an anonymous namespace after kWave (32) and
// kBlock (128), with r4d_fp8_wmma.h's names in scope.
//
// The int8 prefill tile (r4d_gemm_8a8_prefill.h) folds its sums under the activation's scale every 128 K:
// sixteen VALU a tile beside eight WMMAs, which share the SIMD's issue, a second accumulator set, and the
// activation through LDS with a barrier every 64 K. Here the activation is first rescaled to one scale a
// token, the weight's block factors folded in, so the int32 sums run over the whole K and the only fold is
// at the store. With one accumulator set a wave holds 4 x 4 tiles, and both operands load straight into
// registers from a fragment layout whose every load is 512 contiguous bytes: no LDS, no barrier.
//
// The sums are exact for the rescaled codes (|sum| <= 127 * 127 * K < 2^31 to K = 133,000). The rescaling is
// the approximation: a step of (largest block's scale) / 127-of-its-peak instead of each block's own. The
// blocks are Hadamard-rotated, so a block's peak is some 3-4 of its rms, and the error stays near
// 1% * (largest block rms / mean block rms) of the output's rms.
//
// Measured on gfx1201 at 304 W, gate_up 39936 x 6656, decoded 3-bit values and Gaussian activations:
// 217 / 229 / 232 TFLOP/s at M 1024 / 1536 / 2048, the folding tile 172-193. Tiles 2 x 8 and 8 x 2 a wave
// are 4-8% slower, 8 waves a group and 4 or 7 waves a SIMD tie, 8 waves a SIMD spill (-33%).

// The layout: a 16-row tile's 64 K are 1 KiB as two halves of 32 K, sixteen bytes a lane: row lane % 16,
// K bytes 8 * (lane / 16) + { 0..7, 16..23 } of the half.
constexpr uint32_t kTkHalf = 512, kTkW = 4, kTkA = 4, kTkWaves = 4, kTkGW = 2;
constexpr uint32_t kTkBN = kTkGW * kTkW * 16, kTkBM = kTkWaves / kTkGW * kTkA * 16;
constexpr uint32_t kTkBands = 1024 / kTkBM;   // activation bands a raster group
constexpr uint32_t kRqWaves = 4;

// int8 rows under a scale a (token, 128 K) to one scale a token, the weight's block factors folded in.
__global__ __launch_bounds__(kRqWaves * kWave)
void i8_token_rescale(const int8_t* __restrict__ A, const float* __restrict__ Sa,
                      const float* __restrict__ Cf, uint8_t* __restrict__ out, float* __restrict__ So,
                      uint32_t M, uint32_t K, uint32_t a_ld, uint32_t sa_ld) {
    __shared__ float s_mx[kRqWaves * kWave];
    const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1), nkb = K / kBlock;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid / kWave);
    const uint32_t row = blockIdx.x * 16u + (lane & 15u);
    const bool live = row < M;
    const float* const sr = Sa + (size_t)(live ? row : 0u) * sa_ld;
    float mx = 0.0f;
    for (uint32_t kb = wave * 2u + (lane >> 4); kb < nkb; kb += kRqWaves * 2u)
        mx = fmaxf(mx, fabsf(sr[kb] * Cf[kb]));
    s_mx[tid] = mx;
    __syncthreads();
#pragma unroll
    for (uint32_t i = 0; i < kRqWaves * 2u; ++i) mx = fmaxf(mx, s_mx[i * 16u + (lane & 15u)]);
    if (tid < 16u && live) So[row] = mx;
    const float inv = live && mx > 0.0f ? 1.0f / mx : 0.0f;
    const int8_t* const ar = A + (size_t)(live ? row : 0u) * a_ld + (lane >> 4) * 8u;
    uint8_t* const o = out + (size_t)blockIdx.x * K * 16u + lane * 16u;
    for (uint32_t kb = wave; kb < nkb; kb += kRqWaves) {
        const float f = sr[kb] * Cf[kb] * inv;
        uint2 in[8];
#pragma unroll
        for (uint32_t i = 0; i < 8; ++i) in[i] = *(const uint2*)(ar + kb * kBlock + i * 16u);
#pragma unroll
        for (uint32_t h = 0; h < 4; ++h) {
            uint32_t w[4] = { in[2 * h].x, in[2 * h].y, in[2 * h + 1].x, in[2 * h + 1].y };
#pragma unroll
            for (uint32_t d = 0; d < 4; ++d) {
                uint32_t q = 0;
#pragma unroll
                for (uint32_t b = 0; b < 4; ++b) {
                    const float v = (float)((int32_t)(w[d] << (24u - 8u * b)) >> 24) * f;
                    const int32_t iv = max(-127, min(127, __float2int_rn(v)));
                    q |= ((uint32_t)iv & 255u) << (8u * b);
                }
                w[d] = q;
            }
            *(uint4*)(o + ((size_t)kb * 4u + h) * kTkHalf) = make_uint4(w[0], w[1], w[2], w[3]);
        }
    }
}

__device__ __forceinline__ i2v tk_frag(const uint4& v, uint32_t s) {
    i2v f;
    f[0] = (int)(s ? v.z : v.x);
    f[1] = (int)(s ? v.w : v.y);
    return f;
}

// Where the gated pass writes: silu(gate) * up, rotated (fwht128) and rounded to int8 under a scale a
// (token, 128 channels), as gated_had_quant_i8g writes it, and optionally the bf16 product before the rotation.
struct TkGated {
    int8_t* Q;
    float* S;
    uint16_t* Yb;
    uint32_t q_ld, s_ld, y_ld;
};

// The K loop: a wave's kTkW weight tiles `wp` against its kTkA activation tiles `ap`, int32 sums in `acc`.
__device__ __forceinline__ void tk_loop(const uint8_t* (&wp)[kTkW], const uint8_t* (&ap)[kTkA], uint32_t K,
                                        uint32_t lane, f8v (&acc)[kTkW][kTkA]) {
    const uint32_t lo = lane * 16u, nh = K / 32u;
    uint4 w0[kTkW], a0[kTkA], w1[kTkW], a1[kTkA];
#pragma unroll
    for (uint32_t i = 0; i < kTkW; ++i) {
        w0[i] = *(const uint4*)(wp[i] + lo);
#pragma unroll
        for (uint32_t j = 0; j < kTkA; ++j) acc[i][j] = acc_zero();
    }
#pragma unroll
    for (uint32_t j = 0; j < kTkA; ++j) a0[j] = *(const uint4*)(ap[j] + lo);
    auto step = [&](uint32_t h, uint4 (&wc)[kTkW], uint4 (&ac)[kTkA], uint4 (&wn)[kTkW],
                    uint4 (&an)[kTkA]) {
        const uint32_t o = min(h + 1u, nh - 1u) * kTkHalf;   // the last prefetch re-reads the last half
#pragma unroll
        for (uint32_t i = 0; i < kTkW; ++i) wn[i] = *(const uint4*)((wp[i] + o) + lo);
#pragma unroll
        for (uint32_t j = 0; j < kTkA; ++j) an[j] = *(const uint4*)((ap[j] + o) + lo);
#pragma unroll
        for (uint32_t s = 0; s < 2; ++s)
#pragma unroll
            for (uint32_t i = 0; i < kTkW; ++i)
#pragma unroll
                for (uint32_t j = 0; j < kTkA; ++j)
                    acc[i][j] = mma_i8(tk_frag(wc[i], s), tk_frag(ac[j], s), acc[i][j]);
        __builtin_amdgcn_sched_group_barrier(0x020, kTkW + kTkA, 0);       /* the next half's loads */
        __builtin_amdgcn_sched_group_barrier(0x008, 2 * kTkW * kTkA, 0);   /* WMMA */
        sched_barrier();
    };
    for (uint32_t h = 0; h < nh; h += 2u) {
        step(h, w0, a0, w1, a1);
        step(h + 1u, w1, a1, w0, a0);
    }
}

// Block `lin` of a slice's multiply: C[m][n] = Rs[n] * Sa[m] * sum_k W[n][k] A[m][k] for `n_rows` weight
// rows, a block 128 x 128 in kTkWaves waves; N is C's pitch. Activation bands in groups, the N sweep
// inside a group (gemm_8a8_prefill_body's order).
__device__ __forceinline__ void tk_multiply(uint32_t lin, const uint8_t* __restrict__ A,
                                            const float* __restrict__ Sa, const uint8_t* __restrict__ W,
                                            const float* __restrict__ Rs, uint16_t* __restrict__ C,
                                            uint32_t M, uint32_t K, uint32_t N, uint32_t n_rows) {
    const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1);
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid / kWave);
    const uint32_t mb = (M + kTkBM - 1u) / kTkBM, nb = n_rows / kTkBN;
    const uint32_t per = kTkBands * nb, first = (lin / per) * kTkBands, r = lin % per;
    const uint32_t gm = min(mb - first, kTkBands), bm = first + r % gm, bn = r / gm;
    const uint32_t wt = (bn * kTkGW + wave % kTkGW) * kTkW;
    const uint32_t at = (bm * (kTkWaves / kTkGW) + wave / kTkGW) * kTkA, mt = (M + 15u) / 16u;
    const size_t tb = (size_t)K * 16u;
    const uint8_t *wp[kTkW], *ap[kTkA];
#pragma unroll
    for (uint32_t i = 0; i < kTkW; ++i) wp[i] = W + (wt + i) * tb;
#pragma unroll
    for (uint32_t j = 0; j < kTkA; ++j) ap[j] = A + min(at + j, mt - 1u) * tb;
    f8v acc[kTkW][kTkA];
    tk_loop(wp, ap, K, lane, acc);
    const uint32_t r0 = acc_row(lane, 0);
    float rs[kTkW][8];
#pragma unroll
    for (uint32_t i = 0; i < kTkW; ++i)
#pragma unroll
        for (uint32_t t = 0; t < 8; t += 4u) {
            const float4 x = *(const float4*)(Rs + (wt + i) * 16u + r0 + t);
            rs[i][t] = x.x; rs[i][t + 1] = x.y; rs[i][t + 2] = x.z; rs[i][t + 3] = x.w;
        }
#pragma unroll
    for (uint32_t j = 0; j < kTkA; ++j) {
        const uint32_t col = (at + j) * 16u + frag_c(lane);
        if (col >= M) continue;
        const float s = Sa[col];
#pragma unroll
        for (uint32_t i = 0; i < kTkW; ++i) {
            float v[8];
#pragma unroll
            for (uint32_t t = 0; t < 8; ++t) v[t] = acc_i32(acc[i][j][t]) * (rs[i][t] * s);
            *(uint4*)(C + (size_t)col * N + (wt + i) * 16u + r0) =
                make_uint4(bf16x2_rne(v[0], v[1]), bf16x2_rne(v[2], v[3]), bf16x2_rne(v[4], v[5]),
                           bf16x2_rne(v[6], v[7]));
        }
    }
}

// Block `lin` of a gated slice: 128 channels x 128 tokens in eight waves, four across the channels and two
// across the tokens. A wave holds two gate tiles and the two up tiles of the same 32 channels, so the product
// is formed in place; a tile of tokens at a time then goes through `lds` ([32 tokens][128] bf16), and a wave
// a token rotates and rounds it. `W` holds the slice's gate rows, then its up rows, `n_ch` each; `Rs` and
// `Ru` are their scales, and `c0` the slice's first channel.
constexpr uint32_t kTkGWaves = 8, kTkGCW = 4;
constexpr uint32_t kTkGLds = 2u * 16u * kBlock * 2u;
__device__ __forceinline__ void tk_multiply_gated(uint32_t lin, uint8_t* lds, const uint8_t* __restrict__ A,
                                                  const float* __restrict__ Sa, const uint8_t* __restrict__ W,
                                                  const float* __restrict__ Rs, const float* __restrict__ Ru,
                                                  const TkGated& go, uint32_t c0, uint32_t M, uint32_t K,
                                                  uint32_t n_ch) {
    const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1);
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid / kWave);
    const uint32_t mb = (M + kTkBM - 1u) / kTkBM, nb = n_ch / kBlock;
    const uint32_t per = kTkBands * nb, first = (lin / per) * kTkBands, r = lin % per;
    const uint32_t gm = min(mb - first, kTkBands), bm = first + r % gm, bn = r / gm;
    const uint32_t cw = wave % kTkGCW, aw = wave / kTkGCW;
    const uint32_t ct = bn * 8u + cw * 2u;   // the wave's first channel tile in the slice
    const uint32_t at = (bm * 2u + aw) * kTkA, mt = (M + 15u) / 16u;
    const size_t tb = (size_t)K * 16u;
    const uint8_t *wp[kTkW], *ap[kTkA];
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        wp[i] = W + (ct + i) * tb;
        wp[2 + i] = W + (n_ch / 16u + ct + i) * tb;
    }
#pragma unroll
    for (uint32_t j = 0; j < kTkA; ++j) ap[j] = A + min(at + j, mt - 1u) * tb;
    f8v acc[kTkW][kTkA];
    tk_loop(wp, ap, K, lane, acc);
    const uint32_t r0 = acc_row(lane, 0);
    float rs[kTkW][8];
#pragma unroll
    for (uint32_t i = 0; i < kTkW; ++i)
#pragma unroll
        for (uint32_t t = 0; t < 8; t += 4u) {
            const float4 x = *(const float4*)((i < 2u ? Rs : Ru) + (ct + i % 2u) * 16u + r0 + t);
            rs[i][t] = x.x; rs[i][t + 1] = x.y; rs[i][t + 2] = x.z; rs[i][t + 3] = x.w;
        }
    uint16_t* const h = (uint16_t*)lds;   // [aw * 16 + token][128]
    const uint32_t g = c0 / kBlock + bn;
#pragma unroll
    for (uint32_t j = 0; j < kTkA; ++j) {
        const uint32_t col = (at + j) * 16u + frag_c(lane);
        const float s = col < M ? Sa[col] : 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < 2; ++i) {
            float v[8];
#pragma unroll
            for (uint32_t t = 0; t < 8; ++t) {
                const float gv = bf16_to_f32(f32_to_bf16(acc_i32(acc[i][j][t]) * (rs[i][t] * s)));
                const float uv = bf16_to_f32(f32_to_bf16(acc_i32(acc[2 + i][j][t]) * (rs[2 + i][t] * s)));
                v[t] = gv / (1.0f + expf(-gv)) * uv;
            }
            uint32_t* const d = (uint32_t*)(h + (aw * 16u + frag_c(lane)) * kBlock + (cw * 2u + i) * 16u + r0);
#pragma unroll
            for (uint32_t t = 0; t < 4; ++t) d[t] = bf16x2_rne(v[2 * t], v[2 * t + 1]);
        }
        __syncthreads();
#pragma unroll
        for (uint32_t q = 0; q < 4; ++q) {
            const uint32_t m0 = q * kTkGWaves + wave;   // this wave's token of the 32
            const uint32_t tok = ((bm * 2u + m0 / 16u) * kTkA + j) * 16u + m0 % 16u;
            if (tok >= M) continue;
            const uint32_t* const e = (const uint32_t*)(h + m0 * kBlock + lane * 4u);
            const uint32_t x = e[0], y = e[1];
            if (go.Yb) *(uint2*)(go.Yb + (size_t)tok * go.y_ld + g * kBlock + lane * 4u) = make_uint2(x, y);
            float v[4] = { __uint_as_float(x << 16), __uint_as_float(x & 0xFFFF0000u),
                           __uint_as_float(y << 16), __uint_as_float(y & 0xFFFF0000u) };
            r4d_fwht_wave<128>(v, (int)lane);
            const float mx = r4d_wave_max(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
            const float sc = mx > 0.0f ? mx * (1.0f / q8_top<true>()) : 1.0f;
            if (lane == 0) go.S[(size_t)tok * go.s_ld + g] = sc;
            *(uint32_t*)(go.Q + (size_t)tok * go.q_ld + g * kBlock + lane * 4u) =
                q8_pack4<true>(v[0], v[1], v[2], v[3], 1.0f / sc);
        }
        __syncthreads();
    }
}

// ---- the weight's decode, and the whole GEMM --------------------------------------------------------

// One 16-row weight tile `rt` decoded into `out`, by `nw` waves of which this is `wave`. HALVES: the layout
// above, else the folding tile's (r4d_gemm_8a8_prefill.h).
template <class F, bool HALVES>
__device__ __forceinline__ void iqr_decode_tile(const Ctx& c, uint8_t* tr, uint32_t rt, uint8_t* out,
                                                uint32_t wave, uint32_t nw, uint32_t lane, uint32_t A,
                                                uint32_t Bc) {
    using D = Dec<F>;
    typename D::Raw cur = D::fetch(c, rt, wave, lane, wave < c.nkb), nxt = cur;
    for (uint32_t kb = wave; kb < c.nkb; kb += nw) {
        if (kb + nw < c.nkb) nxt = D::fetch(c, rt, kb + nw, lane, true);
        uint32_t w[16];
        if constexpr (F::KIND == kTrellisMad && F::LRB == 0) {
            D::rows_mad(cur, A, Bc, w);
        } else {
            D::rows(cur, c, rb_ratio<F>(c, rt * 16u + (lane & 15u), kb), w);
            D::unzero(c, rt, kb, w);
        }
        cur = nxt;
        Stage8 s8[2];
        frag(w, tr, lane, s8);
#pragma unroll
        for (uint32_t h = 0; h < 2; ++h) {
            uint8_t* const d = out + (size_t)(2u * kb + h) * kTileBytes + lane * (HALVES ? 16u : kLaneBytes);
            *(uint4*)d = s8[h].v;
            *(uint4*)(d + (HALVES ? kTkHalf : 16u)) = s8[h].w;
        }
    }
}

// Blocks 0 .. half - 1 decode tiles rt0 .., the rest tiles rt1 .. (gated: gate rows, up rows).
constexpr uint32_t kDecWaves = 4;
template <class F, bool HALVES>
__global__ __launch_bounds__(kDecWaves * kWave) R4D_WAVES(12)
void iqr_decode_kernel(Ctx c, uint8_t* __restrict__ out, uint16_t* __restrict__ sc, uint32_t rt0,
                       uint32_t rt1, uint32_t half) {
    __shared__ __attribute__((aligned(16))) uint8_t s_tr[kDecWaves * kTrBytes];
    const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1), b = blockIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid / kWave);
    const uint32_t rt = b < half ? rt0 + b : rt1 + (b - half);
    uint32_t A = 0, Bc = 0;
    if constexpr (F::KIND == kTrellisMad) {
        Dec<F>::mad_ab(c, A, Bc);
    }
    if constexpr (F::KIND != kTrellisMad || F::LRB != 0) {
        __shared__ __attribute__((aligned(16))) int8_t s_tab[Dec<F>::kTab];
        c.tab = s_tab;
        Dec<F>::stage(s_tab, c, tid, kDecWaves * kWave);
        __syncthreads();
    }
    iqr_decode_tile<F, HALVES>(c, s_tr + wave * kTrBytes, rt, out + (size_t)b * c.nkb * kBlock * 16u, wave,
                               kDecWaves, lane, A, Bc);
    /* The slice's fold scales, for the forms whose scale buffer is not already the folding tile's. */
    if (sc)
        for (uint32_t i = tid; i < 16u * c.nkb; i += kDecWaves * kWave)
            sc[(size_t)b * c.nkb * 16u + i] = (uint16_t)fold_scale<F>(c, rt * 16u + i % 16u, i / 16u);
}

__global__ __launch_bounds__(kTkWaves * kWave) R4D_WAVES(6)
void gemm_i8_token(const uint8_t* __restrict__ A, const float* __restrict__ Sa,
                   const uint8_t* __restrict__ W, const float* __restrict__ Rs, uint16_t* __restrict__ C,
                   uint32_t M, uint32_t K, uint32_t N, uint32_t n_rows) {
    tk_multiply(blockIdx.x, A, Sa, W, Rs, C, M, K, N, n_rows);
}
__global__ __launch_bounds__(kTkGWaves * kWave) R4D_WAVES(6)
void gemm_i8_token_gated(const uint8_t* __restrict__ A, const float* __restrict__ Sa,
                         const uint8_t* __restrict__ W, const float* __restrict__ Rs,
                         const float* __restrict__ Ru, TkGated go, uint32_t c0, uint32_t M, uint32_t K,
                         uint32_t n_ch) {
    __shared__ __attribute__((aligned(16))) uint8_t s_h[kTkGLds];
    tk_multiply_gated(blockIdx.x, s_h, A, Sa, W, Rs, Ru, go, c0, M, K, n_ch);
}

// Rows a slice: the weight cut into equal counts of `unit` rows, each slice at most `mib`.
inline long long tk_slice_rows(long long N, long long K, long long mib, long long unit) {
    const long long units = N / unit, fit = std::max(1ll, (mib << 20) / (unit * K));
    const long long n = (units + fit - 1) / fit;
    return (units + n - 1) / n * unit;
}
inline long long tk_al(long long b) { return (b + 255) & ~255ll; }
// The rescaled activation and its token scales.
inline long long tk_act_bytes(long long M, long long K) { return tk_al((M + 15) / 16 * 16 * K) + tk_al(M * 4); }

// A kRowF32 weight's whole GEMM over a [M][K] int8 activation: into `C` ([M][N] bf16), or with `go` the
// gated fold over N / 2 channels, the weight's gate rows then its up rows. `scratch` is a slice and
// tk_act_bytes. Decoding a slice beside the multiply of the one before it, in one launch, is slower (gate_up
// 3.20 ms against 2.87 at M 1024, down 1.98 against 1.51): the two evict each other's cache.
template <class F>
int tk_run(RadStream stream, const Ctx& c, const int8_t* A, const float* Sa, uint32_t a_ld, uint32_t sa_ld,
           const float* Rs, const float* Cf, uint16_t* C, const TkGated* go, uint8_t* scratch, long long mib,
           long long M, long long N, long long K) {
    const long long dv = go ? 2 : 1, n = N / dv, rows = tk_slice_rows(N, K, mib, 128 * dv) / dv;
    uint8_t* const a8 = scratch + tk_al(rows * dv * K);
    float* const as = (float*)(a8 + tk_al((M + 15) / 16 * 16 * K));
    const uint32_t bands = (uint32_t)((M + kTkBM - 1) / kTkBM), m = (uint32_t)M, k = (uint32_t)K;
    int rc = R4D_EMIT(stream, i8_token_rescale, dim3((uint32_t)((M + 15) / 16)), dim3(kRqWaves * kWave), 0, A,
                      Sa, Cf, a8, as, m, k, a_ld, sa_ld);
    for (long long n0 = 0; rc == RAD_OK && n0 < n; n0 += rows) {
        const uint32_t nr = (uint32_t)std::min(rows, n - n0);
        rc = R4D_EMIT(stream, (iqr_decode_kernel<F, true>), dim3((uint32_t)(nr * dv / 16)),
                      dim3(kDecWaves * kWave), 0, c, scratch, (uint16_t*)nullptr, (uint32_t)(n0 / 16),
                      (uint32_t)((n + n0) / 16), nr / 16u);
        if (rc != RAD_OK) break;
        if (go)
            rc = R4D_EMIT(stream, gemm_i8_token_gated, dim3(bands * (nr / kBlock)), dim3(kTkGWaves * kWave), 0,
                          a8, as, scratch, Rs + n0, Rs + n + n0, *go, (uint32_t)n0, m, k, nr);
        else
            rc = R4D_EMIT(stream, gemm_i8_token, dim3(bands * (nr / kTkBN)), dim3(kTkWaves * kWave), 0, a8, as,
                          scratch, Rs + n0, C + n0, m, k, (uint32_t)N, nr);
    }
    return rc;
}
