// Launch side of the 8-bit prefill attention (r4d_attn_prefill_h128_i8x2.h) for Muse Glimmer 1.5's
// layers: head_dim 128, 16 queries per KV head, i8 cache, full or sliding window.
//
// The i8 entries of attn_prefill_h128_gqa16 (r4d_attn_paged_gqa8.hip) and attn_window_h128_gqa16
// (r4d_attn_paged_window.hip) offer each launch here first and keep the ones this turns down: few
// rows (the KV split and the 16-bit kernels fill the card better), a non-causal launch, or a layout
// the kernel does not read.
//
// RADIANCE_R4D_PREFILL8=0 (read once a process) turns every launch down, for A/B runs.
// RADIANCE_R4D_VGAIN_LOG2=n sets the V gain (see below), RADIANCE_R4D_VSTAT=1 prints V's ranges.
#include "r4d.h"
#include "r4d_attn_args.h"
#include "r4d_emit.h"
#include "r4d_common.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "r4d_attn_prefill_h128_i8x2.h"

namespace {
constexpr int kNW = 16, kTILE = 64;
constexpr int kMinRows = 256;

int env_int(const char* name, int def, int lo, int hi) {
    const char* e = std::getenv(name);
    if (!e || !e[0]) return def;
    char* end = nullptr;
    const long v = std::strtol(e, &end, 10);
    if (*end || v < lo || v > hi) {
        std::fprintf(stderr, "[r4d] %s='%s' ignored: want %d..%d\n", name, e, lo, hi);
        return def;
    }
    return (int)v;
}

/* RADIANCE_R4D_VSTAT: V's absmax at 512 keys of each KV head for the first launches past 1024 keys,
 * sorted and printed after 190. The cache is not HIP's memory, so a kernel copies the scales out. */
constexpr int kStatN = 512, kStatL = 190;
float* g_stat = nullptr;
int    g_stat_n = 0, g_stat_win[kStatL];
__global__ void r4d_vstat_kernel(const R4DArgs a, float* out) {
    const int ctx = a.seqused_k[0], kk = (int)((long)threadIdx.x * ctx / kStatN), kvh = blockIdx.x;
    const int blk = a.block_table[kk / 16];
    const uint8_t* p = (const uint8_t*)a.kv + (size_t)(blk < 0 ? 0 : blk) * a.kv_block_stride
                     + (size_t)kvh * a.kv_head_stride + (size_t)(kk % 16) * 260 + 258;
    out[kvh * kStatN + threadIdx.x] = blk < 0 ? 0.0f : 127.0f * (float)*(const _Float16*)p;
}
void vstat_print() {
    for (int i = 0; i < g_stat_n; ++i) {
        float* v = g_stat + (size_t)i * 2 * kStatN;
        const float first = v[0];
        std::sort(v, v + 2 * kStatN);
        const float* q = std::upper_bound(v, v + 2 * kStatN, 0.0f);
        const size_t n = v + 2 * kStatN - q;
        if (n) std::fprintf(stderr, "[vstat] %d %s min %.3g median %.3g p99 %.3g max %.3g first %.3g\n", i,
                            g_stat_win[i] ? "win " : "full", q[0], q[n / 2], q[n * 99 / 100], q[n - 1], first);
    }
}
void vstat(const R4DArgs& r, int win, hipStream_t s) {
    static int calls = 0;
    if (++calls == 700) vstat_print();      // the host runs a few chunks ahead of the card
    if (g_stat_n >= kStatL || r.num_seqs != 1 || r.kv_heads != 2) return;
    if (!g_stat) {
        if (hipHostMalloc((void**)&g_stat, sizeof(float) * kStatL * 2 * kStatN, 0) != hipSuccess) return;
        std::memset(g_stat, 0, sizeof(float) * kStatL * 2 * kStatN);
    }
    g_stat_win[g_stat_n] = win;
    float* out = g_stat + (size_t)g_stat_n++ * 2 * kStatN;
    hipLaunchKernelGGL(r4d_vstat_kernel, dim3(2), dim3(kStatN), 0, s, r, out);
}
}  // namespace

// RAD_OK when launched, 1 when the launch is not this kernel's, else an error.
extern "C" int r4d_attn_prefill_i8x2_try(const RadArgs* a, RadStream s, int win) {
    static const int   on    = env_int("RADIANCE_R4D_PREFILL8", 1, 0, 1);
    static const float vgain = std::ldexp(1.0f, env_int("RADIANCE_R4D_VGAIN_LOG2", 2, -16, 16));
    static const int   stat  = env_int("RADIANCE_R4D_VSTAT", 0, 0, 1);
    if (!on) return 1;
    R4DArgs r;
    if (fill_paged_row(a, &r, 128, 260) != RAD_OK) return 1;   // the caller's own checks name it
    if (r.block_size != 16 || r.q_heads != 16 * r.kv_heads || !r.causal || r.causal_seq) return 1;
    if (win ? r.window <= 0 : r.window > 0) return 1;
    if (r4d_q_total(r) < kMinRows || r4d_q_total(r) < 128 * r.num_seqs) return 1;
    if (!rad_ptr_aligned(r.q, 16) || !rad_ptr_aligned(r.out, 16)) return 1;
    if (stat) vstat(r, win, (hipStream_t)s);
    const dim3 grid((r.q_len + 2 * kNW - 1) / (2 * kNW), r.kv_heads, r.num_seqs);
    if (win)
        hipLaunchKernelGGL((r4d_i8x2::r4d_attn_prefill_i8x2_kernel<kNW, kTILE, 1>), grid,
                           dim3(kNW * 32), 0, (hipStream_t)s, r, vgain);
    else
        hipLaunchKernelGGL((r4d_i8x2::r4d_attn_prefill_i8x2_kernel<kNW, kTILE, 0>), grid,
                           dim3(kNW * 32), 0, (hipStream_t)s, r, vgain);
    const hipError_t e = hipGetLastError();
    return e == hipSuccess ? RAD_OK : -100 - (int)e;
}
