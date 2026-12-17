// models/qwen4/kernels/qwen4_mhc.hip — Qwen4 4-stream manifold hyper-connections (mHC, §3.3), gfx1201 wave32.
//
//   enter : h[t, s, :] = x[t, :]
//   read  : hn = hc_norm(h) (FP32, per-stream w[s*H + c], `launch_zero_centered_rmsnorm`, weight_groups = hc), d = silu((W_down hn) / hc),
//           a = sigmoid(W_up d), x = mean_s(a[s] * hn[s]) -> BF16; inj = 2 sigmoid((W_inj hn) / hc) -> F32
//   write : h = bf16(h + inj[s] * y)  (in place)
//   mixer : read without inj (exit `hyper_connection_mixer`, use_combine = False)
//
// Clean multi-kernel form with a tiny FP32 workspace (hn, d).
//   Class X (rows_exact == true, this TU is IEEE-strict, decode / verify / MTP):
//     k_hc_down_x   : one 256-thread block per PAIR of output rows (W_down rows, then W_inj rows), K split over 8 waves
//                     with both weight rows held in registers (each hn chunk loaded once for the pair); loops over
//                     <= 16 tokens (weight reuse at B = 4..16). Per (row, token): fixed per-thread chunk order, wave32
//                     butterfly, wave-ascending LDS merge -> independent of T. K == NIT * 2048 (8192) is specialized.
//     k_hc_down_x_t1: T == 1 (c = 1 decode): one row per block, chunks streamed (no register-resident row), the exact
//                     per-row arithmetic of k_hc_down_x (bit-identical).
//     k_hc_up_mix_x : one wave per PAIR of hidden indices, the 2 x hc W_up rows register-resident, loops over <= 16
//                     tokens; per index the arithmetic of the reference k_hc_up_mix (bit-identical, independent of T).
//     The reference one-wave-per-row kernels (k_hc_down / k_hc_up_mix) remain the fallback for unusual dims.
//   Class F (prefill, launch_hc_read_f / launch_hc_mixer_f; T >= 16, hc == 4, hc*H and lowrank % 16 == 0; also
//     `hc_i8` WMMA for T in [9, 16] controlled by MAGNETO_Q4_HC_I8_WMMA / MAGNETO_Q4_HC_I8_WMMA_HILO). The BF16
//     Class F paths split the FP32 activations into hi = bf16(v), lo = bf16(v - hi) and run hi.W^T + lo.W^T against
//     the exact BF16 weights with F32 accumulation (~16 mantissa bits, ~1e-5 rel_l2 vs FP64); inj is an exact F32 x
//     `hi` + `lo` BF16 dot; the INT8 shadow WMMA path (`hc_i8`) defaults to `MAGNETO_Q4_HC_I8_WMMA_HILO=1`
//     (`0` switches to hi-only).
//     Fused WMMA (H == 2048, lowrank <= 256, 16 B aligned views): k_hc_norm_down_wmma_f (norm + split + W_down WMMA +
//     silu, inj fused) -> k_hc_up_mix_wmma_f (W_up WMMA + sigmoid * hn mean); only r_inv [T, 4] and d [T, lowrank]
//     F32 touch memory. For T >= 32 (MAGNETO_Q4_MHC_BM32, default 1; MAGNETO_Q4_MHC_BM64=0 also disables) the same two kernels
//     run with 32-token blocks (k_hc_norm_down_wmma_f_bm32 / k_hc_up_mix_wmma_f_bm32: every W tile feeds 2 token
//     tiles; bitwise equal outputs).
//     T == 1 decode (Class X, fused norm + down): MAGNETO_Q4_HC_T1_VEC16 (default 1) = uint4 (16B) 2-row fused
//     norm+down + 16B up+mix (matching T >= 2 k_hc_down_x_i8_vec16 / k_hc_up_mix_x_i8 -> 0-bit-diff rows_exact);
//     VEC16=0 falls back to MAGNETO_Q4_HC_T1_MULTI (default 1) = 4 weight rows per block
//     (k_hc_norm_down_x_i8_t1_multi, bit-identical per row to k_hc_norm_down_x_i8_t1).
//     T <= 16 fused write + read (launch_hc_write_read, MAGNETO_Q4_HC_FUSE_WRITE_NORM = 0 | 1 | 2, default 1):
//     1 = [12-7] split: k_hc_write_norm_x (hc_write in place + RMSNorm ONCE, grid (4 streams, T)) -> the unfused
//         vec16 down -> the unfused vec16 up + mix (3 launches at any T; unfused is 4 at T >= 2).
//     2 = [12-3] legacy (A/B only, measured loss at T = 8): k_hc_write_norm_down_x_i8 (hc_write + RMSNorm + down in
//         the vec16 order redone by all 130 blocks, residual / gains staged) -> vec16 up + mix with kCommit.
//     Both are 0-bit-diff vs launch_hc_write + launch_hc_read.
//     [12-8] Native EXL3-INT8 `int8_w32` mix weights (HcWeights::w_{down,up}_q + F16 group-32 scales;
//     MAGNETO_Q4_HC_INT8_DIRECT, default 1): Class X at ANY T runs k_hc_norm_w32_x ([write +] RMSNorm + 16-bit
//     activation quantization, once) -> k_hc_down_w32 -> k_hc_up_mix_w32 (`v_dot4_i32_iu8` integer dots per 32-column
//     group, FP32 scales / gates) on the checkpoint's own bytes; 3 launches, rows_exact. Modules without native
//     tensors keep the paths above bit for bit; their unfused collapse computes hn with the 16 B-vectorized
//     k_hc_norm_w32_x<0, false> instead of k_rmsnorm (MAGNETO_Q4_HC_NORM_X, default 1; 0-bit-diff).
//     MAGNETO_Q4_HC_QUANT_Q8=1 (opt-in, lossy) makes the graph quantize those modules to int8_w32 at load.
//     Otherwise hipBLASLt: two BF16 -> F32 GEMMs per projection into ONE F32 buffer (alpha = 1;
//     beta = 0, then 1) with SIMT elementwise glue (norm + split [+ inj], silu + split, sigmoid * hn mean epilogue).
//     [P13-W3] MAGNETO_Q4_HC_WMMA_EXACT: Class X (16-token groups; and Class F-i8 at T in [9, 16]) with the INT8 shadows
//     runs ONE rows_exact WMMA sequence: [norm ->] k_hc_down_x_i8_wmma_sk16_p1 (16 K-splits x (16 rows [+ inj]) x 4
//     waves, W_down read once for all T; [P14-W2] the last split block of each tile does the ascending split sum, exact
//     silu / gains -- the former _p2 launch) -> k_hc_up_mix_x_i8_wmma_sk16 (weights preloaded, 16 K-steps, exact
//     sigmoid). The reduction order is independent of T and of the token column (0-bit-diff within the WMMA range,
//     Class X == Class F-i8), shared by hc_collapse, hc_write_collapse (modes 1 and 2) and hc_collapse_f_i8_wmma through
//     hc_wmma_x_launch. Modes ([P14b]): default "0" = the vec16 SIMT dispatch above (rows_exact across all T) and the
//     old 4-split Class F-i8 kernels; opt-in "1" = every T incl. T == 1 (rows_exact across all T); opt-in "2" = T >= 2
//     only (T == 1 keeps the fused SIMT vec16 path, so a T == 1 row is NOT bit-identical to the same row of a T >= 2
//     launch). Not bit-identical to the SIMT / BF16 paths (different, fixed order).
//     [P15-W2] MAGNETO_Q4_HC_MT8 (default 1) inside the mode-0 vec16 mtile dispatch: T = 2..16 plain collapse fuses the
//     norm into the down launch (k_hc_norm_down_x_i8_mt_vec16: per-wave exact inv_rms replay of the 256-thread order, hn
//     formed on the fly from the BF16 residual, block (0, y) stores hn), every T >= 2 down runs 4-token register batches
//     (k_hc_down_x_i8_mt8_vec16), up + mix stages dws through ONE 4 KiB 4-token stage (k_hc_up_mix_x_i8_mt_lds4_vec16).
//     0-bit-diff vs MT8 = 0 and rows_exact across all T.
//     [P15-W2b] MAGNETO_Q4_HC_MT_OPT (default 1; 0 = the stage-1 kernels above) at T <= 16: T >= 2 down runs the
//     activation-stationary k_hc_down_x_i8_opt_vec16 (2-token hn tile in registers, W_down rows streamed, grid
//     (lowrank / rpb + 1, ceil(T / 2)) instead of 65 x 1), up + mix at every T <= 16 runs k_hc_up_mix_x_i8_rd4_vec16 (8
//     columns x 4 tokens per 4-wave WG, dws read straight from global: no LDS, no barrier), and k_hc_write_norm_x loads
//     norm_w up front. 0-bit-diff vs MT_OPT = 0 (same per-(row, token) instruction and reduction order). MT_OPT takes
//     precedence over MT8 for those launches: the pre-P15 kernels at T <= 16 need MT8 = 0 AND MT_OPT = 0.
//     [P16-W15] MAGNETO_Q4_HC_DEC_W15 (default 1; "0" = the W12 / W10 dispatch) at T = 2..16: launch_down_x_i8 runs
//     k_hc_down_x_i8_wide16_w15 (64 WGs, W_down read once for all <= 16 tokens, W_inj folded into WGs 0..3) and
//     launch_up_mix_x_i8<4> runs k_hc_up_mix_x_i8_rd16_w15 (W_up pre-unpacked once to exact BF16 pairs). 0-bit-diff, rows_exact.
//     [P20-W1] MAGNETO_Q4_HC_DOWN_WMMA_P20 / MAGNETO_Q4_HC_UP_WMMA_P20 (default 1) at T = 1..16 (production geometry, INT8 shadows):
//     k_hc_down_x_wmma_i8_p20 + k_hc_down_reduce_p20 and k_hc_up_mix_x_wmma_i8_p20 (iu8 WMMA over per-(token, 128-chunk) / per-token
//     INT8 activations, the prefill W16 quantizers) replace the SIMT vec16 dispatch for EVERY T = 1..16 entry point (the fused SIMT
//     norm + down kernels are bypassed): rows_exact across T = 1..16, NOT bit-identical to the SIMT kernels (inj is: legacy arithmetic).
//     [P24] MAGNETO_Q4_MHC_DEC_I8_P24 (default 1, see qwen4_mhc.hpp) at T = 1..16: per-(token, 128-chunk) INT8 activations x the INT8
//     shadows on v_dot4_i32_iu8 (T = 1: k_hc_down_x_i8_sdot4_t1_p24 / k_hc_up_mix_x_i8_sdot4_t1_p24) and iu8 WMMA (T = 2..16:
//     k_hc_down_x_i8_wmma_p24 / k_hc_up_mix_x_i8_wmma_p24), ONE launch each, the same quantizer / fold / mix order on both: rows_exact
//     across T = 1..16, inj bit-identical to the SIMT kernels, dws / x within the activation quantization. MAGNETO_Q4_MHC_PF_BM128_P24
//     (default 1): the Class F W16 INT8 down at hc_variant_tokens(T) >= 1024 runs the BM = 128 k_hc_norm_down_wmma_i8_bm128_p24
//     (0-bit-diff vs BM = 32 / 64 / P21).
// Grids avoid the 2048*k +- 64 wave stall windows (detail::moe_grid_avoid_stall; padding blocks exit block-uniformly
// before any barrier). No kernel holds a dynamically indexed private array (PRIV = 0).

#include "qwen4_kernels.hpp"
#include "qwen4_mhc.hpp"

#include "common.cuh"

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>

// [P21] Occupancy of the P21 kernels uses ONLY the standard `__launch_bounds__(maxThreadsPerBlock, N)` convention of this repo (no
// target-specific register attributes). In HIP the second argument becomes amdgpu_waves_per_eu (see qwen4_gdn.hip), i.e. the
// requested minimum waves per SIMD: (kThreads = 256, 2) only asks for 2 waves / SIMD (k_hc_down_x_i8_wide_p18 is (kThreads, 2) and was
// measured at 176 VGPRs), whereas (kThreads, 4) asks for 4 waves / SIMD = 2 WGs / WGP (<= 128 VGPRs). The 512-thread
// k_hc_norm_down_wmma_i8_p21 uses (512, 4): 16 waves = 4 waves / SIMD in ONE WG / WGP, the same request a 512-thread block implies
// (never more than it can satisfy). Every P21 kernel is built so its natural live set fits <= 128 VGPRs by construction (no spill:
// PRIV = VSP = SSP = 0); the tatooine ISA audit must confirm the VGPR counts and zero spills.

namespace magneto::qwen4 {
namespace {

using kernels::bf2f;
using kernels::bf_hi;
using kernels::bf_lo;
using kernels::bf_pack2;
using kernels::f2bf_rne;
using kernels::group16_sum;
using kernels::group8_sum;
using kernels::wave32_sum;

constexpr uint32_t kWaves     = 8u;
constexpr uint32_t kThreads   = kWaves * 32u;
constexpr uint32_t kUpWaves   = 4u;
constexpr uint32_t kUpThreads = kUpWaves * 32u;
constexpr uint32_t kXTokens   = 16u;  // tokens per Class X block (weight reuse)
// [P14-W2] Last-split election counters of the WMMA-exact p1 (+ fused p2): U32 done[kHcDoneSlots] in a 256 B slice of
// the caller's workspace (kQ4HcDoneBytes, see hc_workspace_bytes / hc_class_f_workspace_bytes). Index = row tile.
constexpr uint32_t kHcDoneSlots = kQ4HcDoneBytes / 4u;  // 64
static_assert(kHcDoneSlots <= kThreads, "one norm thread zeroes one done slot");

// Zeroes the done slice from block (0, 0) of the norm launch that precedes p1 on the stream (`done` == nullptr: no-op).
// The slice lives at a T-dependent workspace offset that other launches (other T, Class F prefill, native w32) overwrite
// with data, so the winner's reset alone cannot guarantee zero counters at the next p1; this makes every sequence
// self-contained without an extra launch or memset node.
__device__ __forceinline__ void hc_zero_done(uint32_t* done, uint32_t s, uint32_t t, uint32_t tid) {
    if (done != nullptr && s == 0u && t == 0u && tid < kHcDoneSlots) done[tid] = 0u;
}

__device__ __forceinline__ void q4_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float sigmoid_f32(float v) { return 1.0f / (1.0f + expf(-v)); }
__device__ __forceinline__ float silu_f32(float v) { return v / (1.0f + expf(-v)); }

// Class F (prefill, hipBLASLt-backed) ONLY: this TU is IEEE-strict, where expf and `1 / x` expand to long software
// sequences. Hardware v_exp_f32 / v_rcp_f32 (~1 ulp each, same form as inkling2 moe_mxfp8.hip) keep ~1e-6 relative
// accuracy. Saturation: v -> -inf: exp2(+inf) = +inf, rcp(+inf) = 0 (silu -> -0, as v / (1 + inf)); v -> +inf:
// exp2(-inf) = 0, rcp(1) = 1; arguments below -126 flush to 0 (1 + 0 = 1); NaN propagates. The Class X (rows_exact)
// kernels and the inj sigmoid keep the strict sigmoid_f32 / silu_f32 above.
__device__ __forceinline__ float sigmoid_f32_fast(float v) {
    const float arg = -1.4426950408889634f * v;
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    float e, r;
    asm("v_exp_f32 %0, %1" : "=v"(e) : "v"(arg));
    asm("v_rcp_f32 %0, %1" : "=v"(r) : "v"(1.0f + e));
    return r;
#else
    return 1.0f / (1.0f + exp2f(arg));
#endif
}
__device__ __forceinline__ float silu_f32_fast(float v) { return v * sigmoid_f32_fast(v); }

// Per-lane partial of (BF16 row w) . (F32 vector x) over [0, len), lane-strided by 8 elements x 32 lanes.
__device__ __forceinline__ float lane_dot_bf16_f32(const uint16_t* __restrict__ w, const float* __restrict__ x,
                                                   uint32_t len, uint32_t lane) {
    float a = 0.0f;
    for (uint32_t c = lane * 8u; c < len; c += 256u) {
        const uint4  wv = *reinterpret_cast<const uint4*>(w + c);
        const float4 x0 = *reinterpret_cast<const float4*>(x + c);
        const float4 x1 = *reinterpret_cast<const float4*>(x + c + 4u);
        a = fmaf(bf_lo(wv.x), x0.x, a);
        a = fmaf(bf_hi(wv.x), x0.y, a);
        a = fmaf(bf_lo(wv.y), x0.z, a);
        a = fmaf(bf_hi(wv.y), x0.w, a);
        a = fmaf(bf_lo(wv.z), x1.x, a);
        a = fmaf(bf_hi(wv.z), x1.y, a);
        a = fmaf(bf_lo(wv.w), x1.z, a);
        a = fmaf(bf_hi(wv.w), x1.w, a);
    }
    return a;
}

// enter: thread -> one element of h.
__global__ __launch_bounds__(256) void k_hc_enter(const uint16_t* __restrict__ x, uint16_t* __restrict__ h,
                                                  uint32_t num_tokens, uint32_t hidden, uint32_t hc) {
    const uint64_t n      = uint64_t(num_tokens) * hc * hidden;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint64_t t = i / (uint64_t(hc) * hidden);
        const uint64_t d = i % hidden;
        h[i] = x[t * hidden + d];
    }
}

// down (+ inj): grid (ceil(rows / 8), T), rows = lowrank (+ hc). wave -> row r.
//   r <  lowrank : dws[t, r]           = silu((W_down[r] . hn[t]) / hc)
//   r >= lowrank : inj[t, r - lowrank] = 2 sigmoid((W_inj[r - lowrank] . hn[t]) / hc)
__global__ __launch_bounds__(kThreads) void k_hc_down(const float* __restrict__ hn,
                                                      const uint16_t* __restrict__ w_down,
                                                      const uint16_t* __restrict__ w_inj,
                                                      float* __restrict__ dws, float* __restrict__ inj,
                                                      uint32_t hidden, uint32_t hc, uint32_t lowrank,
                                                      uint32_t rows) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r    = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const uint32_t t    = blockIdx.y;
    if (r >= rows) return;
    const uint32_t  K    = hc * hidden;
    const float*    xr   = hn + uint64_t(t) * K;
    const uint16_t* wrow = (r < lowrank) ? (w_down + uint64_t(r) * K) : (w_inj + uint64_t(r - lowrank) * K);
    const float     dot  = wave32_sum(lane_dot_bf16_f32(wrow, xr, K, lane));
    if (lane != 0u) return;
    const float z = dot / float(hc);
    if (r < lowrank) {
        dws[uint64_t(t) * lowrank + r] = silu_f32(z);
    } else {
        inj[uint64_t(t) * hc + (r - lowrank)] = 2.0f * sigmoid_f32(z);
    }
}

// up + mix: grid (ceil(H / 8), T); wave -> hidden index d.
//   x[t, d] = bf16( (sum_s sigmoid(W_up[s*H + d] . dws[t]) * hn[t, s*H + d]) / hc )
__global__ __launch_bounds__(kThreads) void k_hc_up_mix(const float* __restrict__ hn, const float* __restrict__ dws,
                                                        const uint16_t* __restrict__ w_up,
                                                        uint16_t* __restrict__ x_out,
                                                        uint32_t hidden, uint32_t hc, uint32_t lowrank) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t d    = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const uint32_t t    = blockIdx.y;
    if (d >= hidden) return;
    const float* dr  = dws + uint64_t(t) * lowrank;
    const float* hnr = hn + uint64_t(t) * hc * hidden;
    float acc = 0.0f;
    for (uint32_t s = 0u; s < hc; ++s) {
        const uint32_t row = s * hidden + d;
        const float    a   = sigmoid_f32(wave32_sum(lane_dot_bf16_f32(w_up + uint64_t(row) * lowrank, dr, lowrank, lane)));
        acc = fmaf(a, hnr[row], acc);
    }
    if (lane == 0u) x_out[uint64_t(t) * hidden + d] = f2bf_rne(acc / float(hc));
}

// 8 INT8 (uint2) . 8 F32 (two float4), fixed ascending fmaf chain into `a`.
__device__ __forceinline__ float dot8_i8(uint2 wv, float4 x0, float4 x1, float a) {
    const int32_t w0 = static_cast<int32_t>(wv.x);
    const int32_t w1 = static_cast<int32_t>(wv.y);
    a = fmaf(static_cast<float>(static_cast<int8_t>(w0)),        x0.x, a);
    a = fmaf(static_cast<float>(static_cast<int8_t>(w0 >> 8)),   x0.y, a);
    a = fmaf(static_cast<float>(static_cast<int8_t>(w0 >> 16)),  x0.z, a);
    a = fmaf(static_cast<float>(static_cast<int8_t>(w0 >> 24)),  x0.w, a);
    a = fmaf(static_cast<float>(static_cast<int8_t>(w1)),        x1.x, a);
    a = fmaf(static_cast<float>(static_cast<int8_t>(w1 >> 8)),   x1.y, a);
    a = fmaf(static_cast<float>(static_cast<int8_t>(w1 >> 16)),  x1.z, a);
    a = fmaf(static_cast<float>(static_cast<int8_t>(w1 >> 24)),  x1.w, a);
    return a;
}

// 16 INT8 (uint4) . 16 F32 (four float4), ascending fmaf chain into `a`.
__device__ __forceinline__ float dot16_i8(uint4 wv, float4 x0, float4 x1, float4 x2, float4 x3, float a) {
    a = dot8_i8(make_uint2(wv.x, wv.y), x0, x1, a);
    a = dot8_i8(make_uint2(wv.z, wv.w), x2, x3, a);
    return a;
}

__device__ __forceinline__ int32_t quant_i8_sym(float v) {
    int32_t q = __float2int_rn(v);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return q;
}

// Per-row symmetric INT8 quantizer: 1 wave per row (`cols` multiple of 8).
__global__ __launch_bounds__(kThreads) void k_hc_quantize_i8(const uint16_t* __restrict__ w_bf16,
                                                             int8_t* __restrict__ w_i8,
                                                             float* __restrict__ w_scale,
                                                             uint32_t rows, uint32_t cols) {
    const uint32_t r = blockIdx.x * kWaves + (threadIdx.x >> 5);
    if (r >= rows) return;  // wave-uniform; no barriers
    const uint32_t  lane = threadIdx.x & 31u;
    const uint16_t* wrow = w_bf16 + uint64_t(r) * cols;
    int8_t*         orow = w_i8 + uint64_t(r) * cols;

    float amax = 0.0f;
    for (uint32_t c = lane * 8u; c < cols; c += 256u) {
        const uint4 wv = *reinterpret_cast<const uint4*>(wrow + c);
        amax = fmaxf(amax, fabsf(bf_lo(wv.x)));
        amax = fmaxf(amax, fabsf(bf_hi(wv.x)));
        amax = fmaxf(amax, fabsf(bf_lo(wv.y)));
        amax = fmaxf(amax, fabsf(bf_hi(wv.y)));
        amax = fmaxf(amax, fabsf(bf_lo(wv.z)));
        amax = fmaxf(amax, fabsf(bf_hi(wv.z)));
        amax = fmaxf(amax, fabsf(bf_lo(wv.w)));
        amax = fmaxf(amax, fabsf(bf_hi(wv.w)));
    }
#pragma unroll
    for (uint32_t off = 16u; off >= 1u; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));

    const float scale = amax / 127.0f;
    const float inv   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0u) w_scale[r] = scale;

    for (uint32_t c = lane * 8u; c < cols; c += 256u) {
        const uint4 wv = *reinterpret_cast<const uint4*>(wrow + c);
        const uint32_t q0 = (uint32_t(quant_i8_sym(bf_lo(wv.x) * inv) & 0xFF)) |
                            (uint32_t(quant_i8_sym(bf_hi(wv.x) * inv) & 0xFF) << 8) |
                            (uint32_t(quant_i8_sym(bf_lo(wv.y) * inv) & 0xFF) << 16) |
                            (uint32_t(quant_i8_sym(bf_hi(wv.y) * inv) & 0xFF) << 24);
        const uint32_t q1 = (uint32_t(quant_i8_sym(bf_lo(wv.z) * inv) & 0xFF)) |
                            (uint32_t(quant_i8_sym(bf_hi(wv.z) * inv) & 0xFF) << 8) |
                            (uint32_t(quant_i8_sym(bf_lo(wv.w) * inv) & 0xFF) << 16) |
                            (uint32_t(quant_i8_sym(bf_hi(wv.w) * inv) & 0xFF) << 24);
        *reinterpret_cast<uint2*>(orow + c) = make_uint2(q0, q1);
    }
}

// 8 BF16 (uint4) . 8 F32 (two float4), fixed ascending fmaf chain into `a`.
__device__ __forceinline__ float dot8(uint4 wv, float4 x0, float4 x1, float a) {
    a = fmaf(bf_lo(wv.x), x0.x, a);
    a = fmaf(bf_hi(wv.x), x0.y, a);
    a = fmaf(bf_lo(wv.y), x0.z, a);
    a = fmaf(bf_hi(wv.y), x0.w, a);
    a = fmaf(bf_lo(wv.z), x1.x, a);
    a = fmaf(bf_hi(wv.z), x1.y, a);
    a = fmaf(bf_lo(wv.w), x1.z, a);
    a = fmaf(bf_hi(wv.w), x1.w, a);
    return a;
}

// Class X down (+ inj): grid (ceil(rows / 2)', ceil(T / 16)), block 256. Block -> the two weight rows r0 = 2 b and
// r1 = r0 + 1 (r < lowrank: W_down, else W_inj; r1 is absent when rows is odd, a block-uniform flag) and up to 16
// tokens. Thread tid owns K chunks c = (j * 256 + tid) * 8 (j < NIT) of BOTH rows, held in registers, and loads each
// hn chunk once for the two rows (halves the hn L2 traffic). Per (row, token): per-thread ascending fmaf chain, wave32
// butterfly, wave-ascending LDS merge (waves 0..7) -- exactly the one-row-per-block arithmetic, so the result depends
// only on (r, K), never on the token count, the token's place in the group or the row pairing => T = 1 == row t of
// T = R. kFullK (K == NIT * 2048, e.g. hc * H = 8192): every chunk is in range, the `c < K` tests disappear.
constexpr uint32_t kXDownRows = 2u;

template <uint32_t NIT, bool kFullK>
__global__ __launch_bounds__(kThreads) void k_hc_down_x(const float* __restrict__ hn,
                                                        const uint16_t* __restrict__ w_down,
                                                        const uint16_t* __restrict__ w_inj,
                                                        float* __restrict__ dws, float* __restrict__ inj,
                                                        uint32_t num_tokens, uint32_t K, uint32_t hc,
                                                        uint32_t lowrank, uint32_t rows) {
    __shared__ float s_part[kXTokens * kXDownRows * kWaves];  // 1 KB
    const uint32_t r0 = blockIdx.x * kXDownRows;
    if (r0 >= rows) return;  // block-uniform (stall-avoidance padding), before any barrier
    const bool     has_r1 = (r0 + 1u) < rows;  // block-uniform
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t t0   = blockIdx.y * kXTokens;
    const uint32_t nt   = (num_tokens - t0) < kXTokens ? (num_tokens - t0) : kXTokens;
    const uint32_t r1   = has_r1 ? (r0 + 1u) : r0;
    const uint16_t* w0  = (r0 < lowrank) ? (w_down + uint64_t(r0) * K) : (w_inj + uint64_t(r0 - lowrank) * K);
    const uint16_t* w1  = (r1 < lowrank) ? (w_down + uint64_t(r1) * K) : (w_inj + uint64_t(r1 - lowrank) * K);

    uint4 wv0[NIT];
    uint4 wv1[NIT];
#pragma unroll
    for (uint32_t j = 0; j < NIT; ++j) {
        const uint32_t c = (j * 256u + tid) * 8u;
        wv0[j] = make_uint4(0u, 0u, 0u, 0u);
        wv1[j] = make_uint4(0u, 0u, 0u, 0u);
        if (kFullK || c < K) {
            wv0[j] = *reinterpret_cast<const uint4*>(w0 + c);
            if (has_r1) wv1[j] = *reinterpret_cast<const uint4*>(w1 + c);
        }
    }
    for (uint32_t t = 0; t < nt; ++t) {
        const float* x  = hn + uint64_t(t0 + t) * K;
        float        a0 = 0.0f;
        float        a1 = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < NIT; ++j) {
            const uint32_t c = (j * 256u + tid) * 8u;
            if (kFullK || c < K) {
                const float4 x0 = *reinterpret_cast<const float4*>(x + c);
                const float4 x1 = *reinterpret_cast<const float4*>(x + c + 4u);
                a0 = dot8(wv0[j], x0, x1, a0);
                a1 = dot8(wv1[j], x0, x1, a1);
            }
        }
        a0 = wave32_sum(a0);
        a1 = wave32_sum(a1);
        if (lane == 0u) {
            s_part[(t * kXDownRows + 0u) * kWaves + wave] = a0;
            s_part[(t * kXDownRows + 1u) * kWaves + wave] = a1;
        }
    }
    q4_lds_barrier();
    if (tid < kXTokens * kXDownRows) {
        const uint32_t q  = tid / kXTokens;  // 0 -> r0, 1 -> r1
        const uint32_t tt = tid % kXTokens;
        if (tt < nt && (q == 0u || has_r1)) {
            const float* sp  = &s_part[(tt * kXDownRows + q) * kWaves];
            float        sum = sp[0];
#pragma unroll
            for (uint32_t w = 1; w < kWaves; ++w) sum += sp[w];
            const float    z = sum / float(hc);
            const uint32_t t = t0 + tt;
            const uint32_t r = r0 + q;
            if (r < lowrank) dws[uint64_t(t) * lowrank + r] = silu_f32(z);
            else             inj[uint64_t(t) * hc + (r - lowrank)] = 2.0f * sigmoid_f32(z);
        }
    }
}

// Class X down (+ inj) for T == 1 (c = 1 decode): grid (rows)', block 256, block -> ONE weight row r (no token loop,
// so nothing to reuse a register-resident row for: the chunks stream straight into the fmaf chain, half the VGPRs of
// the row pair and 2x finer grid granularity). Per row EXACTLY the arithmetic of k_hc_down_x (same chunk map
// c = (j * 256 + tid) * 8, same ascending dot8 chain, wave32 butterfly, wave-ascending merge, z = sum / hc, strict
// silu / sigmoid) => bit-identical to row t of any T-row launch.
template <uint32_t NIT, bool kFullK>
__global__ __launch_bounds__(kThreads) void k_hc_down_x_t1(const float* __restrict__ hn,
                                                           const uint16_t* __restrict__ w_down,
                                                           const uint16_t* __restrict__ w_inj,
                                                           float* __restrict__ dws, float* __restrict__ inj,
                                                           uint32_t K, uint32_t hc, uint32_t lowrank, uint32_t rows) {
    __shared__ float s_red[kWaves];
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;  // block-uniform (stall-avoidance padding), before the barrier
    const uint32_t  tid  = threadIdx.x;
    const uint32_t  lane = tid & 31u;
    const uint32_t  wave = tid >> 5;
    const uint16_t* wrow = (r < lowrank) ? (w_down + uint64_t(r) * K) : (w_inj + uint64_t(r - lowrank) * K);
    float           a    = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < NIT; ++j) {
        const uint32_t c = (j * 256u + tid) * 8u;
        if (kFullK || c < K) {
            const uint4  wv = *reinterpret_cast<const uint4*>(wrow + c);
            const float4 x0 = *reinterpret_cast<const float4*>(hn + c);
            const float4 x1 = *reinterpret_cast<const float4*>(hn + c + 4u);
            a = dot8(wv, x0, x1, a);
        }
    }
    a = wave32_sum(a);
    if (lane == 0u) s_red[wave] = a;
    q4_lds_barrier();
    if (tid == 0u) {
        float sum = s_red[0];
#pragma unroll
        for (uint32_t w = 1; w < kWaves; ++w) sum += s_red[w];
        const float z = sum / float(hc);
        if (r < lowrank) dws[r] = silu_f32(z);
        else             inj[r - lowrank] = 2.0f * sigmoid_f32(z);
    }
}

// INT8 shadow Class X down (+ exact BF16 inj): rows < lowrank read INT8 `w_down_i8` (half bandwidth), rows >= lowrank
// read exact BF16 `w_inj`; scales `w_down_s[r]` are applied once after wave32 + wave-ascending reduction -> rows_exact!
template <uint32_t NIT, bool kFullK>
__global__ __launch_bounds__(kThreads) void k_hc_down_x_i8(const float* __restrict__ hn,
                                                           const int8_t* __restrict__ w_down_i8,
                                                           const float* __restrict__ w_down_s,
                                                           const uint16_t* __restrict__ w_inj,
                                                           float* __restrict__ dws, float* __restrict__ inj,
                                                           uint32_t num_tokens, uint32_t K, uint32_t hc,
                                                           uint32_t lowrank, uint32_t rows) {
    __shared__ float s_part[kXTokens * kXDownRows * kWaves];
    const uint32_t r0 = blockIdx.x * kXDownRows;
    if (r0 >= rows) return;
    const bool     has_r1 = (r0 + 1u) < rows;
    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t wave   = tid >> 5;
    const uint32_t t0     = blockIdx.y * kXTokens;
    const uint32_t nt     = (num_tokens - t0) < kXTokens ? (num_tokens - t0) : kXTokens;
    const uint32_t r1     = has_r1 ? (r0 + 1u) : r0;
    const bool     i8_0   = r0 < lowrank;
    const bool     i8_1   = r1 < lowrank;
    const void*    w0     = i8_0 ? static_cast<const void*>(w_down_i8 + uint64_t(r0) * K)
                                 : static_cast<const void*>(w_inj + uint64_t(r0 - lowrank) * K);
    const void*    w1     = i8_1 ? static_cast<const void*>(w_down_i8 + uint64_t(r1) * K)
                                 : static_cast<const void*>(w_inj + uint64_t(r1 - lowrank) * K);

    uint4 wv0[NIT];
    uint4 wv1[NIT];
#pragma unroll
    for (uint32_t j = 0; j < NIT; ++j) {
        const uint32_t c = (j * 256u + tid) * 8u;
        wv0[j] = make_uint4(0u, 0u, 0u, 0u);
        wv1[j] = make_uint4(0u, 0u, 0u, 0u);
        if (kFullK || c < K) {
            if (i8_0) {
                const uint2 qv = *reinterpret_cast<const uint2*>(static_cast<const int8_t*>(w0) + c);
                wv0[j].x = qv.x; wv0[j].y = qv.y;
            } else {
                wv0[j] = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(w0) + c);
            }
            if (has_r1) {
                if (i8_1) {
                    const uint2 qv = *reinterpret_cast<const uint2*>(static_cast<const int8_t*>(w1) + c);
                    wv1[j].x = qv.x; wv1[j].y = qv.y;
                } else {
                    wv1[j] = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(w1) + c);
                }
            }
        }
    }
    for (uint32_t t = 0; t < nt; ++t) {
        const float* x  = hn + uint64_t(t0 + t) * K;
        float        a0 = 0.0f;
        float        a1 = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < NIT; ++j) {
            const uint32_t c = (j * 256u + tid) * 8u;
            if (kFullK || c < K) {
                const float4 x0 = *reinterpret_cast<const float4*>(x + c);
                const float4 x1 = *reinterpret_cast<const float4*>(x + c + 4u);
                a0 = i8_0 ? dot8_i8(make_uint2(wv0[j].x, wv0[j].y), x0, x1, a0) : dot8(wv0[j], x0, x1, a0);
                a1 = i8_1 ? dot8_i8(make_uint2(wv1[j].x, wv1[j].y), x0, x1, a1) : dot8(wv1[j], x0, x1, a1);
            }
        }
        a0 = wave32_sum(a0);
        a1 = wave32_sum(a1);
        if (lane == 0u) {
            s_part[(t * kXDownRows + 0u) * kWaves + wave] = a0;
            s_part[(t * kXDownRows + 1u) * kWaves + wave] = a1;
        }
    }
    q4_lds_barrier();
    if (tid < kXTokens * kXDownRows) {
        const uint32_t q  = tid / kXTokens;
        const uint32_t tt = tid % kXTokens;
        if (tt < nt && (q == 0u || has_r1)) {
            const float* sp  = &s_part[(tt * kXDownRows + q) * kWaves];
            float        sum = sp[0];
#pragma unroll
            for (uint32_t w = 1; w < kWaves; ++w) sum += sp[w];
            const uint32_t t = t0 + tt;
            const uint32_t r = r0 + q;
            if (r < lowrank) dws[uint64_t(t) * lowrank + r] = silu_f32((sum * w_down_s[r]) / float(hc));
            else             inj[uint64_t(t) * hc + (r - lowrank)] = 2.0f * sigmoid_f32(sum / float(hc));
        }
    }
}

// Vec16 twin of k_hc_down_x_i8 for T >= 2, K == 8192, aligned16(w_down_i8), even lowrank:
// uses the exact uint4 (16B) dot16_i8 accumulation order of k_hc_norm_down_x_i8_t1_vec16 -> 0-bit-diff T == 1 == T >= 2.
__global__ __launch_bounds__(kThreads) void k_hc_down_x_i8_vec16(
    const float* __restrict__ hn, const int8_t* __restrict__ w_down_i8, const float* __restrict__ w_down_s,
    const uint16_t* __restrict__ w_inj, float* __restrict__ dws, float* __restrict__ inj, uint32_t num_tokens,
    uint32_t hc, uint32_t lowrank, uint32_t rows) {
    __shared__ float s_part[kXTokens * kXDownRows * kWaves];
    const uint32_t   r0 = blockIdx.x * kXDownRows;
    if (r0 >= rows) return;  // block-uniform, before any barrier
    const bool     has_r1 = (r0 + 1u) < rows;
    const uint32_t r1     = has_r1 ? (r0 + 1u) : r0;
    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t wave   = tid >> 5;
    const uint32_t t0     = blockIdx.y * kXTokens;
    const uint32_t nt     = (num_tokens - t0) < kXTokens ? (num_tokens - t0) : kXTokens;
    const uint4    z4     = make_uint4(0u, 0u, 0u, 0u);

    if (r0 < lowrank) {
        uint4 wv0[2];
        uint4 wv1[2];
#pragma unroll
        for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
            const uint32_t c = k16 * 4096u + tid * 16u;
            wv0[k16]         = *reinterpret_cast<const uint4*>(w_down_i8 + uint64_t(r0) * 8192u + c);
            wv1[k16]         = has_r1 ? *reinterpret_cast<const uint4*>(w_down_i8 + uint64_t(r1) * 8192u + c) : z4;
        }
        for (uint32_t t = 0u; t < nt; ++t) {
            const float* x  = hn + uint64_t(t0 + t) * 8192u;
            float        a0 = 0.0f;
            float        a1 = 0.0f;
#pragma unroll
            for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
                const uint32_t c  = k16 * 4096u + tid * 16u;
                const float4   x0 = *reinterpret_cast<const float4*>(x + c);
                const float4   x1 = *reinterpret_cast<const float4*>(x + c + 4u);
                const float4   x2 = *reinterpret_cast<const float4*>(x + c + 8u);
                const float4   x3 = *reinterpret_cast<const float4*>(x + c + 12u);
                a0 = dot16_i8(wv0[k16], x0, x1, x2, x3, a0);
                if (has_r1) a1 = dot16_i8(wv1[k16], x0, x1, x2, x3, a1);
            }
            a0 = wave32_sum(a0);
            a1 = wave32_sum(a1);
            if (lane == 0u) {
                s_part[(t * kXDownRows + 0u) * kWaves + wave] = a0;
                s_part[(t * kXDownRows + 1u) * kWaves + wave] = a1;
            }
        }
    } else if (inj != nullptr) {
        uint4 wv0[4];
        uint4 wv1[4];
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t c = (j * 256u + tid) * 8u;
            wv0[j]           = *reinterpret_cast<const uint4*>(w_inj + uint64_t(r0 - lowrank) * 8192u + c);
            wv1[j]           = has_r1 ? *reinterpret_cast<const uint4*>(w_inj + uint64_t(r1 - lowrank) * 8192u + c) : z4;
        }
        for (uint32_t t = 0u; t < nt; ++t) {
            const float* x  = hn + uint64_t(t0 + t) * 8192u;
            float        a0 = 0.0f;
            float        a1 = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t c  = (j * 256u + tid) * 8u;
                const float4   x0 = *reinterpret_cast<const float4*>(x + c);
                const float4   x1 = *reinterpret_cast<const float4*>(x + c + 4u);
                a0 = dot8(wv0[j], x0, x1, a0);
                if (has_r1) a1 = dot8(wv1[j], x0, x1, a1);
            }
            a0 = wave32_sum(a0);
            a1 = wave32_sum(a1);
            if (lane == 0u) {
                s_part[(t * kXDownRows + 0u) * kWaves + wave] = a0;
                s_part[(t * kXDownRows + 1u) * kWaves + wave] = a1;
            }
        }
    }
    q4_lds_barrier();
    if (tid < kXTokens * kXDownRows) {
        const uint32_t q  = tid / kXTokens;
        const uint32_t tt = tid % kXTokens;
        if (tt < nt && (q == 0u || has_r1)) {
            const float* sp  = &s_part[(tt * kXDownRows + q) * kWaves];
            float        sum = sp[0];
#pragma unroll
            for (uint32_t w = 1u; w < kWaves; ++w) sum += sp[w];
            const uint32_t t = t0 + tt;
            const uint32_t r = r0 + q;
            if (r < lowrank) {
                dws[uint64_t(t) * lowrank + r] = silu_f32((sum * w_down_s[r]) / float(hc));
            } else if (inj != nullptr) {
                inj[uint64_t(t) * hc + (r - lowrank)] = 2.0f * sigmoid_f32(sum / float(hc));
            }
        }
    }
}

// [P14-W2] T == 1 twin of k_hc_down_x_i8_vec16 (what launch_down_x_i8 runs at T == 1, e.g. the fused write + read
// decode step after k_hc_write_norm_x): the same block -> row pair map (r0 = 2 b, r1 = r0 + 1), the same per-thread
// chunks (W_down rows: dot16_i8 over the 16 int8 at k16 * 4096 + 16 tid, k16 = 0, 1; W_inj rows: dot8 over the 8 BF16
// at (j * 256 + tid) * 8, j = 0..3), the same wave32 butterfly, wave-ascending LDS merge and epilogue expressions
// (silu_f32((sum * w_down_s[r]) / hc), 2 * sigmoid_f32(sum / hc)) => 0-bit-diff vs k_hc_down_x_i8_vec16 at T == 1 (and
// thus vs row t of any T launch of it). No token loop and no 16-token LDS staging; the weights stream straight into the
// dot (nothing to reuse a register-resident row for).
__global__ __launch_bounds__(kThreads) void k_hc_down_x_i8_t1_vec16(
    const float* __restrict__ hn, const int8_t* __restrict__ w_down_i8, const float* __restrict__ w_down_s,
    const uint16_t* __restrict__ w_inj, float* __restrict__ dws, float* __restrict__ inj, uint32_t hc,
    uint32_t lowrank, uint32_t rows) {
    __shared__ float s_part[kXDownRows * kWaves];
    const uint32_t   r0 = blockIdx.x * kXDownRows;
    if (r0 >= rows) return;  // block-uniform (stall-avoidance padding), before the barrier
    const bool     has_r1 = (r0 + 1u) < rows;
    const uint32_t r1     = has_r1 ? (r0 + 1u) : r0;
    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t wave   = tid >> 5;
    const uint4    z4     = make_uint4(0u, 0u, 0u, 0u);

    float a0 = 0.0f;
    float a1 = 0.0f;
    if (r0 < lowrank) {
        const int8_t* w0 = w_down_i8 + uint64_t(r0) * 8192u;
        const int8_t* w1 = w_down_i8 + uint64_t(r1) * 8192u;
        uint4         wv0[2];
        uint4         wv1[2];
#pragma unroll
        for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
            const uint32_t c = k16 * 4096u + tid * 16u;
            wv0[k16]         = *reinterpret_cast<const uint4*>(w0 + c);
            wv1[k16]         = has_r1 ? *reinterpret_cast<const uint4*>(w1 + c) : z4;
        }
#pragma unroll
        for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
            const uint32_t c  = k16 * 4096u + tid * 16u;
            const float4   x0 = *reinterpret_cast<const float4*>(hn + c);
            const float4   x1 = *reinterpret_cast<const float4*>(hn + c + 4u);
            const float4   x2 = *reinterpret_cast<const float4*>(hn + c + 8u);
            const float4   x3 = *reinterpret_cast<const float4*>(hn + c + 12u);
            a0 = dot16_i8(wv0[k16], x0, x1, x2, x3, a0);
            if (has_r1) a1 = dot16_i8(wv1[k16], x0, x1, x2, x3, a1);
        }
    } else if (inj != nullptr) {
        const uint16_t* w0 = w_inj + uint64_t(r0 - lowrank) * 8192u;
        const uint16_t* w1 = w_inj + uint64_t(r1 - lowrank) * 8192u;
        uint4           wv0[4];
        uint4           wv1[4];
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t c = (j * 256u + tid) * 8u;
            wv0[j]           = *reinterpret_cast<const uint4*>(w0 + c);
            wv1[j]           = has_r1 ? *reinterpret_cast<const uint4*>(w1 + c) : z4;
        }
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t c  = (j * 256u + tid) * 8u;
            const float4   x0 = *reinterpret_cast<const float4*>(hn + c);
            const float4   x1 = *reinterpret_cast<const float4*>(hn + c + 4u);
            a0 = dot8(wv0[j], x0, x1, a0);
            if (has_r1) a1 = dot8(wv1[j], x0, x1, a1);
        }
    }
    a0 = wave32_sum(a0);
    a1 = wave32_sum(a1);
    if (lane == 0u) {
        s_part[0u * kWaves + wave] = a0;
        s_part[1u * kWaves + wave] = a1;
    }
    q4_lds_barrier();
    if (tid < kXDownRows && (tid == 0u || has_r1)) {
        const float* sp  = &s_part[tid * kWaves];
        float        sum = sp[0];
#pragma unroll
        for (uint32_t w = 1u; w < kWaves; ++w) sum += sp[w];
        const uint32_t r = r0 + tid;
        if (r < lowrank) {
            dws[r] = silu_f32((sum * w_down_s[r]) / float(hc));
        } else if (inj != nullptr) {
            inj[r - lowrank] = 2.0f * sigmoid_f32(sum / float(hc));
        }
    }
}

// [P14b] Multi-token register-tiled vec16 twin of k_hc_down_x_i8_vec16 (MAGNETO_Q4_HC_X_MTILE, default 1) with kR
// weight rows per workgroup (kR = 4 when lowrank % 4 == 0, else 2). The kernel is bound by the hn re-reads: every
// workgroup streams all T hn rows (T x 32 KiB) once for its kR rows, so 4 rows per WG halves the L2 hn traffic of the
// former 2-row kernel (65 instead of 130 WGs at lowrank 256 + 4 inj rows). All kR rows' weights are issued up front;
// tokens run in register batches of 4 with the hn chunks of a whole k16 half (4 tokens x 64 B) in flight before the
// first dot. Per (row, token) the arithmetic is EXACTLY that of k_hc_down_x_i8_t1_vec16 / k_hc_down_x_i8_vec16:
// thread tid's dot16_i8 chain over k16 = 0, 1 (W_down rows) or dot8 over j = 0..3 (W_inj rows) from 0.0f, wave32_sum,
// wave-ascending LDS merge, silu_f32((sum * w_down_s[r]) / hc) / 2 * sigmoid_f32(sum / hc) -> 0-bit-diff vs T == 1.
// Host contract: lowrank % kR == 0, so a workgroup holds only W_down rows or only W_inj rows.
template <uint32_t kR>
__global__ __launch_bounds__(kThreads) void k_hc_down_x_i8_vec16_mt(
    const float* __restrict__ hn, const int8_t* __restrict__ w_down_i8, const float* __restrict__ w_down_s,
    const uint16_t* __restrict__ w_inj, float* __restrict__ dws, float* __restrict__ inj, uint32_t num_tokens,
    uint32_t hc, uint32_t lowrank, uint32_t rows) {
    static_assert(kR == 2u || kR == 4u, "2 or 4 rows per workgroup");
    __shared__ float s_part[kXTokens * kR * kWaves];  // [token][row][wave], 2 KiB at kR = 4
    const uint32_t   r0 = blockIdx.x * kR;
    if (r0 >= rows) return;  // block-uniform, before any barrier
    const uint32_t nr   = (rows - r0) < kR ? (rows - r0) : kR;  // block-uniform, >= 1
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t t0   = blockIdx.y * kXTokens;
    const uint32_t nt   = (num_tokens - t0) < kXTokens ? (num_tokens - t0) : kXTokens;
    // [P14b-fix] PRIV = 0: token batches of kTB = 2 (was 4: 16 float4 of hn + 8 acc + 8 weight uint4 + addressing blew
    // the budget and the predicated writes into register arrays went to scratch). Everything below is branch-free over
    // register arrays: rows beyond `nr` re-load row 0's weights (their dots are never stored), tokens beyond `nm`
    // re-read the batch's first token (never stored), and every array index is a compile-time constant after unrolling.
    constexpr uint32_t kTB = 2u;

    if (r0 < lowrank) {
        uint4 wv[kR][2];
#pragma unroll
        for (uint32_t q = 0u; q < kR; ++q) {
            const uint32_t rq = (q < nr) ? q : 0u;
#pragma unroll
            for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
                wv[q][k16] = *reinterpret_cast<const uint4*>(w_down_i8 + uint64_t(r0 + rq) * 8192u + k16 * 4096u +
                                                             tid * 16u);
            }
        }
#pragma unroll 1
        for (uint32_t tb = 0u; tb < nt; tb += kTB) {
            const uint32_t nm = (nt - tb) < kTB ? (nt - tb) : kTB;  // 1..2, block-uniform
            const float*   xb = hn + uint64_t(t0 + tb) * 8192u + tid * 16u;
            const uint64_t x1 = (nm > 1u) ? 8192u : 0u;  // token 1 of the batch (clamped to token 0)
            float          acc[kR][kTB];
#pragma unroll
            for (uint32_t q = 0u; q < kR; ++q) {
#pragma unroll
                for (uint32_t m = 0u; m < kTB; ++m) acc[q][m] = 0.0f;
            }
#pragma unroll
            for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
                float4 xa[4], xc[4];
#pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    xa[c] = *reinterpret_cast<const float4*>(xb + k16 * 4096u + c * 4u);
                    xc[c] = *reinterpret_cast<const float4*>(xb + x1 + k16 * 4096u + c * 4u);
                }
#pragma unroll
                for (uint32_t q = 0u; q < kR; ++q) {
                    acc[q][0] = dot16_i8(wv[q][k16], xa[0], xa[1], xa[2], xa[3], acc[q][0]);
                    acc[q][1] = dot16_i8(wv[q][k16], xc[0], xc[1], xc[2], xc[3], acc[q][1]);
                }
            }
#pragma unroll
            for (uint32_t m = 0u; m < kTB; ++m) {
#pragma unroll
                for (uint32_t q = 0u; q < kR; ++q) {
                    const float a = wave32_sum(acc[q][m]);
                    if (lane == 0u && m < nm) s_part[((tb + m) * kR + q) * kWaves + wave] = a;
                }
            }
        }
    } else if (inj != nullptr) {
        uint4 wv[kR][4];
#pragma unroll
        for (uint32_t q = 0u; q < kR; ++q) {
            const uint32_t rq = (q < nr) ? q : 0u;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                wv[q][j] = *reinterpret_cast<const uint4*>(w_inj + uint64_t(r0 + rq - lowrank) * 8192u +
                                                           (j * 256u + tid) * 8u);
            }
        }
#pragma unroll 1
        for (uint32_t tb = 0u; tb < nt; tb += kTB) {
            const uint32_t nm = (nt - tb) < kTB ? (nt - tb) : kTB;
            const float*   xb = hn + uint64_t(t0 + tb) * 8192u;
            const uint64_t x1 = (nm > 1u) ? 8192u : 0u;
            float          acc[kR][kTB];
#pragma unroll
            for (uint32_t q = 0u; q < kR; ++q) {
#pragma unroll
                for (uint32_t m = 0u; m < kTB; ++m) acc[q][m] = 0.0f;
            }
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t c  = (j * 256u + tid) * 8u;
                const float4   a0 = *reinterpret_cast<const float4*>(xb + c);
                const float4   a1 = *reinterpret_cast<const float4*>(xb + c + 4u);
                const float4   b0 = *reinterpret_cast<const float4*>(xb + x1 + c);
                const float4   b1 = *reinterpret_cast<const float4*>(xb + x1 + c + 4u);
#pragma unroll
                for (uint32_t q = 0u; q < kR; ++q) {
                    acc[q][0] = dot8(wv[q][j], a0, a1, acc[q][0]);
                    acc[q][1] = dot8(wv[q][j], b0, b1, acc[q][1]);
                }
            }
#pragma unroll
            for (uint32_t m = 0u; m < kTB; ++m) {
#pragma unroll
                for (uint32_t q = 0u; q < kR; ++q) {
                    const float a = wave32_sum(acc[q][m]);
                    if (lane == 0u && m < nm) s_part[((tb + m) * kR + q) * kWaves + wave] = a;
                }
            }
        }
    }
    q4_lds_barrier();
    if (tid < kXTokens * kR) {
        const uint32_t q  = tid / kXTokens;
        const uint32_t tt = tid % kXTokens;
        if (tt < nt && q < nr) {
            const float* sp  = &s_part[(tt * kR + q) * kWaves];
            float        sum = sp[0];
#pragma unroll
            for (uint32_t w = 1u; w < kWaves; ++w) sum += sp[w];
            const uint32_t t = t0 + tt;
            const uint32_t r = r0 + q;
            if (r < lowrank) {
                dws[uint64_t(t) * lowrank + r] = silu_f32((sum * w_down_s[r]) / float(hc));
            } else if (inj != nullptr) {
                inj[uint64_t(t) * hc + (r - lowrank)] = 2.0f * sigmoid_f32(sum / float(hc));
            }
        }
    }
}

template <uint32_t NIT, bool kFullK>
__global__ __launch_bounds__(kThreads) void k_hc_down_x_i8_t1(const float* __restrict__ hn,
                                                              const int8_t* __restrict__ w_down_i8,
                                                              const float* __restrict__ w_down_s,
                                                              const uint16_t* __restrict__ w_inj,
                                                              float* __restrict__ dws, float* __restrict__ inj,
                                                              uint32_t K, uint32_t hc, uint32_t lowrank, uint32_t rows) {
    __shared__ float s_red[kWaves];
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const uint32_t  tid   = threadIdx.x;
    const uint32_t  lane  = tid & 31u;
    const uint32_t  wave  = tid >> 5;
    const bool      is_i8 = r < lowrank;
    const int8_t*   wi8   = w_down_i8 + uint64_t(r) * K;
    const uint16_t* wbf   = w_inj + uint64_t(r - lowrank) * K;

    auto load_chunk = [&](uint32_t c, bool ok, uint4& wv, float4& x0, float4& x1) {
        wv = make_uint4(0u, 0u, 0u, 0u);
        x0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        x1 = x0;
        if (ok) {
            x0 = *reinterpret_cast<const float4*>(hn + c);
            x1 = *reinterpret_cast<const float4*>(hn + c + 4u);
            if (is_i8) {
                const uint2 qv = *reinterpret_cast<const uint2*>(wi8 + c);
                wv.x = qv.x;
                wv.y = qv.y;
            } else {
                wv = *reinterpret_cast<const uint4*>(wbf + c);
            }
        }
    };

    const uint32_t c0 = tid * 8u;
    uint4          w_cur{};
    float4         x0_cur{}, x1_cur{};
    load_chunk(c0, kFullK || (c0 < K), w_cur, x0_cur, x1_cur);

    float a = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < NIT; ++j) {
        const uint32_t c_cur  = (j * 256u + tid) * 8u;
        const bool     ok_cur = kFullK || (c_cur < K);
        uint4          w_nxt{};
        float4         x0_nxt{}, x1_nxt{};
        if (j + 1u < NIT) {
            const uint32_t c_nxt = ((j + 1u) * 256u + tid) * 8u;
            load_chunk(c_nxt, kFullK || (c_nxt < K), w_nxt, x0_nxt, x1_nxt);
        }
        if (ok_cur) {
            if (is_i8) {
                a = dot8_i8(make_uint2(w_cur.x, w_cur.y), x0_cur, x1_cur, a);
            } else {
                a = dot8(w_cur, x0_cur, x1_cur, a);
            }
        }
        if (j + 1u < NIT) {
            w_cur  = w_nxt;
            x0_cur = x0_nxt;
            x1_cur = x1_nxt;
        }
    }
    a = wave32_sum(a);
    if (lane == 0u) s_red[wave] = a;
    const float w_sc = (tid == 0u && is_i8) ? w_down_s[r] : 0.0f;
    q4_lds_barrier();
    if (tid == 0u) {
        float sum = s_red[0];
#pragma unroll
        for (uint32_t w = 1; w < kWaves; ++w) sum += s_red[w];
        if (is_i8) dws[r] = silu_f32((sum * w_sc) / float(hc));
        else       inj[r - lowrank] = 2.0f * sigmoid_f32(sum / float(hc));
    }
}

// Fused T == 1 zero-centered RMSNorm + hc_down(+inj) for S == 4, H == 2048, K == 8192, INT8 w_down:
// computes inv_rms[0..3] bit-identically to launch_zero_centered_rmsnorm, streams h + norm_w into the exact
// k_hc_down_x_i8_t1 dot8_i8/dot8 accumulation order, and has blockIdx.x == 0 store hnw[0..8191] for up_mix.
__global__ __launch_bounds__(kThreads) void k_hc_norm_down_x_i8_t1(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, float* __restrict__ hnw,
    const int8_t* __restrict__ w_down_i8, const float* __restrict__ w_down_s,
    const uint16_t* __restrict__ w_inj, float* __restrict__ dws, float* __restrict__ inj,
    uint32_t lowrank, uint32_t rows, float eps) {
    __shared__ float s_rms[4u][kWaves];
    __shared__ float s_inv[4u];
    __shared__ float s_red[kWaves];

    const uint32_t r = blockIdx.x;
    if (r >= rows) return;  // block-uniform (stall-avoidance padding), before any barrier

    const uint32_t  tid      = threadIdx.x;
    const uint32_t  lane     = tid & 31u;
    const uint32_t  wave     = tid >> 5;
    const bool      is_i8    = r < lowrank;
    const bool      write_hn = (r == 0u);
    const int8_t*   wi8      = is_i8 ? (w_down_i8 + uint64_t(r) * 8192u) : nullptr;
    const uint16_t* wbf      = is_i8 ? nullptr : (w_inj + uint64_t(r - lowrank) * 8192u);

    // Phase 1: exact zero-centered RMSNorm inv_rms[0..3] (matches k_rmsnorm<uint16_t, float, 256u, false>).
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        float           ss = 0.0f;
        const uint16_t* hs = h + uint64_t(s) * 2048u;
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const float v = bf2f(hs[k * 256u + tid]);
            ss            = fmaf(v, v, ss);
        }
        ss = wave32_sum(ss);
        if (lane == 0u) s_rms[s][wave] = ss;
    }
    q4_lds_barrier();
    if (tid < 4u) {
        float sum = s_rms[tid][0];
#pragma unroll
        for (uint32_t w = 1u; w < kWaves; ++w) sum += s_rms[tid][w];
        s_inv[tid] = 1.0f / sqrtf(sum / float(2048u) + eps);
    }
    q4_lds_barrier();

    // Phase 2: stream h, norm_w, and weights across j = 0..3 (j == stream s).
    auto load_chunk = [&](uint32_t c, uint4& hv, uint4& nw, uint4& wv) {
        hv = *reinterpret_cast<const uint4*>(h + c);
        nw = *reinterpret_cast<const uint4*>(norm_w + c);
        wv = make_uint4(0u, 0u, 0u, 0u);
        if (is_i8) {
            const uint2 qv = *reinterpret_cast<const uint2*>(wi8 + c);
            wv.x = qv.x;
            wv.y = qv.y;
        } else {
            wv = *reinterpret_cast<const uint4*>(wbf + c);
        }
    };

    const uint32_t c0 = tid * 8u;
    uint4          hv_cur{}, nw_cur{}, wv_cur{};
    load_chunk(c0, hv_cur, nw_cur, wv_cur);

    float a = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t c_cur = (j * 256u + tid) * 8u;
        uint4          hv_nxt{}, nw_nxt{}, wv_nxt{};
        if (j + 1u < 4u) {
            const uint32_t c_nxt = ((j + 1u) * 256u + tid) * 8u;
            load_chunk(c_nxt, hv_nxt, nw_nxt, wv_nxt);
        }
        const float  inv_r = s_inv[j];
        const float  o0    = (bf_lo(hv_cur.x) * inv_r) * (1.0f + bf_lo(nw_cur.x));
        const float  o1    = (bf_hi(hv_cur.x) * inv_r) * (1.0f + bf_hi(nw_cur.x));
        const float  o2    = (bf_lo(hv_cur.y) * inv_r) * (1.0f + bf_lo(nw_cur.y));
        const float  o3    = (bf_hi(hv_cur.y) * inv_r) * (1.0f + bf_hi(nw_cur.y));
        const float  o4    = (bf_lo(hv_cur.z) * inv_r) * (1.0f + bf_lo(nw_cur.z));
        const float  o5    = (bf_hi(hv_cur.z) * inv_r) * (1.0f + bf_hi(nw_cur.z));
        const float  o6    = (bf_lo(hv_cur.w) * inv_r) * (1.0f + bf_lo(nw_cur.w));
        const float  o7    = (bf_hi(hv_cur.w) * inv_r) * (1.0f + bf_hi(nw_cur.w));
        const float4 x0    = make_float4(o0, o1, o2, o3);
        const float4 x1    = make_float4(o4, o5, o6, o7);
        if (write_hn) {
            *reinterpret_cast<float4*>(hnw + c_cur)      = x0;
            *reinterpret_cast<float4*>(hnw + c_cur + 4u) = x1;
        }
        if (is_i8) {
            a = dot8_i8(make_uint2(wv_cur.x, wv_cur.y), x0, x1, a);
        } else {
            a = dot8(wv_cur, x0, x1, a);
        }
        if (j + 1u < 4u) {
            hv_cur = hv_nxt;
            nw_cur = nw_nxt;
            wv_cur = wv_nxt;
        }
    }
    a = wave32_sum(a);
    if (lane == 0u) s_red[wave] = a;
    const float w_sc = (tid == 0u && is_i8) ? w_down_s[r] : 0.0f;
    q4_lds_barrier();
    if (tid == 0u) {
        float sum = s_red[0];
#pragma unroll
        for (uint32_t w = 1u; w < kWaves; ++w) sum += s_red[w];
        if (is_i8) dws[r] = silu_f32((sum * w_sc) / 4.0f);
        else       inj[r - lowrank] = 2.0f * sigmoid_f32(sum / 4.0f);
    }
}

// Multi-row k_hc_norm_down_x_i8_t1 (MAGNETO_Q4_HC_T1_MULTI, default ON): one block handles kT1Rows = 4 consecutive rows
// (W_down rows, then W_inj rows; a block may mix both kinds when lowrank % 4 != 0), so the RMSNorm and the
// (x0, x1) = hn computation run once per 4 rows instead of once per row: 65 blocks x 8 waves = 520 waves at the production
// shape (260 rows), clear of the 2048-wave window, and 4x fewer redundant norm / hn / norm_w loads.
// Bit-identical per row to k_hc_norm_down_x_i8_t1:
//   - Phase 1 keeps the exact per-thread element order (thread tid sums h[s][k * 256 + tid], k = 0..7, via fmaf), the wave32
//     butterfly and the ascending-wave merge. To vectorize the global loads (one uint4 per stream per thread) the
//     chunk is bounced through LDS (s_h) and re-read as u16 in the original order; the same uint4 registers double as
//     the Phase 2 h chunks (chunk (j * 256 + tid) of the 8192-long row IS stream j, chunk tid).
//   - Phase 2: per j = 0..3 and per row the same ascending dot8_i8 / dot8 chain, wave32 butterfly, ascending-wave
//     sum, `/ 4.0f`, silu / sigmoid. The weights and norm_w are loaded before Phase 1 (latency hidden behind the norm).
// LDS 16,656 B. blockIdx.x == 0 (rows 0..3) stores hnw.
constexpr uint32_t kT1Rows = 4u;

__global__ __launch_bounds__(kThreads) void k_hc_norm_down_x_i8_t1_multi(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, float* __restrict__ hnw,
    const int8_t* __restrict__ w_down_i8, const float* __restrict__ w_down_s,
    const uint16_t* __restrict__ w_inj, float* __restrict__ dws, float* __restrict__ inj,
    uint32_t lowrank, uint32_t rows, float eps) {
    __shared__ uint4 s_h[4u][256u];                 // 16,384 B  h [4 streams][2048] BF16 as uint4 chunks
    __shared__ float s_rms[4u][kWaves];             //    128 B
    __shared__ float s_inv[4u];                     //     16 B
    __shared__ float s_red[kT1Rows][kWaves];        //    128 B
    const uint32_t row0 = blockIdx.x * kT1Rows;
    if (row0 >= rows) return;  // block-uniform (stall-avoidance padding), before any barrier

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;

    // Early loads: weights of the 4 rows x 4 chunks, norm_w, and the h chunks (uint4 j = stream j, chunk tid).
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    uint4       wv[kT1Rows][4];
    bool        is_i8[kT1Rows];
#pragma unroll
    for (uint32_t a = 0u; a < kT1Rows; ++a) {
        const uint32_t r     = row0 + a;
        const bool     valid = r < rows;
        is_i8[a]             = r < lowrank;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            uint4 v = z4;
            if (valid) {
                const uint32_t c = (j * 256u + tid) * 8u;
                if (is_i8[a]) {
                    const uint2 qv = *reinterpret_cast<const uint2*>(w_down_i8 + uint64_t(r) * 8192u + c);
                    v.x            = qv.x;
                    v.y            = qv.y;
                } else {
                    v = *reinterpret_cast<const uint4*>(w_inj + uint64_t(r - lowrank) * 8192u + c);
                }
            }
            wv[a][j] = v;
        }
    }
    uint4 nw[4];
    uint4 hv[4];
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t c = (j * 256u + tid) * 8u;
        nw[j]            = *reinterpret_cast<const uint4*>(norm_w + c);
        hv[j]            = *reinterpret_cast<const uint4*>(h + c);
        s_h[j][tid]      = hv[j];
    }
    q4_lds_barrier();  // s_h visible

    // Phase 1: exact zero-centered RMSNorm inv_rms[0..3] (matches k_rmsnorm<uint16_t, float, 256u, false>).
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        float           ss = 0.0f;
        const uint16_t* hs = reinterpret_cast<const uint16_t*>(&s_h[s][0]);
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const float v = bf2f(hs[k * 256u + tid]);
            ss            = fmaf(v, v, ss);
        }
        ss = wave32_sum(ss);
        if (lane == 0u) s_rms[s][wave] = ss;
    }
    q4_lds_barrier();
    if (tid < 4u) {
        float sum = s_rms[tid][0];
#pragma unroll
        for (uint32_t w = 1u; w < kWaves; ++w) sum += s_rms[tid][w];
        s_inv[tid] = 1.0f / sqrtf(sum / float(2048u) + eps);
    }
    q4_lds_barrier();

    // Phase 2: (x0, x1) once per j for all 4 rows; ascending j chain per row.
    float acc[kT1Rows];
#pragma unroll
    for (uint32_t a = 0u; a < kT1Rows; ++a) acc[a] = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t c_cur = (j * 256u + tid) * 8u;
        const float    inv_r = s_inv[j];
        const float    o0    = (bf_lo(hv[j].x) * inv_r) * (1.0f + bf_lo(nw[j].x));
        const float    o1    = (bf_hi(hv[j].x) * inv_r) * (1.0f + bf_hi(nw[j].x));
        const float    o2    = (bf_lo(hv[j].y) * inv_r) * (1.0f + bf_lo(nw[j].y));
        const float    o3    = (bf_hi(hv[j].y) * inv_r) * (1.0f + bf_hi(nw[j].y));
        const float    o4    = (bf_lo(hv[j].z) * inv_r) * (1.0f + bf_lo(nw[j].z));
        const float    o5    = (bf_hi(hv[j].z) * inv_r) * (1.0f + bf_hi(nw[j].z));
        const float    o6    = (bf_lo(hv[j].w) * inv_r) * (1.0f + bf_lo(nw[j].w));
        const float    o7    = (bf_hi(hv[j].w) * inv_r) * (1.0f + bf_hi(nw[j].w));
        const float4   x0    = make_float4(o0, o1, o2, o3);
        const float4   x1    = make_float4(o4, o5, o6, o7);
        if (blockIdx.x == 0u) {
            *reinterpret_cast<float4*>(hnw + c_cur)      = x0;
            *reinterpret_cast<float4*>(hnw + c_cur + 4u) = x1;
        }
#pragma unroll
        for (uint32_t a = 0u; a < kT1Rows; ++a) {
            if (is_i8[a]) {
                acc[a] = dot8_i8(make_uint2(wv[a][j].x, wv[a][j].y), x0, x1, acc[a]);
            } else {
                acc[a] = dot8(wv[a][j], x0, x1, acc[a]);
            }
        }
    }
#pragma unroll
    for (uint32_t a = 0u; a < kT1Rows; ++a) {
        const float v = wave32_sum(acc[a]);
        if (lane == 0u) s_red[a][wave] = v;
    }
    const float w_sc = (tid < kT1Rows && (row0 + tid) < lowrank) ? w_down_s[row0 + tid] : 0.0f;
    q4_lds_barrier();
    if (tid < kT1Rows) {
        const uint32_t r = row0 + tid;
        if (r < rows) {
            float sum = s_red[tid][0];
#pragma unroll
            for (uint32_t w = 1u; w < kWaves; ++w) sum += s_red[tid][w];
            if (r < lowrank) dws[r] = silu_f32((sum * w_sc) / 4.0f);
            else             inj[r - lowrank] = 2.0f * sigmoid_f32(sum / 4.0f);
        }
    }
}

// High-BW uint4 (16B) T == 1 fused RMSNorm + hc_down (+ optional inj) for S == 4, H == 2048, K == 8192:
// 2 rows/block -> 128 blocks = 2 blocks/CU for R=256 (130 blocks with inj, stall-free); 16 KiB LDS holds h[4][2048]
// BF16; coalesced uint4 (16B) int8 weight loads (256 * 16B = 4096B per stride, 2 strides for K=8192) with 2-stage
// register prefetch; exact FP32 accumulation; supports both inj != nullptr and inj == nullptr; PRIV=0.
__global__ __launch_bounds__(kThreads) void k_hc_norm_down_x_i8_t1_vec16(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, float* __restrict__ hnw,
    const int8_t* __restrict__ w_down_i8, const float* __restrict__ w_down_s,
    const uint16_t* __restrict__ w_inj, float* __restrict__ dws, float* __restrict__ inj,
    uint32_t lowrank, uint32_t rows, float eps) {
    __shared__ uint4 s_h[4u][256u];     // 16,384 B: h[4][2048] BF16
    __shared__ float s_rms[4u][kWaves]; //    128 B
    __shared__ float s_inv[4u];         //     16 B
    __shared__ float s_red[2u][kWaves]; //     64 B

    const uint32_t row0 = blockIdx.x * 2u;
    if (row0 >= rows) return;  // block-uniform, before any barrier

    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t wave   = tid >> 5;
    const uint32_t r1     = row0 + 1u;
    const bool     has_r1 = r1 < rows;

    // Load h into 16 KiB LDS (coalesced 16B loads).
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        s_h[s][tid] = *reinterpret_cast<const uint4*>(h + (s * 256u + tid) * 8u);
    }
    q4_lds_barrier();

    // Phase 1: exact zero-centered RMSNorm inv_rms[0..3].
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        float           ss = 0.0f;
        const uint16_t* hs = reinterpret_cast<const uint16_t*>(&s_h[s][0]);
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const float v = bf2f(hs[k * 256u + tid]);
            ss            = fmaf(v, v, ss);
        }
        ss = wave32_sum(ss);
        if (lane == 0u) s_rms[s][wave] = ss;
    }
    q4_lds_barrier();
    if (tid < 4u) {
        float sum = s_rms[tid][0];
#pragma unroll
        for (uint32_t w = 1u; w < kWaves; ++w) sum += s_rms[tid][w];
        s_inv[tid] = 1.0f / sqrtf(sum / 2048.0f + eps);
    }
    q4_lds_barrier();

    // Phase 2: stream hn from LDS + norm_w against 2-stage register-prefetched uint4 weights.
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    float       a0 = 0.0f;
    float       a1 = 0.0f;
    if (row0 < lowrank) {
        // lowrank is even (multiple of 8), so row0 < lowrank implies r1 < lowrank.
        const int8_t* wi0    = w_down_i8 + uint64_t(row0) * 8192u + tid * 16u;
        const int8_t* wi1    = w_down_i8 + uint64_t(r1) * 8192u + tid * 16u;
        uint4         w0_cur = *reinterpret_cast<const uint4*>(wi0);
        uint4         w1_cur = has_r1 ? *reinterpret_cast<const uint4*>(wi1) : z4;
#pragma unroll
        for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
            uint4 w0_nxt = z4;
            uint4 w1_nxt = z4;
            if (k16 == 0u) {
                w0_nxt = *reinterpret_cast<const uint4*>(wi0 + 4096u);
                if (has_r1) w1_nxt = *reinterpret_cast<const uint4*>(wi1 + 4096u);
            }
            const uint32_t c     = k16 * 4096u + tid * 16u;
            const uint32_t s     = k16 * 2u + (tid >> 7);
            const uint32_t idx8  = (tid & 127u) * 2u;
            const float    inv_r = s_inv[s];
            const uint4    hv0   = s_h[s][idx8];
            const uint4    hv1   = s_h[s][idx8 + 1u];
            const uint4    nw0   = *reinterpret_cast<const uint4*>(norm_w + c);
            const uint4    nw1   = *reinterpret_cast<const uint4*>(norm_w + c + 8u);
            const float4   x0    = make_float4((bf_lo(hv0.x) * inv_r) * (1.0f + bf_lo(nw0.x)),
                                               (bf_hi(hv0.x) * inv_r) * (1.0f + bf_hi(nw0.x)),
                                               (bf_lo(hv0.y) * inv_r) * (1.0f + bf_lo(nw0.y)),
                                               (bf_hi(hv0.y) * inv_r) * (1.0f + bf_hi(nw0.y)));
            const float4   x1    = make_float4((bf_lo(hv0.z) * inv_r) * (1.0f + bf_lo(nw0.z)),
                                               (bf_hi(hv0.z) * inv_r) * (1.0f + bf_hi(nw0.z)),
                                               (bf_lo(hv0.w) * inv_r) * (1.0f + bf_lo(nw0.w)),
                                               (bf_hi(hv0.w) * inv_r) * (1.0f + bf_hi(nw0.w)));
            const float4   x2    = make_float4((bf_lo(hv1.x) * inv_r) * (1.0f + bf_lo(nw1.x)),
                                               (bf_hi(hv1.x) * inv_r) * (1.0f + bf_hi(nw1.x)),
                                               (bf_lo(hv1.y) * inv_r) * (1.0f + bf_lo(nw1.y)),
                                               (bf_hi(hv1.y) * inv_r) * (1.0f + bf_hi(nw1.y)));
            const float4   x3    = make_float4((bf_lo(hv1.z) * inv_r) * (1.0f + bf_lo(nw1.z)),
                                               (bf_hi(hv1.z) * inv_r) * (1.0f + bf_hi(nw1.z)),
                                               (bf_lo(hv1.w) * inv_r) * (1.0f + bf_lo(nw1.w)),
                                               (bf_hi(hv1.w) * inv_r) * (1.0f + bf_hi(nw1.w)));
            if (blockIdx.x == 0u) {
                *reinterpret_cast<float4*>(hnw + c)       = x0;
                *reinterpret_cast<float4*>(hnw + c + 4u)  = x1;
                *reinterpret_cast<float4*>(hnw + c + 8u)  = x2;
                *reinterpret_cast<float4*>(hnw + c + 12u) = x3;
            }
            a0 = dot16_i8(w0_cur, x0, x1, x2, x3, a0);
            if (has_r1) a1 = dot16_i8(w1_cur, x0, x1, x2, x3, a1);
            w0_cur = w0_nxt;
            w1_cur = w1_nxt;
        }
    } else if (inj != nullptr) {
        const uint16_t* wb0    = w_inj + uint64_t(row0 - lowrank) * 8192u + tid * 8u;
        const uint16_t* wb1    = w_inj + uint64_t(r1 - lowrank) * 8192u + tid * 8u;
        uint4           w0_cur = *reinterpret_cast<const uint4*>(wb0);
        uint4           w1_cur = has_r1 ? *reinterpret_cast<const uint4*>(wb1) : z4;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            uint4 w0_nxt = z4;
            uint4 w1_nxt = z4;
            if (j + 1u < 4u) {
                w0_nxt = *reinterpret_cast<const uint4*>(wb0 + (j + 1u) * 2048u);
                if (has_r1) w1_nxt = *reinterpret_cast<const uint4*>(wb1 + (j + 1u) * 2048u);
            }
            const uint4  hv    = s_h[j][tid];
            const uint4  nw    = *reinterpret_cast<const uint4*>(norm_w + (j * 256u + tid) * 8u);
            const float  inv_r = s_inv[j];
            const float4 x0    = make_float4((bf_lo(hv.x) * inv_r) * (1.0f + bf_lo(nw.x)),
                                             (bf_hi(hv.x) * inv_r) * (1.0f + bf_hi(nw.x)),
                                             (bf_lo(hv.y) * inv_r) * (1.0f + bf_lo(nw.y)),
                                             (bf_hi(hv.y) * inv_r) * (1.0f + bf_hi(nw.y)));
            const float4 x1    = make_float4((bf_lo(hv.z) * inv_r) * (1.0f + bf_lo(nw.z)),
                                             (bf_hi(hv.z) * inv_r) * (1.0f + bf_hi(nw.z)),
                                             (bf_lo(hv.w) * inv_r) * (1.0f + bf_lo(nw.w)),
                                             (bf_hi(hv.w) * inv_r) * (1.0f + bf_hi(nw.w)));
            a0 = dot8(w0_cur, x0, x1, a0);
            if (has_r1) a1 = dot8(w1_cur, x0, x1, a1);
            w0_cur = w0_nxt;
            w1_cur = w1_nxt;
        }
    }

    a0 = wave32_sum(a0);
    a1 = wave32_sum(a1);
    if (lane == 0u) {
        s_red[0][wave] = a0;
        s_red[1][wave] = a1;
    }
    const float sc0 = (tid == 0u && row0 < lowrank) ? w_down_s[row0] : 0.0f;
    const float sc1 = (tid == 1u && has_r1 && r1 < lowrank) ? w_down_s[r1] : 0.0f;
    q4_lds_barrier();
    if (tid < 2u) {
        const uint32_t r = row0 + tid;
        if (r < rows) {
            float sum = s_red[tid][0];
#pragma unroll
            for (uint32_t w = 1u; w < kWaves; ++w) sum += s_red[tid][w];
            const float sc = (tid == 0u) ? sc0 : sc1;
            if (r < lowrank) {
                dws[r] = silu_f32((sum * sc) / 4.0f);
            } else if (inj != nullptr) {
                inj[r - lowrank] = 2.0f * sigmoid_f32(sum / 4.0f);
            }
        }
    }
}

constexpr uint32_t kXUpCols = 2u;

// Low-VGPR streaming Class X up+mix for T == 1: keeps only 2 streams of W_up in flight (cur + nxt prefetch)
// so occupancy doubles while maintaining 0-bit-diff with k_hc_up_mix_x<NS> (`T >= 2`).
template <uint32_t NS>
__global__ __launch_bounds__(kUpThreads) void k_hc_up_mix_x_t1(const float* __restrict__ hn,
                                                               const float* __restrict__ dws,
                                                               const uint16_t* __restrict__ w_up,
                                                               uint16_t* __restrict__ x_out,
                                                               uint32_t hidden, uint32_t lowrank) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t d0   = (blockIdx.x * kUpWaves + (threadIdx.x >> 5)) * kXUpCols;
    if (d0 >= hidden) return;  // wave-uniform; no barriers
    const bool     has_d1 = (d0 + 1u) < hidden;
    const uint32_t c      = lane * 8u;
    const bool     active = c < lowrank;
    float4 x0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), x1 = x0;
    if (active) {
        x0 = *reinterpret_cast<const float4*>(dws + c);
        x1 = *reinterpret_cast<const float4*>(dws + c + 4u);
    }
    const uint16_t* base_row = w_up + uint64_t(d0) * lowrank + c;
    const uint64_t  s_stride = uint64_t(hidden) * lowrank;
    uint4 wa_cur = active ? *reinterpret_cast<const uint4*>(base_row) : make_uint4(0u, 0u, 0u, 0u);
    uint4 wb_cur = (active && has_d1) ? *reinterpret_cast<const uint4*>(base_row + lowrank) : make_uint4(0u, 0u, 0u, 0u);
    const float* hnr = hn + d0;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
#pragma unroll
    for (uint32_t s = 0u; s < NS; ++s) {
        uint4 wa_nxt = make_uint4(0u, 0u, 0u, 0u);
        uint4 wb_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (s + 1u < NS && active) {
            const uint16_t* nrow = base_row + uint64_t(s + 1u) * s_stride;
            wa_nxt = *reinterpret_cast<const uint4*>(nrow);
            if (has_d1) wb_nxt = *reinterpret_cast<const uint4*>(nrow + lowrank);
        }
        const float da = wave32_sum(dot8(wa_cur, x0, x1, 0.0f));
        const float db = wave32_sum(dot8(wb_cur, x0, x1, 0.0f));
        if (lane == 0u) {
            acc0 = fmaf(sigmoid_f32(da), hnr[uint64_t(s) * hidden], acc0);
            if (has_d1) acc1 = fmaf(sigmoid_f32(db), hnr[uint64_t(s) * hidden + 1u], acc1);
        }
        wa_cur = wa_nxt;
        wb_cur = wb_nxt;
    }
    if (lane == 0u) {
        uint16_t* xo = x_out + d0;
        xo[0] = f2bf_rne(acc0 / float(NS));
        if (has_d1) xo[1] = f2bf_rne(acc1 / float(NS));
    }
}

// [12-3] Commit operands of the fused write + norm + down (k_hc_write_norm_down_x_i8). That kernel has every block
// read the WHOLE pre-write residual and the pre-write gains, so it cannot store either in place (a block that had not
// read them yet would apply the write twice / use the new gains): it stages bf16(h + inj * y) and the new gains in the
// workspace, and the up + mix launch that follows it (kCommit == true) copies them over the live buffers. The up + mix
// grid partitions the hidden columns (16 per block) and reads neither h nor inj, so the copy is race-free; the
// staging is complete because the fused kernel precedes this launch on the stream.
struct HcCommit {
    uint16_t*       h;        // BF16 [T, 4, H]  live residual (dst)
    const uint16_t* h_new;    // BF16 [T, 4, H]  staged post-write residual (src)
    float*          inj;      // F32  [T, 4]     live gains (dst)
    const float*    inj_new;  // F32  [T, 4]     staged gains of this collapse (src)
};

// Block b owns hidden columns [16 b, 16 b + 16) of the 4 streams of tokens [t0, t0 + nt), nt <= 16: thread
// tid < 8 nt copies one uint4 (8 BF16) = token tid >> 3, stream (tid >> 1) & 3, half tid & 1. Block 0 threads
// [128, 128 + nt) copy the 4 gains of one token each. Pure 16 B copies (H % 16 == 0, 16 B aligned views).
__device__ __forceinline__ void hc_commit_cols(const HcCommit& cm, uint32_t t0, uint32_t nt, uint32_t hidden) {
    const uint32_t tid = threadIdx.x;
    const uint32_t d0  = blockIdx.x * (2u * kWaves);
    if (d0 < hidden && tid < 8u * nt) {
        const uint32_t t = t0 + (tid >> 3);
        const uint32_t s = (tid >> 1) & 3u;
        const uint64_t o = (uint64_t(t) * 4u + s) * hidden + d0 + (tid & 1u) * 8u;
        *reinterpret_cast<uint4*>(cm.h + o) = *reinterpret_cast<const uint4*>(cm.h_new + o);
    }
    if (blockIdx.x == 0u && tid >= 128u && tid < 128u + nt) {
        const uint64_t o = uint64_t(t0 + (tid - 128u)) * 4u;
        *reinterpret_cast<float4*>(cm.inj + o) = *reinterpret_cast<const float4*>(cm.inj_new + o);
    }
}

// High-BW uint4 (16B) T == 1 up+mix: dws[256] staged in 1 KiB LDS; 128 blocks = 2 blocks/CU for H=2048 (8 waves x 2
// columns/wave; each 16-lane half-wave owns one column and 16B-aligned uint4 int8 weight chunks -> 512 contiguous bytes
// per wave load) with 2-stage register prefetch over s = 0..NS-1. Exact 0-bit-diff vs k_hc_up_mix_x_i8_t1 /
// k_hc_up_mix_x_i8 via group16_sum(p_even + p_odd). PRIV=0.
// kCommit (NS == 4 only): additionally commits the staged residual / gains of the fused write (HcCommit above); the
// up + mix arithmetic is untouched (kCommit == false compiles to the pre-[12-3] kernel, `cm` unused).
template <uint32_t NS, bool kCommit>
__global__ __launch_bounds__(kThreads) void k_hc_up_mix_x_i8_t1_vec16(const float* __restrict__ hn,
                                                                      const float* __restrict__ dws,
                                                                      const int8_t* __restrict__ w_up_i8,
                                                                      const float* __restrict__ w_up_s,
                                                                      uint16_t* __restrict__ x_out, uint32_t hidden,
                                                                      uint32_t lowrank, const HcCommit cm) {
    __shared__ __align__(16) float s_dws[256u];  // 1 KiB LDS (16B-aligned for float4 loads)
    const uint32_t   tid = threadIdx.x;
    if constexpr (kCommit) {
        static_assert(NS == 4u, "commit is specialized for hc == 4");
        hc_commit_cols(cm, 0u, 1u, hidden);
    } else {
        (void)cm;
    }
    if (tid < lowrank) s_dws[tid] = dws[tid];
    q4_lds_barrier();

    const uint32_t lane = tid & 31u;
    const uint32_t wid  = tid >> 5;
    const uint32_t sub  = lane & 15u;
    const uint32_t half = lane >> 4;
    const uint32_t d    = (blockIdx.x * kWaves + wid) * 2u + half;
    if (d >= hidden) return;  // half-wave uniform; barrier already passed

    const uint32_t c      = sub * 16u;
    const bool     active = c < lowrank;
    float4         x0     = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4         x1     = x0;
    float4         x2     = x0;
    float4         x3     = x0;
    if (active) {
        x0 = *reinterpret_cast<const float4*>(s_dws + c);
        x1 = *reinterpret_cast<const float4*>(s_dws + c + 4u);
        x2 = *reinterpret_cast<const float4*>(s_dws + c + 8u);
        x3 = *reinterpret_cast<const float4*>(s_dws + c + 12u);
    }

    const int8_t*  w_base   = w_up_i8 + uint64_t(d) * lowrank + c;
    const uint64_t s_stride = uint64_t(hidden) * lowrank;
    uint4          w_cur    = active ? *reinterpret_cast<const uint4*>(w_base) : make_uint4(0u, 0u, 0u, 0u);
    float          ws_s[NS]{};
    float          hn_s[NS]{};
    if (sub == 0u) {
#pragma unroll
        for (uint32_t s = 0u; s < NS; ++s) {
            const uint64_t off = uint64_t(s) * hidden + d;
            ws_s[s]            = w_up_s[off];
            hn_s[s]            = hn[off];
        }
    }

    float acc = 0.0f;
#pragma unroll
    for (uint32_t s = 0u; s < NS; ++s) {
        uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (s + 1u < NS && active) {
            w_nxt = *reinterpret_cast<const uint4*>(w_base + uint64_t(s + 1u) * s_stride);
        }
        const float p0 = dot8_i8(make_uint2(w_cur.x, w_cur.y), x0, x1, 0.0f);
        const float p1 = dot8_i8(make_uint2(w_cur.z, w_cur.w), x2, x3, 0.0f);
        const float dp = group16_sum(p0 + p1);
        if (sub == 0u) {
            acc = fmaf(sigmoid_f32(dp * ws_s[s]), hn_s[s], acc);
        }
        w_cur = w_nxt;
    }
    if (sub == 0u) {
        x_out[d] = f2bf_rne(acc / float(NS));
    }
}

// Class X up + mix: grid (ceil(H / 16)', ceil(T / 16)), block 256; wave -> the two hidden indices d0 = 2 w', d0 + 1
// (d0 + 1 absent for odd H: wave-uniform flag), NS = hc register-resident W_up rows per index (lane holds 8 of the
// <= 256 low-rank columns of each; rows s*H + d0 and s*H + d0 + 1 are adjacent, 1 KB contiguous per s), loops over
// <= 16 tokens; the dws chunk of each token is loaded once for both indices. Per index exactly the arithmetic of
// k_hc_up_mix (bit-identical to it), so each token row is independent of the group size.

template <uint32_t NS>
__global__ __launch_bounds__(kUpThreads) void k_hc_up_mix_x(const float* __restrict__ hn, const float* __restrict__ dws,
                                                            const uint16_t* __restrict__ w_up,
                                                            uint16_t* __restrict__ x_out, uint32_t num_tokens,
                                                            uint32_t hidden, uint32_t lowrank) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t d0   = (blockIdx.x * kUpWaves + (threadIdx.x >> 5)) * kXUpCols;
    if (d0 >= hidden) return;  // wave-uniform; no barriers in this kernel
    const bool     has_d1 = (d0 + 1u) < hidden;  // wave-uniform
    const uint32_t t0 = blockIdx.y * kXTokens;
    const uint32_t nt = (num_tokens - t0) < kXTokens ? (num_tokens - t0) : kXTokens;
    const uint32_t c  = lane * 8u;
    const bool     active = c < lowrank;
    uint4 wa[NS];
    uint4 wb[NS];
#pragma unroll
    for (uint32_t s = 0; s < NS; ++s) {
        wa[s] = make_uint4(0u, 0u, 0u, 0u);
        wb[s] = make_uint4(0u, 0u, 0u, 0u);
        if (active) {
            const uint16_t* row = w_up + uint64_t(s * hidden + d0) * lowrank + c;
            wa[s] = *reinterpret_cast<const uint4*>(row);
            if (has_d1) wb[s] = *reinterpret_cast<const uint4*>(row + lowrank);
        }
    }
    for (uint32_t t = 0; t < nt; ++t) {
        const float* dr = dws + uint64_t(t0 + t) * lowrank;
        float4 x0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), x1 = x0;
        if (active) {
            x0 = *reinterpret_cast<const float4*>(dr + c);
            x1 = *reinterpret_cast<const float4*>(dr + c + 4u);
        }
        float da[NS];
        float db[NS];
#pragma unroll
        for (uint32_t s = 0; s < NS; ++s) {
            da[s] = wave32_sum(dot8(wa[s], x0, x1, 0.0f));
            db[s] = wave32_sum(dot8(wb[s], x0, x1, 0.0f));
        }
        if (lane == 0u) {
            const float* hnr  = hn + uint64_t(t0 + t) * NS * hidden;
            float        acc0 = 0.0f;
            float        acc1 = 0.0f;
#pragma unroll
            for (uint32_t s = 0u; s < NS; ++s) {
                acc0 = fmaf(sigmoid_f32(da[s]), hnr[s * hidden + d0], acc0);
                if (has_d1) acc1 = fmaf(sigmoid_f32(db[s]), hnr[s * hidden + d0 + 1u], acc1);
            }
            uint16_t* xo = x_out + uint64_t(t0 + t) * hidden + d0;
            xo[0] = f2bf_rne(acc0 / float(NS));
            if (has_d1) xo[1] = f2bf_rne(acc1 / float(NS));
        }
    }
}

template <uint32_t NS>
__global__ __launch_bounds__(kUpThreads) void k_hc_up_mix_x_i8_t1(const float* __restrict__ hn,
                                                                  const float* __restrict__ dws,
                                                                  const int8_t* __restrict__ w_up_i8,
                                                                  const float* __restrict__ w_up_s,
                                                                  uint16_t* __restrict__ x_out,
                                                                  uint32_t hidden, uint32_t lowrank) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t d0   = (blockIdx.x * kUpWaves + (threadIdx.x >> 5)) * kXUpCols;
    if (d0 >= hidden) return;
    const bool     has_d1 = (d0 + 1u) < hidden;
    const uint32_t c      = lane * 8u;
    const bool     active = c < lowrank;
    float4 x0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), x1 = x0;
    if (active) {
        x0 = *reinterpret_cast<const float4*>(dws + c);
        x1 = *reinterpret_cast<const float4*>(dws + c + 4u);
    }
    const int8_t*  base_row = w_up_i8 + uint64_t(d0) * lowrank + c;
    const uint64_t s_stride = uint64_t(hidden) * lowrank;
    uint2 wa_cur = active ? *reinterpret_cast<const uint2*>(base_row) : make_uint2(0u, 0u);
    uint2 wb_cur = (active && has_d1) ? *reinterpret_cast<const uint2*>(base_row + lowrank) : make_uint2(0u, 0u);
    const float* hnr = hn + d0;
    float        sa[NS]{}, sb[NS]{}, ha[NS]{}, hb[NS]{};
    if (lane == 0u) {
#pragma unroll
        for (uint32_t s = 0u; s < NS; ++s) {
            const uint64_t off = uint64_t(s) * hidden;
            const float*   sp  = w_up_s + off + d0;
            const float*   hp  = hnr + off;
            // d0 is even: one 8 B load of the (d0, d0 + 1) pair when the address is 8 B aligned (same values).
            if (has_d1 && ((reinterpret_cast<uintptr_t>(sp) & 7u) == 0u)) {
                const float2 sv = *reinterpret_cast<const float2*>(sp);
                sa[s]           = sv.x;
                sb[s]           = sv.y;
            } else {
                sa[s] = sp[0];
                sb[s] = has_d1 ? sp[1] : 0.0f;
            }
            if (has_d1 && ((reinterpret_cast<uintptr_t>(hp) & 7u) == 0u)) {
                const float2 hv2 = *reinterpret_cast<const float2*>(hp);
                ha[s]            = hv2.x;
                hb[s]            = hv2.y;
            } else {
                ha[s] = hp[0];
                hb[s] = has_d1 ? hp[1] : 0.0f;
            }
        }
    }
    float da[NS]{}, db[NS]{};
#pragma unroll
    for (uint32_t s = 0u; s < NS; ++s) {
        uint2 wa_nxt = make_uint2(0u, 0u);
        uint2 wb_nxt = make_uint2(0u, 0u);
        if (s + 1u < NS && active) {
            const int8_t* nrow = base_row + uint64_t(s + 1u) * s_stride;
            wa_nxt = *reinterpret_cast<const uint2*>(nrow);
            if (has_d1) wb_nxt = *reinterpret_cast<const uint2*>(nrow + lowrank);
        }
        da[s]  = wave32_sum(dot8_i8(wa_cur, x0, x1, 0.0f));
        db[s]  = wave32_sum(dot8_i8(wb_cur, x0, x1, 0.0f));
        wa_cur = wa_nxt;
        wb_cur = wb_nxt;
    }
    if (lane == 0u) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
#pragma unroll
        for (uint32_t s = 0u; s < NS; ++s) {
            acc0 = fmaf(sigmoid_f32(da[s] * sa[s]), ha[s], acc0);
            if (has_d1) acc1 = fmaf(sigmoid_f32(db[s] * sb[s]), hb[s], acc1);
        }
        uint16_t* xo = x_out + d0;
        xo[0] = f2bf_rne(acc0 / float(NS));
        if (has_d1) xo[1] = f2bf_rne(acc1 / float(NS));
    }
}

template <uint32_t NS>
__global__ __launch_bounds__(kUpThreads) void k_hc_up_mix_x_i8(const float* __restrict__ hn,
                                                               const float* __restrict__ dws,
                                                               const int8_t* __restrict__ w_up_i8,
                                                               const float* __restrict__ w_up_s,
                                                               uint16_t* __restrict__ x_out, uint32_t num_tokens,
                                                               uint32_t hidden, uint32_t lowrank) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t d0   = (blockIdx.x * kUpWaves + (threadIdx.x >> 5)) * kXUpCols;
    if (d0 >= hidden) return;
    const bool     has_d1 = (d0 + 1u) < hidden;
    const uint32_t t0 = blockIdx.y * kXTokens;
    const uint32_t nt = (num_tokens - t0) < kXTokens ? (num_tokens - t0) : kXTokens;
    const uint32_t c  = lane * 8u;
    const bool     active = c < lowrank;
    uint2 wa[NS];
    uint2 wb[NS];
    float sa[NS];
    float sb[NS];
#pragma unroll
    for (uint32_t s = 0; s < NS; ++s) {
        wa[s] = make_uint2(0u, 0u);
        wb[s] = make_uint2(0u, 0u);
        sa[s] = 0.0f;
        sb[s] = 0.0f;
        if (active) {
            const int8_t* row = w_up_i8 + uint64_t(s * hidden + d0) * lowrank + c;
            wa[s] = *reinterpret_cast<const uint2*>(row);
            if (has_d1) wb[s] = *reinterpret_cast<const uint2*>(row + lowrank);
        }
        sa[s] = w_up_s[uint64_t(s) * hidden + d0];
        if (has_d1) sb[s] = w_up_s[uint64_t(s) * hidden + d0 + 1u];
    }
    for (uint32_t t = 0; t < nt; ++t) {
        const float* dr = dws + uint64_t(t0 + t) * lowrank;
        float4 x0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), x1 = x0;
        if (active) {
            x0 = *reinterpret_cast<const float4*>(dr + c);
            x1 = *reinterpret_cast<const float4*>(dr + c + 4u);
        }
        float da[NS];
        float db[NS];
#pragma unroll
        for (uint32_t s = 0; s < NS; ++s) {
            da[s] = wave32_sum(dot8_i8(wa[s], x0, x1, 0.0f)) * sa[s];
            db[s] = wave32_sum(dot8_i8(wb[s], x0, x1, 0.0f)) * sb[s];
        }
        if (lane == 0u) {
            const float* hnr  = hn + uint64_t(t0 + t) * NS * hidden;
            float        acc0 = 0.0f;
            float        acc1 = 0.0f;
#pragma unroll
            for (uint32_t s = 0u; s < NS; ++s) {
                acc0 = fmaf(sigmoid_f32(da[s]), hnr[s * hidden + d0], acc0);
                if (has_d1) acc1 = fmaf(sigmoid_f32(db[s]), hnr[s * hidden + d0 + 1u], acc1);
            }
            uint16_t* xo = x_out + uint64_t(t0 + t) * hidden + d0;
            xo[0] = f2bf_rne(acc0 / float(NS));
            if (has_d1) xo[1] = f2bf_rne(acc1 / float(NS));
        }
    }
}

// 16-lane reduce-scatter in exact group16_sum (xor 1, 2, 4, 8) IEEE addition order:
// lane sub (0..15) receives group16_sum(v[sub]) in 15 shuffles instead of 64.
__device__ __forceinline__ float reduce_scatter16(
    float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7,
    float v8, float v9, float v10, float v11, float v12, float v13, float v14, float v15, uint32_t sub) {
    const bool  b0 = (sub & 1u) != 0u;
    const float s0 = b0 ? v0 : v1;   const float r0 = (b0 ? v1 : v0)   + __shfl_xor(s0, 1, 32);
    const float s1 = b0 ? v2 : v3;   const float r1 = (b0 ? v3 : v2)   + __shfl_xor(s1, 1, 32);
    const float s2 = b0 ? v4 : v5;   const float r2 = (b0 ? v5 : v4)   + __shfl_xor(s2, 1, 32);
    const float s3 = b0 ? v6 : v7;   const float r3 = (b0 ? v7 : v6)   + __shfl_xor(s3, 1, 32);
    const float s4 = b0 ? v8 : v9;   const float r4 = (b0 ? v9 : v8)   + __shfl_xor(s4, 1, 32);
    const float s5 = b0 ? v10 : v11; const float r5 = (b0 ? v11 : v10) + __shfl_xor(s5, 1, 32);
    const float s6 = b0 ? v12 : v13; const float r6 = (b0 ? v13 : v12) + __shfl_xor(s6, 1, 32);
    const float s7 = b0 ? v14 : v15; const float r7 = (b0 ? v15 : v14) + __shfl_xor(s7, 1, 32);
    const bool  b1 = (sub & 2u) != 0u;
    const float t0 = b1 ? r0 : r1;   const float q0 = (b1 ? r1 : r0)   + __shfl_xor(t0, 2, 32);
    const float t1 = b1 ? r2 : r3;   const float q1 = (b1 ? r3 : r2)   + __shfl_xor(t1, 2, 32);
    const float t2 = b1 ? r4 : r5;   const float q2 = (b1 ? r5 : r4)   + __shfl_xor(t2, 2, 32);
    const float t3 = b1 ? r6 : r7;   const float q3 = (b1 ? r7 : r6)   + __shfl_xor(t3, 2, 32);
    const bool  b2 = (sub & 4u) != 0u;
    const float u0 = b2 ? q0 : q1;   const float p0 = (b2 ? q1 : q0)   + __shfl_xor(u0, 4, 32);
    const float u1 = b2 ? q2 : q3;   const float p1 = (b2 ? q3 : q2)   + __shfl_xor(u1, 4, 32);
    const bool  b3 = (sub & 8u) != 0u;
    const float w0 = b3 ? p0 : p1;
    return (b3 ? p1 : p0) + __shfl_xor(w0, 8, 32);
}

// Multi-token uint4 (16B) coalesced up+mix (MAGNETO_Q4_HC_X_MTILE, default 1; NS == 4):
// stages dws[nt][lowrank] in 16 KiB LDS, holds W_up_i8 register-resident across all nt <= 16 tokens,
// tiles 4 tokens per step in registers, uses 15-shuffle reduce_scatter16 (exact group16_sum IEEE order),
// and computes all 16 sigmoid_f32 + hn loads in parallel across the 16 lanes of each half-wave
// while preserving exact 0-bit-diff vs k_hc_up_mix_x_i8_t1_vec16<4u>.
// kCommit: see HcCommit / k_hc_up_mix_x_i8_t1_vec16 (commit of the fused write; up + mix arithmetic untouched).
template <uint32_t NS, bool kCommit>
__global__ __launch_bounds__(kThreads) void k_hc_up_mix_x_i8_mt_vec16(
    const float* __restrict__ hn, const float* __restrict__ dws, const int8_t* __restrict__ w_up_i8,
    const float* __restrict__ w_up_s, uint16_t* __restrict__ x_out, uint32_t num_tokens, uint32_t hidden,
    uint32_t lowrank, const HcCommit cm) {
    static_assert(NS == 4u, "k_hc_up_mix_x_i8_mt_vec16 specialized for hc == 4");
    __shared__ __align__(16) float s_dws[kXTokens][256u];  // 16 KiB LDS
    const uint32_t t0 = blockIdx.y * kXTokens;
    if (t0 >= num_tokens) return;  // block-uniform before barrier
    const uint32_t nt  = (num_tokens - t0) < kXTokens ? (num_tokens - t0) : kXTokens;
    const uint32_t tid = threadIdx.x;

    const uint32_t lane = tid & 31u;
    const uint32_t wid  = tid >> 5;
    const uint32_t sub  = lane & 15u;
    const uint32_t half = lane >> 4;
    const uint32_t d    = (blockIdx.x * kWaves + wid) * 2u + half;
    const bool     d_ok = d < hidden;  // half-wave uniform

    // [P14b] Every global operand of the half-wave goes out BEFORE the dws LDS stage + barrier, so the W_up / scale /
    // hn latencies overlap the stage instead of following it: the 4 W_up uint4 of the lane, the scale of its
    // (token, stream) owner slot, and that slot's hn of EVERY 4-token batch (<= 4 batches of a 16-token group; constant
    // register indices, PRIV = 0). Loaded values and all arithmetic are those of the pre-P14b kernel (0-bit-diff).
    const uint32_t c        = sub * 16u;
    const bool     active   = d_ok && c < lowrank;
    const int8_t*  w_base   = w_up_i8 + uint64_t(d_ok ? d : 0u) * lowrank + c;
    const uint64_t s_stride = uint64_t(hidden) * lowrank;
    uint4          w0       = make_uint4(0u, 0u, 0u, 0u);
    uint4          w1       = w0, w2 = w0, w3 = w0;
    if (active) {
        w0 = *reinterpret_cast<const uint4*>(w_base);
        w1 = *reinterpret_cast<const uint4*>(w_base + s_stride);
        w2 = *reinterpret_cast<const uint4*>(w_base + 2ull * s_stride);
        w3 = *reinterpret_cast<const uint4*>(w_base + 3ull * s_stride);
    }
    const uint32_t m_owner = sub >> 2;
    const uint32_t s_owner = sub & 3u;
    const float    ws_mine = d_ok ? w_up_s[uint64_t(s_owner) * hidden + d] : 0.0f;
    float          hv[4];
#pragma unroll
    for (uint32_t b = 0u; b < 4u; ++b) {
        const uint32_t tok = b * 4u + m_owner;  // == tb + m_owner of batch b; valid <=> m_owner < nm
        hv[b] = (d_ok && tok < nt) ? hn[(uint64_t(t0 + tok) * 4u + s_owner) * hidden + d] : 0.0f;
    }

    if constexpr (kCommit) {
        hc_commit_cols(cm, t0, nt, hidden);
    } else {
        (void)cm;
    }
    if (tid < lowrank) {
        for (uint32_t t = 0u; t < nt; ++t) {
            s_dws[t][tid] = dws[uint64_t(t0 + t) * lowrank + tid];
        }
    }
    q4_lds_barrier();
    if (!d_ok) return;  // half-wave uniform; barrier already passed

    auto load_dws = [&](uint32_t t_idx, float4& x0, float4& x1, float4& x2, float4& x3) {
        x0 = *reinterpret_cast<const float4*>(&s_dws[t_idx][c]);
        x1 = *reinterpret_cast<const float4*>(&s_dws[t_idx][c + 4u]);
        x2 = *reinterpret_cast<const float4*>(&s_dws[t_idx][c + 8u]);
        x3 = *reinterpret_cast<const float4*>(&s_dws[t_idx][c + 12u]);
    };

#pragma unroll
    for (uint32_t b = 0u; b < 4u; ++b) {
        const uint32_t tb = b * 4u;
        if (tb >= nt) break;  // block-uniform
        const uint32_t nm = (nt - tb) < 4u ? (nt - tb) : 4u;
        float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
        float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
        float d20 = 0.0f, d21 = 0.0f, d22 = 0.0f, d23 = 0.0f;
        float d30 = 0.0f, d31 = 0.0f, d32 = 0.0f, d33 = 0.0f;
        if (active) {
            float4 x0, x1, x2, x3;
            load_dws(tb, x0, x1, x2, x3);
            d00 = dot8_i8(make_uint2(w0.x, w0.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w0.z, w0.w), x2, x3, 0.0f);
            d01 = dot8_i8(make_uint2(w1.x, w1.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w1.z, w1.w), x2, x3, 0.0f);
            d02 = dot8_i8(make_uint2(w2.x, w2.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w2.z, w2.w), x2, x3, 0.0f);
            d03 = dot8_i8(make_uint2(w3.x, w3.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w3.z, w3.w), x2, x3, 0.0f);
            if (nm > 1u) {
                load_dws(tb + 1u, x0, x1, x2, x3);
                d10 = dot8_i8(make_uint2(w0.x, w0.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w0.z, w0.w), x2, x3, 0.0f);
                d11 = dot8_i8(make_uint2(w1.x, w1.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w1.z, w1.w), x2, x3, 0.0f);
                d12 = dot8_i8(make_uint2(w2.x, w2.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w2.z, w2.w), x2, x3, 0.0f);
                d13 = dot8_i8(make_uint2(w3.x, w3.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w3.z, w3.w), x2, x3, 0.0f);
            }
            if (nm > 2u) {
                load_dws(tb + 2u, x0, x1, x2, x3);
                d20 = dot8_i8(make_uint2(w0.x, w0.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w0.z, w0.w), x2, x3, 0.0f);
                d21 = dot8_i8(make_uint2(w1.x, w1.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w1.z, w1.w), x2, x3, 0.0f);
                d22 = dot8_i8(make_uint2(w2.x, w2.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w2.z, w2.w), x2, x3, 0.0f);
                d23 = dot8_i8(make_uint2(w3.x, w3.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w3.z, w3.w), x2, x3, 0.0f);
            }
            if (nm > 3u) {
                load_dws(tb + 3u, x0, x1, x2, x3);
                d30 = dot8_i8(make_uint2(w0.x, w0.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w0.z, w0.w), x2, x3, 0.0f);
                d31 = dot8_i8(make_uint2(w1.x, w1.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w1.z, w1.w), x2, x3, 0.0f);
                d32 = dot8_i8(make_uint2(w2.x, w2.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w2.z, w2.w), x2, x3, 0.0f);
                d33 = dot8_i8(make_uint2(w3.x, w3.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w3.z, w3.w), x2, x3, 0.0f);
            }
        }
        const float dp_mine = reduce_scatter16(d00, d01, d02, d03, d10, d11, d12, d13, d20, d21, d22, d23, d30,
                                               d31, d32, d33, sub);
        const float sig_val = sigmoid_f32(dp_mine * ws_mine);
        const float hn_val  = hv[b];  // prefetched: (m_owner < nm) ? hn[t0 + tb + m_owner, s_owner, d] : 0
        const uint32_t src_base = (lane & 16u) + (sub & 3u) * 4u;
        float          acc      = 0.0f;
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const float sg = __shfl(sig_val, int(src_base + s), 32);
            const float hs = __shfl(hn_val, int(src_base + s), 32);
            acc            = fmaf(sg, hs, acc);
        }
        if (sub < 4u && sub < nm) {
            x_out[uint64_t(t0 + tb + sub) * hidden + d] = f2bf_rne(acc / 4.0f);
        }
    }
}

// write: thread -> one element of h (in place).
template <bool kYBf16>
__global__ __launch_bounds__(256) void k_hc_write(uint16_t* __restrict__ h, const void* __restrict__ y,
                                                  const float* __restrict__ inj, uint32_t num_tokens,
                                                  uint32_t hidden, uint32_t hc) {
    const uint64_t n      = uint64_t(num_tokens) * hc * hidden;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint64_t ts = i / hidden;  // t * hc + s
        const uint64_t t  = ts / hc;
        const uint64_t d  = i % hidden;
        float yv;
        if constexpr (kYBf16) yv = bf2f(static_cast<const uint16_t*>(y)[t * hidden + d]);
        else                  yv = static_cast<const float*>(y)[t * hidden + d];
        h[i] = f2bf_rne(bf2f(h[i]) + inj[ts] * yv);
    }
}

// Vectorized 8-element coalesced write across all hc=4 streams: loads y[t, d..d+7] and inj[t, 0..3] ONCE per
// thread and updates all 4 streams via 16 B uint4 loads/stores (bit-identical to k_hc_write, zero integer divides).
template <bool kYBf16>
__global__ __launch_bounds__(256) void k_hc_write_vec8(uint16_t* __restrict__ h, const void* __restrict__ y,
                                                       const float* __restrict__ inj, uint32_t num_tokens,
                                                       uint32_t hidden) {
    const uint32_t t = blockIdx.y;
    if (t >= num_tokens) return;
    const uint32_t d = (blockIdx.x * 256u + threadIdx.x) * 8u;
    if (d >= hidden) return;

    float yv[8];
    if constexpr (kYBf16) {
        const uint4 yu = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(y) + uint64_t(t) * hidden + d);
        yv[0] = bf_lo(yu.x); yv[1] = bf_hi(yu.x);
        yv[2] = bf_lo(yu.y); yv[3] = bf_hi(yu.y);
        yv[4] = bf_lo(yu.z); yv[5] = bf_hi(yu.z);
        yv[6] = bf_lo(yu.w); yv[7] = bf_hi(yu.w);
    } else {
        const float* yp = static_cast<const float*>(y) + uint64_t(t) * hidden + d;
        const float4 y0 = *reinterpret_cast<const float4*>(yp);
        const float4 y1 = *reinterpret_cast<const float4*>(yp + 4u);
        yv[0] = y0.x; yv[1] = y0.y; yv[2] = y0.z; yv[3] = y0.w;
        yv[4] = y1.x; yv[5] = y1.y; yv[6] = y1.z; yv[7] = y1.w;
    }
    const float4 inj4  = *reinterpret_cast<const float4*>(inj + uint64_t(t) * 4u);
    const float  w[4]  = {inj4.x, inj4.y, inj4.z, inj4.w};
    const uint64_t base = uint64_t(t) * 4u * hidden + d;
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        uint4* const hp = reinterpret_cast<uint4*>(h + base + uint64_t(s) * hidden);
        const uint4  hv = *hp;
        const float  ws = w[s];
        const uint32_t p0 = bf_pack2(bf_lo(hv.x) + ws * yv[0], bf_hi(hv.x) + ws * yv[1]);
        const uint32_t p1 = bf_pack2(bf_lo(hv.y) + ws * yv[2], bf_hi(hv.y) + ws * yv[3]);
        const uint32_t p2 = bf_pack2(bf_lo(hv.z) + ws * yv[4], bf_hi(hv.z) + ws * yv[5]);
        const uint32_t p3 = bf_pack2(bf_lo(hv.w) + ws * yv[6], bf_hi(hv.w) + ws * yv[7]);
        *hp = make_uint4(p0, p1, p2, p3);
    }
}

// ---------------------------------------------------------------------------------------------------------
// [12-3] Fused hc_write + (next collapse) RMSNorm + hc_down (+ inj), Class X, T = 1..16
// ---------------------------------------------------------------------------------------------------------
// 8 elements of bf16(h + inj[s] * y): the k_hc_write_vec8 expression, verbatim (this TU is -ffp-contract=off).
__device__ __forceinline__ uint4 hc_write8(uint4 hv, float ws, float4 y0, float4 y1) {
    const uint32_t p0 = bf_pack2(bf_lo(hv.x) + ws * y0.x, bf_hi(hv.x) + ws * y0.y);
    const uint32_t p1 = bf_pack2(bf_lo(hv.y) + ws * y0.z, bf_hi(hv.y) + ws * y0.w);
    const uint32_t p2 = bf_pack2(bf_lo(hv.z) + ws * y1.x, bf_hi(hv.z) + ws * y1.y);
    const uint32_t p3 = bf_pack2(bf_lo(hv.w) + ws * y1.z, bf_hi(hv.w) + ws * y1.w);
    return make_uint4(p0, p1, p2, p3);
}

// 8 elements of hn = (h * inv_rms) * (1 + norm_w): the k_rmsnorm / k_hc_norm_down_x_i8_t1_vec16 expression, verbatim.
__device__ __forceinline__ void hc_hn8(uint4 hv, uint4 nw, float inv_r, float4& x0, float4& x1) {
    x0 = make_float4((bf_lo(hv.x) * inv_r) * (1.0f + bf_lo(nw.x)), (bf_hi(hv.x) * inv_r) * (1.0f + bf_hi(nw.x)),
                     (bf_lo(hv.y) * inv_r) * (1.0f + bf_lo(nw.y)), (bf_hi(hv.y) * inv_r) * (1.0f + bf_hi(nw.y)));
    x1 = make_float4((bf_lo(hv.z) * inv_r) * (1.0f + bf_lo(nw.z)), (bf_hi(hv.z) * inv_r) * (1.0f + bf_hi(nw.z)),
                     (bf_lo(hv.w) * inv_r) * (1.0f + bf_lo(nw.w)), (bf_hi(hv.w) * inv_r) * (1.0f + bf_hi(nw.w)));
}

// =====================================================================================================================
// [P15-W2] MAGNETO_Q4_HC_MT8 (default 1): fused norm + down for T = 2..16, kTB = 2 token batches, <= 4 KiB LDS.
// =====================================================================================================================
// Token register batch of the mt8 down kernels: batches of kHcMt8TB tokens, then (kHcMt8TB == 8 only) one remainder
// batch of 4, then (kHcMt8TB >= 4 only) one of 2, then one of 1 (compile-time sizes, so no clamped dummy tokens and every
// register-array index is a constant). The weights stay loaded ONCE for all <= 16 tokens of the group; only the
// activation batch is TB wide, and inside a batch the token loop is outermost so one token's activations are live at a
// time. TB = 2 since the ISA audit found spills at 8 (k_hc_down_x_i8_mt8_vec16 PRIV=1024 VSP=391,
// k_hc_norm_down_x_i8_mt_vec16 PRIV=1340 VSP=466) and residual ones at 4 (k_hc_down_x_i8_mt8_vec16 PRIV=188,
// k_hc_norm_down_x_i8_mt_vec16 PRIV=476 in the kNorm inj branch); the per-(row, token) arithmetic is batch-independent,
// so TB does not change a single bit.
constexpr uint32_t kHcMt8TB   = 2u;
constexpr uint32_t kHcMt8Rows = 4u;  // W_down / W_inj rows per workgroup (k_hc_down_x_i8_vec16_mt<4>)
static_assert(kHcMt8TB == 8u || kHcMt8TB == 4u || kHcMt8TB == 2u, "mt8 token batch must be 8, 4 or 2");

// Exact RMS of ONE (token, stream) row of 2048 BF16 by ONE wave, bit-identical to the 256-thread block order of
// k_hc_norm_w32_x / k_hc_norm_down_x_i8_t1_vec16 / k_rmsnorm<256>:
//   thread tau (0..255): ss_tau = fmaf chain over k = 0..7 of v^2, v = elem[k * 256 + tau], from 0.0f
//   wave w = tau >> 5  : p_w = wave32_sum over lanes tau & 31 (xor 1, 2, 4, 8, 16)
//   block              : sum = p_0 + p_1 + ... + p_7 (ascending), inv = 1 / sqrtf(sum / 2048 + eps).
// Physical lane L carries the 8 virtual threads tau = 8 L + i (i = 0..7): for each k it loads the uint4 elem[k * 256 +
// 8 L .. + 8] (coalesced 512 B per wave), so chain i takes component i. The virtual butterfly's xor 1 / 2 / 4 steps pair
// virtual threads inside one physical lane (IEEE add is commutative, so lane l's v_l + v_(l^1) equals the in-lane
// (c_i + c_(i^1)) bit for bit), xor 8 / 16 are physical xor 1 / 2 shuffles; virtual wave w's p_w then sits in physical
// lanes 4 w .. 4 w + 3 and is gathered in ascending w. No LDS, no barrier.
__device__ __forceinline__ float hc_row_inv_rms_wave(const uint16_t* __restrict__ row, uint32_t lane, float eps) {
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f, c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
    uint4 hv[8];
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) hv[k] = *reinterpret_cast<const uint4*>(row + k * 256u + lane * 8u);
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        float v;
        v  = bf_lo(hv[k].x);
        c0 = fmaf(v, v, c0);
        v  = bf_hi(hv[k].x);
        c1 = fmaf(v, v, c1);
        v  = bf_lo(hv[k].y);
        c2 = fmaf(v, v, c2);
        v  = bf_hi(hv[k].y);
        c3 = fmaf(v, v, c3);
        v  = bf_lo(hv[k].z);
        c4 = fmaf(v, v, c4);
        v  = bf_hi(hv[k].z);
        c5 = fmaf(v, v, c5);
        v  = bf_lo(hv[k].w);
        c6 = fmaf(v, v, c6);
        v  = bf_hi(hv[k].w);
        c7 = fmaf(v, v, c7);
    }
    float s = ((c0 + c1) + (c2 + c3)) + ((c4 + c5) + (c6 + c7));  // virtual xor 1, 2, 4
    s += __shfl_xor(s, 1, 32);                                     // virtual xor 8
    s += __shfl_xor(s, 2, 32);                                     // virtual xor 16
    float sum = __shfl(s, 0, 32);
#pragma unroll
    for (uint32_t w = 1u; w < kWaves; ++w) sum += __shfl(s, static_cast<int>(4u * w), 32);
    return 1.0f / sqrtf(sum / 2048.0f + eps);
}

// kNorm phase of the mt8 down body: exact inv_rms of the group's 4 nt (token, stream) rows, one wave per row, into
// s_inv[t][s], then ONE LDS barrier. Must be called by every thread of the block (block-uniform call site). The row loop
// is kept rolled (dynamic trip count; hc_row_inv_rms_wave already holds 8 uint4 per lane).
__device__ __forceinline__ void hc_mt8_inv_rms_phase(const uint16_t* __restrict__ h, uint32_t t0, uint32_t nt,
                                                     uint32_t lane, uint32_t wave, float eps, float* s_inv) {
#pragma unroll 1
    for (uint32_t ri = wave; ri < 4u * nt; ri += kWaves) {
        const float inv = hc_row_inv_rms_wave(h + uint64_t(t0 + (ri >> 2)) * 8192u + (ri & 3u) * 2048u, lane, eps);
        if (lane == 0u) s_inv[ri] = inv;  // [t][s]
    }
    q4_lds_barrier();
}

// One token batch [tb, tb + kM) of the W_down rows of an mt8 down workgroup. kNorm: the activations are hn =
// hc_hn8(h, norm_w, inv) computed on the fly from the BF16 residual (inv from s_inv[t][s]; `hnw` != nullptr also stores
// them, block (0, y) only); else they are the F32 hn rows. Per (row, token) EXACTLY the k_hc_down_x_i8_vec16_mt chain:
// dot16_i8 over k16 = 0, 1 at c = k16 * 4096 + 16 tid from 0.0f, wave32_sum, parked at s_part[(t, q)][wave].
// Token m is the OUTER loop and k16 the inner one, so only one token's x0..x3 (and kHcMt8Rows accumulators) are live at
// a time; each (row, token) chain is still 0.0f -> k16 = 0 -> k16 = 1, and its wave32_sum / s_part store follow it
// directly (disjoint s_part slots, barrier after the body) => bit-identical to the k16-outer order.
template <uint32_t kM, bool kNorm>
__device__ __forceinline__ void hc_mt8_down_batch(const float* __restrict__ hn, const uint16_t* __restrict__ h,
                                                  float* __restrict__ hnw, const uint16_t* __restrict__ norm_w,
                                                  const float* s_inv, const uint4 (&wv)[kHcMt8Rows][2], float* s_part,
                                                  uint32_t t0, uint32_t tb, uint32_t tid, uint32_t lane,
                                                  uint32_t wave) {
#pragma unroll
    for (uint32_t m = 0u; m < kM; ++m) {
        float acc[kHcMt8Rows];
#pragma unroll
        for (uint32_t q = 0u; q < kHcMt8Rows; ++q) acc[q] = 0.0f;
#pragma unroll
        for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
            const uint32_t c = k16 * 4096u + tid * 16u;
            const uint64_t o = uint64_t(t0 + tb + m) * 8192u + c;
            float4         x0, x1, x2, x3;
            if constexpr (kNorm) {
                (void)hn;
                const uint4 hv0 = *reinterpret_cast<const uint4*>(h + o);
                const uint4 hv1 = *reinterpret_cast<const uint4*>(h + o + 8u);
                const uint4 nw0 = *reinterpret_cast<const uint4*>(norm_w + c);
                const uint4 nw1 = *reinterpret_cast<const uint4*>(norm_w + c + 8u);
                const float inv = s_inv[(tb + m) * 4u + k16 * 2u + (tid >> 7)];
                hc_hn8(hv0, nw0, inv, x0, x1);
                hc_hn8(hv1, nw1, inv, x2, x3);
                if (hnw != nullptr) {
                    *reinterpret_cast<float4*>(hnw + o)       = x0;
                    *reinterpret_cast<float4*>(hnw + o + 4u)  = x1;
                    *reinterpret_cast<float4*>(hnw + o + 8u)  = x2;
                    *reinterpret_cast<float4*>(hnw + o + 12u) = x3;
                }
            } else {
                (void)h;
                (void)hnw;
                (void)norm_w;
                (void)s_inv;
                x0 = *reinterpret_cast<const float4*>(hn + o);
                x1 = *reinterpret_cast<const float4*>(hn + o + 4u);
                x2 = *reinterpret_cast<const float4*>(hn + o + 8u);
                x3 = *reinterpret_cast<const float4*>(hn + o + 12u);
            }
#pragma unroll
            for (uint32_t q = 0u; q < kHcMt8Rows; ++q) acc[q] = dot16_i8(wv[q][k16], x0, x1, x2, x3, acc[q]);
        }
#pragma unroll
        for (uint32_t q = 0u; q < kHcMt8Rows; ++q) {
            const float a = wave32_sum(acc[q]);
            if (lane == 0u) s_part[((tb + m) * kHcMt8Rows + q) * kWaves + wave] = a;
        }
    }
}

// W_inj twin: dot8 (BF16 weights) over j = 0..3 at c = (j * 256 + tid) * 8 = stream j, elements 8 tid .. + 8. Same
// token-outer / j-inner order: per (row, token) 0.0f -> j = 0 -> 1 -> 2 -> 3, then its wave32_sum / s_part store.
template <uint32_t kM, bool kNorm>
__device__ __forceinline__ void hc_mt8_inj_batch(const float* __restrict__ hn, const uint16_t* __restrict__ h,
                                                 const uint16_t* __restrict__ norm_w, const float* s_inv,
                                                 const uint4 (&wv)[kHcMt8Rows][4], float* s_part, uint32_t t0,
                                                 uint32_t tb, uint32_t tid, uint32_t lane, uint32_t wave) {
#pragma unroll
    for (uint32_t m = 0u; m < kM; ++m) {
        float acc[kHcMt8Rows];
#pragma unroll
        for (uint32_t q = 0u; q < kHcMt8Rows; ++q) acc[q] = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t c = (j * 256u + tid) * 8u;
            const uint64_t o = uint64_t(t0 + tb + m) * 8192u + c;
            float4         x0, x1;
            if constexpr (kNorm) {
                (void)hn;
                const uint4 hv = *reinterpret_cast<const uint4*>(h + o);
                const uint4 nw = *reinterpret_cast<const uint4*>(norm_w + c);
                hc_hn8(hv, nw, s_inv[(tb + m) * 4u + j], x0, x1);
            } else {
                (void)h;
                (void)norm_w;
                (void)s_inv;
                x0 = *reinterpret_cast<const float4*>(hn + o);
                x1 = *reinterpret_cast<const float4*>(hn + o + 4u);
            }
#pragma unroll
            for (uint32_t q = 0u; q < kHcMt8Rows; ++q) acc[q] = dot8(wv[q][j], x0, x1, acc[q]);
        }
#pragma unroll
        for (uint32_t q = 0u; q < kHcMt8Rows; ++q) {
            const float a = wave32_sum(acc[q]);
            if (lane == 0u) s_part[((tb + m) * kHcMt8Rows + q) * kWaves + wave] = a;
        }
    }
}

// Shared body of k_hc_norm_down_x_i8_mt_vec16 (kNorm) and k_hc_down_x_i8_mt8_vec16 (!kNorm): grid (ceil(rows / 4)',
// ceil(T / 16)), block 256, 4 weight rows per WG (lowrank % 4 == 0, so a WG holds only W_down or only W_inj rows), the
// rows' weights loaded ONCE into registers and reused by every token of the 16-token group (kHcMt8TB-token register
// batches), the k_hc_down_x_i8_vec16_mt per-(row, token) arithmetic, wave-ascending LDS merge and epilogue => 0-bit-diff
// vs k_hc_down_x_i8_vec16_mt<4> / k_hc_down_x_i8_t1_vec16 / k_hc_norm_down_x_i8_t1_vec16 (rows_exact: T == 1 == T >= 2).
// kNorm additionally replaces the separate k_hc_norm_w32_x launch: every wave computes the exact inv_rms of
// (token, stream) rows wave, wave + 8, ... (hc_row_inv_rms_wave, no LDS) into s_inv; after ONE barrier the activations
// hn = hc_hn8(h, norm_w, inv) are formed on the fly from the 16 B residual loads (half the bytes of the F32 hn rows), and
// block (0, y) stores them to `hnw` for the up + mix launch (0-bit-diff vs k_hc_norm_w32_x's hn). LDS 2.3 KiB.
template <bool kNorm>
__device__ __forceinline__ void hc_mt8_down_body(const float* __restrict__ hn, const uint16_t* __restrict__ h,
                                                 const uint16_t* __restrict__ norm_w, float* __restrict__ hnw,
                                                 const int8_t* __restrict__ w_down_i8, const float* __restrict__ w_down_s,
                                                 const uint16_t* __restrict__ w_inj, float* __restrict__ dws,
                                                 float* __restrict__ inj, uint32_t num_tokens, uint32_t lowrank,
                                                 uint32_t rows, float eps, float* s_inv, float* s_part) {
    const uint32_t r0 = blockIdx.x * kHcMt8Rows;
    if (r0 >= rows) return;  // block-uniform, before any barrier
    const uint32_t nr   = (rows - r0) < kHcMt8Rows ? (rows - r0) : kHcMt8Rows;  // block-uniform, >= 1
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t t0   = blockIdx.y * kXTokens;
    const uint32_t nt   = (num_tokens - t0) < kXTokens ? (num_tokens - t0) : kXTokens;
    const bool     down = r0 < lowrank;
    if (!down && inj == nullptr) return;  // mixer: rows == lowrank, never reached (block-uniform)

    if constexpr (kNorm) {
        hc_mt8_inv_rms_phase(h, t0, nt, lane, wave, eps, s_inv);  // ends with ONE LDS barrier; zero weights live yet
    } else {
        (void)eps;
    }

    // ---- separate branch scopes: W_down is live ONLY in down, W_inj ONLY in inj; norm_w loads on the fly ----
    float* const hnw_blk = (kNorm && blockIdx.x == 0u) ? hnw : nullptr;
    uint32_t     tb      = 0u;
    if (down) {
        uint4 wvd[kHcMt8Rows][2];
#pragma unroll
        for (uint32_t q = 0u; q < kHcMt8Rows; ++q) {
            const uint32_t rq = (q < nr) ? q : 0u;  // rows beyond nr re-load row 0 (their dots are never stored)
#pragma unroll
            for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
                wvd[q][k16] = *reinterpret_cast<const uint4*>(w_down_i8 + uint64_t(r0 + rq) * 8192u + k16 * 4096u +
                                                              tid * 16u);
            }
        }
#pragma unroll 1
        for (; tb + kHcMt8TB <= nt; tb += kHcMt8TB) {
            hc_mt8_down_batch<kHcMt8TB, kNorm>(hn, h, hnw_blk, norm_w, s_inv, wvd, s_part, t0, tb, tid, lane, wave);
        }
        if constexpr (kHcMt8TB > 4u) {
            if (nt - tb >= 4u) {
                hc_mt8_down_batch<4u, kNorm>(hn, h, hnw_blk, norm_w, s_inv, wvd, s_part, t0, tb, tid, lane, wave);
                tb += 4u;
            }
        }
        if constexpr (kHcMt8TB > 2u) {
            if (nt - tb >= 2u) {
                hc_mt8_down_batch<2u, kNorm>(hn, h, hnw_blk, norm_w, s_inv, wvd, s_part, t0, tb, tid, lane, wave);
                tb += 2u;
            }
        }
        if (nt - tb >= 1u) hc_mt8_down_batch<1u, kNorm>(hn, h, hnw_blk, norm_w, s_inv, wvd, s_part, t0, tb, tid, lane, wave);
    } else {
        uint4 wvi[kHcMt8Rows][4];
#pragma unroll
        for (uint32_t q = 0u; q < kHcMt8Rows; ++q) {
            const uint32_t rq = (q < nr) ? q : 0u;  // rows beyond nr re-load row 0 (their dots are never stored)
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                wvi[q][j] = *reinterpret_cast<const uint4*>(w_inj + uint64_t(r0 + rq - lowrank) * 8192u +
                                                            (j * 256u + tid) * 8u);
            }
        }
#pragma unroll 1
        for (; tb + kHcMt8TB <= nt; tb += kHcMt8TB) {
            hc_mt8_inj_batch<kHcMt8TB, kNorm>(hn, h, norm_w, s_inv, wvi, s_part, t0, tb, tid, lane, wave);
        }
        if constexpr (kHcMt8TB > 4u) {
            if (nt - tb >= 4u) {
                hc_mt8_inj_batch<4u, kNorm>(hn, h, norm_w, s_inv, wvi, s_part, t0, tb, tid, lane, wave);
                tb += 4u;
            }
        }
        if constexpr (kHcMt8TB > 2u) {
            if (nt - tb >= 2u) {
                hc_mt8_inj_batch<2u, kNorm>(hn, h, norm_w, s_inv, wvi, s_part, t0, tb, tid, lane, wave);
                tb += 2u;
            }
        }
        if (nt - tb >= 1u) hc_mt8_inj_batch<1u, kNorm>(hn, h, norm_w, s_inv, wvi, s_part, t0, tb, tid, lane, wave);
    }
    q4_lds_barrier();

    // ---- epilogue: k_hc_down_x_i8_vec16_mt's wave-ascending merge + expressions ----
    if (tid < kXTokens * kHcMt8Rows) {
        const uint32_t q  = tid / kXTokens;
        const uint32_t tt = tid % kXTokens;
        if (tt < nt && q < nr) {
            const float* sp  = &s_part[(tt * kHcMt8Rows + q) * kWaves];
            float        sum = sp[0];
#pragma unroll
            for (uint32_t w = 1u; w < kWaves; ++w) sum += sp[w];
            const uint32_t t = t0 + tt;
            const uint32_t r = r0 + q;
            if (r < lowrank) {
                dws[uint64_t(t) * lowrank + r] = silu_f32((sum * w_down_s[r]) / 4.0f);
            } else if (inj != nullptr) {
                inj[uint64_t(t) * 4u + (r - lowrank)] = 2.0f * sigmoid_f32(sum / 4.0f);
            }
        }
    }
}

// Fused k_hc_norm_w32_x<0, false> + k_hc_down_x_i8_vec16_mt<4> (hn to `hnw` from block (0, y)). hc == 4, H == 2048.
__global__ __launch_bounds__(kThreads) void k_hc_norm_down_x_i8_mt_vec16(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, float* __restrict__ hnw,
    const int8_t* __restrict__ w_down_i8, const float* __restrict__ w_down_s, const uint16_t* __restrict__ w_inj,
    float* __restrict__ dws, float* __restrict__ inj, uint32_t num_tokens, uint32_t lowrank, uint32_t rows, float eps) {
    __shared__ float s_inv[kXTokens * 4u];                   //  256 B: [token][stream]
    __shared__ float s_part[kXTokens * kHcMt8Rows * kWaves];  // 2 KiB: [token][row][wave]
    hc_mt8_down_body<true>(nullptr, h, norm_w, hnw, w_down_i8, w_down_s, w_inj, dws, inj, num_tokens, lowrank, rows, eps,
                           s_inv, s_part);
}

// k_hc_down_x_i8_vec16_mt<4> with kHcMt8TB-token register batches (F32 hn input). hc == 4, K == 8192.
__global__ __launch_bounds__(kThreads) void k_hc_down_x_i8_mt8_vec16(
    const float* __restrict__ hn, const int8_t* __restrict__ w_down_i8, const float* __restrict__ w_down_s,
    const uint16_t* __restrict__ w_inj, float* __restrict__ dws, float* __restrict__ inj, uint32_t num_tokens,
    uint32_t lowrank, uint32_t rows) {
    __shared__ float s_part[kXTokens * kHcMt8Rows * kWaves];  // 2 KiB
    hc_mt8_down_body<false>(hn, nullptr, nullptr, nullptr, w_down_i8, w_down_s, w_inj, dws, inj, num_tokens, lowrank,
                            rows, 0.0f, nullptr, s_part);
}

// k_hc_up_mix_x_i8_mt_vec16<4, false> with the dws stage cut from 16 KiB (all 16 tokens) to ONE 4 KiB 4-token stage:
// W_up (4 uint4 per lane), the scale and every batch's hn stay register-resident for all <= 16 tokens of the group (W_up
// loaded once), the next stage's dws are prefetched into registers before the current stage's compute, and each stage
// is barrier-bracketed. The compute of a 4-token stage is the pre-P15 kernel's batch verbatim (same dot8_i8 pairs,
// reduce_scatter16, sigmoid_f32, ascending stream mean) => 0-bit-diff. No early return after the first barrier: the
// out-of-range half-waves (d >= hidden) only skip the compute.
__global__ __launch_bounds__(kThreads) void k_hc_up_mix_x_i8_mt_lds4_vec16(
    const float* __restrict__ hn, const float* __restrict__ dws, const int8_t* __restrict__ w_up_i8,
    const float* __restrict__ w_up_s, uint16_t* __restrict__ x_out, uint32_t num_tokens, uint32_t hidden,
    uint32_t lowrank) {
    __shared__ __align__(16) float s_dws[4u][256u];  // 4 KiB
    const uint32_t t0 = blockIdx.y * kXTokens;
    if (t0 >= num_tokens) return;  // block-uniform before any barrier
    const uint32_t nt  = (num_tokens - t0) < kXTokens ? (num_tokens - t0) : kXTokens;
    const uint32_t tid = threadIdx.x;

    const uint32_t lane = tid & 31u;
    const uint32_t wid  = tid >> 5;
    const uint32_t sub  = lane & 15u;
    const uint32_t half = lane >> 4;
    const uint32_t d    = (blockIdx.x * kWaves + wid) * 2u + half;
    const bool     d_ok = d < hidden;  // half-wave uniform

    const uint32_t c        = sub * 16u;
    const bool     active   = d_ok && c < lowrank;
    const int8_t*  w_base   = w_up_i8 + uint64_t(d_ok ? d : 0u) * lowrank + c;
    const uint64_t s_stride = uint64_t(hidden) * lowrank;
    uint4          w0       = make_uint4(0u, 0u, 0u, 0u);
    uint4          w1 = w0, w2 = w0, w3 = w0;
    if (active) {
        w0 = *reinterpret_cast<const uint4*>(w_base);
        w1 = *reinterpret_cast<const uint4*>(w_base + s_stride);
        w2 = *reinterpret_cast<const uint4*>(w_base + 2ull * s_stride);
        w3 = *reinterpret_cast<const uint4*>(w_base + 3ull * s_stride);
    }
    const uint32_t m_owner = sub >> 2;
    const uint32_t s_owner = sub & 3u;
    const float    ws_mine = d_ok ? w_up_s[uint64_t(s_owner) * hidden + d] : 0.0f;
    float          hv[4];
#pragma unroll
    for (uint32_t b = 0u; b < 4u; ++b) {
        const uint32_t tok = b * 4u + m_owner;
        hv[b] = (d_ok && tok < nt) ? hn[(uint64_t(t0 + tok) * 4u + s_owner) * hidden + d] : 0.0f;
    }
    // Stage-0 dws in registers (thread tid < lowrank owns column tid of the 4 stage tokens).
    const bool col_ok = tid < lowrank;
    float      pf[4];
#pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m) pf[m] = (col_ok && m < nt) ? dws[uint64_t(t0 + m) * lowrank + tid] : 0.0f;

    auto load_dws = [&](uint32_t m, float4& x0, float4& x1, float4& x2, float4& x3) {
        x0 = *reinterpret_cast<const float4*>(&s_dws[m][c]);
        x1 = *reinterpret_cast<const float4*>(&s_dws[m][c + 4u]);
        x2 = *reinterpret_cast<const float4*>(&s_dws[m][c + 8u]);
        x3 = *reinterpret_cast<const float4*>(&s_dws[m][c + 12u]);
    };

#pragma unroll
    for (uint32_t b = 0u; b < 4u; ++b) {
        const uint32_t tb = b * 4u;
        if (tb >= nt) break;  // block-uniform
        const uint32_t nm = (nt - tb) < 4u ? (nt - tb) : 4u;
        if (b > 0u) q4_lds_barrier();  // every reader of the previous stage is done
        if (col_ok) {
#pragma unroll
            for (uint32_t m = 0u; m < 4u; ++m) s_dws[m][tid] = pf[m];
        }
#pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {  // prefetch the next stage (zeros past the group)
            const uint32_t tn = tb + 4u + m;
            pf[m]             = (col_ok && tn < nt) ? dws[uint64_t(t0 + tn) * lowrank + tid] : 0.0f;
        }
        q4_lds_barrier();
        if (d_ok) {  // half-wave uniform; no barrier inside
            float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
            float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
            float d20 = 0.0f, d21 = 0.0f, d22 = 0.0f, d23 = 0.0f;
            float d30 = 0.0f, d31 = 0.0f, d32 = 0.0f, d33 = 0.0f;
            if (active) {
                float4 x0, x1, x2, x3;
                load_dws(0u, x0, x1, x2, x3);
                d00 = dot8_i8(make_uint2(w0.x, w0.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w0.z, w0.w), x2, x3, 0.0f);
                d01 = dot8_i8(make_uint2(w1.x, w1.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w1.z, w1.w), x2, x3, 0.0f);
                d02 = dot8_i8(make_uint2(w2.x, w2.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w2.z, w2.w), x2, x3, 0.0f);
                d03 = dot8_i8(make_uint2(w3.x, w3.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w3.z, w3.w), x2, x3, 0.0f);
                if (nm > 1u) {
                    load_dws(1u, x0, x1, x2, x3);
                    d10 = dot8_i8(make_uint2(w0.x, w0.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w0.z, w0.w), x2, x3, 0.0f);
                    d11 = dot8_i8(make_uint2(w1.x, w1.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w1.z, w1.w), x2, x3, 0.0f);
                    d12 = dot8_i8(make_uint2(w2.x, w2.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w2.z, w2.w), x2, x3, 0.0f);
                    d13 = dot8_i8(make_uint2(w3.x, w3.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w3.z, w3.w), x2, x3, 0.0f);
                }
                if (nm > 2u) {
                    load_dws(2u, x0, x1, x2, x3);
                    d20 = dot8_i8(make_uint2(w0.x, w0.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w0.z, w0.w), x2, x3, 0.0f);
                    d21 = dot8_i8(make_uint2(w1.x, w1.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w1.z, w1.w), x2, x3, 0.0f);
                    d22 = dot8_i8(make_uint2(w2.x, w2.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w2.z, w2.w), x2, x3, 0.0f);
                    d23 = dot8_i8(make_uint2(w3.x, w3.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w3.z, w3.w), x2, x3, 0.0f);
                }
                if (nm > 3u) {
                    load_dws(3u, x0, x1, x2, x3);
                    d30 = dot8_i8(make_uint2(w0.x, w0.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w0.z, w0.w), x2, x3, 0.0f);
                    d31 = dot8_i8(make_uint2(w1.x, w1.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w1.z, w1.w), x2, x3, 0.0f);
                    d32 = dot8_i8(make_uint2(w2.x, w2.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w2.z, w2.w), x2, x3, 0.0f);
                    d33 = dot8_i8(make_uint2(w3.x, w3.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w3.z, w3.w), x2, x3, 0.0f);
                }
            }
            const float dp_mine = reduce_scatter16(d00, d01, d02, d03, d10, d11, d12, d13, d20, d21, d22, d23, d30,
                                                   d31, d32, d33, sub);
            const float    sig_val  = sigmoid_f32(dp_mine * ws_mine);
            const float    hn_val   = hv[b];
            const uint32_t src_base = (lane & 16u) + (sub & 3u) * 4u;
            float          acc      = 0.0f;
#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const float sg = __shfl(sig_val, int(src_base + s), 32);
                const float hs = __shfl(hn_val, int(src_base + s), 32);
                acc            = fmaf(sg, hs, acc);
            }
            if (sub < 4u && sub < nm) x_out[uint64_t(t0 + tb + sub) * hidden + d] = f2bf_rne(acc / 4.0f);
        }
    }
}

// =====================================================================================================================
// [P15-W2b] MAGNETO_Q4_HC_MT_OPT (default 1): activation-stationary T = 2..16 down, register-direct T = 1..16 up + mix.
// =====================================================================================================================
// Stage-1 diagnosis at the production shape (H 2048, hc 4, lowrank 256 -> 260 down rows, T <= 16):
//   k_hc_down_x_i8_mt8_vec16: grid 65 x 1 for EVERY T <= 16 (4 rows / WG, one 16-token group) = 520 waves on 64 CUs:
//     ~1 WG per CU plus one CU / WGP carrying an extra WG (tail), each WG walking all T tokens serially. The 4 rows' INT8
//     weights are register-resident but re-converted to F32 (bfe + cvt) for EVERY token: ~3 VALU per MAC.
//   k_hc_up_mix_x_i8_mt_lds4_vec16: grid 128 x 1, every WG walks <= 4 serial 4-token stages with 2 LDS barriers each.
//   k_hc_up_mix_x_i8_t1_vec16 (T == 1): its 4 W_up stream loads are issued one stage ahead only, after the dws LDS stage +
//     barrier (HBM-bound 2 MiB read with <= 2 loads in flight per lane).
// The opt kernels below keep every per-(row, token) instruction / reduction order of the stage-1 kernels.
constexpr uint32_t kHcOptTpb       = 2u;    // down activation tile (tokens / WG); x tile = kHcOptTpb * 32 VGPRs. 4 is
                                            // the A/B candidate once the ISA dump confirms PRIV = VSP = SSP = 0.
constexpr uint32_t kHcOptMaxRpb    = 16u;   // down rows / WG upper bound (s_part sizing)
constexpr uint32_t kHcOptMinBlocks = 128u;  // down grid target, ~2 WGs per CU (T = 2: 129, 8: 132, 9: 165, 16: 136)
constexpr uint32_t kHcOptUpTokens  = 4u;    // up + mix token tile (= reduce_scatter16's 4 tokens x 4 streams)
static_assert(kHcOptTpb == 2u || kHcOptTpb == 4u, "down activation tile must be 2 or 4 tokens");
static_assert(kHcOptTpb * kHcOptMaxRpb <= kThreads, "one epilogue thread per (token, row)");

// k_hc_down_x_i8_opt_vec16: grid (lowrank / rpb [+ 1 W_inj block]' (stall-padded), ceil(T / kHcOptTpb)), block 256.
// Workgroup (b, y) owns tokens [t0, t0 + nm), t0 = kHcOptTpb * y, nm <= kHcOptTpb, and either the W_down rows
// [rpb b, rpb b + rpb) (b < lowrank / rpb) or the 4 W_inj rows (b == lowrank / rpb and inj != nullptr). Thread tid keeps
// the activation chunks it owns for every tile token in registers -- W_down rows: the 16 F32 at k16 * 4096 + 16 tid
// (k16 = 0, 1); W_inj rows: the 8 F32 at (j * 256 + tid) * 8 (j = 0..3) -- and streams the rows with one row of register
// prefetch. Per (row, token) EXACTLY the stage-1 chain: dot16_i8 over k16 = 0, 1 (W_down) / dot8 over j = 0..3 (W_inj)
// from 0.0f, wave32_sum, wave-ascending LDS merge, silu_f32((sum * w_down_s[r]) / 4) / 2 * sigmoid_f32(sum / 4)
// => 0-bit-diff vs k_hc_down_x_i8_mt8_vec16 / k_hc_down_x_i8_vec16_mt<4> / k_hc_down_x_i8_t1_vec16 (rows_exact). The
// tile's per-token dot16_i8 calls see the same weight uint4, so the INT8 -> F32 conversions are shared across the tile
// (~2 instead of ~3 VALU per MAC at kHcOptTpb = 2), and the grid grows with T (T = 16: 17 x 8 WGs at rpb 16). Tokens past
// nm re-load token nm - 1 (never stored). No register array is indexed by a runtime value (the rolled row loop only
// addresses LDS). 1 KiB LDS (kHcOptTpb = 2), ONE LDS-only barrier.
// Host contract: hc == 4 (K = 8192), 1 <= rpb <= kHcOptMaxRpb, lowrank % rpb == 0, 16 B aligned hn / w_down_i8 / w_inj.
__global__ __launch_bounds__(kThreads) void k_hc_down_x_i8_opt_vec16(
    const float* __restrict__ hn, const int8_t* __restrict__ w_down_i8, const float* __restrict__ w_down_s,
    const uint16_t* __restrict__ w_inj, float* __restrict__ dws, float* __restrict__ inj, uint32_t num_tokens,
    uint32_t lowrank, uint32_t rpb) {
    __shared__ float s_part[kHcOptTpb * kHcOptMaxRpb * kWaves];  // [token][row][wave]
    const uint32_t   nb_down = lowrank / rpb;
    const bool       down    = blockIdx.x < nb_down;
    if (!down && (blockIdx.x != nb_down || inj == nullptr)) return;  // block-uniform (mixer / padding), pre-barrier
    const uint32_t t0 = blockIdx.y * kHcOptTpb;
    if (t0 >= num_tokens) return;  // block-uniform (never with the host grid)
    const uint32_t nm   = (num_tokens - t0) < kHcOptTpb ? (num_tokens - t0) : kHcOptTpb;  // 1..kHcOptTpb
    const uint32_t nr   = down ? rpb : 4u;
    const uint32_t r0   = down ? blockIdx.x * rpb : lowrank;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;

    if (down) {
        float4 x[kHcOptTpb][2][4];
#pragma unroll
        for (uint32_t m = 0u; m < kHcOptTpb; ++m) {
            const float* xp = hn + uint64_t(t0 + (m < nm ? m : nm - 1u)) * 8192u + tid * 16u;
#pragma unroll
            for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
#pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    x[m][k16][c] = *reinterpret_cast<const float4*>(xp + k16 * 4096u + c * 4u);
                }
            }
        }
        const int8_t* wp = w_down_i8 + uint64_t(r0) * 8192u + tid * 16u;
        uint4         wa = *reinterpret_cast<const uint4*>(wp);
        uint4         wb = *reinterpret_cast<const uint4*>(wp + 4096u);
#pragma unroll 1
        for (uint32_t q = 0u; q < nr; ++q) {
            const uint64_t on = uint64_t(q + 1u < nr ? q + 1u : q) * 8192u;  // next row (the last row re-loads itself)
            const uint4    na = *reinterpret_cast<const uint4*>(wp + on);
            const uint4    nb = *reinterpret_cast<const uint4*>(wp + on + 4096u);
#pragma unroll
            for (uint32_t m = 0u; m < kHcOptTpb; ++m) {
                float a = dot16_i8(wa, x[m][0][0], x[m][0][1], x[m][0][2], x[m][0][3], 0.0f);
                a       = dot16_i8(wb, x[m][1][0], x[m][1][1], x[m][1][2], x[m][1][3], a);
                a       = wave32_sum(a);
                if (lane == 0u) s_part[(m * kHcOptMaxRpb + q) * kWaves + wave] = a;
            }
            wa = na;
            wb = nb;
        }
    } else {
        float4 x[kHcOptTpb][4][2];
#pragma unroll
        for (uint32_t m = 0u; m < kHcOptTpb; ++m) {
            const float* xp = hn + uint64_t(t0 + (m < nm ? m : nm - 1u)) * 8192u;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t c = (j * 256u + tid) * 8u;
                x[m][j][0]       = *reinterpret_cast<const float4*>(xp + c);
                x[m][j][1]       = *reinterpret_cast<const float4*>(xp + c + 4u);
            }
        }
        const uint16_t* wp = w_inj + tid * 8u;  // + q * 8192 (row) + j * 2048 (stream chunk)
        uint4           w0 = *reinterpret_cast<const uint4*>(wp);
        uint4           w1 = *reinterpret_cast<const uint4*>(wp + 2048u);
        uint4           w2 = *reinterpret_cast<const uint4*>(wp + 4096u);
        uint4           w3 = *reinterpret_cast<const uint4*>(wp + 6144u);
#pragma unroll 1
        for (uint32_t q = 0u; q < nr; ++q) {
            const uint64_t on = uint64_t(q + 1u < nr ? q + 1u : q) * 8192u;
            const uint4    n0 = *reinterpret_cast<const uint4*>(wp + on);
            const uint4    n1 = *reinterpret_cast<const uint4*>(wp + on + 2048u);
            const uint4    n2 = *reinterpret_cast<const uint4*>(wp + on + 4096u);
            const uint4    n3 = *reinterpret_cast<const uint4*>(wp + on + 6144u);
#pragma unroll
            for (uint32_t m = 0u; m < kHcOptTpb; ++m) {
                float a = dot8(w0, x[m][0][0], x[m][0][1], 0.0f);
                a       = dot8(w1, x[m][1][0], x[m][1][1], a);
                a       = dot8(w2, x[m][2][0], x[m][2][1], a);
                a       = dot8(w3, x[m][3][0], x[m][3][1], a);
                a       = wave32_sum(a);
                if (lane == 0u) s_part[(m * kHcOptMaxRpb + q) * kWaves + wave] = a;
            }
            w0 = n0;
            w1 = n1;
            w2 = n2;
            w3 = n3;
        }
    }
    q4_lds_barrier();

    // ---- epilogue: the stage-1 wave-ascending merge + expressions, one thread per (token, row) ----
    if (tid < kHcOptTpb * kHcOptMaxRpb) {
        const uint32_t m = tid / kHcOptMaxRpb;
        const uint32_t q = tid % kHcOptMaxRpb;
        if (m < nm && q < nr) {
            const float* sp  = &s_part[(m * kHcOptMaxRpb + q) * kWaves];
            float        sum = sp[0];
#pragma unroll
            for (uint32_t w = 1u; w < kWaves; ++w) sum += sp[w];
            const uint32_t t = t0 + m;
            if (down) {
                const uint32_t r = r0 + q;
                dws[uint64_t(t) * lowrank + r] = silu_f32((sum * w_down_s[r]) / 4.0f);
            } else {
                inj[uint64_t(t) * 4u + q] = 2.0f * sigmoid_f32(sum / 4.0f);
            }
        }
    }
}

// The stage-1 up + mix per-(token, stream) partial: dot8_i8 over the low 8 INT8, dot8_i8 over the high 8, each from
// 0.0f, summed (k_hc_up_mix_x_i8_mt_vec16's d_ms; == p0 + p1 of k_hc_up_mix_x_i8_t1_vec16).
__device__ __forceinline__ float hc_up_dot16(uint4 w, float4 x0, float4 x1, float4 x2, float4 x3) {
    return dot8_i8(make_uint2(w.x, w.y), x0, x1, 0.0f) + dot8_i8(make_uint2(w.z, w.w), x2, x3, 0.0f);
}

// k_hc_up_mix_x_i8_rd4_vec16: grid (ceil(H / 8)' (stall-padded), ceil(T / 4)), block 128 = 4 waves x 2 hidden columns
// (one 16-lane half-wave per column, as k_hc_up_mix_x_i8_mt_vec16): workgroup (b, y) owns columns [8 b, 8 b + 8) of
// tokens [4 y, 4 y + nm), nm <= 4. Every global operand is issued up front: the lane's 4 W_up uint4 (one per stream),
// the scale and hn of its (token, stream) owner slot, and the dws chunk [16 sub, 16 sub + 16) of the nm tile tokens, read
// straight from global (each 1 KiB dws row is shared by all waves through L0 / L2: no LDS stage, no barrier). The compute
// is the stage-1 4-token batch verbatim: per (token m, stream s) hc_up_dot16 of the same operands (+0.0f for inactive
// lanes and slots m >= nm), reduce_scatter16 (exact group16_sum order), sigmoid_f32(dp * scale), ascending-stream fmaf
// of the shuffled sigmoid * hn, f2bf_rne(acc / 4) => 0-bit-diff vs k_hc_up_mix_x_i8_mt_lds4_vec16 /
// k_hc_up_mix_x_i8_mt_vec16<4> and, at T == 1, vs k_hc_up_mix_x_i8_t1_vec16<4> (rows_exact across all T). The x tile is
// 16 float4 (64 VGPRs) with constant indices only.
// Host contract: hc == 4, lowrank <= 256, lowrank % 16 == 0, 16 B aligned w_up_i8 / dws.
__global__ __launch_bounds__(kUpThreads) void k_hc_up_mix_x_i8_rd4_vec16(
    const float* __restrict__ hn, const float* __restrict__ dws, const int8_t* __restrict__ w_up_i8,
    const float* __restrict__ w_up_s, uint16_t* __restrict__ x_out, uint32_t num_tokens, uint32_t hidden,
    uint32_t lowrank) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid  = threadIdx.x >> 5;
    const uint32_t sub  = lane & 15u;
    const uint32_t half = lane >> 4;
    const uint32_t d    = (blockIdx.x * kUpWaves + wid) * 2u + half;
    const uint32_t t0   = blockIdx.y * kHcOptUpTokens;
    // Half-wave uniform exit: no LDS / barrier in this kernel, and every shuffle below stays inside the half-wave.
    if (d >= hidden || t0 >= num_tokens) return;
    const uint32_t nm = (num_tokens - t0) < kHcOptUpTokens ? (num_tokens - t0) : kHcOptUpTokens;  // 1..4

    const uint32_t c        = sub * 16u;
    const bool     active   = c < lowrank;
    const int8_t*  w_base   = w_up_i8 + uint64_t(d) * lowrank + c;
    const uint64_t s_stride = uint64_t(hidden) * lowrank;
    uint4          w0       = make_uint4(0u, 0u, 0u, 0u);
    uint4          w1 = w0, w2 = w0, w3 = w0;
    if (active) {
        w0 = *reinterpret_cast<const uint4*>(w_base);
        w1 = *reinterpret_cast<const uint4*>(w_base + s_stride);
        w2 = *reinterpret_cast<const uint4*>(w_base + 2ull * s_stride);
        w3 = *reinterpret_cast<const uint4*>(w_base + 3ull * s_stride);
    }
    const uint32_t m_owner = sub >> 2;
    const uint32_t s_owner = sub & 3u;
    const float    ws_mine = w_up_s[uint64_t(s_owner) * hidden + d];
    const float    hn_val  = (m_owner < nm) ? hn[(uint64_t(t0 + m_owner) * 4u + s_owner) * hidden + d] : 0.0f;
    const float4   z4      = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4         x[kHcOptUpTokens][4];
#pragma unroll
    for (uint32_t m = 0u; m < kHcOptUpTokens; ++m) {
        const bool   ok = active && m < nm;
        const float* xp = dws + uint64_t(t0 + (m < nm ? m : 0u)) * lowrank + c;
#pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) x[m][k] = ok ? *reinterpret_cast<const float4*>(xp + 4u * k) : z4;
    }

    float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
    float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
    float d20 = 0.0f, d21 = 0.0f, d22 = 0.0f, d23 = 0.0f;
    float d30 = 0.0f, d31 = 0.0f, d32 = 0.0f, d33 = 0.0f;
    if (active) {
        d00 = hc_up_dot16(w0, x[0][0], x[0][1], x[0][2], x[0][3]);
        d01 = hc_up_dot16(w1, x[0][0], x[0][1], x[0][2], x[0][3]);
        d02 = hc_up_dot16(w2, x[0][0], x[0][1], x[0][2], x[0][3]);
        d03 = hc_up_dot16(w3, x[0][0], x[0][1], x[0][2], x[0][3]);
        if (nm > 1u) {
            d10 = hc_up_dot16(w0, x[1][0], x[1][1], x[1][2], x[1][3]);
            d11 = hc_up_dot16(w1, x[1][0], x[1][1], x[1][2], x[1][3]);
            d12 = hc_up_dot16(w2, x[1][0], x[1][1], x[1][2], x[1][3]);
            d13 = hc_up_dot16(w3, x[1][0], x[1][1], x[1][2], x[1][3]);
        }
        if (nm > 2u) {
            d20 = hc_up_dot16(w0, x[2][0], x[2][1], x[2][2], x[2][3]);
            d21 = hc_up_dot16(w1, x[2][0], x[2][1], x[2][2], x[2][3]);
            d22 = hc_up_dot16(w2, x[2][0], x[2][1], x[2][2], x[2][3]);
            d23 = hc_up_dot16(w3, x[2][0], x[2][1], x[2][2], x[2][3]);
        }
        if (nm > 3u) {
            d30 = hc_up_dot16(w0, x[3][0], x[3][1], x[3][2], x[3][3]);
            d31 = hc_up_dot16(w1, x[3][0], x[3][1], x[3][2], x[3][3]);
            d32 = hc_up_dot16(w2, x[3][0], x[3][1], x[3][2], x[3][3]);
            d33 = hc_up_dot16(w3, x[3][0], x[3][1], x[3][2], x[3][3]);
        }
    }
    const float dp_mine = reduce_scatter16(d00, d01, d02, d03, d10, d11, d12, d13, d20, d21, d22, d23, d30, d31, d32,
                                           d33, sub);
    const float    sig_val  = sigmoid_f32(dp_mine * ws_mine);
    const uint32_t src_base = (lane & 16u) + (sub & 3u) * 4u;
    float          acc      = 0.0f;
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        const float sg = __shfl(sig_val, int(src_base + s), 32);
        const float hs = __shfl(hn_val, int(src_base + s), 32);
        acc            = fmaf(sg, hs, acc);
    }
    if (sub < nm) x_out[uint64_t(t0 + sub) * hidden + d] = f2bf_rne(acc / 4.0f);
}

// =====================================================================================================================
// [P16-W6] MAGNETO_Q4_HC_MT_WIDE (default 1): weight-stationary down and single-sweep up + mix for T = 5..16.
// =====================================================================================================================
// k_hc_down_x_i8_opt_vec16 re-reads every W_down row once per 2-token tile (ceil(T / 2) x, 8x at T = 16) and
// k_hc_up_mix_x_i8_rd4_vec16 re-reads W_up once per 4-token tile (4x at T = 16). The wide kernels keep the weights
// register-resident and stream the tokens instead; per (row, token) every instruction / reduction order is unchanged.
constexpr uint32_t kWideTokens = 8u;  // tokens per k_hc_down_x_i8_wide_vec16 workgroup (gy = ceil(T / 8))

// k_hc_down_x_i8_wide_vec16<kR>: k_hc_down_x_i8_vec16_mt<kR>'s weight-stationary structure (kR rows' weights register-resident,
// 2-token register batches of hn, ONE LDS-only barrier) over an 8-token group instead of 16, grid (ceil(rows / kR)'
// [stall-padded], ceil(T / 8)), block 256. Host picks kR = 2 / gy = 1 for T = 5..8 (130 WGs, W_down read once) and kR = 4 /
// gy = 2 for T = 9..16 (130 WGs, W_down read twice). Per (row, token): thread tid's dot16_i8 chain over k16 = 0, 1 (W_down) /
// dot8 over j = 0..3 (W_inj) from 0.0f, wave32_sum, wave-ascending LDS merge, silu_f32((sum * w_down_s[r]) / hc) /
// 2 * sigmoid_f32(sum / hc) => 0-bit-diff vs k_hc_down_x_i8_opt_vec16 / k_hc_down_x_i8_vec16_mt / the T == 1 kernel.
// Every register-array index is a compile-time constant after unrolling; token batches advance a scalar pointer only.
// Host contract: hc == 4 (K = 8192), lowrank % kR == 0 (a workgroup never mixes W_down and W_inj rows), 16 B aligned views.
template <uint32_t kR>
__global__ __launch_bounds__(kThreads) void k_hc_down_x_i8_wide_vec16(
    const float* __restrict__ hn, const int8_t* __restrict__ w_down_i8, const float* __restrict__ w_down_s,
    const uint16_t* __restrict__ w_inj, float* __restrict__ dws, float* __restrict__ inj, uint32_t num_tokens,
    uint32_t hc, uint32_t lowrank, uint32_t rows) {
    static_assert(kR == 2u || kR == 4u, "2 or 4 rows per workgroup");
    __shared__ float s_part[kWideTokens * kR * kWaves];  // [token][row][wave], 512 B at kR = 2, 1 KiB at kR = 4
    const uint32_t   r0 = blockIdx.x * kR;
    if (r0 >= rows) return;  // block-uniform, before the barrier (stall padding)
    const uint32_t t0 = blockIdx.y * kWideTokens;
    if (t0 >= num_tokens) return;  // block-uniform
    const uint32_t nr   = (rows - r0) < kR ? (rows - r0) : kR;  // block-uniform, >= 1
    const uint32_t nt   = (num_tokens - t0) < kWideTokens ? (num_tokens - t0) : kWideTokens;  // 1..8
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    constexpr uint32_t kTB = 2u;  // token batch (register budget of k_hc_down_x_i8_vec16_mt: PRIV = 0)

    if (r0 < lowrank) {
        uint4 wv[kR][2];
#pragma unroll
        for (uint32_t q = 0u; q < kR; ++q) {
            const uint32_t rq = (q < nr) ? q : 0u;
#pragma unroll
            for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
                wv[q][k16] = *reinterpret_cast<const uint4*>(w_down_i8 + uint64_t(r0 + rq) * 8192u + k16 * 4096u +
                                                             tid * 16u);
            }
        }
#pragma unroll 1
        for (uint32_t tb = 0u; tb < nt; tb += kTB) {
            const uint32_t nm = (nt - tb) < kTB ? (nt - tb) : kTB;  // 1..2, block-uniform
            const float*   xb = hn + uint64_t(t0 + tb) * 8192u + tid * 16u;
            const uint64_t x1 = (nm > 1u) ? 8192u : 0u;  // token 1 of the batch (clamped to token 0)
            float          acc[kR][kTB];
#pragma unroll
            for (uint32_t q = 0u; q < kR; ++q) {
#pragma unroll
                for (uint32_t m = 0u; m < kTB; ++m) acc[q][m] = 0.0f;
            }
#pragma unroll
            for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
                float4 xa[4], xc[4];
#pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    xa[c] = *reinterpret_cast<const float4*>(xb + k16 * 4096u + c * 4u);
                    xc[c] = *reinterpret_cast<const float4*>(xb + x1 + k16 * 4096u + c * 4u);
                }
#pragma unroll
                for (uint32_t q = 0u; q < kR; ++q) {
                    acc[q][0] = dot16_i8(wv[q][k16], xa[0], xa[1], xa[2], xa[3], acc[q][0]);
                    acc[q][1] = dot16_i8(wv[q][k16], xc[0], xc[1], xc[2], xc[3], acc[q][1]);
                }
            }
#pragma unroll
            for (uint32_t m = 0u; m < kTB; ++m) {
#pragma unroll
                for (uint32_t q = 0u; q < kR; ++q) {
                    const float a = wave32_sum(acc[q][m]);
                    if (lane == 0u && m < nm) s_part[((tb + m) * kR + q) * kWaves + wave] = a;
                }
            }
        }
    } else if (inj != nullptr) {
        uint4 wv[kR][4];
#pragma unroll
        for (uint32_t q = 0u; q < kR; ++q) {
            const uint32_t rq = (q < nr) ? q : 0u;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                wv[q][j] = *reinterpret_cast<const uint4*>(w_inj + uint64_t(r0 + rq - lowrank) * 8192u +
                                                           (j * 256u + tid) * 8u);
            }
        }
#pragma unroll 1
        for (uint32_t tb = 0u; tb < nt; tb += kTB) {
            const uint32_t nm = (nt - tb) < kTB ? (nt - tb) : kTB;
            const float*   xb = hn + uint64_t(t0 + tb) * 8192u;
            const uint64_t x1 = (nm > 1u) ? 8192u : 0u;
            float          acc[kR][kTB];
#pragma unroll
            for (uint32_t q = 0u; q < kR; ++q) {
#pragma unroll
                for (uint32_t m = 0u; m < kTB; ++m) acc[q][m] = 0.0f;
            }
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t c  = (j * 256u + tid) * 8u;
                const float4   a0 = *reinterpret_cast<const float4*>(xb + c);
                const float4   a1 = *reinterpret_cast<const float4*>(xb + c + 4u);
                const float4   b0 = *reinterpret_cast<const float4*>(xb + x1 + c);
                const float4   b1 = *reinterpret_cast<const float4*>(xb + x1 + c + 4u);
#pragma unroll
                for (uint32_t q = 0u; q < kR; ++q) {
                    acc[q][0] = dot8(wv[q][j], a0, a1, acc[q][0]);
                    acc[q][1] = dot8(wv[q][j], b0, b1, acc[q][1]);
                }
            }
#pragma unroll
            for (uint32_t m = 0u; m < kTB; ++m) {
#pragma unroll
                for (uint32_t q = 0u; q < kR; ++q) {
                    const float a = wave32_sum(acc[q][m]);
                    if (lane == 0u && m < nm) s_part[((tb + m) * kR + q) * kWaves + wave] = a;
                }
            }
        }
    }
    q4_lds_barrier();
    if (tid < kWideTokens * kR) {
        const uint32_t q  = tid / kWideTokens;
        const uint32_t tt = tid % kWideTokens;
        if (tt < nt && q < nr) {
            const float* sp  = &s_part[(tt * kR + q) * kWaves];
            float        sum = sp[0];
#pragma unroll
            for (uint32_t w = 1u; w < kWaves; ++w) sum += sp[w];
            const uint32_t t = t0 + tt;
            const uint32_t r = r0 + q;
            if (r < lowrank) {
                dws[uint64_t(t) * lowrank + r] = silu_f32((sum * w_down_s[r]) / float(hc));
            } else if (inj != nullptr) {
                inj[uint64_t(t) * hc + (r - lowrank)] = 2.0f * sigmoid_f32(sum / float(hc));
            }
        }
    }
}

// k_hc_up_mix_x_i8_rd16_vec16: k_hc_up_mix_x_i8_rd4_vec16's workgroup (4 waves x 2 hidden columns, one 16-lane half-wave per
// column, grid (ceil(H / 8)' [stall-padded], 1), no LDS / barrier) looping over ALL <= 16 tokens in 4-token batches: the lane's
// 4 W_up uint4 and scale are loaded ONCE (rd4 re-reads them for every 4-token tile), each batch is the rd4 tile verbatim
// (batch b = tokens [4 b, 4 b + nm), nm = min(T - 4 b, 4), the same inactive-slot zeros) => 0-bit-diff vs rd4 and, at T == 1,
// vs k_hc_up_mix_x_i8_t1_vec16<4>. The x batch is 16 float4 (64 VGPRs) with constant indices only; `tb` is a scalar that only
// offsets global addresses. Host contract: hc == 4, lowrank <= 256, lowrank % 16 == 0, T <= 16, 16 B aligned w_up_i8 / dws.
__global__ __launch_bounds__(kUpThreads) void k_hc_up_mix_x_i8_rd16_vec16(
    const float* __restrict__ hn, const float* __restrict__ dws, const int8_t* __restrict__ w_up_i8,
    const float* __restrict__ w_up_s, uint16_t* __restrict__ x_out, uint32_t num_tokens, uint32_t hidden,
    uint32_t lowrank) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid  = threadIdx.x >> 5;
    const uint32_t sub  = lane & 15u;
    const uint32_t half = lane >> 4;
    const uint32_t d    = (blockIdx.x * kUpWaves + wid) * 2u + half;
    // Half-wave uniform exit: no LDS / barrier in this kernel, and every shuffle below stays inside the half-wave.
    if (d >= hidden) return;

    const uint32_t c        = sub * 16u;
    const bool     active   = c < lowrank;
    const int8_t*  w_base   = w_up_i8 + uint64_t(d) * lowrank + c;
    const uint64_t s_stride = uint64_t(hidden) * lowrank;
    uint4          w0       = make_uint4(0u, 0u, 0u, 0u);
    uint4          w1 = w0, w2 = w0, w3 = w0;
    if (active) {
        w0 = *reinterpret_cast<const uint4*>(w_base);
        w1 = *reinterpret_cast<const uint4*>(w_base + s_stride);
        w2 = *reinterpret_cast<const uint4*>(w_base + 2ull * s_stride);
        w3 = *reinterpret_cast<const uint4*>(w_base + 3ull * s_stride);
    }
    const uint32_t m_owner = sub >> 2;
    const uint32_t s_owner = sub & 3u;
    const float    ws_mine = w_up_s[uint64_t(s_owner) * hidden + d];
    const float4   z4      = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 1
    for (uint32_t tb = 0u; tb < num_tokens; tb += kHcOptUpTokens) {
        const uint32_t nm = (num_tokens - tb) < kHcOptUpTokens ? (num_tokens - tb) : kHcOptUpTokens;  // 1..4
        const float    hn_val = (m_owner < nm) ? hn[(uint64_t(tb + m_owner) * 4u + s_owner) * hidden + d] : 0.0f;
        float4         x[kHcOptUpTokens][4];
#pragma unroll
        for (uint32_t m = 0u; m < kHcOptUpTokens; ++m) {
            const bool   ok = active && m < nm;
            const float* xp = dws + uint64_t(tb + (m < nm ? m : 0u)) * lowrank + c;
#pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) x[m][k] = ok ? *reinterpret_cast<const float4*>(xp + 4u * k) : z4;
        }

        float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
        float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
        float d20 = 0.0f, d21 = 0.0f, d22 = 0.0f, d23 = 0.0f;
        float d30 = 0.0f, d31 = 0.0f, d32 = 0.0f, d33 = 0.0f;
        if (active) {
            d00 = hc_up_dot16(w0, x[0][0], x[0][1], x[0][2], x[0][3]);
            d01 = hc_up_dot16(w1, x[0][0], x[0][1], x[0][2], x[0][3]);
            d02 = hc_up_dot16(w2, x[0][0], x[0][1], x[0][2], x[0][3]);
            d03 = hc_up_dot16(w3, x[0][0], x[0][1], x[0][2], x[0][3]);
            if (nm > 1u) {
                d10 = hc_up_dot16(w0, x[1][0], x[1][1], x[1][2], x[1][3]);
                d11 = hc_up_dot16(w1, x[1][0], x[1][1], x[1][2], x[1][3]);
                d12 = hc_up_dot16(w2, x[1][0], x[1][1], x[1][2], x[1][3]);
                d13 = hc_up_dot16(w3, x[1][0], x[1][1], x[1][2], x[1][3]);
            }
            if (nm > 2u) {
                d20 = hc_up_dot16(w0, x[2][0], x[2][1], x[2][2], x[2][3]);
                d21 = hc_up_dot16(w1, x[2][0], x[2][1], x[2][2], x[2][3]);
                d22 = hc_up_dot16(w2, x[2][0], x[2][1], x[2][2], x[2][3]);
                d23 = hc_up_dot16(w3, x[2][0], x[2][1], x[2][2], x[2][3]);
            }
            if (nm > 3u) {
                d30 = hc_up_dot16(w0, x[3][0], x[3][1], x[3][2], x[3][3]);
                d31 = hc_up_dot16(w1, x[3][0], x[3][1], x[3][2], x[3][3]);
                d32 = hc_up_dot16(w2, x[3][0], x[3][1], x[3][2], x[3][3]);
                d33 = hc_up_dot16(w3, x[3][0], x[3][1], x[3][2], x[3][3]);
            }
        }
        const float dp_mine = reduce_scatter16(d00, d01, d02, d03, d10, d11, d12, d13, d20, d21, d22, d23, d30, d31, d32,
                                               d33, sub);
        const float    sig_val  = sigmoid_f32(dp_mine * ws_mine);
        const uint32_t src_base = (lane & 16u) + (sub & 3u) * 4u;
        float          acc      = 0.0f;
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const float sg = __shfl(sig_val, int(src_base + s), 32);
            const float hs = __shfl(hn_val, int(src_base + s), 32);
            acc            = fmaf(sg, hs, acc);
        }
        if (sub < nm) x_out[uint64_t(tb + sub) * hidden + d] = f2bf_rne(acc / 4.0f);
    }
}

// =====================================================================================================================
// [P16-W10] MAGNETO_Q4_HC_DEC_W10 (default 1; "0" = the Wave 6 dispatch above, byte for byte) at T = 5..16:
//   * down (T <= 8): k_hc_down_x_i8_wide_vec16<4u> / grid (ceil(rows / 4), 1) instead of <2u> / (ceil(rows / 2), 1). The
//     <2u> grid is 130 workgroups with an inj block (rows = lowrank + 4): at 2 WG / CU only 128 can be resident, so the two
//     W_inj blocks run alone after the first wave, and every block re-reads the whole 8-token hn (33 MiB of L2 traffic). <4u> is
//     65 workgroups (one wave of residency, half the hn traffic). Per (row, token) the dot16_i8 / dot8 chain, wave32_sum, ascending
//     wave merge and epilogue never depend on kR => 0-bit-diff.
//   * up + mix: k_hc_up_mix_x_i8_rd16_vec16_w10<kFull> = rd16 with the token x tile streamed two tokens at a time (64 -> ~32 VGPRs
//     for the dws batch, named float4 only, no register arrays). kFull == (lowrank == 256) makes `active` a compile-time true.
//     Every FP32 operation (hc_up_dot16, reduce_scatter16, sigmoid_f32, shuffles, fmaf, f2bf_rne) is identical => 0-bit-diff.
// =====================================================================================================================
std::atomic<int> g_hc_dec_w10_override{-1};  // [P16-W10] MAGNETO_Q4_HC_DEC_W10 test override

bool hc_dec_w10_on() noexcept {
    const int ov = g_hc_dec_w10_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_DEC_W10");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

// [P16-W12] MAGNETO_Q4_HC_DEC_W12 (default 0; "1" enables; "0" = the W10 decode dispatch above, byte for byte): T = 2..8 down via
// k_hc_down_x_i8_wide_vec16_w12 and T = 2..16 up + mix via k_hc_up_mix_x_i8_rd16_vec16_w12.
std::atomic<int> g_hc_dec_w12_override{-1};  // [P16-W12] MAGNETO_Q4_HC_DEC_W12 test override

bool hc_dec_w12_on() noexcept {
    const int ov = g_hc_dec_w12_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_DEC_W12");
        return e != nullptr && e[0] != '\0' && std::string_view(e) != "0";
    }();
    return enabled;
}

// [P16-W15] MAGNETO_Q4_HC_DEC_W15 (default 0, opt-in; "0"/unset = the W12 / W10 decode dispatch above, byte for byte): T = 2..16 down via
// k_hc_down_x_i8_wide16_w15 (ONE 64-WG sweep, W_down read once for all <= 16 tokens) and T = 2..16 up + mix via
// k_hc_up_mix_x_i8_rd16_w15 (W_up pre-unpacked to exact BF16 pairs once per lane). Read once and cached; the test override
// wins. The launch counters are bumped on the HOST at enqueue time (a captured graph counts once, at capture).
std::atomic<int>      g_hc_dec_w15_override{-1};      // [P16-W15] MAGNETO_Q4_HC_DEC_W15 test override
std::atomic<uint64_t> g_hc_dec_w15_down_launches{0u};  // [P16-W15] k_hc_down_x_i8_wide16_w15 enqueues
std::atomic<uint64_t> g_hc_dec_w15_up_launches{0u};    // [P16-W15] k_hc_up_mix_x_i8_rd16_w15 enqueues

bool hc_dec_w15_on() noexcept {
    const int ov = g_hc_dec_w15_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_DEC_W15");
        return e != nullptr && *e != '\0' && std::string_view(e) != "0";
    }();
    return enabled;
}

// Compiler-only memory fence (no instruction emitted): loads can neither be hoisted above nor sunk below it.
__device__ __forceinline__ void q4_w10_fence() { asm volatile("" ::: "memory"); }

// [P16-W12] k_hc_down_x_i8_wide_vec16_w12: k_hc_down_x_i8_wide_vec16<4u> for T = 2..8 without the trailing W_inj workgroup.
// Grid (lowrank / 4' [stall-padded], 1), block 256: workgroup b owns W_down rows 4b..4b+3 (64 WGs at lowrank = 256 = one
// residency wave on 64 CUs instead of 65) and, when inj != nullptr && b < hc, ALSO W_inj row b in LDS slot q = 4 (still ONE
// LDS-only barrier). The hn token batch is streamed one token at a time through a single float4 xa[4] (q4_w10_fence between
// tokens: 16 instead of 32 VGPRs for xa + xc). Per (row, token): dot16_i8 over k16 = 0, 1 (W_down) / dot8 over j = 0..3 at
// (j * 256 + tid) * 8 (W_inj) from 0.0f, wave32_sum, wave-ascending LDS merge, identical epilogues => 0-bit-diff vs
// k_hc_down_x_i8_wide_vec16<kR> / k_hc_down_x_i8_opt_vec16 (rows_exact vs R = 1).
// Host contract: hc == 4 (K = 8192), T <= kWideTokens, lowrank % 4 == 0, lowrank / 4 >= hc when inj != nullptr, 16 B aligned.
__global__ __launch_bounds__(kThreads) void k_hc_down_x_i8_wide_vec16_w12(
    const float* __restrict__ hn, const int8_t* __restrict__ w_down_i8, const float* __restrict__ w_down_s,
    const uint16_t* __restrict__ w_inj, float* __restrict__ dws, float* __restrict__ inj, uint32_t num_tokens,
    uint32_t hc, uint32_t lowrank) {
    constexpr uint32_t kR  = 4u;       // W_down rows per workgroup
    constexpr uint32_t kS  = kR + 1u;  // LDS slots: q = 0..3 W_down, q = 4 W_inj
    constexpr uint32_t kTB = 2u;       // token batch
    __shared__ float   s_part[kWideTokens * kS * kWaves];  // [token][slot][wave], 1280 B
    const uint32_t     r0 = blockIdx.x * kR;
    if (r0 >= lowrank) return;  // block-uniform, before the barrier (stall padding)
    const uint32_t nt     = num_tokens < kWideTokens ? num_tokens : kWideTokens;  // 1..8
    const bool     do_inj = (inj != nullptr) && (blockIdx.x < hc);                // block-uniform
    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t wave   = tid >> 5;

    {
        uint4 wv[kR][2];
#pragma unroll
        for (uint32_t q = 0u; q < kR; ++q) {
#pragma unroll
            for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
                wv[q][k16] = *reinterpret_cast<const uint4*>(w_down_i8 + uint64_t(r0 + q) * 8192u + k16 * 4096u +
                                                             tid * 16u);
            }
        }
#pragma unroll 1
        for (uint32_t tb = 0u; tb < nt; tb += kTB) {
            const uint32_t nm = (nt - tb) < kTB ? (nt - tb) : kTB;  // 1..2, block-uniform
            const float*   xb = hn + uint64_t(tb) * 8192u + tid * 16u;
            const uint64_t x1 = (nm > 1u) ? 8192u : 0u;  // token 1 of the batch (clamped to token 0)
            float          acc[kR][kTB];
#pragma unroll
            for (uint32_t q = 0u; q < kR; ++q) {
#pragma unroll
                for (uint32_t m = 0u; m < kTB; ++m) acc[q][m] = 0.0f;
            }
#pragma unroll
            for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
#pragma unroll
                for (uint32_t m = 0u; m < kTB; ++m) {
                    const float* xm = xb + (m == 0u ? uint64_t(0u) : x1) + k16 * 4096u;
                    float4       xa[4];
#pragma unroll
                    for (uint32_t c = 0u; c < 4u; ++c) xa[c] = *reinterpret_cast<const float4*>(xm + c * 4u);
#pragma unroll
                    for (uint32_t q = 0u; q < kR; ++q) {
                        acc[q][m] = dot16_i8(wv[q][k16], xa[0], xa[1], xa[2], xa[3], acc[q][m]);
                    }
                    q4_w10_fence();
                }
            }
#pragma unroll
            for (uint32_t m = 0u; m < kTB; ++m) {
#pragma unroll
                for (uint32_t q = 0u; q < kR; ++q) {
                    const float a = wave32_sum(acc[q][m]);
                    if (lane == 0u && m < nm) s_part[((tb + m) * kS + q) * kWaves + wave] = a;
                }
            }
        }
    }
    if (do_inj) {
        const uint32_t ri = blockIdx.x;  // W_inj row (inj column)
        uint4          wq[4];
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            wq[j] = *reinterpret_cast<const uint4*>(w_inj + uint64_t(ri) * 8192u + (j * 256u + tid) * 8u);
        }
#pragma unroll 1
        for (uint32_t tb = 0u; tb < nt; tb += kTB) {
            const uint32_t nm = (nt - tb) < kTB ? (nt - tb) : kTB;
            const float*   xb = hn + uint64_t(tb) * 8192u;
            const uint64_t x1 = (nm > 1u) ? 8192u : 0u;
            float          acc0 = 0.0f;
            float          acc1 = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t c  = (j * 256u + tid) * 8u;
                const float4   a0 = *reinterpret_cast<const float4*>(xb + c);
                const float4   a1 = *reinterpret_cast<const float4*>(xb + c + 4u);
                const float4   b0 = *reinterpret_cast<const float4*>(xb + x1 + c);
                const float4   b1 = *reinterpret_cast<const float4*>(xb + x1 + c + 4u);
                acc0              = dot8(wq[j], a0, a1, acc0);
                acc1              = dot8(wq[j], b0, b1, acc1);
            }
            const float s0 = wave32_sum(acc0);
            const float s1 = wave32_sum(acc1);
            if (lane == 0u) {
                s_part[(tb * kS + kR) * kWaves + wave] = s0;
                if (nm > 1u) s_part[((tb + 1u) * kS + kR) * kWaves + wave] = s1;
            }
        }
    }
    q4_lds_barrier();
    if (tid < kWideTokens * kS) {
        const uint32_t q  = tid / kWideTokens;
        const uint32_t tt = tid % kWideTokens;
        if (tt < nt && (q < kR || do_inj)) {
            const float* sp  = &s_part[(tt * kS + q) * kWaves];
            float        sum = sp[0];
#pragma unroll
            for (uint32_t w = 1u; w < kWaves; ++w) sum += sp[w];
            if (q < kR) {
                const uint32_t r = r0 + q;
                dws[uint64_t(tt) * lowrank + r] = silu_f32((sum * w_down_s[r]) / float(hc));
            } else {
                inj[uint64_t(tt) * hc + blockIdx.x] = 2.0f * sigmoid_f32(sum / float(hc));
            }
        }
    }
}

struct HcX16 {
    float4 k0, k1, k2, k3;  // 16 consecutive F32 of one token's dws row
};

__device__ __forceinline__ HcX16 hc_x16_zero() {
    const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    HcX16        r;
    r.k0 = z;
    r.k1 = z;
    r.k2 = z;
    r.k3 = z;
    return r;
}

__device__ __forceinline__ HcX16 hc_x16_load(const float* p) {
    HcX16 r;
    r.k0 = *reinterpret_cast<const float4*>(p);
    r.k1 = *reinterpret_cast<const float4*>(p + 4u);
    r.k2 = *reinterpret_cast<const float4*>(p + 8u);
    r.k3 = *reinterpret_cast<const float4*>(p + 12u);
    return r;
}

// Host contract: as k_hc_up_mix_x_i8_rd16_vec16; kFull additionally requires lowrank == 256.
template <bool kFull>
__global__ __launch_bounds__(kUpThreads) void k_hc_up_mix_x_i8_rd16_vec16_w10(
    const float* __restrict__ hn, const float* __restrict__ dws, const int8_t* __restrict__ w_up_i8,
    const float* __restrict__ w_up_s, uint16_t* __restrict__ x_out, uint32_t num_tokens, uint32_t hidden,
    uint32_t lowrank) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid  = threadIdx.x >> 5;
    const uint32_t sub  = lane & 15u;
    const uint32_t half = lane >> 4;
    const uint32_t d    = (blockIdx.x * kUpWaves + wid) * 2u + half;
    // Half-wave uniform exit: no LDS / barrier in this kernel, and every shuffle below stays inside the half-wave.
    if (d >= hidden) return;

    const uint32_t c        = sub * 16u;
    const bool     active   = kFull ? true : (c < lowrank);
    const int8_t*  w_base   = w_up_i8 + uint64_t(d) * lowrank + c;
    const uint64_t s_stride = uint64_t(hidden) * lowrank;
    uint4          w0       = make_uint4(0u, 0u, 0u, 0u);
    uint4          w1 = w0, w2 = w0, w3 = w0;
    if (active) {
        w0 = *reinterpret_cast<const uint4*>(w_base);
        w1 = *reinterpret_cast<const uint4*>(w_base + s_stride);
        w2 = *reinterpret_cast<const uint4*>(w_base + 2ull * s_stride);
        w3 = *reinterpret_cast<const uint4*>(w_base + 3ull * s_stride);
    }
    const uint32_t m_owner = sub >> 2;
    const uint32_t s_owner = sub & 3u;
    const float    ws_mine = w_up_s[uint64_t(s_owner) * hidden + d];
    const uint64_t ls      = lowrank;
#pragma unroll 1
    for (uint32_t tb = 0u; tb < num_tokens; tb += kHcOptUpTokens) {
        const uint32_t nm = (num_tokens - tb) < kHcOptUpTokens ? (num_tokens - tb) : kHcOptUpTokens;  // 1..4
        const float    hn_val = (m_owner < nm) ? hn[(uint64_t(tb + m_owner) * 4u + s_owner) * hidden + d] : 0.0f;
        const bool     ok0    = active;  // token slot m of the batch is live on this lane
        const bool     ok1    = active && nm > 1u;
        const bool     ok2    = active && nm > 2u;
        const bool     ok3    = active && nm > 3u;
        const float*   xp     = dws + uint64_t(tb) * ls + c;

        float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
        float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
        float d20 = 0.0f, d21 = 0.0f, d22 = 0.0f, d23 = 0.0f;
        float d30 = 0.0f, d31 = 0.0f, d32 = 0.0f, d33 = 0.0f;
        // two dws rows in flight (xa: tokens 0, 2; xb: tokens 1, 3)
        HcX16 xa = hc_x16_zero();
        HcX16 xb = hc_x16_zero();
        if (ok0) xa = hc_x16_load(xp);
        if (ok1) xb = hc_x16_load(xp + ls);
        if (ok0) {
            d00 = hc_up_dot16(w0, xa.k0, xa.k1, xa.k2, xa.k3);
            d01 = hc_up_dot16(w1, xa.k0, xa.k1, xa.k2, xa.k3);
            d02 = hc_up_dot16(w2, xa.k0, xa.k1, xa.k2, xa.k3);
            d03 = hc_up_dot16(w3, xa.k0, xa.k1, xa.k2, xa.k3);
        }
        q4_w10_fence();  // token 2's load reuses xa's registers: keep it below token 0's dots
        if (ok2) xa = hc_x16_load(xp + 2ull * ls);
        if (ok1) {
            d10 = hc_up_dot16(w0, xb.k0, xb.k1, xb.k2, xb.k3);
            d11 = hc_up_dot16(w1, xb.k0, xb.k1, xb.k2, xb.k3);
            d12 = hc_up_dot16(w2, xb.k0, xb.k1, xb.k2, xb.k3);
            d13 = hc_up_dot16(w3, xb.k0, xb.k1, xb.k2, xb.k3);
        }
        q4_w10_fence();
        if (ok3) xb = hc_x16_load(xp + 3ull * ls);
        if (ok2) {
            d20 = hc_up_dot16(w0, xa.k0, xa.k1, xa.k2, xa.k3);
            d21 = hc_up_dot16(w1, xa.k0, xa.k1, xa.k2, xa.k3);
            d22 = hc_up_dot16(w2, xa.k0, xa.k1, xa.k2, xa.k3);
            d23 = hc_up_dot16(w3, xa.k0, xa.k1, xa.k2, xa.k3);
        }
        if (ok3) {
            d30 = hc_up_dot16(w0, xb.k0, xb.k1, xb.k2, xb.k3);
            d31 = hc_up_dot16(w1, xb.k0, xb.k1, xb.k2, xb.k3);
            d32 = hc_up_dot16(w2, xb.k0, xb.k1, xb.k2, xb.k3);
            d33 = hc_up_dot16(w3, xb.k0, xb.k1, xb.k2, xb.k3);
        }
        const float dp_mine = reduce_scatter16(d00, d01, d02, d03, d10, d11, d12, d13, d20, d21, d22, d23, d30, d31, d32,
                                               d33, sub);
        const float    sig_val  = sigmoid_f32(dp_mine * ws_mine);
        const uint32_t src_base = (lane & 16u) + (sub & 3u) * 4u;
        float          acc      = 0.0f;
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const float sg = __shfl(sig_val, int(src_base + s), 32);
            const float hs = __shfl(hn_val, int(src_base + s), 32);
            acc            = fmaf(sg, hs, acc);
        }
        if (sub < nm) x_out[uint64_t(tb + sub) * hidden + d] = f2bf_rne(acc / 4.0f);
    }
}

// [P16-W12] One 4-token batch of k_hc_up_mix_x_i8_rd16_vec16_w10's loop body, verbatim (hn_val pre-loaded by the caller).
__device__ __forceinline__ void hc_up_mix_w12_batch(const float* __restrict__ dws, uint16_t* __restrict__ x_out,
                                                    const uint4 w0, const uint4 w1, const uint4 w2, const uint4 w3,
                                                    const float ws_mine, const float hn_val, const bool active,
                                                    const uint32_t tb, const uint32_t nm, const uint32_t c,
                                                    const uint64_t ls, const uint32_t lane, const uint32_t sub,
                                                    const uint32_t hidden, const uint32_t d) {
    const bool   ok0 = active;  // token slot m of the batch is live on this lane
    const bool   ok1 = active && nm > 1u;
    const bool   ok2 = active && nm > 2u;
    const bool   ok3 = active && nm > 3u;
    const float* xp  = dws + uint64_t(tb) * ls + c;

    float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
    float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
    float d20 = 0.0f, d21 = 0.0f, d22 = 0.0f, d23 = 0.0f;
    float d30 = 0.0f, d31 = 0.0f, d32 = 0.0f, d33 = 0.0f;
    // two dws rows in flight (xa: tokens 0, 2; xb: tokens 1, 3)
    HcX16 xa = hc_x16_zero();
    HcX16 xb = hc_x16_zero();
    if (ok0) xa = hc_x16_load(xp);
    if (ok1) xb = hc_x16_load(xp + ls);
    if (ok0) {
        d00 = hc_up_dot16(w0, xa.k0, xa.k1, xa.k2, xa.k3);
        d01 = hc_up_dot16(w1, xa.k0, xa.k1, xa.k2, xa.k3);
        d02 = hc_up_dot16(w2, xa.k0, xa.k1, xa.k2, xa.k3);
        d03 = hc_up_dot16(w3, xa.k0, xa.k1, xa.k2, xa.k3);
    }
    q4_w10_fence();  // token 2's load reuses xa's registers: keep it below token 0's dots
    if (ok2) xa = hc_x16_load(xp + 2ull * ls);
    if (ok1) {
        d10 = hc_up_dot16(w0, xb.k0, xb.k1, xb.k2, xb.k3);
        d11 = hc_up_dot16(w1, xb.k0, xb.k1, xb.k2, xb.k3);
        d12 = hc_up_dot16(w2, xb.k0, xb.k1, xb.k2, xb.k3);
        d13 = hc_up_dot16(w3, xb.k0, xb.k1, xb.k2, xb.k3);
    }
    q4_w10_fence();
    if (ok3) xb = hc_x16_load(xp + 3ull * ls);
    if (ok2) {
        d20 = hc_up_dot16(w0, xa.k0, xa.k1, xa.k2, xa.k3);
        d21 = hc_up_dot16(w1, xa.k0, xa.k1, xa.k2, xa.k3);
        d22 = hc_up_dot16(w2, xa.k0, xa.k1, xa.k2, xa.k3);
        d23 = hc_up_dot16(w3, xa.k0, xa.k1, xa.k2, xa.k3);
    }
    if (ok3) {
        d30 = hc_up_dot16(w0, xb.k0, xb.k1, xb.k2, xb.k3);
        d31 = hc_up_dot16(w1, xb.k0, xb.k1, xb.k2, xb.k3);
        d32 = hc_up_dot16(w2, xb.k0, xb.k1, xb.k2, xb.k3);
        d33 = hc_up_dot16(w3, xb.k0, xb.k1, xb.k2, xb.k3);
    }
    const float dp_mine = reduce_scatter16(d00, d01, d02, d03, d10, d11, d12, d13, d20, d21, d22, d23, d30, d31, d32, d33,
                                           sub);
    const float    sig_val  = sigmoid_f32(dp_mine * ws_mine);
    const uint32_t src_base = (lane & 16u) + (sub & 3u) * 4u;
    float          acc      = 0.0f;
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        const float sg = __shfl(sig_val, int(src_base + s), 32);
        const float hs = __shfl(hn_val, int(src_base + s), 32);
        acc            = fmaf(sg, hs, acc);
    }
    if (sub < nm) x_out[uint64_t(tb + sub) * hidden + d] = f2bf_rne(acc / 4.0f);
}

// [P16-W12] k_hc_up_mix_x_i8_rd16_vec16_w12<kFull, kLe8>: k_hc_up_mix_x_i8_rd16_vec16_w10<kFull> for T = 2..16 (the W10 kernel
// only ran T = 5..16; T = 2..4 was rd4_vec16 with a 64-VGPR x[4][4] tile). kLe8 (T <= 8: at most the batches tb = 0, 4) hoists
// BOTH batches' strided hn loads up front next to w0..w3 / ws_mine (so they overlap the W_up and dws traffic) and unrolls the
// two batches without a loop; !kLe8 keeps the W10 #pragma unroll 1 batch loop. Every batch is hc_up_mix_w12_batch = the W10
// loop body verbatim (hc_up_dot16, reduce_scatter16, sigmoid_f32, shuffles, fmaf, f2bf_rne) => 0-bit-diff vs W10 / rd4 / R = 1.
// No LDS / barrier. Host contract: as k_hc_up_mix_x_i8_rd16_vec16_w10<kFull>; kLe8 additionally requires num_tokens <= 8.
template <bool kFull, bool kLe8>
__global__ __launch_bounds__(kUpThreads) void k_hc_up_mix_x_i8_rd16_vec16_w12(
    const float* __restrict__ hn, const float* __restrict__ dws, const int8_t* __restrict__ w_up_i8,
    const float* __restrict__ w_up_s, uint16_t* __restrict__ x_out, uint32_t num_tokens, uint32_t hidden,
    uint32_t lowrank) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid  = threadIdx.x >> 5;
    const uint32_t sub  = lane & 15u;
    const uint32_t half = lane >> 4;
    const uint32_t d    = (blockIdx.x * kUpWaves + wid) * 2u + half;
    // Half-wave uniform exit: no LDS / barrier in this kernel, and every shuffle below stays inside the half-wave.
    if (d >= hidden) return;

    const uint32_t c        = sub * 16u;
    const bool     active   = kFull ? true : (c < lowrank);
    const int8_t*  w_base   = w_up_i8 + uint64_t(d) * lowrank + c;
    const uint64_t s_stride = uint64_t(hidden) * lowrank;
    const uint32_t m_owner  = sub >> 2;
    const uint32_t s_owner  = sub & 3u;
    const uint64_t ls       = lowrank;
    uint4          w0       = make_uint4(0u, 0u, 0u, 0u);
    uint4          w1 = w0, w2 = w0, w3 = w0;
    if constexpr (kLe8) {
        // Both batches' hn values (tokens m_owner and 4 + m_owner) issued with the W_up / scale loads.
        const float hn_val0 = (m_owner < num_tokens) ? hn[(uint64_t(m_owner) * 4u + s_owner) * hidden + d] : 0.0f;
        const float hn_val1 =
            (4u + m_owner < num_tokens) ? hn[(uint64_t(4u + m_owner) * 4u + s_owner) * hidden + d] : 0.0f;
        if (active) {
            w0 = *reinterpret_cast<const uint4*>(w_base);
            w1 = *reinterpret_cast<const uint4*>(w_base + s_stride);
            w2 = *reinterpret_cast<const uint4*>(w_base + 2ull * s_stride);
            w3 = *reinterpret_cast<const uint4*>(w_base + 3ull * s_stride);
        }
        const float    ws_mine = w_up_s[uint64_t(s_owner) * hidden + d];
        const uint32_t nm0     = num_tokens < kHcOptUpTokens ? num_tokens : kHcOptUpTokens;  // 1..4
        hc_up_mix_w12_batch(dws, x_out, w0, w1, w2, w3, ws_mine, hn_val0, active, 0u, nm0, c, ls, lane, sub, hidden, d);
        if (num_tokens > kHcOptUpTokens) {  // block-uniform
            const uint32_t r1  = num_tokens - kHcOptUpTokens;
            const uint32_t nm1 = r1 < kHcOptUpTokens ? r1 : kHcOptUpTokens;  // 1..4
            hc_up_mix_w12_batch(dws, x_out, w0, w1, w2, w3, ws_mine, hn_val1, active, kHcOptUpTokens, nm1, c, ls, lane,
                                sub, hidden, d);
        }
    } else {
        if (active) {
            w0 = *reinterpret_cast<const uint4*>(w_base);
            w1 = *reinterpret_cast<const uint4*>(w_base + s_stride);
            w2 = *reinterpret_cast<const uint4*>(w_base + 2ull * s_stride);
            w3 = *reinterpret_cast<const uint4*>(w_base + 3ull * s_stride);
        }
        const float ws_mine = w_up_s[uint64_t(s_owner) * hidden + d];
#pragma unroll 1
        for (uint32_t tb = 0u; tb < num_tokens; tb += kHcOptUpTokens) {
            const uint32_t nm = (num_tokens - tb) < kHcOptUpTokens ? (num_tokens - tb) : kHcOptUpTokens;  // 1..4
            const float hn_val = (m_owner < nm) ? hn[(uint64_t(tb + m_owner) * 4u + s_owner) * hidden + d] : 0.0f;
            hc_up_mix_w12_batch(dws, x_out, w0, w1, w2, w3, ws_mine, hn_val, active, tb, nm, c, ls, lane, sub, hidden,
                                d);
        }
    }
}

// =====================================================================================================================
// [P18-W4] MAGNETO_Q4_HC_DOWN_P18 / MAGNETO_Q4_HC_UP_P18 (default 1; "0" disables; read once, the *_override_for_test hook wins):
// T = 5..8 decode / verify mHC down (+ W_inj) and up + mix. Launch counters are host enqueue counts (a captured graph counts once).
// =====================================================================================================================
constexpr uint32_t kP18CoresidentWgs = 128u;  // 64 CUs x 2 WG / CU at __launch_bounds__(256, 2)

std::atomic<int>      g_hc_down_p18_override{-1};
std::atomic<int>      g_hc_up_p18_override{-1};
std::atomic<uint64_t> g_hc_down_p18_launches{0u};
std::atomic<uint64_t> g_hc_up_p18_launches{0u};

bool hc_down_p18_on() noexcept {
    const int ov = g_hc_down_p18_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_DOWN_P18");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

bool hc_up_p18_on() noexcept {
    const int ov = g_hc_up_p18_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_UP_P18");
        return e != nullptr && std::string_view(e) == "1";
    }();
    return enabled;
}

// k_hc_down_x_i8_wide_p18: k_hc_down_x_i8_wide_vec16<4u> for T = 1..8 (dispatched for T = 5..8) with the W_inj tail split out of the
// 4-row last workgroup. Grid (lowrank / 4 [+ hc], 1), block 256, __launch_bounds__(256, 2) (<= 128 VGPRs, 2 WG / CU => the 64 + 4
// = 68 workgroups of the production shape are ONE residency wave on the 64 CUs):
//   blockIdx.x <  lowrank / 4 : W_down rows 4 b .. 4 b + 3 (wv[4][2] = 32 VGPRs, 4 x 8 KiB of HBM per WG);
//   blockIdx.x <  lowrank / 4 + hc (inj != nullptr) : ONE W_inj row (wq[4] = 16 VGPRs, 16 KiB of HBM) -- the 4 rows that used to be
//                                one workgroup's 64 VGPRs / 64 KiB serial tail now stream in 4 parallel workgroups.
// The hn tokens stream one at a time through xa[4] (q4_w10_fence keeps the k16 = 1 loads below the k16 = 0 dots). Per (row, token) every
// instruction is the wide_vec16 one: dot16_i8 over k16 = 0, 1 (W_down) / dot8 over j = 0..3 at (j * 256 + tid) * 8 (W_inj) from 0.0f,
// wave32_sum, the ascending-wave LDS merge, silu_f32((sum * w_down_s[r]) / hc) / 2 * sigmoid_f32(sum / hc) => 0-bit-diff vs
// k_hc_down_x_i8_wide_vec16<4u> / _w12 / k_hc_down_x_i8_opt_vec16 and rows_exact (token t independent of T). One LDS-only barrier;
// every early exit is block-uniform and precedes it. Host contract: hc == 4, K = 8192, lowrank % 4 == 0, T <= kWideTokens,
// lowrank / 4 + hc <= kP18CoresidentWgs (else the caller keeps <4u>), 16 B aligned views.
__global__ __launch_bounds__(kThreads, 2) void k_hc_down_x_i8_wide_p18(
    const float* __restrict__ hn, const int8_t* __restrict__ w_down_i8, const float* __restrict__ w_down_s,
    const uint16_t* __restrict__ w_inj, float* __restrict__ dws, float* __restrict__ inj, uint32_t num_tokens,
    uint32_t hc, uint32_t lowrank) {
    constexpr uint32_t kR = 4u;  // W_down rows per workgroup
    __shared__ float   s_part[kWideTokens * kR * kWaves];  // [token][row][wave], 1 KiB
    const uint32_t     nb      = lowrank / kR;
    const uint32_t     bx      = blockIdx.x;
    const bool         is_down = bx < nb;
    if (!is_down && (inj == nullptr || bx >= nb + hc)) return;  // block-uniform, before the barrier
    const uint32_t nt   = num_tokens < kWideTokens ? num_tokens : kWideTokens;  // 1..8
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;

    if (is_down) {
        const uint32_t r0 = bx * kR;
        uint4          wv[kR][2];
#pragma unroll
        for (uint32_t q = 0u; q < kR; ++q) {
#pragma unroll
            for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
                wv[q][k16] = *reinterpret_cast<const uint4*>(w_down_i8 + uint64_t(r0 + q) * 8192u + k16 * 4096u + tid * 16u);
            }
        }
#pragma unroll 1
        for (uint32_t t = 0u; t < nt; ++t) {
            const float* xb = hn + uint64_t(t) * 8192u + tid * 16u;
            float        acc[kR];
#pragma unroll
            for (uint32_t q = 0u; q < kR; ++q) acc[q] = 0.0f;
#pragma unroll
            for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
                float4 xa[4];
#pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) xa[c] = *reinterpret_cast<const float4*>(xb + k16 * 4096u + c * 4u);
#pragma unroll
                for (uint32_t q = 0u; q < kR; ++q) acc[q] = dot16_i8(wv[q][k16], xa[0], xa[1], xa[2], xa[3], acc[q]);
                q4_w10_fence();
            }
#pragma unroll
            for (uint32_t q = 0u; q < kR; ++q) {
                const float a = wave32_sum(acc[q]);
                if (lane == 0u) s_part[(t * kR + q) * kWaves + wave] = a;
            }
        }
    } else {
        const uint32_t ri = bx - nb;  // W_inj row (inj column)
        uint4          wq[4];
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            wq[j] = *reinterpret_cast<const uint4*>(w_inj + uint64_t(ri) * 8192u + (j * 256u + tid) * 8u);
        }
#pragma unroll 1
        for (uint32_t t = 0u; t < nt; ++t) {
            const float* xb  = hn + uint64_t(t) * 8192u;
            float        acc = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t c  = (j * 256u + tid) * 8u;
                const float4   a0 = *reinterpret_cast<const float4*>(xb + c);
                const float4   a1 = *reinterpret_cast<const float4*>(xb + c + 4u);
                acc               = dot8(wq[j], a0, a1, acc);
            }
            const float a = wave32_sum(acc);
            if (lane == 0u) s_part[(t * kR) * kWaves + wave] = a;
        }
    }
    q4_lds_barrier();
    if (tid < kWideTokens * kR) {
        const uint32_t q  = tid / kWideTokens;
        const uint32_t tt = tid % kWideTokens;
        if (tt < nt && (is_down || q == 0u)) {
            const float* sp  = &s_part[(tt * kR + q) * kWaves];
            float        sum = sp[0];
#pragma unroll
            for (uint32_t w = 1u; w < kWaves; ++w) sum += sp[w];
            if (is_down) {
                const uint32_t r = bx * kR + q;
                dws[uint64_t(tt) * lowrank + r] = silu_f32((sum * w_down_s[r]) / float(hc));
            } else {
                inj[uint64_t(tt) * hc + (bx - nb)] = 2.0f * sigmoid_f32(sum / float(hc));
            }
        }
    }
}

// [P18-W4] hc_up_mix_w12_batch's body (= the W10 loop body, 0-bit-diff) with the dws operand read from the staged LDS tile `sd`
// (float4 [8][64] flattened: token m = row m, 16 consecutive F32 of the lane at float4 index 4 sub .. 4 sub + 3) instead of global
// memory. lowrank == 256 (every lane active): the loads are the same F32 values, so every FP operation is unchanged.
__device__ __forceinline__ HcX16 hc_x16_lds(const float4* p) {
    HcX16 r;
    r.k0 = p[0];
    r.k1 = p[1];
    r.k2 = p[2];
    r.k3 = p[3];
    return r;
}

__device__ __forceinline__ void hc_up_mix_p18_batch(const float4* sd, uint16_t* __restrict__ x_out, const uint4 w0,
                                                    const uint4 w1, const uint4 w2, const uint4 w3, const float ws_mine,
                                                    const float hn_val, const uint32_t tb, const uint32_t nm,
                                                    const uint32_t lane, const uint32_t sub, const uint32_t hidden,
                                                    const uint32_t d) {
    const bool ok1 = nm > 1u;
    const bool ok2 = nm > 2u;
    const bool ok3 = nm > 3u;
    const float4* xp = sd + uint64_t(tb) * 64u + sub * 4u;

    float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
    float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
    float d20 = 0.0f, d21 = 0.0f, d22 = 0.0f, d23 = 0.0f;
    float d30 = 0.0f, d31 = 0.0f, d32 = 0.0f, d33 = 0.0f;
    // two dws rows in flight (xa: tokens 0, 2; xb: tokens 1, 3)
    HcX16 xa = hc_x16_lds(xp);
    HcX16 xb = hc_x16_zero();
    if (ok1) xb = hc_x16_lds(xp + 64u);
    d00 = hc_up_dot16(w0, xa.k0, xa.k1, xa.k2, xa.k3);
    d01 = hc_up_dot16(w1, xa.k0, xa.k1, xa.k2, xa.k3);
    d02 = hc_up_dot16(w2, xa.k0, xa.k1, xa.k2, xa.k3);
    d03 = hc_up_dot16(w3, xa.k0, xa.k1, xa.k2, xa.k3);
    q4_w10_fence();
    if (ok2) xa = hc_x16_lds(xp + 128u);
    if (ok1) {
        d10 = hc_up_dot16(w0, xb.k0, xb.k1, xb.k2, xb.k3);
        d11 = hc_up_dot16(w1, xb.k0, xb.k1, xb.k2, xb.k3);
        d12 = hc_up_dot16(w2, xb.k0, xb.k1, xb.k2, xb.k3);
        d13 = hc_up_dot16(w3, xb.k0, xb.k1, xb.k2, xb.k3);
    }
    q4_w10_fence();
    if (ok3) xb = hc_x16_lds(xp + 192u);
    if (ok2) {
        d20 = hc_up_dot16(w0, xa.k0, xa.k1, xa.k2, xa.k3);
        d21 = hc_up_dot16(w1, xa.k0, xa.k1, xa.k2, xa.k3);
        d22 = hc_up_dot16(w2, xa.k0, xa.k1, xa.k2, xa.k3);
        d23 = hc_up_dot16(w3, xa.k0, xa.k1, xa.k2, xa.k3);
    }
    if (ok3) {
        d30 = hc_up_dot16(w0, xb.k0, xb.k1, xb.k2, xb.k3);
        d31 = hc_up_dot16(w1, xb.k0, xb.k1, xb.k2, xb.k3);
        d32 = hc_up_dot16(w2, xb.k0, xb.k1, xb.k2, xb.k3);
        d33 = hc_up_dot16(w3, xb.k0, xb.k1, xb.k2, xb.k3);
    }
    const float dp_mine = reduce_scatter16(d00, d01, d02, d03, d10, d11, d12, d13, d20, d21, d22, d23, d30, d31, d32, d33,
                                           sub);
    const float    sig_val  = sigmoid_f32(dp_mine * ws_mine);
    const uint32_t src_base = (lane & 16u) + (sub & 3u) * 4u;
    float          acc      = 0.0f;
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        const float sg = __shfl(sig_val, int(src_base + s), 32);
        const float hs = __shfl(hn_val, int(src_base + s), 32);
        acc            = fmaf(sg, hs, acc);
    }
    if (sub < nm) x_out[uint64_t(tb + sub) * hidden + d] = f2bf_rne(acc / 4.0f);
}

// k_hc_up_mix_x_i8_lds_p18: k_hc_up_mix_x_i8_rd16_vec16_w10<true> / _w12<true, true> for T = 1..8 with the dws tile staged in LDS.
// grid (ceil(H / 16)' [stall-padded], 1), block 256 = 8 waves x 2 half-wave columns = 16 hidden columns, __launch_bounds__(256, 2).
// Order: W_up (w0..w3), the scale and BOTH batches' strided hn values are issued FIRST; then the T x 256 F32 dws tile is staged
// cooperatively (<= 2 float4 loads / thread) into __shared__ float4 s_dws[8][64] (8 KiB) -- all 8 waves share one copy instead of
// every half-wave re-reading it from L2 -- behind ONE LDS-only barrier; then the batch body (dot16 / reduce_scatter16 /
// sigmoid_f32 / shuffle mix) runs from LDS. Every batch is the W10 / W12 body verbatim => 0-bit-diff. Padding workgroups exit
// block-uniformly before the barrier. Host contract: hc == 4, lowrank == 256, hidden % 16 == 0, T <= 8, 16 B aligned dws / w_up_i8.
__global__ __launch_bounds__(kThreads, 2) void k_hc_up_mix_x_i8_lds_p18(
    const float* __restrict__ hn, const float* __restrict__ dws, const int8_t* __restrict__ w_up_i8,
    const float* __restrict__ w_up_s, uint16_t* __restrict__ x_out, uint32_t num_tokens, uint32_t hidden,
    uint32_t lowrank) {
    __shared__ float4 s_dws[8][64];  // [token][float4 of the 256-wide dws row], 8 KiB
    if (blockIdx.x * 16u >= hidden) return;  // block-uniform padding, before the barrier
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid  = tid >> 5;
    const uint32_t sub  = lane & 15u;
    const uint32_t half = lane >> 4;
    const uint32_t d    = (blockIdx.x * 8u + wid) * 2u + half;
    const bool     valid = d < hidden;
    const uint32_t dl    = valid ? d : 0u;  // clamped column keeps every pre-barrier load in bounds

    const uint32_t c        = sub * 16u;
    const int8_t*  w_base   = w_up_i8 + uint64_t(dl) * lowrank + c;
    const uint64_t s_stride = uint64_t(hidden) * lowrank;
    const uint32_t m_owner  = sub >> 2;
    const uint32_t s_owner  = sub & 3u;
    const float    hn_val0  = (m_owner < num_tokens) ? hn[(uint64_t(m_owner) * 4u + s_owner) * hidden + dl] : 0.0f;
    const float    hn_val1  = (4u + m_owner < num_tokens) ? hn[(uint64_t(4u + m_owner) * 4u + s_owner) * hidden + dl] : 0.0f;
    const uint4    w0       = *reinterpret_cast<const uint4*>(w_base);
    const uint4    w1       = *reinterpret_cast<const uint4*>(w_base + s_stride);
    const uint4    w2       = *reinterpret_cast<const uint4*>(w_base + 2ull * s_stride);
    const uint4    w3       = *reinterpret_cast<const uint4*>(w_base + 3ull * s_stride);
    const float    ws_mine  = w_up_s[uint64_t(s_owner) * hidden + dl];

#pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i) {
        const uint32_t idx = tid + i * kThreads;  // 0..511 = [token 0..7][float4 0..63]
        const uint32_t tok = idx >> 6;
        if (tok < num_tokens) {
            s_dws[tok][idx & 63u] = reinterpret_cast<const float4*>(dws + uint64_t(tok) * lowrank)[idx & 63u];
        }
    }
    q4_lds_barrier();
    if (!valid) return;  // half-wave uniform; no barrier follows

    const float4*  sd  = &s_dws[0][0];
    const uint32_t nm0 = num_tokens < kHcOptUpTokens ? num_tokens : kHcOptUpTokens;  // 1..4
    hc_up_mix_p18_batch(sd, x_out, w0, w1, w2, w3, ws_mine, hn_val0, 0u, nm0, lane, sub, hidden, d);
    if (num_tokens > kHcOptUpTokens) {  // block-uniform
        const uint32_t nm1 = num_tokens - kHcOptUpTokens;  // 1..4 (T <= 8)
        hc_up_mix_p18_batch(sd, x_out, w0, w1, w2, w3, ws_mine, hn_val1, kHcOptUpTokens, nm1, lane, sub, hidden, d);
    }
}

// =====================================================================================================================
// [P21] MAGNETO_Q4_MHC_DEC_OCC_P21 (default 1; "0" disables; read once, the set_mhc_dec_occ_p21_override hook wins): register-lean
// twins of k_hc_down_x_i8_wide_p18 (T = 5..8) and k_hc_up_mix_x_i8_rd16_vec16_w10 (T = 5..16), dispatched in exactly their slots
// (same grid / block / launch count). Root cause of the 176 / 144 VGPRs: the packed INT8 weight words (wv[4][2] = 8 uint4 in the
// down, w0..w3 = 4 uint4 in the up) are loop-invariant across the `#pragma unroll 1` token / batch loop, so LLVM hoists their
// int8 -> f32 unpacks (dot8_i8's sign extends + cvts) out of the loop: 128 (down) / 64 (up) F32 weight copies stay live for the
// whole kernel. hc_p21_opaque() (an empty `asm volatile` that "redefines" the packed words in place, no instruction) at the top of
// every iteration makes the words loop-variant for the optimizer, so each iteration re-unpacks them next to their dot (the FP32
// instructions and their order are untouched => 0-bit-diff vs P18 / W10 and rows_exact). Live set ~70 (down) / ~90 (up) VGPRs
// under `__launch_bounds__(kThreads, 4)` (down: 2 WGs / WGP = 4 waves / SIMD, <= 128 VGPRs) and `__launch_bounds__(kUpThreads, 4)`
// (up), the repo's standard occupancy convention: 2x the resident waves per SIMD of the 176 / 144-VGPR kernels.
// Launch counters are host enqueue counts (a captured graph counts once).
// =====================================================================================================================
std::atomic<int>      g_mhc_dec_occ_p21_override{-1};
std::atomic<uint64_t> g_mhc_dec_occ_p21_down_launches{0u};
std::atomic<uint64_t> g_mhc_dec_occ_p21_up_launches{0u};

bool hc_dec_occ_p21_on() noexcept {
    const int ov = g_mhc_dec_occ_p21_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_MHC_DEC_OCC_P21");
        return e != nullptr && !std::string_view(e).empty() && std::string_view(e) != "0";
    }();
    return enabled;
}

// Opaque in-place "redefinition" of four 32-bit register words (no instruction is emitted). volatile: never hoisted / CSE'd / removed,
// so values computed from `v` after it cannot be moved above it (in particular not out of the enclosing loop).
__device__ __forceinline__ void hc_p21_opaque(uint4& v) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(v.x), "+v"(v.y), "+v"(v.z), "+v"(v.w));
#else
    (void)v;
#endif
}

// k_hc_down_x_i8_wide_p18 verbatim + hc_p21_opaque on the register-resident W_down / W_inj words at the top of every token iteration.
// Host contract: as k_hc_down_x_i8_wide_p18 (hc == 4, K = 8192, lowrank % 4 == 0, T <= kWideTokens, 16 B aligned views).
__global__ __launch_bounds__(kThreads, 4) void k_hc_down_x_i8_wide_p21(
    const float* __restrict__ hn, const int8_t* __restrict__ w_down_i8, const float* __restrict__ w_down_s,
    const uint16_t* __restrict__ w_inj, float* __restrict__ dws, float* __restrict__ inj, uint32_t num_tokens,
    uint32_t hc, uint32_t lowrank) {
    constexpr uint32_t kR = 4u;  // W_down rows per workgroup
    __shared__ float   s_part[kWideTokens * kR * kWaves];  // [token][row][wave], 1 KiB
    const uint32_t     nb      = lowrank / kR;
    const uint32_t     bx      = blockIdx.x;
    const bool         is_down = bx < nb;
    if (!is_down && (inj == nullptr || bx >= nb + hc)) return;  // block-uniform, before the barrier
    const uint32_t nt   = num_tokens < kWideTokens ? num_tokens : kWideTokens;  // 1..8
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;

    if (is_down) {
        const uint32_t r0 = bx * kR;
        uint4          wv[kR][2];
#pragma unroll
        for (uint32_t q = 0u; q < kR; ++q) {
#pragma unroll
            for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
                wv[q][k16] = *reinterpret_cast<const uint4*>(w_down_i8 + uint64_t(r0 + q) * 8192u + k16 * 4096u + tid * 16u);
            }
        }
#pragma unroll 1
        for (uint32_t t = 0u; t < nt; ++t) {
#pragma unroll
            for (uint32_t q = 0u; q < kR; ++q) {
#pragma unroll
                for (uint32_t k16 = 0u; k16 < 2u; ++k16) hc_p21_opaque(wv[q][k16]);
            }
            const float* xb = hn + uint64_t(t) * 8192u + tid * 16u;
            float        acc[kR];
#pragma unroll
            for (uint32_t q = 0u; q < kR; ++q) acc[q] = 0.0f;
#pragma unroll
            for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
                float4 xa[4];
#pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) xa[c] = *reinterpret_cast<const float4*>(xb + k16 * 4096u + c * 4u);
#pragma unroll
                for (uint32_t q = 0u; q < kR; ++q) acc[q] = dot16_i8(wv[q][k16], xa[0], xa[1], xa[2], xa[3], acc[q]);
                q4_w10_fence();
            }
#pragma unroll
            for (uint32_t q = 0u; q < kR; ++q) {
                const float a = wave32_sum(acc[q]);
                if (lane == 0u) s_part[(t * kR + q) * kWaves + wave] = a;
            }
        }
    } else {
        const uint32_t ri = bx - nb;  // W_inj row (inj column)
        uint4          wq[4];
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            wq[j] = *reinterpret_cast<const uint4*>(w_inj + uint64_t(ri) * 8192u + (j * 256u + tid) * 8u);
        }
#pragma unroll 1
        for (uint32_t t = 0u; t < nt; ++t) {
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) hc_p21_opaque(wq[j]);
            const float* xb  = hn + uint64_t(t) * 8192u;
            float        acc = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t c  = (j * 256u + tid) * 8u;
                const float4   a0 = *reinterpret_cast<const float4*>(xb + c);
                const float4   a1 = *reinterpret_cast<const float4*>(xb + c + 4u);
                acc               = dot8(wq[j], a0, a1, acc);
            }
            const float a = wave32_sum(acc);
            if (lane == 0u) s_part[(t * kR) * kWaves + wave] = a;
        }
    }
    q4_lds_barrier();
    if (tid < kWideTokens * kR) {
        const uint32_t q  = tid / kWideTokens;
        const uint32_t tt = tid % kWideTokens;
        if (tt < nt && (is_down || q == 0u)) {
            const float* sp  = &s_part[(tt * kR + q) * kWaves];
            float        sum = sp[0];
#pragma unroll
            for (uint32_t w = 1u; w < kWaves; ++w) sum += sp[w];
            if (is_down) {
                const uint32_t r = bx * kR + q;
                dws[uint64_t(tt) * lowrank + r] = silu_f32((sum * w_down_s[r]) / float(hc));
            } else {
                inj[uint64_t(tt) * hc + (bx - nb)] = 2.0f * sigmoid_f32(sum / float(hc));
            }
        }
    }
}

// k_hc_up_mix_x_i8_rd16_vec16_w10<kFull> verbatim + hc_p21_opaque on w0..w3 at the top of every 4-token batch.
// Host contract: as k_hc_up_mix_x_i8_rd16_vec16_w10<kFull> (hc == 4, lowrank <= 256, lowrank % 16 == 0, T <= 16, 16 B aligned
// w_up_i8 / dws; kFull additionally lowrank == 256).
template <bool kFull>
__global__ __launch_bounds__(kUpThreads, 4) void k_hc_up_mix_x_i8_rd16_vec16_p21(
    const float* __restrict__ hn, const float* __restrict__ dws, const int8_t* __restrict__ w_up_i8,
    const float* __restrict__ w_up_s, uint16_t* __restrict__ x_out, uint32_t num_tokens, uint32_t hidden,
    uint32_t lowrank) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid  = threadIdx.x >> 5;
    const uint32_t sub  = lane & 15u;
    const uint32_t half = lane >> 4;
    const uint32_t d    = (blockIdx.x * kUpWaves + wid) * 2u + half;
    // Half-wave uniform exit: no LDS / barrier in this kernel, and every shuffle below stays inside the half-wave.
    if (d >= hidden) return;

    const uint32_t c        = sub * 16u;
    const bool     active   = kFull ? true : (c < lowrank);
    const int8_t*  w_base   = w_up_i8 + uint64_t(d) * lowrank + c;
    const uint64_t s_stride = uint64_t(hidden) * lowrank;
    uint4          w0       = make_uint4(0u, 0u, 0u, 0u);
    uint4          w1 = w0, w2 = w0, w3 = w0;
    if (active) {
        w0 = *reinterpret_cast<const uint4*>(w_base);
        w1 = *reinterpret_cast<const uint4*>(w_base + s_stride);
        w2 = *reinterpret_cast<const uint4*>(w_base + 2ull * s_stride);
        w3 = *reinterpret_cast<const uint4*>(w_base + 3ull * s_stride);
    }
    const uint32_t m_owner = sub >> 2;
    const uint32_t s_owner = sub & 3u;
    const float    ws_mine = w_up_s[uint64_t(s_owner) * hidden + d];
    const uint64_t ls      = lowrank;
#pragma unroll 1
    for (uint32_t tb = 0u; tb < num_tokens; tb += kHcOptUpTokens) {
        hc_p21_opaque(w0);
        hc_p21_opaque(w1);
        hc_p21_opaque(w2);
        hc_p21_opaque(w3);
        const uint32_t nm = (num_tokens - tb) < kHcOptUpTokens ? (num_tokens - tb) : kHcOptUpTokens;  // 1..4
        const float    hn_val = (m_owner < nm) ? hn[(uint64_t(tb + m_owner) * 4u + s_owner) * hidden + d] : 0.0f;
        const bool     ok0    = active;  // token slot m of the batch is live on this lane
        const bool     ok1    = active && nm > 1u;
        const bool     ok2    = active && nm > 2u;
        const bool     ok3    = active && nm > 3u;
        const float*   xp     = dws + uint64_t(tb) * ls + c;

        float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
        float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
        float d20 = 0.0f, d21 = 0.0f, d22 = 0.0f, d23 = 0.0f;
        float d30 = 0.0f, d31 = 0.0f, d32 = 0.0f, d33 = 0.0f;
        // two dws rows in flight (xa: tokens 0, 2; xb: tokens 1, 3)
        HcX16 xa = hc_x16_zero();
        HcX16 xb = hc_x16_zero();
        if (ok0) xa = hc_x16_load(xp);
        if (ok1) xb = hc_x16_load(xp + ls);
        if (ok0) {
            d00 = hc_up_dot16(w0, xa.k0, xa.k1, xa.k2, xa.k3);
            d01 = hc_up_dot16(w1, xa.k0, xa.k1, xa.k2, xa.k3);
            d02 = hc_up_dot16(w2, xa.k0, xa.k1, xa.k2, xa.k3);
            d03 = hc_up_dot16(w3, xa.k0, xa.k1, xa.k2, xa.k3);
        }
        q4_w10_fence();  // token 2's load reuses xa's registers: keep it below token 0's dots
        if (ok2) xa = hc_x16_load(xp + 2ull * ls);
        if (ok1) {
            d10 = hc_up_dot16(w0, xb.k0, xb.k1, xb.k2, xb.k3);
            d11 = hc_up_dot16(w1, xb.k0, xb.k1, xb.k2, xb.k3);
            d12 = hc_up_dot16(w2, xb.k0, xb.k1, xb.k2, xb.k3);
            d13 = hc_up_dot16(w3, xb.k0, xb.k1, xb.k2, xb.k3);
        }
        q4_w10_fence();
        if (ok3) xb = hc_x16_load(xp + 3ull * ls);
        if (ok2) {
            d20 = hc_up_dot16(w0, xa.k0, xa.k1, xa.k2, xa.k3);
            d21 = hc_up_dot16(w1, xa.k0, xa.k1, xa.k2, xa.k3);
            d22 = hc_up_dot16(w2, xa.k0, xa.k1, xa.k2, xa.k3);
            d23 = hc_up_dot16(w3, xa.k0, xa.k1, xa.k2, xa.k3);
        }
        if (ok3) {
            d30 = hc_up_dot16(w0, xb.k0, xb.k1, xb.k2, xb.k3);
            d31 = hc_up_dot16(w1, xb.k0, xb.k1, xb.k2, xb.k3);
            d32 = hc_up_dot16(w2, xb.k0, xb.k1, xb.k2, xb.k3);
            d33 = hc_up_dot16(w3, xb.k0, xb.k1, xb.k2, xb.k3);
        }
        const float dp_mine = reduce_scatter16(d00, d01, d02, d03, d10, d11, d12, d13, d20, d21, d22, d23, d30, d31, d32,
                                               d33, sub);
        const float    sig_val  = sigmoid_f32(dp_mine * ws_mine);
        const uint32_t src_base = (lane & 16u) + (sub & 3u) * 4u;
        float          acc      = 0.0f;
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const float sg = __shfl(sig_val, int(src_base + s), 32);
            const float hs = __shfl(hn_val, int(src_base + s), 32);
            acc            = fmaf(sg, hs, acc);
        }
        if (sub < nm) x_out[uint64_t(tb + sub) * hidden + d] = f2bf_rne(acc / 4.0f);
    }
}

// =====================================================================================================================
// [P22] MAGNETO_Q4_MHC_DEC_FAST_P22 (default 1; "0" = the exact pre-P22 dispatch; read once, set_mhc_dec_fast_p22_override wins).
// Root cause of the profile's 17,472 k_hc_down_x_i8_wide_vec16 calls (avg 15.6 us vs 10.5 us for k_hc_down_x_i8_wide_p18): the
// P18 down slot is capped at kWideTokens = 8 tokens, so every T = 9..16 Class X down (every c = 9..16 decode batch and multi-slot
// verify window, plus the DFlash2 chain2 verify window when the opt-in MAGNETO_Q4_DF_CHAIN2_P19=1 is set; through
// launch_hc_write_read on 1x and launch_hc_read_from_hn on TP = 2) fell through to
// k_hc_down_x_i8_wide_vec16<4u> on grid (65, 2): 130 workgroups (> the 128 co-resident at 2 WG / CU, so a second residency wave)
// whose two W_inj workgroups each run 4 rows x 8 tokens serially (the long pole).
// k_hc_down_x_i8_wide_p22: the P18 W_down body over the token group blockIdx.y (tokens [8 y, 8 y + 8)), grid (lowrank / 4, ceil(T / 8))
// = 64 x 2 = 128 workgroups = ONE residency wave, and NO W_inj workgroups: the hc x nt (row, token) W_inj dots of the group are
// spread one per workgroup (workgroup b < hc * nt owns W_inj row b % hc of token b / hc), run after the block's W_down token loop.
// Per (row, token) every instruction is the P18 / wide_vec16 one: dot16_i8 over k16 = 0, 1 (W_down) / dot8 over j = 0..3 at
// (j * 256 + tid) * 8 (W_inj) from 0.0f, wave32_sum, the ascending 8-wave LDS merge, silu_f32((sum * w_down_s[r]) / hc) /
// 2 * sigmoid_f32(sum / hc) => 0-bit-diff vs k_hc_down_x_i8_wide_vec16<4u> (and P18 / opt_vec16 / the T == 1 kernel), rows_exact.
// Also dispatched at T = 2..4 (gy = 1) in place of k_hc_down_x_i8_opt_vec16 (W_down read ceil(T / 2) times + one serial 4-row
// W_inj WG): same per-(row, token) chain => 0-bit-diff. NOT at T = 1 (k_hc_down_x_i8_t1_vec16's 130 x 2-row WGs give twice the
// memory-level parallelism of 64 x 4-row WGs on a pure weight stream; only the 2 W_inj WGs spill, unmeasured trade => kept) and
// NOT at T = 5..8 (the measured P18 slot: its 4 parallel W_inj WGs overlap the W_down sweep instead of extending WGs 0..31).
// One LDS-only barrier; every early exit is block-uniform and precedes it. hc_p21_opaque on the packed W_down words at the top of
// every token iteration (the P21 idiom: no instruction, the int8 -> f32 unpack stays next to its dot => ~70 instead of ~176 live
// VGPRs, FP32 instructions unchanged); q4_w10_fence keeps the W_inj loads below the W_down token loop. Host contract: hc == 4, K = 8192,
// lowrank % 4 == 0, lowrank / 4 >= hc * kWideTokens (every W_inj unit has a workgroup), lowrank / 4 * ceil(T / 8) <=
// kP18CoresidentWgs, T <= 2 * kWideTokens, 16 B aligned views. Launch counter: host enqueue count (a captured graph counts once).
// =====================================================================================================================
std::atomic<int>      g_mhc_dec_fast_p22_override{-1};
std::atomic<uint64_t> g_mhc_dec_fast_p22_launches{0u};

bool hc_dec_fast_p22_on() noexcept {
    const int ov = g_mhc_dec_fast_p22_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_MHC_DEC_FAST_P22");
        return e != nullptr && e[0] != '\0' && std::string_view(e) != "0";
    }();
    return enabled;
}

__global__ __launch_bounds__(kThreads, 2) void k_hc_down_x_i8_wide_p22(
    const float* __restrict__ hn, const int8_t* __restrict__ w_down_i8, const float* __restrict__ w_down_s,
    const uint16_t* __restrict__ w_inj, float* __restrict__ dws, float* __restrict__ inj, uint32_t num_tokens,
    uint32_t hc, uint32_t lowrank) {
    constexpr uint32_t kR = 4u;                             // W_down rows per workgroup
    __shared__ float   s_part[kWideTokens * kR * kWaves];  // [token][row][wave], 1 KiB
    __shared__ float   s_inj[kWaves];                      // [wave] of this workgroup's W_inj (row, token) unit, 32 B
    const uint32_t     nb = lowrank / kR;
    const uint32_t     bx = blockIdx.x;
    const uint32_t     t0 = blockIdx.y * kWideTokens;
    if (bx >= nb || t0 >= num_tokens) return;  // block-uniform, before the barrier
    const uint32_t nt      = (num_tokens - t0) < kWideTokens ? (num_tokens - t0) : kWideTokens;  // 1..8
    const uint32_t ri      = bx % hc;                                                              // W_inj row (inj column)
    const uint32_t ti      = bx / hc;                                                              // token of the group
    const bool     has_inj = inj != nullptr && ti < nt;                                            // block-uniform
    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & 31u;
    const uint32_t wave    = tid >> 5;
    const float*   hg      = hn + uint64_t(t0) * 8192u;  // token 0 of this group

    {
        const uint32_t r0 = bx * kR;
        uint4          wv[kR][2];
#pragma unroll
        for (uint32_t q = 0u; q < kR; ++q) {
#pragma unroll
            for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
                wv[q][k16] = *reinterpret_cast<const uint4*>(w_down_i8 + uint64_t(r0 + q) * 8192u + k16 * 4096u + tid * 16u);
            }
        }
#pragma unroll 1
        for (uint32_t t = 0u; t < nt; ++t) {
            // [P21 idiom] keep the int8 -> f32 unpack of the register-resident words inside the token loop (no instruction;
            // ~70 instead of ~176 live VGPRs, FP32 instructions / order unchanged).
#pragma unroll
            for (uint32_t q = 0u; q < kR; ++q) {
#pragma unroll
                for (uint32_t k16 = 0u; k16 < 2u; ++k16) hc_p21_opaque(wv[q][k16]);
            }
            const float* xb = hg + uint64_t(t) * 8192u + tid * 16u;
            float        acc[kR];
#pragma unroll
            for (uint32_t q = 0u; q < kR; ++q) acc[q] = 0.0f;
#pragma unroll
            for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
                float4 xa[4];
#pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) xa[c] = *reinterpret_cast<const float4*>(xb + k16 * 4096u + c * 4u);
#pragma unroll
                for (uint32_t q = 0u; q < kR; ++q) acc[q] = dot16_i8(wv[q][k16], xa[0], xa[1], xa[2], xa[3], acc[q]);
                q4_w10_fence();
            }
#pragma unroll
            for (uint32_t q = 0u; q < kR; ++q) {
                const float a = wave32_sum(acc[q]);
                if (lane == 0u) s_part[(t * kR + q) * kWaves + wave] = a;
            }
        }
    }
    if (has_inj) {
        q4_w10_fence();  // W_inj loads stay below the W_down token loop (live set)
        uint4 wq[4];
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            wq[j] = *reinterpret_cast<const uint4*>(w_inj + uint64_t(ri) * 8192u + (j * 256u + tid) * 8u);
        }
        const float* xb  = hg + uint64_t(ti) * 8192u;
        float        acc = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t c  = (j * 256u + tid) * 8u;
            const float4   a0 = *reinterpret_cast<const float4*>(xb + c);
            const float4   a1 = *reinterpret_cast<const float4*>(xb + c + 4u);
            acc               = dot8(wq[j], a0, a1, acc);
        }
        const float a = wave32_sum(acc);
        if (lane == 0u) s_inj[wave] = a;
    }
    q4_lds_barrier();
    if (tid < kWideTokens * kR) {
        const uint32_t q  = tid / kWideTokens;
        const uint32_t tt = tid % kWideTokens;
        if (tt < nt) {
            const float* sp  = &s_part[(tt * kR + q) * kWaves];
            float        sum = sp[0];
#pragma unroll
            for (uint32_t w = 1u; w < kWaves; ++w) sum += sp[w];
            const uint32_t r = bx * kR + q;
            dws[uint64_t(t0 + tt) * lowrank + r] = silu_f32((sum * w_down_s[r]) / float(hc));
        }
    } else if (tid == kWideTokens * kR && has_inj) {
        float sum = s_inj[0];
#pragma unroll
        for (uint32_t w = 1u; w < kWaves; ++w) sum += s_inj[w];
        inj[uint64_t(t0 + ti) * hc + ri] = 2.0f * sigmoid_f32(sum / float(hc));
    }
}

// Host predicate of the P22 slot (pure function of the cached knob / test override, the weights and T): the call is in the
// T = 9..16 wide_vec16<4u> slot of launch_down_x_i8 (checked by the caller) and the P22 grid / W_inj distribution fits.
bool hc_dec_fast_p22_fits(const HcWeights& w, uint32_t T, bool with_inj) noexcept {
    if (!hc_dec_fast_p22_on()) return false;
    if (w.hc != 4u || (w.lowrank & 3u) != 0u || T == 0u || T > 2u * kWideTokens) return false;
    const uint32_t nb = w.lowrank / 4u;
    const uint32_t gy = (T + kWideTokens - 1u) / kWideTokens;
    if (with_inj && nb < w.hc * kWideTokens) return false;
    return uint64_t(nb) * gy <= kP18CoresidentWgs;
}

// =====================================================================================================================
// [P25] MAGNETO_Q4_MHC_CU_P25 & MAGNETO_Q4_HC_WN_DOWN_P25 (both default 1; "0" disables):
//   1. k_hc_down_x_i8_cu_p25<kTokGroup>           : CU-scaled Class X down (+ strided W_inj) for T = 2..16 (0-bit-diff).
//   2. k_hc_up_mix_x_i8_cu_p25<kFull, kCommit, kTokGroup> : CU-scaled coalesced Class X up + mix (+ optional HcCommit)
//      for T = 1..16 (0-bit-diff).
//   3. k_hc_write_norm_down_p25<kYBf16, kTokGroup>: fused 1x write + RMSNorm + down (+ strided W_inj) in ONE launch for
//      T = 1..16, paired with k_hc_up_mix_x_i8_cu_p25<kFull, true, kTokGroup> (0-bit-diff, eliminates k_hc_write_norm_x).
// All kernels: __launch_bounds__(kThreads, 2) (guaranteed VSP=0 / PRIV=0, fits 17 KiB LDS), LDS-only barriers (g_inv = 0).
// =====================================================================================================================
std::atomic<int>      g_mhc_cu_p25_override{-1};
std::atomic<uint64_t> g_mhc_cu_p25_down_launches{0u};
std::atomic<uint64_t> g_mhc_cu_p25_up_launches{0u};

std::atomic<int>      g_hc_wn_down_p25_override{-1};
std::atomic<uint64_t> g_hc_wn_down_p25_launches{0u};

bool hc_cu_p25_env() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_MHC_CU_P25");
        return e != nullptr && !std::string_view(e).empty() && std::string_view(e) != "0";
    }();
    return enabled;
}

bool hc_cu_p25_on() noexcept {
    const int ov = g_mhc_cu_p25_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return hc_cu_p25_env();
}

bool hc_wn_down_p25_env() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_WN_DOWN_P25");
        return e != nullptr && !std::string_view(e).empty() && std::string_view(e) != "0";
    }();
    return enabled;
}

bool hc_wn_down_p25_on() noexcept {
    const int ov = g_hc_wn_down_p25_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return hc_wn_down_p25_env();
}

// [P25-1] CU-scaled Class X down (+ strided W_inj): grid (stall_pad(lowrank / 4), ceil(T / kTokGroup)), block 256.
// kTokGroup = 2 (T = 2..4 -> up to 128 WGs) or 4 (T = 5..16 -> 128 / 192 / 268 WGs across 64 CUs).
// Exact dot16_i8 (W_down) / dot8 (W_inj) / wave32_sum / ascending 8-wave LDS merge -> 0-bit-diff & rows_exact.
template <uint32_t kTokGroup>
__global__ __launch_bounds__(kThreads, 2) void k_hc_down_x_i8_cu_p25(
    const float* __restrict__ hn, const int8_t* __restrict__ w_down_i8, const float* __restrict__ w_down_s,
    const uint16_t* __restrict__ w_inj, float* __restrict__ dws, float* __restrict__ inj, uint32_t num_tokens,
    uint32_t lowrank) {
    static_assert(kTokGroup == 2u || kTokGroup == 4u, "k_hc_down_x_i8_cu_p25: kTokGroup must be 2 or 4");
    constexpr uint32_t kR = 4u;
    __shared__ float   s_part[kTokGroup * kR * kWaves];  // <= 512 B
    __shared__ float   s_inj[kWaves];                    //     32 B

    const uint32_t nb = lowrank / kR;
    const uint32_t bx = blockIdx.x;
    const uint32_t t0 = blockIdx.y * kTokGroup;
    if (bx >= nb || t0 >= num_tokens) return;  // block-uniform (stall padding), before any barrier

    const uint32_t nt       = (num_tokens - t0) < kTokGroup ? (num_tokens - t0) : kTokGroup;
    const bool     spread   = nb >= 64u;
    const bool     inj_slot = spread ? ((bx & 3u) == 0u) : true;
    const uint32_t u        = spread ? (bx >> 2) : bx;
    const uint32_t ti       = u >> 2;
    const uint32_t ri       = u & 3u;
    const bool     has_inj  = (inj != nullptr) && inj_slot && (ti < nt);
    const uint32_t tid      = threadIdx.x;
    const uint32_t lane     = tid & 31u;
    const uint32_t wave     = tid >> 5;
    const float*   hg       = hn + uint64_t(t0) * 8192u;

    {
        const uint32_t r0 = bx * kR;
        uint4          wv[kR][2];
#pragma unroll
        for (uint32_t q = 0u; q < kR; ++q) {
#pragma unroll
            for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
                wv[q][k16] = *reinterpret_cast<const uint4*>(w_down_i8 + uint64_t(r0 + q) * 8192u + k16 * 4096u + tid * 16u);
            }
        }
#pragma unroll 1
        for (uint32_t t = 0u; t < nt; ++t) {
#pragma unroll
            for (uint32_t q = 0u; q < kR; ++q) {
#pragma unroll
                for (uint32_t k16 = 0u; k16 < 2u; ++k16) hc_p21_opaque(wv[q][k16]);
            }
            const float* xb = hg + uint64_t(t) * 8192u + tid * 16u;
            float        acc[kR];
#pragma unroll
            for (uint32_t q = 0u; q < kR; ++q) acc[q] = 0.0f;
#pragma unroll
            for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
                float4 xa[4];
#pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) xa[c] = *reinterpret_cast<const float4*>(xb + k16 * 4096u + c * 4u);
#pragma unroll
                for (uint32_t q = 0u; q < kR; ++q) acc[q] = dot16_i8(wv[q][k16], xa[0], xa[1], xa[2], xa[3], acc[q]);
                q4_w10_fence();
            }
#pragma unroll
            for (uint32_t q = 0u; q < kR; ++q) {
                const float a = wave32_sum(acc[q]);
                if (lane == 0u) s_part[(t * kR + q) * kWaves + wave] = a;
            }
        }
    }
    if (has_inj) {
        q4_w10_fence();
        const float* xb  = hg + uint64_t(ti) * 8192u;
        float        acc = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t c  = (j * 256u + tid) * 8u;
            const uint4    wq = *reinterpret_cast<const uint4*>(w_inj + uint64_t(ri) * 8192u + c);
            const float4   a0 = *reinterpret_cast<const float4*>(xb + c);
            const float4   a1 = *reinterpret_cast<const float4*>(xb + c + 4u);
            acc               = dot8(wq, a0, a1, acc);
        }
        const float a = wave32_sum(acc);
        if (lane == 0u) s_inj[wave] = a;
    }
    q4_lds_barrier();
    if (tid < kTokGroup * kR) {
        const uint32_t q  = tid / kTokGroup;
        const uint32_t tt = tid % kTokGroup;
        if (tt < nt) {
            const float* sp  = &s_part[(tt * kR + q) * kWaves];
            float        sum = sp[0];
#pragma unroll
            for (uint32_t w = 1u; w < kWaves; ++w) sum += sp[w];
            const uint32_t r = bx * kR + q;
            dws[uint64_t(t0 + tt) * lowrank + r] = silu_f32((sum * w_down_s[r]) / 4.0f);
        }
    } else if (tid == kTokGroup * kR && has_inj) {
        float sum = s_inj[0];
#pragma unroll
        for (uint32_t w = 1u; w < kWaves; ++w) sum += s_inj[w];
        inj[uint64_t(t0 + ti) * 4u + ri] = 2.0f * sigmoid_f32(sum / 4.0f);
    }
}

// [P25-1 / P25-2] CU-scaled coalesced Class X up + mix (+ optional HcCommit): grid (stall_pad(ceil(H / 32)), ceil(T / kTokGroup)),
// block 256 = 8 waves (2 passes x 2 cols/wave = 32 cols/WG). Coalesced 128 B loads of hn & float4 loads of dws into 6.25 KiB LDS,
// coalesced uint4 stores of x_out. Exact hc_up_dot16 + reduce_scatter16 + sigmoid_f32 + fmaf mix -> 0-bit-diff & rows_exact.
template <bool kFull, bool kCommit, uint32_t kTokGroup>
__global__ __launch_bounds__(kThreads, 2) void k_hc_up_mix_x_i8_cu_p25(
    const float* __restrict__ hn, const float* __restrict__ dws, const int8_t* __restrict__ w_up_i8,
    const float* __restrict__ w_up_s, uint16_t* __restrict__ x_out, uint32_t num_tokens, uint32_t hidden,
    uint32_t lowrank, uint32_t x16, HcCommit cm) {
    static_assert(kTokGroup == 1u || kTokGroup == 2u || kTokGroup == 4u, "k_hc_up_mix_x_i8_cu_p25: kTokGroup in {1, 2, 4}");
    __shared__ float    s_hn[kTokGroup][4u][32u];                         // <= 2,048 B
    __shared__ float4   s_dws[kTokGroup][64u];                            // <= 4,096 B
    __shared__ __attribute__((aligned(16))) uint16_t s_out[kTokGroup][32u];  // <=   256 B

    const uint32_t d0 = blockIdx.x * 32u;
    const uint32_t t0 = blockIdx.y * kTokGroup;
    if (d0 >= hidden || t0 >= num_tokens) return;  // block-uniform (stall padding), before any barrier

    const uint32_t nt   = (num_tokens - t0) < kTokGroup ? (num_tokens - t0) : kTokGroup;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid  = tid >> 5;
    const uint32_t sub  = lane & 15u;
    const uint32_t half = lane >> 4;

    if constexpr (kCommit) {
        // Race-free commit of h_new -> h (32 cols = 4 uint4 per (token, stream)) and inj_new -> inj (block 0).
        if (tid < 16u * nt) {
            const uint32_t m   = tid >> 4;
            const uint32_t s   = (tid >> 2) & 3u;
            const uint32_t u4  = tid & 3u;
            const uint32_t col = d0 + u4 * 8u;
            if (col + 8u <= hidden) {
                const uint64_t o = (uint64_t(t0 + m) * 4u + s) * hidden + col;
                *reinterpret_cast<uint4*>(cm.h + o) = *reinterpret_cast<const uint4*>(cm.h_new + o);
            }
        }
        if (blockIdx.x == 0u && tid >= 64u && tid < 64u + nt) {
            const uint64_t o = uint64_t(t0 + (tid - 64u)) * 4u;
            *reinterpret_cast<float4*>(cm.inj + o) = *reinterpret_cast<const float4*>(cm.inj_new + o);
        }
    } else {
        (void)cm;
    }

    // 1. Coalesced 128 B cache-line loads of hn[t0 .. t0 + nt, 0..3, d0 .. d0 + 31] into s_hn.
    for (uint32_t i = tid; i < nt * 128u; i += kThreads) {
        const uint32_t m   = i >> 7;
        const uint32_t s   = (i >> 5) & 3u;
        const uint32_t c32 = i & 31u;
        const uint32_t d   = d0 + c32;
        s_hn[m][s][c32]    = (d < hidden) ? hn[(uint64_t(t0 + m) * 4u + s) * hidden + d] : 0.0f;
    }

    // 2. Coalesced float4 loads of dws[t0 .. t0 + nt, 0 .. lowrank) into s_dws.
    for (uint32_t i = tid; i < nt * 64u; i += kThreads) {
        const uint32_t m  = i >> 6;
        const uint32_t k4 = i & 63u;
        if (kFull || k4 * 4u < lowrank) {
            s_dws[m][k4] = *reinterpret_cast<const float4*>(dws + uint64_t(t0 + m) * lowrank + k4 * 4u);
        } else {
            s_dws[m][k4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    q4_lds_barrier();

    // 3. Two passes of 2 columns / wave = 32 columns / WG (exact W10 / rd4 arithmetic -> 0-bit-diff).
    const uint32_t c        = sub * 16u;
    const bool     active   = kFull ? true : (c < lowrank);
    const uint32_t c_safe   = kFull ? c : (active ? c : 0u);
    const uint64_t s_stride = uint64_t(hidden) * lowrank;
    const uint32_t m_owner  = sub >> 2;
    const uint32_t s_owner  = sub & 3u;
    const uint32_t src_base = (lane & 16u) + (sub & 3u) * 4u;

#pragma unroll 1
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t col_loc = pass * 16u + wid * 2u + half;
        const uint32_t d       = d0 + col_loc;
        if (d < hidden) {  // half-wave uniform; no barrier inside
            const int8_t* w_base = w_up_i8 + uint64_t(d) * lowrank + c_safe;
            uint4         w0     = *reinterpret_cast<const uint4*>(w_base);
            uint4         w1     = *reinterpret_cast<const uint4*>(w_base + s_stride);
            uint4         w2     = *reinterpret_cast<const uint4*>(w_base + 2ull * s_stride);
            uint4         w3     = *reinterpret_cast<const uint4*>(w_base + 3ull * s_stride);
            const float ws_mine = w_up_s[uint64_t(s_owner) * hidden + d];
            const float hn_val =
                (m_owner < nt) ? s_hn[m_owner < kTokGroup ? m_owner : 0u][s_owner][col_loc] : 0.0f;

            float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
            float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
            float d20 = 0.0f, d21 = 0.0f, d22 = 0.0f, d23 = 0.0f;
            float d30 = 0.0f, d31 = 0.0f, d32 = 0.0f, d33 = 0.0f;

            HcX16 xa = hc_x16_lds(&s_dws[0][sub * 4u]);
            [[maybe_unused]] HcX16 xb = hc_x16_zero();
            if constexpr (kTokGroup > 1u) {
                if (nt > 1u) xb = hc_x16_lds(&s_dws[1][sub * 4u]);
            }
            d00 = hc_up_dot16(w0, xa.k0, xa.k1, xa.k2, xa.k3);
            d01 = hc_up_dot16(w1, xa.k0, xa.k1, xa.k2, xa.k3);
            d02 = hc_up_dot16(w2, xa.k0, xa.k1, xa.k2, xa.k3);
            d03 = hc_up_dot16(w3, xa.k0, xa.k1, xa.k2, xa.k3);
            if constexpr (kTokGroup > 1u) {
                if constexpr (kTokGroup > 2u) {
                    q4_w10_fence();
                    if (nt > 2u) xa = hc_x16_lds(&s_dws[2][sub * 4u]);
                }
                if (nt > 1u) {
                    hc_p21_opaque(w0);
                    hc_p21_opaque(w1);
                    hc_p21_opaque(w2);
                    hc_p21_opaque(w3);
                    d10 = hc_up_dot16(w0, xb.k0, xb.k1, xb.k2, xb.k3);
                    d11 = hc_up_dot16(w1, xb.k0, xb.k1, xb.k2, xb.k3);
                    d12 = hc_up_dot16(w2, xb.k0, xb.k1, xb.k2, xb.k3);
                    d13 = hc_up_dot16(w3, xb.k0, xb.k1, xb.k2, xb.k3);
                }
            }
            if constexpr (kTokGroup > 2u) {
                q4_w10_fence();
                if (nt > 3u) xb = hc_x16_lds(&s_dws[3][sub * 4u]);
                if (nt > 2u) {
                    hc_p21_opaque(w0);
                    hc_p21_opaque(w1);
                    hc_p21_opaque(w2);
                    hc_p21_opaque(w3);
                    d20 = hc_up_dot16(w0, xa.k0, xa.k1, xa.k2, xa.k3);
                    d21 = hc_up_dot16(w1, xa.k0, xa.k1, xa.k2, xa.k3);
                    d22 = hc_up_dot16(w2, xa.k0, xa.k1, xa.k2, xa.k3);
                    d23 = hc_up_dot16(w3, xa.k0, xa.k1, xa.k2, xa.k3);
                }
                if (nt > 3u) {
                    hc_p21_opaque(w0);
                    hc_p21_opaque(w1);
                    hc_p21_opaque(w2);
                    hc_p21_opaque(w3);
                    d30 = hc_up_dot16(w0, xb.k0, xb.k1, xb.k2, xb.k3);
                    d31 = hc_up_dot16(w1, xb.k0, xb.k1, xb.k2, xb.k3);
                    d32 = hc_up_dot16(w2, xb.k0, xb.k1, xb.k2, xb.k3);
                    d33 = hc_up_dot16(w3, xb.k0, xb.k1, xb.k2, xb.k3);
                }
            }
            if constexpr (!kFull) {
                if (!active) {
                    d00 = d01 = d02 = d03 = 0.0f;
                    d10 = d11 = d12 = d13 = 0.0f;
                    d20 = d21 = d22 = d23 = 0.0f;
                    d30 = d31 = d32 = d33 = 0.0f;
                }
            }
            const float dp_mine =
                reduce_scatter16(d00, d01, d02, d03, d10, d11, d12, d13, d20, d21, d22, d23, d30, d31, d32, d33, sub);
            const float sig_val = sigmoid_f32(dp_mine * ws_mine);
            float       acc     = 0.0f;
#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const float sg = __shfl(sig_val, int(src_base + s), 32);
                const float hs = __shfl(hn_val, int(src_base + s), 32);
                acc            = fmaf(sg, hs, acc);
            }
            if (sub < nt) s_out[sub < kTokGroup ? sub : 0u][col_loc] = f2bf_rne(acc / 4.0f);
        }
    }
    q4_lds_barrier();

    // 4. Coalesced uint4 BF16 stores of x_out[t0 .. t0 + nt, d0 .. d0 + 31].
    if (x16 != 0u && d0 + 32u <= hidden) {
        if (tid < nt * 4u) {
            const uint32_t m  = tid >> 2;
            const uint32_t u4 = tid & 3u;
            *reinterpret_cast<uint4*>(x_out + uint64_t(t0 + m) * hidden + d0 + u4 * 8u) =
                *reinterpret_cast<const uint4*>(&s_out[m][u4 * 8u]);
        }
    } else if (tid < nt * 32u) {
        const uint32_t m   = tid >> 5;
        const uint32_t c32 = tid & 31u;
        if (d0 + c32 < hidden) x_out[uint64_t(t0 + m) * hidden + d0 + c32] = s_out[m][c32];
    }
}

__device__ __forceinline__ float hc_p25_inv_rms(const float (&s_rms)[4u][kWaves], uint32_t s, float eps) {
    float sum = s_rms[s][0];
#pragma unroll
    for (uint32_t w = 1u; w < kWaves; ++w) sum += s_rms[s][w];
    return 1.0f / sqrtf(sum / 2048.0f + eps);
}

// [P25-2] Fused 1x write + RMSNorm + down (+ strided W_inj) in ONE CU-scaled launch for T = 1..16.
// Grid (stall_pad(lowrank / 4), ceil(T / kTokGroup)), block 256. kTokGroup = 1 (T=1), 2 (T=2..4), 4 (T=5..16).
// Reads BF16 h + y once per token (20-24 KiB/tok vs 32 KiB FP32 hn), computes inv_rms[0..3] in registers (no s_inv barrier),
// streams hn directly into dot16_i8 / dot8, stages h_new (blocks 0..3), hnw (blocks 0..1) and inj_out (strided WGs).
// Paired with k_hc_up_mix_x_i8_cu_p25<kFull, true, kTokGroup> -> 0-bit-diff vs launch_hc_write_read, -80 launches / step!
template <bool kYBf16, uint32_t kTokGroup>
__global__ __launch_bounds__(kThreads, 2) void k_hc_write_norm_down_p25(
    const uint16_t* __restrict__ h, const void* __restrict__ y, const float* __restrict__ inj_in,
    const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ h_new, float* __restrict__ hnw,
    const int8_t* __restrict__ w_down_i8, const float* __restrict__ w_down_s, const uint16_t* __restrict__ w_inj,
    float* __restrict__ dws, float* __restrict__ inj_out, uint32_t num_tokens, uint32_t lowrank, float eps) {
    static_assert(kTokGroup == 1u || kTokGroup == 2u || kTokGroup == 4u, "k_hc_write_norm_down_p25: kTokGroup in {1, 2, 4}");
    constexpr uint32_t kR = 4u;
    __shared__ uint4   s_h[4u][256u];                    // 16,384 B: h'[4][2048] BF16 of current token
    __shared__ float   s_rms[4u][kWaves];                //    128 B
    __shared__ float   s_part[kTokGroup * kR * kWaves];  // <= 512 B
    __shared__ float   s_inj[kWaves];                    //     32 B

    const uint32_t nb = lowrank / kR;
    const uint32_t bx = blockIdx.x;
    const uint32_t t0 = blockIdx.y * kTokGroup;
    if (bx >= nb || t0 >= num_tokens) return;  // block-uniform (stall padding), before any barrier

    const uint32_t nt       = (num_tokens - t0) < kTokGroup ? (num_tokens - t0) : kTokGroup;
    const bool     spread   = nb >= 64u;
    const bool     inj_slot = spread ? ((bx & 3u) == 0u) : true;
    const uint32_t u        = spread ? (bx >> 2) : bx;
    const uint32_t ti       = u >> 2;
    const uint32_t ri       = u & 3u;
    const bool     has_inj  = inj_slot && (ti < nt);
    const uint32_t tid      = threadIdx.x;
    const uint32_t lane     = tid & 31u;
    const uint32_t wave     = tid >> 5;
    const uint32_t r0       = bx * kR;
    const bool     upper    = (tid >> 7) != 0u;
    const uint32_t idx8     = (tid & 127u) * 2u;

    uint4 wv[kR][2];
#pragma unroll
    for (uint32_t q = 0u; q < kR; ++q) {
#pragma unroll
        for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
            wv[q][k16] = *reinterpret_cast<const uint4*>(w_down_i8 + uint64_t(r0 + q) * 8192u + k16 * 4096u + tid * 16u);
        }
    }

#pragma unroll 1
    for (uint32_t t = 0u; t < nt; ++t) {
#pragma unroll
        for (uint32_t q = 0u; q < kR; ++q) {
#pragma unroll
            for (uint32_t k16 = 0u; k16 < 2u; ++k16) hc_p21_opaque(wv[q][k16]);
        }
        const uint32_t tg = t0 + t;
        const uint64_t tb = uint64_t(tg) * 8192u;

        // 1. Write: h' = bf16(h + inj_in[tg, s] * y[tg]) -> LDS (+ staged h_new by blocks 0..3).
        float4 y0, y1;
        if constexpr (kYBf16) {
            const uint4 yu =
                *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(y) + uint64_t(tg) * 2048u + tid * 8u);
            y0 = make_float4(bf_lo(yu.x), bf_hi(yu.x), bf_lo(yu.y), bf_hi(yu.y));
            y1 = make_float4(bf_lo(yu.z), bf_hi(yu.z), bf_lo(yu.w), bf_hi(yu.w));
        } else {
            const float* yp = static_cast<const float*>(y) + uint64_t(tg) * 2048u + tid * 8u;
            y0              = *reinterpret_cast<const float4*>(yp);
            y1              = *reinterpret_cast<const float4*>(yp + 4u);
        }
        const float4 g4   = *reinterpret_cast<const float4*>(inj_in + uint64_t(tg) * 4u);
        const float  g[4] = {g4.x, g4.y, g4.z, g4.w};
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint64_t o  = tb + (s * 256u + tid) * 8u;
            const uint4    hv = hc_write8(*reinterpret_cast<const uint4*>(h + o), g[s], y0, y1);
            s_h[s][tid]       = hv;
            if (bx == s) *reinterpret_cast<uint4*>(h_new + o) = hv;
        }
        q4_lds_barrier();

        // 2. Exact zero-centered RMSNorm inv_rms[0..3] (k_rmsnorm<256> order).
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            float           ss = 0.0f;
            const uint16_t* hs = reinterpret_cast<const uint16_t*>(&s_h[s][0]);
#pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                const float v = bf2f(hs[k * 256u + tid]);
                ss            = fmaf(v, v, ss);
            }
            ss = wave32_sum(ss);
            if (lane == 0u) s_rms[s][wave] = ss;
        }
        q4_lds_barrier();

        const float inv0 = hc_p25_inv_rms(s_rms, 0u, eps);
        const float inv1 = hc_p25_inv_rms(s_rms, 1u, eps);
        const float inv2 = hc_p25_inv_rms(s_rms, 2u, eps);
        const float inv3 = hc_p25_inv_rms(s_rms, 3u, eps);

        // 3. On-the-fly hn + W_down dot16_i8 (exact vec16 order); blocks 0..1 store hnw for up + mix.
        float acc[kR];
#pragma unroll
        for (uint32_t q = 0u; q < kR; ++q) acc[q] = 0.0f;
#pragma unroll
        for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
            const uint32_t c   = k16 * 4096u + tid * 16u;
            const uint32_t s   = k16 * 2u + (tid >> 7);
            const float    ir  = (k16 == 0u) ? (upper ? inv1 : inv0) : (upper ? inv3 : inv2);
            const uint4    nw0 = *reinterpret_cast<const uint4*>(norm_w + c);
            const uint4    nw1 = *reinterpret_cast<const uint4*>(norm_w + c + 8u);
            float4         x0, x1, x2, x3;
            hc_hn8(s_h[s][idx8], nw0, ir, x0, x1);
            hc_hn8(s_h[s][idx8 + 1u], nw1, ir, x2, x3);
            if (bx == k16) {
                float* const xp                   = hnw + tb + c;
                *reinterpret_cast<float4*>(xp)       = x0;
                *reinterpret_cast<float4*>(xp + 4u)  = x1;
                *reinterpret_cast<float4*>(xp + 8u)  = x2;
                *reinterpret_cast<float4*>(xp + 12u) = x3;
            }
#pragma unroll
            for (uint32_t q = 0u; q < kR; ++q) acc[q] = dot16_i8(wv[q][k16], x0, x1, x2, x3, acc[q]);
            q4_w10_fence();
        }
#pragma unroll
        for (uint32_t q = 0u; q < kR; ++q) {
            const float a = wave32_sum(acc[q]);
            if (lane == 0u) s_part[(t * kR + q) * kWaves + wave] = a;
        }

        // 4. Strided W_inj dot8 on the single token t == ti (reuses s_h & inv0..3 already in LDS/registers).
        if (has_inj && t == ti) {
            q4_w10_fence();
            float acc_inj = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t c   = (j * 256u + tid) * 8u;
                const float    ij  = (j == 0u) ? inv0 : ((j == 1u) ? inv1 : ((j == 2u) ? inv2 : inv3));
                const uint4    nwj = *reinterpret_cast<const uint4*>(norm_w + c);
                const uint4    wqj = *reinterpret_cast<const uint4*>(w_inj + uint64_t(ri) * 8192u + c);
                float4         x0, x1;
                hc_hn8(s_h[j][tid], nwj, ij, x0, x1);
                acc_inj = dot8(wqj, x0, x1, acc_inj);
            }
            const float ai = wave32_sum(acc_inj);
            if (lane == 0u) s_inj[wave] = ai;
        }
        // Publishes s_part / s_inj and fences this token's s_h / s_rms reads before the next token writes s_h.
        q4_lds_barrier();
    }

    if (tid < kTokGroup * kR) {
        const uint32_t q  = tid / kTokGroup;
        const uint32_t tt = tid % kTokGroup;
        if (tt < nt) {
            const float* sp  = &s_part[(tt * kR + q) * kWaves];
            float        sum = sp[0];
#pragma unroll
            for (uint32_t w = 1u; w < kWaves; ++w) sum += sp[w];
            const uint32_t r = r0 + q;
            dws[uint64_t(t0 + tt) * lowrank + r] = silu_f32((sum * w_down_s[r]) / 4.0f);
        }
    } else if (tid == kTokGroup * kR && has_inj) {
        float sum = s_inj[0];
#pragma unroll
        for (uint32_t w = 1u; w < kWaves; ++w) sum += s_inj[w];
        inj_out[uint64_t(t0 + ti) * 4u + ri] = 2.0f * sigmoid_f32(sum / 4.0f);
    }
}

// =====================================================================================================================
// [P16-W15] MAGNETO_Q4_HC_DEC_W15 (default 1): single-sweep decode / verify mHC down and BF16-pre-unpacked up + mix, T = 2..16.
// =====================================================================================================================
constexpr uint32_t kW15Tokens = 16u;  // tokens per k_hc_down_x_i8_wide16_w15 workgroup (gy = 1 for every T <= 16)
static_assert(kW15Tokens == kXTokens, "W15 down covers a whole Class X token group in one sweep");

// [P16-W15] k_hc_down_x_i8_wide16_w15: k_hc_down_x_i8_wide_vec16_w12 with the 8-token cap lifted to 16. Grid (lowrank / 4'
// [stall-padded], 1), block 256: workgroup b owns W_down rows 4b..4b+3 (64 WGs at lowrank = 256 = ONE residency wave on 64 CUs)
// and, when inj != nullptr && b < hc, ALSO W_inj row b (LDS slot q = 4, still ONE LDS-only barrier). At T = 9..16 this replaces
// k_hc_down_x_i8_wide_vec16<4u> / grid (65, 2): W_down is read ONCE (not twice) and the 2-WG W_inj tail wave of the 130-WG grid is
// gone. The W_down rows stay PACKED INT8 in registers (wv[4][2] = 32 VGPRs) and every use goes through dot16_i8 verbatim:
// pre-unpacking them into BF16 pairs would double that to 64 VGPRs (+ 16 xa + 8 acc + addressing) on a kernel that is bound by the
// hn L2 stream (64 WGs x T x 32 KiB), for a VALU saving that is not on the critical path -- not worth any spill risk (PRIV = 0).
// Per (row, token): dot16_i8 over k16 = 0, 1 (W_down) / dot8 over j = 0..3 at (j * 256 + tid) * 8 (W_inj) from 0.0f, wave32_sum,
// wave-ascending LDS merge, identical epilogues => 0-bit-diff vs k_hc_down_x_i8_wide_vec16<kR> / _w12 / k_hc_down_x_i8_opt_vec16
// (rows_exact vs R = 1: the per-(row, token) chain never depends on T or on the token's position).
// LDS: s_part[16 tokens][5 slots][8 waves] F32 = 2,560 B (the W_inj slot needs the 5th row slot; 4 slots = 2 KiB would only
// cover W_down). Host contract: hc == 4 (K = 8192), 1 <= T <= 16, lowrank % 4 == 0, lowrank / 4 >= hc when inj != nullptr,
// 16 B aligned hn / w_down_i8 / w_inj.
// [P17-W1] The body is shared with the single-launch 64-WG fused kernel (k_hc_du_64wg_p17): `bx` is the logical workgroup index and
// `s_part` the caller's 2,560 B LDS slab; kNt = __builtin_nontemporal_load on the HC weights (same values, streaming hint). The
// per-(row, token) instruction / reduction order is unchanged => 0-bit-diff vs the pre-P17 kernel.
template <bool kNt>
__device__ __forceinline__ uint4 hc_ld_w16(const void* p) {
    if constexpr (kNt) {
        typedef unsigned int hc_v4u __attribute__((ext_vector_type(4)));
        const hc_v4u v = __builtin_nontemporal_load(reinterpret_cast<const hc_v4u*>(p));
        return make_uint4(v.x, v.y, v.z, v.w);
    } else {
        return *reinterpret_cast<const uint4*>(p);
    }
}

template <bool kNt>
__device__ __forceinline__ void hc_down_w15_body(
    const float* __restrict__ hn, const int8_t* __restrict__ w_down_i8, const float* __restrict__ w_down_s,
    const uint16_t* __restrict__ w_inj, float* __restrict__ dws, float* __restrict__ inj, uint32_t num_tokens,
    uint32_t hc, uint32_t lowrank, uint32_t bx, float* __restrict__ s_part) {
    constexpr uint32_t kR  = 4u;       // W_down rows per workgroup
    constexpr uint32_t kS  = kR + 1u;  // LDS slots: q = 0..3 W_down, q = 4 W_inj
    constexpr uint32_t kTB = 2u;       // token batch
    const uint32_t     r0 = bx * kR;
    if (r0 >= lowrank) return;  // block-uniform, before the barrier (stall padding)
    const uint32_t nt     = num_tokens < kW15Tokens ? num_tokens : kW15Tokens;  // 1..16
    const bool     do_inj = (inj != nullptr) && (bx < hc);                      // block-uniform
    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t wave   = tid >> 5;

    {
        uint4 wv[kR][2];
#pragma unroll
        for (uint32_t q = 0u; q < kR; ++q) {
#pragma unroll
            for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
                wv[q][k16] = hc_ld_w16<kNt>(w_down_i8 + uint64_t(r0 + q) * 8192u + k16 * 4096u + tid * 16u);
            }
        }
#pragma unroll 1
        for (uint32_t tb = 0u; tb < nt; tb += kTB) {
            const uint32_t nm = (nt - tb) < kTB ? (nt - tb) : kTB;  // 1..2, block-uniform
            const float*   xb = hn + uint64_t(tb) * 8192u + tid * 16u;
            const uint64_t x1 = (nm > 1u) ? 8192u : 0u;  // token 1 of the batch (clamped to token 0)
            float          acc[kR][kTB];
#pragma unroll
            for (uint32_t q = 0u; q < kR; ++q) {
#pragma unroll
                for (uint32_t m = 0u; m < kTB; ++m) acc[q][m] = 0.0f;
            }
#pragma unroll
            for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
#pragma unroll
                for (uint32_t m = 0u; m < kTB; ++m) {
                    const float* xm = xb + (m == 0u ? uint64_t(0u) : x1) + k16 * 4096u;
                    float4       xa[4];
#pragma unroll
                    for (uint32_t c = 0u; c < 4u; ++c) xa[c] = *reinterpret_cast<const float4*>(xm + c * 4u);
#pragma unroll
                    for (uint32_t q = 0u; q < kR; ++q) {
                        acc[q][m] = dot16_i8(wv[q][k16], xa[0], xa[1], xa[2], xa[3], acc[q][m]);
                    }
                    q4_w10_fence();
                }
            }
#pragma unroll
            for (uint32_t m = 0u; m < kTB; ++m) {
#pragma unroll
                for (uint32_t q = 0u; q < kR; ++q) {
                    const float a = wave32_sum(acc[q][m]);
                    if (lane == 0u && m < nm) s_part[((tb + m) * kS + q) * kWaves + wave] = a;
                }
            }
        }
    }
    if (do_inj) {
        const uint32_t ri = bx;  // W_inj row (inj column)
        uint4          wq[4];
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            wq[j] = hc_ld_w16<kNt>(w_inj + uint64_t(ri) * 8192u + (j * 256u + tid) * 8u);
        }
#pragma unroll 1
        for (uint32_t tb = 0u; tb < nt; tb += kTB) {
            const uint32_t nm = (nt - tb) < kTB ? (nt - tb) : kTB;
            const float*   xb = hn + uint64_t(tb) * 8192u;
            const uint64_t x1 = (nm > 1u) ? 8192u : 0u;
            float          acc0 = 0.0f;
            float          acc1 = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t c  = (j * 256u + tid) * 8u;
                const float4   a0 = *reinterpret_cast<const float4*>(xb + c);
                const float4   a1 = *reinterpret_cast<const float4*>(xb + c + 4u);
                const float4   b0 = *reinterpret_cast<const float4*>(xb + x1 + c);
                const float4   b1 = *reinterpret_cast<const float4*>(xb + x1 + c + 4u);
                acc0              = dot8(wq[j], a0, a1, acc0);
                acc1              = dot8(wq[j], b0, b1, acc1);
            }
            const float s0 = wave32_sum(acc0);
            const float s1 = wave32_sum(acc1);
            if (lane == 0u) {
                s_part[(tb * kS + kR) * kWaves + wave] = s0;
                if (nm > 1u) s_part[((tb + 1u) * kS + kR) * kWaves + wave] = s1;
            }
        }
    }
    q4_lds_barrier();
    if (tid < kW15Tokens * kS) {  // 80 epilogue threads: q = tid / 16, tt = tid % 16
        const uint32_t q  = tid / kW15Tokens;
        const uint32_t tt = tid % kW15Tokens;
        if (tt < nt && (q < kR || do_inj)) {
            const float* sp  = &s_part[(tt * kS + q) * kWaves];
            float        sum = sp[0];
#pragma unroll
            for (uint32_t w = 1u; w < kWaves; ++w) sum += sp[w];
            if (q < kR) {
                const uint32_t r = r0 + q;
                dws[uint64_t(tt) * lowrank + r] = silu_f32((sum * w_down_s[r]) / float(hc));
            } else {
                inj[uint64_t(tt) * hc + bx] = 2.0f * sigmoid_f32(sum / float(hc));
            }
        }
    }
}

__global__ __launch_bounds__(kThreads) void k_hc_down_x_i8_wide16_w15(
    const float* __restrict__ hn, const int8_t* __restrict__ w_down_i8, const float* __restrict__ w_down_s,
    const uint16_t* __restrict__ w_inj, float* __restrict__ dws, float* __restrict__ inj, uint32_t num_tokens,
    uint32_t hc, uint32_t lowrank) {
    __shared__ float s_part[kW15Tokens * 5u * kWaves];  // [token][slot][wave], 2,560 B
    hc_down_w15_body<false>(hn, w_down_i8, w_down_s, w_inj, dws, inj, num_tokens, hc, lowrank, blockIdx.x, s_part);
}

// [P16-W15] 16 INT8 weights pre-unpacked into 8 exact BF16 pairs (pK = elements 2K (low half) and 2K + 1 (high half)). Every
// int8 in [-128, 127] has <= 8 significant bits, so float(int8) is exactly representable in BF16: its F32 bit pattern has 16 zero
// low bits, and `__uint_as_float(p << 16)` / `__uint_as_float(p & 0xFFFF0000)` rebuild EXACTLY the F32 operand
// `static_cast<float>(static_cast<int8_t>(..))` that dot8_i8 feeds into its fmaf (incl. +0.0f for 0). Named members only (no
// register array -> no private segment).
struct HcBf16x16 {
    uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
};

// Bytes sh / 8 and sh / 8 + 1 of `u` (sh = 0 | 16) -> one BF16 pair, low half = the lower byte. Same sign-extension expression as
// dot8_i8 (arithmetic shift of the int32 view, truncation to int8).
__device__ __forceinline__ uint32_t hc_i8pair_to_bf16x2(uint32_t u, uint32_t sh) {
    const int32_t w  = static_cast<int32_t>(u);
    const float   lo = static_cast<float>(static_cast<int8_t>(w >> sh));
    const float   hi = static_cast<float>(static_cast<int8_t>(w >> (sh + 8u)));
    return (__float_as_uint(hi) & 0xFFFF0000u) | (__float_as_uint(lo) >> 16);
}

__device__ __forceinline__ HcBf16x16 hc_unpack_i8x16_bf16(uint4 w) {
    HcBf16x16 r;
    r.p0 = hc_i8pair_to_bf16x2(w.x, 0u);
    r.p1 = hc_i8pair_to_bf16x2(w.x, 16u);
    r.p2 = hc_i8pair_to_bf16x2(w.y, 0u);
    r.p3 = hc_i8pair_to_bf16x2(w.y, 16u);
    r.p4 = hc_i8pair_to_bf16x2(w.z, 0u);
    r.p5 = hc_i8pair_to_bf16x2(w.z, 16u);
    r.p6 = hc_i8pair_to_bf16x2(w.w, 0u);
    r.p7 = hc_i8pair_to_bf16x2(w.w, 16u);
    return r;
}

__device__ __forceinline__ float hc_bf2_lo(uint32_t p) { return __uint_as_float(p << 16); }
__device__ __forceinline__ float hc_bf2_hi(uint32_t p) { return __uint_as_float(p & 0xFFFF0000u); }

// == dot8_i8(make_uint2(wa, wb), x0, x1, a) when (q0, q1, q2, q3) = the BF16 pairs of (wa bytes 0-1, wa 2-3, wb 0-1, wb 2-3):
// the same 8 fmaf in the same ascending order on bit-identical operands.
__device__ __forceinline__ float hc_dot8_bf2(uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3, float4 x0, float4 x1,
                                             float a) {
    a = fmaf(hc_bf2_lo(q0), x0.x, a);
    a = fmaf(hc_bf2_hi(q0), x0.y, a);
    a = fmaf(hc_bf2_lo(q1), x0.z, a);
    a = fmaf(hc_bf2_hi(q1), x0.w, a);
    a = fmaf(hc_bf2_lo(q2), x1.x, a);
    a = fmaf(hc_bf2_hi(q2), x1.y, a);
    a = fmaf(hc_bf2_lo(q3), x1.z, a);
    a = fmaf(hc_bf2_hi(q3), x1.w, a);
    return a;
}

// == hc_up_dot16(w, x0..x3) for u = hc_unpack_i8x16_bf16(w): two chains from 0.0f (low 8 / high 8), then one add.
__device__ __forceinline__ float hc_up_dot16_bf2(const HcBf16x16& u, float4 x0, float4 x1, float4 x2, float4 x3) {
    return hc_dot8_bf2(u.p0, u.p1, u.p2, u.p3, x0, x1, 0.0f) + hc_dot8_bf2(u.p4, u.p5, u.p6, u.p7, x2, x3, 0.0f);
}

// [P16-W15] k_hc_up_mix_x_i8_rd16_w15<kFull>: k_hc_up_mix_x_i8_rd16_vec16_w10<kFull> (same half-wave grid: ceil(H / 8)'
// [stall-padded] x 128 threads, 4 waves x 2 hidden columns, one 16-lane half-wave per column; same 4-token batches; same streamed
// 2-token dws windows and fences; no LDS / barrier) with the lane's 64 INT8 W_up weights (w0..w3) unpacked ONCE, before the token
// loop, into 32 BF16-pair VGPRs (u0..u3). The W10 loop re-ran the int8 -> F32 conversion of all 64 weights in every batch (and per
// token slot: 16 hc_up_dot16 per batch); here each use is one shift / and. hc_up_dot16_bf2 is hc_up_dot16 on bit-identical
// operands, and reduce_scatter16, sigmoid_f32, the shuffles, fmaf and f2bf_rne are unchanged => 0-bit-diff vs rd16_vec16_w10 /
// rd16_vec16_w12 / rd4 and, at T == 1, vs k_hc_up_mix_x_i8_t1_vec16<4> (rows_exact). Inactive lanes (c >= lowrank, !kFull) keep
// zero weights AND the W10 ok0..ok3 predication, so their partials are the same +0.0f.
// Host contract: as k_hc_up_mix_x_i8_rd16_vec16_w10<kFull> (hc == 4, lowrank <= 256, lowrank % 16 == 0, T <= 16, 16 B aligned
// w_up_i8 / dws; kFull additionally requires lowrank == 256).
// [P17-W1] Body shared with k_hc_du_64wg_p17: `bx` = logical 128-thread block index, `tid` = thread index inside that block
// (0..127); kNt = nontemporal W_up loads. Every FP32 operation is unchanged => 0-bit-diff vs the pre-P17 kernel.
template <bool kFull, bool kNt>
__device__ __forceinline__ void hc_up_w15_body(
    const float* __restrict__ hn, const float* __restrict__ dws, const int8_t* __restrict__ w_up_i8,
    const float* __restrict__ w_up_s, uint16_t* __restrict__ x_out, uint32_t num_tokens, uint32_t hidden,
    uint32_t lowrank, uint32_t bx, uint32_t tid) {
    const uint32_t lane = tid & 31u;
    const uint32_t wid  = tid >> 5;
    const uint32_t sub  = lane & 15u;
    const uint32_t half = lane >> 4;
    const uint32_t d    = (bx * kUpWaves + wid) * 2u + half;
    // Half-wave uniform exit: no LDS / barrier in this kernel, and every shuffle below stays inside the half-wave.
    if (d >= hidden) return;

    const uint32_t c        = sub * 16u;
    const bool     active   = kFull ? true : (c < lowrank);
    const int8_t*  w_base   = w_up_i8 + uint64_t(d) * lowrank + c;
    const uint64_t s_stride = uint64_t(hidden) * lowrank;
    uint4          w0       = make_uint4(0u, 0u, 0u, 0u);
    uint4          w1 = w0, w2 = w0, w3 = w0;
    if (active) {
        w0 = hc_ld_w16<kNt>(w_base);
        w1 = hc_ld_w16<kNt>(w_base + s_stride);
        w2 = hc_ld_w16<kNt>(w_base + 2ull * s_stride);
        w3 = hc_ld_w16<kNt>(w_base + 3ull * s_stride);
    }
    const uint32_t m_owner = sub >> 2;
    const uint32_t s_owner = sub & 3u;
    const float    ws_mine = w_up_s[uint64_t(s_owner) * hidden + d];
    const uint64_t ls      = lowrank;
    // ONE unpack per lane (32 VGPRs); the packed w0..w3 are dead after this point.
    const HcBf16x16 u0 = hc_unpack_i8x16_bf16(w0);
    const HcBf16x16 u1 = hc_unpack_i8x16_bf16(w1);
    const HcBf16x16 u2 = hc_unpack_i8x16_bf16(w2);
    const HcBf16x16 u3 = hc_unpack_i8x16_bf16(w3);
#pragma unroll 1
    for (uint32_t tb = 0u; tb < num_tokens; tb += kHcOptUpTokens) {
        const uint32_t nm = (num_tokens - tb) < kHcOptUpTokens ? (num_tokens - tb) : kHcOptUpTokens;  // 1..4
        const float    hn_val = (m_owner < nm) ? hn[(uint64_t(tb + m_owner) * 4u + s_owner) * hidden + d] : 0.0f;
        const bool     ok0    = active;  // token slot m of the batch is live on this lane
        const bool     ok1    = active && nm > 1u;
        const bool     ok2    = active && nm > 2u;
        const bool     ok3    = active && nm > 3u;
        const float*   xp     = dws + uint64_t(tb) * ls + c;

        float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
        float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
        float d20 = 0.0f, d21 = 0.0f, d22 = 0.0f, d23 = 0.0f;
        float d30 = 0.0f, d31 = 0.0f, d32 = 0.0f, d33 = 0.0f;
        // two dws rows in flight (xa: tokens 0, 2; xb: tokens 1, 3)
        HcX16 xa = hc_x16_zero();
        HcX16 xb = hc_x16_zero();
        if (ok0) xa = hc_x16_load(xp);
        if (ok1) xb = hc_x16_load(xp + ls);
        if (ok0) {
            d00 = hc_up_dot16_bf2(u0, xa.k0, xa.k1, xa.k2, xa.k3);
            d01 = hc_up_dot16_bf2(u1, xa.k0, xa.k1, xa.k2, xa.k3);
            d02 = hc_up_dot16_bf2(u2, xa.k0, xa.k1, xa.k2, xa.k3);
            d03 = hc_up_dot16_bf2(u3, xa.k0, xa.k1, xa.k2, xa.k3);
        }
        q4_w10_fence();  // token 2's load reuses xa's registers: keep it below token 0's dots
        if (ok2) xa = hc_x16_load(xp + 2ull * ls);
        if (ok1) {
            d10 = hc_up_dot16_bf2(u0, xb.k0, xb.k1, xb.k2, xb.k3);
            d11 = hc_up_dot16_bf2(u1, xb.k0, xb.k1, xb.k2, xb.k3);
            d12 = hc_up_dot16_bf2(u2, xb.k0, xb.k1, xb.k2, xb.k3);
            d13 = hc_up_dot16_bf2(u3, xb.k0, xb.k1, xb.k2, xb.k3);
        }
        q4_w10_fence();
        if (ok3) xb = hc_x16_load(xp + 3ull * ls);
        if (ok2) {
            d20 = hc_up_dot16_bf2(u0, xa.k0, xa.k1, xa.k2, xa.k3);
            d21 = hc_up_dot16_bf2(u1, xa.k0, xa.k1, xa.k2, xa.k3);
            d22 = hc_up_dot16_bf2(u2, xa.k0, xa.k1, xa.k2, xa.k3);
            d23 = hc_up_dot16_bf2(u3, xa.k0, xa.k1, xa.k2, xa.k3);
        }
        if (ok3) {
            d30 = hc_up_dot16_bf2(u0, xb.k0, xb.k1, xb.k2, xb.k3);
            d31 = hc_up_dot16_bf2(u1, xb.k0, xb.k1, xb.k2, xb.k3);
            d32 = hc_up_dot16_bf2(u2, xb.k0, xb.k1, xb.k2, xb.k3);
            d33 = hc_up_dot16_bf2(u3, xb.k0, xb.k1, xb.k2, xb.k3);
        }
        const float dp_mine = reduce_scatter16(d00, d01, d02, d03, d10, d11, d12, d13, d20, d21, d22, d23, d30, d31, d32,
                                               d33, sub);
        const float    sig_val  = sigmoid_f32(dp_mine * ws_mine);
        const uint32_t src_base = (lane & 16u) + (sub & 3u) * 4u;
        float          acc      = 0.0f;
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const float sg = __shfl(sig_val, int(src_base + s), 32);
            const float hs = __shfl(hn_val, int(src_base + s), 32);
            acc            = fmaf(sg, hs, acc);
        }
        if (sub < nm) x_out[uint64_t(tb + sub) * hidden + d] = f2bf_rne(acc / 4.0f);
    }
}

template <bool kFull>
__global__ __launch_bounds__(kUpThreads) void k_hc_up_mix_x_i8_rd16_w15(
    const float* __restrict__ hn, const float* __restrict__ dws, const int8_t* __restrict__ w_up_i8,
    const float* __restrict__ w_up_s, uint16_t* __restrict__ x_out, uint32_t num_tokens, uint32_t hidden,
    uint32_t lowrank) {
    hc_up_w15_body<kFull, false>(hn, dws, w_up_i8, w_up_s, x_out, num_tokens, hidden, lowrank, blockIdx.x, threadIdx.x);
}

// One launch replaces  k_hc_write_vec8  +  { T == 1: k_hc_norm_down_x_i8_t1_vec16 | T >= 2: k_rmsnorm (h -> hn F32) +
// k_hc_down_x_i8_vec16[_mt] }  for S == 4, H == 2048, K == 8192, INT8 w_down, even lowrank, T <= 16 (one token group).
// Grid = row pairs (rows = lowrank + 4: W_down rows, then W_inj rows), as k_hc_norm_down_x_i8_t1_vec16; every block
// loops over the tokens and, per token:
//   1. write : h' = bf16(h + inj_in[s] * y) for the whole [4][2048] residual -> 16 KiB LDS (hc_write8). The live `h`
//              and `inj_in` are READ-ONLY here (see HcCommit: every block needs all of them, so nobody may store in
//              place); block 0 stages h' in `h_new`, the up + mix launch that follows commits it.
//   2. norm  : inv_rms[0..3] of h' -- k_rmsnorm / fused T == 1 order (thread tid sums elements k * 256 + tid via fmaf,
//              wave32 butterfly, ascending-wave merge).
//   3. down  : hn = hc_hn8(h', norm_w) against the block's two register-resident weight rows in the vec16 order
//              (W_down: uint4 INT8 chunks c = k16 * 4096 + tid * 16, dot16_i8; W_inj: BF16 chunks (j * 256 + tid) * 8,
//              dot8), wave32 butterfly -> s_part; block 0 also stores hn [T, 8192] F32 for the up + mix kernel.
//   After the token loop: ascending-wave merge, `dws` = silu((sum * w_down_s) / 4), new gains -> `inj_out` (staging;
//   NOT `inj_in`, which other blocks are still reading).
// Every per-element / per-row expression and reduction order is the unfused one => h', hn, dws, inj and therefore
// x_out are 0-bit-diff vs launch_hc_write + launch_hc_read, for any T (a token never sees another token's data).
// Token-invariant operands (2 weight rows + the thread's norm_w chunks) stay in registers across tokens; LDS 17.6 KiB,
// 4 LDS-only barriers per token (the last one keeps token t + 1's LDS write behind token t's reads). PRIV = 0: all
// private arrays are indexed by unrolled constants.
template <bool kYBf16>
__global__ __launch_bounds__(kThreads) void k_hc_write_norm_down_x_i8(
    const uint16_t* __restrict__ h, const void* __restrict__ y, const float* __restrict__ inj_in,
    const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ h_new, float* __restrict__ hnw,
    const int8_t* __restrict__ w_down_i8, const float* __restrict__ w_down_s, const uint16_t* __restrict__ w_inj,
    float* __restrict__ dws, float* __restrict__ inj_out, uint32_t num_tokens, uint32_t lowrank, uint32_t rows,
    float eps) {
    __shared__ uint4 s_h[4u][256u];                             // 16,384 B: h'[4][2048] BF16 of the current token
    __shared__ float s_rms[4u][kWaves];                         //    128 B
    __shared__ float s_inv[4u];                                 //     16 B
    __shared__ float s_part[kXTokens * kXDownRows * kWaves];    //  1,024 B

    const uint32_t row0 = blockIdx.x * kXDownRows;
    if (row0 >= rows) return;  // block-uniform (stall-avoidance padding), before any barrier

    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t wave   = tid >> 5;
    const uint32_t r1     = row0 + 1u;
    const bool     has_r1 = r1 < rows;
    const bool     is_i8  = row0 < lowrank;  // lowrank is even: a row pair never mixes W_down and W_inj
    const bool     writer = blockIdx.x == 0u;
    const uint32_t nt     = num_tokens < kXTokens ? num_tokens : kXTokens;
    const uint4    z4     = make_uint4(0u, 0u, 0u, 0u);

    // Token-invariant operands. INT8 rows: wr*[k16] (k16 = 0, 1), nwr[2 k16 + {0, 1}] = norm_w chunk c, c + 8.
    // W_inj rows: wr*[j], nwr[j] (j = 0..3 == stream).
    uint4 wr0[4] = {z4, z4, z4, z4};
    uint4 wr1[4] = {z4, z4, z4, z4};
    uint4 nwr[4] = {z4, z4, z4, z4};
    if (is_i8) {
        const int8_t* wi0 = w_down_i8 + uint64_t(row0) * 8192u + tid * 16u;
        const int8_t* wi1 = w_down_i8 + uint64_t(r1) * 8192u + tid * 16u;
#pragma unroll
        for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
            const uint32_t c = k16 * 4096u + tid * 16u;
            wr0[k16]         = *reinterpret_cast<const uint4*>(wi0 + k16 * 4096u);
            if (has_r1) wr1[k16] = *reinterpret_cast<const uint4*>(wi1 + k16 * 4096u);
            nwr[k16 * 2u]      = *reinterpret_cast<const uint4*>(norm_w + c);
            nwr[k16 * 2u + 1u] = *reinterpret_cast<const uint4*>(norm_w + c + 8u);
        }
    } else {
        const uint16_t* wb0 = w_inj + uint64_t(row0 - lowrank) * 8192u + tid * 8u;
        const uint16_t* wb1 = w_inj + uint64_t(r1 - lowrank) * 8192u + tid * 8u;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            wr0[j] = *reinterpret_cast<const uint4*>(wb0 + j * 2048u);
            if (has_r1) wr1[j] = *reinterpret_cast<const uint4*>(wb1 + j * 2048u);
            nwr[j] = *reinterpret_cast<const uint4*>(norm_w + (j * 256u + tid) * 8u);
        }
    }

    for (uint32_t t = 0u; t < nt; ++t) {
        const uint64_t tb = uint64_t(t) * 8192u;

        // ---- 1. write: h' = bf16(h + inj_in[s] * y) -> LDS (+ staging by block 0) ----
        float4 y0, y1;
        if constexpr (kYBf16) {
            const uint4 yu = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(y) + uint64_t(t) * 2048u +
                                                             tid * 8u);
            y0 = make_float4(bf_lo(yu.x), bf_hi(yu.x), bf_lo(yu.y), bf_hi(yu.y));
            y1 = make_float4(bf_lo(yu.z), bf_hi(yu.z), bf_lo(yu.w), bf_hi(yu.w));
        } else {
            const float* yp = static_cast<const float*>(y) + uint64_t(t) * 2048u + tid * 8u;
            y0 = *reinterpret_cast<const float4*>(yp);
            y1 = *reinterpret_cast<const float4*>(yp + 4u);
        }
        const float4 g4   = *reinterpret_cast<const float4*>(inj_in + uint64_t(t) * 4u);
        const float  g[4] = {g4.x, g4.y, g4.z, g4.w};
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint64_t o  = tb + (s * 256u + tid) * 8u;
            const uint4    hv = hc_write8(*reinterpret_cast<const uint4*>(h + o), g[s], y0, y1);
            s_h[s][tid] = hv;
            if (writer) *reinterpret_cast<uint4*>(h_new + o) = hv;
        }
        q4_lds_barrier();

        // ---- 2. exact zero-centered RMSNorm inv_rms[0..3] of h' ----
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            float           ss = 0.0f;
            const uint16_t* hs = reinterpret_cast<const uint16_t*>(&s_h[s][0]);
#pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                const float v = bf2f(hs[k * 256u + tid]);
                ss            = fmaf(v, v, ss);
            }
            ss = wave32_sum(ss);
            if (lane == 0u) s_rms[s][wave] = ss;
        }
        q4_lds_barrier();
        if (tid < 4u) {
            float sum = s_rms[tid][0];
#pragma unroll
            for (uint32_t w = 1u; w < kWaves; ++w) sum += s_rms[tid][w];
            s_inv[tid] = 1.0f / sqrtf(sum / 2048.0f + eps);
        }
        q4_lds_barrier();

        // ---- 3. hn + down (vec16 order) ----
        float a0 = 0.0f;
        float a1 = 0.0f;
        if (is_i8) {
#pragma unroll
            for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
                const uint32_t c     = k16 * 4096u + tid * 16u;
                const uint32_t s     = k16 * 2u + (tid >> 7);
                const uint32_t idx8  = (tid & 127u) * 2u;
                const float    inv_r = s_inv[s];
                float4         x0, x1, x2, x3;
                hc_hn8(s_h[s][idx8], nwr[k16 * 2u], inv_r, x0, x1);
                hc_hn8(s_h[s][idx8 + 1u], nwr[k16 * 2u + 1u], inv_r, x2, x3);
                if (writer) {
                    *reinterpret_cast<float4*>(hnw + tb + c)       = x0;
                    *reinterpret_cast<float4*>(hnw + tb + c + 4u)  = x1;
                    *reinterpret_cast<float4*>(hnw + tb + c + 8u)  = x2;
                    *reinterpret_cast<float4*>(hnw + tb + c + 12u) = x3;
                }
                a0 = dot16_i8(wr0[k16], x0, x1, x2, x3, a0);
                if (has_r1) a1 = dot16_i8(wr1[k16], x0, x1, x2, x3, a1);
            }
        } else {
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                float4 x0, x1;
                hc_hn8(s_h[j][tid], nwr[j], s_inv[j], x0, x1);
                a0 = dot8(wr0[j], x0, x1, a0);
                if (has_r1) a1 = dot8(wr1[j], x0, x1, a1);
            }
        }
        a0 = wave32_sum(a0);
        a1 = wave32_sum(a1);
        if (lane == 0u) {
            s_part[(t * kXDownRows + 0u) * kWaves + wave] = a0;
            s_part[(t * kXDownRows + 1u) * kWaves + wave] = a1;
        }
        // Publishes s_part and fences this token's s_h / s_inv reads from the next token's writes.
        q4_lds_barrier();
    }

    if (tid < kXTokens * kXDownRows) {
        const uint32_t q  = tid / kXTokens;
        const uint32_t tt = tid % kXTokens;
        if (tt < nt && (q == 0u || has_r1)) {
            const float* sp  = &s_part[(tt * kXDownRows + q) * kWaves];
            float        sum = sp[0];
#pragma unroll
            for (uint32_t w = 1u; w < kWaves; ++w) sum += sp[w];
            const uint32_t r = row0 + q;
            if (r < lowrank) {
                dws[uint64_t(tt) * lowrank + r] = silu_f32((sum * w_down_s[r]) / 4.0f);
            } else {
                inj_out[uint64_t(tt) * 4u + (r - lowrank)] = 2.0f * sigmoid_f32(sum / 4.0f);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// [12-7] Fused hc_write + RMSNorm, computed ONCE (Class X, T = 1..16, S == 4, H == 2048)
// ---------------------------------------------------------------------------------------------------------
// The [12-3] kernel above made each of its 130 row-pair blocks re-derive write + norm + hn over T x 8192 (measured
// 41 us / call at T = 8, a loss vs the unfused sequence). This kernel does that work exactly once: grid (4, T), one
// block per (stream s, token t), thread tid owns the 8 contiguous elements [8 tid, 8 tid + 8) of that stream:
//   1. write : h' = bf16(h + inj[t, s] * y[t])  (hc_write8 == k_hc_write_vec8, verbatim), stored IN PLACE and to LDS.
//              In place is race-free: block (s, t) is the only reader / writer of h[t, s, :] and the only reader of
//              inj[t, s]; the new gains are written by the down launch that follows on the stream.
//   2. norm  : inv_rms of h'[t, s, :] in the k_rmsnorm<256> order (thread tid sums elements k * 256 + tid, k = 0..7,
//              via fmaf from LDS; wave32 butterfly; waves summed ascending by every thread; 1 / sqrtf(ss / 2048 + eps)).
//   3. hn    : (h' * inv_rms) * (1 + norm_w[s]) -> hnw F32 [T, 8192]  (hc_hn8 == k_rmsnorm, verbatim).
// => h' and hn are 0-bit-diff vs k_hc_write_vec8 + k_rmsnorm (T >= 2) and vs k_hc_write_vec8 + the norm phase of
// k_hc_norm_down_x_i8_t1_vec16 (T == 1). The UNFUSED vec16 down (k_hc_down_x_i8_vec16[_mt]) and up + mix kernels then
// run unchanged on hnw (no staging, no commit). Cost: the block is k_rmsnorm-shaped (same grid, 4 KiB LDS, 2 LDS-only
// barriers) with 16 B loads / stores instead of 2 B / 4 B scalars, so the whole k_hc_write_vec8 launch disappears at
// T >= 2 (3 launches instead of 4), and at T == 1 the 130-block down kernel drops its 16 KiB LDS staging, the norm
// phase, the hn recompute and 3 of its 4 barriers (3 launches, as unfused). PRIV = 0: no private arrays.
// [P15-W2b] kEarlyNw (MAGNETO_Q4_HC_MT_OPT = 1): the read-only norm_w uint4 is loaded with y / inj / h at the top instead
// of after the 2nd barrier, taking one global-load latency off the serial chain (the T == 1 grid is only 4 blocks, so
// the kernel is pure latency). Same value, same expressions: 0-bit-diff.
template <bool kYBf16, bool kEarlyNw>
__global__ __launch_bounds__(kThreads) void k_hc_write_norm_x(
    uint16_t* __restrict__ h, const void* __restrict__ y, const float* __restrict__ inj,
    const uint16_t* __restrict__ norm_w, float* __restrict__ hnw, uint32_t num_tokens, float eps, uint32_t* done) {
    __shared__ uint4 s_h[256u];      // 4,096 B: h'[2048] BF16 of this (token, stream)
    __shared__ float s_rms[kWaves];  //    32 B

    const uint32_t s = blockIdx.x;  // stream 0..3
    const uint32_t t = blockIdx.y;
    if (t >= num_tokens) return;  // block-uniform, before any barrier
    hc_zero_done(done, s, t, threadIdx.x);  // [P14-W2] WMMA-exact p1 counters of this sequence (nullptr: none)

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint64_t o    = (uint64_t(t) * 4u + s) * 2048u + tid * 8u;
    uint4          nw   = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (kEarlyNw) nw = *reinterpret_cast<const uint4*>(norm_w + s * 2048u + tid * 8u);

    // ---- 1. write: h' = bf16(h + inj[t, s] * y[t]) -> h (in place) + LDS ----
    float4 y0, y1;
    if constexpr (kYBf16) {
        const uint4 yu = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(y) + uint64_t(t) * 2048u +
                                                         tid * 8u);
        y0 = make_float4(bf_lo(yu.x), bf_hi(yu.x), bf_lo(yu.y), bf_hi(yu.y));
        y1 = make_float4(bf_lo(yu.z), bf_hi(yu.z), bf_lo(yu.w), bf_hi(yu.w));
    } else {
        const float* yp = static_cast<const float*>(y) + uint64_t(t) * 2048u + tid * 8u;
        y0 = *reinterpret_cast<const float4*>(yp);
        y1 = *reinterpret_cast<const float4*>(yp + 4u);
    }
    const float  g  = inj[uint64_t(t) * 4u + s];
    uint4* const hp = reinterpret_cast<uint4*>(h + o);
    const uint4  hv = hc_write8(*hp, g, y0, y1);
    *hp      = hv;
    s_h[tid] = hv;
    q4_lds_barrier();

    // ---- 2. exact zero-centered RMSNorm inv_rms of h'[t, s, :] (k_rmsnorm<256> order) ----
    float           ss = 0.0f;
    const uint16_t* hs = reinterpret_cast<const uint16_t*>(&s_h[0]);
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const float v = bf2f(hs[k * 256u + tid]);
        ss            = fmaf(v, v, ss);
    }
    ss = wave32_sum(ss);
    if (lane == 0u) s_rms[wave] = ss;
    q4_lds_barrier();
    float sum = s_rms[0];
#pragma unroll
    for (uint32_t w = 1u; w < kWaves; ++w) sum += s_rms[w];
    const float inv_r = 1.0f / sqrtf(sum / 2048.0f + eps);

    // ---- 3. hn = (h' * inv_rms) * (1 + norm_w[s]) -> F32 ----
    if constexpr (!kEarlyNw) nw = *reinterpret_cast<const uint4*>(norm_w + s * 2048u + tid * 8u);
    float4 x0, x1;
    hc_hn8(hv, nw, inv_r, x0, x1);
    float* const xp = hnw + o;
    *reinterpret_cast<float4*>(xp)      = x0;
    *reinterpret_cast<float4*>(xp + 4u) = x1;
}

// ---------------------------------------------------------------------------------------------------------
// [P23] MAGNETO_Q4_DEC_MHC_P2P_P23 (default 1; exactly "0" = the [12-7] split): 1x T == 1 write + RMSNorm + down in ONE launch
// ---------------------------------------------------------------------------------------------------------
// The [12-7] split runs, per decode half-layer at T == 1: k_hc_write_norm_x (grid (4, 1): 4 WGs, pure latency, ~1.7 us) ->
// k_hc_down_x_i8_t1_vec16 (130 row-pair WGs) -> k_hc_up_mix_x_i8_rd4_vec16. The post-P22 off_1x profile shows 15,511 calls of each
// of the first two and 23 % of the step in < 5 us launch gaps. k_hc_write_norm_down_x_i8_t1_p23 replaces the first TWO launches:
// it is k_hc_write_norm_down_x_i8 (the [12-3] legacy kernel, measured slower only because at T = 8 each of its 130 blocks re-did
// 8 tokens of write + norm with 4 barriers per token) specialized to ONE token:
//   * the block's two weight rows (W_down INT8 / W_inj BF16) and its norm_w chunks are issued FIRST, so the W_down stream (the
//     bulk of the bytes) is in flight while the block re-derives h' / inv_rms (no token loop, no serial write_norm launch);
//   * write  : h' = hc_write8(h, inj_in[s], y) for the whole [4][2048] residual -> 16 KiB LDS (k_hc_write_vec8 expression);
//   * norm   : ss per stream in the k_rmsnorm<256> order (thread tid sums elements k * 256 + tid via fmaf, wave32 butterfly, waves
//              summed ascending), inv_rms = 1 / sqrtf(ss / 2048 + eps) evaluated by EVERY thread from the 4 x 8 LDS partials (the
//              k_hc_write_norm_x expression; the legacy kernel's tid < 4 + extra barrier is gone: 2 LDS-only barriers before the
//              down merge instead of 3, and no trailing per-token barrier);
//   * down   : hn = hc_hn8(h', norm_w, inv_rms) in the vec16 chunk order of k_hc_down_x_i8_t1_vec16 (W_down: dot16_i8 over the 16 int8
//              at k16 * 4096 + 16 tid, k16 = 0, 1; W_inj: dot8 over the BF16 at (j * 256 + tid) * 8, j = 0..3), wave32 butterfly,
//              wave-ascending LDS merge, silu_f32((sum * w_down_s[r]) / 4) / 2 sigmoid_f32(sum / 4).
// The live `h` / `inj_in` are READ-ONLY (every block needs the whole pre-write residual and the old gains, see HcCommit): blocks 0..3
// stage h' of stream blockIdx.x into `h_new`, blocks 0 / 1 store hn half k16 = blockIdx.x into `hnw` (the up + mix input), the W_inj
// blocks write the new gains into `inj_out` (staging); k_hc_up_mix_x_i8_rd4_vec16_cm_p23 (below) commits h' / gains. Every
// per-element expression and reduction order is the unfused one => h', hn, dws, inj and x_out are 0-bit-diff vs the [12-7] split
// (k_hc_write_norm_x -> k_hc_down_x_i8_t1_vec16 -> k_hc_up_mix_x_i8_rd4_vec16) and therefore rows_exact vs any T. LDS 16.6 KiB,
// 3 LDS-only barriers, no atomics, no inter-WG flags (HipGraph-invariant), PRIV = 0 (every private array is indexed by unrolled
// constants; the per-thread stream select of inv_rms is a ternary on constant indices).
// Host contract: hc == 4, H == 2048, K == 8192, lowrank even (row pairs never mix W_down / W_inj) and >= 4 (blocks 0..3 are real), 16 B
// aligned views (hc_write_read_geometry_ok).
template <bool kYBf16>
__global__ __launch_bounds__(kThreads) void k_hc_write_norm_down_x_i8_t1_p23(
    const uint16_t* __restrict__ h, const void* __restrict__ y, const float* __restrict__ inj_in,
    const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ h_new, float* __restrict__ hnw,
    const int8_t* __restrict__ w_down_i8, const float* __restrict__ w_down_s, const uint16_t* __restrict__ w_inj,
    float* __restrict__ dws, float* __restrict__ inj_out, uint32_t lowrank, uint32_t rows, float eps) {
    __shared__ uint4 s_h[4u][256u];                // 16,384 B: h'[4][2048] BF16 of the token
    __shared__ float s_rms[4u][kWaves];            //    128 B
    __shared__ float s_part[kXDownRows * kWaves];  //     64 B

    const uint32_t row0 = blockIdx.x * kXDownRows;
    if (row0 >= rows) return;  // block-uniform (stall-avoidance padding), before any barrier

    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t wave   = tid >> 5;
    const uint32_t bx     = blockIdx.x;
    const uint32_t r1     = row0 + 1u;
    const bool     has_r1 = r1 < rows;
    const bool     is_i8  = row0 < lowrank;  // lowrank is even: a row pair never mixes W_down and W_inj
    const uint4    z4     = make_uint4(0u, 0u, 0u, 0u);

    // ---- token-invariant operands first (k_hc_write_norm_down_x_i8 verbatim). INT8 rows: wr*[k16] (k16 = 0, 1),
    // nwr[2 k16 + {0, 1}] = norm_w chunk c, c + 8. W_inj rows: wr*[j], nwr[j] (j = 0..3 == stream). ----
    uint4 wr0[4] = {z4, z4, z4, z4};
    uint4 wr1[4] = {z4, z4, z4, z4};
    uint4 nwr[4] = {z4, z4, z4, z4};
    if (is_i8) {
        const int8_t* wi0 = w_down_i8 + uint64_t(row0) * 8192u + tid * 16u;
        const int8_t* wi1 = w_down_i8 + uint64_t(r1) * 8192u + tid * 16u;
#pragma unroll
        for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
            const uint32_t c = k16 * 4096u + tid * 16u;
            wr0[k16]         = *reinterpret_cast<const uint4*>(wi0 + k16 * 4096u);
            if (has_r1) wr1[k16] = *reinterpret_cast<const uint4*>(wi1 + k16 * 4096u);
            nwr[k16 * 2u]      = *reinterpret_cast<const uint4*>(norm_w + c);
            nwr[k16 * 2u + 1u] = *reinterpret_cast<const uint4*>(norm_w + c + 8u);
        }
    } else {
        const uint16_t* wb0 = w_inj + uint64_t(row0 - lowrank) * 8192u + tid * 8u;
        const uint16_t* wb1 = w_inj + uint64_t(r1 - lowrank) * 8192u + tid * 8u;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            wr0[j] = *reinterpret_cast<const uint4*>(wb0 + j * 2048u);
            if (has_r1) wr1[j] = *reinterpret_cast<const uint4*>(wb1 + j * 2048u);
            nwr[j] = *reinterpret_cast<const uint4*>(norm_w + (j * 256u + tid) * 8u);
        }
    }

    // ---- 1. write: h' = bf16(h + inj_in[s] * y) -> LDS (+ staging of stream bx by blocks 0..3) ----
    float4 y0, y1;
    if constexpr (kYBf16) {
        const uint4 yu = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(y) + tid * 8u);
        y0 = make_float4(bf_lo(yu.x), bf_hi(yu.x), bf_lo(yu.y), bf_hi(yu.y));
        y1 = make_float4(bf_lo(yu.z), bf_hi(yu.z), bf_lo(yu.w), bf_hi(yu.w));
    } else {
        const float* yp = static_cast<const float*>(y) + tid * 8u;
        y0 = *reinterpret_cast<const float4*>(yp);
        y1 = *reinterpret_cast<const float4*>(yp + 4u);
    }
    const float4 g4   = *reinterpret_cast<const float4*>(inj_in);
    const float  g[4] = {g4.x, g4.y, g4.z, g4.w};
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint32_t o  = (s * 256u + tid) * 8u;
        const uint4    hv = hc_write8(*reinterpret_cast<const uint4*>(h + o), g[s], y0, y1);
        s_h[s][tid]       = hv;
        if (bx == s) *reinterpret_cast<uint4*>(h_new + o) = hv;
    }
    q4_lds_barrier();

    // ---- 2. exact zero-centered RMSNorm inv_rms[0..3] of h' (k_rmsnorm<256> order) ----
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        float           ss = 0.0f;
        const uint16_t* hs = reinterpret_cast<const uint16_t*>(&s_h[s][0]);
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const float v = bf2f(hs[k * 256u + tid]);
            ss            = fmaf(v, v, ss);
        }
        ss = wave32_sum(ss);
        if (lane == 0u) s_rms[s][wave] = ss;
    }
    q4_lds_barrier();
    // Every thread evaluates the 4 inv_rms itself (k_hc_write_norm_x's expression: ascending-wave sum, 1 / sqrtf(ss / 2048 + eps));
    // scalars, not an array, so no stream select below can become a dynamically indexed private array.
    const auto inv_of = [&](uint32_t s) {
        float sum = s_rms[s][0];
#pragma unroll
        for (uint32_t w = 1u; w < kWaves; ++w) sum += s_rms[s][w];
        return 1.0f / sqrtf(sum / 2048.0f + eps);
    };
    const float inv0 = inv_of(0u);
    const float inv1 = inv_of(1u);
    const float inv2 = inv_of(2u);
    const float inv3 = inv_of(3u);

    // ---- 3. hn + down (vec16 order) ----
    float a0 = 0.0f;
    float a1 = 0.0f;
    if (is_i8) {
        const bool upper = (tid >> 7) != 0u;  // stream k16 * 2 + 1 (else k16 * 2) of chunk c
#pragma unroll
        for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
            const uint32_t c    = k16 * 4096u + tid * 16u;
            const uint32_t s    = k16 * 2u + (tid >> 7);
            const uint32_t idx8 = (tid & 127u) * 2u;
            const float    ir   = (k16 == 0u) ? (upper ? inv1 : inv0) : (upper ? inv3 : inv2);
            float4         x0, x1, x2, x3;
            hc_hn8(s_h[s][idx8], nwr[k16 * 2u], ir, x0, x1);
            hc_hn8(s_h[s][idx8 + 1u], nwr[k16 * 2u + 1u], ir, x2, x3);
            if (bx == k16) {
                *reinterpret_cast<float4*>(hnw + c)       = x0;
                *reinterpret_cast<float4*>(hnw + c + 4u)  = x1;
                *reinterpret_cast<float4*>(hnw + c + 8u)  = x2;
                *reinterpret_cast<float4*>(hnw + c + 12u) = x3;
            }
            a0 = dot16_i8(wr0[k16], x0, x1, x2, x3, a0);
            if (has_r1) a1 = dot16_i8(wr1[k16], x0, x1, x2, x3, a1);
        }
    } else {
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float ij = (j == 0u) ? inv0 : ((j == 1u) ? inv1 : ((j == 2u) ? inv2 : inv3));
            float4      x0, x1;
            hc_hn8(s_h[j][tid], nwr[j], ij, x0, x1);
            a0 = dot8(wr0[j], x0, x1, a0);
            if (has_r1) a1 = dot8(wr1[j], x0, x1, a1);
        }
    }
    a0 = wave32_sum(a0);
    a1 = wave32_sum(a1);
    if (lane == 0u) {
        s_part[0u * kWaves + wave] = a0;
        s_part[1u * kWaves + wave] = a1;
    }
    q4_lds_barrier();
    if (tid < kXDownRows && (tid == 0u || has_r1)) {
        const float* sp  = &s_part[tid * kWaves];
        float        sum = sp[0];
#pragma unroll
        for (uint32_t w = 1u; w < kWaves; ++w) sum += sp[w];
        const uint32_t r = row0 + tid;
        if (r < lowrank) {
            dws[r] = silu_f32((sum * w_down_s[r]) / 4.0f);
        } else {
            inj_out[r - lowrank] = 2.0f * sigmoid_f32(sum / 4.0f);
        }
    }
}

// [P23] k_hc_up_mix_x_i8_rd4_vec16 + the HcCommit of the fused write (k_hc_write_norm_down_x_i8_t1_p23). Same grid / block as
// k_hc_up_mix_x_i8_rd4_vec16 (workgroup (b, y) = columns [8 b, 8 b + 8) x tokens [4 y, 4 y + nm)). Before its half-wave exit (this
// kernel has no LDS and no barrier) the workgroup copies h_new -> h for ITS 8 columns x 4 streams x nm tokens (thread tid < 4 nm:
// token tid >> 2, stream tid & 3, one uint4), and workgroup (0, y) threads 64 .. 64 + nm - 1 copy the staged gains of its tokens.
// Race-free: the up + mix reads neither h nor inj, and the staging is complete because the fused kernel precedes this launch on the
// stream. The up + mix body below is k_hc_up_mix_x_i8_rd4_vec16's verbatim (=> x_out 0-bit-diff). Host contract: rd4's (hc == 4,
// lowrank <= 256, lowrank % 16 == 0, 16 B aligned w_up_i8 / dws) + H % 8 == 0 and 16 B aligned h / h_new / inj / inj_new.
__global__ __launch_bounds__(kUpThreads) void k_hc_up_mix_x_i8_rd4_vec16_cm_p23(
    const float* __restrict__ hn, const float* __restrict__ dws, const int8_t* __restrict__ w_up_i8,
    const float* __restrict__ w_up_s, uint16_t* __restrict__ x_out, uint32_t num_tokens, uint32_t hidden,
    uint32_t lowrank, const HcCommit cm) {
    {
        const uint32_t tc0 = blockIdx.y * kHcOptUpTokens;
        const uint32_t dc0 = blockIdx.x * (2u * kUpWaves);
        if (dc0 < hidden && tc0 < num_tokens) {
            const uint32_t nmc = (num_tokens - tc0) < kHcOptUpTokens ? (num_tokens - tc0) : kHcOptUpTokens;
            const uint32_t ct  = threadIdx.x;
            if (ct < 4u * nmc) {
                const uint64_t o = (uint64_t(tc0 + (ct >> 2)) * 4u + (ct & 3u)) * hidden + dc0;
                *reinterpret_cast<uint4*>(cm.h + o) = *reinterpret_cast<const uint4*>(cm.h_new + o);
            }
            if (blockIdx.x == 0u && ct >= 64u && ct < 64u + nmc) {
                const uint64_t o = uint64_t(tc0 + (ct - 64u)) * 4u;
                *reinterpret_cast<float4*>(cm.inj + o) = *reinterpret_cast<const float4*>(cm.inj_new + o);
            }
        }
    }

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid  = threadIdx.x >> 5;
    const uint32_t sub  = lane & 15u;
    const uint32_t half = lane >> 4;
    const uint32_t d    = (blockIdx.x * kUpWaves + wid) * 2u + half;
    const uint32_t t0   = blockIdx.y * kHcOptUpTokens;
    // Half-wave uniform exit: no LDS / barrier in this kernel, and every shuffle below stays inside the half-wave.
    if (d >= hidden || t0 >= num_tokens) return;
    const uint32_t nm = (num_tokens - t0) < kHcOptUpTokens ? (num_tokens - t0) : kHcOptUpTokens;  // 1..4

    const uint32_t c        = sub * 16u;
    const bool     active   = c < lowrank;
    const int8_t*  w_base   = w_up_i8 + uint64_t(d) * lowrank + c;
    const uint64_t s_stride = uint64_t(hidden) * lowrank;
    uint4          w0       = make_uint4(0u, 0u, 0u, 0u);
    uint4          w1 = w0, w2 = w0, w3 = w0;
    if (active) {
        w0 = *reinterpret_cast<const uint4*>(w_base);
        w1 = *reinterpret_cast<const uint4*>(w_base + s_stride);
        w2 = *reinterpret_cast<const uint4*>(w_base + 2ull * s_stride);
        w3 = *reinterpret_cast<const uint4*>(w_base + 3ull * s_stride);
    }
    const uint32_t m_owner = sub >> 2;
    const uint32_t s_owner = sub & 3u;
    const float    ws_mine = w_up_s[uint64_t(s_owner) * hidden + d];
    const float    hn_val  = (m_owner < nm) ? hn[(uint64_t(t0 + m_owner) * 4u + s_owner) * hidden + d] : 0.0f;
    const float4   z4      = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4         x[kHcOptUpTokens][4];
#pragma unroll
    for (uint32_t m = 0u; m < kHcOptUpTokens; ++m) {
        const bool   ok = active && m < nm;
        const float* xp = dws + uint64_t(t0 + (m < nm ? m : 0u)) * lowrank + c;
#pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) x[m][k] = ok ? *reinterpret_cast<const float4*>(xp + 4u * k) : z4;
    }

    float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
    float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
    float d20 = 0.0f, d21 = 0.0f, d22 = 0.0f, d23 = 0.0f;
    float d30 = 0.0f, d31 = 0.0f, d32 = 0.0f, d33 = 0.0f;
    if (active) {
        d00 = hc_up_dot16(w0, x[0][0], x[0][1], x[0][2], x[0][3]);
        d01 = hc_up_dot16(w1, x[0][0], x[0][1], x[0][2], x[0][3]);
        d02 = hc_up_dot16(w2, x[0][0], x[0][1], x[0][2], x[0][3]);
        d03 = hc_up_dot16(w3, x[0][0], x[0][1], x[0][2], x[0][3]);
        if (nm > 1u) {
            d10 = hc_up_dot16(w0, x[1][0], x[1][1], x[1][2], x[1][3]);
            d11 = hc_up_dot16(w1, x[1][0], x[1][1], x[1][2], x[1][3]);
            d12 = hc_up_dot16(w2, x[1][0], x[1][1], x[1][2], x[1][3]);
            d13 = hc_up_dot16(w3, x[1][0], x[1][1], x[1][2], x[1][3]);
        }
        if (nm > 2u) {
            d20 = hc_up_dot16(w0, x[2][0], x[2][1], x[2][2], x[2][3]);
            d21 = hc_up_dot16(w1, x[2][0], x[2][1], x[2][2], x[2][3]);
            d22 = hc_up_dot16(w2, x[2][0], x[2][1], x[2][2], x[2][3]);
            d23 = hc_up_dot16(w3, x[2][0], x[2][1], x[2][2], x[2][3]);
        }
        if (nm > 3u) {
            d30 = hc_up_dot16(w0, x[3][0], x[3][1], x[3][2], x[3][3]);
            d31 = hc_up_dot16(w1, x[3][0], x[3][1], x[3][2], x[3][3]);
            d32 = hc_up_dot16(w2, x[3][0], x[3][1], x[3][2], x[3][3]);
            d33 = hc_up_dot16(w3, x[3][0], x[3][1], x[3][2], x[3][3]);
        }
    }
    const float dp_mine = reduce_scatter16(d00, d01, d02, d03, d10, d11, d12, d13, d20, d21, d22, d23, d30, d31, d32,
                                           d33, sub);
    const float    sig_val  = sigmoid_f32(dp_mine * ws_mine);
    const uint32_t src_base = (lane & 16u) + (sub & 3u) * 4u;
    float          acc      = 0.0f;
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        const float sg = __shfl(sig_val, int(src_base + s), 32);
        const float hs = __shfl(hn_val, int(src_base + s), 32);
        acc            = fmaf(sg, hs, acc);
    }
    if (sub < nm) x_out[uint64_t(t0 + sub) * hidden + d] = f2bf_rne(acc / 4.0f);
}

// ---------------------------------------------------------------------------------------------------------
// [12-8] Native EXL3-INT8 `int8_w32` Class X path (S == 4, H == 2048, K == 8192, lowrank == 256, any T)
// ---------------------------------------------------------------------------------------------------------
// Weights stay in the checkpoint's own format: I8 q[rows, cols] + one F16 scale per 32 consecutive columns of a row,
// w[r, c] = f16(scale[r, c / 32]) * q[r, c]. No BF16 round trip and no per-row re-quantization, so the weights the
// kernels see are EXACTLY the checkpoint's (the pre-[12-8] Class X path dequantized them to BF16 and re-quantized that
// to a per-row INT8 shadow: two extra roundings).
//
// The dot products are integer (`v_dot4_i32_iu8`), which needs integer activations. Both activation vectors (hn for
// W_down, d for W_up) are quantized to 16 bit per 32-column group, split into two byte limbs:
//     step = amax_g / 32767,  v = clamp(rint(x / step), +-32767) = 256 * hi + lo   (hi int8, lo uint8)
// so one 32-column group of a weight row costs 8 `sdot4` (q . hi) + 8 `sudot4` (q . lo) = 16 instructions for 32
// multiply-adds, and the group result I = 256 * (q . hi) + (q . lo) is an EXACT int32 (|I| < 2^27.1). The quantization
// error is <= step / 2 = amax_g * 1.5e-5 per element, ~60x below the BF16 resolution of the residual hn is computed
// from, i.e. the path is FP32-grade, not A8-grade. Everything that follows is FP32, as in the other Class X kernels:
//     z[r] = sum_g float(I[r, g]) * (f16(scale[r, g]) * step[g])     (fmaf chain over the groups, fixed order)
// then silu / sigmoid / the stream mean in strict FP32. RMSNorm (statistics and hn) is the k_rmsnorm arithmetic.
//
// rows_exact: the activation quantization is a per-token, per-group function of that token's values only, the
// integer dots are exact, and every FP32 chain / reduction has a fixed order that does not involve the token count
// => row t of a T-row launch is bit-identical to the T == 1 launch of that row (and TP=1 == TP=2: the mix weights are
// replicated on every rank and both ranks run these kernels on bit-identical inputs).
// NaN / Inf: amax is taken on the |x| bit patterns (non-finite patterns order above every finite one), so a
// non-finite activation makes `step` non-finite and the row non-finite, exactly like the FP32 chain would.
//
//   k_hc_norm_w32_x : grid (4 streams, T). [write h += inj * y in place] + RMSNorm ONCE + hn F32 + hq / ha (the
//                     16-bit quantized hn). kQuant == false is the bit-identical k_rmsnorm replacement of the
//                     per-row shadow / BF16 Class X path (16 B loads; MAGNETO_Q4_HC_NORM_X).
//   k_hc_down_w32   : W_down rows: ONE WAVE PER ROW (8 rows / block, 32 blocks), lane l owns the 8 groups
//                     g = 32 j + l; the row (8 KiB) and its 8 lane scales are register-resident across <= 16 tokens,
//                     no LDS, no barrier; the silu of all tokens runs once, in parallel across lanes.
//                     W_inj rows (2 extra blocks): the exact BF16 . F32 kernel arithmetic of k_hc_down_x_i8_vec16
//                     (inj is bit-identical to the shadow path).
//   k_hc_up_mix_w32 : ONE LANE PER W_up ROW (lane = 4 * column + stream; 64 columns / block, 32 blocks): the 256-byte
//                     row is register-resident across tokens; d is quantized once per block into 8.5 KiB LDS
//                     (group g == wave g); every lane evaluates its own sigmoid (no masked lanes).
// Traffic per boundary: 2 x (2 MiB I8 + 128 KiB F16 scales) of weights, read exactly once; per token 17 KiB of
// quantized hn (down) instead of 32 KiB F32.
// PRIV = 0: every private array is indexed by unrolled constants. Barriers are LDS-only.

// acc + sum_{i < 4} int8(a.byte[i]) * int8(b.byte[i])  (exact int32).
__device__ __forceinline__ int32_t hc_sdot4(uint32_t a_i8x4, uint32_t b_i8x4, int32_t acc) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_sudot4(true, static_cast<int32_t>(a_i8x4), true, static_cast<int32_t>(b_i8x4), acc,
                                   false);
#else
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const int32_t a = static_cast<int8_t>((a_i8x4 >> (8u * i)) & 0xFFu);
        const int32_t b = static_cast<int8_t>((b_i8x4 >> (8u * i)) & 0xFFu);
        acc += a * b;
    }
    return acc;
#endif
}

// acc + sum_{i < 4} int8(a.byte[i]) * uint8(b.byte[i])  (exact int32).
__device__ __forceinline__ int32_t hc_sudot4(uint32_t a_i8x4, uint32_t b_u8x4, int32_t acc) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_sudot4(true, static_cast<int32_t>(a_i8x4), false, static_cast<int32_t>(b_u8x4), acc,
                                   false);
#else
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const int32_t a = static_cast<int8_t>((a_i8x4 >> (8u * i)) & 0xFFu);
        const int32_t b = static_cast<int32_t>((b_u8x4 >> (8u * i)) & 0xFFu);
        acc += a * b;
    }
    return acc;
#endif
}

// One 32-column group: sum_{i < 32} q[i] * (256 * hi[i] + lo[i]) with q = (wa | wb) int8, hi = (h0 | h1) int8,
// lo = (l0 | l1) uint8. |q . hi| <= 32 * 128 * 128 = 2^19, |q . lo| <= 32 * 128 * 255 < 2^20 => |result| < 2^27.1.
__device__ __forceinline__ int32_t hc_dot32_q16(uint4 wa, uint4 wb, uint4 h0, uint4 h1, uint4 l0, uint4 l1) {
    int32_t d = hc_sdot4(wa.x, h0.x, 0);
    d         = hc_sdot4(wa.y, h0.y, d);
    d         = hc_sdot4(wa.z, h0.z, d);
    d         = hc_sdot4(wa.w, h0.w, d);
    d         = hc_sdot4(wb.x, h1.x, d);
    d         = hc_sdot4(wb.y, h1.y, d);
    d         = hc_sdot4(wb.z, h1.z, d);
    d         = hc_sdot4(wb.w, h1.w, d);
    d         = d * 256;
    d         = hc_sudot4(wa.x, l0.x, d);
    d         = hc_sudot4(wa.y, l0.y, d);
    d         = hc_sudot4(wa.z, l0.z, d);
    d         = hc_sudot4(wa.w, l0.w, d);
    d         = hc_sudot4(wb.x, l1.x, d);
    d         = hc_sudot4(wb.y, l1.y, d);
    d         = hc_sudot4(wb.z, l1.z, d);
    d         = hc_sudot4(wb.w, l1.w, d);
    return d;
}

// IEEE binary16 bits -> FP32 (exact).
__device__ __forceinline__ float hc_f16_to_f32(uint32_t bits16) {
    return static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(bits16 & 0xFFFFu)));
}

// |x| bit pattern: orders like |x| for finite values, and NaN / Inf order above every finite value.
__device__ __forceinline__ uint32_t hc_abs_bits(float x) { return __float_as_uint(x) & 0x7FFFFFFFu; }

__device__ __forceinline__ uint32_t hc_umax(uint32_t a, uint32_t b) { return a > b ? a : b; }

// Group scale of the 16-bit activation code from the group's max |x| bit pattern: step = amax / 32767 (what one code
// unit is worth) and inv = 32767 / amax. A (near-)zero group (amax <= 1e-30) and a non-finite amax give inv = 0: every
// code is 0 and, for a non-finite amax, `step` is non-finite so the row result is non-finite (NaN / Inf propagate).
__device__ __forceinline__ void hc_q16_scale(uint32_t amax_bits, float& inv, float& step) {
    const float amax = __uint_as_float(amax_bits);
    inv              = (amax > 1.0e-30f && amax <= 3.0e38f) ? (32767.0f / amax) : 0.0f;
    step             = amax / 32767.0f;
}

// 16-bit symmetric code of one activation. The float clamp also maps a NaN product (0 * Inf / NaN inputs) to a finite
// value, so the float -> int conversion is always defined.
__device__ __forceinline__ uint32_t hc_q16(float x, float inv) {
    return static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(x * inv, -32767.0f), 32767.0f)));
}

// 8 activations -> their 8 high bytes (int8) and 8 low bytes (uint8), element 0 in the lowest byte.
__device__ __forceinline__ void hc_q16_pack8(float4 x0, float4 x1, float inv, uint2& hi, uint2& lo) {
    const uint32_t c0 = hc_q16(x0.x, inv), c1 = hc_q16(x0.y, inv), c2 = hc_q16(x0.z, inv), c3 = hc_q16(x0.w, inv);
    const uint32_t c4 = hc_q16(x1.x, inv), c5 = hc_q16(x1.y, inv), c6 = hc_q16(x1.z, inv), c7 = hc_q16(x1.w, inv);
    hi = make_uint2(((c0 >> 8) & 0xFFu) | (((c1 >> 8) & 0xFFu) << 8) | (((c2 >> 8) & 0xFFu) << 16) |
                        (((c3 >> 8) & 0xFFu) << 24),
                    ((c4 >> 8) & 0xFFu) | (((c5 >> 8) & 0xFFu) << 8) | (((c6 >> 8) & 0xFFu) << 16) |
                        (((c7 >> 8) & 0xFFu) << 24));
    lo = make_uint2((c0 & 0xFFu) | ((c1 & 0xFFu) << 8) | ((c2 & 0xFFu) << 16) | ((c3 & 0xFFu) << 24),
                    (c4 & 0xFFu) | ((c5 & 0xFFu) << 8) | ((c6 & 0xFFu) << 16) | ((c7 & 0xFFu) << 24));
}

// [write] + RMSNorm + hn [+ 16-bit quantized hn]: grid (4, T'), one block per (stream s, token t), thread tid owns the
// 8 contiguous elements [8 tid, 8 tid + 8) of that stream -- the k_hc_write_norm_x block, generalized:
//   kY     : 0 = h is read-only (plain collapse), 1 = h += inj * y with BF16 y, 2 = with F32 y (in place, race-free:
//            block (s, t) is the only reader / writer of h[t, s, :] and the only reader of inj[t, s]).
//   kQuant : additionally emits hq / ha. A 32-column group is the 4 adjacent threads tid & ~3 .. | 3 (same wave):
//            the group amax is 2 shuffles; thread tid stores its 8 high and 8 low bytes (two 8 B stores), the first
//            thread of the group stores `step`. Group index inside the token: s * 64 + (tid >> 2).
// h' / inv_rms / hn use the write, norm and hn expressions of k_hc_write_norm_x verbatim (== k_hc_write_vec8 +
// k_rmsnorm<256>), so they are 0-bit-diff vs every other Class X norm path. PRIV = 0: no private arrays.
template <uint32_t kY, bool kQuant>
__global__ __launch_bounds__(kThreads) void k_hc_norm_w32_x(
    uint16_t* __restrict__ h, const void* __restrict__ y, const float* __restrict__ inj,
    const uint16_t* __restrict__ norm_w, float* __restrict__ hnw, uint8_t* __restrict__ hq, float* __restrict__ ha,
    uint32_t num_tokens, float eps, uint32_t* done) {
    __shared__ uint4 s_h[256u];      // 4,096 B: h'[2048] BF16 of this (token, stream)
    __shared__ float s_rms[kWaves];  //    32 B

    const uint32_t s = blockIdx.x;  // stream 0..3
    const uint32_t t = blockIdx.y;
    if (t >= num_tokens) return;  // block-uniform (stall-avoidance padding), before any barrier
    hc_zero_done(done, s, t, threadIdx.x);  // [P14-W2] WMMA-exact p1 counters of this sequence (nullptr: none)

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint64_t o    = (uint64_t(t) * 4u + s) * 2048u + tid * 8u;

    // ---- 1. [write: h' = bf16(h + inj[t, s] * y[t]) -> h (in place)] + LDS ----
    uint4* const hp = reinterpret_cast<uint4*>(h + o);
    uint4        hv = *hp;
    if constexpr (kY != 0u) {
        float4 y0, y1;
        if constexpr (kY == 1u) {
            const uint4 yu = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(y) + uint64_t(t) * 2048u +
                                                             tid * 8u);
            y0 = make_float4(bf_lo(yu.x), bf_hi(yu.x), bf_lo(yu.y), bf_hi(yu.y));
            y1 = make_float4(bf_lo(yu.z), bf_hi(yu.z), bf_lo(yu.w), bf_hi(yu.w));
        } else {
            const float* yp = static_cast<const float*>(y) + uint64_t(t) * 2048u + tid * 8u;
            y0 = *reinterpret_cast<const float4*>(yp);
            y1 = *reinterpret_cast<const float4*>(yp + 4u);
        }
        const float g = inj[uint64_t(t) * 4u + s];
        hv            = hc_write8(hv, g, y0, y1);
        *hp           = hv;
    } else {
        (void)y;
        (void)inj;
    }
    s_h[tid] = hv;
    q4_lds_barrier();

    // ---- 2. exact zero-centered RMSNorm inv_rms of h'[t, s, :] (k_rmsnorm<256> order) ----
    float           ss = 0.0f;
    const uint16_t* hs = reinterpret_cast<const uint16_t*>(&s_h[0]);
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const float v = bf2f(hs[k * 256u + tid]);
        ss            = fmaf(v, v, ss);
    }
    ss = wave32_sum(ss);
    if (lane == 0u) s_rms[wave] = ss;
    q4_lds_barrier();
    float sum = s_rms[0];
#pragma unroll
    for (uint32_t w = 1u; w < kWaves; ++w) sum += s_rms[w];
    const float inv_r = 1.0f / sqrtf(sum / 2048.0f + eps);

    // ---- 3. hn = (h' * inv_rms) * (1 + norm_w[s]) -> F32 ----
    const uint4 nw = *reinterpret_cast<const uint4*>(norm_w + s * 2048u + tid * 8u);
    float4      x0, x1;
    hc_hn8(hv, nw, inv_r, x0, x1);
    float* const xp = hnw + o;
    *reinterpret_cast<float4*>(xp)      = x0;
    *reinterpret_cast<float4*>(xp + 4u) = x1;

    // ---- 4. 16-bit group-32 quantization of hn -> hq (hi | lo bytes) + ha (step) ----
    if constexpr (kQuant) {
        uint32_t um = hc_umax(hc_abs_bits(x0.x), hc_abs_bits(x0.y));
        um          = hc_umax(um, hc_umax(hc_abs_bits(x0.z), hc_abs_bits(x0.w)));
        um          = hc_umax(um, hc_umax(hc_abs_bits(x1.x), hc_abs_bits(x1.y)));
        um          = hc_umax(um, hc_umax(hc_abs_bits(x1.z), hc_abs_bits(x1.w)));
        um          = hc_umax(um, __shfl_xor(um, 1, 32));
        um          = hc_umax(um, __shfl_xor(um, 2, 32));
        float qinv, step;
        hc_q16_scale(um, qinv, step);
        uint2 qhi, qlo;
        hc_q16_pack8(x0, x1, qinv, qhi, qlo);
        const uint64_t grp = uint64_t(t) * 256u + s * 64u + (tid >> 2);
        uint8_t* const gp  = hq + grp * 64u + (tid & 3u) * 8u;
        *reinterpret_cast<uint2*>(gp)       = qhi;
        *reinterpret_cast<uint2*>(gp + 32u) = qlo;
        if ((tid & 3u) == 0u) ha[grp] = step;
    } else {
        (void)hq;
        (void)ha;
    }
}

// =====================================================================================================================
// [P17-W1] MAGNETO_Q4_HC_DU_64WG_P17 (default 1; "0" = the separate norm / down / up + mix launches, byte for byte):
// ONE 64-workgroup co-resident launch for the Class X decode / verify collapse at T = 1..16 (hc == 4, H == 2048, lowrank == 256):
//     phase 0  [write h += inj * y in place +] RMSNorm -> hn F32            (WG b < 4 T owns (stream b & 3, token b >> 2))
//     ---- agent-scope grid barrier #1 (skipped when hn was produced by the TP=2 P2P write + norm launch) ----
//     phase 1  W_down (+ W_inj) -> silu / 2 sigmoid -> dws, new gains -> inj  (WG b owns W_down rows 4 b .. 4 b + 3)
//     ---- agent-scope grid barrier #2 ----
//     phase 2  W_up + sigmoid + stream mean -> x_out                         (256 logical 128-thread blocks over 128 slots)
// Phase 0 / 1 / 2 are the verbatim k_hc_norm_w32_x<kY, false> / hc_down_w15_body / hc_up_w15_body arithmetic, so h, hn, dws, inj
// and x_out are 0-bit-diff vs the separate launches for every T in 1..16 (rows_exact: T == 1 == row t of T >= 2). The W_down / W_up /
// W_inj weights are streamed with __builtin_nontemporal_load (read once per launch).
// Grid barrier: every wave issues an AGENT-scope release fence + the LDS-only workgroup barrier, thread 0 arrives (64-bit CAS, acq_rel,
// agent scope: L2 only, no GDDR6 flush, no system-scope traffic) and spins on a RELAXED agent-scope atomic load, every wave then issues
// an AGENT acquire fence (the L0 / L1 invalidate inherent to any inter-WG communication, same exemption as the P2P consumer acquire).
// The barrier word is U64 [magic (hi) | arrival count (lo)] in the last 8 B of the mHC workspace's kQ4HcDoneBytes slice, which other
// launches overwrite with data at T-dependent offsets: an arrival that finds a word without the magic / with an impossible count
// treats it as 0 (so stale data can never release a barrier early or deadlock it), and the LAST arrival of the launch (count ==
// 64 (barriers + 1)) stores 0 again, so the word is idle (0) after every launch => HipGraph replay safe, no memset node, no device
// global. Co-residency: grid == 64 exactly (never stall-padded), 256 threads, ~6.7 KiB LDS; the host launcher checks that
// occupancy * CUs >= 64 before it takes this path. A barrier wait that never completes traps after kDuSpinLimit polls instead of
// hanging the GPU. Never launch it concurrently with another long-resident kernel that fills every CU.
// =====================================================================================================================
constexpr uint32_t kDuWgs       = 64u;
constexpr uint64_t kDuMagic     = 0x50313744ull;  // "P17D"
constexpr uint32_t kDuMaxCount  = 3u * kDuWgs;    // 2 barriers + the final arrival
constexpr uint32_t kDuSpinLimit = 1u << 24;       // failed polls (s_sleep(1) each) before the trap
constexpr uint32_t kDuUpSlots   = kDuWgs * (kThreads / kUpThreads);  // 128-thread up blocks in flight (2 per WG)

struct HcDuArgs {
    uint16_t*       h;          // BF16 [T, 4, 2048] (phase 0; unused when y_mode == 3)
    const void*     y;          // BF16 / F32 [T, 2048] (y_mode 1 / 2)
    float*          inj;        // F32 [T, 4]: old gains in (y_mode 1 / 2), new gains out; nullptr = mixer (no gains)
    const uint16_t* norm_w;     // BF16 [4 * 2048]
    float*          hn;         // F32 [T, 8192] workspace + 0
    float*          dws;        // F32 [T, 256]  workspace + align256(hn)
    const int8_t*   w_down_i8;
    const float*    w_down_s;
    const uint16_t* w_inj;
    const int8_t*   w_up_i8;
    const float*    w_up_s;
    uint16_t*       x_out;      // BF16 [T, 2048]
    uint64_t*       bar;        // 8 B barrier word (see above)
    uint32_t        num_tokens;
    uint32_t        hc;
    uint32_t        hidden;
    uint32_t        lowrank;
    float           eps;
    uint32_t        y_mode;     // 0 = plain norm (h read-only), 1 = write with BF16 y, 2 = write with F32 y, 3 = hn precomputed
};

__device__ __forceinline__ void hc_du_fence_release_agent() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#endif
}

__device__ __forceinline__ void hc_du_fence_acquire_agent() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#endif
}

// One arrival; returns the new count (the word is (re)stamped when it does not hold a valid magic + count).
__device__ __forceinline__ uint32_t hc_du_arrive(uint64_t* bar) {
    uint64_t old = __hip_atomic_load(bar, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    for (;;) {
        const bool     valid = (old >> 32) == kDuMagic && static_cast<uint32_t>(old) <= kDuMaxCount;
        const uint64_t base  = valid ? old : (kDuMagic << 32);
        const uint64_t nw    = base + 1u;
        if (__hip_atomic_compare_exchange_strong(bar, &old, nw, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED,
                                                 __HIP_MEMORY_SCOPE_AGENT)) {
            return static_cast<uint32_t>(nw);
        }
    }
}

// Grid-wide barrier number `k` (1-based) of the launch: every one of the kDuWgs workgroups must call it, uniformly.
__device__ __forceinline__ void hc_du_grid_sync(uint64_t* bar, uint32_t k) {
    hc_du_fence_release_agent();  // this wave's global stores are visible agent-wide before the arrival
    q4_lds_barrier();
    if (threadIdx.x == 0u) {
        (void)hc_du_arrive(bar);
        const uint32_t target = kDuWgs * k;
        uint32_t       spins  = 0u;
        while (static_cast<uint32_t>(__hip_atomic_load(bar, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) < target) {
            __builtin_amdgcn_s_sleep(1);
            if (++spins > kDuSpinLimit) __builtin_trap();  // a WG is not co-resident: fail loudly instead of hanging
        }
        hc_du_fence_acquire_agent();
    }
    q4_lds_barrier();
    hc_du_fence_acquire_agent();  // every wave invalidates its own L0 / L1 view before reading the peers' stores
}

// k_hc_norm_w32_x<kY, false> for the (stream s, token t) row, verbatim (kY: 0 = h read-only, 1 = BF16 y, 2 = F32 y).
template <uint32_t kY>
__device__ __forceinline__ void hc_du_norm_body(uint16_t* h, const void* y, const float* inj, const uint16_t* norm_w,
                                                float* hnw, uint32_t s, uint32_t t, float eps, uint4* s_h,
                                                float* s_rms) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint64_t o    = (uint64_t(t) * 4u + s) * 2048u + tid * 8u;

    uint4* const hp = reinterpret_cast<uint4*>(h + o);
    uint4        hv = *hp;
    if constexpr (kY != 0u) {
        float4 y0, y1;
        if constexpr (kY == 1u) {
            const uint4 yu = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(y) + uint64_t(t) * 2048u +
                                                             tid * 8u);
            y0 = make_float4(bf_lo(yu.x), bf_hi(yu.x), bf_lo(yu.y), bf_hi(yu.y));
            y1 = make_float4(bf_lo(yu.z), bf_hi(yu.z), bf_lo(yu.w), bf_hi(yu.w));
        } else {
            const float* yp = static_cast<const float*>(y) + uint64_t(t) * 2048u + tid * 8u;
            y0 = *reinterpret_cast<const float4*>(yp);
            y1 = *reinterpret_cast<const float4*>(yp + 4u);
        }
        const float g = inj[uint64_t(t) * 4u + s];
        hv            = hc_write8(hv, g, y0, y1);
        *hp           = hv;
    } else {
        (void)y;
        (void)inj;
    }
    s_h[tid] = hv;
    q4_lds_barrier();

    float           ss = 0.0f;
    const uint16_t* hs = reinterpret_cast<const uint16_t*>(&s_h[0]);
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const float v = bf2f(hs[k * 256u + tid]);
        ss            = fmaf(v, v, ss);
    }
    ss = wave32_sum(ss);
    if (lane == 0u) s_rms[wave] = ss;
    q4_lds_barrier();
    float sum = s_rms[0];
#pragma unroll
    for (uint32_t w = 1u; w < kWaves; ++w) sum += s_rms[w];
    const float inv_r = 1.0f / sqrtf(sum / 2048.0f + eps);

    const uint4 nw = *reinterpret_cast<const uint4*>(norm_w + s * 2048u + tid * 8u);
    float4      x0, x1;
    hc_hn8(hv, nw, inv_r, x0, x1);
    float* const xp = hnw + o;
    *reinterpret_cast<float4*>(xp)      = x0;
    *reinterpret_cast<float4*>(xp + 4u) = x1;
    // The next use of s_h / s_rms (none in this kernel) would need a barrier; the grid barrier that follows provides it.
}

__global__ __launch_bounds__(kThreads) void k_hc_du_64wg_p17(const HcDuArgs a) {
    __shared__ uint4 s_h[256u];                                // 4,096 B (phase 0)
    __shared__ float s_rms[kWaves];                            //    32 B (phase 0)
    __shared__ float s_part[kW15Tokens * 5u * kWaves];         // 2,560 B (phase 1)
    const uint32_t   bid  = blockIdx.x;  // gridDim.x == kDuWgs (never padded)
    uint32_t         nbar = 0u;
    if (a.y_mode != 3u) {
        if (bid < 4u * a.num_tokens) {  // WG-uniform
            const uint32_t s = bid & 3u;
            const uint32_t t = bid >> 2;
            if (a.y_mode == 1u) {
                hc_du_norm_body<1u>(a.h, a.y, a.inj, a.norm_w, a.hn, s, t, a.eps, s_h, s_rms);
            } else if (a.y_mode == 2u) {
                hc_du_norm_body<2u>(a.h, a.y, a.inj, a.norm_w, a.hn, s, t, a.eps, s_h, s_rms);
            } else {
                hc_du_norm_body<0u>(a.h, a.y, a.inj, a.norm_w, a.hn, s, t, a.eps, s_h, s_rms);
            }
        }
        hc_du_grid_sync(a.bar, ++nbar);
    }
    // Reads the whole hn, writes dws and the new gains `inj` (every reader of the OLD gains finished before barrier #1).
    hc_down_w15_body<true>(a.hn, a.w_down_i8, a.w_down_s, a.w_inj, a.dws, a.inj, a.num_tokens, a.hc, a.lowrank, bid,
                           s_part);
    hc_du_grid_sync(a.bar, ++nbar);
    const uint32_t gxu  = (a.hidden + 2u * kUpWaves - 1u) / (2u * kUpWaves);  // logical up blocks (256 at H = 2048)
    const uint32_t slot = bid * (kThreads / kUpThreads) + (threadIdx.x / kUpThreads);
#pragma unroll 1
    for (uint32_t lb = slot; lb < gxu; lb += kDuUpSlots) {
        hc_up_w15_body<true, true>(a.hn, a.dws, a.w_up_i8, a.w_up_s, a.x_out, a.num_tokens, a.hidden, a.lowrank, lb,
                                   threadIdx.x % kUpThreads);
    }
    // Final arrival: the last WG to get here (all the others have left every barrier wait) idles the word for the next launch.
    if (threadIdx.x == 0u) {
        const uint32_t c = hc_du_arrive(a.bar);
        if (c == kDuWgs * (nbar + 1u)) __hip_atomic_store(a.bar, uint64_t(0), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}

// Native W_down (+ exact BF16 W_inj): grid (lowrank / 8 + 2 [+ padding], ceil(T / 16)), block 256.
//   blockIdx.x <  lowrank / 8 : wave w -> W_down row r = 8 b + w. Lane l owns the 32-column groups g = 32 j + l
//       (j = 0..7): 2 uint4 of weights + 1 F16 scale per group, loaded once (each load instruction covers 1 KiB / 64 B
//       contiguous across the wave) and held in registers over the <= 16 tokens of the block. Per token: the lane's 8
//       groups of quantized hn (64 B each, one-ahead prefetch) -> hc_dot32_q16 -> fmaf chain over j with
//       (scale * step), wave32 butterfly. The token's sum is parked in lane t; after the token loop lanes 0..nt-1
//       evaluate silu((sum) / 4) and store dws[t, r] (one strict silu sequence for all tokens). No LDS, no barrier.
//   blockIdx.x >= lowrank / 8 : the two W_inj row pairs, exactly the BF16 arithmetic of k_hc_down_x_i8_vec16 (chunks
//       (j * 256 + tid) * 8 of the F32 hn, ascending dot8 chain, wave32 butterfly, ascending-wave merge,
//       2 sigmoid(sum / 4)) => inj is bit-identical to the per-row shadow path. Skipped when inj == nullptr (mixer).
constexpr uint32_t kW32Rows = kWaves;  // W_down rows per block (one wave per row)

__global__ __launch_bounds__(kThreads) void k_hc_down_w32(
    const uint8_t* __restrict__ hq, const float* __restrict__ ha, const float* __restrict__ hn,
    const int8_t* __restrict__ wq, const uint16_t* __restrict__ wqs, const uint16_t* __restrict__ w_inj,
    float* __restrict__ dws, float* __restrict__ inj, uint32_t num_tokens, uint32_t lowrank) {
    __shared__ float s_part[kXTokens * kXDownRows * kWaves];  // 1 KB (W_inj blocks only)

    const uint32_t t0 = blockIdx.y * kXTokens;
    if (t0 >= num_tokens) return;  // block-uniform, before any barrier
    const uint32_t nt          = (num_tokens - t0) < kXTokens ? (num_tokens - t0) : kXTokens;
    const uint32_t tid         = threadIdx.x;
    const uint32_t lane        = tid & 31u;
    const uint32_t wave        = tid >> 5;
    const uint32_t down_blocks = lowrank / kW32Rows;

    if (blockIdx.x < down_blocks) {
        const uint32_t        r  = blockIdx.x * kW32Rows + wave;
        const int8_t* const   wr = wq + uint64_t(r) * 8192u + lane * 32u;
        const uint16_t* const sr = wqs + uint64_t(r) * 256u + lane;
        uint4 wa[8];
        uint4 wb[8];
        float sc[8];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            wa[j] = *reinterpret_cast<const uint4*>(wr + j * 1024u);
            wb[j] = *reinterpret_cast<const uint4*>(wr + j * 1024u + 16u);
            sc[j] = hc_f16_to_f32(sr[j * 32u]);
        }

        // One-ahead prefetch of the lane's quantized hn groups: (t, j + 1) is in flight while (t, j) is consumed.
        const uint8_t* const xq0 = hq + uint64_t(t0) * 16384u + lane * 64u;
        const float* const   xa0 = ha + uint64_t(t0) * 256u + lane;
        uint4 nh0 = *reinterpret_cast<const uint4*>(xq0);
        uint4 nh1 = *reinterpret_cast<const uint4*>(xq0 + 16u);
        uint4 nl0 = *reinterpret_cast<const uint4*>(xq0 + 32u);
        uint4 nl1 = *reinterpret_cast<const uint4*>(xq0 + 48u);
        float nst = xa0[0];

        float z_mine = 0.0f;
        for (uint32_t t = 0u; t < nt; ++t) {
            const uint32_t tn  = (t + 1u < nt) ? (t + 1u) : t;  // last token: harmless in-bounds re-load
            float          acc = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint4 h0 = nh0, h1 = nh1, l0 = nl0, l1 = nl1;
                const float st = nst;
                const uint32_t       jn = (j + 1u) & 7u;
                const uint32_t       tq = (j == 7u) ? tn : t;
                const uint8_t* const pq = xq0 + uint64_t(tq) * 16384u + jn * 2048u;
                nh0 = *reinterpret_cast<const uint4*>(pq);
                nh1 = *reinterpret_cast<const uint4*>(pq + 16u);
                nl0 = *reinterpret_cast<const uint4*>(pq + 32u);
                nl1 = *reinterpret_cast<const uint4*>(pq + 48u);
                nst = xa0[uint64_t(tq) * 256u + jn * 32u];
                const int32_t d = hc_dot32_q16(wa[j], wb[j], h0, h1, l0, l1);
                acc             = fmaf(static_cast<float>(d), sc[j] * st, acc);
            }
            acc = wave32_sum(acc);
            if (lane == t) z_mine = acc;
        }
        if (lane < nt) dws[uint64_t(t0 + lane) * lowrank + r] = silu_f32(z_mine / 4.0f);
        return;
    }

    const uint32_t ib = blockIdx.x - down_blocks;  // W_inj row pair
    if (inj == nullptr || ib >= 2u) return;        // block-uniform (mixer / stall-avoidance padding), before the barrier
    {
        const uint32_t        r0  = ib * kXDownRows;
        const uint16_t* const wb0 = w_inj + uint64_t(r0) * 8192u;
        const uint16_t* const wb1 = wb0 + 8192u;
        uint4 wv0[4];
        uint4 wv1[4];
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t c = (j * 256u + tid) * 8u;
            wv0[j]           = *reinterpret_cast<const uint4*>(wb0 + c);
            wv1[j]           = *reinterpret_cast<const uint4*>(wb1 + c);
        }
        for (uint32_t t = 0u; t < nt; ++t) {
            const float* x  = hn + uint64_t(t0 + t) * 8192u;
            float        a0 = 0.0f;
            float        a1 = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t c  = (j * 256u + tid) * 8u;
                const float4   x0 = *reinterpret_cast<const float4*>(x + c);
                const float4   x1 = *reinterpret_cast<const float4*>(x + c + 4u);
                a0 = dot8(wv0[j], x0, x1, a0);
                a1 = dot8(wv1[j], x0, x1, a1);
            }
            a0 = wave32_sum(a0);
            a1 = wave32_sum(a1);
            if (lane == 0u) {
                s_part[(t * kXDownRows + 0u) * kWaves + wave] = a0;
                s_part[(t * kXDownRows + 1u) * kWaves + wave] = a1;
            }
        }
        q4_lds_barrier();
        if (tid < kXTokens * kXDownRows) {
            const uint32_t q  = tid / kXTokens;  // 0 -> r0, 1 -> r0 + 1
            const uint32_t tt = tid % kXTokens;
            if (tt < nt) {
                const float* sp  = &s_part[(tt * kXDownRows + q) * kWaves];
                float        sum = sp[0];
#pragma unroll
                for (uint32_t w = 1u; w < kWaves; ++w) sum += sp[w];
                inj[uint64_t(t0 + tt) * 4u + (r0 + q)] = 2.0f * sigmoid_f32(sum / 4.0f);
            }
        }
    }
}

// Native W_up + mix: grid (2048 / 64 [+ padding], ceil(T / 16)), block 256. Lane = 4 * dcol + s: wave w of block b
// owns the 8 hidden columns d = 64 b + 8 w + dcol and, per column, the 4 stream rows s * 2048 + d of W_up -- one lane
// per row: its 256 weight bytes (16 uint4) and its 8 F16 group scales (one uint4) are register-resident over the
// <= 16 tokens of the block.
//   prologue : d[t, :] -> 16-bit codes in LDS, once per block. Thread tid owns d[t, tid]; the 32-column group g is
//              wave g, so the group amax is the wave32 max; bytes land at s_q[t][g] = { 32 hi | 32 lo }.
//   per token: 8 x (hc_dot32_q16 against the LDS codes, fmaf with scale * step) -> u; a = sigmoid(u) on EVERY lane;
//              p = a * hn[t, s, d]; (p0 + p1) + (p2 + p3) over the 4 stream lanes; x = bf16(sum / 4) (lane s == 0).
// Per (row, token) the arithmetic does not depend on the token count => rows_exact. LDS 8.5 KiB, one barrier.
constexpr uint32_t kW32UpCols = kWaves * 8u;  // hidden columns per block

__global__ __launch_bounds__(kThreads) void k_hc_up_mix_w32(
    const float* __restrict__ hn, const float* __restrict__ dws, const int8_t* __restrict__ wq,
    const uint16_t* __restrict__ wqs, uint16_t* __restrict__ x_out, uint32_t num_tokens) {
    __shared__ uint4 s_q[kXTokens][32u];    // 8,192 B: per token, per group g: uint4 4g, 4g+1 = hi; 4g+2, 4g+3 = lo
    __shared__ float s_step[kXTokens][8u];  //   512 B

    const uint32_t t0    = blockIdx.y * kXTokens;
    const uint32_t d_blk = blockIdx.x * kW32UpCols;
    if (t0 >= num_tokens || d_blk >= 2048u) return;  // block-uniform (stall-avoidance padding), before the barrier
    const uint32_t nt   = (num_tokens - t0) < kXTokens ? (num_tokens - t0) : kXTokens;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;

    // ---- prologue: 16-bit group-32 quantization of d[t, 0..255] -> LDS (group g == wave g) ----
    {
        uint8_t* const qb = reinterpret_cast<uint8_t*>(&s_q[0][0]);
        for (uint32_t t = 0u; t < nt; ++t) {
            const float v  = dws[uint64_t(t0 + t) * 256u + tid];
            uint32_t    um = hc_abs_bits(v);
            um             = hc_umax(um, __shfl_xor(um, 1, 32));
            um             = hc_umax(um, __shfl_xor(um, 2, 32));
            um             = hc_umax(um, __shfl_xor(um, 4, 32));
            um             = hc_umax(um, __shfl_xor(um, 8, 32));
            um             = hc_umax(um, __shfl_xor(um, 16, 32));
            float qinv, step;
            hc_q16_scale(um, qinv, step);
            const uint32_t c = hc_q16(v, qinv);
            qb[t * 512u + wave * 64u + lane]       = static_cast<uint8_t>((c >> 8) & 0xFFu);
            qb[t * 512u + wave * 64u + 32u + lane] = static_cast<uint8_t>(c & 0xFFu);
            if (lane == 0u) s_step[t][wave] = step;
        }
    }
    q4_lds_barrier();

    const uint32_t      s   = lane & 3u;
    const uint32_t      d   = d_blk + wave * 8u + (lane >> 2);
    const uint64_t      row = uint64_t(s) * 2048u + d;
    const int8_t* const wr  = wq + row * 256u;
    uint4 wa[8];
    uint4 wb[8];
#pragma unroll
    for (uint32_t g = 0u; g < 8u; ++g) {
        wa[g] = *reinterpret_cast<const uint4*>(wr + g * 32u);
        wb[g] = *reinterpret_cast<const uint4*>(wr + g * 32u + 16u);
    }
    const uint4 sv    = *reinterpret_cast<const uint4*>(wqs + row * 8u);  // the row's 8 F16 group scales
    const float sc[8] = {hc_f16_to_f32(sv.x), hc_f16_to_f32(sv.x >> 16), hc_f16_to_f32(sv.y),
                         hc_f16_to_f32(sv.y >> 16), hc_f16_to_f32(sv.z), hc_f16_to_f32(sv.z >> 16),
                         hc_f16_to_f32(sv.w), hc_f16_to_f32(sv.w >> 16)};

    for (uint32_t t = 0u; t < nt; ++t) {
        float acc = 0.0f;
#pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            const uint4   h0 = s_q[t][g * 4u];
            const uint4   h1 = s_q[t][g * 4u + 1u];
            const uint4   l0 = s_q[t][g * 4u + 2u];
            const uint4   l1 = s_q[t][g * 4u + 3u];
            const int32_t dd = hc_dot32_q16(wa[g], wb[g], h0, h1, l0, l1);
            acc              = fmaf(static_cast<float>(dd), sc[g] * s_step[t][g], acc);
        }
        float p = sigmoid_f32(acc) * hn[(uint64_t(t0 + t) * 4u + s) * 2048u + d];
        p += __shfl_xor(p, 1, 32);
        p += __shfl_xor(p, 2, 32);
        if (s == 0u) x_out[uint64_t(t0 + t) * 2048u + d] = f2bf_rne(p / 4.0f);
    }
}

// Group-32 symmetric INT8 quantizer (MAGNETO_Q4_HC_QUANT_Q8=1, startup only): thread -> one 32-column group
// (grid-stride over rows * cols / 32 groups): d = f16_rne(min(amax / 127, 65504)), q = clamp(rint(w / f32(d)), +-127)
// (GGML Q8_0 form; d == 0 -> q = 0). No private arrays: the 4 BF16 chunks stay in registers.
__device__ __forceinline__ float hc_amax8(uint4 wv, float amax) {
    amax = fmaxf(amax, fabsf(bf_lo(wv.x)));
    amax = fmaxf(amax, fabsf(bf_hi(wv.x)));
    amax = fmaxf(amax, fabsf(bf_lo(wv.y)));
    amax = fmaxf(amax, fabsf(bf_hi(wv.y)));
    amax = fmaxf(amax, fabsf(bf_lo(wv.z)));
    amax = fmaxf(amax, fabsf(bf_hi(wv.z)));
    amax = fmaxf(amax, fabsf(bf_lo(wv.w)));
    amax = fmaxf(amax, fabsf(bf_hi(wv.w)));
    return amax;
}

__device__ __forceinline__ uint2 hc_quant8_w32(uint4 wv, float inv) {
    const uint32_t q0 = (uint32_t(quant_i8_sym(bf_lo(wv.x) * inv) & 0xFF)) |
                        (uint32_t(quant_i8_sym(bf_hi(wv.x) * inv) & 0xFF) << 8) |
                        (uint32_t(quant_i8_sym(bf_lo(wv.y) * inv) & 0xFF) << 16) |
                        (uint32_t(quant_i8_sym(bf_hi(wv.y) * inv) & 0xFF) << 24);
    const uint32_t q1 = (uint32_t(quant_i8_sym(bf_lo(wv.z) * inv) & 0xFF)) |
                        (uint32_t(quant_i8_sym(bf_hi(wv.z) * inv) & 0xFF) << 8) |
                        (uint32_t(quant_i8_sym(bf_lo(wv.w) * inv) & 0xFF) << 16) |
                        (uint32_t(quant_i8_sym(bf_hi(wv.w) * inv) & 0xFF) << 24);
    return make_uint2(q0, q1);
}

__global__ __launch_bounds__(256) void k_hc_quantize_w32(const uint16_t* __restrict__ w_bf16, int8_t* __restrict__ w_q,
                                                         uint16_t* __restrict__ w_scale, uint64_t num_groups) {
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t g = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; g < num_groups; g += stride) {
        const uint16_t* const src = w_bf16 + g * 32u;
        const uint4 v0 = *reinterpret_cast<const uint4*>(src);
        const uint4 v1 = *reinterpret_cast<const uint4*>(src + 8u);
        const uint4 v2 = *reinterpret_cast<const uint4*>(src + 16u);
        const uint4 v3 = *reinterpret_cast<const uint4*>(src + 24u);
        const float amax = hc_amax8(v3, hc_amax8(v2, hc_amax8(v1, hc_amax8(v0, 0.0f))));
        const _Float16 dh = static_cast<_Float16>(fminf(amax / 127.0f, 65504.0f));
        const float    dq = static_cast<float>(dh);
        const float    inv = (dq > 0.0f) ? (1.0f / dq) : 0.0f;
        w_scale[g]         = __builtin_bit_cast(uint16_t, dh);
        int8_t* const dst  = w_q + g * 32u;
        *reinterpret_cast<uint2*>(dst)       = hc_quant8_w32(v0, inv);
        *reinterpret_cast<uint2*>(dst + 8u)  = hc_quant8_w32(v1, inv);
        *reinterpret_cast<uint2*>(dst + 16u) = hc_quant8_w32(v2, inv);
        *reinterpret_cast<uint2*>(dst + 24u) = hc_quant8_w32(v3, inv);
    }
}

// ---------------------------------------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------------------------------------
Status hip_err(hipError_t err, const char* op) {
    if (err == hipSuccess) return Status::Ok();
    const char* name = hipGetErrorName(err);
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::HipError,
                       std::string(op) + " failed: " + (name ? name : "unknown"));
}

Status bad(const char* what) { return Status::Err(ErrorCode::InvalidArgument, std::string("qwen4_mhc: ") + what); }

bool fits(const DeviceView& v, uint64_t bytes) { return v.dev_ptr != nullptr && v.size >= bytes; }

bool aligned8(const DeviceView& v) { return (reinterpret_cast<uintptr_t>(v.dev_ptr) & 7u) == 0u; }

bool aligned16(const DeviceView& v) { return (reinterpret_cast<uintptr_t>(v.dev_ptr) & 15u) == 0u; }

uint32_t elementwise_blocks(uint64_t n) {
    const uint64_t b = (n + 255u) / 256u;
    // All users are grid-stride loops: padding blocks fall straight through.
    return detail::moe_grid_avoid_stall(1u, static_cast<uint32_t>(b < 8192u ? b : 8192u), 8u);
}

// Wave counts at the production shape (hc * H = 8192, rows = 256 + 4, H = 2048): T >= 2 down 130 row-pair blocks x 8 =
// 1040 waves per 16-token group, up_mix 128 x 8 = 1024 waves. T == 1 down is one row per block: 260 blocks x 8 = 2080
// waves sits inside the 2048 +- 64 window, so moe_grid_avoid_stall pads it to 265 blocks (2120 waves). Padding blocks
// exit block-uniformly before any barrier.
template <uint32_t NIT>
void launch_down_x(hipStream_t st, const float* hn, const HcWeights& w, const uint16_t* wi, float* dws, float* inj,
                   uint32_t T, uint32_t K, uint32_t rows) {
    const auto* wd = static_cast<const uint16_t*>(w.w_down.dev_ptr);
    if (T == 1u) {
        const uint32_t g1 = detail::moe_grid_avoid_stall(1u, rows, kWaves);
        if (K == NIT * 2048u) {
            hipLaunchKernelGGL((k_hc_down_x_t1<NIT, true>), dim3(g1), dim3(kThreads), 0, st, hn, wd, wi, dws, inj, K,
                               w.hc, w.lowrank, rows);
        } else {
            hipLaunchKernelGGL((k_hc_down_x_t1<NIT, false>), dim3(g1), dim3(kThreads), 0, st, hn, wd, wi, dws, inj, K,
                               w.hc, w.lowrank, rows);
        }
        return;
    }
    const uint32_t tg = (T + kXTokens - 1u) / kXTokens;
    const uint32_t gx = detail::moe_grid_avoid_stall(tg, (rows + kXDownRows - 1u) / kXDownRows, kWaves);
    if (K == NIT * 2048u) {
        hipLaunchKernelGGL((k_hc_down_x<NIT, true>), dim3(gx, tg), dim3(kThreads), 0, st, hn, wd, wi, dws, inj, T, K,
                           w.hc, w.lowrank, rows);
    } else {
        hipLaunchKernelGGL((k_hc_down_x<NIT, false>), dim3(gx, tg), dim3(kThreads), 0, st, hn, wd, wi, dws, inj, T, K,
                           w.hc, w.lowrank, rows);
    }
}

template <uint32_t NS>
void launch_up_mix_x(hipStream_t st, const float* hn, const float* dws, const HcWeights& w, uint16_t* x_out,
                     uint32_t T) {
    const uint32_t tg  = (T + kXTokens - 1u) / kXTokens;
    const uint32_t per = kUpWaves * kXUpCols;  // hidden indices per block (8 -> 4 blocks/CU)
    const uint32_t gx  = detail::moe_grid_avoid_stall(tg, (w.hidden + per - 1u) / per, kUpWaves);
    if (T == 1u) {
        hipLaunchKernelGGL((k_hc_up_mix_x_t1<NS>), dim3(gx), dim3(kUpThreads), 0, st, hn, dws,
                           static_cast<const uint16_t*>(w.w_up.dev_ptr), x_out, w.hidden, w.lowrank);
        return;
    }
    hipLaunchKernelGGL((k_hc_up_mix_x<NS>), dim3(gx, tg), dim3(kUpThreads), 0, st, hn, dws,
                       static_cast<const uint16_t*>(w.w_up.dev_ptr), x_out, T, w.hidden, w.lowrank);
}

std::atomic<int> g_hc_t1_vec16_override{-1};
std::atomic<int> g_hc_x_mtile_override{-1};
std::atomic<int> g_hc_bm64_override{-1};
std::atomic<int> g_hc_i8_wmma_hilo_override{-1};
std::atomic<int> g_hc_f16_wmma_override{-1};
std::atomic<int> g_hc_wmma_exact_override{-1};

// MAGNETO_Q4_HC_WMMA_EXACT: [P13-W3] rows_exact single-read split-K=16 INT8-shadow WMMA for Class X and Class F-i8
// (T in [9, 16]). [P14-W2] modes: 0 = off (pre-P13 SIMT vec16 Class X + 4-split Class F-i8); 1 = every T (T == 1
// included, rows_exact across all T); 2 = T >= 2 only (T == 1 keeps the fused SIMT vec16 norm + down path; a T == 1 row
// is then NOT bit-identical to the same row of a T >= 2 launch). Unset / unknown values select kHcWmmaExactDefaultMode.
// [P14b] Default 0: mode 2 broke [hc_t1_6j] / T = 0 spec parity and mode 0 (SIMT vec16, rows_exact across all T) was
// measured faster; modes 1 / 2 stay opt-in. Read once and cached (the launch sequence is a pure function of the static
// config + T: HipGraph-invariant).
constexpr int kHcWmmaExactDefaultMode = 0;
int hc_wmma_exact_mode() noexcept {
    const int ov = g_hc_wmma_exact_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov;
    static const int mode = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_WMMA_EXACT");
        if (e == nullptr) return kHcWmmaExactDefaultMode;
        const std::string_view v(e);
        if (v == "0") return 0;
        if (v == "1") return 1;
        if (v == "2") return 2;
        return kHcWmmaExactDefaultMode;
    }();
    return mode;
}
bool hc_wmma_exact_on() noexcept { return hc_wmma_exact_mode() != 0; }

// P13-W3 scratch (partials of the 16 K-splits), carved from the Class X w32 scratch region (hc_w32_scratch_offset):
// 16 * T * 256 * 4 B + 16 * T * 4 * 4 B = 16.25 KiB * T <= 17 KiB * T (hc_w32_scratch_bytes) at every T.
constexpr uint32_t kXwSplits = 16u;
constexpr uint64_t xw_part_bytes(uint32_t T, uint32_t R) noexcept {
    return q4_align256(uint64_t(kXwSplits) * T * R * 4u);
}
constexpr uint64_t xw_part_inj_bytes(uint32_t T) noexcept { return q4_align256(uint64_t(kXwSplits) * T * 4u * 4u); }

// True when the P13-W3 WMMA sequence applies to (w, h, x_out, T): production geometry (hc 4, H 2048, lowrank 256),
// INT8 shadows (+ w_inj when with_inj) present and 16 B aligned, 16 B aligned h / norm_w / x_out, T in [1, 65535] in
// mode 1 / [2, 65535] in mode 2 (16-token groups: within the WMMA range a row is bit-identical for every T; the fused
// write + read and the Class F-i8 route add their own T <= 16 bounds). Pure function of static config + view
// properties + T, so every dispatcher that asks agrees (HipGraph-invariant).
bool hc_wmma_x_supported(const HcWeights& w, const DeviceView& h, const DeviceView& x_out, uint32_t T,
                         bool with_inj) noexcept {
    const int mode = hc_wmma_exact_mode();
    if (mode == 0 || T == 0u || T > 65535u) return false;
    if (mode == 2 && T < 2u) return false;  // [P14-W2] default: T == 1 keeps the fused SIMT path
    if (w.hc != 4u || w.hidden != 2048u || w.lowrank != 256u) return false;
    constexpr uint64_t K = 8192u, R = 256u;
    if (!fits(w.w_down_i8, R * K) || !aligned16(w.w_down_i8) || !fits(w.w_down_s, R * 4u)) return false;
    if (!fits(w.w_up_i8, K * R) || !aligned16(w.w_up_i8) || !fits(w.w_up_s, K * 4u) || !aligned16(w.w_up_s)) {
        return false;
    }
    if (with_inj && (!fits(w.w_inj, 4u * K * 2u) || !aligned16(w.w_inj))) return false;
    return aligned16(h) && aligned16(w.norm_w) && aligned16(x_out);
}

// ---------------------------------------------------------------------------------------------------------
// [P16-W7] MAGNETO_Q4_HC_MT_WMMA (default 0, opt-in; "1" enables; read once and cached): exact (hi, lo) BF16 WMMA decode
// collapse for M = T = 5..16 (see the kernel block "k_hc_down_x_i8_mt_wmma_p1" below and qwen4_kernels.hpp). Precedence:
// the explicit WMMA-exact modes (MAGNETO_Q4_HC_WMMA_EXACT = 1 / 2) and the native int8_w32 path
// (MAGNETO_Q4_HC_INT8_DIRECT = 1) win; M = 1..4 and M >= 17 never take this path.
// ---------------------------------------------------------------------------------------------------------
std::atomic<int> g_hc_mt_wmma_override{-1};

// Split-K of the MT_WMMA down and its F32 partial scratch [splits, T, 256] (8 KiB * T <= the 17 KiB * T w32 scratch region at
// hc_w32_scratch_offset(T), where the partials live).
constexpr uint32_t kMtSplits = 8u;
constexpr uint64_t mt_part_bytes(uint32_t T) noexcept { return uint64_t(kMtSplits) * T * 256u * sizeof(float); }

bool hc_mt_wmma_on() noexcept {
    const int ov = g_hc_mt_wmma_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_MT_WMMA");
        return e != nullptr && std::string_view(e) == "1";
    }();
    return enabled;
}

bool hc_w32_native(const HcWeights& w, const DeviceView& h, bool with_inj) noexcept;  // defined below

// True when the MT_WMMA sequence applies to (w, h, x_out, T): knob on, T in [5, 16], production geometry (hc 4, H 2048, lowrank 256),
// per-row INT8 shadows present / sized / 16 B aligned (w_down_s only sized), w_inj sized + aligned when with_inj, 16 B aligned
// h / norm_w / x_out, and neither the explicit WMMA-exact modes nor the native int8_w32 path apply. Pure function of static config +
// view properties + T, so every dispatcher that asks agrees (HipGraph-invariant).
bool hc_mt_wmma_supported(const HcWeights& w, const DeviceView& h, const DeviceView& x_out, uint32_t T,
                          bool with_inj) noexcept {
    if (!hc_mt_wmma_on()) return false;
    if (T < 5u || T > 16u) return false;
    if (hc_wmma_exact_on() || hc_wmma_x_supported(w, h, x_out, T, with_inj) || hc_w32_native(w, h, with_inj)) return false;
    if (w.hc != 4u || w.hidden != 2048u || w.lowrank != 256u) return false;
    constexpr uint64_t K = 8192u, R = 256u;
    if (w.w_down_i8.dev_ptr == nullptr || w.w_down_s.dev_ptr == nullptr || w.w_up_i8.dev_ptr == nullptr ||
        w.w_up_s.dev_ptr == nullptr) {
        return false;
    }
    if (!fits(w.w_down_i8, R * K) || !aligned16(w.w_down_i8) || !fits(w.w_down_s, R * 4u)) return false;
    if (!fits(w.w_up_i8, K * R) || !aligned16(w.w_up_i8) || !fits(w.w_up_s, K * 4u) || !aligned16(w.w_up_s)) return false;
    if (with_inj && (!fits(w.w_inj, 4u * K * 2u) || !aligned16(w.w_inj))) return false;
    return fits(w.norm_w, K * 2u) && aligned16(h) && aligned16(w.norm_w) && aligned16(x_out);
}

// Defined with the kernels below: hn F32 [T, 8192] -> k_hc_down_x_i8_mt_wmma_p1 -> k_hc_down_x_i8_mt_wmma_p2 -> k_hc_up_mix_x_i8_mt_wmma.
// `inj` != nullptr also computes the new gains (written directly by the p1 inj blocks). part: kMtSplits * T * 256 F32 of scratch (no
// done counter / atomics). dws F32 [T, 256].
Status hc_mt_wmma_launch(hipStream_t st, const HcWeights& w, const float* hn, float* dws, float* inj, float* part,
                         uint16_t* x_out, uint32_t T);

// Defined with the kernels below: p1 (+ fused p2) -> up + mix from an F32 hn [T, 8192]. `inj` != nullptr also computes
// the new gains (W_inj block, 2 * sigmoid). part / part_inj: xw_part_bytes / xw_part_inj_bytes of scratch. dws F32
// [T, 256]. done: the [P14-W2] U32 [kHcDoneSlots] counter slice that directly follows part_inj in the workspace; it must
// be all-zero when p1 starts (zeroed by the norm launch that precedes p1 -- launch_norm_w32 / k_hc_write_norm_x with
// `done`), and the elected p1 blocks leave it all-zero again.
Status hc_wmma_x_launch(hipStream_t st, const HcWeights& w, const float* hn, float* dws, float* inj, float* part,
                        float* part_inj, uint32_t* done, uint16_t* x_out, uint32_t T);

// Class X layout of the WMMA-exact scratch inside hc_workspace_bytes(): partials, inj partials, done slice, carved from
// the w32 scratch offset (hc_w32_scratch_bytes(T) >= part + part_inj for every T; the done slice is covered by the
// kQ4HcDoneBytes added to hc_workspace_bytes).
struct XwLayout {
    uint64_t part, part_inj, done, end;
};
XwLayout xw_layout_x(uint32_t T, uint32_t H, uint32_t S, uint32_t R) noexcept {
    XwLayout l;
    l.part     = hc_w32_scratch_offset(T, H, S, R);
    l.part_inj = l.part + xw_part_bytes(T, R);
    l.done     = l.part_inj + xw_part_inj_bytes(T);
    l.end      = l.done + kQ4HcDoneBytes;
    return l;
}

// ---------------------------------------------------------------------------------------------------------
// [P17-W3] MAGNETO_Q4_HC_DEC_WMMA_P17 (default 1; "0" disables): T = 5..16 INT8 WMMA decode / verify down (+ W_inj) and up + mix
// for launch_down_x_i8 / launch_up_mix_x_i8<4>, placed ABOVE the W15 dispatch (0 falls through to W15 / W12 / W10 byte for byte).
//   down p1  k_hc_down_wmma_i8_bm16_p17   64 WGs (4 row groups x 16 K splits) + 16 W_inj WGs: per-(token, 128-chunk) INT8 hn,
//                                         iu8 WMMA, F32 split partials -> part (xw_layout_x scratch, NO counters / atomics)
//   down p2  k_hc_down_reduce_p17         ascending-split sum -> silu / 2 sigmoid epilogues (dws, inj)
//   up + mix k_hc_up_mix_wmma_i8_bm16_p17 64 WGs x 32 hidden columns x 4 streams, per-(token, 64-chunk) INT8 dws
// Every per-row quantity (scale, INT8 values, integer dot, chunk / split / reduce order, epilogue) depends on that row alone and
// the grid / tile structure is identical for every T in 5..16 (token tiles are zero padded to 16): rows_exact + permutation
// invariant, bit for bit. [P17-W3] MAGNETO_Q4_HC_PF_W3_P17 (default 1; "0" disables): bm64 Class F down weight prefetch.
// Read once and cached; the test overrides win. Launch counters are host-side enqueue counts (a captured graph counts once).
// ---------------------------------------------------------------------------------------------------------
std::atomic<int>      g_hc_dec_wmma_p17_override{-1};
std::atomic<uint64_t> g_hc_dec_wmma_p17_down_launches{0u};
std::atomic<uint64_t> g_hc_dec_wmma_p17_up_launches{0u};
std::atomic<int>      g_hc_pf_w3_p17_override{-1};
std::atomic<uint64_t> g_hc_pf_w3_p17_launches{0u};

bool hc_dec_wmma_p17_on() noexcept {
    // Pruned to opt-in default 0 in Wave 3: T=5..16 INT8 WMMA diverged from T=1 SIMT (broke T=0 parity, regressed 5.00bpw KL21 & TP=2 df lru).
    const int ov = g_hc_dec_wmma_p17_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_DEC_WMMA_P17");
        return e != nullptr && std::string_view(e) == "1";
    }();
    return enabled;
}

bool hc_pf_w3_p17_on() noexcept {
    // [P17-W3] Removed kPf instantiations: baseline bm64_w16 already uses 238/256 VGPRs so weight-prefetch exceeded 256 VGPRs (PRIV=32).
    const int ov = g_hc_pf_w3_p17_override.load(std::memory_order_relaxed);
    if (ov > 0) return true;
    return false;
}

constexpr uint32_t kP17Splits = 16u;  // == kXwSplits: the xw_layout_x partial region holds exactly these splits
static_assert(kP17Splits == kXwSplits, "P17 split-K partials live in the P13-W3 xw_layout_x region");

// Production Class X geometry of the P17 decode kernels (pure function of static config + views + T: HipGraph-invariant).
bool hc_dec_p17_geom(const HcWeights& w, uint32_t T) noexcept {
    if (T < 5u || T > 16u || w.hc != 4u || w.hidden != 2048u || w.lowrank != 256u) return false;
    constexpr uint64_t K = 8192u, R = 256u;
    return fits(w.w_down_i8, R * K) && aligned16(w.w_down_i8) && fits(w.w_down_s, R * 4u) && fits(w.w_up_i8, K * R) &&
           aligned16(w.w_up_i8) && fits(w.w_up_s, K * 4u);
}

// Scratch for the P17 split-K partials (nullptr = P17 down unavailable here -> the callers keep the W15 / W10 dispatch).
float* hc_dec_p17_scratch(const DeviceView& workspace, uint32_t T) noexcept {
    if (!hc_dec_wmma_p17_on() || T < 5u || T > 16u || workspace.dev_ptr == nullptr) return nullptr;
    const XwLayout xl = xw_layout_x(T, 2048u, 4u, 256u);
    if (!fits(workspace, xl.part_inj + xw_part_inj_bytes(T))) return nullptr;
    return reinterpret_cast<float*>(static_cast<uint8_t*>(workspace.dev_ptr) + xl.part);
}

// Defined with the kernels below (they need the WMMA helpers). false = not applicable, nothing enqueued.
bool hc_dec_p17_down_try(hipStream_t st, const float* hn, const HcWeights& w, float* dws, float* inj, uint32_t T,
                         uint32_t K, float* part);
bool hc_dec_p17_up_try(hipStream_t st, const float* hn, const float* dws, const HcWeights& w, uint16_t* x_out, uint32_t T);

// ---------------------------------------------------------------------------------------------------------
// [P20-W1] MAGNETO_Q4_HC_DOWN_WMMA_P20 / MAGNETO_Q4_HC_UP_WMMA_P20 (default 1; "0" disables; read once and cached, the
// qwen4_mhc_set_{down,up}_wmma_p20_override_for_test hooks win): T = 1..16 rows_exact INT8 (iu8) WMMA decode / verify down (+ W_inj)
// and up + mix, replacing the SIMT vec16 dispatch (k_hc_norm_down_x_i8_t1_vec16 / k_hc_norm_down_x_i8_mt_vec16 /
// k_hc_down_x_i8_wide_vec16<4> / _p18 / _w15 and k_hc_up_mix_x_i8_rd4_vec16 / _rd16_vec16_w10 / _lds_p18 / _w15).
//   down p1 k_hc_down_x_wmma_i8_p20  64 W_down WGs (4 row groups x 16 K splits of 512) + 4 T single-(row, token) W_inj WGs: hn
//                                     quantized per (token, 128-chunk) to INT8 exactly as the KL21-verified prefill
//                                     k_hc_norm_down_wmma_i8_bm64_w16 does, iu8 WMMA, F32 split partials -> xw_layout_x(T).part;
//                                     inj = the legacy SIMT W_inj arithmetic verbatim (F32 hn, 0-bit-diff vs the vec16 dispatch).
//   down p2 k_hc_down_reduce_p20     ascending 16-split sum -> silu_f32((sum * w_down_s) / hc) -> dws.
//   up      k_hc_up_mix_x_wmma_i8_p20 128 WGs x 4 waves (16 hidden columns x 4 streams per WG): dws quantized per token row (one
//                                     scale, as the prefill k_hc_up_mix_wmma_i8_bm64_w16) in LDS, 16 iu8 WMMAs (exact int32 dot),
//                                     u = float(dot) * (d_scale * w_up_s), sigmoid_f32, fmaf-fold of the 4 streams vs hn, bf16(acc / 4).
// Every per-token quantity (scales, INT8 values, integer dots, chunk / split order, epilogues) depends on that token alone and the
// grid / tile structure is the same for every T in 1..16 (token tiles zero padded to 16): T = 1 == row t of T = 2..16, bit for bit.
// Routing (one pure predicate per knob, so EVERY Class X entry point agrees): when the down predicate holds, hc_collapse skips the
// fused SIMT norm + down kernels (use_fused_t1 / use_fused_mt) and runs the standalone norm -> launch_down_x_i8, the legacy fused
// write + read mode 2 behaves like mode 1, and launch_down_x_i8 / launch_up_mix_x_i8<4> take the P20 kernels first. Precedence:
// explicitly opted-in experimental paths win (WMMA_EXACT modes, MT_WMMA, DEC_WMMA_P17, DU_64WG_P17, native int8_w32), as do the opt-in
// legacy decode knobs (DEC_W15 / DEC_W12 / UP_P18 on) and ANY explicit test override of DEC_W10 / DEC_W12 / DEC_W15 / DOWN_P18 / UP_P18
// (hc_p20_legacy_decode_pinned); any legacy default knob switched off (T1_VEC16 / X_MTILE / MT_OPT) also keeps the legacy kernels.
// No counters / atomics: the down hand-off is
// a second launch (the mHC workspace cannot hold a self-resetting counter: TP = 2 read_from_hn never zeroes the done slice).
// Launch counters are host-side enqueue counts (a HipGraph capture counts once, replays never).
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kP20MaxTokens = 16u;
static_assert(kP20MaxTokens == kXTokens, "P20 covers one Class X token group");

std::atomic<int>      g_hc_down_wmma_p20_override{-1};
std::atomic<int>      g_hc_up_wmma_p20_override{-1};
std::atomic<uint64_t> g_hc_down_wmma_p20_launches{0u};
std::atomic<uint64_t> g_hc_up_wmma_p20_launches{0u};

bool hc_down_wmma_p20_on() noexcept {
    const int ov = g_hc_down_wmma_p20_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_DOWN_WMMA_P20");
        return e != nullptr && std::string_view(e) == "1";  // [P20 pruned: -4 tok/s + KL drift] opt-in only ("1" enables)
    }();
    return enabled;
}

bool hc_up_wmma_p20_on() noexcept {
    const int ov = g_hc_up_wmma_p20_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_UP_WMMA_P20");
        return e != nullptr && std::string_view(e) == "1";  // [P20 pruned: -79 tok/s DFlash lru] opt-in only ("1" enables)
    }();
    return enabled;
}

// Defined with the kernels below (they need knobs / helpers defined later in this TU).
//   hc_p20_down_applies / hc_p20_up_applies: pure functions of the cached knobs + weight views + T (HipGraph-invariant).
//   hc_p20_down_scratch: the split-K partial region (xw_layout_x(T).part) of `workspace`, nullptr = P20 down does not apply here.
//   hc_p20_down_try / hc_p20_up_try: false = not applicable, nothing enqueued.
bool   hc_p20_down_applies(const HcWeights& w, uint32_t T, bool with_inj) noexcept;
bool   hc_p20_up_applies(const HcWeights& w, uint32_t T) noexcept;
float* hc_p20_down_scratch(const HcWeights& w, const DeviceView& workspace, uint32_t T, bool with_inj) noexcept;
bool   hc_p20_down_try(hipStream_t st, const float* hn, const HcWeights& w, float* dws, float* inj, uint32_t T, uint32_t K,
                       float* part);
bool   hc_p20_up_try(hipStream_t st, const float* hn, const float* dws, const HcWeights& w, uint16_t* x_out, uint32_t T);

// [P24] MAGNETO_Q4_MHC_DEC_I8_P24 (qwen4_mhc.hpp; defined with the kernels below, after the P20 block):
//   hc_p24_dec_applies: pure function of the cached knob / test overrides + weight views + T (HipGraph-invariant); ONE predicate for
//     the down and the up of every T = 1..16, so T = 1 and every row of T = 2..16 always take the same (P24 or legacy) arithmetic.
//   hc_p24_down_try / hc_p24_up_try: false = not applicable, nothing enqueued.
bool hc_p24_dec_applies(const HcWeights& w, uint32_t T, bool with_inj) noexcept;
bool hc_p24_down_try(hipStream_t st, const float* hn, const HcWeights& w, float* dws, float* inj, uint32_t T, uint32_t K);
bool hc_p24_up_try(hipStream_t st, const float* hn, const float* dws, const HcWeights& w, uint16_t* x_out, uint32_t T);

// [P25] MAGNETO_Q4_MHC_CU_P25 & MAGNETO_Q4_HC_WN_DOWN_P25 (defined after the P24 block so all legacy overrides are in scope).
bool   hc_p25_cu_down_try(hipStream_t st, const float* hn, const HcWeights& w, const uint16_t* wi, float* dws, float* inj,
                          uint32_t T, uint32_t K, uint32_t rows);
bool   hc_p25_cu_up_try(hipStream_t st, const float* hn, const float* dws, const HcWeights& w, uint16_t* x_out, uint32_t T);
bool   hc_p25_wn_down_applies(const HcWeights& w, uint32_t T, bool force_override_check = true) noexcept;
Status hc_p25_wn_down_launch(hipStream_t st, const HcWeights& w, uint16_t* hp, const void* yp, Q4DType y_dtype, float* ip,
                             const uint16_t* nwp, uint16_t* h_new, float* hnw, const int8_t* wdi, const float* wds,
                             const uint16_t* wi, float* dws, float* inj_new, uint16_t* xo, uint32_t T, float eps);

// MAGNETO_Q4_HC_T1_VEC16 (default 1): uint4 (16B) coalesced mHC T == 1 norm+down and up+mix kernels, plus matching
// T >= 2 vec16 reduction order for 0-bit-diff rows_exact (0 = legacy/multi).
bool hc_t1_vec16_enabled() noexcept {
    const int ov = g_hc_t1_vec16_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_T1_VEC16");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

// MAGNETO_Q4_HC_X_MTILE (default 1): 4-token register-tiled vec16 mHC down/up_mix for T >= 2 (0-bit-diff vs T == 1).
bool hc_x_mtile_enabled() noexcept {
    const int ov = g_hc_x_mtile_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_X_MTILE");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

// [P15-W2] MAGNETO_Q4_HC_MT8 (default 1; "0" = the pre-P15 mt kernels): within the vec16 mtile dispatch (hc == 4,
// lowrank % 4 == 0), T >= 2 down runs k_hc_down_x_i8_mt8_vec16 (kHcMt8TB-token register batches), the plain collapse at
// T = 2..16 fuses its norm into it (k_hc_norm_down_x_i8_mt_vec16, one launch fewer), and up + mix runs
// k_hc_up_mix_x_i8_mt_lds4_vec16 (4 KiB dws stage). All 0-bit-diff vs the mode-0 kernels. Read once and cached.
std::atomic<int> g_hc_mt8_override{-1};

bool hc_mt8_on() noexcept {
    const int ov = g_hc_mt8_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_MT8");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

// [P15-W2b] MAGNETO_Q4_HC_MT_OPT (default 1; "0" = the stage-1 P15-W2 kernels): k_hc_down_x_i8_opt_vec16 (T = 2..16
// down), k_hc_up_mix_x_i8_rd4_vec16 (T = 1..16 up + mix) and the early norm_w load of k_hc_write_norm_x. All 0-bit-diff
// vs MT_OPT = 0. Read once and cached (HipGraph-invariant).
std::atomic<int> g_hc_mt_opt_override{-1};

bool hc_mt_opt_on() noexcept {
    const int ov = g_hc_mt_opt_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_MT_OPT");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

// [P16-W6] MAGNETO_Q4_HC_MT_WIDE (default 1; "0" = the MT_OPT kernels): T = 5..16 down runs k_hc_down_x_i8_wide_vec16 and
// T = 5..16 up + mix runs k_hc_up_mix_x_i8_rd16_vec16 (both 0-bit-diff vs the MT_OPT kernels). Read once and cached.
std::atomic<int> g_hc_mt_wide_override{-1};

bool hc_mt_wide_on() noexcept {
    const int ov = g_hc_mt_wide_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_MT_WIDE");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

// Rows per workgroup of k_hc_down_x_i8_opt_vec16: the largest of 16 / 8 / 4 dividing lowrank whose grid
// (lowrank / rpb + 1 inj block) x gy still has >= kHcOptMinBlocks workgroups, else 2 (lowrank is even on this path).
// Larger rpb = fewer hn re-reads (each workgroup streams its tile's hn once for all rpb rows).
uint32_t hc_opt_down_rpb(uint32_t lowrank, uint32_t gy) noexcept {
    for (uint32_t rpb = kHcOptMaxRpb; rpb > 2u; rpb >>= 1) {
        if (lowrank % rpb == 0u && (uint64_t(lowrank / rpb) + 1u) * gy >= kHcOptMinBlocks) return rpb;
    }
    return 2u;
}

template <uint32_t NIT>
void launch_down_x_i8(hipStream_t st, const float* hn, const HcWeights& w, const uint16_t* wi, float* dws, float* inj,
                      uint32_t T, uint32_t K, uint32_t rows, float* p17_part = nullptr, float* p20_part = nullptr) {
    // [P24] T = 1..16 INT8 sdot4 (T == 1) / iu8 WMMA (T >= 2) down (+ the legacy F32 W_inj), rows_exact across T; never applies while
    // P20 / P17 (or any other opted-in experimental decode path) is on, so the order against the tries below does not matter.
    if (hc_p24_down_try(st, hn, w, dws, inj, T, K)) return;
    // [P20-W1] T = 1..16 rows_exact INT8 WMMA down (+ W_inj); p20_part = hc_p20_down_scratch (nullptr: P20 down off here). The P20
    // predicate is false while DEC_WMMA_P17 is on, so at most one of the two WMMA paths can apply.
    if (p20_part != nullptr && hc_p20_down_try(st, hn, w, dws, inj, T, K, p20_part)) return;
    // [P17-W3] T = 5..16 INT8 WMMA split-K down (+ W_inj) above W15; p17_part = xw_layout_x scratch (nullptr: not available).
    if (T >= 5u && T <= 16u && hc_dec_p17_down_try(st, hn, w, dws, inj, T, K, p17_part)) return;
    // [P25] CU-scaled Class X SIMT down (+ strided W_inj) for T = 2..16 (0-bit-diff vs baseline vec16).
    if (hc_p25_cu_down_try(st, hn, w, wi, dws, inj, T, K, rows)) return;
    const auto* wdi       = static_cast<const int8_t*>(w.w_down_i8.dev_ptr);
    const auto* wds       = static_cast<const float*>(w.w_down_s.dev_ptr);
    const bool  use_vec16 = (K == 8192u && (w.lowrank & 1u) == 0u && aligned16(w.w_down_i8) && hc_t1_vec16_enabled());
    if (use_vec16) {
        const uint32_t tg = (T + kXTokens - 1u) / kXTokens;
        const uint32_t gx = detail::moe_grid_avoid_stall(tg, (rows + kXDownRows - 1u) / kXDownRows, kWaves);
        if (T == 1u) {
            // [P14-W2] T == 1: the token-loop-free twin (0-bit-diff vs k_hc_down_x_i8_vec16 at T == 1).
            hipLaunchKernelGGL(k_hc_down_x_i8_t1_vec16, dim3(gx), dim3(kThreads), 0, st, hn, wdi, wds, wi, dws, inj,
                               w.hc, w.lowrank, rows);
        } else if (T >= 2u && hc_x_mtile_enabled()) {
            // [P14b] 4 rows per WG (half the hn re-reads) when a WG can never mix W_down and W_inj rows.
            if ((w.lowrank & 3u) == 0u) {
                const uint32_t gx4 = detail::moe_grid_avoid_stall(tg, (rows + 3u) / 4u, kWaves);
                if (w.hc == 4u && T <= kXTokens && hc_mt_opt_on() && rows == w.lowrank + (inj != nullptr ? 4u : 0u) &&
                    aligned16(w.w_inj)) {
                    if (T >= 2u && T <= kW15Tokens && q4_hc_mt_wide_enabled() && hc_dec_w10_on() && hc_dec_w15_on() &&
                        (inj == nullptr || w.lowrank / 4u >= w.hc)) {
                        // [P16-W15] T = 2..16 in ONE 64-WG sweep (lowrank / 4 WGs; WGs 0..hc-1 also take one W_inj row): W_down
                        // read once for all T (W10 at T = 9..16: twice, 130 WGs incl. a 2-WG inj tail wave). 0-bit-diff vs
                        // k_hc_down_x_i8_wide_vec16<4u> / _w12 / k_hc_down_x_i8_opt_vec16.
                        const uint32_t gxw = detail::moe_grid_avoid_stall(1u, w.lowrank / 4u, kWaves);
                        hipLaunchKernelGGL(k_hc_down_x_i8_wide16_w15, dim3(gxw, 1u), dim3(kThreads), 0, st, hn, wdi, wds,
                                           wi, dws, inj, T, w.hc, w.lowrank);
                        g_hc_dec_w15_down_launches.fetch_add(1u, std::memory_order_relaxed);
                    } else if (T >= 2u && T <= kWideTokens && q4_hc_mt_wide_enabled() && hc_dec_w10_on() &&
                               hc_dec_w12_on() && (inj == nullptr || w.lowrank / 4u >= w.hc)) {
                        // [P16-W12] lowrank / 4 WGs (64 at lowrank = 256: one residency wave, W_down read once); WGs 0..hc-1
                        // also take one W_inj row each. 0-bit-diff vs k_hc_down_x_i8_wide_vec16<4u> / k_hc_down_x_i8_opt_vec16.
                        const uint32_t gxw = detail::moe_grid_avoid_stall(1u, w.lowrank / 4u, kWaves);
                        hipLaunchKernelGGL(k_hc_down_x_i8_wide_vec16_w12, dim3(gxw, 1u), dim3(kThreads), 0, st, hn, wdi,
                                           wds, wi, dws, inj, T, w.hc, w.lowrank);
                    } else if (T >= 5u && q4_hc_mt_wide_enabled()) {
                        // [P16-W6] weight-stationary 8-token groups: T <= 8 -> 2 rows / WG, W_down read once; T <= 16 -> 4 rows /
                        // WG, W_down read twice (opt: ceil(T / 2) x). 0-bit-diff vs k_hc_down_x_i8_opt_vec16.
                        if (T <= kWideTokens && hc_dec_w10_on()) {
                            // [P16-W10] 4 rows / WG (65 WGs at lowrank = 256 + inj: one residency wave, half the hn L2 traffic
                            // of <2u>'s 130 WGs); lowrank % 4 == 0 is the enclosing branch's guard. 0-bit-diff vs <2u>.
                            if (hc_down_p18_on() && (inj == nullptr || w.lowrank / 4u + w.hc <= kP18CoresidentWgs)) {
                                // [P18-W4] lowrank / 4 W_down WGs + hc single-row W_inj WGs (<= 128 co-resident at 2 WG / CU):
                                // one residency wave, W_inj in 4 parallel WGs instead of one 4-row WG. 0-bit-diff vs <4u>.
                                const uint32_t nbp = w.lowrank / 4u + (inj != nullptr ? w.hc : 0u);
                                if (hc_dec_occ_p21_on()) {
                                    // [P21] same slot / grid / block, register-lean body (0-bit-diff); the P18 counter still
                                    // counts the slot.
                                    hipLaunchKernelGGL(k_hc_down_x_i8_wide_p21, dim3(nbp, 1u), dim3(kThreads), 0, st, hn,
                                                       wdi, wds, wi, dws, inj, T, w.hc, w.lowrank);
                                    g_mhc_dec_occ_p21_down_launches.fetch_add(1u, std::memory_order_relaxed);
                                } else {
                                    hipLaunchKernelGGL(k_hc_down_x_i8_wide_p18, dim3(nbp, 1u), dim3(kThreads), 0, st, hn,
                                                       wdi, wds, wi, dws, inj, T, w.hc, w.lowrank);
                                }
                                g_hc_down_p18_launches.fetch_add(1u, std::memory_order_relaxed);
                            } else {
                                const uint32_t gxw = detail::moe_grid_avoid_stall(1u, (rows + 3u) / 4u, kWaves);
                                hipLaunchKernelGGL((k_hc_down_x_i8_wide_vec16<4u>), dim3(gxw, 1u), dim3(kThreads), 0, st, hn,
                                                   wdi, wds, wi, dws, inj, T, w.hc, w.lowrank, rows);
                            }
                        } else if (T <= kWideTokens) {
                            const uint32_t gxw = detail::moe_grid_avoid_stall(1u, (rows + 1u) / 2u, kWaves);
                            hipLaunchKernelGGL((k_hc_down_x_i8_wide_vec16<2u>), dim3(gxw, 1u), dim3(kThreads), 0, st, hn,
                                               wdi, wds, wi, dws, inj, T, w.hc, w.lowrank, rows);
                        } else if (hc_dec_fast_p22_fits(w, T, inj != nullptr)) {
                            // [P22] T = 9..16: the P18 W_down body per 8-token group, grid (lowrank / 4, 2) = 128 WGs (one
                            // residency wave), W_inj (row, token) dots spread one per WG (no serial W_inj tail WG). 0-bit-diff
                            // vs the wide_vec16<4u> launch below.
                            const uint32_t gy = (T + kWideTokens - 1u) / kWideTokens;
                            hipLaunchKernelGGL(k_hc_down_x_i8_wide_p22, dim3(w.lowrank / 4u, gy), dim3(kThreads), 0, st, hn,
                                               wdi, wds, wi, dws, inj, T, w.hc, w.lowrank);
                            g_mhc_dec_fast_p22_launches.fetch_add(1u, std::memory_order_relaxed);
                        } else {
                            const uint32_t gxw = detail::moe_grid_avoid_stall(2u, (rows + 3u) / 4u, kWaves);
                            hipLaunchKernelGGL((k_hc_down_x_i8_wide_vec16<4u>), dim3(gxw, 2u), dim3(kThreads), 0, st, hn,
                                               wdi, wds, wi, dws, inj, T, w.hc, w.lowrank, rows);
                        }
                    } else if (T >= 2u && T <= 4u && q4_hc_mt_wide_enabled() && hc_dec_fast_p22_fits(w, T, inj != nullptr)) {
                        // [P22] T = 2..4 (c = 2..4 decode, short verify): ONE 64-WG sweep (W_down read once; opt_vec16 reads it
                        // ceil(T / 2) times at T = 3..4 and runs the 4 W_inj rows in one serial WG). Per (row, token) the
                        // opt_vec16 chain verbatim (dot16_i8 k16 0 -> 1 / dot8 j 0..3 from 0.0f, wave32_sum, ascending
                        // merge, same epilogue) => 0-bit-diff. Does not touch the P18 counter.
                        hipLaunchKernelGGL(k_hc_down_x_i8_wide_p22, dim3(w.lowrank / 4u, 1u), dim3(kThreads), 0, st, hn, wdi,
                                           wds, wi, dws, inj, T, w.hc, w.lowrank);
                        g_mhc_dec_fast_p22_launches.fetch_add(1u, std::memory_order_relaxed);
                    } else {
                        // [P15-W2b] activation-stationary 2-token tiles, rpb rows / WG, grid grows with T (0-bit-diff vs
                        // k_hc_down_x_i8_mt8_vec16 / k_hc_down_x_i8_vec16_mt<4>).
                        const uint32_t gy  = (T + kHcOptTpb - 1u) / kHcOptTpb;
                        const uint32_t rpb = hc_opt_down_rpb(w.lowrank, gy);
                        const uint32_t gxo = detail::moe_grid_avoid_stall(
                            gy, w.lowrank / rpb + (inj != nullptr ? 1u : 0u), kWaves);
                        hipLaunchKernelGGL(k_hc_down_x_i8_opt_vec16, dim3(gxo, gy), dim3(kThreads), 0, st, hn, wdi, wds,
                                           wi, dws, inj, T, w.lowrank, rpb);
                    }
                } else if (w.hc == 4u && hc_mt8_on()) {
                    // [P15-W2] kHcMt8TB-token register batches (0-bit-diff vs k_hc_down_x_i8_vec16_mt<4>).
                    hipLaunchKernelGGL(k_hc_down_x_i8_mt8_vec16, dim3(gx4, tg), dim3(kThreads), 0, st, hn, wdi, wds,
                                       wi, dws, inj, T, w.lowrank, rows);
                } else {
                    hipLaunchKernelGGL((k_hc_down_x_i8_vec16_mt<4u>), dim3(gx4, tg), dim3(kThreads), 0, st, hn, wdi,
                                       wds, wi, dws, inj, T, w.hc, w.lowrank, rows);
                }
            } else {
                hipLaunchKernelGGL((k_hc_down_x_i8_vec16_mt<2u>), dim3(gx, tg), dim3(kThreads), 0, st, hn, wdi, wds,
                                   wi, dws, inj, T, w.hc, w.lowrank, rows);
            }
        } else {
            hipLaunchKernelGGL(k_hc_down_x_i8_vec16, dim3(gx, tg), dim3(kThreads), 0, st, hn, wdi, wds, wi, dws, inj,
                               T, w.hc, w.lowrank, rows);
        }
        return;
    }
    if (T == 1u) {
        const uint32_t g1 = detail::moe_grid_avoid_stall(1u, rows, kWaves);
        if (K == NIT * 2048u) {
            hipLaunchKernelGGL((k_hc_down_x_i8_t1<NIT, true>), dim3(g1), dim3(kThreads), 0, st, hn, wdi, wds, wi, dws,
                               inj, K, w.hc, w.lowrank, rows);
        } else {
            hipLaunchKernelGGL((k_hc_down_x_i8_t1<NIT, false>), dim3(g1), dim3(kThreads), 0, st, hn, wdi, wds, wi,
                               dws, inj, K, w.hc, w.lowrank, rows);
        }
        return;
    }
    const uint32_t tg = (T + kXTokens - 1u) / kXTokens;
    const uint32_t gx = detail::moe_grid_avoid_stall(tg, (rows + kXDownRows - 1u) / kXDownRows, kWaves);
    if (K == NIT * 2048u) {
        hipLaunchKernelGGL((k_hc_down_x_i8<NIT, true>), dim3(gx, tg), dim3(kThreads), 0, st, hn, wdi, wds, wi, dws,
                           inj, T, K, w.hc, w.lowrank, rows);
    } else {
        hipLaunchKernelGGL((k_hc_down_x_i8<NIT, false>), dim3(gx, tg), dim3(kThreads), 0, st, hn, wdi, wds, wi, dws,
                           inj, T, K, w.hc, w.lowrank, rows);
    }
}

template <uint32_t NS>
void launch_up_mix_x_i8(hipStream_t st, const float* hn, const float* dws, const HcWeights& w, uint16_t* x_out,
                        uint32_t T) {
    const auto* wui = static_cast<const int8_t*>(w.w_up_i8.dev_ptr);
    const auto* wus = static_cast<const float*>(w.w_up_s.dev_ptr);
    const bool  can_vec16 = (w.lowrank <= 256u && (w.lowrank & 15u) == 0u && aligned16(w.w_up_i8) &&
                            hc_t1_vec16_enabled());
    if constexpr (NS == 4u) {
        // [P24] T = 1..16 INT8 sdot4 (T == 1) / iu8 WMMA (T >= 2) up + mix, rows_exact across T (exclusive with P20 / P17).
        if (hc_p24_up_try(st, hn, dws, w, x_out, T)) return;
        // [P20-W1] T = 1..16 rows_exact INT8 WMMA up + mix (128 WGs, W_up read once); false while DEC_WMMA_P17 is on.
        if (hc_p20_up_try(st, hn, dws, w, x_out, T)) return;
        // [P17-W3] T = 5..16 INT8 WMMA up + mix above W15 (one 64-WG launch, W_up read once).
        if (T >= 5u && T <= 16u && hc_dec_p17_up_try(st, hn, dws, w, x_out, T)) return;
        // [P25] CU-scaled coalesced Class X SIMT up + mix for T = 2..16 (0-bit-diff vs baseline vec16).
        if (hc_p25_cu_up_try(st, hn, dws, w, x_out, T)) return;
        // [P15-W2b] T = 1..16 (T >= 2 only where the stage-1 dispatch would run the mtile kernels): register-direct
        // 4-token tiles of 8 columns, grid (H / 8, ceil(T / 4)), no LDS / barrier. 0-bit-diff vs
        // k_hc_up_mix_x_i8_t1_vec16<4> (T == 1) / k_hc_up_mix_x_i8_mt_lds4_vec16 / k_hc_up_mix_x_i8_mt_vec16<4>.
        if (can_vec16 && T <= kXTokens && (T == 1u || hc_x_mtile_enabled()) && hc_mt_opt_on() &&
            (reinterpret_cast<uintptr_t>(dws) & 15u) == 0u) {
            if (T >= 2u && q4_hc_mt_wide_enabled() && hc_dec_w10_on() && hc_dec_w15_on()) {
                // [P16-W15] T = 2..16 in ONE sweep with W_up pre-unpacked to exact BF16 pairs once per lane (the W10 / W12 batch
                // loop re-converted all 64 int8 weights in every batch). 0-bit-diff vs rd16_vec16_w10 / _w12 / rd4_vec16.
                const uint32_t gxw = detail::moe_grid_avoid_stall(1u, (w.hidden + 2u * kUpWaves - 1u) / (2u * kUpWaves),
                                                                  kUpWaves);
                if (w.lowrank == 256u) {
                    hipLaunchKernelGGL((k_hc_up_mix_x_i8_rd16_w15<true>), dim3(gxw), dim3(kUpThreads), 0, st, hn, dws, wui,
                                       wus, x_out, T, w.hidden, w.lowrank);
                } else {
                    hipLaunchKernelGGL((k_hc_up_mix_x_i8_rd16_w15<false>), dim3(gxw), dim3(kUpThreads), 0, st, hn, dws, wui,
                                       wus, x_out, T, w.hidden, w.lowrank);
                }
                g_hc_dec_w15_up_launches.fetch_add(1u, std::memory_order_relaxed);
                return;
            }
            if (T >= 2u && q4_hc_mt_wide_enabled() && hc_dec_w10_on() && hc_dec_w12_on()) {
                // [P16-W12] T = 2..16 in ONE sweep (W_up read once; T = 2..4 leaves rd4's 64-VGPR tile), T <= 8 with both
                // batches' hn hoisted and unrolled. 0-bit-diff vs rd16_vec16_w10 / rd4_vec16.
                const uint32_t gxw = detail::moe_grid_avoid_stall(1u, (w.hidden + 2u * kUpWaves - 1u) / (2u * kUpWaves),
                                                                  kUpWaves);
                const bool full = (w.lowrank == 256u);
                if (T <= 8u) {
                    if (full) {
                        hipLaunchKernelGGL((k_hc_up_mix_x_i8_rd16_vec16_w12<true, true>), dim3(gxw), dim3(kUpThreads), 0,
                                           st, hn, dws, wui, wus, x_out, T, w.hidden, w.lowrank);
                    } else {
                        hipLaunchKernelGGL((k_hc_up_mix_x_i8_rd16_vec16_w12<false, true>), dim3(gxw), dim3(kUpThreads), 0,
                                           st, hn, dws, wui, wus, x_out, T, w.hidden, w.lowrank);
                    }
                } else if (full) {
                    hipLaunchKernelGGL((k_hc_up_mix_x_i8_rd16_vec16_w12<true, false>), dim3(gxw), dim3(kUpThreads), 0, st,
                                       hn, dws, wui, wus, x_out, T, w.hidden, w.lowrank);
                } else {
                    hipLaunchKernelGGL((k_hc_up_mix_x_i8_rd16_vec16_w12<false, false>), dim3(gxw), dim3(kUpThreads), 0,
                                       st, hn, dws, wui, wus, x_out, T, w.hidden, w.lowrank);
                }
                return;
            }
            if (T >= 5u && q4_hc_mt_wide_enabled()) {
                // [P16-W6] ONE sweep over all <= 16 tokens, W_up read once (0-bit-diff vs rd4: the same 4-token batches).
                const uint32_t gxw = detail::moe_grid_avoid_stall(1u, (w.hidden + 2u * kUpWaves - 1u) / (2u * kUpWaves),
                                                                  kUpWaves);
                if (hc_dec_w10_on() && T <= 8u && w.lowrank == 256u && (w.hidden & 15u) == 0u && hc_up_p18_on()) {
                    // [P18-W4] T = 5..8: 8-wave WGs (16 columns, 2 WG / CU), the whole dws tile staged ONCE in LDS behind the W_up /
                    // scale / hn loads (8 KiB, one LDS-only barrier); the W10 / W12 batch body reads it from LDS. 0-bit-diff vs W10.
                    const uint32_t gxp = detail::moe_grid_avoid_stall(1u, (w.hidden + 15u) / 16u, 8u);
                    hipLaunchKernelGGL(k_hc_up_mix_x_i8_lds_p18, dim3(gxp), dim3(kThreads), 0, st, hn, dws, wui, wus, x_out,
                                       T, w.hidden, w.lowrank);
                    g_hc_up_p18_launches.fetch_add(1u, std::memory_order_relaxed);
                    return;
                }
                if (hc_dec_w10_on()) {
                    if (hc_dec_occ_p21_on()) {
                        // [P21] the W10 slot (same grid / block) with the register-lean twin; 0-bit-diff vs W10.
                        if (w.lowrank == 256u) {
                            hipLaunchKernelGGL((k_hc_up_mix_x_i8_rd16_vec16_p21<true>), dim3(gxw), dim3(kUpThreads), 0, st,
                                               hn, dws, wui, wus, x_out, T, w.hidden, w.lowrank);
                        } else {
                            hipLaunchKernelGGL((k_hc_up_mix_x_i8_rd16_vec16_p21<false>), dim3(gxw), dim3(kUpThreads), 0,
                                               st, hn, dws, wui, wus, x_out, T, w.hidden, w.lowrank);
                        }
                        g_mhc_dec_occ_p21_up_launches.fetch_add(1u, std::memory_order_relaxed);
                        return;
                    }
                    // [P16-W10] streamed 2-token dws windows (fewer VGPRs), lowrank == 256 specialization; 0-bit-diff.
                    if (w.lowrank == 256u) {
                        hipLaunchKernelGGL((k_hc_up_mix_x_i8_rd16_vec16_w10<true>), dim3(gxw), dim3(kUpThreads), 0, st, hn,
                                           dws, wui, wus, x_out, T, w.hidden, w.lowrank);
                    } else {
                        hipLaunchKernelGGL((k_hc_up_mix_x_i8_rd16_vec16_w10<false>), dim3(gxw), dim3(kUpThreads), 0, st, hn,
                                           dws, wui, wus, x_out, T, w.hidden, w.lowrank);
                    }
                    return;
                }
                hipLaunchKernelGGL(k_hc_up_mix_x_i8_rd16_vec16, dim3(gxw), dim3(kUpThreads), 0, st, hn, dws, wui, wus,
                                   x_out, T, w.hidden, w.lowrank);
                return;
            }
            const uint32_t gy = (T + kHcOptUpTokens - 1u) / kHcOptUpTokens;
            const uint32_t gx = detail::moe_grid_avoid_stall(gy, (w.hidden + 2u * kUpWaves - 1u) / (2u * kUpWaves),
                                                             kUpWaves);
            hipLaunchKernelGGL(k_hc_up_mix_x_i8_rd4_vec16, dim3(gx, gy), dim3(kUpThreads), 0, st, hn, dws, wui, wus,
                               x_out, T, w.hidden, w.lowrank);
            return;
        }
    }
    if (T == 1u && can_vec16) {
        const uint32_t gx = detail::moe_grid_avoid_stall(1u, (w.hidden + 2u * kWaves - 1u) / (2u * kWaves), kWaves);
        hipLaunchKernelGGL((k_hc_up_mix_x_i8_t1_vec16<NS, false>), dim3(gx), dim3(kThreads), 0, st, hn, dws, wui, wus,
                           x_out, w.hidden, w.lowrank, HcCommit{});
        return;
    }
    const uint32_t tg = (T + kXTokens - 1u) / kXTokens;
    if constexpr (NS == 4u) {
        if (T >= 2u && can_vec16 && hc_x_mtile_enabled()) {
            const uint32_t gx = detail::moe_grid_avoid_stall(tg, (w.hidden + 2u * kWaves - 1u) / (2u * kWaves), kWaves);
            if (hc_mt8_on()) {
                // [P15-W2] 4 KiB dws stage (0-bit-diff vs k_hc_up_mix_x_i8_mt_vec16<4, false>).
                hipLaunchKernelGGL(k_hc_up_mix_x_i8_mt_lds4_vec16, dim3(gx, tg), dim3(kThreads), 0, st, hn, dws, wui,
                                   wus, x_out, T, w.hidden, w.lowrank);
                return;
            }
            hipLaunchKernelGGL((k_hc_up_mix_x_i8_mt_vec16<4u, false>), dim3(gx, tg), dim3(kThreads), 0, st, hn, dws,
                               wui, wus, x_out, T, w.hidden, w.lowrank, HcCommit{});
            return;
        }
    }
    const uint32_t per = kUpWaves * kXUpCols;
    const uint32_t gx  = detail::moe_grid_avoid_stall(tg, (w.hidden + per - 1u) / per, kUpWaves);
    if (T == 1u) {
        hipLaunchKernelGGL((k_hc_up_mix_x_i8_t1<NS>), dim3(gx), dim3(kUpThreads), 0, st, hn, dws, wui, wus, x_out,
                           w.hidden, w.lowrank);
        return;
    }
    hipLaunchKernelGGL((k_hc_up_mix_x_i8<NS>), dim3(gx, tg), dim3(kUpThreads), 0, st, hn, dws, wui, wus, x_out, T,
                       w.hidden, w.lowrank);
}

// [P15-W2] Geometry / alignment of k_hc_norm_down_x_i8_mt_vec16 (and of the unfused sequence it replaces: norm ->
// launch_down_x_i8's vec16 mtile kR = 4 kernel): hc == 4, H == 2048, lowrank % 4 == 0, per-row INT8 W_down shadow
// (+ scales) present and 16 B aligned, 16 B aligned h / norm_w, 1 <= T <= 16, vec16 + mtile knobs on.
bool hc_norm_down_mt_geometry_ok(const HcWeights& w, const DeviceView& h, uint32_t T) noexcept {
    constexpr uint64_t K = 8192u;
    return T >= 1u && T <= kXTokens && w.hc == 4u && w.hidden == 2048u && w.lowrank >= 4u && (w.lowrank & 3u) == 0u &&
           w.lowrank <= 4096u && fits(w.w_down_i8, uint64_t(w.lowrank) * K) && aligned16(w.w_down_i8) &&
           fits(w.w_down_s, uint64_t(w.lowrank) * 4u) && fits(w.norm_w, K * 2u) && aligned16(w.norm_w) &&
           fits(h, uint64_t(T) * K * 2u) && aligned16(h) && hc_t1_vec16_enabled() && hc_x_mtile_enabled();
}

// k_hc_norm_down_x_i8_mt_vec16: grid (ceil(rows / 4)' [stall-padded], ceil(T / 16)), hn -> hnw (F32 [T, 8192]).
void launch_norm_down_mt(hipStream_t st, const HcWeights& w, const uint16_t* h, float* hnw, const uint16_t* wi,
                         float* dws, float* inj, uint32_t T, uint32_t rows, float eps) {
    const uint32_t tg  = (T + kXTokens - 1u) / kXTokens;
    const uint32_t gx4 = detail::moe_grid_avoid_stall(tg, (rows + kHcMt8Rows - 1u) / kHcMt8Rows, kWaves);
    hipLaunchKernelGGL(k_hc_norm_down_x_i8_mt_vec16, dim3(gx4, tg), dim3(kThreads), 0, st, h,
                       static_cast<const uint16_t*>(w.norm_w.dev_ptr), hnw,
                       static_cast<const int8_t*>(w.w_down_i8.dev_ptr), static_cast<const float*>(w.w_down_s.dev_ptr),
                       wi, dws, inj, T, w.lowrank, rows, eps);
}

bool hc_fused_t1_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_FUSED_T1");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

// MAGNETO_Q4_HC_T1_MULTI (default 1): 4 rows per block in the fused T == 1 norm + down kernel (0 = one row per block).
// Read once (first call) and cached: the launch is HipGraph-invariant.
bool hc_t1_multi_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_T1_MULTI");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

// ---------------------------------------------------------------------------------------------------------
// [12-8] Native int8_w32 dispatch
// ---------------------------------------------------------------------------------------------------------
std::atomic<int> g_hc_int8_direct_override{-1};
std::atomic<int> g_hc_norm_x_override{-1};

// MAGNETO_Q4_HC_INT8_DIRECT (default 0): Class X runs the native int8_w32 kernels when opted in (=1) for every
// HcWeights that carries native tensors (0 = per-row shadow / BF16 kernels; Slot A-2 proved 0 faster on c=4/16/lru + better KL21). Read once and cached.
bool hc_int8_direct_on() noexcept {
    const int ov = g_hc_int8_direct_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_INT8_DIRECT");
        return e != nullptr && std::string_view(e) == "1";
    }();
    return enabled;
}

// MAGNETO_Q4_HC_QUANT_Q8 (default 0): see hc_quant_q8_enabled() in qwen4_kernels.hpp. Read once and cached.
bool hc_quant_q8_on() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_QUANT_Q8");
        return e != nullptr && std::string_view(e) == "1";
    }();
    return enabled;
}

// MAGNETO_Q4_HC_NORM_X (default 1): the unfused per-row-shadow / BF16 Class X collapse computes hn with
// k_hc_norm_w32_x<0, false> (16 B loads / stores, grid (4, T)) instead of k_rmsnorm<u16, f32, 256> (2 B / 4 B scalar
// accesses). Same per-thread element order, reductions and expressions => hn is 0-bit-diff (0 = k_rmsnorm).
// Applies when hc == 4, H == 2048 and h / norm_w are 16 B aligned. Read once and cached.
bool hc_norm_x_on() noexcept {
    const int ov = g_hc_norm_x_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_NORM_X");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

// The native kernels are specialized for the production geometry and need whole, 16 B aligned native views.
bool hc_w32_views_ok(const HcWeights& w, bool with_inj) noexcept {
    if (w.hc != 4u || w.hidden != 2048u || w.lowrank != 256u) return false;
    constexpr uint64_t K = 8192u, R = 256u;
    if (!fits(w.w_down_q, R * K) || !aligned16(w.w_down_q)) return false;
    if (!fits(w.w_down_qs, R * (K / kQ4HcW32Group) * 2u) || !aligned16(w.w_down_qs)) return false;
    if (!fits(w.w_up_q, K * R) || !aligned16(w.w_up_q)) return false;
    if (!fits(w.w_up_qs, K * (R / kQ4HcW32Group) * 2u) || !aligned16(w.w_up_qs)) return false;
    if (!fits(w.norm_w, K * 2u) || !aligned16(w.norm_w)) return false;
    if (with_inj && (!fits(w.w_inj, 4u * K * 2u) || !aligned16(w.w_inj))) return false;
    return true;
}

// k_hc_norm_w32_x, grid (4 streams, T [+ stall padding]) = 32 T waves. `y` == nullptr: plain norm (h read-only);
// else h += inj * y in place first. `quant`: also emit hq / ha (native path); without it only hn (hq / ha unused).
// `done` != nullptr also zeroes the WMMA-exact p1 counter slice (block (0, 0); [P14-W2]).
void launch_norm_w32(hipStream_t st, uint16_t* h, const DeviceView* y, Q4DType y_dtype, const float* inj,
                     const uint16_t* norm_w, float* hnw, uint8_t* hq, float* ha, uint32_t T, float eps, bool quant,
                     uint32_t* done = nullptr) {
    const dim3 grid(4u, detail::moe_grid_avoid_stall(4u, T, kWaves));
    const dim3 block(kThreads);
    if (!quant) {
        hipLaunchKernelGGL((k_hc_norm_w32_x<0u, false>), grid, block, 0, st, h, static_cast<const void*>(nullptr),
                           static_cast<const float*>(nullptr), norm_w, hnw, static_cast<uint8_t*>(nullptr),
                           static_cast<float*>(nullptr), T, eps, done);
    } else if (y == nullptr) {
        hipLaunchKernelGGL((k_hc_norm_w32_x<0u, true>), grid, block, 0, st, h, static_cast<const void*>(nullptr),
                           static_cast<const float*>(nullptr), norm_w, hnw, hq, ha, T, eps, done);
    } else if (y_dtype == Q4DType::BF16) {
        hipLaunchKernelGGL((k_hc_norm_w32_x<1u, true>), grid, block, 0, st, h, static_cast<const void*>(y->dev_ptr),
                           inj, norm_w, hnw, hq, ha, T, eps, done);
    } else {
        hipLaunchKernelGGL((k_hc_norm_w32_x<2u, true>), grid, block, 0, st, h, static_cast<const void*>(y->dev_ptr),
                           inj, norm_w, hnw, hq, ha, T, eps, done);
    }
}

// ---------------------------------------------------------------------------------------------------------
// [P17-W1] Host side of k_hc_du_64wg_p17 (single-launch 64-WG fused Decode HC Down + Up).
// ---------------------------------------------------------------------------------------------------------
std::atomic<int>      g_hc_du64_override{-1};   // [P17-W1] MAGNETO_Q4_HC_DU_64WG_P17 test override
std::atomic<uint64_t> g_hc_du64_launches{0u};   // [P17-W1] k_hc_du_64wg_p17 host enqueues (a captured graph counts once)
constexpr int         kHcDuMaxDevices = 16;
std::atomic<int>      g_hc_du64_resident[kHcDuMaxDevices];  // 0 = unknown, 1 = 64 WGs co-resident, 2 = not

// MAGNETO_Q4_HC_DU_64WG_P17 ([P17-W1 pruned: decode regression] opt-in "1", default 0). Test override wins.
bool hc_du64_on() noexcept {
    const int ov = g_hc_du64_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_DU_64WG_P17");
        return e != nullptr && std::string_view(e) == "1";
    }();
    return enabled;
}

// True when all kDuWgs workgroups of the fused launch are guaranteed co-resident on the CURRENT device
// (occupancy * multiprocessors >= kDuWgs). Cached per device id; pure function of the device.
bool hc_du64_resident() noexcept {
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= kHcDuMaxDevices) return false;
    const int cached = g_hc_du64_resident[dev].load(std::memory_order_relaxed);
    if (cached != 0) return cached == 1;
    int cus = 0;
    int occ = 0;
    const bool ok = hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess &&
                    hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_hc_du_64wg_p17, static_cast<int>(kThreads), 0) ==
                        hipSuccess &&
                    cus > 0 && occ > 0 && static_cast<int64_t>(cus) * occ >= static_cast<int64_t>(kDuWgs);
    g_hc_du64_resident[dev].store(ok ? 1 : 2, std::memory_order_relaxed);
    return ok;
}

// y_mode: 0 = plain norm of `h` (launch_hc_read / launch_hc_mixer; inj may be null = mixer), 1 / 2 = fused write with BF16 / F32 `y`
// (inj required: old gains in, new gains out), 3 = hn already at workspace + 0 (launch_hc_read_from_hn; `h` / `y` ignored, inj
// required). Mirrors the default mode-0 SIMT vec16 Class X dispatch (the dispatch whose arithmetic the W15 bodies reproduce).
bool hc_du64_ok(const HcWeights& w, const DeviceView* h, const DeviceView* y, Q4DType y_dtype, const DeviceView* inj,
                const DeviceView& x_out, const DeviceView& workspace, uint32_t T, uint32_t y_mode) noexcept {
    if (!hc_du64_on()) return false;
    if (T == 0u || T > kQ4HcWriteReadMaxTokens) return false;
    if (w.hc != 4u || w.hidden != 2048u || w.lowrank != 256u) return false;
    if (y_mode > 3u || (y_mode != 0u && inj == nullptr)) return false;
    // The knobs of the dispatch whose kernels the fused phases replay (any of them off = the user wants the old kernels).
    if (!hc_t1_vec16_enabled() || (T >= 2u && !hc_x_mtile_enabled()) || !hc_mt_opt_on() || !q4_hc_mt_wide_enabled() ||
        !hc_dec_w10_on()) {
        return false;
    }
    constexpr uint64_t K = 8192u, R = 256u;
    if (!fits(w.norm_w, K * 2u) || !aligned16(w.norm_w)) return false;
    if (!fits(w.w_down_i8, R * K) || !aligned16(w.w_down_i8) || !fits(w.w_down_s, R * 4u)) return false;
    if (!fits(w.w_up_i8, K * R) || !aligned16(w.w_up_i8) || !fits(w.w_up_s, K * 4u)) return false;
    if (inj != nullptr && (!fits(w.w_inj, 4u * K * 2u) || !aligned16(w.w_inj) || !fits(*inj, uint64_t(T) * 4u * 4u))) {
        return false;
    }
    if (!fits(x_out, uint64_t(T) * 2048u * 2u)) return false;
    if (y_mode != 3u) {
        if (h == nullptr || !fits(*h, uint64_t(T) * K * 2u) || !aligned16(*h)) return false;
        if (y_mode != 0u) {
            if (y == nullptr || (y_dtype != Q4DType::BF16 && y_dtype != Q4DType::F32)) return false;
            if (!fits(*y, uint64_t(T) * 2048u * q4_dtype_bytes(y_dtype)) || !aligned16(*y)) return false;
            if ((y_mode == 1u) != (y_dtype == Q4DType::BF16)) return false;
        }
    }
    if (!fits(workspace, hc_workspace_bytes(T, 2048u, 4u, 256u)) || !aligned16(workspace)) return false;
    if (!fits(workspace, xw_layout_x(T, 2048u, 4u, 256u).end)) return false;  // the done slice holding the barrier word
    const uint64_t bar_off = xw_layout_x(T, 2048u, 4u, 256u).done + kQ4HcDoneBytes - sizeof(uint64_t);
    if (((reinterpret_cast<uintptr_t>(workspace.dev_ptr) + bar_off) & 7u) != 0u) return false;
    return hc_du64_resident();
}

Status hc_du64_launch(HipStream& stream, const HcWeights& w, const DeviceView* h, const DeviceView* y, Q4DType y_dtype,
                      const DeviceView* inj, const DeviceView& x_out, const DeviceView& workspace, uint32_t T,
                      float eps, uint32_t y_mode) {
    if (!hc_du64_ok(w, h, y, y_dtype, inj, x_out, workspace, T, y_mode)) return bad("du_64wg_p17: unsupported call");
    constexpr uint64_t K  = 8192u;
    auto* const        wsb = static_cast<uint8_t*>(workspace.dev_ptr);
    HcDuArgs           a{};
    a.h          = (y_mode != 3u) ? static_cast<uint16_t*>(h->dev_ptr) : nullptr;
    a.y          = (y_mode == 1u || y_mode == 2u) ? y->dev_ptr : nullptr;
    a.inj        = (inj != nullptr) ? static_cast<float*>(inj->dev_ptr) : nullptr;
    a.norm_w     = static_cast<const uint16_t*>(w.norm_w.dev_ptr);
    a.hn         = reinterpret_cast<float*>(wsb);
    a.dws        = reinterpret_cast<float*>(wsb + q4_align256(uint64_t(T) * K * 4u));
    a.w_down_i8  = static_cast<const int8_t*>(w.w_down_i8.dev_ptr);
    a.w_down_s   = static_cast<const float*>(w.w_down_s.dev_ptr);
    a.w_inj      = (inj != nullptr) ? static_cast<const uint16_t*>(w.w_inj.dev_ptr) : nullptr;
    a.w_up_i8    = static_cast<const int8_t*>(w.w_up_i8.dev_ptr);
    a.w_up_s     = static_cast<const float*>(w.w_up_s.dev_ptr);
    a.x_out      = static_cast<uint16_t*>(x_out.dev_ptr);
    a.bar        = reinterpret_cast<uint64_t*>(wsb + xw_layout_x(T, 2048u, 4u, 256u).done + kQ4HcDoneBytes -
                                               sizeof(uint64_t));
    a.num_tokens = T;
    a.hc         = 4u;
    a.hidden     = 2048u;
    a.lowrank    = 256u;
    a.eps        = eps;
    a.y_mode     = y_mode;
    const auto st = static_cast<hipStream_t>(stream.native_handle());
    hipLaunchKernelGGL(k_hc_du_64wg_p17, dim3(kDuWgs), dim3(kThreads), 0, st, a);
    Status s = hip_err(hipGetLastError(), "hc_du_64wg_p17");
    if (s.ok()) g_hc_du64_launches.fetch_add(1u, std::memory_order_relaxed);
    return s;
}

// Native int8_w32 collapse (see the kernel block): [write +] RMSNorm + quantize -> W_down (+ W_inj) -> W_up + mix,
// three launches for any T. `y` != nullptr applies the pending `h += inj * y` in place first (`inj_out` then holds
// the previous gains on entry and receives the new ones: the down launch follows the write on the stream).
// Precondition: hc_w32_views_ok(w, inj_out != nullptr). Workspace = hc_workspace_bytes():
//   [ hn F32 [T, K] | d F32 [T, R + S] | hq U8 [T, K / 32, 64] | ha F32 [T, K / 32] ].
Status hc_collapse_w32(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView* y,
                       Q4DType y_dtype, const DeviceView& x_out, const DeviceView* inj_out,
                       const DeviceView& workspace, uint32_t num_tokens, float eps) {
    constexpr uint32_t H = 2048u, S = 4u, R = 256u, K = 8192u;
    if (num_tokens == 0u) return Status::Ok();
    if (num_tokens > 65535u) return bad("w32: num_tokens exceeds grid.y (65535)");
    if (!fits(h, uint64_t(num_tokens) * K * 2u) || !aligned16(h)) return bad("w32: h too small / unaligned");
    if (!fits(x_out, uint64_t(num_tokens) * H * 2u)) return bad("w32: x_out too small");
    if (inj_out != nullptr && !fits(*inj_out, uint64_t(num_tokens) * S * 4u)) return bad("w32: inj too small");
    if (y != nullptr) {
        if (inj_out == nullptr) return bad("w32: the fused write needs inj");
        if (y_dtype != Q4DType::BF16 && y_dtype != Q4DType::F32) return bad("w32: y must be BF16 or F32");
        if (!fits(*y, uint64_t(num_tokens) * H * q4_dtype_bytes(y_dtype)) || !aligned16(*y)) {
            return bad("w32: y too small / unaligned");
        }
    }
    if (!fits(workspace, hc_workspace_bytes(num_tokens, H, S, R)) || !aligned16(workspace)) {
        return bad("w32: workspace too small / unaligned");
    }
    auto* const    wsb      = static_cast<uint8_t*>(workspace.dev_ptr);
    const uint64_t hn_bytes = q4_align256(uint64_t(num_tokens) * K * 4u);
    const uint64_t q_off    = hc_w32_scratch_offset(num_tokens, H, S, R);
    float* const   hnw      = reinterpret_cast<float*>(wsb);
    float* const   dws      = reinterpret_cast<float*>(wsb + hn_bytes);
    uint8_t* const hq       = wsb + q_off;
    float* const   ha       = reinterpret_cast<float*>(wsb + q_off + q4_align256(uint64_t(num_tokens) * K * 2u));

    const auto      st   = static_cast<hipStream_t>(stream.native_handle());
    float* const    injp = (inj_out != nullptr) ? static_cast<float*>(inj_out->dev_ptr) : nullptr;
    const uint16_t* wi   = (inj_out != nullptr) ? static_cast<const uint16_t*>(w.w_inj.dev_ptr) : nullptr;

    launch_norm_w32(st, static_cast<uint16_t*>(h.dev_ptr), y, y_dtype, injp,
                    static_cast<const uint16_t*>(w.norm_w.dev_ptr), hnw, hq, ha, num_tokens, eps, /*quant=*/true);
    Status s = hip_err(hipGetLastError(), "hc_collapse_w32(norm)");
    if (!s.ok()) return s;

    // W_down: 32 row blocks (+ 2 W_inj blocks) x 8 waves = 256 / 272 waves per 16-token group.
    const uint32_t tg  = (num_tokens + kXTokens - 1u) / kXTokens;
    const uint32_t gxd = detail::moe_grid_avoid_stall(tg, R / kW32Rows + (inj_out != nullptr ? 2u : 0u), kWaves);
    hipLaunchKernelGGL(k_hc_down_w32, dim3(gxd, tg), dim3(kThreads), 0, st, hq, ha, hnw,
                       static_cast<const int8_t*>(w.w_down_q.dev_ptr),
                       static_cast<const uint16_t*>(w.w_down_qs.dev_ptr), wi, dws, injp, num_tokens, R);
    s = hip_err(hipGetLastError(), "hc_collapse_w32(down)");
    if (!s.ok()) return s;

    // W_up + mix: 32 column blocks x 8 waves = 256 waves per 16-token group.
    const uint32_t gxu = detail::moe_grid_avoid_stall(tg, H / kW32UpCols, kWaves);
    hipLaunchKernelGGL(k_hc_up_mix_w32, dim3(gxu, tg), dim3(kThreads), 0, st, hnw, dws,
                       static_cast<const int8_t*>(w.w_up_q.dev_ptr),
                       static_cast<const uint16_t*>(w.w_up_qs.dev_ptr), static_cast<uint16_t*>(x_out.dev_ptr),
                       num_tokens);
    return hip_err(hipGetLastError(), "hc_collapse_w32(up_mix)");
}

// Shared body of launch_hc_read (with_inj) and launch_hc_mixer.
// [P16-W2] Decode (T <= 16) fusion audit -- a single fused down + up + mix launch (MAGNETO_Q4_HC_DECODE_FUSED) was evaluated
// and NOT added. The default T <= 16 sequence is already 2 launches (fused norm + down: k_hc_norm_down_x_i8_t1_vec16 /
// k_hc_down_x_i8_opt_vec16 with the norm folded in; then k_hc_up_mix_x_i8_rd4_vec16), plus k_hc_write_norm_x on the fused
// write + read path. Down -> up is a FULL reduction dependency: every up + mix workgroup needs all lowrank (256) d values of
// its tokens, and each d row is a K = 8192 int8 dot reduced across the ~128+ workgroups that stream the 2.1 MB W_down (the
// grids are sized for ~2 WGs / CU). Fusing therefore needs a grid-wide barrier between the phases:
//   - a software spin barrier needs all workgroups co-resident (129 down WGs at T = 2 already exceed 2 WGs / CU x 64 CUs
//     = 128) and hangs the stream otherwise, and under HipGraph / EP=2 / radiance co-residency cannot be guaranteed;
//   - the cross-WG hand-off of d needs an acquire (global_inv / buffer_inv), which the GINV = 0 gate forbids;
//   - the single-last-block "ticket" trick used by launch_q4_router_topk_bf16_exact only works because its tail is a few KB
//     of top-k; here the tail is the ~2 MB W_up stream that needs most of the CUs, so a last-block tail would run on 1 CU
//     (and a 0-bit-diff proof of the changed reduction/hand-off order could not be run in this environment).
// The remaining decode headroom is inside the two launches (rows per WG, prefetch depth), not in merging them.
Status hc_collapse(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& x_out,
                   const DeviceView* inj_out, const DeviceView& workspace, uint32_t num_tokens, float eps) {
    if (num_tokens == 0u) return Status::Ok();
    const uint32_t H = w.hidden;
    const uint32_t S = w.hc;
    const uint32_t R = w.lowrank;
    if (H == 0u || S == 0u || R == 0u || ((S * H) % 8u) != 0u || (R % 8u) != 0u) {
        return bad("hidden * hc and lowrank must be non-zero multiples of 8");
    }
    if (num_tokens > 65535u) return bad("num_tokens exceeds grid.y (65535)");  // reference-kernel fallback grid
    const uint64_t K = uint64_t(S) * H;
    if (!fits(h, uint64_t(num_tokens) * K * 2u)) return bad("h too small");
    if (!fits(x_out, uint64_t(num_tokens) * H * 2u)) return bad("x_out too small");
    if (!fits(w.norm_w, uint64_t(S) * H * 2u)) return bad("norm_w too small (need [hc * H] BF16)");
    // [12-8] Native int8_w32 mix weights: the sudot4 kernels, for any T (the BF16 / per-row shadow views below are
    // not read; hc_collapse_w32 validates inj_out / workspace itself).
    if (hc_int8_direct_on() && hc_w32_views_ok(w, inj_out != nullptr) && aligned16(h)) {
        return hc_collapse_w32(stream, w, h, nullptr, Q4DType::BF16, x_out, inj_out, workspace, num_tokens, eps);
    }
    if (!fits(w.w_down, uint64_t(R) * K * 2u) || !aligned16(w.w_down)) return bad("w_down too small / unaligned");
    if (!fits(w.w_up, K * R * 2u) || !aligned16(w.w_up)) return bad("w_up too small / unaligned");
    if (inj_out != nullptr) {
        if (!fits(w.w_inj, uint64_t(S) * K * 2u) || !aligned16(w.w_inj)) return bad("w_inj too small / unaligned");
        if (!fits(*inj_out, uint64_t(num_tokens) * S * 4u)) return bad("inj_out too small");
    }
    if (!fits(workspace, hc_workspace_bytes(num_tokens, H, S, R)) || !aligned16(workspace)) {
        return bad("workspace too small / unaligned");
    }
    const uint64_t hn_bytes = q4_align256(uint64_t(num_tokens) * K * 4u);
    const DeviceView hn  = workspace.slice(0, hn_bytes);
    auto*            dws = reinterpret_cast<float*>(static_cast<uint8_t*>(workspace.dev_ptr) + hn_bytes);

    const auto     st   = static_cast<hipStream_t>(stream.native_handle());
    const uint32_t rows = R + (inj_out != nullptr ? S : 0u);
    float*         inj  = (inj_out != nullptr) ? static_cast<float*>(inj_out->dev_ptr) : nullptr;
    const uint16_t* wi  = (inj_out != nullptr) ? static_cast<const uint16_t*>(w.w_inj.dev_ptr) : nullptr;
    float*         hnw  = static_cast<float*>(hn.dev_ptr);
    const float*   hnp  = hnw;
    uint16_t*      xo   = static_cast<uint16_t*>(x_out.dev_ptr);

    const bool use_down_i8 = w.w_down_i8.dev_ptr != nullptr && w.w_down_s.dev_ptr != nullptr &&
                             fits(w.w_down_i8, uint64_t(R) * K) && fits(w.w_down_s, uint64_t(R) * 4u) &&
                             aligned8(w.w_down_i8);
    const bool use_up_i8   = w.w_up_i8.dev_ptr != nullptr && w.w_up_s.dev_ptr != nullptr &&
                             fits(w.w_up_i8, K * R) && fits(w.w_up_s, K * 4u) && aligned8(w.w_up_i8);

    const uint32_t Ku        = static_cast<uint32_t>(K);
    // [P13-W3] rows_exact WMMA sequence (mode 1: every T incl. T == 1, the SAME kernels; [P14-W2] default mode 2: T >= 2
    // only, T == 1 takes the fused SIMT norm + down below). It consumes an F32 hn, so the standalone norm always runs.
    const bool     wmma_x       = hc_wmma_x_supported(w, h, x_out, num_tokens, inj_out != nullptr);
    // [P20-W1] T = 1..16 INT8 WMMA down: the standalone norm feeds launch_down_x_i8 (the fused SIMT norm + down kernels below are
    // skipped), so T = 1 and every row of T = 2..16 run the SAME P20 kernels (rows_exact). nullptr = P20 down does not apply.
    float* const   p20_part     = (wmma_x || !use_down_i8) ? nullptr
                                                           : hc_p20_down_scratch(w, workspace, num_tokens, inj_out != nullptr);
    // [P24] T = 1..16 INT8 sdot4 / iu8 WMMA down + up: like P20, the standalone norm feeds launch_down_x_i8 / launch_up_mix_x_i8<4>
    // (the fused SIMT norm + down kernels below are skipped) so T = 1 and every row of T = 2..16 run the SAME P24 kernels.
    const bool     p24_dec      = !wmma_x && use_down_i8 && use_up_i8 && hc_p24_dec_applies(w, num_tokens, inj_out != nullptr);
    const bool     use_fused_t1 = (!wmma_x && p20_part == nullptr && !p24_dec && num_tokens == 1u && S == 4u && H == 2048u &&
                                   use_down_i8 && Ku == 8192u && aligned16(h) && aligned16(w.norm_w) &&
                                   hc_fused_t1_enabled());
    // [P15-W2] T = 2..16: fused norm + mt8 down exactly where the unfused sequence would be (k_hc_norm_w32_x |
    // k_rmsnorm, same hn bits) -> launch_down_x_i8's vec16 mtile kR = 4 kernel => 0-bit-diff, one launch fewer.
    // [P16-W7] MAGNETO_Q4_HC_MT_WMMA: T = 5..16 (no explicit WMMA-exact mode / native w32) runs the exact (hi, lo) BF16 WMMA down + up
    // from the standalone norm's hn, so the fused SIMT norm + down is skipped.
    const bool     mt_wmma      = !wmma_x && hc_mt_wmma_supported(w, h, x_out, num_tokens, inj_out != nullptr);
    const bool     use_fused_mt = num_tokens >= 2u && hc_norm_down_mt_geometry_ok(w, h, num_tokens) && !wmma_x &&
                              !mt_wmma && !use_fused_t1 && use_down_i8 && hc_mt8_on() && p20_part == nullptr && !p24_dec;
    // [P14-W2] WMMA-exact scratch (partials + the done counter slice) and its pre-zeroing by the norm launch below.
    auto* const    wsb_x = static_cast<uint8_t*>(workspace.dev_ptr);
    const XwLayout xl    = xw_layout_x(num_tokens, H, S, R);
    uint32_t*      done  = nullptr;
    if (wmma_x) {
        if (!fits(workspace, xl.end)) return bad("wmma_x workspace too small");
        done = reinterpret_cast<uint32_t*>(wsb_x + xl.done);
    }
    // [P17-W1] ONE 64-WG launch for norm + down + up + mix (h read-only, gains -> inj_out when non-null); 0-bit-diff vs the
    // sequence below. Only where the default mode-0 SIMT vec16 dispatch runs (no WMMA-exact / MT_WMMA / native w32).
    if (!wmma_x && !mt_wmma && use_down_i8 && use_up_i8 &&
        hc_du64_ok(w, &h, nullptr, Q4DType::BF16, inj_out, x_out, workspace, num_tokens, 0u)) {
        return hc_du64_launch(stream, w, &h, nullptr, Q4DType::BF16, inj_out, x_out, workspace, num_tokens, eps, 0u);
    }
    Status s = Status::Ok();
    if (!use_fused_t1 && !use_fused_mt) {
        // wmma_x implies S == 4, H == 2048 and 16 B aligned h / norm_w: it always takes k_hc_norm_w32_x (0-bit-diff vs
        // k_rmsnorm), whose block (0, 0) also zeroes the done slice -- independent of MAGNETO_Q4_HC_NORM_X.
        if (S == 4u && H == 2048u && aligned16(h) && aligned16(w.norm_w) && (wmma_x || hc_norm_x_on())) {
            // [12-8] hn via k_hc_norm_w32_x<0, false>: the k_rmsnorm<256> arithmetic with 16 B loads / stores
            // (0-bit-diff; MAGNETO_Q4_HC_NORM_X=0 restores k_rmsnorm outside the WMMA-exact path).
            launch_norm_w32(st, static_cast<uint16_t*>(h.dev_ptr), nullptr, Q4DType::BF16, nullptr,
                            static_cast<const uint16_t*>(w.norm_w.dev_ptr), hnw, nullptr, nullptr, num_tokens, eps,
                            /*quant=*/false, done);
            s = hip_err(hipGetLastError(), "hc_collapse(norm_x)");
        } else {
            s = launch_zero_centered_rmsnorm(stream, h, Q4DType::BF16, w.norm_w, hn, Q4DType::F32,
                                             num_tokens * S, H, eps, /*weight_groups=*/S);
        }
        if (!s.ok()) return s;
    }

    if (wmma_x) {
        return hc_wmma_x_launch(st, w, hnp, dws, inj, reinterpret_cast<float*>(wsb_x + xl.part),
                                reinterpret_cast<float*>(wsb_x + xl.part_inj), done, xo, num_tokens);
    }
    if (mt_wmma) {
        // [P16-W7] hn (F32, written by the standalone norm above with done == nullptr) -> down p1 + p2 -> up + mix; no counters.
        if (!fits(workspace, xl.part + mt_part_bytes(num_tokens))) return bad("mt_wmma workspace too small");
        return hc_mt_wmma_launch(st, w, hnp, dws, inj, reinterpret_cast<float*>(wsb_x + xl.part), xo, num_tokens);
    }

    // ---- Class X (strict SIMT): multi-wave K-split down(+inj), register-resident / T=1 streaming W_up ----
    const uint32_t nit       = static_cast<uint32_t>((K + 2047u) / 2048u);
    const bool     down_fast = nit <= 8u;
    if (use_fused_mt) {
        launch_norm_down_mt(st, w, static_cast<const uint16_t*>(h.dev_ptr), hnw, wi, dws, inj, num_tokens, rows, eps);
    } else if (use_fused_t1 && aligned16(w.w_down_i8) && hc_t1_vec16_enabled()) {
        // 2 rows per block: 256 rows -> 128 blocks = 1024 waves (2 blocks/CU); 260 rows -> 130 blocks = 1040 waves.
        const uint32_t g1 = detail::moe_grid_avoid_stall(1u, (rows + 1u) / 2u, kWaves);
        hipLaunchKernelGGL(k_hc_norm_down_x_i8_t1_vec16, dim3(g1), dim3(kThreads), 0, st,
                           static_cast<const uint16_t*>(h.dev_ptr), static_cast<const uint16_t*>(w.norm_w.dev_ptr),
                           hnw, static_cast<const int8_t*>(w.w_down_i8.dev_ptr),
                           static_cast<const float*>(w.w_down_s.dev_ptr), wi, dws, inj, R, rows, eps);
    } else if (use_fused_t1 && hc_t1_multi_enabled()) {
        // 4 rows per block: 260 rows -> 65 blocks = 520 waves (clear of the 2048-wave window; padding is a no-op).
        const uint32_t g1 = detail::moe_grid_avoid_stall(1u, (rows + kT1Rows - 1u) / kT1Rows, kWaves);
        hipLaunchKernelGGL(k_hc_norm_down_x_i8_t1_multi, dim3(g1), dim3(kThreads), 0, st,
                           static_cast<const uint16_t*>(h.dev_ptr), static_cast<const uint16_t*>(w.norm_w.dev_ptr),
                           hnw, static_cast<const int8_t*>(w.w_down_i8.dev_ptr),
                           static_cast<const float*>(w.w_down_s.dev_ptr), wi, dws, inj, R, rows, eps);
    } else if (use_fused_t1) {
        const uint32_t g1 = detail::moe_grid_avoid_stall(1u, rows, kWaves);
        hipLaunchKernelGGL(k_hc_norm_down_x_i8_t1, dim3(g1), dim3(kThreads), 0, st,
                           static_cast<const uint16_t*>(h.dev_ptr), static_cast<const uint16_t*>(w.norm_w.dev_ptr),
                           hnw, static_cast<const int8_t*>(w.w_down_i8.dev_ptr),
                           static_cast<const float*>(w.w_down_s.dev_ptr), wi, dws, inj, R, rows, eps);
    } else if (nit <= 4u && use_down_i8) {
        float* const p17_part = hc_dec_p17_scratch(workspace, num_tokens);  // [P17-W3] nullptr: keep W15 / W10
        if (nit <= 1u)      launch_down_x_i8<1>(st, hnp, w, wi, dws, inj, num_tokens, Ku, rows, p17_part, p20_part);
        else if (nit <= 2u) launch_down_x_i8<2>(st, hnp, w, wi, dws, inj, num_tokens, Ku, rows, p17_part, p20_part);
        else                launch_down_x_i8<4>(st, hnp, w, wi, dws, inj, num_tokens, Ku, rows, p17_part, p20_part);
    } else if (down_fast) {
        if (nit <= 1u)      launch_down_x<1>(st, hnp, w, wi, dws, inj, num_tokens, Ku, rows);
        else if (nit <= 2u) launch_down_x<2>(st, hnp, w, wi, dws, inj, num_tokens, Ku, rows);
        else if (nit <= 4u) launch_down_x<4>(st, hnp, w, wi, dws, inj, num_tokens, Ku, rows);
        else                launch_down_x<8>(st, hnp, w, wi, dws, inj, num_tokens, Ku, rows);
    } else {
        hipLaunchKernelGGL(k_hc_down, dim3((rows + kWaves - 1u) / kWaves, num_tokens), dim3(kThreads), 0, st, hnp,
                           static_cast<const uint16_t*>(w.w_down.dev_ptr), wi, dws, inj, H, S, R, rows);
    }
    const bool up_fast = R <= 256u && (S == 1u || S == 2u || S == 4u || S == 8u);
    s = hip_err(hipGetLastError(), "hc_collapse(down)");
    if (!s.ok()) return s;
    if (up_fast && use_up_i8) {
        switch (S) {
            case 1u: launch_up_mix_x_i8<1>(st, hnp, dws, w, xo, num_tokens); break;
            case 2u: launch_up_mix_x_i8<2>(st, hnp, dws, w, xo, num_tokens); break;
            case 4u: launch_up_mix_x_i8<4>(st, hnp, dws, w, xo, num_tokens); break;
            default: launch_up_mix_x_i8<8>(st, hnp, dws, w, xo, num_tokens); break;
        }
    } else if (up_fast) {
        switch (S) {
            case 1u: launch_up_mix_x<1>(st, hnp, dws, w, xo, num_tokens); break;
            case 2u: launch_up_mix_x<2>(st, hnp, dws, w, xo, num_tokens); break;
            case 4u: launch_up_mix_x<4>(st, hnp, dws, w, xo, num_tokens); break;
            default: launch_up_mix_x<8>(st, hnp, dws, w, xo, num_tokens); break;
        }
    } else {
        hipLaunchKernelGGL(k_hc_up_mix, dim3((H + kWaves - 1u) / kWaves, num_tokens), dim3(kThreads), 0, st, hnp,
                           static_cast<const float*>(dws), static_cast<const uint16_t*>(w.w_up.dev_ptr), xo, H, S, R);
    }
    return hip_err(hipGetLastError(), "hc_collapse(up_mix)");
}

// ---------------------------------------------------------------------------------------------------------
// [12-3] / [12-7] Fused hc_write + hc_read (Class X, T <= 16)
// ---------------------------------------------------------------------------------------------------------
std::atomic<int> g_hc_fuse_write_norm_override{-1};

// MAGNETO_Q4_HC_FUSE_WRITE_NORM: how hc_write is fused with the collapse that follows it.
//   0 : unfused  (k_hc_write_vec8 + the Class X read).
//   1 : [12-7] split, DEFAULT: k_hc_write_norm_x (write + RMSNorm once, grid (4, T)) -> the unfused vec16 down ->
//       the unfused vec16 up + mix. One launch fewer than unfused at T >= 2, a lighter down kernel at T == 1.
//   2 : [12-3] legacy 3-in-1: k_hc_write_norm_down_x_i8 -> up + mix with commit. Kept for A/B only: every one of its
//       130 blocks redoes write + norm (P12 A/B, 1x v3 DFlash2 lru: 210.8 vs 219.5 tok/s unfused; 41 us / call at T=8).
// Any other value selects the default. Read once (first call) and cached: the launch sequence is HipGraph-invariant.
int hc_fuse_write_norm_mode() noexcept {
    const int ov = g_hc_fuse_write_norm_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov;
    static const int mode = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_FUSE_WRITE_NORM");
        if (e == nullptr) return 1;
        const std::string_view v(e);
        if (v == "0") return 0;
        if (v == "2") return 2;
        return 1;
    }();
    return mode;
}

bool hc_fuse_write_norm_on() noexcept { return hc_fuse_write_norm_mode() != 0; }

// [P23] MAGNETO_Q4_DEC_MHC_P2P_P23 (default 1; exactly "0" disables; see qwen4_mhc.hpp): the 1x T == 1 [12-7] split branch of
// hc_write_collapse runs k_hc_write_norm_down_x_i8_t1_p23 + k_hc_up_mix_x_i8_rd4_vec16_cm_p23 (2 launches) instead of
// k_hc_write_norm_x + k_hc_down_x_i8_t1_vec16 + k_hc_up_mix_x_i8_rd4_vec16 (3 launches). 0-bit-diff. Env read once and cached
// (HipGraph-invariant: a captured graph keeps the kernels of its capture); a test override (>= 0) wins.
std::atomic<int>      g_dec_mhc_p2p_p23_override{-1};
std::atomic<uint64_t> g_dec_mhc_p2p_p23_launches{0u};

bool hc_dec_mhc_p2p_p23_on() noexcept {
    const int ov = g_dec_mhc_p2p_p23_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_DEC_MHC_P2P_P23");
        return e != nullptr && e[0] != '\0' && std::string_view(e) != "0";
    }();
    return enabled;
}

// True when the fused pair reproduces the UNFUSED launch sequence bit for bit, i.e. exactly when the unfused Class X
// dispatch (hc_collapse above) would run the vec16-order kernels the fused kernel is derived from:
//   down: k_hc_norm_down_x_i8_t1_vec16 (T == 1) / k_rmsnorm + k_hc_down_x_i8_vec16[_mt] (T >= 2)
//   up  : k_hc_up_mix_x_i8_t1_vec16 (T == 1) / k_hc_up_mix_x_i8_mt_vec16 (T >= 2)
// plus the 16 B alignment / size requirements of the fused kernel and its staging area.
bool hc_write_read_geometry_ok(const HcWeights& w, const DeviceView& h, const DeviceView& y, Q4DType y_dtype,
                               const DeviceView& inj, const DeviceView& x_out, const DeviceView& workspace,
                               uint32_t T) noexcept {
    const uint32_t H = w.hidden, S = w.hc, R = w.lowrank;
    if (T == 0u || T > kQ4HcWriteReadMaxTokens) return false;
    if (S != 4u || H != 2048u || R == 0u || R > 256u || (R & 15u) != 0u) return false;
    if (y_dtype != Q4DType::BF16 && y_dtype != Q4DType::F32) return false;
    // [P13-W3] When the unfused collapse runs the WMMA sequence the vec16 / fused-T1 / mtile knobs are irrelevant: the
    // fused call runs write_norm -> the same WMMA down / up launcher (see hc_write_collapse).
    // [P16-W7] Likewise for MAGNETO_Q4_HC_MT_WMMA (T = 5..16): the fused call is write_norm -> MT_WMMA down + up.
    if (!hc_wmma_x_supported(w, h, x_out, T, /*with_inj=*/true) &&
        !hc_mt_wmma_supported(w, h, x_out, T, /*with_inj=*/true)) {
        if (!hc_t1_vec16_enabled()) return false;            // unfused would use the dot8 / multi order
        if (T == 1u && !hc_fused_t1_enabled()) return false; // unfused T == 1 would run rmsnorm + down_x_i8
        if (T >= 2u && !hc_x_mtile_enabled()) return false;  // unfused T >= 2 up + mix would not be the mt_vec16 kernel
    }
    const uint64_t K = uint64_t(S) * H;                  // 8192
    if (!fits(h, uint64_t(T) * K * 2u) || !aligned16(h)) return false;
    if (!fits(y, uint64_t(T) * H * q4_dtype_bytes(y_dtype)) || !aligned16(y)) return false;
    if (!fits(inj, uint64_t(T) * S * 4u) || !aligned16(inj)) return false;
    if (!fits(x_out, uint64_t(T) * H * 2u)) return false;
    if (!fits(w.norm_w, K * 2u) || !aligned16(w.norm_w)) return false;
    if (!fits(w.w_down, uint64_t(R) * K * 2u) || !aligned16(w.w_down)) return false;  // (unfused preconditions)
    if (!fits(w.w_up, K * R * 2u) || !aligned16(w.w_up)) return false;
    if (!fits(w.w_inj, uint64_t(S) * K * 2u) || !aligned16(w.w_inj)) return false;
    if (!fits(w.w_down_i8, uint64_t(R) * K) || !aligned16(w.w_down_i8)) return false;
    if (!fits(w.w_down_s, uint64_t(R) * 4u)) return false;
    if (!fits(w.w_up_i8, K * R) || !aligned16(w.w_up_i8) || !fits(w.w_up_s, K * 4u)) return false;
    return fits(workspace, hc_write_read_workspace_bytes(T, H, S, R)) && aligned16(workspace);
}

// [12-8] True when hc_collapse() routes this module to the native int8_w32 kernels.
bool hc_w32_native(const HcWeights& w, const DeviceView& h, bool with_inj) noexcept {
    return hc_int8_direct_on() && hc_w32_views_ok(w, with_inj) && aligned16(h);
}

// [12-8] Operand requirements of the native fused write + collapse (T <= 16 like the shadow fusion: that is what the
// graph defers and sizes the staging for; the native kernels themselves take any T).
bool hc_w32_write_ok(const DeviceView& h, const DeviceView& y, Q4DType y_dtype, const DeviceView& inj,
                     const DeviceView& x_out, const DeviceView& workspace, uint32_t T) noexcept {
    if (T == 0u || T > kQ4HcWriteReadMaxTokens) return false;
    if (y_dtype != Q4DType::BF16 && y_dtype != Q4DType::F32) return false;
    if (!fits(h, uint64_t(T) * 8192u * 2u) || !aligned16(h)) return false;
    if (!fits(y, uint64_t(T) * 2048u * q4_dtype_bytes(y_dtype)) || !aligned16(y)) return false;
    if (!fits(inj, uint64_t(T) * 4u * 4u)) return false;
    if (!fits(x_out, uint64_t(T) * 2048u * 2u)) return false;
    return fits(workspace, hc_workspace_bytes(T, 2048u, 4u, 256u)) && aligned16(workspace);
}

// launch_hc_write(h, y, inj) + hc_collapse(read with inj) fused (mode 1: three launches, write + norm once; mode 2:
// two launches, legacy) or, when the fusion is disabled or the geometry is not the production one, as the plain
// unfused sequence. Capture-safe: launches only.
Status hc_write_collapse(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& y,
                         Q4DType y_dtype, const DeviceView& inj, const DeviceView& x_out,
                         const DeviceView& workspace, uint32_t num_tokens, float eps) {
    if (num_tokens == 0u) return Status::Ok();
    const int mode = hc_fuse_write_norm_mode();  // read once: 0 unfused, 1 [12-7] split, 2 [12-3] legacy
    // [12-8] Native int8_w32 weights: the collapse that follows is the native one (hc_collapse routes there), so the
    // per-row-shadow fused kernels below must never run for this module. Fused (any mode but 0): the write rides in
    // the native norm launch (in place); otherwise the plain write + the native collapse. Both are bit-identical.
    if (hc_w32_native(w, h, /*with_inj=*/true)) {
        if (mode != 0 && hc_w32_write_ok(h, y, y_dtype, inj, x_out, workspace, num_tokens)) {
            return hc_collapse_w32(stream, w, h, &y, y_dtype, x_out, &inj, workspace, num_tokens, eps);
        }
        Status s = launch_hc_write(stream, h, y, y_dtype, inj, num_tokens, w.hidden, w.hc);
        if (!s.ok()) return s;
        return hc_collapse(stream, w, h, x_out, &inj, workspace, num_tokens, eps);
    }
    if (mode == 0 || !hc_write_read_geometry_ok(w, h, y, y_dtype, inj, x_out, workspace, num_tokens)) {
        Status s = launch_hc_write(stream, h, y, y_dtype, inj, num_tokens, w.hidden, w.hc);
        if (!s.ok()) return s;
        return hc_collapse(stream, w, h, x_out, &inj, workspace, num_tokens, eps);
    }
    const uint32_t H = w.hidden, S = w.hc, R = w.lowrank;
    const uint64_t K = uint64_t(S) * H;
    const auto     st = static_cast<hipStream_t>(stream.native_handle());

    // Workspace = [ hn F32 [T, K] | d F32 [T, R + S] ]  (hc_workspace_bytes, as hc_collapse)
    //           + [ h' BF16 [T, K] | inj' F32 [T, S] ]   (staging of the legacy mode 2 only; committed by up + mix)
    auto* const    wsb      = static_cast<uint8_t*>(workspace.dev_ptr);
    const uint64_t hn_bytes = q4_align256(uint64_t(num_tokens) * K * 4u);
    const uint64_t x_bytes  = hc_workspace_bytes(num_tokens, H, S, R);
    float*         hnw      = reinterpret_cast<float*>(wsb);
    float*         dws      = reinterpret_cast<float*>(wsb + hn_bytes);
    uint16_t*      h_new    = reinterpret_cast<uint16_t*>(wsb + x_bytes);
    float*         inj_new  = reinterpret_cast<float*>(wsb + x_bytes + q4_align256(uint64_t(num_tokens) * K * 2u));

    auto* const       hp   = static_cast<uint16_t*>(h.dev_ptr);
    auto* const       ip   = static_cast<float*>(inj.dev_ptr);
    const auto* const nwp  = static_cast<const uint16_t*>(w.norm_w.dev_ptr);
    const auto* const wdi  = static_cast<const int8_t*>(w.w_down_i8.dev_ptr);
    const auto* const wds  = static_cast<const float*>(w.w_down_s.dev_ptr);
    const auto* const wi   = static_cast<const uint16_t*>(w.w_inj.dev_ptr);
    const uint32_t    rows = R + S;

    // [P13-W3] The unfused collapse (hc_collapse) runs the WMMA sequence for this call: the legacy mode 2 kernel bakes in
    // the vec16 order, so mode 2 behaves like mode 1 here and the down / up launches ARE the unfused ones.
    const bool wx = hc_wmma_x_supported(w, h, x_out, num_tokens, /*with_inj=*/true);
    // [P16-W7] MAGNETO_Q4_HC_MT_WMMA (T = 5..16): same rule as hc_collapse (the unfused collapse would run it), mode 2 behaves like 1.
    const bool mtw = !wx && hc_mt_wmma_supported(w, h, x_out, num_tokens, /*with_inj=*/true);
    // [P20-W1] T = 1..16 INT8 WMMA down / up + mix: the down / up launches are the unfused ones (launch_down_x_i8 / launch_up_mix_x_i8),
    // so the legacy mode 2 (vec16 order baked into k_hc_write_norm_down_x_i8 / the commit up + mix) behaves like mode 1 here.
    float* const p20_part = (wx || mtw) ? nullptr : hc_p20_down_scratch(w, workspace, num_tokens, /*with_inj=*/true);
    const bool   p20      = p20_part != nullptr || (!wx && !mtw && hc_p20_up_applies(w, num_tokens));
    // [P24] T = 1..16 INT8 sdot4 / iu8 WMMA down / up + mix: the [12-7] split at EVERY T (the P23 T == 1 fusion below and the legacy
    // mode 2 bake in the FP32 vec16 order), so a T == 1 call is k_hc_write_norm_x -> the P24 sdot4 down -> the P24 sdot4 up, the same
    // per-row arithmetic as every row of T = 2..16 (rows_exact).
    const bool   p24      = !wx && !mtw && hc_p24_dec_applies(w, num_tokens, /*with_inj=*/true);
    if (mode != 2 || wx || mtw || p20 || p24) {
        // [P17-W1] write + RMSNorm + down + up + mix in ONE 64-WG launch (h / inj / x_out 0-bit-diff vs the launches below).
        if (!wx && !mtw &&
            hc_du64_ok(w, &h, &y, y_dtype, &inj, x_out, workspace, num_tokens, y_dtype == Q4DType::BF16 ? 1u : 2u)) {
            return hc_du64_launch(stream, w, &h, &y, y_dtype, &inj, x_out, workspace, num_tokens, eps,
                                  y_dtype == Q4DType::BF16 ? 1u : 2u);
        }
        // ---- [P25] MAGNETO_Q4_HC_WN_DOWN_P25: fused 1x write + RMSNorm + down (+ strided W_inj) + commit up_mix across
        // T = 1..16 (2 launches instead of 3, eliminating k_hc_write_norm_x = 80 launches / step, 0-bit-diff). ----
        if (!wx && !mtw && !p20 && !p24 && hc_p25_wn_down_applies(w, num_tokens)) {
            return hc_p25_wn_down_launch(st, w, hp, y.dev_ptr, y_dtype, ip, nwp, h_new, hnw, wdi, wds, wi, dws, inj_new,
                                         static_cast<uint16_t*>(x_out.dev_ptr), num_tokens, eps);
        }
        // ---- [P23] MAGNETO_Q4_DEC_MHC_P2P_P23: T == 1 on the vec16 SIMT pair -> ONE fused write + norm + down launch + the rd4 up +
        // mix with commit (2 launches instead of the 3 below). Reached exactly when the branch below would run k_hc_write_norm_x ->
        // k_hc_down_x_i8_t1_vec16 (launch_down_x_i8: no P20 scratch, T < 5, use_vec16 -- K == 8192, even lowrank, aligned
        // w_down_i8 and T1_VEC16 are hc_write_read_geometry_ok's) -> k_hc_up_mix_x_i8_rd4_vec16 (launch_up_mix_x_i8: no P20 up,
        // MT_OPT on; MT_OPT off = k_hc_up_mix_x_i8_t1_vec16<4>, whose commit twin <4, true> is used instead). 0-bit-diff: h, inj,
        // x_out, hn (workspace + 0) and dws (workspace + hn_bytes); the staging region (workspace + x_bytes) is scratch. ----
        if (!wx && !mtw && !p20 && !p24 && num_tokens == 1u && hc_dec_mhc_p2p_p23_on() && (R & 1u) == 0u && R >= 4u) {
            const uint32_t g1 = detail::moe_grid_avoid_stall(1u, (rows + kXDownRows - 1u) / kXDownRows, kWaves);
            if (y_dtype == Q4DType::BF16) {
                hipLaunchKernelGGL((k_hc_write_norm_down_x_i8_t1_p23<true>), dim3(g1), dim3(kThreads), 0, st, hp, y.dev_ptr, ip,
                                   nwp, h_new, hnw, wdi, wds, wi, dws, inj_new, R, rows, eps);
            } else {
                hipLaunchKernelGGL((k_hc_write_norm_down_x_i8_t1_p23<false>), dim3(g1), dim3(kThreads), 0, st, hp, y.dev_ptr, ip,
                                   nwp, h_new, hnw, wdi, wds, wi, dws, inj_new, R, rows, eps);
            }
            Status sp = hip_err(hipGetLastError(), "hc_write_collapse(p23 write_norm_down)");
            if (!sp.ok()) return sp;
            const auto* const wui = static_cast<const int8_t*>(w.w_up_i8.dev_ptr);
            const auto* const wus = static_cast<const float*>(w.w_up_s.dev_ptr);
            auto* const       xo  = static_cast<uint16_t*>(x_out.dev_ptr);
            const HcCommit    cm{hp, h_new, ip, inj_new};
            if (hc_mt_opt_on()) {
                const uint32_t gxu = detail::moe_grid_avoid_stall(1u, (H + 2u * kUpWaves - 1u) / (2u * kUpWaves), kUpWaves);
                hipLaunchKernelGGL(k_hc_up_mix_x_i8_rd4_vec16_cm_p23, dim3(gxu, 1u), dim3(kUpThreads), 0, st, hnw, dws, wui,
                                   wus, xo, 1u, H, R, cm);
            } else {
                const uint32_t gxu = detail::moe_grid_avoid_stall(1u, (H + 2u * kWaves - 1u) / (2u * kWaves), kWaves);
                hipLaunchKernelGGL((k_hc_up_mix_x_i8_t1_vec16<4u, true>), dim3(gxu), dim3(kThreads), 0, st, hnw, dws, wui, wus,
                                   xo, H, R, cm);
            }
            g_dec_mhc_p2p_p23_launches.fetch_add(1u, std::memory_order_relaxed);
            return hip_err(hipGetLastError(), "hc_write_collapse(p23 up_mix_commit)");
        }
        // ---- [12-7] split: write + RMSNorm once, then the UNFUSED down / up + mix launches, verbatim ----
        // Grid (4, T): one 8-wave block per (stream, token), <= 64 blocks = 512 waves (clear of the 2048-wave window).
        // [P14-W2] On the WMMA-exact path block (0, 0) also zeroes the p1 done slice (no extra launch / memset).
        const XwLayout xl   = xw_layout_x(num_tokens, H, S, R);
        uint32_t*      done = nullptr;
        if (wx) {
            if (!fits(workspace, xl.end)) return bad("wmma_x workspace too small");
            done = reinterpret_cast<uint32_t*>(wsb + xl.done);
        }
        // [P15-W2b] MAGNETO_Q4_HC_MT_OPT: early norm_w load (0-bit-diff).
        const bool early_nw = hc_mt_opt_on();
        if (y_dtype == Q4DType::BF16) {
            if (early_nw) {
                hipLaunchKernelGGL((k_hc_write_norm_x<true, true>), dim3(4u, num_tokens), dim3(kThreads), 0, st, hp,
                                   y.dev_ptr, ip, nwp, hnw, num_tokens, eps, done);
            } else {
                hipLaunchKernelGGL((k_hc_write_norm_x<true, false>), dim3(4u, num_tokens), dim3(kThreads), 0, st, hp,
                                   y.dev_ptr, ip, nwp, hnw, num_tokens, eps, done);
            }
        } else {
            if (early_nw) {
                hipLaunchKernelGGL((k_hc_write_norm_x<false, true>), dim3(4u, num_tokens), dim3(kThreads), 0, st, hp,
                                   y.dev_ptr, ip, nwp, hnw, num_tokens, eps, done);
            } else {
                hipLaunchKernelGGL((k_hc_write_norm_x<false, false>), dim3(4u, num_tokens), dim3(kThreads), 0, st, hp,
                                   y.dev_ptr, ip, nwp, hnw, num_tokens, eps, done);
            }
        }
        Status sn = hip_err(hipGetLastError(), "hc_write_collapse(write_norm)");
        if (!sn.ok()) return sn;
        // hc_write_read_geometry_ok() pins both dispatchers to the vec16-order kernels of the unfused Class X path:
        // down = k_hc_down_x_i8_vec16 (T == 1; same per-row arithmetic as the unfused k_hc_norm_down_x_i8_t1_vec16) /
        // k_hc_down_x_i8_vec16_mt (T >= 2), which also writes the new gains over `inj`; up + mix =
        // k_hc_up_mix_x_i8_t1_vec16 (T == 1) / k_hc_up_mix_x_i8_mt_vec16 (T >= 2), without commit.
        if (wx) {
            return hc_wmma_x_launch(st, w, hnw, dws, ip, reinterpret_cast<float*>(wsb + xl.part),
                                    reinterpret_cast<float*>(wsb + xl.part_inj), done,
                                    static_cast<uint16_t*>(x_out.dev_ptr), num_tokens);
        }
        if (mtw) {  // write + norm above ran with done == nullptr (wx is false): no counter slice is touched
            if (!fits(workspace, xl.part + mt_part_bytes(num_tokens))) return bad("mt_wmma workspace too small");
            return hc_mt_wmma_launch(st, w, hnw, dws, ip, reinterpret_cast<float*>(wsb + xl.part),
                                     static_cast<uint16_t*>(x_out.dev_ptr), num_tokens);
        }
        launch_down_x_i8<4>(st, hnw, w, wi, dws, ip, num_tokens, static_cast<uint32_t>(K), rows,
                            hc_dec_p17_scratch(workspace, num_tokens), p20_part);  // [P17-W3] / [P20-W1]
        sn = hip_err(hipGetLastError(), "hc_write_collapse(down)");
        if (!sn.ok()) return sn;
        launch_up_mix_x_i8<4>(st, hnw, dws, w, static_cast<uint16_t*>(x_out.dev_ptr), num_tokens);
        return hip_err(hipGetLastError(), "hc_write_collapse(up_mix)");
    }

    // ---- [12-3] legacy 3-in-1 (mode 2, A/B only) ----
    // 2 rows per block: 260 rows -> 130 blocks = 1040 waves (as k_hc_norm_down_x_i8_t1_vec16; padding blocks exit).
    const uint32_t g1 = detail::moe_grid_avoid_stall(1u, (rows + kXDownRows - 1u) / kXDownRows, kWaves);
    if (y_dtype == Q4DType::BF16) {
        hipLaunchKernelGGL((k_hc_write_norm_down_x_i8<true>), dim3(g1), dim3(kThreads), 0, st, hp, y.dev_ptr, ip, nwp,
                           h_new, hnw, wdi, wds, wi, dws, inj_new, num_tokens, R, rows, eps);
    } else {
        hipLaunchKernelGGL((k_hc_write_norm_down_x_i8<false>), dim3(g1), dim3(kThreads), 0, st, hp, y.dev_ptr, ip, nwp,
                           h_new, hnw, wdi, wds, wi, dws, inj_new, num_tokens, R, rows, eps);
    }
    Status s = hip_err(hipGetLastError(), "hc_write_collapse(write_norm_down)");
    if (!s.ok()) return s;

    const auto* const wui = static_cast<const int8_t*>(w.w_up_i8.dev_ptr);
    const auto* const wus = static_cast<const float*>(w.w_up_s.dev_ptr);
    auto* const       xo  = static_cast<uint16_t*>(x_out.dev_ptr);
    const HcCommit    cm{hp, h_new, ip, inj_new};
    const uint32_t    gx  = detail::moe_grid_avoid_stall(1u, (H + 2u * kWaves - 1u) / (2u * kWaves), kWaves);
    if (num_tokens == 1u) {
        hipLaunchKernelGGL((k_hc_up_mix_x_i8_t1_vec16<4u, true>), dim3(gx), dim3(kThreads), 0, st, hnw, dws, wui, wus,
                           xo, H, R, cm);
    } else {
        hipLaunchKernelGGL((k_hc_up_mix_x_i8_mt_vec16<4u, true>), dim3(gx, 1u), dim3(kThreads), 0, st, hnw, dws, wui,
                           wus, xo, num_tokens, H, R, cm);
    }
    return hip_err(hipGetLastError(), "hc_write_collapse(up_mix_commit)");
}

// [P14] Class X geometry the post-norm pair below needs (production mHC, T <= 32). No `h` argument: the post-norm half
// never reads h, so the alignment of h is the caller's (hc_p2p_write_norm_supported checks it).
bool hc_from_hn_geometry_ok(const HcWeights& w, uint32_t T) noexcept {
    if (T == 0u || T > 32u) return false;
    if (w.hidden != 2048u || w.hc != 4u || w.lowrank != 256u) return false;
    constexpr uint64_t K = 8192u, R = 256u;
    if (!fits(w.norm_w, K * 2u) || !aligned16(w.norm_w)) return false;
    if (!fits(w.w_down_i8, R * K) || !aligned16(w.w_down_i8) || !fits(w.w_down_s, R * 4u)) return false;
    if (!fits(w.w_up_i8, K * R) || !aligned16(w.w_up_i8) || !fits(w.w_up_s, K * 4u)) return false;
    return fits(w.w_inj, 4u * K * 2u) && aligned16(w.w_inj);
}

// Post-norm half of hc_write_collapse's [12-7] split branch: hn F32 [T, 8192] already at workspace + 0 ->
// down (+ new gains over inj_out) -> up + mix. wmma_x -> hc_wmma_x_launch (its done slice at xw_layout_x().done must be
// zero: the norm launch that produced hn zeroes it), else launch_down_x_i8<4> + launch_up_mix_x_i8<4>.
Status hc_read_from_hn(HipStream& stream, const HcWeights& w, const DeviceView& x_out, const DeviceView& inj_out,
                       const DeviceView& workspace, uint32_t T) {
    if (T == 0u) return Status::Ok();
    if (!hc_from_hn_geometry_ok(w, T)) return bad("read_from_hn: unsupported geometry (need production mHC, T in [1, 32])");
    const uint32_t H = w.hidden, S = w.hc, R = w.lowrank;
    const uint64_t K = uint64_t(S) * H;
    if (!fits(x_out, uint64_t(T) * H * 2u) || !aligned16(x_out)) return bad("read_from_hn: x_out too small / unaligned");
    if (!fits(inj_out, uint64_t(T) * S * 4u)) return bad("read_from_hn: inj_out too small");
    if (!fits(workspace, hc_workspace_bytes(T, H, S, R)) || !aligned16(workspace)) {
        return bad("read_from_hn: workspace too small / unaligned");
    }
    const auto        st      = static_cast<hipStream_t>(stream.native_handle());
    auto* const       wsb     = static_cast<uint8_t*>(workspace.dev_ptr);
    const uint64_t    hn_bytes = q4_align256(uint64_t(T) * K * 4u);
    float*            hnw     = reinterpret_cast<float*>(wsb);
    float*            dws     = reinterpret_cast<float*>(wsb + hn_bytes);
    auto* const       ip      = static_cast<float*>(inj_out.dev_ptr);
    const auto* const wi      = static_cast<const uint16_t*>(w.w_inj.dev_ptr);
    const uint32_t    rows    = R + S;
    if (hc_wmma_x_supported(w, x_out, x_out, T, /*with_inj=*/true)) {
        const XwLayout xl = xw_layout_x(T, H, S, R);
        if (!fits(workspace, xl.end)) return bad("read_from_hn: wmma_x workspace too small");
        return hc_wmma_x_launch(st, w, hnw, dws, ip, reinterpret_cast<float*>(wsb + xl.part),
                                reinterpret_cast<float*>(wsb + xl.part_inj), reinterpret_cast<uint32_t*>(wsb + xl.done),
                                static_cast<uint16_t*>(x_out.dev_ptr), T);
    }
    // [P16-W7] MAGNETO_Q4_HC_MT_WMMA (T = 5..16): atomic-free 3-kernel sequence, NO done slice (the p2p write + norm only zeroes it in
    // the WMMA-exact mode, so this launch must not rely on it). x_out stands in for h (aligned16 check only, as above).
    if (hc_mt_wmma_supported(w, x_out, x_out, T, /*with_inj=*/true)) {
        const XwLayout xl = xw_layout_x(T, H, S, R);
        if (!fits(workspace, xl.part + mt_part_bytes(T))) return bad("read_from_hn: mt_wmma workspace too small");
        return hc_mt_wmma_launch(st, w, hnw, dws, ip, reinterpret_cast<float*>(wsb + xl.part),
                                 static_cast<uint16_t*>(x_out.dev_ptr), T);
    }
    // [P17-W1] hn is already at workspace + 0 (the P2P write + norm launch): down + up + mix in ONE 64-WG launch (y_mode 3).
    if (hc_du64_ok(w, nullptr, nullptr, Q4DType::BF16, &inj_out, x_out, workspace, T, 3u)) {
        return hc_du64_launch(stream, w, nullptr, nullptr, Q4DType::BF16, &inj_out, x_out, workspace, T, kQ4RmsEps, 3u);
    }
    launch_down_x_i8<4>(st, hnw, w, wi, dws, ip, T, static_cast<uint32_t>(K), rows, hc_dec_p17_scratch(workspace, T),
                        hc_p20_down_scratch(w, workspace, T, /*with_inj=*/true));  // [P17-W3] / [P20-W1]
    Status s = hip_err(hipGetLastError(), "hc_read_from_hn(down)");
    if (!s.ok()) return s;
    launch_up_mix_x_i8<4>(st, hnw, dws, w, static_cast<uint16_t*>(x_out.dev_ptr), T);
    return hip_err(hipGetLastError(), "hc_read_from_hn(up_mix)");
}

// ---------------------------------------------------------------------------------------------------------
// Class F (prefill) building blocks. Everything here is SIMT elementwise glue around hipBLASLt GEMMs.
// ---------------------------------------------------------------------------------------------------------
// Deterministic block sum (same reduction order as qwen4_rmsnorm.hip: wave32 butterfly, waves in ascending order).
template <uint32_t kT>
__device__ __forceinline__ float block_sum_f(float v, float* red) {
    v = wave32_sum(v);
    if constexpr (kT == 32u) {
        return v;
    } else {
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t wid  = threadIdx.x >> 5;
        if (lane == 0u) red[wid] = v;
        q4_lds_barrier();
        float s = red[0];
#pragma unroll
        for (uint32_t i = 1u; i < kT / 32u; ++i) s += red[i];
        q4_lds_barrier();
        return s;
    }
}

// hn = hc_norm(h) (zero-centered, per-stream weights; strided reduction across kT threads) in ONE pass, plus
// the hi / lo BF16 split of hn: hi = bf16(hn), lo = bf16(hn - float(hi)). One workgroup per (token, stream) group.
template <uint32_t kT>
__global__ __launch_bounds__(kT) void k_hc_norm_split(const uint16_t* __restrict__ h, const uint16_t* __restrict__ w,
                                                      float* __restrict__ hn, uint16_t* __restrict__ hn_hi,
                                                      uint16_t* __restrict__ hn_lo, uint32_t num_groups,
                                                      uint32_t hidden, uint32_t hc, float eps) {
    __shared__ float red[kT / 32u];
    const uint32_t g = blockIdx.x;
    if (g >= num_groups) return;
    const uint64_t base  = uint64_t(g) * hidden;
    const uint64_t wbase = uint64_t(g % hc) * hidden;
    float          ss    = 0.0f;
    for (uint32_t c = threadIdx.x; c < hidden; c += kT) {
        const float v = bf2f(h[base + c]);
        ss            = fmaf(v, v, ss);
    }
    ss            = block_sum_f<kT>(ss, red);
    const float r = 1.0f / sqrtf(ss / float(hidden) + eps);
    for (uint32_t c = threadIdx.x; c < hidden; c += kT) {
        const float    v  = bf2f(h[base + c]);
        const float    o  = (v * r) * (1.0f + bf2f(w[wbase + c]));
        const uint16_t oh = f2bf_rne(o);
        hn[base + c]      = o;
        hn_hi[base + c]   = oh;
        hn_lo[base + c]   = f2bf_rne(o - bf2f(oh));
    }
}

// inj[t, s] = 2 sigmoid((W_inj[s] . hn[t]) / hc) for hc == 4: F32 hn x exact BF16 weights, one workgroup per token,
// K split over 8 waves (thread tid owns chunks (j * 256 + tid) * 8), wave32 butterfly + wave-ascending LDS merge.
__global__ __launch_bounds__(kThreads) void k_hc_inj_f(const float* __restrict__ hn, const uint16_t* __restrict__ w_inj,
                                                       float* __restrict__ inj, uint32_t K, float inv_hc, uint32_t num_tokens) {
    __shared__ float red[kWaves * 4u];
    if (blockIdx.x >= num_tokens) return;  // block-uniform, before the barrier
    const uint32_t t    = blockIdx.x;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid  = threadIdx.x >> 5;
    const float*   xr   = hn + uint64_t(t) * K;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t c = threadIdx.x * 8u; c < K; c += kThreads * 8u) {
        const float4 x0 = *reinterpret_cast<const float4*>(xr + c);
        const float4 x1 = *reinterpret_cast<const float4*>(xr + c + 4u);
        a0 = dot8(*reinterpret_cast<const uint4*>(w_inj + c), x0, x1, a0);
        a1 = dot8(*reinterpret_cast<const uint4*>(w_inj + uint64_t(K) + c), x0, x1, a1);
        a2 = dot8(*reinterpret_cast<const uint4*>(w_inj + 2ull * K + c), x0, x1, a2);
        a3 = dot8(*reinterpret_cast<const uint4*>(w_inj + 3ull * K + c), x0, x1, a3);
    }
    a0 = wave32_sum(a0);
    a1 = wave32_sum(a1);
    a2 = wave32_sum(a2);
    a3 = wave32_sum(a3);
    if (lane == 0u) {
        red[wid * 4u + 0u] = a0;
        red[wid * 4u + 1u] = a1;
        red[wid * 4u + 2u] = a2;
        red[wid * 4u + 3u] = a3;
    }
    q4_lds_barrier();
    if (threadIdx.x < 4u) {
        float z = red[threadIdx.x];
#pragma unroll
        for (uint32_t i = 1u; i < kWaves; ++i) z += red[i * 4u + threadIdx.x];
        inj[uint64_t(t) * 4u + threadIdx.x] = 2.0f * sigmoid_f32(z * inv_hc);
    }
}

// d = silu(d_raw / hc) (F32), then the hi / lo BF16 split of d (the up GEMM's A operand).
__global__ __launch_bounds__(256) void k_hc_silu_split(const float* __restrict__ d_raw, uint16_t* __restrict__ d_hi,
                                                       uint16_t* __restrict__ d_lo, uint64_t n, float inv_hc) {
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float    d  = silu_f32_fast(d_raw[i] * inv_hc);
        const uint16_t dh = f2bf_rne(d);
        d_hi[i]           = dh;
        d_lo[i]           = f2bf_rne(d - bf2f(dh));
    }
}

// x[t, d] = bf16( (sum_s sigmoid(u_raw[t, s*H + d]) * hn[t, s*H + d]) / hc ), thread -> one (t, d).
__global__ __launch_bounds__(256) void k_hc_up_epilogue(const float* __restrict__ u_raw, const float* __restrict__ hn,
                                                        uint16_t* __restrict__ x_out, uint64_t n, uint32_t hidden,
                                                        uint32_t hc) {
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint64_t t    = i / hidden;
        const uint64_t d    = i % hidden;
        const uint64_t base = t * hc * hidden + d;
        float          acc  = 0.0f;
        for (uint32_t s = 0u; s < hc; ++s) {
            const uint64_t j = base + uint64_t(s) * hidden;
            acc              = fmaf(sigmoid_f32(u_raw[j]), hn[j], acc);
        }
        x_out[i] = f2bf_rne(acc / float(hc));
    }
}

// Fused Class F norm + split + optional w_inj dot for hc == 4, H == 2048, 16B-aligned h & norm_w.
// Block 256 (8 waves) owns one token: 4 streams x 2 waves (64 threads/stream, 4 uint4 chunks = 32 BF16/thread).
template <bool kWithInj>
__global__ __launch_bounds__(kThreads) void k_hc_norm_split_inj(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, const uint16_t* __restrict__ w_inj,
    float* __restrict__ hn, uint16_t* __restrict__ hn_hi, uint16_t* __restrict__ hn_lo, float* __restrict__ inj,
    uint32_t num_tokens, float eps) {
    __shared__ float s_ss[4u][2u];
    __shared__ float s_red[kWaves * 4u];
    const uint32_t t = blockIdx.x;
    if (t >= num_tokens) return;  // block-uniform before any barrier
    constexpr uint32_t kH = 2048u;
    constexpr uint32_t kS = 4u;
    constexpr uint32_t kK = kS * kH;  // 8192

    const uint32_t tid  = threadIdx.x;
    const uint32_t s    = tid >> 6;         // stream 0..3
    const uint32_t lt   = tid & 63u;        // local thread in stream 0..63
    const uint32_t lw   = (tid >> 5) & 1u;  // wave within stream 0..1
    const uint32_t lane = tid & 31u;
    const uint32_t wid  = tid >> 5;

    const uint64_t stream_off = (uint64_t(t) * kS + s) * kH;
    const uint64_t norm_off   = uint64_t(s) * kH;

    uint4 hv[4];
    float ss = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t c = (j * 64u + lt) * 8u;
        const uint4    v = *reinterpret_cast<const uint4*>(h + stream_off + c);
        hv[j]            = v;
        float x0 = bf_lo(v.x), x1 = bf_hi(v.x), x2 = bf_lo(v.y), x3 = bf_hi(v.y);
        float x4 = bf_lo(v.z), x5 = bf_hi(v.z), x6 = bf_lo(v.w), x7 = bf_hi(v.w);
        ss = fmaf(x0, x0, ss); ss = fmaf(x1, x1, ss); ss = fmaf(x2, x2, ss); ss = fmaf(x3, x3, ss);
        ss = fmaf(x4, x4, ss); ss = fmaf(x5, x5, ss); ss = fmaf(x6, x6, ss); ss = fmaf(x7, x7, ss);
    }
    ss = wave32_sum(ss);
    if (lane == 0u) s_ss[s][lw] = ss;
    q4_lds_barrier();
    const float r = 1.0f / sqrtf((s_ss[s][0] + s_ss[s][1]) * (1.0f / float(kH)) + eps);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t c  = (j * 64u + lt) * 8u;
        const uint4    v  = hv[j];
        const uint4    nw = *reinterpret_cast<const uint4*>(norm_w + norm_off + c);
        const float    o0 = (bf_lo(v.x) * r) * (1.0f + bf_lo(nw.x));
        const float    o1 = (bf_hi(v.x) * r) * (1.0f + bf_hi(nw.x));
        const float    o2 = (bf_lo(v.y) * r) * (1.0f + bf_lo(nw.y));
        const float    o3 = (bf_hi(v.y) * r) * (1.0f + bf_hi(nw.y));
        const float    o4 = (bf_lo(v.z) * r) * (1.0f + bf_lo(nw.z));
        const float    o5 = (bf_hi(v.z) * r) * (1.0f + bf_hi(nw.z));
        const float    o6 = (bf_lo(v.w) * r) * (1.0f + bf_lo(nw.w));
        const float    o7 = (bf_hi(v.w) * r) * (1.0f + bf_hi(nw.w));

        const uint64_t goff = stream_off + c;
        *reinterpret_cast<float4*>(hn + goff + 0u) = make_float4(o0, o1, o2, o3);
        *reinterpret_cast<float4*>(hn + goff + 4u) = make_float4(o4, o5, o6, o7);

        const uint32_t h0 = bf_pack2(o0, o1), h1 = bf_pack2(o2, o3), h2 = bf_pack2(o4, o5), h3 = bf_pack2(o6, o7);
        *reinterpret_cast<uint4*>(hn_hi + goff) = make_uint4(h0, h1, h2, h3);

        const uint32_t l0 = bf_pack2(o0 - bf_lo(h0), o1 - bf_hi(h0));
        const uint32_t l1 = bf_pack2(o2 - bf_lo(h1), o3 - bf_hi(h1));
        const uint32_t l2 = bf_pack2(o4 - bf_lo(h2), o5 - bf_hi(h2));
        const uint32_t l3 = bf_pack2(o6 - bf_lo(h3), o7 - bf_hi(h3));
        *reinterpret_cast<uint4*>(hn_lo + goff) = make_uint4(l0, l1, l2, l3);

        if constexpr (kWithInj) {
            const float4   x0   = make_float4(o0, o1, o2, o3);
            const float4   x1   = make_float4(o4, o5, o6, o7);
            const uint64_t col8 = norm_off + c;
            a0 = dot8(*reinterpret_cast<const uint4*>(w_inj + col8), x0, x1, a0);
            a1 = dot8(*reinterpret_cast<const uint4*>(w_inj + uint64_t(kK) + col8), x0, x1, a1);
            a2 = dot8(*reinterpret_cast<const uint4*>(w_inj + 2ull * kK + col8), x0, x1, a2);
            a3 = dot8(*reinterpret_cast<const uint4*>(w_inj + 3ull * kK + col8), x0, x1, a3);
        }
    }
    if constexpr (kWithInj) {
        a0 = wave32_sum(a0);
        a1 = wave32_sum(a1);
        a2 = wave32_sum(a2);
        a3 = wave32_sum(a3);
        if (lane == 0u) {
            s_red[wid * 4u + 0u] = a0;
            s_red[wid * 4u + 1u] = a1;
            s_red[wid * 4u + 2u] = a2;
            s_red[wid * 4u + 3u] = a3;
        }
        q4_lds_barrier();
        if (tid < 4u) {
            float z = s_red[tid];
#pragma unroll
            for (uint32_t i = 1u; i < kWaves; ++i) z += s_red[i * 4u + tid];
            inj[uint64_t(t) * 4u + tid] = 2.0f * sigmoid_f32(z * 0.25f);
        }
    }
}

// Vectorized Class F epilogue for hc == 4, H % 4 == 0, 16B-aligned u_raw & hn, 8B-aligned x_out.
__global__ __launch_bounds__(256) void k_hc_up_epilogue_vec4(const float* __restrict__ u_raw,
                                                             const float* __restrict__ hn,
                                                             uint16_t* __restrict__ x_out, uint32_t num_tokens,
                                                             uint32_t hidden) {
    const uint32_t t = blockIdx.y;
    const uint32_t d = (blockIdx.x * 256u + threadIdx.x) * 4u;
    if (t >= num_tokens || d >= hidden) return;
    const uint64_t base = uint64_t(t) * 4u * hidden + d;
    float          a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint64_t j  = base + uint64_t(s) * hidden;
        const float4   uv = *reinterpret_cast<const float4*>(u_raw + j);
        const float4   hv = *reinterpret_cast<const float4*>(hn + j);
        a0 = fmaf(sigmoid_f32_fast(uv.x), hv.x, a0);
        a1 = fmaf(sigmoid_f32_fast(uv.y), hv.y, a1);
        a2 = fmaf(sigmoid_f32_fast(uv.z), hv.z, a2);
        a3 = fmaf(sigmoid_f32_fast(uv.w), hv.w, a3);
    }
    const uint32_t p0 = bf_pack2(a0 * 0.25f, a1 * 0.25f);
    const uint32_t p1 = bf_pack2(a2 * 0.25f, a3 * 0.25f);
    *reinterpret_cast<uint2*>(x_out + uint64_t(t) * hidden + d) = make_uint2(p0, p1);
}

// 8-wide Class F epilogue for hc == 4, H % 8 == 0, 16B-aligned u_raw, hn & x_out: thread -> 8 columns (16 x 16 B
// loads in flight, one 16 B store). Per element the exact arithmetic of k_hc_up_epilogue_vec4.
__global__ __launch_bounds__(256) void k_hc_up_epilogue_vec8(const float* __restrict__ u_raw,
                                                             const float* __restrict__ hn,
                                                             uint16_t* __restrict__ x_out, uint32_t num_tokens,
                                                             uint32_t hidden) {
    const uint32_t t = blockIdx.y;
    const uint32_t d = (blockIdx.x * 256u + threadIdx.x) * 8u;
    if (t >= num_tokens || d >= hidden) return;  // stall-avoidance padding rows / tail threads; no barriers
    const uint64_t base = uint64_t(t) * 4u * hidden + d;
    float          a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint64_t j   = base + uint64_t(s) * hidden;
        const float4   uv0 = *reinterpret_cast<const float4*>(u_raw + j);
        const float4   uv1 = *reinterpret_cast<const float4*>(u_raw + j + 4u);
        const float4   hv0 = *reinterpret_cast<const float4*>(hn + j);
        const float4   hv1 = *reinterpret_cast<const float4*>(hn + j + 4u);
        a0 = fmaf(sigmoid_f32_fast(uv0.x), hv0.x, a0);
        a1 = fmaf(sigmoid_f32_fast(uv0.y), hv0.y, a1);
        a2 = fmaf(sigmoid_f32_fast(uv0.z), hv0.z, a2);
        a3 = fmaf(sigmoid_f32_fast(uv0.w), hv0.w, a3);
        a4 = fmaf(sigmoid_f32_fast(uv1.x), hv1.x, a4);
        a5 = fmaf(sigmoid_f32_fast(uv1.y), hv1.y, a5);
        a6 = fmaf(sigmoid_f32_fast(uv1.z), hv1.z, a6);
        a7 = fmaf(sigmoid_f32_fast(uv1.w), hv1.w, a7);
    }
    const uint32_t p0 = bf_pack2(a0 * 0.25f, a1 * 0.25f);
    const uint32_t p1 = bf_pack2(a2 * 0.25f, a3 * 0.25f);
    const uint32_t p2 = bf_pack2(a4 * 0.25f, a5 * 0.25f);
    const uint32_t p3 = bf_pack2(a6 * 0.25f, a7 * 0.25f);
    *reinterpret_cast<uint4*>(x_out + uint64_t(t) * hidden + d) = make_uint4(p0, p1, p2, p3);
}

// ---------------------------------------------------------------------------------------------------------
// Fused Class F (hc == 4, H == 2048, lowrank % 16 == 0 && lowrank <= 256): two BF16 WMMA kernels, no hipBLASLt.
// gfx1201 wave32 v_wmma_f32_16x16x16_bf16, acc = wmma(wf, xf, acc): lane (l_idx = lane & 15, h_hlf = lane >> 4)
// feeds row l_idx (K elements c_loc * 8 .. +7) of both operands and receives acc[j] = C[xf row l_idx][wf row
// h_hlf * 8 + j] (same map as dense_gemv.hip dense_wmma_store_row8 / qwen4_moe_fp8_wmma.hip store_mid8). wf = weight
// rows, xf = token rows, so every lane owns ONE token and 8 contiguous outputs: 16 B h / norm_w / x_out accesses and
// 2 x float4 d stores.
// ---------------------------------------------------------------------------------------------------------
typedef float  v8f32  __attribute__((ext_vector_type(8)));
typedef __bf16 v8bf16 __attribute__((ext_vector_type(8)));

constexpr uint32_t kFBM = 16u;          // tokens per tile (one WMMA M/N edge)
constexpr uint32_t kFH  = 2048u;        // hidden (fused path only)
constexpr uint32_t kFK  = 4u * kFH;     // hc * H = 8192
constexpr uint32_t kFBK = 128u;         // down-kernel K chunk: 16 tokens x 128 = one uint4 per thread
constexpr uint32_t kFBC = kWaves * 16u; // up-kernel hidden columns per block (wave -> 16 columns)

__device__ __forceinline__ v8bf16 u4_to_v8bf16(uint4 u) { return __builtin_bit_cast(v8bf16, u); }

// Bit-exact int8x8 -> 8 BF16 vector: every int8 in [-128, 127] has <= 7 significant bits, so its FP32 top 16 bits
// equal its BF16 representation with zero rounding error.
__device__ __forceinline__ v8bf16 i8x8_to_v8bf16(uint2 wv) {
    const int32_t w0 = static_cast<int32_t>(wv.x);
    const int32_t w1 = static_cast<int32_t>(wv.y);
    auto pair = [](int32_t a, int32_t b) -> uint32_t {
        const uint32_t ha = __float_as_uint(static_cast<float>(a)) >> 16;
        const uint32_t hb = __float_as_uint(static_cast<float>(b)) & 0xFFFF0000u;
        return ha | hb;
    };
    return __builtin_bit_cast(v8bf16, make_uint4(
        pair(static_cast<int8_t>(w0),       static_cast<int8_t>(w0 >> 8)),
        pair(static_cast<int8_t>(w0 >> 16), static_cast<int8_t>(w0 >> 24)),
        pair(static_cast<int8_t>(w1),       static_cast<int8_t>(w1 >> 8)),
        pair(static_cast<int8_t>(w1 >> 16), static_cast<int8_t>(w1 >> 24))));
}

__device__ __forceinline__ v8f32 wmma_bf16(v8bf16 a, v8bf16 b, v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

// Wave-private LDS hand-off (s_w[wid] is written and read by its own wave only; DS ops of one wave execute in order):
// a wavefront-scope compiler fence on BOTH sides of every write phase (WAR vs the previous reads, RAW for the next).
__device__ __forceinline__ void q4_wave_lds_fence() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
#endif
}

// acc += W_down[16 rows, 64 K] (wave-private sw, [r][c ^ (r & 7)]) x hn_{hi, lo}[16 tokens, same 64 K] for the kh-th
// 64-wide half of the 128-wide chunk ([tm][c ^ tm]): 4 K-steps x (hi, lo).
__device__ __forceinline__ v8f32 down_wmma_k64(const uint4 (&sw)[16][8], const uint4 (&shi)[kFBM][kFBK / 8u],
                                               const uint4 (&slo)[kFBM][kFBK / 8u], uint32_t kh, uint32_t l_idx,
                                               uint32_t h_hlf, v8f32 acc) {
#pragma unroll
    for (uint32_t ks = 0u; ks < 4u; ++ks) {
        const uint32_t c_loc = ks * 2u + h_hlf;
        const uint32_t xc    = (kh * 8u + c_loc) ^ l_idx;
        const v8bf16   wf    = u4_to_v8bf16(sw[l_idx][c_loc ^ (l_idx & 7u)]);
        acc = wmma_bf16(wf, u4_to_v8bf16(shi[l_idx][xc]), acc);
        acc = wmma_bf16(wf, u4_to_v8bf16(slo[l_idx][xc]), acc);
    }
    return acc;
}

// One wave's 16 x 64 W_down group (rows q * 4 + sub_r, q = 0..3, of the tile; p = &W_down[tile row sub_r, column
// k0 + kh * 64 + sub_c * 8]): 4 named uint4 (no private array), 128 B coalesced per 8 lanes.
__device__ __forceinline__ void load_w4(const uint16_t* __restrict__ p, uint4& a, uint4& b, uint4& c, uint4& d) {
    a = *reinterpret_cast<const uint4*>(p);
    b = *reinterpret_cast<const uint4*>(p + 4ull * kFK);
    c = *reinterpret_cast<const uint4*>(p + 8ull * kFK);
    d = *reinterpret_cast<const uint4*>(p + 12ull * kFK);
}

// Stage a load_w4 group into the wave-private sw ([r][c ^ (r & 7)]), fenced on both sides (WAR / RAW).
__device__ __forceinline__ void stage_w4(uint4 (&sw)[16][8], uint32_t sub_r, uint32_t sub_c, uint4 a, uint4 b,
                                         uint4 c, uint4 d) {
    q4_wave_lds_fence();
    sw[sub_r][sub_c ^ (sub_r & 7u)]               = a;
    sw[sub_r + 4u][sub_c ^ ((sub_r + 4u) & 7u)]   = b;
    sw[sub_r + 8u][sub_c ^ ((sub_r + 8u) & 7u)]   = c;
    sw[sub_r + 12u][sub_c ^ ((sub_r + 12u) & 7u)] = d;
    q4_wave_lds_fence();
}

// d[t, r_base + 8 h_hlf + j] = silu(acc[j] / 4) for the lane's token row (dst = &d[t, r_base + 8 h_hlf], 16 B aligned).
__device__ __forceinline__ void store_silu8(float* __restrict__ dst, v8f32 a) {
    *reinterpret_cast<float4*>(dst) = make_float4(silu_f32_fast(a[0] * 0.25f), silu_f32_fast(a[1] * 0.25f),
                                                  silu_f32_fast(a[2] * 0.25f), silu_f32_fast(a[3] * 0.25f));
    *reinterpret_cast<float4*>(dst + 4) = make_float4(silu_f32_fast(a[4] * 0.25f), silu_f32_fast(a[5] * 0.25f),
                                                      silu_f32_fast(a[6] * 0.25f), silu_f32_fast(a[7] * 0.25f));
}

// Kernel 1: norm + hi/lo split + W_down WMMA (+ exact F32 W_inj dot). grid (ceil(T / 16))', block 256 -> 16 tokens.
//   pass 1: wave -> 8 (token, stream) rows, 32 lanes x 16 B per load (512 B coalesced), wave32 sum -> r_inv
//           (s_rinv in LDS + r_inv[T, 4] F32 for kernel 2).
//   pass 2: K = 8192 in 128-wide chunks (the stream s = k0 / 2048 is chunk-uniform). Thread (tm = tid / 16, c8 = tid %
//           16) loads ONE uint4 of h and of norm_w, forms hn = (h r) (1 + w) in F32, writes hn_hi / hn_lo (zeros for
//           tail tokens) to LDS and (kWithInj) accumulates the 4 W_inj dots from the exact F32 hn. Wave w owns the
//           W_down row tiles 16 w and 16 (w + 8) (active when < lowrank: all 16 tiles of lowrank = 256 in ONE pass
//           over h), staged through wave-private LDS with 128 B coalesced row segments.
//   epilogue: d[t, r] = silu(z / 4) (F32 [T, lowrank]); inj = 2 sigmoid(z_inj / 4) via a 16-lane butterfly.
// LDS 24,832 B (2 blocks / CU). Deterministic: fixed chunk order, fixed WMMA sequence, fixed butterfly.
template <bool kWithInj>
__global__ __launch_bounds__(kThreads) void k_hc_norm_down_wmma_f(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, const uint16_t* __restrict__ w_down,
    const uint16_t* __restrict__ w_inj, float* __restrict__ r_inv, float* __restrict__ d, float* __restrict__ inj,
    uint32_t num_tokens, uint32_t lowrank, float eps) {
    __shared__ float s_rinv[kFBM][4];          //    256 B
    __shared__ uint4 s_hi[kFBM][kFBK / 8u];    //  4,096 B  hn_hi chunk, [tm][c ^ tm]
    __shared__ uint4 s_lo[kFBM][kFBK / 8u];    //  4,096 B  hn_lo chunk, [tm][c ^ tm]
    __shared__ uint4 s_w[kWaves][16][8];       // 16,384 B  wave-private W_down 16 x 64 tiles, [r][c ^ (r & 7)]
    const uint32_t t0 = blockIdx.x * kFBM;
    if (t0 >= num_tokens) return;  // block-uniform (stall-avoidance padding), before any barrier
    const uint32_t  m_valid = (num_tokens - t0) < kFBM ? (num_tokens - t0) : kFBM;
    const uint32_t  tid     = threadIdx.x;
    const uint32_t  lane    = tid & 31u;
    const uint32_t  wid     = tid >> 5;
    const uint16_t* hb      = h + uint64_t(t0) * kFK;

    // ---- pass 1: r_inv[t, s] = 1 / sqrt(mean_c h[t, s, c]^2 + eps) ----
#pragma unroll 1
    for (uint32_t q = 0u; q < 8u; ++q) {
        const uint32_t g  = wid * 8u + q;
        const uint32_t tm = g >> 2;
        const uint32_t s  = g & 3u;
        float          r  = 0.0f;
        if (tm < m_valid) {  // wave-uniform
            const uint16_t* row = hb + uint64_t(tm) * kFK + s * kFH + lane * 8u;
            float           ss  = 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint4 v  = *reinterpret_cast<const uint4*>(row + i * 256u);
                const float x0 = bf_lo(v.x), x1 = bf_hi(v.x), x2 = bf_lo(v.y), x3 = bf_hi(v.y);
                const float x4 = bf_lo(v.z), x5 = bf_hi(v.z), x6 = bf_lo(v.w), x7 = bf_hi(v.w);
                ss = fmaf(x0, x0, ss); ss = fmaf(x1, x1, ss); ss = fmaf(x2, x2, ss); ss = fmaf(x3, x3, ss);
                ss = fmaf(x4, x4, ss); ss = fmaf(x5, x5, ss); ss = fmaf(x6, x6, ss); ss = fmaf(x7, x7, ss);
            }
            ss = wave32_sum(ss);
            r  = 1.0f / sqrtf(ss * (1.0f / float(kFH)) + eps);
            if (lane == 0u) r_inv[uint64_t(t0 + tm) * 4u + s] = r;
        }
        if (lane == 0u) s_rinv[tm][s] = r;  // 0 for tail tokens
    }
    q4_lds_barrier();

    // ---- pass 2: streamed K chunks -> hn hi/lo (LDS) -> W_down WMMA ----
    const uint32_t  tm     = tid >> 4;  // staging token row (16 threads per row: tm = 2 wid + h_hlf)
    const uint32_t  c8     = tid & 15u; // staging uint4 column within the 128-wide chunk
    const bool      row_ok = tm < m_valid;
    const uint32_t  h_hlf  = lane >> 4;
    const uint32_t  l_idx  = lane & 15u;
    const uint32_t  sub_r  = lane >> 3;  // W_down staging: 4 rows x 128 B per load
    const uint32_t  sub_c  = lane & 7u;
    const uint32_t  r_t0   = wid * 16u;
    const uint32_t  r_t1   = r_t0 + kWaves * 16u;
    const bool      has0   = r_t0 < lowrank;  // wave-uniform
    const bool      has1   = r_t1 < lowrank;  // wave-uniform
    const uint16_t* hrow   = hb + uint64_t(row_ok ? tm : 0u) * kFK + c8 * 8u;
    const uint16_t* nwp    = norm_w + c8 * 8u;
    const uint16_t* wd0    = w_down + uint64_t(has0 ? (r_t0 + sub_r) : 0u) * kFK + sub_c * 8u;
    const uint16_t* wd1    = w_down + uint64_t(has1 ? (r_t1 + sub_r) : 0u) * kFK + sub_c * 8u;
    const uint4     z4     = make_uint4(0u, 0u, 0u, 0u);
    const v8f32     z8     = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32           acc0   = z8;
    v8f32           acc1   = z8;
    [[maybe_unused]] float ia0 = 0.0f, ia1 = 0.0f, ia2 = 0.0f, ia3 = 0.0f;

#pragma unroll 1
    for (uint32_t k0 = 0u; k0 < kFK; k0 += kFBK) {
        // Activation-side loads first (hn needs only these), then the first W_down group (tile 0, kh 0), whose
        // latency hides behind the hn split + block barrier. No private arrays anywhere (PRIV = 0).
        const uint4 hv = row_ok ? *reinterpret_cast<const uint4*>(hrow + k0) : z4;
        const uint4 nw = *reinterpret_cast<const uint4*>(nwp + k0);
        [[maybe_unused]] uint4 wi0 = z4, wi1 = z4, wi2 = z4, wi3 = z4;
        if constexpr (kWithInj) {
            const uint16_t* wip = w_inj + k0 + c8 * 8u;
            wi0 = *reinterpret_cast<const uint4*>(wip);
            wi1 = *reinterpret_cast<const uint4*>(wip + uint64_t(kFK));
            wi2 = *reinterpret_cast<const uint4*>(wip + 2ull * kFK);
            wi3 = *reinterpret_cast<const uint4*>(wip + 3ull * kFK);
        }
        uint4 wq0 = z4, wq1 = z4, wq2 = z4, wq3 = z4;  // current W_down group
        uint4 wn0 = z4, wn1 = z4, wn2 = z4, wn3 = z4;  // next W_down group (in flight during the current WMMAs)
        if (has0) load_w4(wd0 + k0, wq0, wq1, wq2, wq3);  // wave-uniform

        const float r  = s_rinv[tm][k0 / kFH];
        const float o0 = (bf_lo(hv.x) * r) * (1.0f + bf_lo(nw.x));
        const float o1 = (bf_hi(hv.x) * r) * (1.0f + bf_hi(nw.x));
        const float o2 = (bf_lo(hv.y) * r) * (1.0f + bf_lo(nw.y));
        const float o3 = (bf_hi(hv.y) * r) * (1.0f + bf_hi(nw.y));
        const float o4 = (bf_lo(hv.z) * r) * (1.0f + bf_lo(nw.z));
        const float o5 = (bf_hi(hv.z) * r) * (1.0f + bf_hi(nw.z));
        const float o6 = (bf_lo(hv.w) * r) * (1.0f + bf_lo(nw.w));
        const float o7 = (bf_hi(hv.w) * r) * (1.0f + bf_hi(nw.w));
        uint4 hi = z4;
        uint4 lo = z4;
        if (row_ok) {
            hi = make_uint4(bf_pack2(o0, o1), bf_pack2(o2, o3), bf_pack2(o4, o5), bf_pack2(o6, o7));
            lo = make_uint4(bf_pack2(o0 - bf_lo(hi.x), o1 - bf_hi(hi.x)), bf_pack2(o2 - bf_lo(hi.y), o3 - bf_hi(hi.y)),
                            bf_pack2(o4 - bf_lo(hi.z), o5 - bf_hi(hi.z)), bf_pack2(o6 - bf_lo(hi.w), o7 - bf_hi(hi.w)));
        }
        s_hi[tm][c8 ^ tm] = hi;  // tail tokens stage zeros: WMMA never sees stale LDS
        s_lo[tm][c8 ^ tm] = lo;
        if constexpr (kWithInj) {
            const float4 x0 = make_float4(o0, o1, o2, o3);
            const float4 x1 = make_float4(o4, o5, o6, o7);
            ia0 = dot8(wi0, x0, x1, ia0);
            ia1 = dot8(wi1, x0, x1, ia1);
            ia2 = dot8(wi2, x0, x1, ia2);
            ia3 = dot8(wi3, x0, x1, ia3);
        }
        q4_lds_barrier();  // hn hi / lo chunk visible

        // Groups (tile, kh) = (0, 0) -> (0, 1) -> (1, 0) -> (1, 1); each one's successor is loaded before its WMMAs.
        // has1 implies has0 (r_t1 > r_t0). Per accumulator the K order is kh 0 then kh 1, as before.
        if (has0) {  // wave-uniform
            load_w4(wd0 + k0 + 64u, wn0, wn1, wn2, wn3);
            stage_w4(s_w[wid], sub_r, sub_c, wq0, wq1, wq2, wq3);
            acc0 = down_wmma_k64(s_w[wid], s_hi, s_lo, 0u, l_idx, h_hlf, acc0);
            if (has1) load_w4(wd1 + k0, wq0, wq1, wq2, wq3);  // wave-uniform
            stage_w4(s_w[wid], sub_r, sub_c, wn0, wn1, wn2, wn3);
            acc0 = down_wmma_k64(s_w[wid], s_hi, s_lo, 1u, l_idx, h_hlf, acc0);
            if (has1) {  // wave-uniform
                load_w4(wd1 + k0 + 64u, wn0, wn1, wn2, wn3);
                stage_w4(s_w[wid], sub_r, sub_c, wq0, wq1, wq2, wq3);
                acc1 = down_wmma_k64(s_w[wid], s_hi, s_lo, 0u, l_idx, h_hlf, acc1);
                stage_w4(s_w[wid], sub_r, sub_c, wn0, wn1, wn2, wn3);
                acc1 = down_wmma_k64(s_w[wid], s_hi, s_lo, 1u, l_idx, h_hlf, acc1);
            }
        }
        q4_lds_barrier();  // every wave is done with s_hi / s_lo (and s_w) before the next chunk overwrites them
    }

    if constexpr (kWithInj) {
        // Lanes c8 = 0..15 of a half-wave own token tm: xor 1, 2, 4, 8 never crosses the half (all 32 lanes shuffle).
        ia0 = group16_sum(ia0);
        ia1 = group16_sum(ia1);
        ia2 = group16_sum(ia2);
        ia3 = group16_sum(ia3);
        if (c8 == 0u && row_ok) {
            float* ip = inj + uint64_t(t0 + tm) * 4u;
            ip[0] = 2.0f * sigmoid_f32(ia0 * 0.25f);
            ip[1] = 2.0f * sigmoid_f32(ia1 * 0.25f);
            ip[2] = 2.0f * sigmoid_f32(ia2 * 0.25f);
            ip[3] = 2.0f * sigmoid_f32(ia3 * 0.25f);
        }
    }
    if (l_idx < m_valid) {
        float* drow = d + uint64_t(t0 + l_idx) * lowrank + h_hlf * 8u;
        if (has0) store_silu8(drow + r_t0, acc0);
        if (has1) store_silu8(drow + r_t1, acc1);
    }
}

// ---------------------------------------------------------------------------------------------------------
// BM = 32 variants (MAGNETO_Q4_MHC_BM32, default ON, T >= 32; MAGNETO_Q4_MHC_BM64=0 is honored as a disable alias).
// One block owns 32 tokens (2 WMMA M tiles), so every W tile (W_down 16 x K, W_up 16 x r) fetched from global memory
// and staged through wave-private LDS feeds 2 token tiles (2x fewer W loads / stages than kFBM = 16) while the
// per-wave accumulators stay at 4 (down) / 6 (up) v8f32 and one token per staging thread keeps every live range
// short (zero spills). Per-accumulator WMMA sequence, hn / d hi-lo split, r_inv, silu, sigmoid and every fold are
// the kFBM = 16 kernels' arithmetic verbatim => d, x_out, r_inv AND inj are bitwise equal to the kFBM = 16 kernels
// (MAGNETO_Q4_MHC_BM32=0 vs 1 needs no tolerance).
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kBM32 = 32u;  // tokens per block (2 WMMA M tiles)
constexpr uint32_t kBKC  = 64u;  // K (down) / r (up) chunk staged per barrier pair

// Wave-private 16 x 32 W tile ([r][c ^ ((r >> 2) & 3)], 4 uint4 per row = one 64 B row segment per 4 lanes), staged from
// two uint4 per lane (rows sub_r and sub_r + 8), fenced on both sides (WAR / RAW). Conflict-free for the 16-row
// fragment read below: (r & 3, c ^ (r >> 2)) covers all 16 four-bank slots.
__device__ __forceinline__ void stage_w2(uint4 (&sw)[16][4], uint32_t sub_r, uint32_t sub_c, uint4 a, uint4 b) {
    q4_wave_lds_fence();
    sw[sub_r][sub_c ^ ((sub_r >> 2) & 3u)]             = a;
    sw[sub_r + 8u][sub_c ^ (((sub_r + 8u) >> 2) & 3u)] = b;
    q4_wave_lds_fence();
}

// A-operand fragment (row l_idx, K elements 8 * col .. + 7 of the staged 32-wide tile).
__device__ __forceinline__ v8bf16 read_w2(const uint4 (&sw)[16][4], uint32_t l_idx, uint32_t col) {
    return u4_to_v8bf16(sw[l_idx][col ^ ((l_idx >> 2) & 3u)]);
}

// hn = (h r) (1 + w) in F32 (k_hc_norm_down_wmma_f arithmetic, verbatim) -> BF16 (hi, lo) split (zeros for tail
// tokens: WMMA never sees stale LDS) + the exact F32 hn (x0, x1) for the W_inj dots.
__device__ __forceinline__ void hn_split8(uint4 hv, uint4 nw, float r, bool ok, uint4& hi, uint4& lo, float4& x0,
                                          float4& x1) {
    const float o0 = (bf_lo(hv.x) * r) * (1.0f + bf_lo(nw.x));
    const float o1 = (bf_hi(hv.x) * r) * (1.0f + bf_hi(nw.x));
    const float o2 = (bf_lo(hv.y) * r) * (1.0f + bf_lo(nw.y));
    const float o3 = (bf_hi(hv.y) * r) * (1.0f + bf_hi(nw.y));
    const float o4 = (bf_lo(hv.z) * r) * (1.0f + bf_lo(nw.z));
    const float o5 = (bf_hi(hv.z) * r) * (1.0f + bf_hi(nw.z));
    const float o6 = (bf_lo(hv.w) * r) * (1.0f + bf_lo(nw.w));
    const float o7 = (bf_hi(hv.w) * r) * (1.0f + bf_hi(nw.w));
    x0 = make_float4(o0, o1, o2, o3);
    x1 = make_float4(o4, o5, o6, o7);
    hi = make_uint4(0u, 0u, 0u, 0u);
    lo = hi;
    if (ok) {
        hi = make_uint4(bf_pack2(o0, o1), bf_pack2(o2, o3), bf_pack2(o4, o5), bf_pack2(o6, o7));
        lo = make_uint4(bf_pack2(o0 - bf_lo(hi.x), o1 - bf_hi(hi.x)), bf_pack2(o2 - bf_lo(hi.y), o3 - bf_hi(hi.y)),
                        bf_pack2(o4 - bf_lo(hi.z), o5 - bf_hi(hi.z)), bf_pack2(o6 - bf_lo(hi.w), o7 - bf_hi(hi.w)));
    }
}

// One W tile's 32-wide K half (hf = 0 / 1 of the 64-wide chunk) against both token tiles (M tiles 0 / 1): 2 K-steps x
// (hi, lo). Only ONE W fragment and one (hi, lo) activation fragment pair are live at a time (the W tile stays in
// wave-private LDS, fragments are read per K-step); every accumulator sees K ascending with (hi, lo) per 16-wide step,
// exactly the kFBM = 16 sequence. M tile 1 is skipped on a wave-uniform condition when the block's tokens end inside
// M tile 0 (tail tokens are zero / never stored); M tile 0 always holds token 0 (m_valid >= 1).
__device__ __forceinline__ void down32_tile(v8f32& a0, v8f32& a1, const uint4 (&sw)[16][4],
                                            const uint4 (&shi)[kBM32][8], const uint4 (&slo)[kBM32][8],
                                            uint32_t hf, uint32_t l_idx, uint32_t h_hlf, uint32_t m_valid) {
#pragma unroll
    for (uint32_t kk = 0u; kk < 2u; ++kk) {
        const v8bf16   wf = read_w2(sw, l_idx, kk * 2u + h_hlf);
        const uint32_t c  = (hf * 4u + kk * 2u + h_hlf) ^ (l_idx & 7u);
        {
            const v8bf16 xh = u4_to_v8bf16(shi[l_idx][c]);
            const v8bf16 xl = u4_to_v8bf16(slo[l_idx][c]);
            a0              = wmma_bf16(wf, xh, a0);
            a0              = wmma_bf16(wf, xl, a0);
        }
        if (16u < m_valid) {  // wave-uniform
            const v8bf16 xh = u4_to_v8bf16(shi[16u + l_idx][c]);
            const v8bf16 xl = u4_to_v8bf16(slo[16u + l_idx][c]);
            a1              = wmma_bf16(wf, xh, a1);
            a1              = wmma_bf16(wf, xl, a1);
        }
    }
}

// Kernel 1 (BM = 32): grid (ceil(T / 32))', block 256 -> 32 tokens. LDS 16,896 B (3 blocks / CU).
//   pass 1: wave -> 16 (token, stream) rows, same per-row arithmetic as the kFBM = 16 kernel => r_inv bitwise equal.
//   pass 2: K = 8192 in 64-wide chunks (two per 128-wide kFBM = 16 chunk; the k0 loop is 128 wide with an unrolled
//           parity pass p so the W_inj accumulators of "even" / "odd" 64-halves are compile-time registers).
//           Thread (tm = tid >> 3, c8 = tid & 7) stages ONE token (one uint4 of h and of norm_w). Wave w owns the
//           W_down row tiles 16 w and 16 (w + 8): per (W tile, 32-wide K half) the group is loaded one step ahead,
//           staged through wave-private LDS and consumed one K-step fragment at a time by both token tiles.
//   inj:    lane c8 of the kFBM = 16 kernel's 16-lane group covers K offsets 8 c8 (c8 < 8: first 64 of the 128 chunk,
//           c8 >= 8: second 64). The even / odd 64-chains below are exactly those two half-groups' chains, merged by
//           group8_sum(even) + group8_sum(odd) == group16_sum (the xor-8 step is a commutative add) => bit-equal inj.
// VGPR (peak, activation phase): 4 x v8f32 acc (32) + W group in flight (8) + W_inj (16) + hv / nw (8) + inj accumulators
// (8) + hn F32 / hi / lo (16) + addressing ~ 100; WMMA phase ~ 32 + 8 + 8 + 8 + addressing ~ 70. Scalar named
// accumulators only (no register arrays) so nothing can be promoted to scratch.
template <bool kWithInj>
__global__ __launch_bounds__(kThreads, 2) void k_hc_norm_down_wmma_f_bm32(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, const uint16_t* __restrict__ w_down,
    const uint16_t* __restrict__ w_inj, float* __restrict__ r_inv, float* __restrict__ d, float* __restrict__ inj,
    uint32_t num_tokens, uint32_t lowrank, float eps) {
    __shared__ float s_rinv[kBM32][4];      //    512 B
    __shared__ uint4 s_hi[kBM32][8];        //  4,096 B  hn_hi chunk, [tm][c ^ (tm & 7)]
    __shared__ uint4 s_lo[kBM32][8];        //  4,096 B  hn_lo chunk, [tm][c ^ (tm & 7)]
    __shared__ uint4 s_w[kWaves][16][4];    //  8,192 B  wave-private W_down 16 x 32 tiles
    static_assert(sizeof(s_rinv) + sizeof(s_hi) + sizeof(s_lo) + sizeof(s_w) == 16896u, "bm32 down LDS footprint");
    static_assert(kThreads == kBM32 * 8u, "one staging thread per (token, uint4 column)");
    const uint32_t t0 = blockIdx.x * kBM32;
    if (t0 >= num_tokens) return;  // block-uniform (stall-avoidance padding), before any barrier
    const uint32_t  m_valid = (num_tokens - t0) < kBM32 ? (num_tokens - t0) : kBM32;
    const uint32_t  tid     = threadIdx.x;
    const uint32_t  lane    = tid & 31u;
    const uint32_t  wid     = tid >> 5;
    const uint16_t* hb      = h + uint64_t(t0) * kFK;

    // ---- pass 1: r_inv[t, s] = 1 / sqrt(mean_c h[t, s, c]^2 + eps) (kFBM = 16 arithmetic, verbatim) ----
#pragma unroll 1
    for (uint32_t q = 0u; q < 16u; ++q) {
        const uint32_t g  = wid * 16u + q;
        const uint32_t tm = g >> 2;
        const uint32_t s  = g & 3u;
        float          r  = 0.0f;
        if (tm < m_valid) {  // wave-uniform
            const uint16_t* row = hb + uint64_t(tm) * kFK + s * kFH + lane * 8u;
            float           ss  = 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint4 v  = *reinterpret_cast<const uint4*>(row + i * 256u);
                const float x0 = bf_lo(v.x), x1 = bf_hi(v.x), x2 = bf_lo(v.y), x3 = bf_hi(v.y);
                const float x4 = bf_lo(v.z), x5 = bf_hi(v.z), x6 = bf_lo(v.w), x7 = bf_hi(v.w);
                ss = fmaf(x0, x0, ss); ss = fmaf(x1, x1, ss); ss = fmaf(x2, x2, ss); ss = fmaf(x3, x3, ss);
                ss = fmaf(x4, x4, ss); ss = fmaf(x5, x5, ss); ss = fmaf(x6, x6, ss); ss = fmaf(x7, x7, ss);
            }
            ss = wave32_sum(ss);
            r  = 1.0f / sqrtf(ss * (1.0f / float(kFH)) + eps);
            if (lane == 0u) r_inv[uint64_t(t0 + tm) * 4u + s] = r;
        }
        if (lane == 0u) s_rinv[tm][s] = r;  // 0 for tail tokens
    }
    q4_lds_barrier();

    // ---- pass 2: streamed 64-wide K chunks -> hn hi/lo (LDS) -> W_down WMMA for 2 token tiles ----
    const uint32_t  tmA    = tid >> 3;  // staging token row (8 threads per row)
    const uint32_t  c8     = tid & 7u;  // staging uint4 column within the 64-wide chunk
    const bool      okA    = tmA < m_valid;
    const uint32_t  h_hlf  = lane >> 4;
    const uint32_t  l_idx  = lane & 15u;
    const uint32_t  sub_r  = lane >> 2;  // W staging: 8 rows x 64 B per load (rows sub_r, sub_r + 8)
    const uint32_t  sub_c  = lane & 3u;
    const uint32_t  r_t0   = wid * 16u;
    const uint32_t  r_t1   = r_t0 + kWaves * 16u;
    const bool      has0   = r_t0 < lowrank;  // wave-uniform
    const bool      has1   = r_t1 < lowrank;  // wave-uniform; implies has0
    const uint16_t* hrowA  = hb + uint64_t(okA ? tmA : 0u) * kFK + c8 * 8u;
    const uint16_t* nwp    = norm_w + c8 * 8u;
    const uint16_t* wd0    = w_down + uint64_t(has0 ? (r_t0 + sub_r) : 0u) * kFK + sub_c * 8u;
    const uint16_t* wd1    = w_down + uint64_t(has1 ? (r_t1 + sub_r) : 0u) * kFK + sub_c * 8u;
    const uint4     z4     = make_uint4(0u, 0u, 0u, 0u);
    const v8f32     z8     = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32           acc0_0 = z8;  // W tile 0, token tile 0 / 1
    v8f32           acc0_1 = z8;
    v8f32           acc1_0 = z8;  // W tile 1, token tile 0 / 1
    v8f32           acc1_1 = z8;
    [[maybe_unused]] float4 iaE = make_float4(0.0f, 0.0f, 0.0f, 0.0f), iaO = iaE;

#pragma unroll 1
    for (uint32_t k0 = 0u; k0 < kFK; k0 += 2u * kBKC) {
#pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) {  // p: even / odd 64-wide half of the 128-wide step (compile-time)
            const uint32_t kb = k0 + p * kBKC;
            // Activation-side loads first, then the first W group (tile 0, K half 0): its latency hides behind the hn
            // split and the block barrier. No private arrays anywhere (PRIV = 0).
            const uint4 hvA = okA ? *reinterpret_cast<const uint4*>(hrowA + kb) : z4;
            const uint4 nw  = *reinterpret_cast<const uint4*>(nwp + kb);
            [[maybe_unused]] uint4 wi0 = z4, wi1 = z4, wi2 = z4, wi3 = z4;
            if constexpr (kWithInj) {
                const uint16_t* wip = w_inj + kb + c8 * 8u;
                wi0 = *reinterpret_cast<const uint4*>(wip);
                wi1 = *reinterpret_cast<const uint4*>(wip + uint64_t(kFK));
                wi2 = *reinterpret_cast<const uint4*>(wip + 2ull * kFK);
                wi3 = *reinterpret_cast<const uint4*>(wip + 3ull * kFK);
            }
            uint4 wa0 = z4, wa1 = z4;  // W group in flight (tile 0, K half 0)
            if (has0) {                // wave-uniform
                wa0 = *reinterpret_cast<const uint4*>(wd0 + kb);
                wa1 = *reinterpret_cast<const uint4*>(wd0 + kb + 8ull * kFK);
            }

            uint4  hiA, loA;
            float4 xA0, xA1;
            hn_split8(hvA, nw, s_rinv[tmA][kb >> 11], okA, hiA, loA, xA0, xA1);  // stream kb / kFH: chunk-uniform
            s_hi[tmA][c8 ^ (tmA & 7u)] = hiA;  // tail tokens stage zeros
            s_lo[tmA][c8 ^ (tmA & 7u)] = loA;
            if constexpr (kWithInj) {
                if (p == 0u) {
                    iaE.x = dot8(wi0, xA0, xA1, iaE.x);
                    iaE.y = dot8(wi1, xA0, xA1, iaE.y);
                    iaE.z = dot8(wi2, xA0, xA1, iaE.z);
                    iaE.w = dot8(wi3, xA0, xA1, iaE.w);
                } else {
                    iaO.x = dot8(wi0, xA0, xA1, iaO.x);
                    iaO.y = dot8(wi1, xA0, xA1, iaO.y);
                    iaO.z = dot8(wi2, xA0, xA1, iaO.z);
                    iaO.w = dot8(wi3, xA0, xA1, iaO.w);
                }
            }
            q4_lds_barrier();  // hn hi / lo chunk visible (block-uniform, outside every wave-conditional)

            // W groups (tile, K half): (0,0) -> (1,0) -> (0,1) -> (1,1); each successor is loaded before the current
            // group's WMMAs (has1 implies has0). Per accumulator the K order is half 0 then half 1, as in kFBM = 16.
            if (has0) {  // wave-uniform
                stage_w2(s_w[wid], sub_r, sub_c, wa0, wa1);
                if (has1) {  // wave-uniform
                    wa0 = *reinterpret_cast<const uint4*>(wd1 + kb);
                    wa1 = *reinterpret_cast<const uint4*>(wd1 + kb + 8ull * kFK);
                }
                down32_tile(acc0_0, acc0_1, s_w[wid], s_hi, s_lo, 0u, l_idx, h_hlf, m_valid);
                if (has1) stage_w2(s_w[wid], sub_r, sub_c, wa0, wa1);
                wa0 = *reinterpret_cast<const uint4*>(wd0 + kb + 32u);
                wa1 = *reinterpret_cast<const uint4*>(wd0 + kb + 32u + 8ull * kFK);
                if (has1) down32_tile(acc1_0, acc1_1, s_w[wid], s_hi, s_lo, 0u, l_idx, h_hlf, m_valid);
                stage_w2(s_w[wid], sub_r, sub_c, wa0, wa1);
                if (has1) {  // wave-uniform
                    wa0 = *reinterpret_cast<const uint4*>(wd1 + kb + 32u);
                    wa1 = *reinterpret_cast<const uint4*>(wd1 + kb + 32u + 8ull * kFK);
                }
                down32_tile(acc0_0, acc0_1, s_w[wid], s_hi, s_lo, 1u, l_idx, h_hlf, m_valid);
                if (has1) {  // wave-uniform
                    stage_w2(s_w[wid], sub_r, sub_c, wa0, wa1);
                    down32_tile(acc1_0, acc1_1, s_w[wid], s_hi, s_lo, 1u, l_idx, h_hlf, m_valid);
                }
            }
            q4_lds_barrier();  // every wave is done with s_hi / s_lo before the next chunk overwrites them
        }
    }

    if constexpr (kWithInj) {
        // Lanes c8 = 0..7 of an 8-lane group own one token: xor 1, 2, 4 never crosses the group (all 32 lanes shuffle).
        const float a0 = group8_sum(iaE.x) + group8_sum(iaO.x);
        const float a1 = group8_sum(iaE.y) + group8_sum(iaO.y);
        const float a2 = group8_sum(iaE.z) + group8_sum(iaO.z);
        const float a3 = group8_sum(iaE.w) + group8_sum(iaO.w);
        if (c8 == 0u && okA) {
            float* ip = inj + uint64_t(t0 + tmA) * 4u;
            ip[0] = 2.0f * sigmoid_f32(a0 * 0.25f);
            ip[1] = 2.0f * sigmoid_f32(a1 * 0.25f);
            ip[2] = 2.0f * sigmoid_f32(a2 * 0.25f);
            ip[3] = 2.0f * sigmoid_f32(a3 * 0.25f);
        }
    }
    // Accumulator lane l owns token (16 m + l_idx) and the 8 contiguous W rows 8 h_hlf .. + 7 of the tile.
    if (l_idx < m_valid) {
        float* drow = d + uint64_t(t0 + l_idx) * lowrank + h_hlf * 8u;
        if (has0) store_silu8(drow + r_t0, acc0_0);
        if (has1) store_silu8(drow + r_t1, acc1_0);
    }
    if (16u + l_idx < m_valid) {
        float* drow = d + uint64_t(t0 + 16u + l_idx) * lowrank + h_hlf * 8u;
        if (has0) store_silu8(drow + r_t0, acc0_1);
        if (has1) store_silu8(drow + r_t1, acc1_1);
    }
}

// Kernel 2: up WMMA + sigmoid * hn mean. grid (2048 / 128, (ceil(T / 16))'), block 256 -> 16 tokens x 128 hidden
// columns; wave w -> columns c_base = 128 bx + 16 w for all 4 streams. d [16, lowrank] is split once into d_hi / d_lo
// in LDS (the ONLY block barrier); per stream the wave streams its 16 W_up rows in 32-wide r chunks through
// wave-private LDS (64 B coalesced row segments, next chunk's loads in flight during the WMMAs), then folds
// sigmoid(u) * hn (hn rebuilt from h, r_inv, norm_w with kernel 1's exact arithmetic) into 8 F32 accumulators.
// x = bf16(acc / 4): one 16 B store per lane. LDS 24,832 B. Nothing of u touches memory.
__global__ __launch_bounds__(kThreads) void k_hc_up_mix_wmma_f(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, const uint16_t* __restrict__ w_up,
    const float* __restrict__ r_inv, const float* __restrict__ d, uint16_t* __restrict__ x_out, uint32_t num_tokens,
    uint32_t lowrank) {
    __shared__ float s_rinv[kFBM][4];      //    256 B
    __shared__ uint4 s_dhi[kFBM][32];      //  8,192 B  d_hi [tm][c ^ tm], lowrank <= 256
    __shared__ uint4 s_dlo[kFBM][32];      //  8,192 B  d_lo [tm][c ^ tm]
    __shared__ uint4 s_w[kWaves][16][4];   //  8,192 B  wave-private W_up 16 x 32 tiles, [r][c ^ ((r >> 2) & 3)]
    const uint32_t t0 = blockIdx.y * kFBM;
    if (t0 >= num_tokens) return;  // block-uniform (stall-avoidance padding), before the barrier
    const uint32_t m_valid = (num_tokens - t0) < kFBM ? (num_tokens - t0) : kFBM;
    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & 31u;
    const uint32_t wid     = tid >> 5;

    if (tid < kFBM * 4u) {
        const uint32_t tm = tid >> 2;
        const uint32_t s  = tid & 3u;
        s_rinv[tm][s] = tm < m_valid ? r_inv[uint64_t(t0 + tm) * 4u + s] : 0.0f;
    }
    const uint32_t nc8 = lowrank >> 3;  // <= 32 uint4 per token row
#pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i) {
        const uint32_t e  = i * kThreads + tid;
        const uint32_t tm = e >> 5;
        const uint32_t c8 = e & 31u;
        if (c8 < nc8) {
            float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 b = a;
            if (tm < m_valid) {  // tail tokens stage zeros
                const float* dp = d + uint64_t(t0 + tm) * lowrank + c8 * 8u;
                a = *reinterpret_cast<const float4*>(dp);
                b = *reinterpret_cast<const float4*>(dp + 4u);
            }
            const uint4 hi = make_uint4(bf_pack2(a.x, a.y), bf_pack2(a.z, a.w), bf_pack2(b.x, b.y), bf_pack2(b.z, b.w));
            const uint4 lo = make_uint4(bf_pack2(a.x - bf_lo(hi.x), a.y - bf_hi(hi.x)),
                                        bf_pack2(a.z - bf_lo(hi.y), a.w - bf_hi(hi.y)),
                                        bf_pack2(b.x - bf_lo(hi.z), b.y - bf_hi(hi.z)),
                                        bf_pack2(b.z - bf_lo(hi.w), b.w - bf_hi(hi.w)));
            s_dhi[tm][c8 ^ tm] = hi;
            s_dlo[tm][c8 ^ tm] = lo;
        }
    }
    q4_lds_barrier();  // s_rinv, s_dhi, s_dlo visible; no block barrier after this point

    const uint32_t  h_hlf  = lane >> 4;
    const uint32_t  l_idx  = lane & 15u;
    const uint32_t  sub_r  = lane >> 2;  // W_up staging: 8 rows x 64 B per load (rows sub_r, sub_r + 8)
    const uint32_t  sub_c  = lane & 3u;
    const uint32_t  sw_rd  = (l_idx >> 2) & 3u;
    const uint32_t  sw_w0  = (sub_r >> 2) & 3u;
    const uint32_t  sw_w1  = ((sub_r + 8u) >> 2) & 3u;
    const uint32_t  c_base = blockIdx.x * kFBC + wid * 16u;
    const bool      row_ok = l_idx < m_valid;
    const uint16_t* hrow   = h + uint64_t(t0 + (row_ok ? l_idx : 0u)) * kFK + c_base + h_hlf * 8u;
    const uint64_t  r8     = uint64_t(8u) * lowrank;
    const uint4     z4     = make_uint4(0u, 0u, 0u, 0u);
    const v8f32     z8     = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32           out    = z8;

#pragma unroll 1
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint32_t  col  = s * kFH;
        const uint4     hv   = row_ok ? *reinterpret_cast<const uint4*>(hrow + col) : z4;
        const uint4     nw   = *reinterpret_cast<const uint4*>(norm_w + col + c_base + h_hlf * 8u);
        const uint16_t* wrow = w_up + uint64_t(col + c_base + sub_r) * lowrank + sub_c * 8u;
        const bool      ok0  = sub_c * 8u < lowrank;
        uint4           wn0  = ok0 ? *reinterpret_cast<const uint4*>(wrow) : z4;
        uint4           wn1  = ok0 ? *reinterpret_cast<const uint4*>(wrow + r8) : z4;
        v8f32           u_hi = z8;
        v8f32           u_lo = z8;
#pragma unroll 1
        for (uint32_t rk = 0u; rk < lowrank; rk += 32u) {
            const uint4    w0 = wn0;
            const uint4    w1 = wn1;
            const uint32_t rn = rk + 32u;
            if (rn < lowrank) {  // wave-uniform: prefetch the next 32-wide chunk
                const bool ok = (rn + sub_c * 8u) < lowrank;
                wn0 = ok ? *reinterpret_cast<const uint4*>(wrow + rn) : z4;
                wn1 = ok ? *reinterpret_cast<const uint4*>(wrow + r8 + rn) : z4;
            }
            q4_wave_lds_fence();
            s_w[wid][sub_r][sub_c ^ sw_w0]      = w0;
            s_w[wid][sub_r + 8u][sub_c ^ sw_w1] = w1;
            q4_wave_lds_fence();
            const uint32_t xc0 = rk >> 3;
            {
                const v8bf16   wf = u4_to_v8bf16(s_w[wid][l_idx][h_hlf ^ sw_rd]);
                const uint32_t xc = (xc0 + h_hlf) ^ l_idx;
                u_hi = wmma_bf16(wf, u4_to_v8bf16(s_dhi[l_idx][xc]), u_hi);
                u_lo = wmma_bf16(wf, u4_to_v8bf16(s_dlo[l_idx][xc]), u_lo);
            }
            if (rk + 16u < lowrank) {  // wave-uniform (lowrank % 32 == 16: the last chunk has one K-step)
                const v8bf16   wf = u4_to_v8bf16(s_w[wid][l_idx][(2u + h_hlf) ^ sw_rd]);
                const uint32_t xc = (xc0 + 2u + h_hlf) ^ l_idx;
                u_hi = wmma_bf16(wf, u4_to_v8bf16(s_dhi[l_idx][xc]), u_hi);
                u_lo = wmma_bf16(wf, u4_to_v8bf16(s_dlo[l_idx][xc]), u_lo);
            }
        }
        const v8f32 u = u_hi + u_lo;
        // u[j] = (W_up d)[t0 + l_idx, s * H + c_base + 8 h_hlf + j]; hn with kernel 1's exact arithmetic.
        const float r = s_rinv[l_idx][s];
        out[0] = fmaf(sigmoid_f32_fast(u[0]), (bf_lo(hv.x) * r) * (1.0f + bf_lo(nw.x)), out[0]);
        out[1] = fmaf(sigmoid_f32_fast(u[1]), (bf_hi(hv.x) * r) * (1.0f + bf_hi(nw.x)), out[1]);
        out[2] = fmaf(sigmoid_f32_fast(u[2]), (bf_lo(hv.y) * r) * (1.0f + bf_lo(nw.y)), out[2]);
        out[3] = fmaf(sigmoid_f32_fast(u[3]), (bf_hi(hv.y) * r) * (1.0f + bf_hi(nw.y)), out[3]);
        out[4] = fmaf(sigmoid_f32_fast(u[4]), (bf_lo(hv.z) * r) * (1.0f + bf_lo(nw.z)), out[4]);
        out[5] = fmaf(sigmoid_f32_fast(u[5]), (bf_hi(hv.z) * r) * (1.0f + bf_hi(nw.z)), out[5]);
        out[6] = fmaf(sigmoid_f32_fast(u[6]), (bf_lo(hv.w) * r) * (1.0f + bf_lo(nw.w)), out[6]);
        out[7] = fmaf(sigmoid_f32_fast(u[7]), (bf_hi(hv.w) * r) * (1.0f + bf_hi(nw.w)), out[7]);
    }
    if (row_ok) {
        *reinterpret_cast<uint4*>(x_out + uint64_t(t0 + l_idx) * kFH + c_base + h_hlf * 8u) =
            make_uint4(bf_pack2(out[0] * 0.25f, out[1] * 0.25f), bf_pack2(out[2] * 0.25f, out[3] * 0.25f),
                       bf_pack2(out[4] * 0.25f, out[5] * 0.25f), bf_pack2(out[6] * 0.25f, out[7] * 0.25f));
    }
}

// out[j] += sigmoid(u[j]) * hn[j] for the lane's 8 contiguous columns (k_hc_up_mix_wmma_f arithmetic, verbatim).
__device__ __forceinline__ void fold_up8(v8f32& out, v8f32 u, uint4 hv, uint4 nw, float r) {
    out[0] = fmaf(sigmoid_f32_fast(u[0]), (bf_lo(hv.x) * r) * (1.0f + bf_lo(nw.x)), out[0]);
    out[1] = fmaf(sigmoid_f32_fast(u[1]), (bf_hi(hv.x) * r) * (1.0f + bf_hi(nw.x)), out[1]);
    out[2] = fmaf(sigmoid_f32_fast(u[2]), (bf_lo(hv.y) * r) * (1.0f + bf_lo(nw.y)), out[2]);
    out[3] = fmaf(sigmoid_f32_fast(u[3]), (bf_hi(hv.y) * r) * (1.0f + bf_hi(nw.y)), out[3]);
    out[4] = fmaf(sigmoid_f32_fast(u[4]), (bf_lo(hv.z) * r) * (1.0f + bf_lo(nw.z)), out[4]);
    out[5] = fmaf(sigmoid_f32_fast(u[5]), (bf_hi(hv.z) * r) * (1.0f + bf_hi(nw.z)), out[5]);
    out[6] = fmaf(sigmoid_f32_fast(u[6]), (bf_lo(hv.w) * r) * (1.0f + bf_lo(nw.w)), out[6]);
    out[7] = fmaf(sigmoid_f32_fast(u[7]), (bf_hi(hv.w) * r) * (1.0f + bf_hi(nw.w)), out[7]);
}

// One 16-wide r K-step (uint4 column `col` of the 64-wide staged d chunk) for the 2 token tiles: u_hi / u_lo chains
// stay separate (summed once per stream, as in the kFBM = 16 kernel). Token tile 1 is skipped wave-uniformly when the
// block's tokens end inside tile 0 (m_valid >= 1, so tile 0 always holds token 0).
__device__ __forceinline__ void up32_step(v8f32& uh0, v8f32& uh1, v8f32& ul0, v8f32& ul1, v8bf16 wf,
                                          const uint4 (&sdh)[kBM32][8], const uint4 (&sdl)[kBM32][8], uint32_t col,
                                          uint32_t l_idx, uint32_t m_valid) {
    const uint32_t c = col ^ (l_idx & 7u);
    uh0              = wmma_bf16(wf, u4_to_v8bf16(sdh[l_idx][c]), uh0);
    ul0              = wmma_bf16(wf, u4_to_v8bf16(sdl[l_idx][c]), ul0);
    if (16u < m_valid) {  // wave-uniform
        uh1 = wmma_bf16(wf, u4_to_v8bf16(sdh[16u + l_idx][c]), uh1);
        ul1 = wmma_bf16(wf, u4_to_v8bf16(sdl[16u + l_idx][c]), ul1);
    }
}

// Kernel 2 (BM = 32): grid (2048 / 128, (ceil(T / 32))'), block 256 -> 32 tokens x 128 hidden columns; wave w ->
// columns c_base = 128 bx + 16 w. LDS 16,896 B. The d chunk [32 tokens][64 r] is split into d_hi / d_lo in LDS per
// (stream, r-chunk) by ONE staging thread per (token, uint4 column) (2 block barriers per chunk; every trip count is a
// function of lowrank only => barrier-uniform); per stream the wave accumulates u_hi / u_lo for the 2 token tiles
// (4 x v8f32), then folds sigmoid(u_hi + u_lo) * hn into out0 / out1 -- 48 accumulator VGPRs in named scalars (no
// register arrays). Each W_up 16 x 64 group is loaded once per (stream, chunk) for all 32 tokens (2x fewer W_up loads
// than kFBM = 16); the second 32-wide half is loaded after the first is staged. lowrank % 16 == 0 and <= 256: chunks /
// halves / K-steps beyond lowrank are skipped wave-uniformly, d columns >= lowrank and tail tokens stage zeros.
// VGPR (peak): 48 acc + 8 hv + 4 nw + 8 W group + d staging (8) + fragments (12) + addressing ~ 100.
__global__ __launch_bounds__(kThreads, 2) void k_hc_up_mix_wmma_f_bm32(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, const uint16_t* __restrict__ w_up,
    const float* __restrict__ r_inv, const float* __restrict__ d, uint16_t* __restrict__ x_out, uint32_t num_tokens,
    uint32_t lowrank) {
    __shared__ float s_rinv[kBM32][4];      //    512 B
    __shared__ uint4 s_dhi[kBM32][8];       //  4,096 B  d_hi chunk, [tm][c ^ (tm & 7)]
    __shared__ uint4 s_dlo[kBM32][8];       //  4,096 B  d_lo chunk, [tm][c ^ (tm & 7)]
    __shared__ uint4 s_w[kWaves][16][4];    //  8,192 B  wave-private W_up 16 x 32 tiles
    static_assert(sizeof(s_rinv) + sizeof(s_dhi) + sizeof(s_dlo) + sizeof(s_w) == 16896u, "bm32 up LDS footprint");
    static_assert(kThreads == kBM32 * 8u, "one d-staging thread per (token, uint4 column)");
    const uint32_t t0 = blockIdx.y * kBM32;
    if (t0 >= num_tokens) return;  // block-uniform (stall-avoidance padding), before the first barrier
    const uint32_t m_valid = (num_tokens - t0) < kBM32 ? (num_tokens - t0) : kBM32;
    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & 31u;
    const uint32_t wid     = tid >> 5;

    if (tid < kBM32 * 4u) {  // block-uniform barrier-free fill; visible after the first barrier in the chunk loop
        const uint32_t tm = tid >> 2;
        const uint32_t s  = tid & 3u;
        s_rinv[tm][s]     = tm < m_valid ? r_inv[uint64_t(t0 + tm) * 4u + s] : 0.0f;
    }

    const uint32_t h_hlf  = lane >> 4;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t sub_r  = lane >> 2;  // W_up staging: 8 rows x 64 B per load (rows sub_r, sub_r + 8)
    const uint32_t sub_c  = lane & 3u;
    const uint32_t c_base = blockIdx.x * kFBC + wid * 16u;
    const uint64_t r8     = uint64_t(8u) * lowrank;
    const uint4    z4     = make_uint4(0u, 0u, 0u, 0u);
    const v8f32    z8     = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t tm_s   = tid >> 3;  // d staging: token row and uint4 column of the 64-wide chunk
    const uint32_t c8_s   = tid & 7u;
    const bool     ok0    = l_idx < m_valid;           // token tile 0 / 1 lane validity
    const bool     ok1    = (16u + l_idx) < m_valid;
    v8f32          out0   = z8;
    v8f32          out1   = z8;

#pragma unroll 1
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint32_t  col = s * kFH;
        const uint4     hv0 = ok0 ? *reinterpret_cast<const uint4*>(h + uint64_t(t0 + l_idx) * kFK + col + c_base +
                                                                    h_hlf * 8u)
                                  : z4;
        const uint4     hv1 = ok1 ? *reinterpret_cast<const uint4*>(h + uint64_t(t0 + 16u + l_idx) * kFK + col +
                                                                    c_base + h_hlf * 8u)
                                  : z4;
        const uint4     nw   = *reinterpret_cast<const uint4*>(norm_w + col + c_base + h_hlf * 8u);
        const uint16_t* wrow = w_up + uint64_t(col + c_base + sub_r) * lowrank + sub_c * 8u;
        v8f32           uh0  = z8;
        v8f32           uh1  = z8;
        v8f32           ul0  = z8;
        v8f32           ul1  = z8;
#pragma unroll 1
        for (uint32_t rk = 0u; rk < lowrank; rk += kBKC) {
            // First W_up group of this chunk (K half 0 x rows sub_r / sub_r + 8); latency hides behind the barrier +
            // d staging below.
            uint4          wa = z4, wb = z4;
            const uint32_t rc0 = rk + sub_c * 8u;
            if (rc0 < lowrank) {
                wa = *reinterpret_cast<const uint4*>(wrow + rk);
                wb = *reinterpret_cast<const uint4*>(wrow + r8 + rk);
            }
            q4_lds_barrier();  // WAR: every wave finished reading the previous chunk's s_dhi / s_dlo
            {
                const uint32_t rc = rk + c8_s * 8u;
                float4         a  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4         b  = a;
                if (tm_s < m_valid && rc < lowrank) {  // tail tokens / r >= lowrank stage zeros
                    const float* dp = d + uint64_t(t0 + tm_s) * lowrank + rc;
                    a               = *reinterpret_cast<const float4*>(dp);
                    b               = *reinterpret_cast<const float4*>(dp + 4u);
                }
                const uint4 hi = make_uint4(bf_pack2(a.x, a.y), bf_pack2(a.z, a.w), bf_pack2(b.x, b.y), bf_pack2(b.z, b.w));
                const uint4 lo = make_uint4(bf_pack2(a.x - bf_lo(hi.x), a.y - bf_hi(hi.x)),
                                            bf_pack2(a.z - bf_lo(hi.y), a.w - bf_hi(hi.y)),
                                            bf_pack2(b.x - bf_lo(hi.z), b.y - bf_hi(hi.z)),
                                            bf_pack2(b.z - bf_lo(hi.w), b.w - bf_hi(hi.w)));
                s_dhi[tm_s][c8_s ^ (tm_s & 7u)] = hi;
                s_dlo[tm_s][c8_s ^ (tm_s & 7u)] = lo;
            }
            q4_lds_barrier();  // RAW: s_dhi / s_dlo (and s_rinv on the first trip) visible; no wave-conditional barrier

            // ---- K half 0 (r = rk .. rk + 31); rk < lowrank here, so K-step 0 (16 wide) is always complete ----
            stage_w2(s_w[wid], sub_r, sub_c, wa, wb);
            wa = z4;
            wb = z4;
            if (rc0 + 32u < lowrank) {  // K half 1 group in flight during the half-0 WMMAs
                wa = *reinterpret_cast<const uint4*>(wrow + rk + 32u);
                wb = *reinterpret_cast<const uint4*>(wrow + r8 + rk + 32u);
            }
            up32_step(uh0, uh1, ul0, ul1, read_w2(s_w[wid], l_idx, h_hlf), s_dhi, s_dlo, h_hlf, l_idx, m_valid);
            if (rk + 16u < lowrank) {  // wave-uniform
                up32_step(uh0, uh1, ul0, ul1, read_w2(s_w[wid], l_idx, 2u + h_hlf), s_dhi, s_dlo, 2u + h_hlf, l_idx,
                          m_valid);
            }
            // ---- K half 1 (r = rk + 32 .. rk + 63) ----
            if (rk + 32u < lowrank) {  // wave-uniform
                stage_w2(s_w[wid], sub_r, sub_c, wa, wb);
                up32_step(uh0, uh1, ul0, ul1, read_w2(s_w[wid], l_idx, h_hlf), s_dhi, s_dlo, 4u + h_hlf, l_idx,
                          m_valid);
                if (rk + 48u < lowrank) {  // wave-uniform
                    up32_step(uh0, uh1, ul0, ul1, read_w2(s_w[wid], l_idx, 2u + h_hlf), s_dhi, s_dlo, 6u + h_hlf,
                              l_idx, m_valid);
                }
            }
        }
        // u[j] = (W_up d)[token, s * H + c_base + 8 h_hlf + j]; hn rebuilt with kernel 1's exact arithmetic.
        fold_up8(out0, uh0 + ul0, hv0, nw, s_rinv[l_idx][s]);
        fold_up8(out1, uh1 + ul1, hv1, nw, s_rinv[16u + l_idx][s]);
    }
    if (ok0) {
        *reinterpret_cast<uint4*>(x_out + uint64_t(t0 + l_idx) * kFH + c_base + h_hlf * 8u) =
            make_uint4(bf_pack2(out0[0] * 0.25f, out0[1] * 0.25f), bf_pack2(out0[2] * 0.25f, out0[3] * 0.25f),
                       bf_pack2(out0[4] * 0.25f, out0[5] * 0.25f), bf_pack2(out0[6] * 0.25f, out0[7] * 0.25f));
    }
    if (ok1) {
        *reinterpret_cast<uint4*>(x_out + uint64_t(t0 + 16u + l_idx) * kFH + c_base + h_hlf * 8u) =
            make_uint4(bf_pack2(out1[0] * 0.25f, out1[1] * 0.25f), bf_pack2(out1[2] * 0.25f, out1[3] * 0.25f),
                       bf_pack2(out1[4] * 0.25f, out1[5] * 0.25f), bf_pack2(out1[6] * 0.25f, out1[7] * 0.25f));
    }
}

// ---------------------------------------------------------------------------------------------------------
// BM = 64 variants (MAGNETO_Q4_HC_BM64, default ON, T >= 256): 4 WMMA M tiles per W_down / W_up weight load
// (halving weight bandwidth vs BM = 32; 25,600 B LDS <= 64 KB, LDS-only barriers, PRIV = 0, VSP = 0, SSP = 0).
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kBM64 = 64u;

__device__ __forceinline__ void down64_tile(v8f32& a0, v8f32& a1, v8f32& a2, v8f32& a3, const uint4 (&sw)[16][4],
                                            const uint4 (&shi)[kBM64][8], const uint4 (&slo)[kBM64][8],
                                            uint32_t hf, uint32_t l_idx, uint32_t h_hlf, uint32_t m_valid) {
#pragma unroll
    for (uint32_t kk = 0u; kk < 2u; ++kk) {
        const v8bf16   wf = read_w2(sw, l_idx, kk * 2u + h_hlf);
        const uint32_t c  = (hf * 4u + kk * 2u + h_hlf) ^ (l_idx & 7u);
        {
            const v8bf16 xh = u4_to_v8bf16(shi[l_idx][c]);
            const v8bf16 xl = u4_to_v8bf16(slo[l_idx][c]);
            a0              = wmma_bf16(wf, xh, a0);
            a0              = wmma_bf16(wf, xl, a0);
        }
        if (16u < m_valid) {
            const v8bf16 xh = u4_to_v8bf16(shi[16u + l_idx][c]);
            const v8bf16 xl = u4_to_v8bf16(slo[16u + l_idx][c]);
            a1              = wmma_bf16(wf, xh, a1);
            a1              = wmma_bf16(wf, xl, a1);
        }
        if (32u < m_valid) {
            const v8bf16 xh = u4_to_v8bf16(shi[32u + l_idx][c]);
            const v8bf16 xl = u4_to_v8bf16(slo[32u + l_idx][c]);
            a2              = wmma_bf16(wf, xh, a2);
            a2              = wmma_bf16(wf, xl, a2);
        }
        if (48u < m_valid) {
            const v8bf16 xh = u4_to_v8bf16(shi[48u + l_idx][c]);
            const v8bf16 xl = u4_to_v8bf16(slo[48u + l_idx][c]);
            a3              = wmma_bf16(wf, xh, a3);
            a3              = wmma_bf16(wf, xl, a3);
        }
    }
}

template <bool kWithInj>
__global__ __launch_bounds__(kThreads) void k_hc_norm_down_wmma_f_bm64(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, const uint16_t* __restrict__ w_down,
    const uint16_t* __restrict__ w_inj, float* __restrict__ r_inv, float* __restrict__ d, float* __restrict__ inj,
    uint32_t num_tokens, uint32_t lowrank, float eps) {
    __shared__ float s_rinv[kBM64][4];      //  1,024 B
    __shared__ uint4 s_hi[kBM64][8];        //  8,192 B
    __shared__ uint4 s_lo[kBM64][8];        //  8,192 B
    __shared__ uint4 s_w[kWaves][16][4];    //  8,192 B
    static_assert(sizeof(s_rinv) + sizeof(s_hi) + sizeof(s_lo) + sizeof(s_w) == 25600u, "bm64 down LDS footprint");
    const uint32_t t0 = blockIdx.x * kBM64;
    if (t0 >= num_tokens) return;  // block-uniform before any barrier
    const uint32_t  m_valid = (num_tokens - t0) < kBM64 ? (num_tokens - t0) : kBM64;
    const uint32_t  tid     = threadIdx.x;
    const uint32_t  lane    = tid & 31u;
    const uint32_t  wid     = tid >> 5;
    const uint16_t* hb      = h + uint64_t(t0) * kFK;

    // ---- pass 1: r_inv[t, s] ----
#pragma unroll 1
    for (uint32_t q = 0u; q < 32u; ++q) {
        const uint32_t g  = wid * 32u + q;
        const uint32_t tm = g >> 2;
        const uint32_t s  = g & 3u;
        float          r  = 0.0f;
        if (tm < m_valid) {
            const uint16_t* row = hb + uint64_t(tm) * kFK + s * kFH + lane * 8u;
            float           ss  = 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint4 v  = *reinterpret_cast<const uint4*>(row + i * 256u);
                const float x0 = bf_lo(v.x), x1 = bf_hi(v.x), x2 = bf_lo(v.y), x3 = bf_hi(v.y);
                const float x4 = bf_lo(v.z), x5 = bf_hi(v.z), x6 = bf_lo(v.w), x7 = bf_hi(v.w);
                ss = fmaf(x0, x0, ss); ss = fmaf(x1, x1, ss); ss = fmaf(x2, x2, ss); ss = fmaf(x3, x3, ss);
                ss = fmaf(x4, x4, ss); ss = fmaf(x5, x5, ss); ss = fmaf(x6, x6, ss); ss = fmaf(x7, x7, ss);
            }
            ss = wave32_sum(ss);
            r  = 1.0f / sqrtf(ss * (1.0f / float(kFH)) + eps);
            if (lane == 0u) r_inv[uint64_t(t0 + tm) * 4u + s] = r;
        }
        if (lane == 0u) s_rinv[tm][s] = r;
    }
    q4_lds_barrier();

    // ---- pass 2: 64-wide K chunks -> 4 token tiles ----
    const uint32_t  tmA    = tid >> 3;        // 0..31
    const uint32_t  tmB    = 32u + tmA;       // 32..63
    const uint32_t  c8     = tid & 7u;        // 0..7
    const bool      okA    = tmA < m_valid;
    const bool      okB    = tmB < m_valid;
    const uint32_t  h_hlf  = lane >> 4;
    const uint32_t  l_idx  = lane & 15u;
    const uint32_t  sub_r  = lane >> 2;
    const uint32_t  sub_c  = lane & 3u;
    const uint32_t  r_t0   = wid * 16u;
    const uint32_t  r_t1   = r_t0 + kWaves * 16u;
    const bool      has0   = r_t0 < lowrank;
    const bool      has1   = r_t1 < lowrank;
    const uint16_t* hrowA  = hb + uint64_t(okA ? tmA : 0u) * kFK + c8 * 8u;
    const uint16_t* hrowB  = hb + uint64_t(okB ? tmB : 0u) * kFK + c8 * 8u;
    const uint16_t* nwp    = norm_w + c8 * 8u;
    const uint16_t* wd0    = w_down + uint64_t(has0 ? (r_t0 + sub_r) : 0u) * kFK + sub_c * 8u;
    const uint16_t* wd1    = w_down + uint64_t(has1 ? (r_t1 + sub_r) : 0u) * kFK + sub_c * 8u;
    const uint4     z4     = make_uint4(0u, 0u, 0u, 0u);
    const v8f32     z8     = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32           acc0_0 = z8, acc0_1 = z8, acc0_2 = z8, acc0_3 = z8;
    v8f32           acc1_0 = z8, acc1_1 = z8, acc1_2 = z8, acc1_3 = z8;
    [[maybe_unused]] float4 iaE_A = make_float4(0.0f, 0.0f, 0.0f, 0.0f), iaO_A = iaE_A;
    [[maybe_unused]] float4 iaE_B = make_float4(0.0f, 0.0f, 0.0f, 0.0f), iaO_B = iaE_B;

#pragma unroll 1
    for (uint32_t k0 = 0u; k0 < kFK; k0 += 2u * kBKC) {
#pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) {
            const uint32_t kb  = k0 + p * kBKC;
            const uint4    hvA = okA ? *reinterpret_cast<const uint4*>(hrowA + kb) : z4;
            const uint4    hvB = okB ? *reinterpret_cast<const uint4*>(hrowB + kb) : z4;
            const uint4    nw  = *reinterpret_cast<const uint4*>(nwp + kb);
            [[maybe_unused]] uint4 wi0 = z4, wi1 = z4, wi2 = z4, wi3 = z4;
            if constexpr (kWithInj) {
                const uint16_t* wip = w_inj + kb + c8 * 8u;
                wi0 = *reinterpret_cast<const uint4*>(wip);
                wi1 = *reinterpret_cast<const uint4*>(wip + uint64_t(kFK));
                wi2 = *reinterpret_cast<const uint4*>(wip + 2ull * kFK);
                wi3 = *reinterpret_cast<const uint4*>(wip + 3ull * kFK);
            }
            uint4 wa0 = z4, wa1 = z4;
            if (has0) {
                wa0 = *reinterpret_cast<const uint4*>(wd0 + kb);
                wa1 = *reinterpret_cast<const uint4*>(wd0 + kb + 8ull * kFK);
            }
            const uint32_t s_idx = kb >> 11;
            {
                uint4  hiA, loA;
                float4 xA0, xA1;
                hn_split8(hvA, nw, s_rinv[tmA][s_idx], okA, hiA, loA, xA0, xA1);
                s_hi[tmA][c8 ^ (tmA & 7u)] = hiA;
                s_lo[tmA][c8 ^ (tmA & 7u)] = loA;
                if constexpr (kWithInj) {
                    if (p == 0u) {
                        iaE_A.x = dot8(wi0, xA0, xA1, iaE_A.x);
                        iaE_A.y = dot8(wi1, xA0, xA1, iaE_A.y);
                        iaE_A.z = dot8(wi2, xA0, xA1, iaE_A.z);
                        iaE_A.w = dot8(wi3, xA0, xA1, iaE_A.w);
                    } else {
                        iaO_A.x = dot8(wi0, xA0, xA1, iaO_A.x);
                        iaO_A.y = dot8(wi1, xA0, xA1, iaO_A.y);
                        iaO_A.z = dot8(wi2, xA0, xA1, iaO_A.z);
                        iaO_A.w = dot8(wi3, xA0, xA1, iaO_A.w);
                    }
                }
            }
            {
                uint4  hiB, loB;
                float4 xB0, xB1;
                hn_split8(hvB, nw, s_rinv[tmB][s_idx], okB, hiB, loB, xB0, xB1);
                s_hi[tmB][c8 ^ (tmB & 7u)] = hiB;
                s_lo[tmB][c8 ^ (tmB & 7u)] = loB;
                if constexpr (kWithInj) {
                    if (p == 0u) {
                        iaE_B.x = dot8(wi0, xB0, xB1, iaE_B.x);
                        iaE_B.y = dot8(wi1, xB0, xB1, iaE_B.y);
                        iaE_B.z = dot8(wi2, xB0, xB1, iaE_B.z);
                        iaE_B.w = dot8(wi3, xB0, xB1, iaE_B.w);
                    } else {
                        iaO_B.x = dot8(wi0, xB0, xB1, iaO_B.x);
                        iaO_B.y = dot8(wi1, xB0, xB1, iaO_B.y);
                        iaO_B.z = dot8(wi2, xB0, xB1, iaO_B.z);
                        iaO_B.w = dot8(wi3, xB0, xB1, iaO_B.w);
                    }
                }
            }
            q4_lds_barrier();

            if (has0) {
                stage_w2(s_w[wid], sub_r, sub_c, wa0, wa1);
                if (has1) {
                    wa0 = *reinterpret_cast<const uint4*>(wd1 + kb);
                    wa1 = *reinterpret_cast<const uint4*>(wd1 + kb + 8ull * kFK);
                }
                down64_tile(acc0_0, acc0_1, acc0_2, acc0_3, s_w[wid], s_hi, s_lo, 0u, l_idx, h_hlf, m_valid);
                if (has1) stage_w2(s_w[wid], sub_r, sub_c, wa0, wa1);
                wa0 = *reinterpret_cast<const uint4*>(wd0 + kb + 32u);
                wa1 = *reinterpret_cast<const uint4*>(wd0 + kb + 32u + 8ull * kFK);
                if (has1) down64_tile(acc1_0, acc1_1, acc1_2, acc1_3, s_w[wid], s_hi, s_lo, 0u, l_idx, h_hlf, m_valid);
                stage_w2(s_w[wid], sub_r, sub_c, wa0, wa1);
                if (has1) {
                    wa0 = *reinterpret_cast<const uint4*>(wd1 + kb + 32u);
                    wa1 = *reinterpret_cast<const uint4*>(wd1 + kb + 32u + 8ull * kFK);
                }
                down64_tile(acc0_0, acc0_1, acc0_2, acc0_3, s_w[wid], s_hi, s_lo, 1u, l_idx, h_hlf, m_valid);
                if (has1) {
                    stage_w2(s_w[wid], sub_r, sub_c, wa0, wa1);
                    down64_tile(acc1_0, acc1_1, acc1_2, acc1_3, s_w[wid], s_hi, s_lo, 1u, l_idx, h_hlf, m_valid);
                }
            }
            q4_lds_barrier();
        }
    }

    if constexpr (kWithInj) {
        const float a0A = group8_sum(iaE_A.x) + group8_sum(iaO_A.x);
        const float a1A = group8_sum(iaE_A.y) + group8_sum(iaO_A.y);
        const float a2A = group8_sum(iaE_A.z) + group8_sum(iaO_A.z);
        const float a3A = group8_sum(iaE_A.w) + group8_sum(iaO_A.w);
        if (c8 == 0u && okA) {
            float* ip = inj + uint64_t(t0 + tmA) * 4u;
            ip[0] = 2.0f * sigmoid_f32(a0A * 0.25f);
            ip[1] = 2.0f * sigmoid_f32(a1A * 0.25f);
            ip[2] = 2.0f * sigmoid_f32(a2A * 0.25f);
            ip[3] = 2.0f * sigmoid_f32(a3A * 0.25f);
        }
        const float a0B = group8_sum(iaE_B.x) + group8_sum(iaO_B.x);
        const float a1B = group8_sum(iaE_B.y) + group8_sum(iaO_B.y);
        const float a2B = group8_sum(iaE_B.z) + group8_sum(iaO_B.z);
        const float a3B = group8_sum(iaE_B.w) + group8_sum(iaO_B.w);
        if (c8 == 0u && okB) {
            float* ip = inj + uint64_t(t0 + tmB) * 4u;
            ip[0] = 2.0f * sigmoid_f32(a0B * 0.25f);
            ip[1] = 2.0f * sigmoid_f32(a1B * 0.25f);
            ip[2] = 2.0f * sigmoid_f32(a2B * 0.25f);
            ip[3] = 2.0f * sigmoid_f32(a3B * 0.25f);
        }
    }
    if (l_idx < m_valid) {
        float* drow = d + uint64_t(t0 + l_idx) * lowrank + h_hlf * 8u;
        if (has0) store_silu8(drow + r_t0, acc0_0);
        if (has1) store_silu8(drow + r_t1, acc1_0);
    }
    if (16u + l_idx < m_valid) {
        float* drow = d + uint64_t(t0 + 16u + l_idx) * lowrank + h_hlf * 8u;
        if (has0) store_silu8(drow + r_t0, acc0_1);
        if (has1) store_silu8(drow + r_t1, acc1_1);
    }
    if (32u + l_idx < m_valid) {
        float* drow = d + uint64_t(t0 + 32u + l_idx) * lowrank + h_hlf * 8u;
        if (has0) store_silu8(drow + r_t0, acc0_2);
        if (has1) store_silu8(drow + r_t1, acc1_2);
    }
    if (48u + l_idx < m_valid) {
        float* drow = d + uint64_t(t0 + 48u + l_idx) * lowrank + h_hlf * 8u;
        if (has0) store_silu8(drow + r_t0, acc0_3);
        if (has1) store_silu8(drow + r_t1, acc1_3);
    }
}

__device__ __forceinline__ void up64_step(v8f32& uh0, v8f32& uh1, v8f32& uh2, v8f32& uh3, v8f32& ul0,
                                          v8f32& ul1, v8f32& ul2, v8f32& ul3, v8bf16 wf,
                                          const uint4 (&sdh)[kBM64][8], const uint4 (&sdl)[kBM64][8], uint32_t col,
                                          uint32_t l_idx, uint32_t m_valid) {
    const uint32_t c = col ^ (l_idx & 7u);
    uh0 = wmma_bf16(wf, u4_to_v8bf16(sdh[l_idx][c]), uh0);
    ul0 = wmma_bf16(wf, u4_to_v8bf16(sdl[l_idx][c]), ul0);
    if (16u < m_valid) {
        uh1 = wmma_bf16(wf, u4_to_v8bf16(sdh[16u + l_idx][c]), uh1);
        ul1 = wmma_bf16(wf, u4_to_v8bf16(sdl[16u + l_idx][c]), ul1);
    }
    if (32u < m_valid) {
        uh2 = wmma_bf16(wf, u4_to_v8bf16(sdh[32u + l_idx][c]), uh2);
        ul2 = wmma_bf16(wf, u4_to_v8bf16(sdl[32u + l_idx][c]), ul2);
    }
    if (48u < m_valid) {
        uh3 = wmma_bf16(wf, u4_to_v8bf16(sdh[48u + l_idx][c]), uh3);
        ul3 = wmma_bf16(wf, u4_to_v8bf16(sdl[48u + l_idx][c]), ul3);
    }
}

__global__ __launch_bounds__(kThreads) void k_hc_up_mix_wmma_f_bm64(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, const uint16_t* __restrict__ w_up,
    const float* __restrict__ r_inv, const float* __restrict__ d, uint16_t* __restrict__ x_out, uint32_t num_tokens,
    uint32_t lowrank) {
    __shared__ float s_rinv[kBM64][4];      //  1,024 B
    __shared__ uint4 s_dhi[kBM64][8];       //  8,192 B
    __shared__ uint4 s_dlo[kBM64][8];       //  8,192 B
    __shared__ uint4 s_w[kWaves][16][4];    //  8,192 B
    static_assert(sizeof(s_rinv) + sizeof(s_dhi) + sizeof(s_dlo) + sizeof(s_w) == 25600u, "bm64 up LDS footprint");
    const uint32_t t0 = blockIdx.y * kBM64;
    if (t0 >= num_tokens) return;  // block-uniform before any barrier
    const uint32_t m_valid = (num_tokens - t0) < kBM64 ? (num_tokens - t0) : kBM64;
    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & 31u;
    const uint32_t wid     = tid >> 5;

    {
        const uint32_t tm = tid >> 2;
        const uint32_t s  = tid & 3u;
        s_rinv[tm][s]     = tm < m_valid ? r_inv[uint64_t(t0 + tm) * 4u + s] : 0.0f;
    }

    const uint32_t h_hlf  = lane >> 4;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t sub_r  = lane >> 2;
    const uint32_t sub_c  = lane & 3u;
    const uint32_t c_base = blockIdx.x * kFBC + wid * 16u;
    const uint64_t r8     = uint64_t(8u) * lowrank;
    const uint4    z4     = make_uint4(0u, 0u, 0u, 0u);
    const v8f32    z8     = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t tmA    = tid >> 3;
    const uint32_t tmB    = 32u + tmA;
    const uint32_t c8_s   = tid & 7u;
    const bool     ok0    = l_idx < m_valid;
    const bool     ok1    = (16u + l_idx) < m_valid;
    const bool     ok2    = (32u + l_idx) < m_valid;
    const bool     ok3    = (48u + l_idx) < m_valid;
    v8f32          out0   = z8, out1 = z8, out2 = z8, out3 = z8;

    auto stage_d_row = [&](uint32_t tm, uint32_t rk) {
        const uint32_t rc = rk + c8_s * 8u;
        float4         a  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4         b  = a;
        if (tm < m_valid && rc < lowrank) {
            const float* dp = d + uint64_t(t0 + tm) * lowrank + rc;
            a               = *reinterpret_cast<const float4*>(dp);
            b               = *reinterpret_cast<const float4*>(dp + 4u);
        }
        const uint4 hi = make_uint4(bf_pack2(a.x, a.y), bf_pack2(a.z, a.w), bf_pack2(b.x, b.y), bf_pack2(b.z, b.w));
        const uint4 lo = make_uint4(bf_pack2(a.x - bf_lo(hi.x), a.y - bf_hi(hi.x)),
                                    bf_pack2(a.z - bf_lo(hi.y), a.w - bf_hi(hi.y)),
                                    bf_pack2(b.x - bf_lo(hi.z), b.y - bf_hi(hi.z)),
                                    bf_pack2(b.z - bf_lo(hi.w), b.w - bf_hi(hi.w)));
        s_dhi[tm][c8_s ^ (tm & 7u)] = hi;
        s_dlo[tm][c8_s ^ (tm & 7u)] = lo;
    };

#pragma unroll 1
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint32_t  col  = s * kFH;
        const uint16_t* wrow = w_up + uint64_t(col + c_base + sub_r) * lowrank + sub_c * 8u;
        v8f32           uh0  = z8, uh1 = z8, uh2 = z8, uh3 = z8;
        v8f32           ul0  = z8, ul1 = z8, ul2 = z8, ul3 = z8;
#pragma unroll 1
        for (uint32_t rk = 0u; rk < lowrank; rk += kBKC) {
            uint4          wa = z4, wb = z4;
            const uint32_t rc0 = rk + sub_c * 8u;
            if (rc0 < lowrank) {
                wa = *reinterpret_cast<const uint4*>(wrow + rk);
                wb = *reinterpret_cast<const uint4*>(wrow + r8 + rk);
            }
            q4_lds_barrier();
            stage_d_row(tmA, rk);
            stage_d_row(tmB, rk);
            q4_lds_barrier();

            stage_w2(s_w[wid], sub_r, sub_c, wa, wb);
            wa = z4;
            wb = z4;
            if (rc0 + 32u < lowrank) {
                wa = *reinterpret_cast<const uint4*>(wrow + rk + 32u);
                wb = *reinterpret_cast<const uint4*>(wrow + r8 + rk + 32u);
            }
            up64_step(uh0, uh1, uh2, uh3, ul0, ul1, ul2, ul3, read_w2(s_w[wid], l_idx, h_hlf), s_dhi, s_dlo, h_hlf,
                      l_idx, m_valid);
            if (rk + 16u < lowrank) {
                up64_step(uh0, uh1, uh2, uh3, ul0, ul1, ul2, ul3, read_w2(s_w[wid], l_idx, 2u + h_hlf), s_dhi, s_dlo,
                          2u + h_hlf, l_idx, m_valid);
            }
            if (rk + 32u < lowrank) {
                stage_w2(s_w[wid], sub_r, sub_c, wa, wb);
                up64_step(uh0, uh1, uh2, uh3, ul0, ul1, ul2, ul3, read_w2(s_w[wid], l_idx, h_hlf), s_dhi, s_dlo,
                          4u + h_hlf, l_idx, m_valid);
                if (rk + 48u < lowrank) {
                    up64_step(uh0, uh1, uh2, uh3, ul0, ul1, ul2, ul3, read_w2(s_w[wid], l_idx, 2u + h_hlf), s_dhi,
                              s_dlo, 6u + h_hlf, l_idx, m_valid);
                }
            }
        }
        const uint4 nw  = *reinterpret_cast<const uint4*>(norm_w + col + c_base + h_hlf * 8u);
        const uint4 hv0 = ok0 ? *reinterpret_cast<const uint4*>(h + uint64_t(t0 + l_idx) * kFK + col + c_base + h_hlf * 8u) : z4;
        const uint4 hv1 = ok1 ? *reinterpret_cast<const uint4*>(h + uint64_t(t0 + 16u + l_idx) * kFK + col + c_base + h_hlf * 8u) : z4;
        const uint4 hv2 = ok2 ? *reinterpret_cast<const uint4*>(h + uint64_t(t0 + 32u + l_idx) * kFK + col + c_base + h_hlf * 8u) : z4;
        const uint4 hv3 = ok3 ? *reinterpret_cast<const uint4*>(h + uint64_t(t0 + 48u + l_idx) * kFK + col + c_base + h_hlf * 8u) : z4;
        fold_up8(out0, uh0 + ul0, hv0, nw, s_rinv[l_idx][s]);
        fold_up8(out1, uh1 + ul1, hv1, nw, s_rinv[16u + l_idx][s]);
        fold_up8(out2, uh2 + ul2, hv2, nw, s_rinv[32u + l_idx][s]);
        fold_up8(out3, uh3 + ul3, hv3, nw, s_rinv[48u + l_idx][s]);
    }
    if (ok0) {
        *reinterpret_cast<uint4*>(x_out + uint64_t(t0 + l_idx) * kFH + c_base + h_hlf * 8u) =
            make_uint4(bf_pack2(out0[0] * 0.25f, out0[1] * 0.25f), bf_pack2(out0[2] * 0.25f, out0[3] * 0.25f),
                       bf_pack2(out0[4] * 0.25f, out0[5] * 0.25f), bf_pack2(out0[6] * 0.25f, out0[7] * 0.25f));
    }
    if (ok1) {
        *reinterpret_cast<uint4*>(x_out + uint64_t(t0 + 16u + l_idx) * kFH + c_base + h_hlf * 8u) =
            make_uint4(bf_pack2(out1[0] * 0.25f, out1[1] * 0.25f), bf_pack2(out1[2] * 0.25f, out1[3] * 0.25f),
                       bf_pack2(out1[4] * 0.25f, out1[5] * 0.25f), bf_pack2(out1[6] * 0.25f, out1[7] * 0.25f));
    }
    if (ok2) {
        *reinterpret_cast<uint4*>(x_out + uint64_t(t0 + 32u + l_idx) * kFH + c_base + h_hlf * 8u) =
            make_uint4(bf_pack2(out2[0] * 0.25f, out2[1] * 0.25f), bf_pack2(out2[2] * 0.25f, out2[3] * 0.25f),
                       bf_pack2(out2[4] * 0.25f, out2[5] * 0.25f), bf_pack2(out2[6] * 0.25f, out2[7] * 0.25f));
    }
    if (ok3) {
        *reinterpret_cast<uint4*>(x_out + uint64_t(t0 + 48u + l_idx) * kFH + c_base + h_hlf * 8u) =
            make_uint4(bf_pack2(out3[0] * 0.25f, out3[1] * 0.25f), bf_pack2(out3[2] * 0.25f, out3[3] * 0.25f),
                       bf_pack2(out3[4] * 0.25f, out3[5] * 0.25f), bf_pack2(out3[6] * 0.25f, out3[7] * 0.25f));
    }
}

// MAGNETO_Q4_HC_BM64 (default 0; "1" opts in): BM = 64 token tiles for fused Class F when T >= 256.
bool mhc_bm64_enabled() noexcept {
    const int ov = g_hc_bm64_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e_hc  = std::getenv("MAGNETO_Q4_HC_BM64");
        const char* e_mhc = std::getenv("MAGNETO_Q4_MHC_BM64");
        if (e_hc != nullptr && std::string_view(e_hc) == "1") return true;
        if (e_mhc != nullptr && std::string_view(e_mhc) == "1") return true;
        return false;
    }();
    return enabled;
}

// MAGNETO_Q4_MHC_BM32 (default 1; "0" disables): BM = 32 token tiles for fused Class F when BM = 64 is off or
// below BM = 64's min-T. Legacy MAGNETO_Q4_MHC_BM64 == "0" disables both BM = 64 and BM = 32 (falls back to kFBM = 16).
bool mhc_bm32_enabled() noexcept {
    static const bool enabled = []() {
        const char* e32 = std::getenv("MAGNETO_Q4_MHC_BM32");
        const char* e64 = std::getenv("MAGNETO_Q4_MHC_BM64");
        const bool  off32 = e32 != nullptr && std::string_view(e32) == "0";
        const bool  off64 = e64 != nullptr && std::string_view(e64) == "0";
        return !(off32 || off64);
    }();
    return enabled;
}

typedef _Float16 v8f16 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ v8f16 u4_to_v8f16(uint4 u) { return __builtin_bit_cast(v8f16, u); }

__device__ __forceinline__ v8f32 wmma_f16(v8f16 a, v8f16 b, v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ float group8_max(float x) {
    x = fmaxf(x, __shfl_xor(x, 1, 32));
    x = fmaxf(x, __shfl_xor(x, 2, 32));
    return fmaxf(x, __shfl_xor(x, 4, 32));
}

__device__ __forceinline__ void f16_chunk_scale(float amax, float& inv_s, float& sc) {
    if (amax > 0.0f) {
        inv_s = 16384.0f / amax;
        sc    = amax * (1.0f / 16384.0f);
    } else {
        inv_s = 0.0f;
        sc    = 0.0f;
    }
}

__device__ __forceinline__ uint4 f32x8_to_f16_u4(float4 a, float4 b, float inv_s) {
    auto cvt = [inv_s](float v) -> _Float16 {
        return static_cast<_Float16>(fminf(fmaxf(v * inv_s, -65504.0f), 65504.0f));
    };
    v8f16 r;
    r[0] = cvt(a.x); r[1] = cvt(a.y); r[2] = cvt(a.z); r[3] = cvt(a.w);
    r[4] = cvt(b.x); r[5] = cvt(b.y); r[6] = cvt(b.z); r[7] = cvt(b.w);
    return __builtin_bit_cast(uint4, r);
}

__device__ __forceinline__ uint4 bf_u4_to_f16_u4(uint4 u) {
    auto cvt = [](float v) -> _Float16 {
        return static_cast<_Float16>(fminf(fmaxf(v, -65504.0f), 65504.0f));
    };
    v8f16 r;
    r[0] = cvt(bf_lo(u.x)); r[1] = cvt(bf_hi(u.x));
    r[2] = cvt(bf_lo(u.y)); r[3] = cvt(bf_hi(u.y));
    r[4] = cvt(bf_lo(u.z)); r[5] = cvt(bf_hi(u.z));
    r[6] = cvt(bf_lo(u.w)); r[7] = cvt(bf_hi(u.w));
    return __builtin_bit_cast(uint4, r);
}

__device__ __forceinline__ void stage_w2_f16(uint4 (&sw)[16][4], uint32_t sub_r, uint32_t sub_c, uint4 a, uint4 b) {
    const uint4 fa = bf_u4_to_f16_u4(a);
    const uint4 fb = bf_u4_to_f16_u4(b);
    q4_wave_lds_fence();
    sw[sub_r][sub_c ^ ((sub_r >> 2) & 3u)]             = fa;
    sw[sub_r + 8u][sub_c ^ (((sub_r + 8u) >> 2) & 3u)] = fb;
    q4_wave_lds_fence();
}

__device__ __forceinline__ v8f16 read_w2_f16(const uint4 (&sw)[16][4], uint32_t l_idx, uint32_t col) {
    return u4_to_v8f16(sw[l_idx][col ^ ((l_idx >> 2) & 3u)]);
}

__device__ __forceinline__ void down64_f16_tile(v8f32& a0, v8f32& a1, v8f32& a2, v8f32& a3, const uint4 (&sw)[16][4],
                                                const uint4 (&sf16)[kBM64][8], const float (&shsc)[kBM64], uint32_t hf,
                                                uint32_t l_idx, uint32_t h_hlf, uint32_t m_valid) {
    v8f32 c0 = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32 c1 = c0, c2 = c0, c3 = c0;
#pragma unroll
    for (uint32_t kk = 0u; kk < 2u; ++kk) {
        const v8f16    wf = read_w2_f16(sw, l_idx, kk * 2u + h_hlf);
        const uint32_t c  = (hf * 4u + kk * 2u + h_hlf) ^ (l_idx & 7u);
        c0                = wmma_f16(wf, u4_to_v8f16(sf16[l_idx][c]), c0);
        if (16u < m_valid) c1 = wmma_f16(wf, u4_to_v8f16(sf16[16u + l_idx][c]), c1);
        if (32u < m_valid) c2 = wmma_f16(wf, u4_to_v8f16(sf16[32u + l_idx][c]), c2);
        if (48u < m_valid) c3 = wmma_f16(wf, u4_to_v8f16(sf16[48u + l_idx][c]), c3);
    }
    const float sc0 = shsc[l_idx];
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) a0[e] = fmaf(c0[e], sc0, a0[e]);
    if (16u < m_valid) {
        const float sc1 = shsc[16u + l_idx];
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) a1[e] = fmaf(c1[e], sc1, a1[e]);
    }
    if (32u < m_valid) {
        const float sc2 = shsc[32u + l_idx];
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) a2[e] = fmaf(c2[e], sc2, a2[e]);
    }
    if (48u < m_valid) {
        const float sc3 = shsc[48u + l_idx];
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) a3[e] = fmaf(c3[e], sc3, a3[e]);
    }
}

template <bool kWithInj>
__global__ __launch_bounds__(kThreads) void k_hc_norm_down_wmma_f16_bm64(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, const uint16_t* __restrict__ w_down,
    const uint16_t* __restrict__ w_inj, float* __restrict__ r_inv, float* __restrict__ d, float* __restrict__ inj,
    uint32_t num_tokens, uint32_t lowrank, float eps) {
    __shared__ float s_rinv[kBM64][4];   //  1,024 B
    __shared__ uint4 s_f16[kBM64][8];    //  8,192 B
    __shared__ float s_hsc[kBM64];       //    256 B
    __shared__ uint4 s_w[kWaves][16][4]; //  8,192 B
    static_assert(sizeof(s_rinv) + sizeof(s_f16) + sizeof(s_hsc) + sizeof(s_w) == 17664u,
                  "bm64 f16 down LDS footprint");
    const uint32_t t0 = blockIdx.x * kBM64;
    if (t0 >= num_tokens) return;
    const uint32_t  m_valid = (num_tokens - t0) < kBM64 ? (num_tokens - t0) : kBM64;
    const uint32_t  tid     = threadIdx.x;
    const uint32_t  lane    = tid & 31u;
    const uint32_t  wid     = tid >> 5;
    const uint16_t* hb      = h + uint64_t(t0) * kFK;

    // ---- pass 1: r_inv[t, s] ----
#pragma unroll 1
    for (uint32_t q = 0u; q < 32u; ++q) {
        const uint32_t g  = wid * 32u + q;
        const uint32_t tm = g >> 2;
        const uint32_t s  = g & 3u;
        float          r  = 0.0f;
        if (tm < m_valid) {
            const uint16_t* row = hb + uint64_t(tm) * kFK + s * kFH + lane * 8u;
            float           ss  = 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint4 v  = *reinterpret_cast<const uint4*>(row + i * 256u);
                const float x0 = bf_lo(v.x), x1 = bf_hi(v.x), x2 = bf_lo(v.y), x3 = bf_hi(v.y);
                const float x4 = bf_lo(v.z), x5 = bf_hi(v.z), x6 = bf_lo(v.w), x7 = bf_hi(v.w);
                ss = fmaf(x0, x0, ss); ss = fmaf(x1, x1, ss); ss = fmaf(x2, x2, ss); ss = fmaf(x3, x3, ss);
                ss = fmaf(x4, x4, ss); ss = fmaf(x5, x5, ss); ss = fmaf(x6, x6, ss); ss = fmaf(x7, x7, ss);
            }
            ss = wave32_sum(ss);
            r  = 1.0f / sqrtf(ss * (1.0f / float(kFH)) + eps);
            if (lane == 0u) r_inv[uint64_t(t0 + tm) * 4u + s] = r;
        }
        if (lane == 0u) s_rinv[tm][s] = r;
    }
    q4_lds_barrier();

    // ---- pass 2: single-pass scaled FP16 WMMA across 64-wide K chunks ----
    const uint32_t  tmA    = tid >> 3;        // 0..31
    const uint32_t  tmB    = 32u + tmA;       // 32..63
    const uint32_t  c8     = tid & 7u;        // 0..7
    const bool      okA    = tmA < m_valid;
    const bool      okB    = tmB < m_valid;
    const uint32_t  h_hlf  = lane >> 4;
    const uint32_t  l_idx  = lane & 15u;
    const uint32_t  sub_r  = lane >> 2;
    const uint32_t  sub_c  = lane & 3u;
    const uint32_t  r_t0   = wid * 16u;
    const uint32_t  r_t1   = r_t0 + kWaves * 16u;
    const bool      has0   = r_t0 < lowrank;
    const bool      has1   = r_t1 < lowrank;
    const uint16_t* hrowA  = hb + uint64_t(okA ? tmA : 0u) * kFK + c8 * 8u;
    const uint16_t* hrowB  = hb + uint64_t(okB ? tmB : 0u) * kFK + c8 * 8u;
    const uint16_t* nwp    = norm_w + c8 * 8u;
    const uint16_t* wd0    = w_down + uint64_t(has0 ? (r_t0 + sub_r) : 0u) * kFK + sub_c * 8u;
    const uint16_t* wd1    = w_down + uint64_t(has1 ? (r_t1 + sub_r) : 0u) * kFK + sub_c * 8u;
    const uint4     z4     = make_uint4(0u, 0u, 0u, 0u);
    const v8f32     z8     = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32           acc0_0 = z8, acc0_1 = z8, acc0_2 = z8, acc0_3 = z8;
    v8f32           acc1_0 = z8, acc1_1 = z8, acc1_2 = z8, acc1_3 = z8;
    [[maybe_unused]] float4 iaE_A = make_float4(0.0f, 0.0f, 0.0f, 0.0f), iaO_A = iaE_A;
    [[maybe_unused]] float4 iaE_B = make_float4(0.0f, 0.0f, 0.0f, 0.0f), iaO_B = iaE_B;

    // [P16-W6] The (1 + norm_w) gains arrive precomputed (nwp0 = elements 0..3, nwp1 = 4..7 of the thread's chunk): they are
    // identical for the A and B token rows, so the 8 adds are issued once per p instead of once per row.
    auto stage_hn_f16 = [&](uint32_t tm, uint4 hv, float4 nwp0, float4 nwp1, float r, bool ok, float4& x0, float4& x1) {
        const float o0 = ok ? (bf_lo(hv.x) * r) * nwp0.x : 0.0f;
        const float o1 = ok ? (bf_hi(hv.x) * r) * nwp0.y : 0.0f;
        const float o2 = ok ? (bf_lo(hv.y) * r) * nwp0.z : 0.0f;
        const float o3 = ok ? (bf_hi(hv.y) * r) * nwp0.w : 0.0f;
        const float o4 = ok ? (bf_lo(hv.z) * r) * nwp1.x : 0.0f;
        const float o5 = ok ? (bf_hi(hv.z) * r) * nwp1.y : 0.0f;
        const float o6 = ok ? (bf_lo(hv.w) * r) * nwp1.z : 0.0f;
        const float o7 = ok ? (bf_hi(hv.w) * r) * nwp1.w : 0.0f;
        x0 = make_float4(o0, o1, o2, o3);
        x1 = make_float4(o4, o5, o6, o7);
        float mx = fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3)));
        mx       = fmaxf(mx, fmaxf(fmaxf(fabsf(o4), fabsf(o5)), fmaxf(fabsf(o6), fabsf(o7))));
        mx       = group8_max(mx);
        float inv_s, sc;
        f16_chunk_scale(mx, inv_s, sc);
        s_f16[tm][c8 ^ (tm & 7u)] = ok ? f32x8_to_f16_u4(x0, x1, inv_s) : z4;
        if (c8 == 0u) s_hsc[tm] = ok ? sc : 0.0f;
    };

#pragma unroll 1
    for (uint32_t k0 = 0u; k0 < kFK; k0 += 2u * kBKC) {
#pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) {
            const uint32_t kb  = k0 + p * kBKC;
            const uint4    hvA = okA ? *reinterpret_cast<const uint4*>(hrowA + kb) : z4;
            const uint4    hvB = okB ? *reinterpret_cast<const uint4*>(hrowB + kb) : z4;
            const uint4    nw  = *reinterpret_cast<const uint4*>(nwp + kb);
            const float4   nwp0 = make_float4(1.0f + bf_lo(nw.x), 1.0f + bf_hi(nw.x), 1.0f + bf_lo(nw.y),
                                              1.0f + bf_hi(nw.y));
            const float4   nwp1 = make_float4(1.0f + bf_lo(nw.z), 1.0f + bf_hi(nw.z), 1.0f + bf_lo(nw.w),
                                              1.0f + bf_hi(nw.w));
            [[maybe_unused]] uint4 wi0 = z4, wi1 = z4, wi2 = z4, wi3 = z4;
            if constexpr (kWithInj) {
                const uint16_t* wip = w_inj + kb + c8 * 8u;
                wi0 = *reinterpret_cast<const uint4*>(wip);
                wi1 = *reinterpret_cast<const uint4*>(wip + uint64_t(kFK));
                wi2 = *reinterpret_cast<const uint4*>(wip + 2ull * kFK);
                wi3 = *reinterpret_cast<const uint4*>(wip + 3ull * kFK);
            }
            uint4 wa0 = z4, wa1 = z4;
            if (has0) {
                wa0 = *reinterpret_cast<const uint4*>(wd0 + kb);
                wa1 = *reinterpret_cast<const uint4*>(wd0 + kb + 8ull * kFK);
            }
            const uint32_t s_idx = kb >> 11;
            {
                float4 xA0, xA1;
                stage_hn_f16(tmA, hvA, nwp0, nwp1, s_rinv[tmA][s_idx], okA, xA0, xA1);
                if constexpr (kWithInj) {
                    if (p == 0u) {
                        iaE_A.x = dot8(wi0, xA0, xA1, iaE_A.x);
                        iaE_A.y = dot8(wi1, xA0, xA1, iaE_A.y);
                        iaE_A.z = dot8(wi2, xA0, xA1, iaE_A.z);
                        iaE_A.w = dot8(wi3, xA0, xA1, iaE_A.w);
                    } else {
                        iaO_A.x = dot8(wi0, xA0, xA1, iaO_A.x);
                        iaO_A.y = dot8(wi1, xA0, xA1, iaO_A.y);
                        iaO_A.z = dot8(wi2, xA0, xA1, iaO_A.z);
                        iaO_A.w = dot8(wi3, xA0, xA1, iaO_A.w);
                    }
                }
            }
            {
                float4 xB0, xB1;
                stage_hn_f16(tmB, hvB, nwp0, nwp1, s_rinv[tmB][s_idx], okB, xB0, xB1);
                if constexpr (kWithInj) {
                    if (p == 0u) {
                        iaE_B.x = dot8(wi0, xB0, xB1, iaE_B.x);
                        iaE_B.y = dot8(wi1, xB0, xB1, iaE_B.y);
                        iaE_B.z = dot8(wi2, xB0, xB1, iaE_B.z);
                        iaE_B.w = dot8(wi3, xB0, xB1, iaE_B.w);
                    } else {
                        iaO_B.x = dot8(wi0, xB0, xB1, iaO_B.x);
                        iaO_B.y = dot8(wi1, xB0, xB1, iaO_B.y);
                        iaO_B.z = dot8(wi2, xB0, xB1, iaO_B.z);
                        iaO_B.w = dot8(wi3, xB0, xB1, iaO_B.w);
                    }
                }
            }
            q4_lds_barrier();

            if (has0) {
                stage_w2_f16(s_w[wid], sub_r, sub_c, wa0, wa1);
                if (has1) {
                    wa0 = *reinterpret_cast<const uint4*>(wd1 + kb);
                    wa1 = *reinterpret_cast<const uint4*>(wd1 + kb + 8ull * kFK);
                }
                down64_f16_tile(acc0_0, acc0_1, acc0_2, acc0_3, s_w[wid], s_f16, s_hsc, 0u, l_idx, h_hlf, m_valid);
                if (has1) stage_w2_f16(s_w[wid], sub_r, sub_c, wa0, wa1);
                wa0 = *reinterpret_cast<const uint4*>(wd0 + kb + 32u);
                wa1 = *reinterpret_cast<const uint4*>(wd0 + kb + 32u + 8ull * kFK);
                if (has1) down64_f16_tile(acc1_0, acc1_1, acc1_2, acc1_3, s_w[wid], s_f16, s_hsc, 0u, l_idx, h_hlf, m_valid);
                stage_w2_f16(s_w[wid], sub_r, sub_c, wa0, wa1);
                if (has1) {
                    wa0 = *reinterpret_cast<const uint4*>(wd1 + kb + 32u);
                    wa1 = *reinterpret_cast<const uint4*>(wd1 + kb + 32u + 8ull * kFK);
                }
                down64_f16_tile(acc0_0, acc0_1, acc0_2, acc0_3, s_w[wid], s_f16, s_hsc, 1u, l_idx, h_hlf, m_valid);
                if (has1) {
                    stage_w2_f16(s_w[wid], sub_r, sub_c, wa0, wa1);
                    down64_f16_tile(acc1_0, acc1_1, acc1_2, acc1_3, s_w[wid], s_f16, s_hsc, 1u, l_idx, h_hlf, m_valid);
                }
            }
            q4_lds_barrier();
        }
    }

    if constexpr (kWithInj) {
        const float a0A = group8_sum(iaE_A.x) + group8_sum(iaO_A.x);
        const float a1A = group8_sum(iaE_A.y) + group8_sum(iaO_A.y);
        const float a2A = group8_sum(iaE_A.z) + group8_sum(iaO_A.z);
        const float a3A = group8_sum(iaE_A.w) + group8_sum(iaO_A.w);
        if (c8 == 0u && okA) {
            float* ip = inj + uint64_t(t0 + tmA) * 4u;
            ip[0] = 2.0f * sigmoid_f32(a0A * 0.25f);
            ip[1] = 2.0f * sigmoid_f32(a1A * 0.25f);
            ip[2] = 2.0f * sigmoid_f32(a2A * 0.25f);
            ip[3] = 2.0f * sigmoid_f32(a3A * 0.25f);
        }
        const float a0B = group8_sum(iaE_B.x) + group8_sum(iaO_B.x);
        const float a1B = group8_sum(iaE_B.y) + group8_sum(iaO_B.y);
        const float a2B = group8_sum(iaE_B.z) + group8_sum(iaO_B.z);
        const float a3B = group8_sum(iaE_B.w) + group8_sum(iaO_B.w);
        if (c8 == 0u && okB) {
            float* ip = inj + uint64_t(t0 + tmB) * 4u;
            ip[0] = 2.0f * sigmoid_f32(a0B * 0.25f);
            ip[1] = 2.0f * sigmoid_f32(a1B * 0.25f);
            ip[2] = 2.0f * sigmoid_f32(a2B * 0.25f);
            ip[3] = 2.0f * sigmoid_f32(a3B * 0.25f);
        }
    }
    if (l_idx < m_valid) {
        float* drow = d + uint64_t(t0 + l_idx) * lowrank + h_hlf * 8u;
        if (has0) store_silu8(drow + r_t0, acc0_0);
        if (has1) store_silu8(drow + r_t1, acc1_0);
    }
    if (16u + l_idx < m_valid) {
        float* drow = d + uint64_t(t0 + 16u + l_idx) * lowrank + h_hlf * 8u;
        if (has0) store_silu8(drow + r_t0, acc0_1);
        if (has1) store_silu8(drow + r_t1, acc1_1);
    }
    if (32u + l_idx < m_valid) {
        float* drow = d + uint64_t(t0 + 32u + l_idx) * lowrank + h_hlf * 8u;
        if (has0) store_silu8(drow + r_t0, acc0_2);
        if (has1) store_silu8(drow + r_t1, acc1_2);
    }
    if (48u + l_idx < m_valid) {
        float* drow = d + uint64_t(t0 + 48u + l_idx) * lowrank + h_hlf * 8u;
        if (has0) store_silu8(drow + r_t0, acc0_3);
        if (has1) store_silu8(drow + r_t1, acc1_3);
    }
}

__device__ __forceinline__ void up32_f16_step(v8f32& c0, v8f32& c1, v8f16 wf, const uint4 (&sdf16)[kBM32][8],
                                              uint32_t col, uint32_t l_idx, uint32_t m_valid) {
    const uint32_t c = col ^ (l_idx & 7u);
    c0 = wmma_f16(wf, u4_to_v8f16(sdf16[l_idx][c]), c0);
    if (16u < m_valid) {
        c1 = wmma_f16(wf, u4_to_v8f16(sdf16[16u + l_idx][c]), c1);
    }
}

__global__ __launch_bounds__(kThreads, 2) void k_hc_up_mix_wmma_f16_bm32(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, const uint16_t* __restrict__ w_up,
    const float* __restrict__ r_inv, const float* __restrict__ d, uint16_t* __restrict__ x_out, uint32_t num_tokens,
    uint32_t lowrank) {
    __shared__ float s_rinv[kBM32][4];    //    512 B
    __shared__ uint4 s_df16[kBM32][8];     //  4,096 B
    __shared__ float s_dsc[kBM32];         //    128 B
    __shared__ uint4 s_w[kWaves][16][4];   //  8,192 B
    static_assert(sizeof(s_rinv) + sizeof(s_df16) + sizeof(s_dsc) + sizeof(s_w) == 12928u, "bm32 f16 up LDS footprint");
    static_assert(kThreads == kBM32 * 8u, "one d-staging thread per (token, uint4 column)");
    const uint32_t t0 = blockIdx.y * kBM32;
    if (t0 >= num_tokens) return;
    const uint32_t m_valid = (num_tokens - t0) < kBM32 ? (num_tokens - t0) : kBM32;
    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & 31u;
    const uint32_t wid     = tid >> 5;

    if (tid < kBM32 * 4u) {
        const uint32_t tm = tid >> 2;
        const uint32_t s  = tid & 3u;
        s_rinv[tm][s]     = tm < m_valid ? r_inv[uint64_t(t0 + tm) * 4u + s] : 0.0f;
    }

    const uint32_t h_hlf  = lane >> 4;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t sub_r  = lane >> 2;
    const uint32_t sub_c  = lane & 3u;
    const uint32_t c_base = blockIdx.x * kFBC + wid * 16u;
    const uint64_t r8     = uint64_t(8u) * lowrank;
    const uint4    z4     = make_uint4(0u, 0u, 0u, 0u);
    const v8f32    z8     = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t tm_s   = tid >> 3;
    const uint32_t c8_s   = tid & 7u;
    const bool     ok0    = l_idx < m_valid;
    const bool     ok1    = (16u + l_idx) < m_valid;
    v8f32          out0   = z8;
    v8f32          out1   = z8;

#pragma unroll 1
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint32_t  col = s * kFH;
        const uint4     hv0 = ok0 ? *reinterpret_cast<const uint4*>(h + uint64_t(t0 + l_idx) * kFK + col + c_base +
                                                                    h_hlf * 8u)
                                  : z4;
        const uint4     hv1 = ok1 ? *reinterpret_cast<const uint4*>(h + uint64_t(t0 + 16u + l_idx) * kFK + col +
                                                                    c_base + h_hlf * 8u)
                                  : z4;
        const uint4     nw   = *reinterpret_cast<const uint4*>(norm_w + col + c_base + h_hlf * 8u);
        const uint16_t* wrow = w_up + uint64_t(col + c_base + sub_r) * lowrank + sub_c * 8u;
        v8f32           u0   = z8;
        v8f32           u1   = z8;
#pragma unroll 1
        for (uint32_t rk = 0u; rk < lowrank; rk += kBKC) {
            uint4          wa = z4, wb = z4;
            const uint32_t rc0 = rk + sub_c * 8u;
            if (rc0 < lowrank) {
                wa = *reinterpret_cast<const uint4*>(wrow + rk);
                wb = *reinterpret_cast<const uint4*>(wrow + r8 + rk);
            }
            q4_lds_barrier();
            {
                const uint32_t rc  = rk + c8_s * 8u;
                float4         a   = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4         b   = a;
                const bool     act = (tm_s < m_valid && rc < lowrank);
                if (act) {
                    const float* dp = d + uint64_t(t0 + tm_s) * lowrank + rc;
                    a               = *reinterpret_cast<const float4*>(dp);
                    b               = *reinterpret_cast<const float4*>(dp + 4u);
                }
                float mx = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
                mx       = fmaxf(mx, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
                mx       = group8_max(mx);
                float inv_s, sc;
                f16_chunk_scale(mx, inv_s, sc);
                s_df16[tm_s][c8_s ^ (tm_s & 7u)] = act ? f32x8_to_f16_u4(a, b, inv_s) : z4;
                if (c8_s == 0u) s_dsc[tm_s] = (tm_s < m_valid) ? sc : 0.0f;
            }
            q4_lds_barrier();

            v8f32 c0 = z8;
            v8f32 c1 = z8;
            stage_w2_f16(s_w[wid], sub_r, sub_c, wa, wb);
            wa = z4;
            wb = z4;
            if (rc0 + 32u < lowrank) {
                wa = *reinterpret_cast<const uint4*>(wrow + rk + 32u);
                wb = *reinterpret_cast<const uint4*>(wrow + r8 + rk + 32u);
            }
            up32_f16_step(c0, c1, read_w2_f16(s_w[wid], l_idx, h_hlf), s_df16, h_hlf, l_idx, m_valid);
            if (rk + 16u < lowrank) {
                up32_f16_step(c0, c1, read_w2_f16(s_w[wid], l_idx, 2u + h_hlf), s_df16, 2u + h_hlf, l_idx, m_valid);
            }
            if (rk + 32u < lowrank) {
                stage_w2_f16(s_w[wid], sub_r, sub_c, wa, wb);
                up32_f16_step(c0, c1, read_w2_f16(s_w[wid], l_idx, h_hlf), s_df16, 4u + h_hlf, l_idx, m_valid);
                if (rk + 48u < lowrank) {
                    up32_f16_step(c0, c1, read_w2_f16(s_w[wid], l_idx, 2u + h_hlf), s_df16, 6u + h_hlf, l_idx,
                                  m_valid);
                }
            }
            const float sc0 = s_dsc[l_idx];
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) u0[e] = fmaf(c0[e], sc0, u0[e]);
            if (ok1) {
                const float sc1 = s_dsc[16u + l_idx];
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) u1[e] = fmaf(c1[e], sc1, u1[e]);
            }
        }
        fold_up8(out0, u0, hv0, nw, s_rinv[l_idx][s]);
        fold_up8(out1, u1, hv1, nw, s_rinv[16u + l_idx][s]);
    }
    if (ok0) {
        *reinterpret_cast<uint4*>(x_out + uint64_t(t0 + l_idx) * kFH + c_base + h_hlf * 8u) =
            make_uint4(bf_pack2(out0[0] * 0.25f, out0[1] * 0.25f), bf_pack2(out0[2] * 0.25f, out0[3] * 0.25f),
                       bf_pack2(out0[4] * 0.25f, out0[5] * 0.25f), bf_pack2(out0[6] * 0.25f, out0[7] * 0.25f));
    }
    if (ok1) {
        *reinterpret_cast<uint4*>(x_out + uint64_t(t0 + 16u + l_idx) * kFH + c_base + h_hlf * 8u) =
            make_uint4(bf_pack2(out1[0] * 0.25f, out1[1] * 0.25f), bf_pack2(out1[2] * 0.25f, out1[3] * 0.25f),
                       bf_pack2(out1[4] * 0.25f, out1[5] * 0.25f), bf_pack2(out1[6] * 0.25f, out1[7] * 0.25f));
    }
}

// ---------------------------------------------------------------------------------------------------------
// [P16-W2] MAGNETO_Q4_HC_PREFILL_1PASS (default 0 = the legacy f16_bm64 + f16_bm32 pair above; "1" enables this path).
//
// RMSNorm linearity, per stream s (K block s * 2048 .. +2047, r_s = rsqrt(sum_k h_k^2 / 2048 + eps), hn_k = h_k r_s (1 + w_k)):
//     sum_{k in s} W[row, k] hn_k = r_s * sum_{k in s} W[row, k] (h_k (1 + w_k))
// so ONE read of h yields, per stream s, BOTH ss_s = sum h^2 (FP32 FMA chain, group-of-8 shuffle sum) AND the chunk-scaled FP16
// WMMA partial P_s = W_down[:, s-block] . (h (1 + w)) (+ the exact-FP32 W_inj dots of h (1 + w) when kWithInj); at the end of
// each stream r_s is formed and the partials fold into the totals: acc += r_s * P_s (8 live partial + 8 total v8f32 per lane,
// named scalars only). No separate r_inv pass and no hi/lo split. The activation staging is the legacy
// k_hc_norm_down_wmma_f16_bm64 / k_hc_up_mix_wmma_f16_bm32 recipe: every (token, 64-wide K | r chunk) group of 8 lanes takes
// its amax (group8_max), f16_chunk_scale() maps it to 2^14 (the FP16 mantissa is fully used whatever the magnitude of
// h (1 + w) / d), the FP16 operand is f32x8_to_f16_u4(), and the WMMA FP32 chunk sum is multiplied back by the chunk scale
// (fmaf) when it joins the running partial. W is BF16 -> FP16 (stage_w2_f16). Deterministic (fixed K order, fixed fold
// order); r_inv agrees with the legacy kernels to FP32 rounding, inj is NOT bit-identical (r_s scales the partial dot, not
// each term). Both kernels fold / scale ONE 16-token tile at a time (a single transient v8f32 WMMA chunk + one scale float
// live; the 4 token tiles' partials / totals are the only long-lived vectors): PRIV = 0, VSP = 0, SSP = 0, LDS-only barriers.
// ---------------------------------------------------------------------------------------------------------
// One 16-token tile: chunk-scaled FP16 K = 32 (2 WMMA K-steps) -> p += sc[row] * c.
__device__ __forceinline__ void down64_f16_acc(v8f32& p, v8f16 wf0, v8f16 wf1, const uint4 (&sf16)[kBM64][8],
                                               const float (&shsc)[kBM64], uint32_t hf, uint32_t row, uint32_t l_idx,
                                               uint32_t h_hlf) {
    const uint32_t swz = l_idx & 7u;
    v8f32          c   = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    c                  = wmma_f16(wf0, u4_to_v8f16(sf16[row][(hf * 4u + h_hlf) ^ swz]), c);
    c                  = wmma_f16(wf1, u4_to_v8f16(sf16[row][(hf * 4u + 2u + h_hlf) ^ swz]), c);
    const float sc     = shsc[row];
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) p[e] = fmaf(c[e], sc, p[e]);
}

// The 4 token tiles of one 32-wide K half (hf) of the staged 64-wide chunk; tiles run one after another.
__device__ __forceinline__ void down64_f16_1p_tile(v8f32& p0, v8f32& p1, v8f32& p2, v8f32& p3, const uint4 (&sw)[16][4],
                                                   const uint4 (&sf16)[kBM64][8], const float (&shsc)[kBM64],
                                                   uint32_t hf, uint32_t l_idx, uint32_t h_hlf, uint32_t m_valid) {
    const v8f16 wf0 = read_w2_f16(sw, l_idx, h_hlf);
    const v8f16 wf1 = read_w2_f16(sw, l_idx, 2u + h_hlf);
    down64_f16_acc(p0, wf0, wf1, sf16, shsc, hf, l_idx, l_idx, h_hlf);
    if (16u < m_valid) down64_f16_acc(p1, wf0, wf1, sf16, shsc, hf, 16u + l_idx, l_idx, h_hlf);
    if (32u < m_valid) down64_f16_acc(p2, wf0, wf1, sf16, shsc, hf, 32u + l_idx, l_idx, h_hlf);
    if (48u < m_valid) down64_f16_acc(p3, wf0, wf1, sf16, shsc, hf, 48u + l_idx, l_idx, h_hlf);
}

// tot += r * part; part = 0 (the stream-end fold).
__device__ __forceinline__ void fold_scaled8(v8f32& tot, v8f32& part, float r) {
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) tot[e] = fmaf(r, part[e], tot[e]);
    part = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
}

// Kernel 1: grid (ceil(T / 64), ceil(R / 128)), block 256 (8 waves) -> 64 tokens x 128 low-rank rows; LDS 16,896 B. Same
// thread / WMMA mapping as k_hc_norm_down_wmma_f16_bm64 (thread (tm = tid >> 3 [+ 32], c8 = tid & 7) stages ONE uint4 of h /
// norm_w per 64-wide K chunk; wave w owns the W_down row tile 16 w (+ 128 blockIdx.y)); s_f16 holds the chunk-scaled FP16
// h (1 + w) un-normalized, s_hsc its per-(token, chunk) scale. K runs stream by stream (16 trips of 128 per stream); inj lane
// c8 & 3 keeps output (c8 & 3) of the group-sum (4 dots -> 1 total VGPR).
template <bool kWithInj>
__global__ __launch_bounds__(kThreads) void k_hc_norm_down_wmma_f16_1p_bm64(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, const uint16_t* __restrict__ w_down,
    const uint16_t* __restrict__ w_inj, float* __restrict__ r_inv, float* __restrict__ d, float* __restrict__ inj,
    uint32_t num_tokens, uint32_t lowrank, float eps) {
    __shared__ float s_rinv[kBM64];       //    256 B (the CURRENT stream's r_s only)
    __shared__ uint4 s_f16[kBM64][8];     //  8,192 B
    __shared__ float s_hsc[kBM64];        //    256 B
    __shared__ uint4 s_w[kWaves][16][4];  //  8,192 B
    static_assert(sizeof(s_rinv) + sizeof(s_f16) + sizeof(s_hsc) + sizeof(s_w) == 16896u,
                  "1p f16 bm64 down LDS footprint");
    const uint32_t t0 = blockIdx.x * kBM64;
    if (t0 >= num_tokens) return;  // block-uniform before any barrier
    const uint32_t  m_valid = (num_tokens - t0) < kBM64 ? (num_tokens - t0) : kBM64;
    const uint32_t  tid     = threadIdx.x;
    const uint32_t  lane    = tid & 31u;
    const uint32_t  wid     = tid >> 5;
    const uint16_t* hb      = h + uint64_t(t0) * kFK;

    const uint32_t  tmA    = tid >> 3;   // 0..31
    const uint32_t  tmB    = 32u + tmA;  // 32..63
    const uint32_t  c8     = tid & 7u;
    const bool      okA    = tmA < m_valid;
    const bool      okB    = tmB < m_valid;
    const uint32_t  h_hlf  = lane >> 4;
    const uint32_t  l_idx  = lane & 15u;
    const uint32_t  sub_r  = lane >> 2;
    const uint32_t  sub_c  = lane & 3u;
    // The low-rank rows are tiled across blockIdx.y (one 16-row tile per wave, kWaves * 16 rows per y-block): every y-block
    // re-reads h and re-forms r_s locally (cheap), but ONLY y-block 0 (block-uniform) writes the global r_inv and does the
    // W_inj work, so the second row tile's 32 accumulator VGPRs + its w_down prefetch are gone (no spills).
    const uint32_t  r_t0   = blockIdx.y * (kWaves * 16u) + wid * 16u;
    const bool      has0   = r_t0 < lowrank;
    const bool      lead   = blockIdx.y == 0u;
    const uint16_t* hrowA  = hb + uint64_t(okA ? tmA : 0u) * kFK + c8 * 8u;
    const uint16_t* hrowB  = hb + uint64_t(okB ? tmB : 0u) * kFK + c8 * 8u;
    const uint16_t* nwp    = norm_w + c8 * 8u;
    const uint16_t* wd0    = w_down + uint64_t(has0 ? (r_t0 + sub_r) : 0u) * kFK + sub_c * 8u;
    const uint4     z4     = make_uint4(0u, 0u, 0u, 0u);
    const v8f32     z8     = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    // Per-stream partials (token tile 0..3) and the running totals.
    v8f32           p0_0 = z8, p0_1 = z8, p0_2 = z8, p0_3 = z8;
    v8f32           t0_0 = z8, t0_1 = z8, t0_2 = z8, t0_3 = z8;
    float           ssA = 0.0f, ssB = 0.0f;
    [[maybe_unused]] float4 iaA = make_float4(0.0f, 0.0f, 0.0f, 0.0f);  // per-stream W_inj dots (4 rows)
    [[maybe_unused]] float4 iaB = iaA;
    [[maybe_unused]] float  itA = 0.0f, itB = 0.0f;  // running inj total, output c8 & 3

    // hn' = h (1 + w) (FP32, returned for the exact inj dots) -> chunk-scaled FP16 in LDS; returns ss + sum h^2 of the 8
    // elements (FP32 FMA chain). Executed by every lane (group8_max shuffles): invalid rows stage zeros / scale 0.
    auto stage_x = [&](uint32_t tm, uint4 hv, uint4 nw, bool ok, float ss, float4& x0, float4& x1) -> float {
        const float h0 = bf_lo(hv.x), h1 = bf_hi(hv.x), h2 = bf_lo(hv.y), h3 = bf_hi(hv.y);
        const float h4 = bf_lo(hv.z), h5 = bf_hi(hv.z), h6 = bf_lo(hv.w), h7 = bf_hi(hv.w);
        ss = fmaf(h0, h0, ss); ss = fmaf(h1, h1, ss); ss = fmaf(h2, h2, ss); ss = fmaf(h3, h3, ss);
        ss = fmaf(h4, h4, ss); ss = fmaf(h5, h5, ss); ss = fmaf(h6, h6, ss); ss = fmaf(h7, h7, ss);
        const float o0 = h0 * (1.0f + bf_lo(nw.x)), o1 = h1 * (1.0f + bf_hi(nw.x));
        const float o2 = h2 * (1.0f + bf_lo(nw.y)), o3 = h3 * (1.0f + bf_hi(nw.y));
        const float o4 = h4 * (1.0f + bf_lo(nw.z)), o5 = h5 * (1.0f + bf_hi(nw.z));
        const float o6 = h6 * (1.0f + bf_lo(nw.w)), o7 = h7 * (1.0f + bf_hi(nw.w));
        x0 = make_float4(o0, o1, o2, o3);
        x1 = make_float4(o4, o5, o6, o7);
        float mx = fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3)));
        mx       = fmaxf(mx, fmaxf(fmaxf(fabsf(o4), fabsf(o5)), fmaxf(fabsf(o6), fabsf(o7))));
        mx       = group8_max(mx);
        float inv_s, sc;
        f16_chunk_scale(mx, inv_s, sc);
        s_f16[tm][c8 ^ (tm & 7u)] = ok ? f32x8_to_f16_u4(x0, x1, inv_s) : z4;
        if (c8 == 0u) s_hsc[tm] = ok ? sc : 0.0f;
        return ss;
    };

#pragma unroll 1
    for (uint32_t s = 0u; s < 4u; ++s) {
#pragma unroll 1
        for (uint32_t k0 = s * kFH; k0 < (s + 1u) * kFH; k0 += 2u * kBKC) {
#pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                const uint32_t kb  = k0 + p * kBKC;
                const uint4    hvA = okA ? *reinterpret_cast<const uint4*>(hrowA + kb) : z4;
                const uint4    hvB = okB ? *reinterpret_cast<const uint4*>(hrowB + kb) : z4;
                const uint4    nw  = *reinterpret_cast<const uint4*>(nwp + kb);
                uint4 wa0 = z4, wa1 = z4;
                if (has0) {
                    wa0 = *reinterpret_cast<const uint4*>(wd0 + kb);
                    wa1 = *reinterpret_cast<const uint4*>(wd0 + kb + 8ull * kFK);
                }
                float4 xA0, xA1, xB0, xB1;
                ssA = stage_x(tmA, hvA, nw, okA, ssA, xA0, xA1);
                ssB = stage_x(tmB, hvB, nw, okB, ssB, xB0, xB1);
                if constexpr (kWithInj) {
                    // y-block 0 only (block-uniform). One w_inj row at a time (never 4 uint4 live): each of the 4 dot
                    // chains is independent, so the per-output FP32 sums are unchanged.
                    if (lead) {
                        const uint16_t* wip = w_inj + kb + c8 * 8u;
                        {
                            const uint4 wi = *reinterpret_cast<const uint4*>(wip);
                            iaA.x          = dot8(wi, xA0, xA1, iaA.x);
                            iaB.x          = dot8(wi, xB0, xB1, iaB.x);
                        }
                        {
                            const uint4 wi = *reinterpret_cast<const uint4*>(wip + uint64_t(kFK));
                            iaA.y          = dot8(wi, xA0, xA1, iaA.y);
                            iaB.y          = dot8(wi, xB0, xB1, iaB.y);
                        }
                        {
                            const uint4 wi = *reinterpret_cast<const uint4*>(wip + 2ull * kFK);
                            iaA.z          = dot8(wi, xA0, xA1, iaA.z);
                            iaB.z          = dot8(wi, xB0, xB1, iaB.z);
                        }
                        {
                            const uint4 wi = *reinterpret_cast<const uint4*>(wip + 3ull * kFK);
                            iaA.w          = dot8(wi, xA0, xA1, iaA.w);
                            iaB.w          = dot8(wi, xB0, xB1, iaB.w);
                        }
                    }
                }
                q4_lds_barrier();  // RAW: s_f16 / s_hsc of this chunk visible

                if (has0) {
                    stage_w2_f16(s_w[wid], sub_r, sub_c, wa0, wa1);
                    wa0 = *reinterpret_cast<const uint4*>(wd0 + kb + 32u);
                    wa1 = *reinterpret_cast<const uint4*>(wd0 + kb + 32u + 8ull * kFK);
                    down64_f16_1p_tile(p0_0, p0_1, p0_2, p0_3, s_w[wid], s_f16, s_hsc, 0u, l_idx, h_hlf, m_valid);
                    stage_w2_f16(s_w[wid], sub_r, sub_c, wa0, wa1);
                    down64_f16_1p_tile(p0_0, p0_1, p0_2, p0_3, s_w[wid], s_f16, s_hsc, 1u, l_idx, h_hlf, m_valid);
                }
                q4_lds_barrier();  // WAR: every wave done with s_f16 / s_hsc before the next chunk overwrites them
            }
        }

        // ---- stream s done: r_s, then acc += r_s * P_s ----
        ssA = group8_sum(ssA);  // butterfly: every lane of the 8-lane token group holds the same sum
        ssB = group8_sum(ssB);
        const float rA = okA ? 1.0f / sqrtf(ssA * (1.0f / float(kFH)) + eps) : 0.0f;
        const float rB = okB ? 1.0f / sqrtf(ssB * (1.0f / float(kFH)) + eps) : 0.0f;
        ssA            = 0.0f;
        ssB            = 0.0f;
        if (c8 == 0u) {
            s_rinv[tmA] = rA;
            s_rinv[tmB] = rB;
            if (lead) {  // block-uniform: only y-block 0 publishes r_inv (every y-block computes the identical value)
                if (okA) r_inv[uint64_t(t0 + tmA) * 4u + s] = rA;
                if (okB) r_inv[uint64_t(t0 + tmB) * 4u + s] = rB;
            }
        }
        if constexpr (kWithInj) {
            if (lead) {  // block-uniform: the shuffles below are still executed by every lane of the wave
                // All shuffles run unconditionally (never inside a lane-divergent select), then lane c8 & 3 picks its output.
                const float    sA0 = group8_sum(iaA.x), sA1 = group8_sum(iaA.y), sA2 = group8_sum(iaA.z),
                               sA3 = group8_sum(iaA.w);
                const float    sB0 = group8_sum(iaB.x), sB1 = group8_sum(iaB.y), sB2 = group8_sum(iaB.z),
                               sB3 = group8_sum(iaB.w);
                const uint32_t jsel = c8 & 3u;
                const float    aA   = jsel == 0u ? sA0 : (jsel == 1u ? sA1 : (jsel == 2u ? sA2 : sA3));
                const float    aB   = jsel == 0u ? sB0 : (jsel == 1u ? sB1 : (jsel == 2u ? sB2 : sB3));
                itA = fmaf(rA, aA, itA);
                itB = fmaf(rB, aB, itB);
                iaA = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                iaB = iaA;
            }
        }
        // RAW: s_rinv visible to the token-per-lane (l_idx) fold. The next s_rinv write is a full stream (>= 32 barriers)
        // away, so no WAR barrier is needed. One token tile at a time.
        q4_lds_barrier();
        fold_scaled8(t0_0, p0_0, s_rinv[l_idx]);
        fold_scaled8(t0_1, p0_1, s_rinv[16u + l_idx]);
        fold_scaled8(t0_2, p0_2, s_rinv[32u + l_idx]);
        fold_scaled8(t0_3, p0_3, s_rinv[48u + l_idx]);
    }

    if constexpr (kWithInj) {
        if (lead) {
            if (c8 < 4u && okA) inj[uint64_t(t0 + tmA) * 4u + c8] = 2.0f * sigmoid_f32(itA * 0.25f);
            if (c8 < 4u && okB) inj[uint64_t(t0 + tmB) * 4u + c8] = 2.0f * sigmoid_f32(itB * 0.25f);
        }
    }
    if (has0) {
        if (l_idx < m_valid) store_silu8(d + uint64_t(t0 + l_idx) * lowrank + h_hlf * 8u + r_t0, t0_0);
        if (16u + l_idx < m_valid) store_silu8(d + uint64_t(t0 + 16u + l_idx) * lowrank + h_hlf * 8u + r_t0, t0_1);
        if (32u + l_idx < m_valid) store_silu8(d + uint64_t(t0 + 32u + l_idx) * lowrank + h_hlf * 8u + r_t0, t0_2);
        if (48u + l_idx < m_valid) store_silu8(d + uint64_t(t0 + 48u + l_idx) * lowrank + h_hlf * 8u + r_t0, t0_3);
    }
}

// One 16-token tile of one 32-wide r half (hf) of the staged 64-wide d chunk: chunk-scaled FP16, u += sc[row] * c.
// `two` (wave-uniform): the half's second 16-wide K-step exists (r tail guard).
__device__ __forceinline__ void up64_f16_acc(v8f32& u, v8f16 wf0, v8f16 wf1, bool two, const uint4 (&sd)[kBM64][8],
                                             const float (&sdsc)[kBM64], uint32_t hf, uint32_t row, uint32_t l_idx,
                                             uint32_t h_hlf) {
    const uint32_t swz = l_idx & 7u;
    v8f32          c   = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    c                  = wmma_f16(wf0, u4_to_v8f16(sd[row][(hf * 4u + h_hlf) ^ swz]), c);
    if (two) c = wmma_f16(wf1, u4_to_v8f16(sd[row][(hf * 4u + 2u + h_hlf) ^ swz]), c);
    const float sc = sdsc[row];
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) u[e] = fmaf(c[e], sc, u[e]);
}

// The 4 token tiles of one 32-wide r half; tiles run one after another (one transient v8f32 chunk live).
__device__ __forceinline__ void up64_f16_half(v8f32& u0, v8f32& u1, v8f32& u2, v8f32& u3, const uint4 (&sw)[16][4],
                                              const uint4 (&sd)[kBM64][8], const float (&sdsc)[kBM64], uint32_t hf,
                                              bool two, uint32_t l_idx, uint32_t h_hlf, uint32_t m_valid) {
    const v8f16 wf0 = read_w2_f16(sw, l_idx, h_hlf);
    v8f16       wf1 = wf0;
    if (two) wf1 = read_w2_f16(sw, l_idx, 2u + h_hlf);
    up64_f16_acc(u0, wf0, wf1, two, sd, sdsc, hf, l_idx, l_idx, h_hlf);
    if (16u < m_valid) up64_f16_acc(u1, wf0, wf1, two, sd, sdsc, hf, 16u + l_idx, l_idx, h_hlf);
    if (32u < m_valid) up64_f16_acc(u2, wf0, wf1, two, sd, sdsc, hf, 32u + l_idx, l_idx, h_hlf);
    if (48u < m_valid) up64_f16_acc(u3, wf0, wf1, two, sd, sdsc, hf, 48u + l_idx, l_idx, h_hlf);
}

// Kernel 2 (1PASS): k_hc_up_mix_wmma_f_bm64's structure (grid (2048 / 128, ceil(T / 64))', block 256, token tile 64) with the
// chunk-scaled FP16 d staging of k_hc_up_mix_wmma_f16_bm32 (group8_max / f16_chunk_scale / f32x8_to_f16_u4, one scale per
// (token, 64-wide r chunk), applied per 32-wide half as the WMMA FP32 sum joins u). r_inv is read straight from global at the
// fold (L2-resident, 1 float per lane per stream): no s_rinv LDS. LDS 16,640 B.
__global__ __launch_bounds__(kThreads) void k_hc_up_mix_wmma_f16_bm64(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, const uint16_t* __restrict__ w_up,
    const float* __restrict__ r_inv, const float* __restrict__ d, uint16_t* __restrict__ x_out, uint32_t num_tokens,
    uint32_t lowrank) {
    __shared__ uint4 s_d[kBM64][8];       //  8,192 B
    __shared__ float s_dsc[kBM64];        //    256 B
    __shared__ uint4 s_w[kWaves][16][4];  //  8,192 B
    static_assert(sizeof(s_d) + sizeof(s_dsc) + sizeof(s_w) == 16640u, "1p f16 bm64 up LDS footprint");
    static_assert(kThreads == kBM64 * 4u, "two d-staging rows (tmA, tmB) per 8 lanes cover the 64-token tile");
    const uint32_t t0 = blockIdx.y * kBM64;
    if (t0 >= num_tokens) return;  // block-uniform before any barrier
    const uint32_t m_valid = (num_tokens - t0) < kBM64 ? (num_tokens - t0) : kBM64;
    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & 31u;
    const uint32_t wid     = tid >> 5;

    const uint32_t h_hlf  = lane >> 4;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t sub_r  = lane >> 2;
    const uint32_t sub_c  = lane & 3u;
    const uint32_t c_base = blockIdx.x * kFBC + wid * 16u;
    const uint64_t r8     = uint64_t(8u) * lowrank;
    const uint4    z4     = make_uint4(0u, 0u, 0u, 0u);
    const v8f32    z8     = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t tmA    = tid >> 3;
    const uint32_t tmB    = 32u + tmA;
    const uint32_t c8_s   = tid & 7u;
    const bool     ok0    = l_idx < m_valid;
    const bool     ok1    = (16u + l_idx) < m_valid;
    const bool     ok2    = (32u + l_idx) < m_valid;
    const bool     ok3    = (48u + l_idx) < m_valid;
    v8f32          out0   = z8, out1 = z8, out2 = z8, out3 = z8;

    // d [token tm, r chunk rk .. rk + 63] -> chunk-scaled FP16 (executed by every lane: group8_max shuffles).
    auto load_d = [&](uint32_t tm, uint32_t rk, float4& a, float4& b) {
        a                 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        b                 = a;
        const uint32_t rc = rk + c8_s * 8u;
        if (tm < m_valid && rc < lowrank) {
            const float* dp = d + uint64_t(t0 + tm) * lowrank + rc;
            a               = *reinterpret_cast<const float4*>(dp);
            b               = *reinterpret_cast<const float4*>(dp + 4u);
        }
    };
    auto stage_d = [&](uint32_t tm, uint32_t rk, float4 a, float4 b) {
        const bool act = (tm < m_valid) && (rk + c8_s * 8u < lowrank);
        float      mx  = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
        mx             = fmaxf(mx, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
        mx             = group8_max(mx);
        float inv_s, sc;
        f16_chunk_scale(mx, inv_s, sc);
        s_d[tm][c8_s ^ (tm & 7u)] = act ? f32x8_to_f16_u4(a, b, inv_s) : z4;
        if (c8_s == 0u) s_dsc[tm] = (tm < m_valid) ? sc : 0.0f;
    };

#pragma unroll 1
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint32_t  col  = s * kFH;
        const uint16_t* wrow = w_up + uint64_t(col + c_base + sub_r) * lowrank + sub_c * 8u;
        v8f32           u0 = z8, u1 = z8, u2 = z8, u3 = z8;
#pragma unroll 1
        for (uint32_t rk = 0u; rk < lowrank; rk += kBKC) {
            uint4          wa = z4, wb = z4;
            const uint32_t rc0 = rk + sub_c * 8u;
            if (rc0 < lowrank) {
                wa = *reinterpret_cast<const uint4*>(wrow + rk);
                wb = *reinterpret_cast<const uint4*>(wrow + r8 + rk);
            }
            float4 dA0, dA1, dB0, dB1;
            load_d(tmA, rk, dA0, dA1);  // global loads stay in flight across the WAR barrier
            load_d(tmB, rk, dB0, dB1);
            q4_lds_barrier();  // WAR: every wave done with the previous chunk's s_d / s_dsc
            stage_d(tmA, rk, dA0, dA1);
            stage_d(tmB, rk, dB0, dB1);
            q4_lds_barrier();  // RAW: s_d / s_dsc visible

            stage_w2_f16(s_w[wid], sub_r, sub_c, wa, wb);
            wa = z4;
            wb = z4;
            if (rc0 + 32u < lowrank) {
                wa = *reinterpret_cast<const uint4*>(wrow + rk + 32u);
                wb = *reinterpret_cast<const uint4*>(wrow + r8 + rk + 32u);
            }
            up64_f16_half(u0, u1, u2, u3, s_w[wid], s_d, s_dsc, 0u, rk + 16u < lowrank, l_idx, h_hlf, m_valid);
            if (rk + 32u < lowrank) {
                stage_w2_f16(s_w[wid], sub_r, sub_c, wa, wb);
                up64_f16_half(u0, u1, u2, u3, s_w[wid], s_d, s_dsc, 1u, rk + 48u < lowrank, l_idx, h_hlf, m_valid);
            }
        }
        // sigmoid(u) * hn fold, one token tile at a time (hv / r_inv loaded just-in-time per tile).
        const uint4 nw        = *reinterpret_cast<const uint4*>(norm_w + col + c_base + h_hlf * 8u);
        auto        fold_tile = [&](v8f32& out, const v8f32& u, uint32_t row, bool ok) {
            const uint4 hv = ok ? *reinterpret_cast<const uint4*>(h + uint64_t(t0 + row) * kFK + col + c_base + h_hlf * 8u)
                                : z4;
            const float r  = ok ? r_inv[uint64_t(t0 + row) * 4u + s] : 0.0f;
            fold_up8(out, u, hv, nw, r);
        };
        fold_tile(out0, u0, l_idx, ok0);
        fold_tile(out1, u1, 16u + l_idx, ok1);
        fold_tile(out2, u2, 32u + l_idx, ok2);
        fold_tile(out3, u3, 48u + l_idx, ok3);
    }
    auto store_x = [&](const v8f32& o, uint32_t row, bool ok) {
        if (ok) {
            *reinterpret_cast<uint4*>(x_out + uint64_t(t0 + row) * kFH + c_base + h_hlf * 8u) =
                make_uint4(bf_pack2(o[0] * 0.25f, o[1] * 0.25f), bf_pack2(o[2] * 0.25f, o[3] * 0.25f),
                           bf_pack2(o[4] * 0.25f, o[5] * 0.25f), bf_pack2(o[6] * 0.25f, o[7] * 0.25f));
        }
    };
    store_x(out0, l_idx, ok0);
    store_x(out1, 16u + l_idx, ok1);
    store_x(out2, 32u + l_idx, ok2);
    store_x(out3, 48u + l_idx, ok3);
}

// ---------------------------------------------------------------------------------------------------------
// [P16-W7] MAGNETO_Q4_HC_PREFILL_W7 (default 1; "0" = the Wave 6 k_hc_norm_down_wmma_f16_bm64 + k_hc_up_mix_wmma_f16_bm64 / bm32
// pair above). Why Wave 6 only reached ~40-54% HBM BW: the down grid was ceil(T / 64) blocks (64 at T = 4096 = 1 WG / CU, 16 at
// T = 1024), each holding 64 accumulator VGPRs + 2 staging rows, with 1,024 wave fences + 256 WG barriers per block (s_w
// hand-off); the up kernel re-read and re-quantized d four times (once per stream) behind another 64 wave fences.
//   k_hc_norm_down_wmma_f16_bm32_w7: BM = 32 tokens (grid ceil(T / 32): 128 blocks at T = 4096, 2 WG / CU, __launch_bounds__(256, 2)),
//     1 staging row per thread, only 32 accumulator VGPRs. W_down is loaded straight into registers per (l_idx = lane & 15,
//     h_hlf = lane >> 4): lane (row r_t + l_idx) takes the 16 contiguous K elements [h_hlf * 16, h_hlf * 16 + 16) of each 32-wide
//     half (2 uint4 = the two WMMA K-steps; the K slot permutation is applied identically to the s_f16 read, so the dot is the
//     same), BF16 -> FP16 in registers: no s_w, no wave fence. Activations are double-buffered (s_f16[2] + s_hsc[2]): ONE block
//     barrier per 64-wide chunk (the Wave 6 kernel issued two plus 8 wave fences). LDS 8,960 B.
//   k_hc_up_mix_wmma_f16_bm32_w7: d [32, lowrank] is chunk-scaled FP16 staged ONCE for all four streams (s_d 16 KiB + s_dsc) behind
//     ONE block barrier; W_up streams straight from global into registers (BF16 -> FP16), 32 accumulator VGPRs. LDS 17,408 B.
// Same chunk-scaled FP16 recipe (group8_max / f16_chunk_scale, one scale per (token, 64-wide chunk), fmaf per 32-wide half) as the
// Wave 6 kernels; r_inv uses rsqrtf (agrees with 1 / sqrtf to ~1 ulp), inj keeps the exact sigmoid_f32. PRIV = VSP = SSP = 0.
// ---------------------------------------------------------------------------------------------------------
// One W_down row tile x one 32-wide K half x both 16-token tiles of the staged chunk: wf0 / wf1 are the lane's two uint4
// (K elements h_hlf * 16 + [0, 8) and [8, 16) of the half) -> s_f16 columns (hf * 4 + h_hlf * 2) + {0, 1}.
__device__ __forceinline__ void down32_w7_half(v8f32& a0, v8f32& a1, v8f16 wf0, v8f16 wf1, const uint4 (&sf)[kBM32][8],
                                               const float (&hsc)[kBM32], uint32_t hf, uint32_t l_idx, uint32_t h_hlf,
                                               bool two) {
    const uint32_t swz = l_idx & 7u;
    const uint32_t cb  = hf * 4u + h_hlf * 2u;
    const uint32_t ca  = cb ^ swz;
    const uint32_t cc  = (cb + 1u) ^ swz;
    v8f32          c   = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    c                  = wmma_f16(wf0, u4_to_v8f16(sf[l_idx][ca]), c);
    c                  = wmma_f16(wf1, u4_to_v8f16(sf[l_idx][cc]), c);
    const float sc0    = hsc[l_idx];
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) a0[e] = fmaf(c[e], sc0, a0[e]);
    if (two) {  // wave-uniform
        v8f32 c1 = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        c1       = wmma_f16(wf0, u4_to_v8f16(sf[16u + l_idx][ca]), c1);
        c1       = wmma_f16(wf1, u4_to_v8f16(sf[16u + l_idx][cc]), c1);
        const float sc1 = hsc[16u + l_idx];
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) a1[e] = fmaf(c1[e], sc1, a1[e]);
    }
}

// [P16-W8] MAGNETO_Q4_HC_PREFILL_W8 (default 1; "0" = the Wave 7 kernels, which this section keeps unchanged). Pure live-range
// reshuffle of the two Wave 7 kernels, bit-identical output (same values, same WMMA / FMA order, same barriers, same LDS):
//   norm_down<true, true>: the next chunk's four w_inj uint4 (16 VGPRs) used to be issued with hvN / nwN at the top of the chunk
//     and so were live across all four down32_w7_half calls next to the 8 W_down uint4 (32 VGPRs) + 32 accumulators + iaE / iaO
//     (the 153-VGPR instance). W8 issues them after the WMMAs (the W_down registers are dead by then and are recycled), right
//     before stage_hn / dot8 consume them; w_inj is 4 rows x 4 KiB shared by every block (L2 resident), so the late issue costs
//     one L2 round trip per chunk that overlaps the stage_hn FP32 math. The compiler-only fence keeps the scheduler from hoisting
//     them back above the WMMAs. norm_down<false, *> never differs from Wave 7 (no w_inj), so W8 dispatches <false, false>.
//   up_mix<true>: the h tiles (hv0 / hv1) and norm_w (nw) of a stream (12 VGPRs) are only consumed by fold_up8 AFTER the rk loop but
//     were loaded before it, live across all of its iterations next to wa / wb / na / nb (32) + u0 / u1 / out0 / out1 (32). W8
//     loads them after the loop (L2 hits: h was just read by the down kernel).
// ---------------------------------------------------------------------------------------------------------
// Compiler-only memory fence: no instruction is emitted; global loads can neither be hoisted above nor sunk below it.
__device__ __forceinline__ void q4_compiler_fence() { asm volatile("" ::: "memory"); }

template <bool kWithInj, bool kW8 = false>
__global__ __launch_bounds__(kThreads, 2) void k_hc_norm_down_wmma_f16_bm32_w7(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, const uint16_t* __restrict__ w_down,
    const uint16_t* __restrict__ w_inj, float* __restrict__ r_inv, float* __restrict__ d, float* __restrict__ inj,
    uint32_t num_tokens, uint32_t lowrank, float eps) {
    static_assert(!kW8 || kWithInj, "k_hc_norm_down_wmma_f16_bm32_w7: the W8 w_inj reshuffle exists for kWithInj only");
    __shared__ float s_rinv[kBM32][4];     //    512 B
    __shared__ uint4 s_f16[2][kBM32][8];   //  8,192 B  (double-buffered 64-wide chunk, [tm][c ^ (tm & 7)])
    __shared__ float s_hsc[2][kBM32];      //    256 B
    static_assert(sizeof(s_rinv) + sizeof(s_f16) + sizeof(s_hsc) == 8960u, "bm32 w7 down LDS footprint");
    static_assert(kThreads == kBM32 * 8u, "one staging thread per (token, uint4 column)");
    const uint32_t t0 = blockIdx.x * kBM32;
    if (t0 >= num_tokens) return;  // block-uniform before any barrier
    const uint32_t  m_valid = (num_tokens - t0) < kBM32 ? (num_tokens - t0) : kBM32;
    const uint32_t  tid     = threadIdx.x;
    const uint32_t  lane    = tid & 31u;
    const uint32_t  wid     = tid >> 5;
    const uint16_t* hb      = h + uint64_t(t0) * kFK;

    // ---- pass 1: r_inv[t, s] (32 tokens x 4 streams = 128 rows, 16 per wave) ----
#pragma unroll 2
    for (uint32_t q = 0u; q < 16u; ++q) {
        const uint32_t g  = wid * 16u + q;
        const uint32_t tm = g >> 2;
        const uint32_t s  = g & 3u;
        float          r  = 0.0f;
        if (tm < m_valid) {  // wave-uniform
            const uint16_t* row = hb + uint64_t(tm) * kFK + s * kFH + lane * 8u;
            float           ss  = 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint4 v  = *reinterpret_cast<const uint4*>(row + i * 256u);
                const float x0 = bf_lo(v.x), x1 = bf_hi(v.x), x2 = bf_lo(v.y), x3 = bf_hi(v.y);
                const float x4 = bf_lo(v.z), x5 = bf_hi(v.z), x6 = bf_lo(v.w), x7 = bf_hi(v.w);
                ss = fmaf(x0, x0, ss); ss = fmaf(x1, x1, ss); ss = fmaf(x2, x2, ss); ss = fmaf(x3, x3, ss);
                ss = fmaf(x4, x4, ss); ss = fmaf(x5, x5, ss); ss = fmaf(x6, x6, ss); ss = fmaf(x7, x7, ss);
            }
            ss = wave32_sum(ss);
            r  = rsqrtf(ss * (1.0f / float(kFH)) + eps);
            if (lane == 0u) r_inv[uint64_t(t0 + tm) * 4u + s] = r;
        }
        if (lane == 0u) s_rinv[tm][s] = r;
    }
    q4_lds_barrier();

    // ---- pass 2 ----
    const uint32_t tm    = tid >> 3;  // 0..31
    const uint32_t c8    = tid & 7u;
    const bool     ok    = tm < m_valid;
    const uint32_t h_hlf = lane >> 4;
    const uint32_t l_idx = lane & 15u;
    const uint32_t r_t0  = wid * 16u;
    const uint32_t r_t1  = r_t0 + kWaves * 16u;
    const bool     has0  = r_t0 < lowrank;
    const bool     has1  = r_t1 < lowrank;
    const bool     two   = 16u < m_valid;  // wave-uniform: token tile 1 holds a valid row
    const uint16_t* hrow = hb + uint64_t(ok ? tm : 0u) * kFK + c8 * 8u;
    const uint16_t* nwp  = norm_w + c8 * 8u;
    const uint16_t* wd0  = w_down + uint64_t(has0 ? (r_t0 + l_idx) : 0u) * kFK + h_hlf * 16u;
    const uint16_t* wd1  = w_down + uint64_t(has1 ? (r_t1 + l_idx) : 0u) * kFK + h_hlf * 16u;
    const uint4     z4   = make_uint4(0u, 0u, 0u, 0u);
    const v8f32     z8   = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32           acc0_0 = z8, acc0_1 = z8;
    v8f32           acc1_0 = z8, acc1_1 = z8;
    [[maybe_unused]] float4 iaE = make_float4(0.0f, 0.0f, 0.0f, 0.0f), iaO = iaE;

    // hn chunk (token tm, 8 K elements of the lane) -> chunk-scaled FP16 into buffer `buf` (every lane executes group8_max).
    auto stage_hn = [&](uint32_t buf, uint4 hv, uint4 nw, float r, float4& x0, float4& x1) {
        const float o0 = ok ? (bf_lo(hv.x) * r) * (1.0f + bf_lo(nw.x)) : 0.0f;
        const float o1 = ok ? (bf_hi(hv.x) * r) * (1.0f + bf_hi(nw.x)) : 0.0f;
        const float o2 = ok ? (bf_lo(hv.y) * r) * (1.0f + bf_lo(nw.y)) : 0.0f;
        const float o3 = ok ? (bf_hi(hv.y) * r) * (1.0f + bf_hi(nw.y)) : 0.0f;
        const float o4 = ok ? (bf_lo(hv.z) * r) * (1.0f + bf_lo(nw.z)) : 0.0f;
        const float o5 = ok ? (bf_hi(hv.z) * r) * (1.0f + bf_hi(nw.z)) : 0.0f;
        const float o6 = ok ? (bf_lo(hv.w) * r) * (1.0f + bf_lo(nw.w)) : 0.0f;
        const float o7 = ok ? (bf_hi(hv.w) * r) * (1.0f + bf_hi(nw.w)) : 0.0f;
        x0 = make_float4(o0, o1, o2, o3);
        x1 = make_float4(o4, o5, o6, o7);
        float mx = fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3)));
        mx       = fmaxf(mx, fmaxf(fmaxf(fabsf(o4), fabsf(o5)), fmaxf(fabsf(o6), fabsf(o7))));
        mx       = group8_max(mx);
        float inv_s, sc;
        f16_chunk_scale(mx, inv_s, sc);
        s_f16[buf][tm][c8 ^ (tm & 7u)] = ok ? f32x8_to_f16_u4(x0, x1, inv_s) : z4;
        if (c8 == 0u) s_hsc[buf][tm] = ok ? sc : 0.0f;
    };
    auto ld_h = [&](uint32_t kb) -> uint4 { return ok ? *reinterpret_cast<const uint4*>(hrow + kb) : z4; };
    auto ld_n = [&](uint32_t kb) -> uint4 { return *reinterpret_cast<const uint4*>(nwp + kb); };

    // chunk 0 -> buffer 0 (even parity: iaE)
    {
        const uint4 hv = ld_h(0u);
        const uint4 nw = ld_n(0u);
        [[maybe_unused]] uint4 wi0 = z4, wi1 = z4, wi2 = z4, wi3 = z4;
        if constexpr (kWithInj) {
            const uint16_t* wip = w_inj + c8 * 8u;
            wi0 = *reinterpret_cast<const uint4*>(wip);
            wi1 = *reinterpret_cast<const uint4*>(wip + uint64_t(kFK));
            wi2 = *reinterpret_cast<const uint4*>(wip + 2ull * kFK);
            wi3 = *reinterpret_cast<const uint4*>(wip + 3ull * kFK);
        }
        float4 x0, x1;
        stage_hn(0u, hv, nw, s_rinv[tm][0], x0, x1);
        if constexpr (kWithInj) {
            iaE.x = dot8(wi0, x0, x1, iaE.x);
            iaE.y = dot8(wi1, x0, x1, iaE.y);
            iaE.z = dot8(wi2, x0, x1, iaE.z);
            iaE.w = dot8(wi3, x0, x1, iaE.w);
        }
    }
    q4_lds_barrier();

#pragma unroll 1
    for (uint32_t k0 = 0u; k0 < kFK; k0 += 2u * kBKC) {
#pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) {
            const uint32_t kb       = k0 + p * kBKC;  // chunk in buffer p
            const uint32_t kn       = kb + kBKC;
            const bool     has_next = kn < kFK;       // block-uniform
            // next chunk's global operands first (their latency hides under this chunk's WMMA)
            uint4 hvN = z4, nwN = z4;
            [[maybe_unused]] uint4 wiN0 = z4, wiN1 = z4, wiN2 = z4, wiN3 = z4;
            if (has_next) {
                hvN = ld_h(kn);
                nwN = ld_n(kn);
                if constexpr (kWithInj && !kW8) {  // W8: issued after the WMMAs (see the kernel header)
                    const uint16_t* wip = w_inj + kn + c8 * 8u;
                    wiN0 = *reinterpret_cast<const uint4*>(wip);
                    wiN1 = *reinterpret_cast<const uint4*>(wip + uint64_t(kFK));
                    wiN2 = *reinterpret_cast<const uint4*>(wip + 2ull * kFK);
                    wiN3 = *reinterpret_cast<const uint4*>(wip + 3ull * kFK);
                }
            }
            // this chunk's W_down: both row tiles x both 32-wide halves, straight into registers
            uint4 w00a = z4, w00b = z4, w01a = z4, w01b = z4;
            uint4 w10a = z4, w10b = z4, w11a = z4, w11b = z4;
            if (has0) {
                w00a = *reinterpret_cast<const uint4*>(wd0 + kb);
                w00b = *reinterpret_cast<const uint4*>(wd0 + kb + 8u);
                w01a = *reinterpret_cast<const uint4*>(wd0 + kb + 32u);
                w01b = *reinterpret_cast<const uint4*>(wd0 + kb + 40u);
            }
            if (has1) {
                w10a = *reinterpret_cast<const uint4*>(wd1 + kb);
                w10b = *reinterpret_cast<const uint4*>(wd1 + kb + 8u);
                w11a = *reinterpret_cast<const uint4*>(wd1 + kb + 32u);
                w11b = *reinterpret_cast<const uint4*>(wd1 + kb + 40u);
            }
            if (has0) {
                down32_w7_half(acc0_0, acc0_1, u4_to_v8f16(bf_u4_to_f16_u4(w00a)), u4_to_v8f16(bf_u4_to_f16_u4(w00b)),
                               s_f16[p], s_hsc[p], 0u, l_idx, h_hlf, two);
            }
            if (has1) {
                down32_w7_half(acc1_0, acc1_1, u4_to_v8f16(bf_u4_to_f16_u4(w10a)), u4_to_v8f16(bf_u4_to_f16_u4(w10b)),
                               s_f16[p], s_hsc[p], 0u, l_idx, h_hlf, two);
            }
            if (has0) {
                down32_w7_half(acc0_0, acc0_1, u4_to_v8f16(bf_u4_to_f16_u4(w01a)), u4_to_v8f16(bf_u4_to_f16_u4(w01b)),
                               s_f16[p], s_hsc[p], 1u, l_idx, h_hlf, two);
            }
            if (has1) {
                down32_w7_half(acc1_0, acc1_1, u4_to_v8f16(bf_u4_to_f16_u4(w11a)), u4_to_v8f16(bf_u4_to_f16_u4(w11b)),
                               s_f16[p], s_hsc[p], 1u, l_idx, h_hlf, two);
            }
            if (has_next) {  // block-uniform: stage the next chunk into the other buffer, ONE barrier
                if constexpr (kWithInj && kW8) {
                    q4_compiler_fence();  // the W_down registers / WMMAs above are done: w_inj reuses their VGPRs
                    const uint16_t* wip = w_inj + kn + c8 * 8u;
                    wiN0 = *reinterpret_cast<const uint4*>(wip);
                    wiN1 = *reinterpret_cast<const uint4*>(wip + uint64_t(kFK));
                    wiN2 = *reinterpret_cast<const uint4*>(wip + 2ull * kFK);
                    wiN3 = *reinterpret_cast<const uint4*>(wip + 3ull * kFK);
                }
                float4 x0, x1;
                stage_hn(p ^ 1u, hvN, nwN, s_rinv[tm][kn >> 11], x0, x1);
                if constexpr (kWithInj) {
                    if (p == 0u) {  // chunk kn is odd -> iaO
                        iaO.x = dot8(wiN0, x0, x1, iaO.x);
                        iaO.y = dot8(wiN1, x0, x1, iaO.y);
                        iaO.z = dot8(wiN2, x0, x1, iaO.z);
                        iaO.w = dot8(wiN3, x0, x1, iaO.w);
                    } else {
                        iaE.x = dot8(wiN0, x0, x1, iaE.x);
                        iaE.y = dot8(wiN1, x0, x1, iaE.y);
                        iaE.z = dot8(wiN2, x0, x1, iaE.z);
                        iaE.w = dot8(wiN3, x0, x1, iaE.w);
                    }
                }
                q4_lds_barrier();
            }
        }
    }

    if constexpr (kWithInj) {
        // group8_sum on every lane (never inside a divergent branch)
        const float a0 = group8_sum(iaE.x) + group8_sum(iaO.x);
        const float a1 = group8_sum(iaE.y) + group8_sum(iaO.y);
        const float a2 = group8_sum(iaE.z) + group8_sum(iaO.z);
        const float a3 = group8_sum(iaE.w) + group8_sum(iaO.w);
        if (c8 == 0u && ok) {
            float* ip = inj + uint64_t(t0 + tm) * 4u;
            ip[0]     = 2.0f * sigmoid_f32(a0 * 0.25f);
            ip[1]     = 2.0f * sigmoid_f32(a1 * 0.25f);
            ip[2]     = 2.0f * sigmoid_f32(a2 * 0.25f);
            ip[3]     = 2.0f * sigmoid_f32(a3 * 0.25f);
        }
    }
    if (l_idx < m_valid) {
        float* drow = d + uint64_t(t0 + l_idx) * lowrank + h_hlf * 8u;
        if (has0) store_silu8(drow + r_t0, acc0_0);
        if (has1) store_silu8(drow + r_t1, acc1_0);
    }
    if (16u + l_idx < m_valid) {
        float* drow = d + uint64_t(t0 + 16u + l_idx) * lowrank + h_hlf * 8u;
        if (has0) store_silu8(drow + r_t0, acc0_1);
        if (has1) store_silu8(drow + r_t1, acc1_1);
    }
}

// One W_up 32-wide r half (wf0 / wf1 = the lane's 16 contiguous r elements h_hlf * 16 + [0, 16) of the half, FP16) x both
// 16-token tiles: u += sc[row][rk / 64] * (W_up . d_f16). s_d column of K element e of the chunk = (rk + e) / 8.
__device__ __forceinline__ void up32_w7_half(v8f32& u0, v8f32& u1, v8f16 wf0, v8f16 wf1, const uint4 (&sd)[kBM32][32],
                                             const float (&dsc)[kBM32][4], uint32_t rk, uint32_t hf, uint32_t l_idx,
                                             uint32_t h_hlf, bool two) {
    const uint32_t swz = l_idx & 7u;
    const uint32_t cb  = (rk >> 3) + hf * 4u + h_hlf * 2u;
    const uint32_t ca  = cb ^ swz;
    const uint32_t cc  = (cb + 1u) ^ swz;
    v8f32          c   = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    c                  = wmma_f16(wf0, u4_to_v8f16(sd[l_idx][ca]), c);
    c                  = wmma_f16(wf1, u4_to_v8f16(sd[l_idx][cc]), c);
    const float sc0    = dsc[l_idx][rk >> 6];
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) u0[e] = fmaf(c[e], sc0, u0[e]);
    if (two) {  // wave-uniform
        v8f32 c1 = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        c1       = wmma_f16(wf0, u4_to_v8f16(sd[16u + l_idx][ca]), c1);
        c1       = wmma_f16(wf1, u4_to_v8f16(sd[16u + l_idx][cc]), c1);
        const float sc1 = dsc[16u + l_idx][rk >> 6];
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) u1[e] = fmaf(c1[e], sc1, u1[e]);
    }
}

template <bool kW8 = false>
__global__ __launch_bounds__(kThreads, 2) void k_hc_up_mix_wmma_f16_bm32_w7(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, const uint16_t* __restrict__ w_up,
    const float* __restrict__ r_inv, const float* __restrict__ d, uint16_t* __restrict__ x_out, uint32_t num_tokens,
    uint32_t lowrank) {
    __shared__ float s_rinv[kBM32][4];  //    512 B
    __shared__ uint4 s_d[kBM32][32];    // 16,384 B  ([tm][c8 ^ (tm & 7)], c8 = r / 8 over the whole lowrank <= 256)
    __shared__ float s_dsc[kBM32][4];   //    512 B  one scale per (token, 64-wide r chunk)
    static_assert(sizeof(s_rinv) + sizeof(s_d) + sizeof(s_dsc) == 17408u, "bm32 w7 up LDS footprint");
    const uint32_t t0 = blockIdx.y * kBM32;
    if (t0 >= num_tokens) return;  // block-uniform before the (only) barrier
    const uint32_t m_valid = (num_tokens - t0) < kBM32 ? (num_tokens - t0) : kBM32;
    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & 31u;
    const uint32_t wid     = tid >> 5;

    // r_inv -> LDS (tid < 128: 32 tokens x 4 streams)
    if (tid < kBM32 * 4u) {
        const uint32_t tm = tid >> 2;
        const uint32_t s  = tid & 3u;
        s_rinv[tm][s]     = tm < m_valid ? r_inv[uint64_t(t0 + tm) * 4u + s] : 0.0f;
    }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    // d [32, lowrank] -> chunk-scaled FP16, ONCE for all 4 streams. A wave covers ONE token row (32 lanes x 8 r = 256 r, 1 KiB of
    // F32 per wave-load); lane & 7 is the group8 lane, (lane >> 3) the 64-wide chunk.
#pragma unroll
    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t idx = q * kThreads + tid;
        const uint32_t tm  = idx >> 5;
        const uint32_t c8  = idx & 31u;
        const bool     act = (tm < m_valid) && (c8 * 8u < lowrank);
        float4         a   = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4         b   = a;
        if (act) {
            const float* dp = d + uint64_t(t0 + tm) * lowrank + c8 * 8u;
            a               = *reinterpret_cast<const float4*>(dp);
            b               = *reinterpret_cast<const float4*>(dp + 4u);
        }
        float mx = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
        mx       = fmaxf(mx, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
        mx       = group8_max(mx);
        float inv_s, sc;
        f16_chunk_scale(mx, inv_s, sc);
        s_d[tm][c8 ^ (tm & 7u)] = act ? f32x8_to_f16_u4(a, b, inv_s) : z4;
        if ((c8 & 7u) == 0u) s_dsc[tm][c8 >> 3] = (tm < m_valid) ? sc : 0.0f;
    }
    q4_lds_barrier();  // the ONLY block barrier of the kernel

    const uint32_t h_hlf  = lane >> 4;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t c_base = blockIdx.x * kFBC + wid * 16u;
    const v8f32    z8     = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const bool     ok0    = l_idx < m_valid;
    const bool     ok1    = (16u + l_idx) < m_valid;
    const bool     two    = 16u < m_valid;  // wave-uniform
    v8f32          out0   = z8;
    v8f32          out1   = z8;

#pragma unroll 1
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint32_t col = s * kFH;
        // h tiles / norm_w of this stream (consumed by fold_up8 only). W7 issues them before the rk loop (12 VGPRs live across
        // it); W8 issues them after it (see the header comment of the down kernel).
        auto ld_hv0 = [&]() -> uint4 {
            return ok0 ? *reinterpret_cast<const uint4*>(h + uint64_t(t0 + l_idx) * kFK + col + c_base + h_hlf * 8u) : z4;
        };
        auto ld_hv1 = [&]() -> uint4 {
            return ok1 ? *reinterpret_cast<const uint4*>(h + uint64_t(t0 + 16u + l_idx) * kFK + col + c_base +
                                                         h_hlf * 8u)
                       : z4;
        };
        auto ld_nw = [&]() -> uint4 { return *reinterpret_cast<const uint4*>(norm_w + col + c_base + h_hlf * 8u); };
        [[maybe_unused]] uint4 hv0 = z4, hv1 = z4, nw = z4;
        if constexpr (!kW8) {
            hv0 = ld_hv0();
            hv1 = ld_hv1();
            nw  = ld_nw();
        }
        const uint16_t* wrow = w_up + uint64_t(col + c_base + l_idx) * lowrank + h_hlf * 16u;
        v8f32           u0   = z8;
        v8f32           u1   = z8;
        // W_up of chunk rk = 0 (per-lane r guard: lowrank % 16 == 0, the half's upper 16 may lie past lowrank)
        uint4 wa0 = z4, wa1 = z4, wb0 = z4, wb1 = z4;
        if (h_hlf * 16u < lowrank) {
            wa0 = *reinterpret_cast<const uint4*>(wrow);
            wa1 = *reinterpret_cast<const uint4*>(wrow + 8u);
        }
        if (32u + h_hlf * 16u < lowrank) {
            wb0 = *reinterpret_cast<const uint4*>(wrow + 32u);
            wb1 = *reinterpret_cast<const uint4*>(wrow + 40u);
        }
#pragma unroll 1
        for (uint32_t rk = 0u; rk < lowrank; rk += kBKC) {
            const uint32_t rn = rk + kBKC;
            uint4 na0 = z4, na1 = z4, nb0 = z4, nb1 = z4;
            if (rn < lowrank) {  // prefetch the next chunk's W_up while this chunk's WMMAs run
                if (rn + h_hlf * 16u < lowrank) {
                    na0 = *reinterpret_cast<const uint4*>(wrow + rn);
                    na1 = *reinterpret_cast<const uint4*>(wrow + rn + 8u);
                }
                if (rn + 32u + h_hlf * 16u < lowrank) {
                    nb0 = *reinterpret_cast<const uint4*>(wrow + rn + 32u);
                    nb1 = *reinterpret_cast<const uint4*>(wrow + rn + 40u);
                }
            }
            up32_w7_half(u0, u1, u4_to_v8f16(bf_u4_to_f16_u4(wa0)), u4_to_v8f16(bf_u4_to_f16_u4(wa1)), s_d, s_dsc, rk,
                         0u, l_idx, h_hlf, two);
            if (rk + 32u < lowrank) {  // wave-uniform
                up32_w7_half(u0, u1, u4_to_v8f16(bf_u4_to_f16_u4(wb0)), u4_to_v8f16(bf_u4_to_f16_u4(wb1)), s_d,
                             s_dsc, rk, 1u, l_idx, h_hlf, two);
            }
            wa0 = na0;
            wa1 = na1;
            wb0 = nb0;
            wb1 = nb1;
        }
        if constexpr (kW8) {
            q4_compiler_fence();  // keep the h / norm_w loads below the loop (no hoisting into its live range)
            hv0 = ld_hv0();
            hv1 = ld_hv1();
            nw  = ld_nw();
        }
        fold_up8(out0, u0, hv0, nw, s_rinv[l_idx][s]);
        fold_up8(out1, u1, hv1, nw, s_rinv[16u + l_idx][s]);
    }
    if (ok0) {
        *reinterpret_cast<uint4*>(x_out + uint64_t(t0 + l_idx) * kFH + c_base + h_hlf * 8u) =
            make_uint4(bf_pack2(out0[0] * 0.25f, out0[1] * 0.25f), bf_pack2(out0[2] * 0.25f, out0[3] * 0.25f),
                       bf_pack2(out0[4] * 0.25f, out0[5] * 0.25f), bf_pack2(out0[6] * 0.25f, out0[7] * 0.25f));
    }
    if (ok1) {
        *reinterpret_cast<uint4*>(x_out + uint64_t(t0 + 16u + l_idx) * kFH + c_base + h_hlf * 8u) =
            make_uint4(bf_pack2(out1[0] * 0.25f, out1[1] * 0.25f), bf_pack2(out1[2] * 0.25f, out1[3] * 0.25f),
                       bf_pack2(out1[4] * 0.25f, out1[5] * 0.25f), bf_pack2(out1[6] * 0.25f, out1[7] * 0.25f));
    }
}

// ---------------------------------------------------------------------------------------------------------
// [P16-W10] MAGNETO_Q4_HC_PREFILL_W10 (default 1; "0" = the W8 / Wave 7 bm32 pair above). BM = 64 tokens per block: at T = 4096 the
// grid is 64 blocks (one per CU) instead of 128, so every w_down / w_up / norm_w / w_inj byte is fetched from L2 / HBM half as
// often (the two bm32 kernels were 15% of the 4K prefill kernel time). Output is 0-bit-diff vs the bm32 pair: the same
// chunk-scaled FP16 recipe, the same per-(token, row) WMMA / fmaf / dot8 order, the same epilogues (only the token -> block
// mapping changes). __launch_bounds__(kThreads) WITHOUT a minBlocks hint: 64 accumulators do not fit the 128-VGPR budget of
// (kThreads, 2) and would spill; every accumulator is a named v8f32 (no register arrays: PRIV = VSP = SSP = 0).
//   k_hc_norm_down_wmma_f16_bm64_w10: thread tid stages the rows tmA = tid >> 3 and tmB = 32 + tmA (same 8-lane group8 groups as
//     bm32), W_down goes straight into registers, double-buffered LDS, ONE block barrier per 64-wide chunk. LDS 17,920 B.
//   k_hc_up_mix_wmma_f16_bm64_w10: d [64, lowrank] is chunk-scaled FP16 staged in two 128-column halves (2 barriers + the first
//     stage's; d read and quantized once, NOT once per stream); the four streams' u accumulators (16 named v8f32) stay live
//     across the first half, then each stream finishes its second half and folds into out0..3 immediately. LDS 17,920 B.
// ---------------------------------------------------------------------------------------------------------
// [P16-W14] Fused hc_write + norm + down helper (verbatim k_hc_write_vec8 + Pass 1 r_inv arithmetic).
// ---------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float hc_acc_ss8(uint4 hv, float ss) {
    const float x0 = bf_lo(hv.x), x1 = bf_hi(hv.x), x2 = bf_lo(hv.y), x3 = bf_hi(hv.y);
    const float x4 = bf_lo(hv.z), x5 = bf_hi(hv.z), x6 = bf_lo(hv.w), x7 = bf_hi(hv.w);
    ss = fmaf(x0, x0, ss); ss = fmaf(x1, x1, ss); ss = fmaf(x2, x2, ss); ss = fmaf(x3, x3, ss);
    ss = fmaf(x4, x4, ss); ss = fmaf(x5, x5, ss); ss = fmaf(x6, x6, ss); ss = fmaf(x7, x7, ss);
    return ss;
}

template <uint32_t kWriteMode>
__device__ __forceinline__ void hc_write_norm_token_row(
    uint16_t* __restrict__ hb, const void* __restrict__ y, const float* prev_inj, float* __restrict__ r_inv,
    float (&s_rinv_row)[4], uint32_t t0, uint32_t tm, uint32_t m_valid, uint32_t lane, float eps) {
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    if (tm < m_valid) {  // wave-uniform
        const float4    inj4 = *reinterpret_cast<const float4*>(prev_inj + uint64_t(t0 + tm) * 4u);
        uint16_t* const htok = hb + uint64_t(tm) * kFK + lane * 8u;
        float           ss0 = 0.0f, ss1 = 0.0f, ss2 = 0.0f, ss3 = 0.0f;
#pragma unroll 1
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t col = i * 256u;
            float4         y0, y1;
            if constexpr (kWriteMode == 1u) {
                const uint4 yu = *reinterpret_cast<const uint4*>(
                    static_cast<const uint16_t*>(y) + uint64_t(t0 + tm) * kFH + lane * 8u + col);
                y0 = make_float4(bf_lo(yu.x), bf_hi(yu.x), bf_lo(yu.y), bf_hi(yu.y));
                y1 = make_float4(bf_lo(yu.z), bf_hi(yu.z), bf_lo(yu.w), bf_hi(yu.w));
            } else {
                const float* yp = static_cast<const float*>(y) + uint64_t(t0 + tm) * kFH + lane * 8u + col;
                y0              = *reinterpret_cast<const float4*>(yp);
                y1              = *reinterpret_cast<const float4*>(yp + 4u);
            }
            uint4* const hp0    = reinterpret_cast<uint4*>(htok + col);
            uint4* const hp1    = reinterpret_cast<uint4*>(htok + kFH + col);
            uint4* const hp2    = reinterpret_cast<uint4*>(htok + 2ull * kFH + col);
            uint4* const hp3    = reinterpret_cast<uint4*>(htok + 3ull * kFH + col);
            const uint4  h0_old = *hp0;
            const uint4  h1_old = *hp1;
            const uint4  h2_old = *hp2;
            const uint4  h3_old = *hp3;
            const uint4  h0     = hc_write8(h0_old, inj4.x, y0, y1);
            *hp0                = h0;
            ss0                 = hc_acc_ss8(h0, ss0);
            const uint4  h1     = hc_write8(h1_old, inj4.y, y0, y1);
            *hp1                = h1;
            ss1                 = hc_acc_ss8(h1, ss1);
            const uint4  h2     = hc_write8(h2_old, inj4.z, y0, y1);
            *hp2                = h2;
            ss2                 = hc_acc_ss8(h2, ss2);
            const uint4  h3     = hc_write8(h3_old, inj4.w, y0, y1);
            *hp3                = h3;
            ss3                 = hc_acc_ss8(h3, ss3);
        }
        ss0 = wave32_sum(ss0);
        ss1 = wave32_sum(ss1);
        ss2 = wave32_sum(ss2);
        ss3 = wave32_sum(ss3);
        r0  = rsqrtf(ss0 * (1.0f / float(kFH)) + eps);
        r1  = rsqrtf(ss1 * (1.0f / float(kFH)) + eps);
        r2  = rsqrtf(ss2 * (1.0f / float(kFH)) + eps);
        r3  = rsqrtf(ss3 * (1.0f / float(kFH)) + eps);
        if (lane == 0u) {
            float* const rp = r_inv + uint64_t(t0 + tm) * 4u;
            rp[0]           = r0;
            rp[1]           = r1;
            rp[2]           = r2;
            rp[3]           = r3;
        }
    }
    if (lane == 0u) {
        s_rinv_row[0] = r0;
        s_rinv_row[1] = r1;
        s_rinv_row[2] = r2;
        s_rinv_row[3] = r3;
    }
}

// One W_down row tile x one 32-wide K half x the (up to) four 16-token tiles of the staged chunk. Only ONE transient WMMA
// accumulator `c` is live at a time. two1 / two2 / two3 (wave-uniform): token tile 1 / 2 / 3 holds a valid row.
__device__ __forceinline__ void down64_w10_half(v8f32& a0, v8f32& a1, v8f32& a2, v8f32& a3, v8f16 wf0, v8f16 wf1,
                                                const uint4 (&sf)[kBM64][8], const float (&hsc)[kBM64], uint32_t hf,
                                                uint32_t l_idx, uint32_t h_hlf, bool two1, bool two2, bool two3) {
    const uint32_t swz = l_idx & 7u;
    const uint32_t cb  = hf * 4u + h_hlf * 2u;
    const uint32_t ca  = cb ^ swz;
    const uint32_t cc  = (cb + 1u) ^ swz;
    auto           tile = [&](v8f32& a, uint32_t row) __attribute__((always_inline)) {
        v8f32 c = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        c       = wmma_f16(wf0, u4_to_v8f16(sf[row][ca]), c);
        c       = wmma_f16(wf1, u4_to_v8f16(sf[row][cc]), c);
        const float sc = hsc[row];
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) a[e] = fmaf(c[e], sc, a[e]);
    };
    tile(a0, l_idx);
    if (two1) tile(a1, 16u + l_idx);
    if (two2) tile(a2, 32u + l_idx);
    if (two3) tile(a3, 48u + l_idx);
}

template <bool kWithInj, uint32_t kWriteMode = 0u>
__global__ __launch_bounds__(kThreads) void k_hc_norm_down_wmma_f16_bm64_w10(
    uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, const uint16_t* __restrict__ w_down,
    const uint16_t* __restrict__ w_inj, float* __restrict__ r_inv, float* __restrict__ d, float* inj,
    uint32_t num_tokens, uint32_t lowrank, float eps, [[maybe_unused]] const void* __restrict__ y = nullptr,
    [[maybe_unused]] const float* prev_inj = nullptr) {
    __shared__ float s_rinv[kBM64][4];    //  1,024 B
    __shared__ uint4 s_f16[2][kBM64][8];  // 16,384 B  (double-buffered 64-wide chunk, [tm][c ^ (tm & 7)])
    __shared__ float s_hsc[2][kBM64];     //    512 B
    static_assert(sizeof(s_rinv) + sizeof(s_f16) + sizeof(s_hsc) == 17920u, "bm64 w10 down LDS footprint");
    static_assert(kThreads * 2u == kBM64 * 8u, "two staging rows (tmA, tmB) per thread");
    const uint32_t t0 = blockIdx.x * kBM64;
    if (t0 >= num_tokens) return;  // block-uniform before any barrier (also the stall-padding blocks)
    const uint32_t m_valid = (num_tokens - t0) < kBM64 ? (num_tokens - t0) : kBM64;
    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & 31u;
    const uint32_t wid     = tid >> 5;
    uint16_t*      hb      = h + uint64_t(t0) * kFK;

    // ---- pass 1: r_inv[t, s] (64 tokens x 4 streams = 256 rows, 32 per wave), the bm32_w7 arithmetic verbatim ----
    if constexpr (kWriteMode == 0u) {
#pragma unroll 2
        for (uint32_t q = 0u; q < 32u; ++q) {
            const uint32_t g   = wid * 32u + q;
            const uint32_t tmr = g >> 2;
            const uint32_t sr  = g & 3u;
            float          r   = 0.0f;
            if (tmr < m_valid) {  // wave-uniform
                const uint16_t* row = hb + uint64_t(tmr) * kFK + sr * kFH + lane * 8u;
                float           ss  = 0.0f;
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint4 v  = *reinterpret_cast<const uint4*>(row + i * 256u);
                    const float x0 = bf_lo(v.x), x1 = bf_hi(v.x), x2 = bf_lo(v.y), x3 = bf_hi(v.y);
                    const float x4 = bf_lo(v.z), x5 = bf_hi(v.z), x6 = bf_lo(v.w), x7 = bf_hi(v.w);
                    ss = fmaf(x0, x0, ss); ss = fmaf(x1, x1, ss); ss = fmaf(x2, x2, ss); ss = fmaf(x3, x3, ss);
                    ss = fmaf(x4, x4, ss); ss = fmaf(x5, x5, ss); ss = fmaf(x6, x6, ss); ss = fmaf(x7, x7, ss);
                }
                ss = wave32_sum(ss);
                r  = rsqrtf(ss * (1.0f / float(kFH)) + eps);
                if (lane == 0u) r_inv[uint64_t(t0 + tmr) * 4u + sr] = r;
            }
            if (lane == 0u) s_rinv[tmr][sr] = r;
        }
    } else {
        // Wave `wid` writes the exact 8 tokens (tmA = wid*4+0..3, tmB = 32+wid*4+0..3) it reads in Pass 2.
#pragma unroll 1
        for (uint32_t qt = 0u; qt < 8u; ++qt) {
            const uint32_t tm = ((qt & 4u) << 3) | (wid * 4u + (qt & 3u));
            hc_write_norm_token_row<kWriteMode>(hb, y, prev_inj, r_inv, s_rinv[tm], t0, tm, m_valid, lane, eps);
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    }
    q4_lds_barrier();
    if constexpr (kWriteMode != 0u) q4_compiler_fence();

    // ---- pass 2 ----
    const uint32_t  tmA   = tid >> 3;       // 0..31
    const uint32_t  tmB   = 32u + tmA;      // 32..63
    const uint32_t  c8    = tid & 7u;
    const bool      okA   = tmA < m_valid;
    const bool      okB   = tmB < m_valid;
    const uint32_t  h_hlf = lane >> 4;
    const uint32_t  l_idx = lane & 15u;
    const uint32_t  r_t0  = wid * 16u;
    const uint32_t  r_t1  = r_t0 + kWaves * 16u;
    const bool      has0  = r_t0 < lowrank;
    const bool      has1  = r_t1 < lowrank;
    const bool      two1  = 16u < m_valid;  // wave-uniform: token tile 1 / 2 / 3 holds a valid row
    const bool      two2  = 32u < m_valid;
    const bool      two3  = 48u < m_valid;
    const uint16_t* hrowA = hb + uint64_t(okA ? tmA : 0u) * kFK + c8 * 8u;
    const uint16_t* hrowB = hb + uint64_t(okB ? tmB : 0u) * kFK + c8 * 8u;
    const uint16_t* nwp   = norm_w + c8 * 8u;
    const uint16_t* wd0   = w_down + uint64_t(has0 ? (r_t0 + l_idx) : 0u) * kFK + h_hlf * 16u;
    const uint16_t* wd1   = w_down + uint64_t(has1 ? (r_t1 + l_idx) : 0u) * kFK + h_hlf * 16u;
    const uint4     z4    = make_uint4(0u, 0u, 0u, 0u);
    const v8f32     z8    = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32           acc0_0 = z8, acc0_1 = z8, acc0_2 = z8, acc0_3 = z8;
    v8f32           acc1_0 = z8, acc1_1 = z8, acc1_2 = z8, acc1_3 = z8;
    [[maybe_unused]] float4 iaE_A = make_float4(0.0f, 0.0f, 0.0f, 0.0f), iaO_A = iaE_A;
    [[maybe_unused]] float4 iaE_B = iaE_A, iaO_B = iaE_A;

    // hn chunk (token tm, 8 K elements of the lane) -> chunk-scaled FP16 into buffer `buf` (every lane executes group8_max).
    auto stage_hn = [&](uint32_t buf, uint32_t tm, bool ok, uint4 hv, uint4 nw, float r, float4& x0,
                        float4& x1) __attribute__((always_inline)) {
        const float o0 = ok ? (bf_lo(hv.x) * r) * (1.0f + bf_lo(nw.x)) : 0.0f;
        const float o1 = ok ? (bf_hi(hv.x) * r) * (1.0f + bf_hi(nw.x)) : 0.0f;
        const float o2 = ok ? (bf_lo(hv.y) * r) * (1.0f + bf_lo(nw.y)) : 0.0f;
        const float o3 = ok ? (bf_hi(hv.y) * r) * (1.0f + bf_hi(nw.y)) : 0.0f;
        const float o4 = ok ? (bf_lo(hv.z) * r) * (1.0f + bf_lo(nw.z)) : 0.0f;
        const float o5 = ok ? (bf_hi(hv.z) * r) * (1.0f + bf_hi(nw.z)) : 0.0f;
        const float o6 = ok ? (bf_lo(hv.w) * r) * (1.0f + bf_lo(nw.w)) : 0.0f;
        const float o7 = ok ? (bf_hi(hv.w) * r) * (1.0f + bf_hi(nw.w)) : 0.0f;
        x0 = make_float4(o0, o1, o2, o3);
        x1 = make_float4(o4, o5, o6, o7);
        float mx = fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3)));
        mx       = fmaxf(mx, fmaxf(fmaxf(fabsf(o4), fabsf(o5)), fmaxf(fabsf(o6), fabsf(o7))));
        mx       = group8_max(mx);
        float inv_s, sc;
        f16_chunk_scale(mx, inv_s, sc);
        s_f16[buf][tm][c8 ^ (tm & 7u)] = ok ? f32x8_to_f16_u4(x0, x1, inv_s) : z4;
        if (c8 == 0u) s_hsc[buf][tm] = ok ? sc : 0.0f;
    };
    auto ld_hA =[&](uint32_t kb) -> uint4 { return okA ? *reinterpret_cast<const uint4*>(hrowA + kb) : z4; };
    auto ld_hB = [&](uint32_t kb) -> uint4 { return okB ? *reinterpret_cast<const uint4*>(hrowB + kb) : z4; };
    auto ld_n  = [&](uint32_t kb) -> uint4 { return *reinterpret_cast<const uint4*>(nwp + kb); };

    // chunk 0 -> buffer 0 (even parity: iaE)
    {
        const uint4 hvA = ld_hA(0u);
        const uint4 hvB = ld_hB(0u);
        const uint4 nw  = ld_n(0u);
        [[maybe_unused]] uint4 wi0 = z4, wi1 = z4, wi2 = z4, wi3 = z4;
        if constexpr (kWithInj) {
            const uint16_t* wip = w_inj + c8 * 8u;
            wi0 = *reinterpret_cast<const uint4*>(wip);
            wi1 = *reinterpret_cast<const uint4*>(wip + uint64_t(kFK));
            wi2 = *reinterpret_cast<const uint4*>(wip + 2ull * kFK);
            wi3 = *reinterpret_cast<const uint4*>(wip + 3ull * kFK);
        }
        float4 x0, x1;
        stage_hn(0u, tmA, okA, hvA, nw, s_rinv[tmA][0], x0, x1);
        if constexpr (kWithInj) {
            iaE_A.x = dot8(wi0, x0, x1, iaE_A.x);
            iaE_A.y = dot8(wi1, x0, x1, iaE_A.y);
            iaE_A.z = dot8(wi2, x0, x1, iaE_A.z);
            iaE_A.w = dot8(wi3, x0, x1, iaE_A.w);
        }
        stage_hn(0u, tmB, okB, hvB, nw, s_rinv[tmB][0], x0, x1);
        if constexpr (kWithInj) {
            iaE_B.x = dot8(wi0, x0, x1, iaE_B.x);
            iaE_B.y = dot8(wi1, x0, x1, iaE_B.y);
            iaE_B.z = dot8(wi2, x0, x1, iaE_B.z);
            iaE_B.w = dot8(wi3, x0, x1, iaE_B.w);
        }
    }
    q4_lds_barrier();

#pragma unroll 1
    for (uint32_t k0 = 0u; k0 < kFK; k0 += 2u * kBKC) {
#pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) {
            const uint32_t kb       = k0 + p * kBKC;  // chunk in buffer p
            const uint32_t kn       = kb + kBKC;
            const bool     has_next = kn < kFK;       // block-uniform
            // next chunk's activations first (their latency hides under this chunk's WMMA); w_inj is issued after the WMMAs (W8)
            uint4 hvNA = z4, hvNB = z4, nwN = z4;
            if (has_next) {
                hvNA = ld_hA(kn);
                hvNB = ld_hB(kn);
                nwN  = ld_n(kn);
            }
            // this chunk's W_down: both row tiles x both 32-wide halves, straight into registers
            uint4 w00a = z4, w00b = z4, w01a = z4, w01b = z4;
            uint4 w10a = z4, w10b = z4, w11a = z4, w11b = z4;
            if (has0) {
                w00a = *reinterpret_cast<const uint4*>(wd0 + kb);
                w00b = *reinterpret_cast<const uint4*>(wd0 + kb + 8u);
                w01a = *reinterpret_cast<const uint4*>(wd0 + kb + 32u);
                w01b = *reinterpret_cast<const uint4*>(wd0 + kb + 40u);
            }
            if (has1) {
                w10a = *reinterpret_cast<const uint4*>(wd1 + kb);
                w10b = *reinterpret_cast<const uint4*>(wd1 + kb + 8u);
                w11a = *reinterpret_cast<const uint4*>(wd1 + kb + 32u);
                w11b = *reinterpret_cast<const uint4*>(wd1 + kb + 40u);
            }
            if (has0) {
                down64_w10_half(acc0_0, acc0_1, acc0_2, acc0_3, u4_to_v8f16(bf_u4_to_f16_u4(w00a)),
                                u4_to_v8f16(bf_u4_to_f16_u4(w00b)), s_f16[p], s_hsc[p], 0u, l_idx, h_hlf, two1, two2, two3);
            }
            if (has1) {
                down64_w10_half(acc1_0, acc1_1, acc1_2, acc1_3, u4_to_v8f16(bf_u4_to_f16_u4(w10a)),
                                u4_to_v8f16(bf_u4_to_f16_u4(w10b)), s_f16[p], s_hsc[p], 0u, l_idx, h_hlf, two1, two2, two3);
            }
            if (has0) {
                down64_w10_half(acc0_0, acc0_1, acc0_2, acc0_3, u4_to_v8f16(bf_u4_to_f16_u4(w01a)),
                                u4_to_v8f16(bf_u4_to_f16_u4(w01b)), s_f16[p], s_hsc[p], 1u, l_idx, h_hlf, two1, two2, two3);
            }
            if (has1) {
                down64_w10_half(acc1_0, acc1_1, acc1_2, acc1_3, u4_to_v8f16(bf_u4_to_f16_u4(w11a)),
                                u4_to_v8f16(bf_u4_to_f16_u4(w11b)), s_f16[p], s_hsc[p], 1u, l_idx, h_hlf, two1, two2, two3);
            }
            if (has_next) {  // block-uniform: stage the next chunk into the other buffer, ONE barrier
                [[maybe_unused]] uint4 wiN0 = z4, wiN1 = z4, wiN2 = z4, wiN3 = z4;
                if constexpr (kWithInj) {
                    q4_compiler_fence();  // the W_down registers / WMMAs above are done: w_inj reuses their VGPRs
                    const uint16_t* wip = w_inj + kn + c8 * 8u;
                    wiN0 = *reinterpret_cast<const uint4*>(wip);
                    wiN1 = *reinterpret_cast<const uint4*>(wip + uint64_t(kFK));
                    wiN2 = *reinterpret_cast<const uint4*>(wip + 2ull * kFK);
                    wiN3 = *reinterpret_cast<const uint4*>(wip + 3ull * kFK);
                }
                float4 x0, x1;
                stage_hn(p ^ 1u, tmA, okA, hvNA, nwN, s_rinv[tmA][kn >> 11], x0, x1);
                if constexpr (kWithInj) {
                    if (p == 0u) {  // chunk kn is odd -> iaO
                        iaO_A.x = dot8(wiN0, x0, x1, iaO_A.x);
                        iaO_A.y = dot8(wiN1, x0, x1, iaO_A.y);
                        iaO_A.z = dot8(wiN2, x0, x1, iaO_A.z);
                        iaO_A.w = dot8(wiN3, x0, x1, iaO_A.w);
                    } else {
                        iaE_A.x = dot8(wiN0, x0, x1, iaE_A.x);
                        iaE_A.y = dot8(wiN1, x0, x1, iaE_A.y);
                        iaE_A.z = dot8(wiN2, x0, x1, iaE_A.z);
                        iaE_A.w = dot8(wiN3, x0, x1, iaE_A.w);
                    }
                }
                stage_hn(p ^ 1u, tmB, okB, hvNB, nwN, s_rinv[tmB][kn >> 11], x0, x1);
                if constexpr (kWithInj) {
                    if (p == 0u) {
                        iaO_B.x = dot8(wiN0, x0, x1, iaO_B.x);
                        iaO_B.y = dot8(wiN1, x0, x1, iaO_B.y);
                        iaO_B.z = dot8(wiN2, x0, x1, iaO_B.z);
                        iaO_B.w = dot8(wiN3, x0, x1, iaO_B.w);
                    } else {
                        iaE_B.x = dot8(wiN0, x0, x1, iaE_B.x);
                        iaE_B.y = dot8(wiN1, x0, x1, iaE_B.y);
                        iaE_B.z = dot8(wiN2, x0, x1, iaE_B.z);
                        iaE_B.w = dot8(wiN3, x0, x1, iaE_B.w);
                    }
                }
                q4_lds_barrier();
            }
        }
    }

    if constexpr (kWithInj) {
        // group8_sum on every lane (never inside a divergent branch)
        const float a0A = group8_sum(iaE_A.x) + group8_sum(iaO_A.x);
        const float a1A = group8_sum(iaE_A.y) + group8_sum(iaO_A.y);
        const float a2A = group8_sum(iaE_A.z) + group8_sum(iaO_A.z);
        const float a3A = group8_sum(iaE_A.w) + group8_sum(iaO_A.w);
        const float a0B = group8_sum(iaE_B.x) + group8_sum(iaO_B.x);
        const float a1B = group8_sum(iaE_B.y) + group8_sum(iaO_B.y);
        const float a2B = group8_sum(iaE_B.z) + group8_sum(iaO_B.z);
        const float a3B = group8_sum(iaE_B.w) + group8_sum(iaO_B.w);
        if (c8 == 0u && okA) {
            float* ip = inj + uint64_t(t0 + tmA) * 4u;
            ip[0]     = 2.0f * sigmoid_f32(a0A * 0.25f);
            ip[1]     = 2.0f * sigmoid_f32(a1A * 0.25f);
            ip[2]     = 2.0f * sigmoid_f32(a2A * 0.25f);
            ip[3]     = 2.0f * sigmoid_f32(a3A * 0.25f);
        }
        if (c8 == 0u && okB) {
            float* ip = inj + uint64_t(t0 + tmB) * 4u;
            ip[0]     = 2.0f * sigmoid_f32(a0B * 0.25f);
            ip[1]     = 2.0f * sigmoid_f32(a1B * 0.25f);
            ip[2]     = 2.0f * sigmoid_f32(a2B * 0.25f);
            ip[3]     = 2.0f * sigmoid_f32(a3B * 0.25f);
        }
    }
    auto store_tile = [&](uint32_t row, const v8f32& a0, const v8f32& a1) __attribute__((always_inline)) {
        if (row + l_idx < m_valid) {
            float* drow = d + uint64_t(t0 + row + l_idx) * lowrank + h_hlf * 8u;
            if (has0) store_silu8(drow + r_t0, a0);
            if (has1) store_silu8(drow + r_t1, a1);
        }
    };
    store_tile(0u, acc0_0, acc1_0);
    store_tile(16u, acc0_1, acc1_1);
    store_tile(32u, acc0_2, acc1_2);
    store_tile(48u, acc0_3, acc1_3);
}

// ---------------------------------------------------------------------------------------------------------
// [P16-W12] MAGNETO_Q4_HC_DOWN_W12 (default 1; "0" = k_hc_norm_down_wmma_f16_bm64_w10 above, exactly). Replaces the W10 down
// kernel inside the W10 branch (the W10 up + mix kernel is unchanged). The bm64 down kernel runs ONE block per CU (64 named
// accumulators, no minBlocks hint) with 128 block barriers in pass 2 (one per 64-wide K chunk). W12:
//   * BM = 32 under __launch_bounds__(kThreads, 2): 32 accumulator VGPRs (acc0_0 / acc0_1 / acc1_0 / acc1_1); at T = 4096 the grid
//     is 128 blocks = 2 per CU, so the second block hides the first one's barrier / L2 stalls.
//   * K chunk = 128 = two 64-wide sub-chunks staged per barrier: 64 pass-2 barriers instead of 128. Thread tid owns token
//     tm = tid >> 3 and stages, per chunk, sub 0 (K kb + c8 * 8) and sub 1 (K kb + 64 + c8 * 8), each with its own group8_max
//     over the same 8 lanes (c8 = 0..7) and its own scale s_hsc[buf][sub][tm]. Every 64-wide chunk therefore gets the identical
//     FP16 quantization / scale as bm32_w7 / bm64_w10, the WMMAs consume it through the unchanged down32_w7_half (sub 0 fully
//     before sub 1, hf 0 before hf 1: every accumulator's fmaf chain sees the 64-wide chunks in ascending order), and the w_inj
//     dot8 parity is static (sub 0 = even 64-chunk -> iaE, sub 1 = odd -> iaO, same per-accumulator order). Output (r_inv, d, inj)
//     is 0-bit-diff vs bm64_w10 and bm32_w7.
//   * VGPR control: W_down is streamed one sub-chunk at a time (8 uint4 = 32 VGPRs live, never 16 uint4), separated by a
//     compiler-only fence; w_inj is issued after the WMMAs (W8 style) one sub-chunk at a time (4 uint4). No register arrays
//     (PRIV = VSP = SSP = 0). q4_lds_barrier() only, no global_inv.
//   LDS: s_rinv 512 + s_f16 16,384 + s_hsc 512 = 17,408 B (2 blocks / CU = 34,816 B).
// ---------------------------------------------------------------------------------------------------------
template <bool kWithInj>
__global__ __launch_bounds__(kThreads, 2) void k_hc_norm_down_wmma_f16_bm32_w12(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, const uint16_t* __restrict__ w_down,
    const uint16_t* __restrict__ w_inj, float* __restrict__ r_inv, float* __restrict__ d, float* __restrict__ inj,
    uint32_t num_tokens, uint32_t lowrank, float eps) {
    constexpr uint32_t kBK2 = 2u * kBKC;       // 128-wide K chunk per barrier
    __shared__ float s_rinv[kBM32][4];         //    512 B
    __shared__ uint4 s_f16[2][2][kBM32][8];    // 16,384 B  ([buf][sub][tm][c ^ (tm & 7)], double-buffered 128-wide chunk)
    __shared__ float s_hsc[2][2][kBM32];       //    512 B  ([buf][sub][tm])
    static_assert(sizeof(s_rinv) + sizeof(s_f16) + sizeof(s_hsc) == 17408u, "bm32 w12 down LDS footprint");
    static_assert(kThreads == kBM32 * 8u, "one staging thread per (token, uint4 column) of each sub-chunk");
    static_assert(kFH % kBK2 == 0u && kFK % (2u * kBK2) == 0u, "a 128-wide chunk never straddles two streams");
    const uint32_t t0 = blockIdx.x * kBM32;
    if (t0 >= num_tokens) return;  // block-uniform before any barrier (also the stall-padding blocks)
    const uint32_t  m_valid = (num_tokens - t0) < kBM32 ? (num_tokens - t0) : kBM32;
    const uint32_t  tid     = threadIdx.x;
    const uint32_t  lane    = tid & 31u;
    const uint32_t  wid     = tid >> 5;
    const uint16_t* hb      = h + uint64_t(t0) * kFK;

    // ---- pass 1: r_inv[t, s] (32 tokens x 4 streams = 128 rows, 16 per wave), the bm32_w7 arithmetic verbatim ----
#pragma unroll 2
    for (uint32_t q = 0u; q < 16u; ++q) {
        const uint32_t g  = wid * 16u + q;
        const uint32_t tm = g >> 2;
        const uint32_t s  = g & 3u;
        float          r  = 0.0f;
        if (tm < m_valid) {  // wave-uniform
            const uint16_t* row = hb + uint64_t(tm) * kFK + s * kFH + lane * 8u;
            float           ss  = 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint4 v  = *reinterpret_cast<const uint4*>(row + i * 256u);
                const float x0 = bf_lo(v.x), x1 = bf_hi(v.x), x2 = bf_lo(v.y), x3 = bf_hi(v.y);
                const float x4 = bf_lo(v.z), x5 = bf_hi(v.z), x6 = bf_lo(v.w), x7 = bf_hi(v.w);
                ss = fmaf(x0, x0, ss); ss = fmaf(x1, x1, ss); ss = fmaf(x2, x2, ss); ss = fmaf(x3, x3, ss);
                ss = fmaf(x4, x4, ss); ss = fmaf(x5, x5, ss); ss = fmaf(x6, x6, ss); ss = fmaf(x7, x7, ss);
            }
            ss = wave32_sum(ss);
            r  = rsqrtf(ss * (1.0f / float(kFH)) + eps);
            if (lane == 0u) r_inv[uint64_t(t0 + tm) * 4u + s] = r;
        }
        if (lane == 0u) s_rinv[tm][s] = r;
    }
    q4_lds_barrier();

    // ---- pass 2 ----
    const uint32_t tm    = tid >> 3;  // 0..31
    const uint32_t c8    = tid & 7u;
    const bool     ok    = tm < m_valid;
    const uint32_t h_hlf = lane >> 4;
    const uint32_t l_idx = lane & 15u;
    const uint32_t r_t0  = wid * 16u;
    const uint32_t r_t1  = r_t0 + kWaves * 16u;
    const bool     has0  = r_t0 < lowrank;
    const bool     has1  = r_t1 < lowrank;
    const bool     two   = 16u < m_valid;  // wave-uniform: token tile 1 holds a valid row
    const uint16_t* hrow = hb + uint64_t(ok ? tm : 0u) * kFK + c8 * 8u;
    const uint16_t* nwp  = norm_w + c8 * 8u;
    const uint16_t* wd0  = w_down + uint64_t(has0 ? (r_t0 + l_idx) : 0u) * kFK + h_hlf * 16u;
    const uint16_t* wd1  = w_down + uint64_t(has1 ? (r_t1 + l_idx) : 0u) * kFK + h_hlf * 16u;
    const uint4     z4   = make_uint4(0u, 0u, 0u, 0u);
    const v8f32     z8   = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32           acc0_0 = z8, acc0_1 = z8;
    v8f32           acc1_0 = z8, acc1_1 = z8;
    [[maybe_unused]] float4 iaE = make_float4(0.0f, 0.0f, 0.0f, 0.0f), iaO = iaE;

    // hn sub-chunk (token tm, 8 K elements of the lane) -> chunk-scaled FP16 into s_f16[buf][sub] (every lane executes
    // group8_max; the 8 lanes of a group are the same c8 = 0..7 of token tm as in bm32_w7, independently per sub-chunk).
    auto stage_hn = [&](uint32_t buf, uint32_t sub, uint4 hv, uint4 nw, float r, float4& x0,
                        float4& x1) __attribute__((always_inline)) {
        const float o0 = ok ? (bf_lo(hv.x) * r) * (1.0f + bf_lo(nw.x)) : 0.0f;
        const float o1 = ok ? (bf_hi(hv.x) * r) * (1.0f + bf_hi(nw.x)) : 0.0f;
        const float o2 = ok ? (bf_lo(hv.y) * r) * (1.0f + bf_lo(nw.y)) : 0.0f;
        const float o3 = ok ? (bf_hi(hv.y) * r) * (1.0f + bf_hi(nw.y)) : 0.0f;
        const float o4 = ok ? (bf_lo(hv.z) * r) * (1.0f + bf_lo(nw.z)) : 0.0f;
        const float o5 = ok ? (bf_hi(hv.z) * r) * (1.0f + bf_hi(nw.z)) : 0.0f;
        const float o6 = ok ? (bf_lo(hv.w) * r) * (1.0f + bf_lo(nw.w)) : 0.0f;
        const float o7 = ok ? (bf_hi(hv.w) * r) * (1.0f + bf_hi(nw.w)) : 0.0f;
        x0 = make_float4(o0, o1, o2, o3);
        x1 = make_float4(o4, o5, o6, o7);
        float mx = fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3)));
        mx       = fmaxf(mx, fmaxf(fmaxf(fabsf(o4), fabsf(o5)), fmaxf(fabsf(o6), fabsf(o7))));
        mx       = group8_max(mx);
        float inv_s, sc;
        f16_chunk_scale(mx, inv_s, sc);
        s_f16[buf][sub][tm][c8 ^ (tm & 7u)] = ok ? f32x8_to_f16_u4(x0, x1, inv_s) : z4;
        if (c8 == 0u) s_hsc[buf][sub][tm] = ok ? sc : 0.0f;
    };
    auto ld_h = [&](uint32_t kb) -> uint4 { return ok ? *reinterpret_cast<const uint4*>(hrow + kb) : z4; };
    auto ld_n = [&](uint32_t kb) -> uint4 { return *reinterpret_cast<const uint4*>(nwp + kb); };
    // w_inj (4 rows) at K kb + c8 * 8 folded into ia with the staged FP32 hn of that sub-chunk (dot8 order of bm32_w7).
    [[maybe_unused]] auto inj_dot = [&](uint32_t kb, float4& ia, const float4& x0, const float4& x1)
                                        __attribute__((always_inline)) {
        const uint16_t* wip = w_inj + kb + c8 * 8u;
        const uint4     wi0 = *reinterpret_cast<const uint4*>(wip);
        const uint4     wi1 = *reinterpret_cast<const uint4*>(wip + uint64_t(kFK));
        const uint4     wi2 = *reinterpret_cast<const uint4*>(wip + 2ull * kFK);
        const uint4     wi3 = *reinterpret_cast<const uint4*>(wip + 3ull * kFK);
        ia.x = dot8(wi0, x0, x1, ia.x);
        ia.y = dot8(wi1, x0, x1, ia.y);
        ia.z = dot8(wi2, x0, x1, ia.z);
        ia.w = dot8(wi3, x0, x1, ia.w);
    };

    // chunk 0 (K 0..127) -> buffer 0: sub 0 = 64-chunk 0 (even: iaE), sub 1 = 64-chunk 1 (odd: iaO)
    {
        const uint4 hv0 = ld_h(0u);
        const uint4 hv1 = ld_h(kBKC);
        const uint4 nw0 = ld_n(0u);
        const uint4 nw1 = ld_n(kBKC);
        float4      x0, x1;
        stage_hn(0u, 0u, hv0, nw0, s_rinv[tm][0], x0, x1);
        if constexpr (kWithInj) inj_dot(0u, iaE, x0, x1);
        stage_hn(0u, 1u, hv1, nw1, s_rinv[tm][0], x0, x1);
        if constexpr (kWithInj) inj_dot(kBKC, iaO, x0, x1);
    }
    q4_lds_barrier();

#pragma unroll 1
    for (uint32_t k0 = 0u; k0 < kFK; k0 += 2u * kBK2) {
#pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) {
            const uint32_t kb       = k0 + p * kBK2;  // 128-wide chunk in buffer p
            const uint32_t kn       = kb + kBK2;
            const bool     has_next = kn < kFK;       // block-uniform
            // next chunk's activations first (their latency hides under this chunk's WMMAs); w_inj is issued after the WMMAs
            uint4 hvN0 = z4, hvN1 = z4, nwN0 = z4, nwN1 = z4;
            if (has_next) {
                hvN0 = ld_h(kn);
                hvN1 = ld_h(kn + kBKC);
                nwN0 = ld_n(kn);
                nwN1 = ld_n(kn + kBKC);
            }
            // One 64-wide sub-chunk: its W_down (both row tiles x both 32-wide halves) straight into registers, then the four
            // down32_w7_half calls in the bm32_w7 order (has0 / hf 0, has1 / hf 0, has0 / hf 1, has1 / hf 1).
            auto down_sub = [&](uint32_t sub) __attribute__((always_inline)) {
                const uint32_t ks = kb + sub * kBKC;
                uint4 w00a = z4, w00b = z4, w01a = z4, w01b = z4;
                uint4 w10a = z4, w10b = z4, w11a = z4, w11b = z4;
                if (has0) {
                    w00a = *reinterpret_cast<const uint4*>(wd0 + ks);
                    w00b = *reinterpret_cast<const uint4*>(wd0 + ks + 8u);
                    w01a = *reinterpret_cast<const uint4*>(wd0 + ks + 32u);
                    w01b = *reinterpret_cast<const uint4*>(wd0 + ks + 40u);
                }
                if (has1) {
                    w10a = *reinterpret_cast<const uint4*>(wd1 + ks);
                    w10b = *reinterpret_cast<const uint4*>(wd1 + ks + 8u);
                    w11a = *reinterpret_cast<const uint4*>(wd1 + ks + 32u);
                    w11b = *reinterpret_cast<const uint4*>(wd1 + ks + 40u);
                }
                if (has0) {
                    down32_w7_half(acc0_0, acc0_1, u4_to_v8f16(bf_u4_to_f16_u4(w00a)), u4_to_v8f16(bf_u4_to_f16_u4(w00b)),
                                   s_f16[p][sub], s_hsc[p][sub], 0u, l_idx, h_hlf, two);
                }
                if (has1) {
                    down32_w7_half(acc1_0, acc1_1, u4_to_v8f16(bf_u4_to_f16_u4(w10a)), u4_to_v8f16(bf_u4_to_f16_u4(w10b)),
                                   s_f16[p][sub], s_hsc[p][sub], 0u, l_idx, h_hlf, two);
                }
                if (has0) {
                    down32_w7_half(acc0_0, acc0_1, u4_to_v8f16(bf_u4_to_f16_u4(w01a)), u4_to_v8f16(bf_u4_to_f16_u4(w01b)),
                                   s_f16[p][sub], s_hsc[p][sub], 1u, l_idx, h_hlf, two);
                }
                if (has1) {
                    down32_w7_half(acc1_0, acc1_1, u4_to_v8f16(bf_u4_to_f16_u4(w11a)), u4_to_v8f16(bf_u4_to_f16_u4(w11b)),
                                   s_f16[p][sub], s_hsc[p][sub], 1u, l_idx, h_hlf, two);
                }
            };
            down_sub(0u);
            q4_compiler_fence();  // sub 1's W_down loads may not be hoisted above sub 0's: they reuse its 32 VGPRs
            down_sub(1u);
            if (has_next) {  // block-uniform: stage the next chunk (both sub-chunks) into the other buffer, ONE barrier
                q4_compiler_fence();  // the W_down registers / WMMAs above are done: w_inj reuses their VGPRs
                float4 x0, x1;
                stage_hn(p ^ 1u, 0u, hvN0, nwN0, s_rinv[tm][kn >> 11], x0, x1);
                if constexpr (kWithInj) inj_dot(kn, iaE, x0, x1);  // 64-chunk kn / 64 is even
                q4_compiler_fence();  // sub 1's w_inj reuses sub 0's
                stage_hn(p ^ 1u, 1u, hvN1, nwN1, s_rinv[tm][kn >> 11], x0, x1);
                if constexpr (kWithInj) inj_dot(kn + kBKC, iaO, x0, x1);  // odd
                q4_lds_barrier();
            }
        }
    }

    if constexpr (kWithInj) {
        // group8_sum on every lane (never inside a divergent branch)
        const float a0 = group8_sum(iaE.x) + group8_sum(iaO.x);
        const float a1 = group8_sum(iaE.y) + group8_sum(iaO.y);
        const float a2 = group8_sum(iaE.z) + group8_sum(iaO.z);
        const float a3 = group8_sum(iaE.w) + group8_sum(iaO.w);
        if (c8 == 0u && ok) {
            float* ip = inj + uint64_t(t0 + tm) * 4u;
            ip[0]     = 2.0f * sigmoid_f32(a0 * 0.25f);
            ip[1]     = 2.0f * sigmoid_f32(a1 * 0.25f);
            ip[2]     = 2.0f * sigmoid_f32(a2 * 0.25f);
            ip[3]     = 2.0f * sigmoid_f32(a3 * 0.25f);
        }
    }
    if (l_idx < m_valid) {
        float* drow = d + uint64_t(t0 + l_idx) * lowrank + h_hlf * 8u;
        if (has0) store_silu8(drow + r_t0, acc0_0);
        if (has1) store_silu8(drow + r_t1, acc1_0);
    }
    if (16u + l_idx < m_valid) {
        float* drow = d + uint64_t(t0 + 16u + l_idx) * lowrank + h_hlf * 8u;
        if (has0) store_silu8(drow + r_t0, acc0_1);
        if (has1) store_silu8(drow + r_t1, acc1_1);
    }
}

// One W_up 64-wide r chunk of ONE stream (wa* = the lane's r half 0, wb* = half 1; each pair = the lane's 16 contiguous r elements
// h_hlf * 16 + [0, 16) of the half, BF16 uint4s) x the four 16-token tiles: u += sc[row][ck] * (W_up . d_f16). `ck` = the chunk's
// index inside the staged 128-column s_d; rk = the absolute r offset (same guards as bm32_w7).
__device__ __forceinline__ void up64_w10_half(v8f32& u0, v8f32& u1, v8f32& u2, v8f32& u3, v8f16 wf0, v8f16 wf1,
                                              const uint4 (&sd)[kBM64][16], const float (&dsc)[kBM64][2], uint32_t ck,
                                              uint32_t hf, uint32_t l_idx, uint32_t h_hlf, bool two1, bool two2,
                                              bool two3) {
    const uint32_t swz = l_idx & 7u;
    const uint32_t cb  = ck * 8u + hf * 4u + h_hlf * 2u;
    const uint32_t ca  = cb ^ swz;  // swz < 8: bit 3 (the chunk) is never touched, ca / cc stay inside chunk ck
    const uint32_t cc  = (cb + 1u) ^ swz;
    auto           tile = [&](v8f32& u, uint32_t row) __attribute__((always_inline)) {
        v8f32 c = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        c       = wmma_f16(wf0, u4_to_v8f16(sd[row][ca]), c);
        c       = wmma_f16(wf1, u4_to_v8f16(sd[row][cc]), c);
        const float sc = dsc[row][ck];
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) u[e] = fmaf(c[e], sc, u[e]);
    };
    tile(u0, l_idx);
    if (two1) tile(u1, 16u + l_idx);
    if (two2) tile(u2, 32u + l_idx);
    if (two3) tile(u3, 48u + l_idx);
}

// The (up to) two 64-wide chunks rk = r_base, r_base + 64 of one stream (W_up row pointer `wrow`), in the order bm32_w7 visits
// them (half 0 then half 1 of each chunk). r_base < lowrank. Chunk 1's W_up is loaded only after chunk 0's WMMAs (never both live).
__device__ __forceinline__ void up64_w10_pass(v8f32& u0, v8f32& u1, v8f32& u2, v8f32& u3, const uint16_t* __restrict__ wrow,
                                              uint32_t r_base, uint32_t lowrank, const uint4 (&sd)[kBM64][16],
                                              const float (&dsc)[kBM64][2], uint32_t l_idx, uint32_t h_hlf, bool two1,
                                              bool two2, bool two3) {
    const uint4    z4 = make_uint4(0u, 0u, 0u, 0u);
    const uint32_t rn = r_base + kBKC;
    {  // chunk 0 (rk = r_base): only its own 4 uint4 are live
        uint4 wa0 = z4, wa1 = z4, wb0 = z4, wb1 = z4;
        if (r_base + h_hlf * 16u < lowrank) {  // per-lane r guard: lowrank % 16 == 0, the half's upper 16 may lie past lowrank
            wa0 = *reinterpret_cast<const uint4*>(wrow + r_base);
            wa1 = *reinterpret_cast<const uint4*>(wrow + r_base + 8u);
        }
        if (r_base + 32u + h_hlf * 16u < lowrank) {
            wb0 = *reinterpret_cast<const uint4*>(wrow + r_base + 32u);
            wb1 = *reinterpret_cast<const uint4*>(wrow + r_base + 40u);
        }
        up64_w10_half(u0, u1, u2, u3, u4_to_v8f16(bf_u4_to_f16_u4(wa0)), u4_to_v8f16(bf_u4_to_f16_u4(wa1)), sd, dsc, 0u, 0u,
                      l_idx, h_hlf, two1, two2, two3);
        if (r_base + 32u < lowrank) {  // wave-uniform
            up64_w10_half(u0, u1, u2, u3, u4_to_v8f16(bf_u4_to_f16_u4(wb0)), u4_to_v8f16(bf_u4_to_f16_u4(wb1)), sd, dsc, 0u,
                          1u, l_idx, h_hlf, two1, two2, two3);
        }
    }
    q4_compiler_fence();
    if (rn < lowrank) {  // wave-uniform; chunk 1 (rk = r_base + 64), loaded only now
        uint4 na0 = z4, na1 = z4, nb0 = z4, nb1 = z4;
        if (rn + h_hlf * 16u < lowrank) {
            na0 = *reinterpret_cast<const uint4*>(wrow + rn);
            na1 = *reinterpret_cast<const uint4*>(wrow + rn + 8u);
        }
        if (rn + 32u + h_hlf * 16u < lowrank) {
            nb0 = *reinterpret_cast<const uint4*>(wrow + rn + 32u);
            nb1 = *reinterpret_cast<const uint4*>(wrow + rn + 40u);
        }
        up64_w10_half(u0, u1, u2, u3, u4_to_v8f16(bf_u4_to_f16_u4(na0)), u4_to_v8f16(bf_u4_to_f16_u4(na1)), sd, dsc, 1u, 0u,
                      l_idx, h_hlf, two1, two2, two3);
        if (rn + 32u < lowrank) {
            up64_w10_half(u0, u1, u2, u3, u4_to_v8f16(bf_u4_to_f16_u4(nb0)), u4_to_v8f16(bf_u4_to_f16_u4(nb1)), sd, dsc, 1u,
                          1u, l_idx, h_hlf, two1, two2, two3);
        }
    }
}

// out[token tile m] += sigmoid(u) * hn for stream s (h tiles / norm_w loaded after the W_up work of the stream, as W8). A tile whose
// rows are all past m_valid is skipped wave-uniformly (its out is never stored); within a tile fold_up8 sees hv = 0 / r = 0 for
// the invalid rows exactly as bm32_w7 does.
__device__ __forceinline__ void up64_w10_fold(v8f32& out0, v8f32& out1, v8f32& out2, v8f32& out3, const v8f32& ua,
                                              const v8f32& ub, const v8f32& uc, const v8f32& ud,
                                              const uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w,
                                              const float (&rinv)[kBM64][4], uint32_t s, uint32_t t0, uint32_t c_base,
                                              uint32_t l_idx, uint32_t h_hlf, bool ok0, bool ok1, bool ok2, bool ok3,
                                              bool two1, bool two2, bool two3) {
    const uint4     z4  = make_uint4(0u, 0u, 0u, 0u);
    const uint32_t  col = s * kFH;
    const uint4     nw  = *reinterpret_cast<const uint4*>(norm_w + col + c_base + h_hlf * 8u);
    const uint16_t* hp  = h + uint64_t(t0 + l_idx) * kFK + col + c_base + h_hlf * 8u;
    const uint4     hv0 = ok0 ? *reinterpret_cast<const uint4*>(hp) : z4;
    const uint4     hv1 = ok1 ? *reinterpret_cast<const uint4*>(hp + 16ull * kFK) : z4;
    const uint4     hv2 = ok2 ? *reinterpret_cast<const uint4*>(hp + 32ull * kFK) : z4;
    const uint4     hv3 = ok3 ? *reinterpret_cast<const uint4*>(hp + 48ull * kFK) : z4;
    fold_up8(out0, ua, hv0, nw, rinv[l_idx][s]);
    if (two1) fold_up8(out1, ub, hv1, nw, rinv[16u + l_idx][s]);
    if (two2) fold_up8(out2, uc, hv2, nw, rinv[32u + l_idx][s]);
    if (two3) fold_up8(out3, ud, hv3, nw, rinv[48u + l_idx][s]);
}

__device__ __forceinline__ void up64_w10_store(uint16_t* __restrict__ x_out, const v8f32& o, uint32_t trow, uint32_t c_base,
                                               uint32_t h_hlf, bool ok) {
    if (ok) {
        *reinterpret_cast<uint4*>(x_out + uint64_t(trow) * kFH + c_base + h_hlf * 8u) =
            make_uint4(bf_pack2(o[0] * 0.25f, o[1] * 0.25f), bf_pack2(o[2] * 0.25f, o[3] * 0.25f),
                       bf_pack2(o[4] * 0.25f, o[5] * 0.25f), bf_pack2(o[6] * 0.25f, o[7] * 0.25f));
    }
}

__global__ __launch_bounds__(kThreads) void k_hc_up_mix_wmma_f16_bm64_w10(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, const uint16_t* __restrict__ w_up,
    const float* __restrict__ r_inv, const float* __restrict__ d, uint16_t* __restrict__ x_out, uint32_t num_tokens,
    uint32_t lowrank) {
    __shared__ float s_rinv[kBM64][4];  //  1,024 B
    __shared__ uint4 s_d[kBM64][16];    // 16,384 B  ([tm][c8 ^ (tm & 7)], c8 = (r - r_base) / 8 over a 128-column half)
    __shared__ float s_dsc[kBM64][2];   //    512 B  one scale per (token, 64-wide r chunk of the staged half)
    static_assert(sizeof(s_rinv) + sizeof(s_d) + sizeof(s_dsc) == 17920u, "bm64 w10 up LDS footprint");
    static_assert(kThreads == kBM64 * 4u, "one r_inv per thread");
    const uint32_t t0 = blockIdx.y * kBM64;
    if (t0 >= num_tokens) return;  // block-uniform before any barrier (also the stall-padding blocks)
    const uint32_t m_valid = (num_tokens - t0) < kBM64 ? (num_tokens - t0) : kBM64;
    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & 31u;
    const uint32_t wid     = tid >> 5;

    {  // r_inv -> LDS (256 threads: 64 tokens x 4 streams)
        const uint32_t tmr = tid >> 2;
        const uint32_t sr  = tid & 3u;
        s_rinv[tmr][sr]    = tmr < m_valid ? r_inv[uint64_t(t0 + tmr) * 4u + sr] : 0.0f;
    }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    // d [64, r_base .. r_base + 128) -> chunk-scaled FP16, ONCE for all 4 streams. 8 consecutive lanes (lane & 7) form one group8
    // (same token, same 64-wide chunk): idx = q * 256 + tid, token idx >> 4, uint4 column idx & 15.
    auto stage_d = [&](uint32_t r_base) __attribute__((always_inline)) {
#pragma unroll 2
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t idx = q * kThreads + tid;
            const uint32_t tms = idx >> 4;
            const uint32_t c8s = idx & 15u;
            const uint32_t rc  = r_base + c8s * 8u;
            const bool     act = (tms < m_valid) && (rc < lowrank);
            float4         a   = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4         b   = a;
            if (act) {
                const float* dp = d + uint64_t(t0 + tms) * lowrank + rc;
                a               = *reinterpret_cast<const float4*>(dp);
                b               = *reinterpret_cast<const float4*>(dp + 4u);
            }
            float mx = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
            mx       = fmaxf(mx, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
            mx       = group8_max(mx);
            float inv_s, sc;
            f16_chunk_scale(mx, inv_s, sc);
            s_d[tms][c8s ^ (tms & 7u)] = act ? f32x8_to_f16_u4(a, b, inv_s) : z4;
            if ((c8s & 7u) == 0u) s_dsc[tms][c8s >> 3] = (tms < m_valid) ? sc : 0.0f;
        }
    };
    stage_d(0u);
    q4_lds_barrier();

    const uint32_t h_hlf  = lane >> 4;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t c_base = blockIdx.x * kFBC + wid * 16u;
    const v8f32    z8     = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const bool     ok0    = l_idx < m_valid;
    const bool     ok1    = (16u + l_idx) < m_valid;
    const bool     ok2    = (32u + l_idx) < m_valid;
    const bool     ok3    = (48u + l_idx) < m_valid;
    const bool     two1   = 16u < m_valid;  // wave-uniform
    const bool     two2   = 32u < m_valid;
    const bool     two3   = 48u < m_valid;
    const uint16_t* wrow_base = w_up + uint64_t(c_base + l_idx) * lowrank + h_hlf * 16u;  // + s * kFH * lowrank per stream
    v8f32           out0 = z8, out1 = z8, out2 = z8, out3 = z8;

    // TWO streams at a time (12 live v8f32: out0..3 + ua0..3 + ub0..3 = 96 VGPRs): sg = 0 -> streams 0, 1; sg = 1 -> streams 2, 3.
    // Each stream accumulates d[0..127] then d[128..255] in forward order and is folded into out in stream order 0, 1, 2, 3
    // (bit-identical to bm32_w7). lowrank <= 128: s_d staged once above. lowrank > 128: s_d is restaged per (sg, r_base) with
    // block-uniform barriers (the first tile sg = 0, r_base = 0 is already staged): 4 stage_d calls instead of 8.
#pragma unroll 1
    for (uint32_t sg = 0u; sg < 2u; ++sg) {
        const uint32_t  s0     = sg * 2u;
        const uint32_t  s1     = s0 + 1u;
        const uint16_t* wrow_a = wrow_base + uint64_t(s0) * kFH * lowrank;
        const uint16_t* wrow_b = wrow_base + uint64_t(s1) * kFH * lowrank;
        v8f32           ua0 = z8, ua1 = z8, ua2 = z8, ua3 = z8;
        v8f32           ub0 = z8, ub1 = z8, ub2 = z8, ub3 = z8;
#pragma unroll 1
        for (uint32_t r_base = 0u; r_base < lowrank; r_base += 128u) {
            if (lowrank > 128u && (sg != 0u || r_base != 0u)) {  // block-uniform
                q4_lds_barrier();                                // every wave is done reading the previous s_d tile
                stage_d(r_base);
                q4_lds_barrier();
            }
            up64_w10_pass(ua0, ua1, ua2, ua3, wrow_a, r_base, lowrank, s_d, s_dsc, l_idx, h_hlf, two1, two2, two3);
            q4_compiler_fence();
            up64_w10_pass(ub0, ub1, ub2, ub3, wrow_b, r_base, lowrank, s_d, s_dsc, l_idx, h_hlf, two1, two2, two3);
        }
        q4_compiler_fence();
        up64_w10_fold(out0, out1, out2, out3, ua0, ua1, ua2, ua3, h, norm_w, s_rinv, s0, t0, c_base, l_idx, h_hlf, ok0, ok1,
                      ok2, ok3, two1, two2, two3);
        q4_compiler_fence();
        up64_w10_fold(out0, out1, out2, out3, ub0, ub1, ub2, ub3, h, norm_w, s_rinv, s1, t0, c_base, l_idx, h_hlf, ok0, ok1,
                      ok2, ok3, two1, two2, two3);
        q4_compiler_fence();
    }

    up64_w10_store(x_out, out0, t0 + l_idx, c_base, h_hlf, ok0);
    up64_w10_store(x_out, out1, t0 + 16u + l_idx, c_base, h_hlf, ok1);
    up64_w10_store(x_out, out2, t0 + 32u + l_idx, c_base, h_hlf, ok2);
    up64_w10_store(x_out, out3, t0 + 48u + l_idx, c_base, h_hlf, ok3);
}

std::atomic<int> g_hc_prefill_1pass_override{-1};
std::atomic<int> g_hc_prefill_w7_override{-1};  // [P16-W7] MAGNETO_Q4_HC_PREFILL_W7 test override
std::atomic<int> g_hc_prefill_w8_override{-1};  // [P16-W8] MAGNETO_Q4_HC_PREFILL_W8 test override
std::atomic<int> g_hc_prefill_w10_override{-1};  // [P16-W10] MAGNETO_Q4_HC_PREFILL_W10 test override
std::atomic<int> g_hc_down_w12_override{-1};     // [P16-W12] MAGNETO_Q4_HC_DOWN_W12 test override
std::atomic<int> g_hc_up_w13_override{-1};       // [P16-W13] MAGNETO_Q4_HC_UP_W13 test override
std::atomic<int> g_hc_down_w13_override{-1};     // [P16-W13] MAGNETO_Q4_HC_DOWN_W13 test override
std::atomic<int> g_hc_write_down_w14_override{-1};  // [P16-W14] MAGNETO_Q4_HC_WRITE_DOWN_W14 test override

// ---------------------------------------------------------------------------------------------------------
// [P16-W16] MAGNETO_Q4_HC_PREFILL_I8_W16 (default 1; "0" = the W13 / W10 FP16 WMMA down + up pair, byte for byte). INT8 WMMA
// (`v_wmma_i32_16x16x16_iu8`, 2x the FP16 WMMA rate, half the W_down / W_up HBM bytes) Class F prefill reading the per-row INT8
// shadows HcWeights::w_down_i8 / w_down_s / w_up_i8 / w_up_s. Taken inside the W10 branch of hc_collapse_f_wmma (so read_f,
// mixer_f and write_read_f all reach it) when the shadows are valid + 16 B aligned and hidden = 2048, hc = 4, lowrank = 256.
//   * Down (k_hc_norm_down_wmma_i8_bm32_w16 for T < 2048, ..._bm64_w16 otherwise): pass 1 (r_inv, kWriteMode fused write) and the
//     w_inj dot8 inj path are the W10 arithmetic verbatim (inj is the exact F32 dot over the unquantized hn, same per-lane chunk
//     parity as W10 -> bit-equal). Pass 2: K chunk = 128 (64 block barriers, double-buffered LDS), hn is quantized per
//     (token, 128-chunk) to INT8 (amax / 127), 8 iu8 WMMAs accumulate in int32, then acc += float(int32) * chunk_scale; the
//     per-row w_down_s scale is applied once in the epilogue. d = silu(acc / 4) exactly as W10.
//   * Up (k_hc_up_mix_wmma_i8_bm64_w16): d [64, 256] is quantized per token row (one scale) to INT8 once in LDS; per stream the 16
//     iu8 WMMAs accumulate in one int32 chain, u = float(int32) * (d_scale[t] * w_up_s[col]); fold / store are the W10 helpers.
// LDS: down bm64 18,944 B / bm32 9,472 B, up 18,176 B (all <= 32 KiB). Barriers are q4_lds_barrier() only.
// ---------------------------------------------------------------------------------------------------------
std::atomic<int>      g_hc_prefill_i8_w16_override{-1};  // [P16-W16] MAGNETO_Q4_HC_PREFILL_I8_W16 test override
std::atomic<uint64_t> g_hc_prefill_i8_w16_launches{0u};  // [P16-W16] host enqueue count (one per down + up pair)

bool hc_prefill_i8_w16_on() noexcept {
    const int ov = g_hc_prefill_i8_w16_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_PREFILL_I8_W16");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

// [P17-W1] Sequence-parallel prefill HC (launch_hc_*_f_rows_p17): a row slice [row_off, row_off + row_cnt) of a full-M prefill runs
// the unchanged Class F kernels with T = row_cnt on views offset by row_off rows. The BM = 32 / 64 tile variant is keyed on the
// FULL token count (the host-only thread_local below, set by HcSpScope around the enqueue; 0 = no slice), so every 32 / 64-token tile
// of the slice (row_off % 64 == 0) is the SAME tile the full-M launch would run => rows 0-bit-diff vs the full launch.
// Host-only state (one slot per enqueueing thread: the two TP ranks enqueue from different threads). The amdgcn device pass has no
// TLS and never executes these functions, so it only sees a plain variable.
#if defined(__HIP_DEVICE_COMPILE__)
uint32_t g_hc_sp_full_tokens = 0u;
#else
thread_local uint32_t g_hc_sp_full_tokens = 0u;
#endif

uint32_t hc_variant_tokens(uint32_t num_tokens) noexcept {
    return g_hc_sp_full_tokens != 0u ? g_hc_sp_full_tokens : num_tokens;
}

struct HcSpScope {
    uint32_t prev;
    explicit HcSpScope(uint32_t full_tokens) noexcept : prev(g_hc_sp_full_tokens) { g_hc_sp_full_tokens = full_tokens; }
    ~HcSpScope() { g_hc_sp_full_tokens = prev; }
    HcSpScope(const HcSpScope&)            = delete;
    HcSpScope& operator=(const HcSpScope&) = delete;
};

// W16 geometry + INT8 shadow validity (anything else keeps the W13 / W10 FP16 kernels).
bool hc_w16_weights_ok(const HcWeights& w, uint32_t R) noexcept {
    if (R != 256u || w.hidden != kFH || w.hc != 4u) return false;
    const uint64_t K = kFK;
    return fits(w.w_down_i8, uint64_t(R) * K) && fits(w.w_down_s, uint64_t(R) * 4u) && fits(w.w_up_i8, K * R) &&
           fits(w.w_up_s, K * 4u) && aligned16(w.w_down_i8) && aligned16(w.w_down_s) && aligned16(w.w_up_i8) &&
           aligned16(w.w_up_s);
}

typedef int v2i32_w16 __attribute__((ext_vector_type(2)));
typedef int v8i32_w16 __attribute__((ext_vector_type(8)));

// D[m][n] += sum_k A[m][k] * B[k][n] (signed x signed INT8, K = 16): lane (half h, index i) holds A row / B column i, K 8h .. 8h + 7;
// the C lane holds column i, rows 8h + e. Any consistent K permutation between A and B is valid (callers use one).
__device__ __forceinline__ v8i32_w16 wmma_iu8_w16(uint2 a, uint2 b, v8i32_w16 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    const v2i32_w16 av = {static_cast<int>(a.x), static_cast<int>(a.y)};
    const v2i32_w16 bv = {static_cast<int>(b.x), static_cast<int>(b.y)};
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, av, true, bv, c, false);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ float group16_max_w16(float x) {
    x = fmaxf(x, __shfl_xor(x, 1, 32));
    x = fmaxf(x, __shfl_xor(x, 2, 32));
    x = fmaxf(x, __shfl_xor(x, 4, 32));
    return fmaxf(x, __shfl_xor(x, 8, 32));
}

__device__ __forceinline__ uint32_t pack_i8x4_w16(float a, float b, float c, float d, float inv) {
    return (uint32_t(quant_i8_sym(a * inv)) & 0xFFu) | ((uint32_t(quant_i8_sym(b * inv)) & 0xFFu) << 8) |
           ((uint32_t(quant_i8_sym(c * inv)) & 0xFFu) << 16) | ((uint32_t(quant_i8_sym(d * inv)) & 0xFFu) << 24);
}

// Down body, BM = kBM tokens per block (kBM = 32 or 64), 256 threads. Staging thread (tr = tid >> 4, gq = tid & 15) owns the 8
// K elements gq * 8 of the 128-wide chunk for tokens pp * 16 + tr; wave wid therefore touches tokens pp * 16 + 2 wid + {0, 1}
// (the fused-write pass 1 writes exactly those, so no cross-wave global visibility is needed, as in W10). WMMA operands:
// A = W_down row r_t + l_idx, K bytes h * 64 + 8 j (j = 0..7); B = quantized hn of token tt * 16 + l_idx at the same bytes.
template <uint32_t kBM, bool kWithInj, uint32_t kWriteMode>
__device__ __forceinline__ void hc_down_i8_w16_body(
    float (&s_rinv)[kBM][4], uint2 (&s_q)[2][kBM][17], float (&s_hsc)[2][kBM], uint16_t* __restrict__ h,
    const uint16_t* __restrict__ norm_w, const int8_t* __restrict__ w_down_i8, const float* __restrict__ w_down_s,
    const uint16_t* __restrict__ w_inj, float* __restrict__ r_inv, float* __restrict__ d, float* inj,
    uint32_t num_tokens, uint32_t lowrank, float eps, [[maybe_unused]] const void* __restrict__ y,
    [[maybe_unused]] const float* prev_inj) {
    constexpr uint32_t NT = kBM / 16u;  // token tiles == staging passes
    const uint32_t     t0 = blockIdx.x * kBM;
    if (t0 >= num_tokens) return;  // block-uniform before any barrier (also the stall-padding blocks)
    const uint32_t m_valid = (num_tokens - t0) < kBM ? (num_tokens - t0) : kBM;
    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & 31u;
    const uint32_t wid     = tid >> 5;
    uint16_t*      hb      = h + uint64_t(t0) * kFK;

    // ---- pass 1: r_inv[t, s] (the W10 arithmetic verbatim) ----
    if constexpr (kWriteMode == 0u) {
#pragma unroll 2
        for (uint32_t q = 0u; q < kBM / 2u; ++q) {
            const uint32_t g   = wid * (kBM / 2u) + q;
            const uint32_t tmr = g >> 2;
            const uint32_t sr  = g & 3u;
            float          r   = 0.0f;
            if (tmr < m_valid) {  // wave-uniform
                const uint16_t* row = hb + uint64_t(tmr) * kFK + sr * kFH + lane * 8u;
                float           ss  = 0.0f;
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint4 v = *reinterpret_cast<const uint4*>(row + i * 256u);
                    ss            = hc_acc_ss8(v, ss);
                }
                ss = wave32_sum(ss);
                r  = rsqrtf(ss * (1.0f / float(kFH)) + eps);
                if (lane == 0u) r_inv[uint64_t(t0 + tmr) * 4u + sr] = r;
            }
            if (lane == 0u) s_rinv[tmr][sr] = r;
        }
    } else {
        // Wave `wid` writes the exact 2 * NT tokens it stages / reads in pass 2.
#pragma unroll 1
        for (uint32_t qt = 0u; qt < 2u * NT; ++qt) {
            const uint32_t tm = (qt >> 1) * 16u + wid * 2u + (qt & 1u);
            hc_write_norm_token_row<kWriteMode>(hb, y, prev_inj, r_inv, s_rinv[tm], t0, tm, m_valid, lane, eps);
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    }
    q4_lds_barrier();
    if constexpr (kWriteMode != 0u) q4_compiler_fence();

    // ---- pass 2 ----
    const uint32_t gq     = tid & 15u;
    const uint32_t tr     = tid >> 4;
    const uint32_t h_hlf  = lane >> 4;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t r_t0   = wid * 16u;
    const uint32_t r_t1   = r_t0 + kWaves * 16u;
    const bool     has0   = r_t0 < lowrank;
    const bool     has1   = r_t1 < lowrank;
    const uint4    z4     = make_uint4(0u, 0u, 0u, 0u);
    const v8f32    z8     = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int8_t*  wd0    = w_down_i8 + uint64_t(has0 ? (r_t0 + l_idx) : 0u) * kFK + h_hlf * 64u;
    const int8_t*  wd1    = w_down_i8 + uint64_t(has1 ? (r_t1 + l_idx) : 0u) * kFK + h_hlf * 64u;
    const uint16_t* nwp   = norm_w + gq * 8u;
    v8f32           acc0[NT], acc1[NT];
    [[maybe_unused]] float ia0[NT], ia1[NT], ia2[NT], ia3[NT];
#pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) {
        acc0[t] = z8;
        acc1[t] = z8;
        ia0[t]  = 0.0f;
        ia1[t]  = 0.0f;
        ia2[t]  = 0.0f;
        ia3[t]  = 0.0f;
    }

    auto ld_h = [&](uint32_t pp, uint32_t kb) __attribute__((always_inline)) {
        const uint32_t tm = pp * 16u + tr;
        return tm < m_valid ? *reinterpret_cast<const uint4*>(hb + uint64_t(tm) * kFK + kb + gq * 8u) : z4;
    };
    auto ld_n = [&](uint32_t kb) __attribute__((always_inline)) {
        return *reinterpret_cast<const uint4*>(nwp + kb);
    };

    // hn chunk (this thread's 8 K elements of NT tokens) -> per-(token, 128-chunk) INT8 into buffer `buf`; exact F32 inj dots.
    auto stage = [&](uint32_t buf, uint32_t kb, const uint4 (&hv)[NT], uint4 nw) __attribute__((always_inline)) {
        [[maybe_unused]] uint4 wi0 = z4, wi1 = z4, wi2 = z4, wi3 = z4;
        if constexpr (kWithInj) {
            const uint16_t* wip = w_inj + kb + gq * 8u;
            wi0                 = *reinterpret_cast<const uint4*>(wip);
            wi1                 = *reinterpret_cast<const uint4*>(wip + uint64_t(kFK));
            wi2                 = *reinterpret_cast<const uint4*>(wip + 2ull * kFK);
            wi3                 = *reinterpret_cast<const uint4*>(wip + 3ull * kFK);
        }
        const uint32_t sidx = kb >> 11;  // stream (a 128 chunk never straddles streams)
#pragma unroll
        for (uint32_t pp = 0u; pp < NT; ++pp) {
            const uint32_t tm = pp * 16u + tr;
            const bool     ok = tm < m_valid;
            const uint4    hx = hv[pp];
            const float    r  = s_rinv[tm][sidx];
            const float o0 = ok ? (bf_lo(hx.x) * r) * (1.0f + bf_lo(nw.x)) : 0.0f;
            const float o1 = ok ? (bf_hi(hx.x) * r) * (1.0f + bf_hi(nw.x)) : 0.0f;
            const float o2 = ok ? (bf_lo(hx.y) * r) * (1.0f + bf_lo(nw.y)) : 0.0f;
            const float o3 = ok ? (bf_hi(hx.y) * r) * (1.0f + bf_hi(nw.y)) : 0.0f;
            const float o4 = ok ? (bf_lo(hx.z) * r) * (1.0f + bf_lo(nw.z)) : 0.0f;
            const float o5 = ok ? (bf_hi(hx.z) * r) * (1.0f + bf_hi(nw.z)) : 0.0f;
            const float o6 = ok ? (bf_lo(hx.w) * r) * (1.0f + bf_lo(nw.w)) : 0.0f;
            const float o7 = ok ? (bf_hi(hx.w) * r) * (1.0f + bf_hi(nw.w)) : 0.0f;
            float mx = fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3)));
            mx       = fmaxf(mx, fmaxf(fmaxf(fabsf(o4), fabsf(o5)), fmaxf(fabsf(o6), fabsf(o7))));
            mx       = group16_max_w16(mx);  // all 16 lanes of the token (the 128-wide chunk)
            const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
            const float sc  = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 0.0f;
            s_q[buf][tm][gq] = make_uint2(pack_i8x4_w16(o0, o1, o2, o3, inv), pack_i8x4_w16(o4, o5, o6, o7, inv));
            if (gq == 0u) s_hsc[buf][tm] = sc;
            if constexpr (kWithInj) {
                const float4 x0 = make_float4(o0, o1, o2, o3);
                const float4 x1 = make_float4(o4, o5, o6, o7);
                ia0[pp]         = dot8(wi0, x0, x1, ia0[pp]);
                ia1[pp]         = dot8(wi1, x0, x1, ia1[pp]);
                ia2[pp]         = dot8(wi2, x0, x1, ia2[pp]);
                ia3[pp]         = dot8(wi3, x0, x1, ia3[pp]);
            }
        }
    };

    // One row tile x one 128-wide chunk x all NT token tiles: 8 iu8 WMMAs per tile, then acc += float(int32) * chunk scale.
    auto mma = [&](const int8_t* wrow, v8f32 (&acc)[NT], uint32_t kb, uint32_t p) __attribute__((always_inline)) {
        // wv lives ONLY for these NT WMMA loops (~16 VGPRs), never simultaneously with wd1.
        uint4 wv[4];
#pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) wv[u] = *reinterpret_cast<const uint4*>(wrow + kb + u * 16u);
#pragma unroll
        for (uint32_t t = 0u; t < NT; ++t) {
            v8i32_w16 c = v8i32_w16{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                c = wmma_iu8_w16(make_uint2(wv[u].x, wv[u].y), s_q[p][t * 16u + l_idx][h_hlf * 8u + u * 2u], c);
                c = wmma_iu8_w16(make_uint2(wv[u].z, wv[u].w), s_q[p][t * 16u + l_idx][h_hlf * 8u + u * 2u + 1u], c);
            }
            const float sc = s_hsc[p][t * 16u + l_idx];
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) acc[t][e] = fmaf(static_cast<float>(c[e]), sc, acc[t][e]);
        }
    };

    {  // chunk 0 -> buffer 0
        uint4 hv0[NT];
#pragma unroll
        for (uint32_t pp = 0u; pp < NT; ++pp) hv0[pp] = ld_h(pp, 0u);
        const uint4 nw0 = ld_n(0u);
        stage(0u, 0u, hv0, nw0);
    }
    q4_lds_barrier();

#pragma unroll 1
    for (uint32_t c = 0u; c < kFK / 128u; ++c) {
        const uint32_t p        = c & 1u;
        const uint32_t kb       = c * 128u;
        const uint32_t kn       = kb + 128u;
        const bool     has_next = kn < kFK;  // block-uniform
        uint4          hvN[NT];
        uint4          nwN = z4;
#pragma unroll
        for (uint32_t pp = 0u; pp < NT; ++pp) hvN[pp] = z4;
        if constexpr (kBM >= kBM64) {  // bm64 (256-VGPR budget): prefetch the next activations under this chunk's WMMAs
            if (has_next) {
#pragma unroll
                for (uint32_t pp = 0u; pp < NT; ++pp) hvN[pp] = ld_h(pp, kn);
                nwN = ld_n(kn);
            }
        }
        if (has0) mma(wd0, acc0, kb, p);
        q4_compiler_fence();  // wd0's weight registers are dead before wd1's loads (never both live)
        if (has1) mma(wd1, acc1, kb, p);
        if (has_next) {  // stage the next chunk into the other buffer: ONE barrier per 128-wide chunk
            q4_compiler_fence();
            if constexpr (kBM < kBM64) {  // bm32 (128-VGPR cap): load after the WMMAs (>= 2 WGs / CU hide the latency)
#pragma unroll
                for (uint32_t pp = 0u; pp < NT; ++pp) hvN[pp] = ld_h(pp, kn);
                nwN = ld_n(kn);
            }
            stage(p ^ 1u, kn, hvN, nwN);
            q4_lds_barrier();
        }
    }

    if constexpr (kWithInj) {
        // Per lane ia* holds the even-64 (gq < 8) or odd-64 (gq >= 8) W10 chain; E + O is the W10 `group8_sum(iaE) + group8_sum(iaO)`.
#pragma unroll
        for (uint32_t pp = 0u; pp < NT; ++pp) {
            const float e0 = group8_sum(ia0[pp]);
            const float e1 = group8_sum(ia1[pp]);
            const float e2 = group8_sum(ia2[pp]);
            const float e3 = group8_sum(ia3[pp]);
            const float a0 = e0 + __shfl_xor(e0, 8, 32);
            const float a1 = e1 + __shfl_xor(e1, 8, 32);
            const float a2 = e2 + __shfl_xor(e2, 8, 32);
            const float a3 = e3 + __shfl_xor(e3, 8, 32);
            const uint32_t tm = pp * 16u + tr;
            if (gq == 0u && tm < m_valid) {
                float* ip = inj + uint64_t(t0 + tm) * 4u;
                ip[0]     = 2.0f * sigmoid_f32(a0 * 0.25f);
                ip[1]     = 2.0f * sigmoid_f32(a1 * 0.25f);
                ip[2]     = 2.0f * sigmoid_f32(a2 * 0.25f);
                ip[3]     = 2.0f * sigmoid_f32(a3 * 0.25f);
            }
        }
    }

    // d[t, r] = silu(w_down_s[r] * acc / 4); the per-row weight scale is applied here once (constant over the K loop).
    auto store_rows = [&](bool has, uint32_t r_t, const v8f32 (&acc)[NT]) __attribute__((always_inline)) {
        if (!has) return;
        const float4 s0 = *reinterpret_cast<const float4*>(w_down_s + r_t + h_hlf * 8u);
        const float4 s1 = *reinterpret_cast<const float4*>(w_down_s + r_t + h_hlf * 8u + 4u);
#pragma unroll
        for (uint32_t t = 0u; t < NT; ++t) {
            const uint32_t trow = t * 16u + l_idx;
            if (trow < m_valid) {
                v8f32 a = acc[t];
                a[0] *= s0.x; a[1] *= s0.y; a[2] *= s0.z; a[3] *= s0.w;
                a[4] *= s1.x; a[5] *= s1.y; a[6] *= s1.z; a[7] *= s1.w;
                store_silu8(d + uint64_t(t0 + trow) * lowrank + r_t + h_hlf * 8u, a);
            }
        }
    };
    store_rows(has0, r_t0, acc0);
    store_rows(has1, r_t1, acc1);
}

template <bool kWithInj, uint32_t kWriteMode = 0u>
__global__ __launch_bounds__(kThreads) void k_hc_norm_down_wmma_i8_bm64_w16(
    uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, const int8_t* __restrict__ w_down_i8,
    const float* __restrict__ w_down_s, const uint16_t* __restrict__ w_inj, float* __restrict__ r_inv,
    float* __restrict__ d, float* inj, uint32_t num_tokens, uint32_t lowrank, float eps,
    [[maybe_unused]] const void* __restrict__ y = nullptr, [[maybe_unused]] const float* prev_inj = nullptr) {
    __shared__ float s_rinv[kBM64][4];     //  1,024 B
    __shared__ uint2 s_q[2][kBM64][17];    // 17,408 B (136 B rows: conflict-free 8 B column reads, 8 B aligned)
    __shared__ float s_hsc[2][kBM64];      //    512 B
    static_assert(sizeof(s_rinv) + sizeof(s_q) + sizeof(s_hsc) <= 32768u, "bm64 w16 down LDS footprint");
    hc_down_i8_w16_body<kBM64, kWithInj, kWriteMode>(s_rinv, s_q, s_hsc, h, norm_w, w_down_i8, w_down_s, w_inj, r_inv, d,
                                                     inj, num_tokens, lowrank, eps, y, prev_inj);
}

template <bool kWithInj, uint32_t kWriteMode = 0u>
__global__ __launch_bounds__(kThreads, 2) void k_hc_norm_down_wmma_i8_bm32_w16(
    uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, const int8_t* __restrict__ w_down_i8,
    const float* __restrict__ w_down_s, const uint16_t* __restrict__ w_inj, float* __restrict__ r_inv,
    float* __restrict__ d, float* inj, uint32_t num_tokens, uint32_t lowrank, float eps,
    [[maybe_unused]] const void* __restrict__ y = nullptr, [[maybe_unused]] const float* prev_inj = nullptr) {
    __shared__ float s_rinv[kBM32][4];     //    512 B
    __shared__ uint2 s_q[2][kBM32][17];    //  8,704 B
    __shared__ float s_hsc[2][kBM32];      //    256 B
    static_assert(sizeof(s_rinv) + sizeof(s_q) + sizeof(s_hsc) <= 32768u, "bm32 w16 down LDS footprint");
    hc_down_i8_w16_body<kBM32, kWithInj, kWriteMode>(s_rinv, s_q, s_hsc, h, norm_w, w_down_i8, w_down_s, w_inj, r_inv, d,
                                                     inj, num_tokens, lowrank, eps, y, prev_inj);
}

// Up + mix, BM = 64 tokens, lowrank == 256 (host contract). Wave -> 16 hidden columns of the block's 128 (same grid as W10).
__global__ __launch_bounds__(kThreads) void k_hc_up_mix_wmma_i8_bm64_w16(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, const int8_t* __restrict__ w_up_i8,
    const float* __restrict__ w_up_s, const float* __restrict__ r_inv, const float* __restrict__ d,
    uint16_t* __restrict__ x_out, uint32_t num_tokens, uint32_t lowrank) {
    __shared__ float s_rinv[kBM64][4];  //  1,024 B
    __shared__ __attribute__((aligned(16))) uint32_t s_dq[kBM64][66];  // 16,896 B (264 B rows: conflict-free 8 B reads)
    __shared__ float s_dsc[kBM64];      //    256 B
    static_assert(sizeof(s_rinv) + sizeof(s_dq) + sizeof(s_dsc) <= 32768u, "bm64 w16 up LDS footprint");
    static_assert(kThreads == kBM64 * 4u, "one r_inv per thread");
    const uint32_t t0 = blockIdx.y * kBM64;
    if (t0 >= num_tokens) return;  // block-uniform before any barrier (also the stall-padding blocks)
    const uint32_t m_valid = (num_tokens - t0) < kBM64 ? (num_tokens - t0) : kBM64;
    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & 31u;
    const uint32_t wid     = tid >> 5;

    {  // r_inv -> LDS (256 threads: 64 tokens x 4 streams)
        const uint32_t tmr = tid >> 2;
        const uint32_t sr  = tid & 3u;
        s_rinv[tmr][sr]    = tmr < m_valid ? r_inv[uint64_t(t0 + tmr) * 4u + sr] : 0.0f;
    }
    {  // d [64, 256] -> INT8, one scale per token row. 16 lanes per token, lane gq owns columns i * 64 + gq * 4 .. + 3 (i = 0..3).
        const uint32_t gq = tid & 15u;
        const uint32_t tr = tid >> 4;
#pragma unroll
        for (uint32_t pp = 0u; pp < 4u; ++pp) {
            const uint32_t tm = pp * 16u + tr;
            const bool     ok = tm < m_valid;
            float4         a[4];
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                a[i] = ok ? *reinterpret_cast<const float4*>(d + uint64_t(t0 + tm) * lowrank + i * 64u + gq * 4u)
                          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            float mx = 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                mx = fmaxf(mx, fmaxf(fmaxf(fabsf(a[i].x), fabsf(a[i].y)), fmaxf(fabsf(a[i].z), fabsf(a[i].w))));
            }
            mx = group16_max_w16(mx);
            const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) s_dq[tm][i * 16u + gq] = pack_i8x4_w16(a[i].x, a[i].y, a[i].z, a[i].w, inv);
            if (gq == 0u) s_dsc[tm] = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 0.0f;
        }
    }
    q4_lds_barrier();

    const uint32_t h_hlf  = lane >> 4;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t c_base = blockIdx.x * kFBC + wid * 16u;
    const v8f32    z8     = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const bool     ok0    = l_idx < m_valid;
    const bool     ok1    = (16u + l_idx) < m_valid;
    const bool     ok2    = (32u + l_idx) < m_valid;
    const bool     ok3    = (48u + l_idx) < m_valid;
    const bool     two1   = 16u < m_valid;  // wave-uniform
    const bool     two2   = 32u < m_valid;
    const bool     two3   = 48u < m_valid;
    // A operand: W_up row (s * kFH + c_base + l_idx), K bytes h * 128 + 8 j (j = 0..15); B operand: d_q of token tt * 16 + l_idx at the same bytes.
    const int8_t* wrow_base = w_up_i8 + uint64_t(c_base + l_idx) * lowrank + h_hlf * 128u;
    const float*  ws_base   = w_up_s + c_base + h_hlf * 8u;
    v8f32         out0 = z8, out1 = z8, out2 = z8, out3 = z8;

    auto run_tile = [&](const uint4 (&wv)[8], const float4& sa, const float4& sb, uint32_t t) __attribute__((always_inline)) {
        const uint32_t row = t * 16u + l_idx;
        v8i32_w16      c   = v8i32_w16{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            c = wmma_iu8_w16(make_uint2(wv[i].x, wv[i].y), *reinterpret_cast<const uint2*>(&s_dq[row][h_hlf * 32u + i * 4u]), c);
            c = wmma_iu8_w16(make_uint2(wv[i].z, wv[i].w),
                             *reinterpret_cast<const uint2*>(&s_dq[row][h_hlf * 32u + i * 4u + 2u]), c);
        }
        const float dsc = s_dsc[row];
        v8f32       u;
        u[0] = static_cast<float>(c[0]) * (dsc * sa.x);
        u[1] = static_cast<float>(c[1]) * (dsc * sa.y);
        u[2] = static_cast<float>(c[2]) * (dsc * sa.z);
        u[3] = static_cast<float>(c[3]) * (dsc * sa.w);
        u[4] = static_cast<float>(c[4]) * (dsc * sb.x);
        u[5] = static_cast<float>(c[5]) * (dsc * sb.y);
        u[6] = static_cast<float>(c[6]) * (dsc * sb.z);
        u[7] = static_cast<float>(c[7]) * (dsc * sb.w);
        return u;
    };

#pragma unroll 1
    for (uint32_t s = 0u; s < 4u; ++s) {  // streams folded into out in order 0, 1, 2, 3 (as W10)
        const int8_t* wrow = wrow_base + uint64_t(s) * kFH * lowrank;
        uint4         wv[8];
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) wv[i] = *reinterpret_cast<const uint4*>(wrow + i * 16u);
        const float4 sa = *reinterpret_cast<const float4*>(ws_base + uint64_t(s) * kFH);
        const float4 sb = *reinterpret_cast<const float4*>(ws_base + uint64_t(s) * kFH + 4u);
        v8f32        u0 = run_tile(wv, sa, sb, 0u);
        v8f32        u1 = z8, u2 = z8, u3 = z8;
        if (two1) u1 = run_tile(wv, sa, sb, 1u);
        if (two2) u2 = run_tile(wv, sa, sb, 2u);
        if (two3) u3 = run_tile(wv, sa, sb, 3u);
        q4_compiler_fence();
        up64_w10_fold(out0, out1, out2, out3, u0, u1, u2, u3, h, norm_w, s_rinv, s, t0, c_base, l_idx, h_hlf, ok0, ok1, ok2,
                      ok3, two1, two2, two3);
        q4_compiler_fence();
    }

    up64_w10_store(x_out, out0, t0 + l_idx, c_base, h_hlf, ok0);
    up64_w10_store(x_out, out1, t0 + 16u + l_idx, c_base, h_hlf, ok1);
    up64_w10_store(x_out, out2, t0 + 32u + l_idx, c_base, h_hlf, ok2);
    up64_w10_store(x_out, out3, t0 + 48u + l_idx, c_base, h_hlf, ok3);
}

// =====================================================================================================================
// [P21] MAGNETO_Q4_MHC_DOWN_OCC_P21 (default 1; "0" disables = the exact pre-P21 dispatch; read once, set_mhc_down_occ_p21_override
// wins): k_hc_norm_down_wmma_i8_p21 replaces k_hc_norm_down_wmma_i8_bm64_w16 wherever the BM = 64 variant is selected
// (hc_variant_tokens(T) >= 2048: the 8K prefill; T < 2048 keeps bm32_w16). bm64_w16 holds acc0[4] + acc1[4] (64 VGPRs: 2 row tiles x
// 4 token tiles per wave), ia0..3[4] (16) and a 16-VGPR activation prefetch: 240 VGPRs = 1 WG / WGP (908 us at 8K, ~150 GB/s).
// P21 keeps the SAME 64-token tile (W_down read once per 64 tokens, same LDS footprint 18,944 B) but runs it with 512 threads =
// 16 waves: wave w owns ONE W_down row tile (rows 16 w .. 16 w + 15, lowrank == 256) x the 4 token tiles (acc[4] = 32 VGPRs);
// staging thread (tr = tid >> 4 in 0..31, gq = tid & 15) owns the 8 K elements gq * 8 of the 128-wide chunk for tokens pp * 32 + tr
// (pp = 0, 1: 2 staging passes -> ia0..3[2] = 8 VGPRs, hv[2] = 8 VGPRs of prefetch). Peak live set ~95 VGPRs (pointers included),
// under `__launch_bounds__(kP21DnThreads, 4)` (16 waves = 4 waves / SIMD, <= 128 VGPRs): 16 resident waves per WGP instead of 8.
// Arithmetic per token is bm64_w16's verbatim, so every output is 0-bit-diff:
//   pass 1 (kWriteMode 0): r_inv[t, s] rows spread 16 per wave, the same per-row hc_acc_ss8 chain / wave32_sum / rsqrtf.
//   pass 1 (kWriteMode 1 / 2, fused hc_write): wave w writes (hc_write_norm_token_row) exactly the 4 tokens (qt >> 1) * 32 + 2 w +
//     (qt & 1) that its own lanes stage in pass 2 (no cross-wave global visibility needed, like bm64_w16).
//   pass 2: K chunk = 128, double-buffered s_q / s_hsc (ONE LDS-only barrier per chunk), the per-(token, 128-chunk) INT8 quantizer
//     (group16 max, 127 / amax), 8 iu8 WMMAs (exact int32) per (row tile, token tile, chunk), acc = fmaf(float(int32), chunk scale,
//     acc) in ascending chunk order, the inj dot8 chains per (token, gq, inj row) in chunk order, group8_sum + xor-8 merge, the
//     w_down_s epilogue and store_silu8.
// Host contract: as hc_launch_down_w16 (hc_w16_weights_ok(w, 256), y != nullptr implies inj != nullptr).
// =====================================================================================================================
constexpr uint32_t kP21DnWaves   = 16u;
constexpr uint32_t kP21DnThreads = kP21DnWaves * 32u;           // 512
constexpr uint32_t kP21DnPasses  = kBM64 / (kP21DnThreads / 16u);  // 2 staging passes (16 threads per token row)
static_assert(kP21DnWaves * 16u == 256u, "P21 down: one 16-row W_down tile per wave covers lowrank == 256");
static_assert(kP21DnPasses == 2u && kBM64 == 64u, "P21 down: 64-token tile staged in 2 passes of 32 token rows");
static_assert(kBM64 * 4u == kP21DnWaves * 16u, "P21 down pass 1: 16 (token, stream) rows per wave");

std::atomic<int>      g_mhc_down_occ_p21_override{-1};
std::atomic<uint64_t> g_mhc_down_occ_p21_launches{0u};

bool hc_down_occ_p21_on() noexcept {
    const int ov = g_mhc_down_occ_p21_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_MHC_DOWN_OCC_P21");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

// [P23] kWPf (MAGNETO_Q4_PF_MHC_P23, default 1): the pass-2 chunk loop of the SAME kernel with the next chunk's W_down fragment
// (4 x 16 B per lane = the 16 rows x 128 K int8 of this wave's row tile) and, with inj, its W_inj fragment (4 x 16 B) issued at the
// top of chunk c -- right after the activation prefetch, in the order h, norm_w, W_inj, W_down so that stage() (which needs h /
// norm_w / W_inj) never waits on the W_down loads (in-order load counter) -- and carried in registers into chunk c + 1's WMMAs.
// kWPf = false loads the fragment inside mma(), right in front of its 32 WMMAs: one exposed L2 round trip per 128-wide chunk, 64 per
// tile, with 16 waves synchronised by the per-chunk barrier and (8K: 128 tiles over ~96 resident slots) a second residency round
// in which a WGP holds ONE tile, i.e. nothing else hides it. Values, WMMA operands / order, the fmaf chunk chain, inj chains and
// epilogue are untouched => d / r_inv / inj / h are 0-bit-diff vs kWPf = false. VGPRs: +16 (W_down) [+16 (W_inj) with inj] on
// top of P21's ~95 estimate, carried only across the WMMA phase (the stage temporaries live after the current fragment died): ~127
// at the peak with inj -- the tatooine ISA audit must confirm <= 128 / PRIV = VSP = SSP = 0 for the four kWPf instantiations.
template <bool kWithInj, uint32_t kWriteMode = 0u, bool kWPf = false>
__global__ __launch_bounds__(kP21DnThreads, 4) void k_hc_norm_down_wmma_i8_p21(
    uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, const int8_t* __restrict__ w_down_i8,
    const float* __restrict__ w_down_s, const uint16_t* __restrict__ w_inj, float* __restrict__ r_inv,
    float* __restrict__ d, float* inj, uint32_t num_tokens, uint32_t lowrank, float eps,
    [[maybe_unused]] const void* __restrict__ y = nullptr, [[maybe_unused]] const float* prev_inj = nullptr) {
    __shared__ float s_rinv[kBM64][4];   //  1,024 B
    __shared__ uint2 s_q[2][kBM64][17];  // 17,408 B (136 B rows: conflict-free 8 B column reads, 8 B aligned)
    __shared__ float s_hsc[2][kBM64];    //    512 B
    static_assert(sizeof(s_rinv) + sizeof(s_q) + sizeof(s_hsc) <= 32768u, "P21 down LDS footprint");
    constexpr uint32_t NT = kBM64 / 16u;   // 4 token tiles
    constexpr uint32_t NP = kP21DnPasses;  // 2 staging passes
    const uint32_t     t0 = blockIdx.x * kBM64;
    if (t0 >= num_tokens) return;  // block-uniform before any barrier (also the stall-padding blocks)
    const uint32_t m_valid = (num_tokens - t0) < kBM64 ? (num_tokens - t0) : kBM64;
    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & 31u;
    const uint32_t wid     = tid >> 5;
    uint16_t*      hb      = h + uint64_t(t0) * kFK;

    // ---- pass 1: r_inv[t, s] (the W10 / bm64_w16 arithmetic verbatim) ----
    if constexpr (kWriteMode == 0u) {
        constexpr uint32_t kRowsPerWave = (kBM64 * 4u) / kP21DnWaves;  // 16
#pragma unroll 2
        for (uint32_t q = 0u; q < kRowsPerWave; ++q) {
            const uint32_t g   = wid * kRowsPerWave + q;
            const uint32_t tmr = g >> 2;
            const uint32_t sr  = g & 3u;
            float          r   = 0.0f;
            if (tmr < m_valid) {  // wave-uniform
                const uint16_t* row = hb + uint64_t(tmr) * kFK + sr * kFH + lane * 8u;
                float           ss  = 0.0f;
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint4 v = *reinterpret_cast<const uint4*>(row + i * 256u);
                    ss            = hc_acc_ss8(v, ss);
                }
                ss = wave32_sum(ss);
                r  = rsqrtf(ss * (1.0f / float(kFH)) + eps);
                if (lane == 0u) r_inv[uint64_t(t0 + tmr) * 4u + sr] = r;
            }
            if (lane == 0u) s_rinv[tmr][sr] = r;
        }
    } else {
        // Wave `wid` writes the exact 2 * NP tokens its lanes stage / read in pass 2 (tr = 2 wid, 2 wid + 1; tokens pp * 32 + tr).
#pragma unroll 1
        for (uint32_t qt = 0u; qt < 2u * NP; ++qt) {
            const uint32_t tm = (qt >> 1) * 32u + wid * 2u + (qt & 1u);
            hc_write_norm_token_row<kWriteMode>(hb, y, prev_inj, r_inv, s_rinv[tm], t0, tm, m_valid, lane, eps);
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    }
    q4_lds_barrier();
    if constexpr (kWriteMode != 0u) q4_compiler_fence();

    // ---- pass 2 ----
    const uint32_t  gq    = tid & 15u;
    const uint32_t  tr    = tid >> 4;  // 0..31
    const uint32_t  h_hlf = lane >> 4;
    const uint32_t  l_idx = lane & 15u;
    const uint32_t  r_t   = wid * 16u;  // < lowrank == 256 (host contract)
    const uint4     z4    = make_uint4(0u, 0u, 0u, 0u);
    const v8f32     z8    = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int8_t*   wd    = w_down_i8 + uint64_t(r_t + l_idx) * kFK + h_hlf * 64u;
    const uint16_t* nwp   = norm_w + gq * 8u;
    v8f32           acc[NT];
    [[maybe_unused]] float ia0[NP], ia1[NP], ia2[NP], ia3[NP];
#pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) acc[t] = z8;
#pragma unroll
    for (uint32_t pp = 0u; pp < NP; ++pp) {
        ia0[pp] = 0.0f;
        ia1[pp] = 0.0f;
        ia2[pp] = 0.0f;
        ia3[pp] = 0.0f;
    }

    auto ld_h = [&](uint32_t pp, uint32_t kb) __attribute__((always_inline)) {
        const uint32_t tm = pp * 32u + tr;
        return tm < m_valid ? *reinterpret_cast<const uint4*>(hb + uint64_t(tm) * kFK + kb + gq * 8u) : z4;
    };
    auto ld_n = [&](uint32_t kb) __attribute__((always_inline)) {
        return *reinterpret_cast<const uint4*>(nwp + kb);
    };

    // This thread's W_inj fragment of chunk kb (4 rows x 8 BF16 at kb + gq * 8).
    [[maybe_unused]] auto ld_wi = [&](uint32_t kb, uint4 (&wi)[4]) __attribute__((always_inline)) {
        const uint16_t* wip = w_inj + kb + gq * 8u;
        wi[0]               = *reinterpret_cast<const uint4*>(wip);
        wi[1]               = *reinterpret_cast<const uint4*>(wip + uint64_t(kFK));
        wi[2]               = *reinterpret_cast<const uint4*>(wip + 2ull * kFK);
        wi[3]               = *reinterpret_cast<const uint4*>(wip + 3ull * kFK);
    };

    // hn chunk (this thread's 8 K elements of NP tokens) -> per-(token, 128-chunk) INT8 into buffer `buf`; exact F32 inj dots.
    // kWPf: the W_inj fragment arrives prefetched in `wpre` (loaded by the caller before the next W_down fragment); else loaded here.
    auto stage = [&](uint32_t buf, uint32_t kb, const uint4 (&hv)[NP], uint4 nw, [[maybe_unused]] const uint4 (&wpre)[4])
                     __attribute__((always_inline)) {
        [[maybe_unused]] uint4 wi0 = z4, wi1 = z4, wi2 = z4, wi3 = z4;
        if constexpr (kWithInj) {
            if constexpr (kWPf) {
                wi0 = wpre[0];
                wi1 = wpre[1];
                wi2 = wpre[2];
                wi3 = wpre[3];
            } else {
                const uint16_t* wip = w_inj + kb + gq * 8u;
                wi0                 = *reinterpret_cast<const uint4*>(wip);
                wi1                 = *reinterpret_cast<const uint4*>(wip + uint64_t(kFK));
                wi2                 = *reinterpret_cast<const uint4*>(wip + 2ull * kFK);
                wi3                 = *reinterpret_cast<const uint4*>(wip + 3ull * kFK);
            }
        }
        const uint32_t sidx = kb >> 11;  // stream (a 128 chunk never straddles streams)
#pragma unroll
        for (uint32_t pp = 0u; pp < NP; ++pp) {
            const uint32_t tm = pp * 32u + tr;
            const bool     ok = tm < m_valid;
            const uint4    hx = hv[pp];
            const float    r  = s_rinv[tm][sidx];
            const float o0 = ok ? (bf_lo(hx.x) * r) * (1.0f + bf_lo(nw.x)) : 0.0f;
            const float o1 = ok ? (bf_hi(hx.x) * r) * (1.0f + bf_hi(nw.x)) : 0.0f;
            const float o2 = ok ? (bf_lo(hx.y) * r) * (1.0f + bf_lo(nw.y)) : 0.0f;
            const float o3 = ok ? (bf_hi(hx.y) * r) * (1.0f + bf_hi(nw.y)) : 0.0f;
            const float o4 = ok ? (bf_lo(hx.z) * r) * (1.0f + bf_lo(nw.z)) : 0.0f;
            const float o5 = ok ? (bf_hi(hx.z) * r) * (1.0f + bf_hi(nw.z)) : 0.0f;
            const float o6 = ok ? (bf_lo(hx.w) * r) * (1.0f + bf_lo(nw.w)) : 0.0f;
            const float o7 = ok ? (bf_hi(hx.w) * r) * (1.0f + bf_hi(nw.w)) : 0.0f;
            float mx = fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3)));
            mx       = fmaxf(mx, fmaxf(fmaxf(fabsf(o4), fabsf(o5)), fmaxf(fabsf(o6), fabsf(o7))));
            mx       = group16_max_w16(mx);  // all 16 lanes of the token (the 128-wide chunk)
            const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
            const float sc  = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 0.0f;
            s_q[buf][tm][gq] = make_uint2(pack_i8x4_w16(o0, o1, o2, o3, inv), pack_i8x4_w16(o4, o5, o6, o7, inv));
            if (gq == 0u) s_hsc[buf][tm] = sc;
            if constexpr (kWithInj) {
                const float4 x0 = make_float4(o0, o1, o2, o3);
                const float4 x1 = make_float4(o4, o5, o6, o7);
                ia0[pp]         = dot8(wi0, x0, x1, ia0[pp]);
                ia1[pp]         = dot8(wi1, x0, x1, ia1[pp]);
                ia2[pp]         = dot8(wi2, x0, x1, ia2[pp]);
                ia3[pp]         = dot8(wi3, x0, x1, ia3[pp]);
            }
        }
    };

    // This wave's W_down fragment of chunk kb (rows r_t + l_idx, K kb + 64 h_hlf .. + 63).
    auto ld_wd = [&](uint32_t kb, uint4 (&wv)[4]) __attribute__((always_inline)) {
#pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) wv[u] = *reinterpret_cast<const uint4*>(wd + kb + u * 16u);
    };

    // The wave's row tile x one 128-wide chunk x all NT token tiles: 8 iu8 WMMAs per tile, then acc += float(int32) * chunk scale.
    // kWPf: `wpf` is the prefetched fragment of chunk kb; else the fragment is loaded here (~16 VGPRs live only for the WMMAs).
    auto mma = [&](uint32_t kb, uint32_t p, [[maybe_unused]] const uint4 (&wpf)[4]) __attribute__((always_inline)) {
        uint4 wv[4];
        if constexpr (kWPf) {
#pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) wv[u] = wpf[u];
        } else {
            ld_wd(kb, wv);
        }
#pragma unroll
        for (uint32_t t = 0u; t < NT; ++t) {
            v8i32_w16 c = v8i32_w16{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                c = wmma_iu8_w16(make_uint2(wv[u].x, wv[u].y), s_q[p][t * 16u + l_idx][h_hlf * 8u + u * 2u], c);
                c = wmma_iu8_w16(make_uint2(wv[u].z, wv[u].w), s_q[p][t * 16u + l_idx][h_hlf * 8u + u * 2u + 1u], c);
            }
            const float sc = s_hsc[p][t * 16u + l_idx];
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) acc[t][e] = fmaf(static_cast<float>(c[e]), sc, acc[t][e]);
        }
    };

    uint4 wcur[4] = {z4, z4, z4, z4};  // kWPf: W_down fragment of the chunk about to run its WMMAs (loop-carried)
    {  // chunk 0 -> buffer 0
        uint4 hv0[NP];
#pragma unroll
        for (uint32_t pp = 0u; pp < NP; ++pp) hv0[pp] = ld_h(pp, 0u);
        const uint4            nw0    = ld_n(0u);
        [[maybe_unused]] uint4 wi0[4] = {z4, z4, z4, z4};
        if constexpr (kWPf && kWithInj) ld_wi(0u, wi0);
        if constexpr (kWPf) ld_wd(0u, wcur);  // after h / norm_w / W_inj: stage() does not wait for it
        stage(0u, 0u, hv0, nw0, wi0);
    }
    q4_lds_barrier();

#pragma unroll 1
    for (uint32_t c = 0u; c < kFK / 128u; ++c) {
        const uint32_t p        = c & 1u;
        const uint32_t kb       = c * 128u;
        const uint32_t kn       = kb + 128u;
        const bool     has_next = kn < kFK;  // block-uniform
        uint4                  hvN[NP];
        uint4                  nwN    = z4;
        [[maybe_unused]] uint4 wiN[4] = {z4, z4, z4, z4};  // kWPf + inj: next chunk's W_inj fragment
        [[maybe_unused]] uint4 wdN[4] = {z4, z4, z4, z4};  // kWPf: next chunk's W_down fragment
#pragma unroll
        for (uint32_t pp = 0u; pp < NP; ++pp) hvN[pp] = z4;
        if (has_next) {  // prefetch the next activations under this chunk's WMMAs (8 + 4 VGPRs) [+ W_inj, W_down: kWPf]
#pragma unroll
            for (uint32_t pp = 0u; pp < NP; ++pp) hvN[pp] = ld_h(pp, kn);
            nwN = ld_n(kn);
            if constexpr (kWPf && kWithInj) ld_wi(kn, wiN);
            if constexpr (kWPf) ld_wd(kn, wdN);  // issued LAST: stage() below only waits for the loads before it
        }
        mma(kb, p, wcur);
        if (has_next) {  // stage the next chunk into the other buffer: ONE barrier per 128-wide chunk
            q4_compiler_fence();
            stage(p ^ 1u, kn, hvN, nwN, wiN);
            q4_lds_barrier();
        }
        if constexpr (kWPf) {
#pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) wcur[u] = wdN[u];
        }
    }

    if constexpr (kWithInj) {
        // Per lane ia* holds the even-64 (gq < 8) or odd-64 (gq >= 8) W10 chain; E + O is the W10 `group8_sum(iaE) + group8_sum(iaO)`.
#pragma unroll
        for (uint32_t pp = 0u; pp < NP; ++pp) {
            const float e0 = group8_sum(ia0[pp]);
            const float e1 = group8_sum(ia1[pp]);
            const float e2 = group8_sum(ia2[pp]);
            const float e3 = group8_sum(ia3[pp]);
            const float a0 = e0 + __shfl_xor(e0, 8, 32);
            const float a1 = e1 + __shfl_xor(e1, 8, 32);
            const float a2 = e2 + __shfl_xor(e2, 8, 32);
            const float a3 = e3 + __shfl_xor(e3, 8, 32);
            const uint32_t tm = pp * 32u + tr;
            if (gq == 0u && tm < m_valid) {
                float* ip = inj + uint64_t(t0 + tm) * 4u;
                ip[0]     = 2.0f * sigmoid_f32(a0 * 0.25f);
                ip[1]     = 2.0f * sigmoid_f32(a1 * 0.25f);
                ip[2]     = 2.0f * sigmoid_f32(a2 * 0.25f);
                ip[3]     = 2.0f * sigmoid_f32(a3 * 0.25f);
            }
        }
    }

    // d[t, r] = silu(w_down_s[r] * acc / 4); the per-row weight scale is applied here once (constant over the K loop).
    const float4 s0 = *reinterpret_cast<const float4*>(w_down_s + r_t + h_hlf * 8u);
    const float4 s1 = *reinterpret_cast<const float4*>(w_down_s + r_t + h_hlf * 8u + 4u);
#pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) {
        const uint32_t trow = t * 16u + l_idx;
        if (trow < m_valid) {
            v8f32 a = acc[t];
            a[0] *= s0.x; a[1] *= s0.y; a[2] *= s0.z; a[3] *= s0.w;
            a[4] *= s1.x; a[5] *= s1.y; a[6] *= s1.z; a[7] *= s1.w;
            store_silu8(d + uint64_t(t0 + trow) * lowrank + r_t + h_hlf * 8u, a);
        }
    }
}

// =====================================================================================================================
// [P17-W3] MAGNETO_Q4_HC_DEC_WMMA_P17: T = 5..16 INT8 WMMA decode / verify down + up + mix (see the knob block above).
// =====================================================================================================================
constexpr uint32_t kP17DownWgs = 64u;   // 4 row groups (64 W_down rows = 4 WMMA row tiles) x kP17Splits K splits
constexpr uint32_t kP17SplitK  = 512u;  // K per split: 4 x 128-wide chunks (K = 8192 = 16 x 512)
static_assert(kP17Splits * kP17SplitK == 8192u && kP17DownWgs == 4u * kP17Splits, "P17 down split-K tiling");

// p1: WG b < 64 = (row group rg = b / 16, split sk = b % 16): W_down rows 64 rg .. 64 rg + 63 x K slice [512 sk, 512 sk + 512).
// hn (F32, token rows >= T zero-filled and never read) is quantized per (token, 128-chunk) to symmetric INT8 in LDS; wave w
// owns row tile (w & 3) and chunk pair (w >> 2): iu8 WMMAs (A = W_down row, B = quantized hn token, exact integer dot), then
// acc = fma(float(int32), chunk scale, acc) in chunk order; the two chunk-pair halves are merged (a + b) through LDS and the F32
// partial of split sk is stored. WG b >= 64 (only launched with inj): split (b - 64) of the 4 W_inj rows (BF16 x F32 hn, F32).
// All per-token arithmetic depends on that token's data only: independent of T / of the other rows (rows_exact).
// PRIV 0: every register array is indexed by unrolled constants; no atomics / counters (HipGraph + poisoned-workspace safe).
__global__ __launch_bounds__(kThreads) void k_hc_down_wmma_i8_bm16_p17(
    const float* __restrict__ hn, const int8_t* __restrict__ w_down_i8, const uint16_t* __restrict__ w_inj,
    float* __restrict__ part, float* __restrict__ part_inj, uint32_t T) {
    __shared__ uint2 s_q[4][16][17];     // 8,704 B (136 B rows: conflict-free 8 B column reads)
    __shared__ float s_sc[4][16];        //   256 B
    __shared__ float s_mrg[4][8][32];    // 4,096 B
    __shared__ float s_inj[16][4][kWaves];  // 2,048 B
    const uint32_t bx   = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid  = tid >> 5;

    if (bx >= kP17DownWgs) {  // block-uniform: W_inj split
        const uint32_t sk = bx - kP17DownWgs;
        const uint32_t k0 = sk * kP17SplitK + tid * 2u;
        uint32_t       wq[4];
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) wq[j] = *reinterpret_cast<const uint32_t*>(w_inj + uint64_t(j) * 8192u + k0);
#pragma unroll 1
        for (uint32_t t = 0u; t < T; ++t) {
            const float2 xv = *reinterpret_cast<const float2*>(hn + uint64_t(t) * 8192u + k0);
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                float a = fmaf(bf_lo(wq[j]), xv.x, 0.0f);
                a       = fmaf(bf_hi(wq[j]), xv.y, a);
                a       = wave32_sum(a);
                if (lane == 0u) s_inj[t][j][wid] = a;
            }
        }
        q4_lds_barrier();
        if (tid < T * 4u) {
            const uint32_t t   = tid >> 2;
            const uint32_t j   = tid & 3u;
            float          sum = s_inj[t][j][0];
#pragma unroll
            for (uint32_t w2 = 1u; w2 < kWaves; ++w2) sum += s_inj[t][j][w2];  // ascending-wave merge
            part_inj[(uint64_t(sk) * T + t) * 4u + j] = sum;
        }
        return;
    }

    const uint32_t rg    = bx >> 4;
    const uint32_t sk    = bx & 15u;
    const uint32_t tile  = wid & 3u;
    const uint32_t cp    = wid >> 2;  // chunk pair: chunks 2 cp, 2 cp + 1
    const uint32_t h_hlf = lane >> 4;
    const uint32_t l_idx = lane & 15u;
    const uint32_t kbase = sk * kP17SplitK;
    const int8_t*  wrow  = w_down_i8 + uint64_t(rg * 64u + tile * 16u + l_idx) * 8192u + kbase + h_hlf * 64u;
    uint4          wa[4], wb[4];
#pragma unroll
    for (uint32_t u = 0u; u < 4u; ++u) {
        wa[u] = *reinterpret_cast<const uint4*>(wrow + (cp * 2u) * 128u + u * 16u);
        wb[u] = *reinterpret_cast<const uint4*>(wrow + (cp * 2u + 1u) * 128u + u * 16u);
    }

    {  // stage hn: thread (tr = token, gq) owns 8 K elements of each 128-chunk; 16 lanes (gq) share one token's chunk
        const uint32_t gq = tid & 15u;
        const uint32_t tr = tid >> 4;
        const bool     ok = tr < T;
#pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            float4 x0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 x1 = x0;
            if (ok) {
                const float* xp = hn + uint64_t(tr) * 8192u + kbase + c * 128u + gq * 8u;
                x0              = *reinterpret_cast<const float4*>(xp);
                x1              = *reinterpret_cast<const float4*>(xp + 4);
            }
            float mx = fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w)));
            mx       = fmaxf(mx, fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)), fmaxf(fabsf(x1.z), fabsf(x1.w))));
            mx       = group16_max_w16(mx);
            const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
            s_q[c][tr][gq]  = make_uint2(pack_i8x4_w16(x0.x, x0.y, x0.z, x0.w, inv),
                                         pack_i8x4_w16(x1.x, x1.y, x1.z, x1.w, inv));
            if (gq == 0u) s_sc[c][tr] = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 0.0f;
        }
    }
    q4_lds_barrier();

    v8f32 acc = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    auto  run = [&](const uint4 (&wv)[4], uint32_t c) __attribute__((always_inline)) {
        v8i32_w16 ci = v8i32_w16{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            ci = wmma_iu8_w16(make_uint2(wv[u].x, wv[u].y), s_q[c][l_idx][h_hlf * 8u + u * 2u], ci);
            ci = wmma_iu8_w16(make_uint2(wv[u].z, wv[u].w), s_q[c][l_idx][h_hlf * 8u + u * 2u + 1u], ci);
        }
        const float sc = s_sc[c][l_idx];
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) acc[e] = fmaf(static_cast<float>(ci[e]), sc, acc[e]);
    };
    run(wa, cp * 2u);
    run(wb, cp * 2u + 1u);

    if (cp == 1u) {
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) s_mrg[tile][e][lane] = acc[e];
    }
    q4_lds_barrier();
    if (cp == 0u && l_idx < T) {
        float4 o0, o1;
        o0.x = acc[0] + s_mrg[tile][0][lane];
        o0.y = acc[1] + s_mrg[tile][1][lane];
        o0.z = acc[2] + s_mrg[tile][2][lane];
        o0.w = acc[3] + s_mrg[tile][3][lane];
        o1.x = acc[4] + s_mrg[tile][4][lane];
        o1.y = acc[5] + s_mrg[tile][5][lane];
        o1.z = acc[6] + s_mrg[tile][6][lane];
        o1.w = acc[7] + s_mrg[tile][7][lane];
        float* dst = part + (uint64_t(sk) * T + l_idx) * 256u + rg * 64u + tile * 16u + h_hlf * 8u;
        *reinterpret_cast<float4*>(dst)      = o0;
        *reinterpret_cast<float4*>(dst + 4u) = o1;
    }
}

// p2: block t = token t. Ascending split sum (0, 1, ..., 15) -> dws = silu((sum * w_down_s) / hc); threads 0..3 also the gains
// inj = 2 sigmoid(sum / hc) (inj != nullptr). Same epilogue expressions as k_hc_down_x_i8_wide16_w15.
__global__ __launch_bounds__(kThreads) void k_hc_down_reduce_p17(
    const float* __restrict__ part, const float* __restrict__ part_inj, const float* __restrict__ w_down_s,
    float* __restrict__ dws, float* __restrict__ inj, uint32_t T, uint32_t hc) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t r   = threadIdx.x;  // 256 low-rank rows
    float          sum = part[uint64_t(t) * 256u + r];
#pragma unroll
    for (uint32_t sk = 1u; sk < kP17Splits; ++sk) sum += part[(uint64_t(sk) * T + t) * 256u + r];
    dws[uint64_t(t) * 256u + r] = silu_f32((sum * w_down_s[r]) / float(hc));
    if (inj != nullptr && r < 4u) {
        float si = part_inj[uint64_t(t) * 4u + r];
#pragma unroll
        for (uint32_t sk = 1u; sk < kP17Splits; ++sk) si += part_inj[(uint64_t(sk) * T + t) * 4u + r];
        inj[uint64_t(t) * 4u + r] = 2.0f * sigmoid_f32(si / float(hc));
    }
}

// Up + mix: WG b owns hidden columns [32 b, 32 b + 32) of all 4 streams (64 WGs = 512 waves, W_up read exactly once). dws
// [T, 256] is quantized per (token, 64-wide chunk) to INT8 in LDS (token rows >= T zero): wave w = (stream w >> 1, column tile
// w & 1) runs 16 iu8 WMMAs (a lane half owns 32 contiguous bytes of every 64-chunk, so one WMMA never mixes two chunks),
// u = sum_c float(int32_c) * chunk scale_c (ascending c), sig = sigmoid(u * w_up_s[row]); then thread (t, col) folds the 4
// streams in order 0..3 with fmaf against hn and stores bf16(acc / 4) (the W15 epilogue).
__global__ __launch_bounds__(kThreads) void k_hc_up_mix_wmma_i8_bm16_p17(
    const float* __restrict__ hn, const float* __restrict__ dws, const int8_t* __restrict__ w_up_i8,
    const float* __restrict__ w_up_s, uint16_t* __restrict__ x_out, uint32_t T) {
    __shared__ __attribute__((aligned(16))) uint32_t s_dq[16][66];  // 4,224 B (264 B rows: 8 B aligned, conflict-free)
    __shared__ float s_dsc[4][16];                                   //   256 B
    __shared__ float s_sig[4][16][33];                               // 8,448 B
    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t wid   = tid >> 5;
    const uint32_t d0    = blockIdx.x * 32u;
    const uint32_t s     = wid >> 1;
    const uint32_t ct    = wid & 1u;
    const uint32_t h_hlf = lane >> 4;
    const uint32_t l_idx = lane & 15u;
    const int8_t*  wrow  = w_up_i8 + uint64_t(s * 2048u + d0 + ct * 16u + l_idx) * 256u + h_hlf * 32u;
    uint4          wv[4][2];
#pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
#pragma unroll
        for (uint32_t q = 0u; q < 2u; ++q) wv[c][q] = *reinterpret_cast<const uint4*>(wrow + c * 64u + q * 16u);
    }

    {  // stage dws: 16 lanes (gq) per token, lane gq owns columns i * 64 + 4 gq .. + 3 of chunk i
        const uint32_t gq = tid & 15u;
        const uint32_t tr = tid >> 4;
        const bool     ok = tr < T;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const float4 a = ok ? *reinterpret_cast<const float4*>(dws + uint64_t(tr) * 256u + i * 64u + gq * 4u)
                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float mx = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
            mx       = group16_max_w16(mx);
            const float inv  = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
            s_dq[tr][i * 16u + gq] = pack_i8x4_w16(a.x, a.y, a.z, a.w, inv);
            if (gq == 0u) s_dsc[i][tr] = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 0.0f;
        }
    }
    q4_lds_barrier();

    v8f32 u = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        v8i32_w16 ci = v8i32_w16{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (uint32_t q = 0u; q < 2u; ++q) {
            const uint32_t wd = c * 16u + h_hlf * 8u + q * 4u;  // first uint32 of this lane half's 16 bytes
            ci = wmma_iu8_w16(make_uint2(wv[c][q].x, wv[c][q].y), *reinterpret_cast<const uint2*>(&s_dq[l_idx][wd]), ci);
            ci = wmma_iu8_w16(make_uint2(wv[c][q].z, wv[c][q].w), *reinterpret_cast<const uint2*>(&s_dq[l_idx][wd + 2u]),
                              ci);
        }
        const float sc = s_dsc[c][l_idx];
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) u[e] = fmaf(static_cast<float>(ci[e]), sc, u[e]);
    }
    const float* wsp = w_up_s + uint64_t(s) * 2048u + d0 + ct * 16u + h_hlf * 8u;
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) s_sig[s][l_idx][ct * 16u + h_hlf * 8u + e] = sigmoid_f32(u[e] * wsp[e]);
    q4_lds_barrier();

    const uint32_t col = tid & 31u;
#pragma unroll 1
    for (uint32_t t = tid >> 5; t < T; t += kWaves) {
        float acc = 0.0f;
#pragma unroll
        for (uint32_t st = 0u; st < 4u; ++st) {
            acc = fmaf(s_sig[st][t][col], hn[(uint64_t(t) * 4u + st) * 2048u + d0 + col], acc);
        }
        x_out[uint64_t(t) * 2048u + d0 + col] = f2bf_rne(acc / 4.0f);
    }
}

bool hc_dec_p17_down_try(hipStream_t st, const float* hn, const HcWeights& w, float* dws, float* inj, uint32_t T,
                         uint32_t K, float* part) {
    if (part == nullptr || K != 8192u || !hc_dec_wmma_p17_on() || !hc_dec_p17_geom(w, T)) return false;
    if ((reinterpret_cast<uintptr_t>(hn) & 15u) != 0u || (reinterpret_cast<uintptr_t>(part) & 15u) != 0u) return false;
    if (inj != nullptr && (!fits(w.w_inj, 4u * 8192u * 2u) || !aligned16(w.w_inj))) return false;
    const auto*    wdi      = static_cast<const int8_t*>(w.w_down_i8.dev_ptr);
    const auto*    wds      = static_cast<const float*>(w.w_down_s.dev_ptr);
    const auto*    wip      = static_cast<const uint16_t*>(w.w_inj.dev_ptr);
    float* const   part_inj = part + xw_part_bytes(T, 256u) / sizeof(float);
    const uint32_t grid     = kP17DownWgs + (inj != nullptr ? kP17Splits : 0u);  // fixed per (T, inj): HipGraph-invariant
    hipLaunchKernelGGL(k_hc_down_wmma_i8_bm16_p17, dim3(grid), dim3(kThreads), 0, st, hn, wdi,
                       inj != nullptr ? wip : static_cast<const uint16_t*>(nullptr), part, part_inj, T);
    hipLaunchKernelGGL(k_hc_down_reduce_p17, dim3(T), dim3(kThreads), 0, st, static_cast<const float*>(part),
                       static_cast<const float*>(part_inj), wds, dws, inj, T, w.hc);
    g_hc_dec_wmma_p17_down_launches.fetch_add(1u, std::memory_order_relaxed);
    return true;
}

bool hc_dec_p17_up_try(hipStream_t st, const float* hn, const float* dws, const HcWeights& w, uint16_t* x_out, uint32_t T) {
    if (!hc_dec_wmma_p17_on() || !hc_dec_p17_geom(w, T)) return false;
    if ((reinterpret_cast<uintptr_t>(hn) & 15u) != 0u || (reinterpret_cast<uintptr_t>(dws) & 15u) != 0u) return false;
    hipLaunchKernelGGL(k_hc_up_mix_wmma_i8_bm16_p17, dim3(2048u / 32u), dim3(kThreads), 0, st, hn, dws,
                       static_cast<const int8_t*>(w.w_up_i8.dev_ptr), static_cast<const float*>(w.w_up_s.dev_ptr), x_out, T);
    g_hc_dec_wmma_p17_up_launches.fetch_add(1u, std::memory_order_relaxed);
    return true;
}

// =====================================================================================================================
// [P20-W1] MAGNETO_Q4_HC_DOWN_WMMA_P20 / MAGNETO_Q4_HC_UP_WMMA_P20: T = 1..16 rows_exact INT8 WMMA decode / verify (knob block above).
// =====================================================================================================================
constexpr uint32_t kP20DnRowGroups = 4u;                               // 64 W_down rows (4 WMMA row tiles) per WG
constexpr uint32_t kP20DnSplits    = 16u;                              // K splits
constexpr uint32_t kP20DnSplitK    = 512u;                             // K per split = 4 x 128-wide quantization chunks
constexpr uint32_t kP20DnWgs       = kP20DnRowGroups * kP20DnSplits;  // 64 W_down WGs (one per CU)
constexpr uint32_t kP20UpCols      = 16u;                              // hidden columns per up WG (one WMMA row tile per stream)
constexpr uint32_t kP20UpWgs       = 2048u / kP20UpCols;               // 128 up WGs x 4 waves = 512 waves
static_assert(kP20DnSplits * kP20DnSplitK == 8192u, "P20 down split-K tiling covers K = hc * H");
static_assert(kP20DnSplits == kXwSplits, "P20 split partials live in the P13-W3 xw_layout_x part region");
static_assert(kP20MaxTokens * 16u == kThreads, "16 staging lanes per token row");
static_assert(kUpWaves == 4u, "one up wave per mHC stream");
// Stall windows: down p1 = (64 + 4 T) x 8 <= 1024 waves, reduce = T x 8 <= 128, up = 128 x 4 = 512: all far from 2048 * k +- 64.

// down p1: WG b < 64 = (row group rg = b >> 4, split sk = b & 15): W_down rows [64 rg, 64 rg + 64) x K [512 sk, 512 sk + 512).
//   Staging (256 threads = 16 tokens x 16 lanes): thread (tr = tid >> 4, gq = tid & 15) owns the 8 K elements gq * 8 of each
//   128-wide chunk c of token tr; amax over the 16 lanes of the (token, chunk) -> inv = 127 / amax, quant_i8_sym, scale amax / 127
//   (k_hc_norm_down_wmma_i8_bm64_w16's quantizer verbatim; token rows >= T are zero: q = 0, scale = 0, never stored).
//   Wave w = (row tile w & 3, chunk pair cp = w >> 2): A = 16 W_down rows (lane half h: bytes h * 64 + 16 u .. of the chunk), B = the
//   INT8 hn of token l_idx at the same bytes; 8 iu8 WMMAs per chunk (exact int32 dot, |dot| < 2^24 so float(dot) is exact), then
//   acc = fmaf(float(dot), chunk scale, acc) for chunk 2 cp then 2 cp + 1; the two chunk-pair halves merge as acc(cp 0) + acc(cp 1)
//   through LDS; F32 split partial -> part[(sk * T + t) * 256 + r].
// W_inj WG b >= 64 (only launched with inj): ib = b - 64 = (token t = ib >> 2, W_inj row ri = ib & 3): the legacy SIMT inj arithmetic
//   verbatim (k_hc_down_x_i8_wide_p18 / _vec16 / k_hc_norm_down_x_i8_t1_vec16: thread tid's dot8 chain over j = 0..3 at K chunks
//   (j * 256 + tid) * 8 from 0.0f over the F32 hn, wave32_sum, ascending-wave LDS merge, 2 * sigmoid_f32(sum / hc)) -> inj[t, ri].
// No atomics / counters; every early exit is block-uniform and precedes the first barrier. PRIV = 0: constant register indices only.
__global__ __launch_bounds__(kThreads) void k_hc_down_x_wmma_i8_p20(const float* __restrict__ hn,
                                                                     const int8_t* __restrict__ w_down_i8,
                                                                     const uint16_t* __restrict__ w_inj,
                                                                     float* __restrict__ part, float* __restrict__ inj,
                                                                     uint32_t T, uint32_t hc) {
    __shared__ uint2 s_q[4][kP20MaxTokens][17];  // 8,704 B: [chunk][token][8 B column group] (136 B rows: conflict-free)
    __shared__ float s_sc[4][kP20MaxTokens];     //   256 B: per-(chunk, token) scale
    __shared__ float s_mrg[4][8][32];            // 4,096 B: chunk-pair 1 accumulators [row tile][e][lane]
    __shared__ float s_inj[kWaves];              //    32 B: W_inj wave partials
    static_assert(sizeof(s_q) + sizeof(s_sc) + sizeof(s_mrg) + sizeof(s_inj) <= 32768u, "P20 down p1 LDS footprint");
    const uint32_t bx   = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid  = tid >> 5;

    if (bx >= kP20DnWgs) {  // block-uniform: one (token, W_inj row)
        const uint32_t ib = bx - kP20DnWgs;
        const uint32_t ti = ib >> 2;
        const uint32_t ri = ib & 3u;
        if (inj == nullptr || ti >= T) return;  // block-uniform, before the barrier
        uint4 wq[4];
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            wq[j] = *reinterpret_cast<const uint4*>(w_inj + uint64_t(ri) * 8192u + (j * 256u + tid) * 8u);
        }
        const float* xb  = hn + uint64_t(ti) * 8192u;
        float        acc = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t c  = (j * 256u + tid) * 8u;
            const float4   a0 = *reinterpret_cast<const float4*>(xb + c);
            const float4   a1 = *reinterpret_cast<const float4*>(xb + c + 4u);
            acc               = dot8(wq[j], a0, a1, acc);
        }
        const float a = wave32_sum(acc);
        if (lane == 0u) s_inj[wid] = a;
        q4_lds_barrier();
        if (tid == 0u) {
            float sum = s_inj[0];
#pragma unroll
            for (uint32_t w2 = 1u; w2 < kWaves; ++w2) sum += s_inj[w2];  // ascending-wave merge
            inj[uint64_t(ti) * hc + ri] = 2.0f * sigmoid_f32(sum / float(hc));
        }
        return;
    }

    const uint32_t rg    = bx >> 4;
    const uint32_t sk    = bx & 15u;
    const uint32_t tile  = wid & 3u;
    const uint32_t cp    = wid >> 2;  // chunk pair: chunks 2 cp, 2 cp + 1 of the split
    const uint32_t h_hlf = lane >> 4;
    const uint32_t l_idx = lane & 15u;
    const uint32_t kbase = sk * kP20DnSplitK;
    // Weights first (all 8 uint4 in flight under the hn staging below).
    const int8_t* wrow = w_down_i8 + uint64_t(rg * 64u + tile * 16u + l_idx) * 8192u + kbase + h_hlf * 64u;
    uint4         wa[4], wb[4];
#pragma unroll
    for (uint32_t u = 0u; u < 4u; ++u) {
        wa[u] = *reinterpret_cast<const uint4*>(wrow + (cp * 2u) * 128u + u * 16u);
        wb[u] = *reinterpret_cast<const uint4*>(wrow + (cp * 2u + 1u) * 128u + u * 16u);
    }

    {  // stage + quantize hn: per (token, 128-chunk) symmetric INT8 (the W16 prefill quantizer)
        const uint32_t gq = tid & 15u;
        const uint32_t tr = tid >> 4;
        const bool     ok = tr < T;
        float4         x0[4], x1[4];
#pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {  // all 8 float4 loads issued before the first quantization
            x0[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            x1[c] = x0[c];
            if (ok) {
                const float* xp = hn + uint64_t(tr) * 8192u + kbase + c * 128u + gq * 8u;
                x0[c]           = *reinterpret_cast<const float4*>(xp);
                x1[c]           = *reinterpret_cast<const float4*>(xp + 4u);
            }
        }
#pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            float mx = fmaxf(fmaxf(fabsf(x0[c].x), fabsf(x0[c].y)), fmaxf(fabsf(x0[c].z), fabsf(x0[c].w)));
            mx       = fmaxf(mx, fmaxf(fmaxf(fabsf(x1[c].x), fabsf(x1[c].y)), fmaxf(fabsf(x1[c].z), fabsf(x1[c].w))));
            mx       = group16_max_w16(mx);  // the 16 lanes of this (token, chunk)
            const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
            s_q[c][tr][gq]  = make_uint2(pack_i8x4_w16(x0[c].x, x0[c].y, x0[c].z, x0[c].w, inv),
                                         pack_i8x4_w16(x1[c].x, x1[c].y, x1[c].z, x1[c].w, inv));
            if (gq == 0u) s_sc[c][tr] = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 0.0f;
        }
    }
    q4_lds_barrier();

    v8f32 acc = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    auto  run = [&](const uint4 (&wv)[4], uint32_t c) __attribute__((always_inline)) {
        v8i32_w16 ci = v8i32_w16{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            ci = wmma_iu8_w16(make_uint2(wv[u].x, wv[u].y), s_q[c][l_idx][h_hlf * 8u + u * 2u], ci);
            ci = wmma_iu8_w16(make_uint2(wv[u].z, wv[u].w), s_q[c][l_idx][h_hlf * 8u + u * 2u + 1u], ci);
        }
        const float sc = s_sc[c][l_idx];
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) acc[e] = fmaf(static_cast<float>(ci[e]), sc, acc[e]);
    };
    run(wa, cp * 2u);
    run(wb, cp * 2u + 1u);

    if (cp == 1u) {
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) s_mrg[tile][e][lane] = acc[e];
    }
    q4_lds_barrier();
    if (cp == 0u && l_idx < T) {
        float4 o0, o1;
        o0.x = acc[0] + s_mrg[tile][0][lane];
        o0.y = acc[1] + s_mrg[tile][1][lane];
        o0.z = acc[2] + s_mrg[tile][2][lane];
        o0.w = acc[3] + s_mrg[tile][3][lane];
        o1.x = acc[4] + s_mrg[tile][4][lane];
        o1.y = acc[5] + s_mrg[tile][5][lane];
        o1.z = acc[6] + s_mrg[tile][6][lane];
        o1.w = acc[7] + s_mrg[tile][7][lane];
        float* dst = part + (uint64_t(sk) * T + l_idx) * 256u + rg * 64u + tile * 16u + h_hlf * 8u;
        *reinterpret_cast<float4*>(dst)      = o0;
        *reinterpret_cast<float4*>(dst + 4u) = o1;
    }
}

// down p2: block t = token t, thread r = low-rank row r. Ascending split sum (0, 1, ..., 15) -> dws = silu_f32((sum * w_down_s[r]) / hc)
// (the legacy decode epilogue expression).
__global__ __launch_bounds__(kThreads) void k_hc_down_reduce_p20(const float* __restrict__ part,
                                                                  const float* __restrict__ w_down_s,
                                                                  float* __restrict__ dws, uint32_t T, uint32_t hc) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t r = threadIdx.x;  // 256 low-rank rows
    float          p[kP20DnSplits];
#pragma unroll
    for (uint32_t sk = 0u; sk < kP20DnSplits; ++sk) p[sk] = part[(uint64_t(sk) * T + t) * 256u + r];  // all 16 loads in flight
    float sum = p[0];
#pragma unroll
    for (uint32_t sk = 1u; sk < kP20DnSplits; ++sk) sum += p[sk];
    dws[uint64_t(t) * 256u + r] = silu_f32((sum * w_down_s[r]) / float(hc));
}

// up + mix: WG b owns hidden columns [16 b, 16 b + 16) of all 4 streams; wave s = stream s (128 threads).
//   Prologue: the wave's W_up tile (A = 16 rows s * 2048 + 16 b + l_idx, lane half h: bytes h * 128 + 16 i, i = 0..7; 32 VGPRs), the
//   C-layout row scales w_up_s[s * 2048 + 16 b + 8 h + e] and the fold's hn values (thread (t, col): 2 tokens x 4 streams) are
//   issued first. dws [T, 256] -> INT8 per token row (k_hc_up_mix_wmma_i8_bm64_w16's quantizer: lane gq of the 16 per token owns
//   columns i * 64 + 4 gq .. + 3, i = 0..3; amax over the row -> inv = 127 / amax; scale amax / 127; rows >= T zero) in LDS.
//   16 iu8 WMMAs (one exact int32 chain over K = 256), u = float(dot) * (d_scale[t] * w_up_s[row]), sig = sigmoid_f32(u) -> LDS;
//   thread (t, col): acc = fmaf(sig[s][t][col], hn[t, s, col], acc) for s = 0..3, x[t, col] = f2bf_rne(acc / 4.0f).
__global__ __launch_bounds__(kUpThreads) void k_hc_up_mix_x_wmma_i8_p20(const float* __restrict__ hn,
                                                                         const float* __restrict__ dws,
                                                                         const int8_t* __restrict__ w_up_i8,
                                                                         const float* __restrict__ w_up_s,
                                                                         uint16_t* __restrict__ x_out, uint32_t T) {
    __shared__ __attribute__((aligned(16))) uint32_t s_dq[kP20MaxTokens][66];  // 4,224 B (264 B rows: 8 B aligned reads)
    __shared__ float s_dsc[kP20MaxTokens];                                    //    64 B
    __shared__ float s_sig[4][kP20MaxTokens][kP20UpCols + 1u];                // 1,088 B
    static_assert(sizeof(s_dq) + sizeof(s_dsc) + sizeof(s_sig) <= 32768u, "P20 up + mix LDS footprint");
    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t s     = tid >> 5;  // stream of this wave
    const uint32_t h_hlf = lane >> 4;
    const uint32_t l_idx = lane & 15u;
    const uint32_t d0    = blockIdx.x * kP20UpCols;
    const uint32_t gq    = tid & 15u;  // staging lane / fold column
    const uint32_t tr    = tid >> 4;   // staging / fold token (0..7; second pass + 8)

    const int8_t* wrow = w_up_i8 + uint64_t(s * 2048u + d0 + l_idx) * 256u + h_hlf * 128u;
    uint4         wv[8];
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) wv[i] = *reinterpret_cast<const uint4*>(wrow + i * 16u);
    const float* wsp = w_up_s + uint64_t(s) * 2048u + d0 + h_hlf * 8u;
    const float4 sa  = *reinterpret_cast<const float4*>(wsp);
    const float4 sb  = *reinterpret_cast<const float4*>(wsp + 4u);
    float        hv0[4], hv1[4];  // fold operands of tokens tr and tr + 8 (0 when the token is absent: never stored)
#pragma unroll
    for (uint32_t st = 0u; st < 4u; ++st) {
        hv0[st] = (tr < T) ? hn[(uint64_t(tr) * 4u + st) * 2048u + d0 + gq] : 0.0f;
        hv1[st] = (tr + 8u < T) ? hn[(uint64_t(tr + 8u) * 4u + st) * 2048u + d0 + gq] : 0.0f;
    }

#pragma unroll
    for (uint32_t pp = 0u; pp < 2u; ++pp) {  // stage + quantize dws: tokens tr, tr + 8
        const uint32_t tm = pp * 8u + tr;
        const bool     ok = tm < T;
        float4         a[4];
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            a[i] = ok ? *reinterpret_cast<const float4*>(dws + uint64_t(tm) * 256u + i * 64u + gq * 4u)
                      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        float mx = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(a[i].x), fabsf(a[i].y)), fmaxf(fabsf(a[i].z), fabsf(a[i].w))));
        }
        mx              = group16_max_w16(mx);
        const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) s_dq[tm][i * 16u + gq] = pack_i8x4_w16(a[i].x, a[i].y, a[i].z, a[i].w, inv);
        if (gq == 0u) s_dsc[tm] = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 0.0f;
    }
    q4_lds_barrier();

    v8i32_w16 c = v8i32_w16{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        c = wmma_iu8_w16(make_uint2(wv[i].x, wv[i].y), *reinterpret_cast<const uint2*>(&s_dq[l_idx][h_hlf * 32u + i * 4u]), c);
        c = wmma_iu8_w16(make_uint2(wv[i].z, wv[i].w), *reinterpret_cast<const uint2*>(&s_dq[l_idx][h_hlf * 32u + i * 4u + 2u]),
                         c);
    }
    const float dsc = s_dsc[l_idx];  // C lane (h, l_idx) = token l_idx, rows (hidden columns) 8 h + e
    s_sig[s][l_idx][h_hlf * 8u + 0u] = sigmoid_f32(static_cast<float>(c[0]) * (dsc * sa.x));
    s_sig[s][l_idx][h_hlf * 8u + 1u] = sigmoid_f32(static_cast<float>(c[1]) * (dsc * sa.y));
    s_sig[s][l_idx][h_hlf * 8u + 2u] = sigmoid_f32(static_cast<float>(c[2]) * (dsc * sa.z));
    s_sig[s][l_idx][h_hlf * 8u + 3u] = sigmoid_f32(static_cast<float>(c[3]) * (dsc * sa.w));
    s_sig[s][l_idx][h_hlf * 8u + 4u] = sigmoid_f32(static_cast<float>(c[4]) * (dsc * sb.x));
    s_sig[s][l_idx][h_hlf * 8u + 5u] = sigmoid_f32(static_cast<float>(c[5]) * (dsc * sb.y));
    s_sig[s][l_idx][h_hlf * 8u + 6u] = sigmoid_f32(static_cast<float>(c[6]) * (dsc * sb.z));
    s_sig[s][l_idx][h_hlf * 8u + 7u] = sigmoid_f32(static_cast<float>(c[7]) * (dsc * sb.w));
    q4_lds_barrier();

    if (tr < T) {
        float acc = 0.0f;
#pragma unroll
        for (uint32_t st = 0u; st < 4u; ++st) acc = fmaf(s_sig[st][tr][gq], hv0[st], acc);
        x_out[uint64_t(tr) * 2048u + d0 + gq] = f2bf_rne(acc / 4.0f);
    }
    if (tr + 8u < T) {
        float acc = 0.0f;
#pragma unroll
        for (uint32_t st = 0u; st < 4u; ++st) acc = fmaf(s_sig[st][tr + 8u][gq], hv1[st], acc);
        x_out[uint64_t(tr + 8u) * 2048u + d0 + gq] = f2bf_rne(acc / 4.0f);
    }
}

// True when a legacy SIMT decode dispatch is explicitly requested: an opt-in (default-off) legacy decode knob is on -- DEC_W15, DEC_W12,
// UP_P18 (env or override) -- or a test override pins any legacy decode-dispatch knob (DEC_W10 / DEC_W12 / DEC_W15 / DOWN_P18 / UP_P18
// override >= 0, either value: that caller is A/B-ing / counting the legacy kernels). Production never sets the overrides, so with the
// default env this is false. DOWN_P18 and DEC_W10 are default-on knobs: only their explicit overrides count, never their defaults.
bool hc_p20_legacy_decode_pinned() noexcept {
    if (hc_dec_w15_on() || hc_dec_w12_on() || hc_up_p18_on()) return true;
    return g_hc_dec_w10_override.load(std::memory_order_relaxed) >= 0 ||
           g_hc_dec_w12_override.load(std::memory_order_relaxed) >= 0 ||
           g_hc_dec_w15_override.load(std::memory_order_relaxed) >= 0 ||
           g_hc_down_p18_override.load(std::memory_order_relaxed) >= 0 ||
           g_hc_up_p18_override.load(std::memory_order_relaxed) >= 0 ||
           g_mhc_dec_occ_p21_override.load(std::memory_order_relaxed) >= 0;  // [P21] A/B of the P18 / W10 slots
    // [P22] deliberately NOT listed: k_hc_down_x_i8_wide_p22 is bit-identical to the wide_vec16<4u> slot it replaces, so a
    // MAGNETO_Q4_MHC_DEC_FAST_P22 override never needs to pin P20 off (and a P22 pin in main() cannot perturb the P20 tests).
}

// Shared P20 gate: T in 1..16, production geometry, none of the explicitly opted-in experimental decode paths on (WMMA_EXACT modes,
// MT_WMMA, DEC_WMMA_P17, DU_64WG_P17), no explicitly requested legacy decode dispatch (hc_p20_legacy_decode_pinned), and the legacy
// default vec16 / mtile / mt_opt knobs on (a test or user that switches one of them off asked for the legacy kernels). Pure function of
// the cached knobs / test overrides + T (HipGraph-invariant).
bool hc_p20_common(const HcWeights& w, uint32_t T) noexcept {
    if (T == 0u || T > kP20MaxTokens) return false;
    if (w.hc != 4u || w.hidden != 2048u || w.lowrank != 256u) return false;
    if (hc_wmma_exact_on() || hc_mt_wmma_on() || hc_dec_wmma_p17_on() || hc_du64_on()) return false;
    if (hc_p20_legacy_decode_pinned()) return false;
    return hc_t1_vec16_enabled() && hc_x_mtile_enabled() && hc_mt_opt_on();
}

bool hc_p20_down_applies(const HcWeights& w, uint32_t T, bool with_inj) noexcept {
    if (!hc_down_wmma_p20_on() || !hc_p20_common(w, T)) return false;
    constexpr uint64_t K = 8192u, R = 256u;
    if (!fits(w.w_down_i8, R * K) || !aligned16(w.w_down_i8) || !fits(w.w_down_s, R * 4u)) return false;
    if (with_inj && (!fits(w.w_inj, 4u * K * 2u) || !aligned16(w.w_inj))) return false;
    return true;
}

bool hc_p20_up_applies(const HcWeights& w, uint32_t T) noexcept {
    if (!hc_up_wmma_p20_on() || !hc_p20_common(w, T)) return false;
    constexpr uint64_t K = 8192u, R = 256u;
    return fits(w.w_up_i8, K * R) && aligned16(w.w_up_i8) && fits(w.w_up_s, K * 4u) && aligned16(w.w_up_s);
}

float* hc_p20_down_scratch(const HcWeights& w, const DeviceView& workspace, uint32_t T, bool with_inj) noexcept {
    if (!hc_p20_down_applies(w, T, with_inj) || workspace.dev_ptr == nullptr || !aligned16(workspace)) return nullptr;
    const XwLayout xl = xw_layout_x(T, 2048u, 4u, 256u);
    if (!fits(workspace, xl.part + xw_part_bytes(T, 256u))) return nullptr;
    return reinterpret_cast<float*>(static_cast<uint8_t*>(workspace.dev_ptr) + xl.part);
}

bool hc_p20_down_try(hipStream_t st, const float* hn, const HcWeights& w, float* dws, float* inj, uint32_t T, uint32_t K,
                     float* part) {
    if (part == nullptr || K != 8192u || !hc_p20_down_applies(w, T, inj != nullptr)) return false;
    if (((reinterpret_cast<uintptr_t>(hn) | reinterpret_cast<uintptr_t>(part)) & 15u) != 0u) return false;
    const auto*    wdi  = static_cast<const int8_t*>(w.w_down_i8.dev_ptr);
    const auto*    wds  = static_cast<const float*>(w.w_down_s.dev_ptr);
    const auto*    wip  = (inj != nullptr) ? static_cast<const uint16_t*>(w.w_inj.dev_ptr) : nullptr;
    const uint32_t grid = kP20DnWgs + (inj != nullptr ? 4u * T : 0u);  // fixed per (T, inj): HipGraph-invariant
    hipLaunchKernelGGL(k_hc_down_x_wmma_i8_p20, dim3(grid), dim3(kThreads), 0, st, hn, wdi, wip, part, inj, T, w.hc);
    hipLaunchKernelGGL(k_hc_down_reduce_p20, dim3(T), dim3(kThreads), 0, st, static_cast<const float*>(part), wds, dws, T,
                       w.hc);
    g_hc_down_wmma_p20_launches.fetch_add(1u, std::memory_order_relaxed);
    return true;
}

bool hc_p20_up_try(hipStream_t st, const float* hn, const float* dws, const HcWeights& w, uint16_t* x_out, uint32_t T) {
    if (!hc_p20_up_applies(w, T)) return false;
    if ((reinterpret_cast<uintptr_t>(dws) & 15u) != 0u) return false;
    hipLaunchKernelGGL(k_hc_up_mix_x_wmma_i8_p20, dim3(kP20UpWgs), dim3(kUpThreads), 0, st, hn, dws,
                       static_cast<const int8_t*>(w.w_up_i8.dev_ptr), static_cast<const float*>(w.w_up_s.dev_ptr), x_out, T);
    g_hc_up_wmma_p20_launches.fetch_add(1u, std::memory_order_relaxed);
    return true;
}

// =====================================================================================================================
// [P24] MAGNETO_Q4_MHC_DEC_I8_P24 (default 1; exactly "0" disables = the P23 FP32 SIMT decode dispatch byte for byte; read once,
// set_mhc_dec_i8_p24_override wins; see qwen4_mhc.hpp): Class X decode / verify down + up + mix on INT8 integer dots.
//   The legacy SIMT kernels (k_hc_down_x_i8_wide_vec16<4u> / _p18 / _p22, k_hc_up_mix_x_i8_rd16_vec16_w10 ...) unpack every INT8
//   weight to F32 and run scalar F32 FMAs (~15 % of decode). P24 quantizes the F32 ACTIVATIONS per (token, 128-wide K chunk) to
//   symmetric INT8 with the ONE helper below and runs exact integer dots: v_dot4_i32_iu8 (hc_sdot4, signed x signed) at T = 1 and
//   iu8 WMMA (wmma_iu8_w16: a_sign = b_sign = true) at T = 2..16. A chunk dot is an exact int32 (|dot| <= 128 * 127 * 127 < 2^24, so
//   float(dot) is exact) whatever the lane / WMMA split, and the chunks are folded in strictly ascending order with the same fmaf:
//     down: acc = 0; acc = fmaf(float(dot_c), sc_c, acc) for c = 0..63; dws = silu_f32((acc * w_down_s[r]) / 4)
//     up  : a = fmaf(float(dot_1), sc_1, float(dot_0) * sc_0); sig = sigmoid_f32(a * w_up_s[row]);
//           x = f2bf_rne(fmaf(sig_3, hn_3, fmaf(sig_2, hn_2, fmaf(sig_1, hn_1, fmaf(sig_0, hn_0, 0))))) / 4)
//   => every output of a T-row call is bit-identical to the T = 1 call of that row (rows_exact). W_inj keeps the legacy F32 dot8
//   arithmetic verbatim on its own 4 * T workgroups (inj is 0-bit-diff vs the knob off).
//   Quantizer: amax = max |v| (fmaxf from 0.0f: exact, so the 16-lane (T = 1) / 8-lane (WMMA) partial grouping cannot change it),
//   sc = amax / 127, q = clamp(rn(v * (127 / amax)), -127, 127), amax == 0 -> sc = 0, q = 0. (v * (127 / amax) rather than v / sc:
//   the per-element IEEE divide is ~10 VALU and every down WG re-quantizes the whole hn -- the identical expression on both paths is
//   what rows_exact needs.)
// No atomics / counters on the device, no workspace beyond hn / dws: HipGraph-invariant. Every early exit is block-uniform and precedes
// the first barrier; LDS-only barriers; every register array is indexed by unrolled constants (PRIV = 0).
// =====================================================================================================================
constexpr uint32_t kP24MaxTokens  = 16u;
constexpr uint32_t kP24K          = 8192u;                         // hc * H
constexpr uint32_t kP24Chunks     = kP24K / 128u;                  // 64 128-wide K chunks
constexpr uint32_t kP24DnRows     = 4u;                            // W_down rows per down workgroup
constexpr uint32_t kP24DnWgs      = 256u / kP24DnRows;             // 64 W_down workgroups (lowrank == 256)
constexpr uint32_t kP24StepChunks = kWaves;                        // WMMA down: one chunk per wave per step
constexpr uint32_t kP24Steps      = kP24Chunks / kP24StepChunks;   // 8
constexpr uint32_t kP24UpCols     = 32u;                           // up + mix hidden columns per workgroup
constexpr uint32_t kP24UpWgs      = 2048u / kP24UpCols;            // 64
static_assert(kP24MaxTokens == kXTokens, "P24 covers one Class X token group");
static_assert(kP24Steps * kP24StepChunks == kP24Chunks && kThreads == 256u, "P24 down: 8 steps x 8 waves x 128-wide chunks");
static_assert(kP24DnRows * kP24MaxTokens <= kThreads, "P24 WMMA down: one fold thread per (row, token)");

std::atomic<int>      g_mhc_dec_i8_p24_override{-1};
std::atomic<uint64_t> g_mhc_dec_i8_p24_down_launches{0u};
std::atomic<uint64_t> g_mhc_dec_i8_p24_up_launches{0u};

bool hc_dec_i8_p24_env() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_MHC_DEC_I8_P24");
        return e != nullptr && e[0] != '\0' && std::string_view(e) != "0";
    }();
    return enabled;
}

bool hc_dec_i8_p24_on() noexcept {
    const int ov = g_mhc_dec_i8_p24_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return hc_dec_i8_p24_env();
}

// ---- the ONE P24 activation quantizer / fold / epilogue (shared by the T = 1 sdot4 and the T = 2..16 WMMA kernels) ----
__device__ __forceinline__ float hc_p24_amax4(float4 v, float m) {
    m = fmaxf(m, fabsf(v.x));
    m = fmaxf(m, fabsf(v.y));
    m = fmaxf(m, fabsf(v.z));
    return fmaxf(m, fabsf(v.w));
}
__device__ __forceinline__ float    hc_p24_scale(float amax) { return (amax > 0.0f) ? (amax / 127.0f) : 0.0f; }
__device__ __forceinline__ float    hc_p24_inv(float amax) { return (amax > 0.0f) ? (127.0f / amax) : 0.0f; }
__device__ __forceinline__ uint32_t hc_p24_q8(float v, float inv) { return static_cast<uint32_t>(quant_i8_sym(v * inv)) & 0xFFu; }
__device__ __forceinline__ uint32_t hc_p24_pack4(float4 v, float inv) {
    return hc_p24_q8(v.x, inv) | (hc_p24_q8(v.y, inv) << 8) | (hc_p24_q8(v.z, inv) << 16) | (hc_p24_q8(v.w, inv) << 24);
}
__device__ __forceinline__ float hc_p24_fold(int32_t dot, float sc, float acc) {
    return fmaf(static_cast<float>(dot), sc, acc);
}
__device__ __forceinline__ float hc_p24_down_out(float acc, float ws) { return silu_f32((acc * ws) / 4.0f); }
__device__ __forceinline__ float hc_p24_up_gate(int32_t dot0, float sc0, int32_t dot1, float sc1, float ws) {
    const float a = fmaf(static_cast<float>(dot1), sc1, static_cast<float>(dot0) * sc0);
    return sigmoid_f32(a * ws);
}
__device__ __forceinline__ int32_t hc_p24_sdot16(uint4 w, uint4 q) {
    int32_t d = hc_sdot4(w.x, q.x, 0);
    d         = hc_sdot4(w.y, q.y, d);
    d         = hc_sdot4(w.z, q.z, d);
    return hc_sdot4(w.w, q.w, d);
}
__device__ __forceinline__ int32_t hc_p24_isum8(int32_t d) {  // exact int32 sum over the 8 lanes of an aligned 8-lane group
    d += __shfl_xor(d, 1, 32);
    d += __shfl_xor(d, 2, 32);
    return d + __shfl_xor(d, 4, 32);
}

// W_inj workgroup: ONE (token ti, W_inj row ri), the legacy SIMT inj arithmetic verbatim (k_hc_down_x_i8_wide_p18's W_inj WG /
// k_hc_down_x_wmma_i8_p20's WG b >= 64): thread tid's dot8 chain over j = 0..3 at K chunks (j * 256 + tid) * 8 from 0.0f over the F32
// hn, wave32_sum, ascending-wave LDS merge, 2 * sigmoid_f32(sum / hc) with hc == 4. Block-uniform call (one LDS-only barrier inside).
__device__ __forceinline__ void hc_p24_inj_wg(const float* __restrict__ hn, const uint16_t* __restrict__ w_inj,
                                              float* __restrict__ inj, float (&s_inj)[kWaves], uint32_t ti, uint32_t ri) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid  = tid >> 5;
    uint4          wq[4];
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        wq[j] = *reinterpret_cast<const uint4*>(w_inj + uint64_t(ri) * kP24K + (j * 256u + tid) * 8u);
    }
    const float* xb  = hn + uint64_t(ti) * kP24K;
    float        acc = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t c  = (j * 256u + tid) * 8u;
        const float4   a0 = *reinterpret_cast<const float4*>(xb + c);
        const float4   a1 = *reinterpret_cast<const float4*>(xb + c + 4u);
        acc               = dot8(wq[j], a0, a1, acc);
    }
    const float a = wave32_sum(acc);
    if (lane == 0u) s_inj[wid] = a;
    q4_lds_barrier();
    if (tid == 0u) {
        float sum = s_inj[0];
#pragma unroll
        for (uint32_t w2 = 1u; w2 < kWaves; ++w2) sum += s_inj[w2];  // ascending-wave merge
        inj[uint64_t(ti) * 4u + ri] = 2.0f * sigmoid_f32(sum / float(4u));
    }
}

// T == 1 down: grid kP24DnWgs (+ 4 W_inj WGs with inj), block 256. W_down WG b: rows 4 b .. 4 b + 3. Thread (grp = tid >> 3, gq = tid & 7)
// owns elements gq * 16 .. + 15 of chunks c = grp and 32 + grp: 4 float4 of hn -> amax (xor 1, 2, 4 = the chunk's 8 lanes) -> one
// uint4 of INT8 -> 4 sdot4 per row against ONE uint4 of each W_down row (all 8 weight uint4 issued first) -> exact int32 chunk dot
// (xor 1, 2, 4) -> LDS. One LDS-only barrier, then threads 0..3 fold their row's 64 chunks in ascending order. 1,312 B LDS.
__global__ __launch_bounds__(kThreads) void k_hc_down_x_i8_sdot4_t1_p24(const float* __restrict__ hn,
                                                                          const int8_t* __restrict__ w_down_i8,
                                                                          const float* __restrict__ w_down_s,
                                                                          const uint16_t* __restrict__ w_inj,
                                                                          float* __restrict__ dws, float* __restrict__ inj) {
    __shared__ int32_t s_dot[kP24DnRows][kP24Chunks];  // 1,024 B
    __shared__ float   s_sc[kP24Chunks];               //   256 B
    __shared__ float   s_inj[kWaves];                  //    32 B
    const uint32_t     bx  = blockIdx.x;
    const uint32_t     tid = threadIdx.x;
    if (bx >= kP24DnWgs) {  // block-uniform: W_inj row bx - 64 of token 0
        const uint32_t ri = bx - kP24DnWgs;
        if (inj == nullptr || ri >= 4u) return;  // block-uniform, before the barrier
        hc_p24_inj_wg(hn, w_inj, inj, s_inj, 0u, ri);
        return;
    }
    const uint32_t grp = tid >> 3;  // chunk it * 32 + grp
    const uint32_t gq  = tid & 7u;  // elements gq * 16 .. + 15 of the chunk
    const uint32_t r0  = bx * kP24DnRows;
    uint4          wv[2][kP24DnRows];
#pragma unroll
    for (uint32_t it = 0u; it < 2u; ++it) {
#pragma unroll
        for (uint32_t row = 0u; row < kP24DnRows; ++row) {
            wv[it][row] = *reinterpret_cast<const uint4*>(w_down_i8 + uint64_t(r0 + row) * kP24K + (it * 32u + grp) * 128u +
                                                          gq * 16u);
        }
    }
#pragma unroll
    for (uint32_t it = 0u; it < 2u; ++it) {
        const uint32_t c  = it * 32u + grp;
        const float*   xp = hn + c * 128u + gq * 16u;
        const float4   x0 = *reinterpret_cast<const float4*>(xp);
        const float4   x1 = *reinterpret_cast<const float4*>(xp + 4u);
        const float4   x2 = *reinterpret_cast<const float4*>(xp + 8u);
        const float4   x3 = *reinterpret_cast<const float4*>(xp + 12u);
        float          mx = hc_p24_amax4(x3, hc_p24_amax4(x2, hc_p24_amax4(x1, hc_p24_amax4(x0, 0.0f))));
        mx                = fmaxf(mx, __shfl_xor(mx, 1, 32));
        mx                = fmaxf(mx, __shfl_xor(mx, 2, 32));
        mx                = fmaxf(mx, __shfl_xor(mx, 4, 32));
        const float inv   = hc_p24_inv(mx);
        const uint4 qv    = make_uint4(hc_p24_pack4(x0, inv), hc_p24_pack4(x1, inv), hc_p24_pack4(x2, inv), hc_p24_pack4(x3, inv));
#pragma unroll
        for (uint32_t row = 0u; row < kP24DnRows; ++row) {
            const int32_t d = hc_p24_isum8(hc_p24_sdot16(wv[it][row], qv));
            if (gq == 0u) s_dot[row][c] = d;
        }
        if (gq == 0u) s_sc[c] = hc_p24_scale(mx);
    }
    q4_lds_barrier();
    if (tid < kP24DnRows) {
        float acc = 0.0f;
#pragma unroll 8
        for (uint32_t c = 0u; c < kP24Chunks; ++c) acc = hc_p24_fold(s_dot[tid][c], s_sc[c], acc);  // ascending chunks
        dws[r0 + tid] = hc_p24_down_out(acc, w_down_s[r0 + tid]);
    }
}

// T = 2..16 down: grid kP24DnWgs (+ 4 T W_inj WGs (token ib >> 2, row ib & 3) with inj), block 256 = 8 waves, W_down read ONCE for
// all T tokens. W_down WG b: rows 4 b .. 4 b + 3 = the A rows l_idx < 4 of a 16-row iu8 WMMA tile (A rows 4..15 are zero lanes); B
// = the T (<= 16) INT8 token columns. 8 steps of 8 chunks: (1) stage: the T x 8 (token, chunk) units of the step are spread over the
// 16 half-waves (unit = token 2 round + (wid >> 2), chunk (tid >> 4) & 7; ceil(T / 2) rounds): 8 hn elements per lane -> amax over the
// chunk's 16 lanes -> INT8 into s_q[chunk][token], the scale into s_sc[step & 1][chunk][token]; barrier; (2) wave w: 8 iu8 WMMAs of
// chunk 8 step + w (its W_down fragment prefetched one step ahead) -> exact int32 C (lane h = 0: rows e = 0..3 of token l_idx) ->
// s_dot[w]; barrier; (3) threads 0..63 (row tid >> 4 & 3, token tid & 15) fold the 8 chunks of the step in ascending order. The next
// step's staging overwrites s_q only after barrier (2) and writes the OTHER s_sc buffer, and its WMMAs write s_dot only after its
// barrier (1), which the fold threads reach after their fold: no LDS hazard with two barriers per step. 20,512 B LDS.
__global__ __launch_bounds__(kThreads) void k_hc_down_x_i8_wmma_p24(const float* __restrict__ hn,
                                                                      const int8_t* __restrict__ w_down_i8,
                                                                      const float* __restrict__ w_down_s,
                                                                      const uint16_t* __restrict__ w_inj,
                                                                      float* __restrict__ dws, float* __restrict__ inj,
                                                                      uint32_t T) {
    __shared__ uint2   s_q[kP24StepChunks][kP24MaxTokens][17];         // 17,408 B (136 B rows: conflict-free 8 B column reads)
    __shared__ float   s_sc[2][kP24StepChunks][kP24MaxTokens];         //  1,024 B
    __shared__ int32_t s_dot[kP24StepChunks][kP24DnRows][kP24MaxTokens];  //  2,048 B
    __shared__ float   s_inj[kWaves];                                  //     32 B
    static_assert(sizeof(s_q) + sizeof(s_sc) + sizeof(s_dot) + sizeof(s_inj) <= 32768u, "P24 WMMA down LDS footprint");
    const uint32_t bx   = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid  = tid >> 5;
    if (bx >= kP24DnWgs) {  // block-uniform: one (token, W_inj row)
        const uint32_t ib = bx - kP24DnWgs;
        const uint32_t ti = ib >> 2;
        if (inj == nullptr || ti >= T) return;  // block-uniform, before the barrier
        hc_p24_inj_wg(hn, w_inj, inj, s_inj, ti, ib & 3u);
        return;
    }
    const uint32_t h_hlf   = lane >> 4;
    const uint32_t l_idx   = lane & 15u;
    const uint32_t r0      = bx * kP24DnRows;
    const bool     wrow_ok = l_idx < kP24DnRows;
    // A operand: W_down row r0 + l_idx (l_idx < 4), lane half h: bytes c * 128 + h * 64 + 16 u (u = 0..3) of the row.
    const int8_t*  wrow    = w_down_i8 + uint64_t(r0 + (wrow_ok ? l_idx : 0u)) * kP24K + h_hlf * 64u;
    const uint4    z4      = make_uint4(0u, 0u, 0u, 0u);
    // Staging: lane gq of half-wave (tid >> 4) owns elements gq * 8 .. + 7 of chunk sw of token 2 round + st_hi.
    const uint32_t gq      = tid & 15u;
    const uint32_t sw      = (tid >> 4) & 7u;
    const uint32_t st_hi   = wid >> 2;
    const uint32_t nround  = (T + 1u) >> 1;  // 1..8, block-uniform
    // Fold: threads 0..63 (waves 0 and 1) own (row fe, token ft).
    const bool     folder  = tid < kP24DnRows * kP24MaxTokens;
    const uint32_t fe      = (tid >> 4) & 3u;
    const uint32_t ft      = tid & 15u;
    float          facc    = 0.0f;

    uint4 wcur[4];
#pragma unroll
    for (uint32_t u = 0u; u < 4u; ++u) wcur[u] = wrow_ok ? *reinterpret_cast<const uint4*>(wrow + wid * 128u + u * 16u) : z4;

#pragma unroll 1
    for (uint32_t step = 0u; step < kP24Steps; ++step) {
        const uint32_t p = step & 1u;
        // ---- (1) stage + quantize the step's (token, chunk) units ----
#pragma unroll 1
        for (uint32_t round = 0u; round < nround; ++round) {
            const uint32_t t  = round * 2u + st_hi;  // wave-uniform, <= 15
            const uint32_t cs = step * kP24StepChunks + sw;
            float4         x0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4         x1 = x0;
            if (t < T) {  // wave-uniform
                const float* xp = hn + uint64_t(t) * kP24K + cs * 128u + gq * 8u;
                x0              = *reinterpret_cast<const float4*>(xp);
                x1              = *reinterpret_cast<const float4*>(xp + 4u);
            }
            const float mx  = group16_max_w16(hc_p24_amax4(x1, hc_p24_amax4(x0, 0.0f)));  // the chunk's 16 lanes
            const float inv = hc_p24_inv(mx);
            s_q[sw][t][gq]  = make_uint2(hc_p24_pack4(x0, inv), hc_p24_pack4(x1, inv));
            if (gq == 0u) s_sc[p][sw][t] = hc_p24_scale(mx);
        }
        q4_lds_barrier();
        // ---- (2) wave wid: chunk 8 step + wid, exact int32 dots of rows r0 .. r0 + 3 x the 16 token columns ----
        v8i32_w16 ci = v8i32_w16{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            ci = wmma_iu8_w16(make_uint2(wcur[u].x, wcur[u].y), s_q[wid][l_idx][h_hlf * 8u + u * 2u], ci);
            ci = wmma_iu8_w16(make_uint2(wcur[u].z, wcur[u].w), s_q[wid][l_idx][h_hlf * 8u + u * 2u + 1u], ci);
        }
        if (h_hlf == 0u) {  // C lane (0, l_idx): token l_idx, rows 0..7 (rows 4..7 are the zero A lanes)
#pragma unroll
            for (uint32_t e = 0u; e < kP24DnRows; ++e) s_dot[wid][e][l_idx] = ci[e];
        }
        if (step + 1u < kP24Steps) {  // block-uniform: next step's W_down fragment under the barrier / fold / staging
            const uint32_t cn = (step + 1u) * kP24StepChunks + wid;
#pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                wcur[u] = wrow_ok ? *reinterpret_cast<const uint4*>(wrow + cn * 128u + u * 16u) : z4;
            }
        }
        q4_lds_barrier();
        // ---- (3) ascending-chunk fold of the step ----
        if (folder && ft < T) {  // waves 0, 1; padded token lanes (ft >= T) never read the unstaged s_sc / s_dot columns
#pragma unroll
            for (uint32_t w2 = 0u; w2 < kP24StepChunks; ++w2) facc = hc_p24_fold(s_dot[w2][fe][ft], s_sc[p][w2][ft], facc);
        }
    }
    if (folder && ft < T) dws[uint64_t(ft) * 256u + r0 + fe] = hc_p24_down_out(facc, w_down_s[r0 + fe]);
}

// T == 1 up + mix: grid kP24UpWgs, block 256 = 16 half-waves, half-wave hw -> hidden columns d0 = 32 b + 2 hw, d0 + 1. No LDS, no
// barrier. Half-wave lane gq owns dws elements gq * 16 .. + 15 (lanes 0..7: chunk 0, 8..15: chunk 1): 4 float4 -> amax (xor 1, 2, 4 =
// the chunk's 8 lanes) -> one uint4 of INT8 (the scale of chunk 1 reaches lanes 0..7 through xor 8). Per (column, stream): ONE uint4
// of the W_up row at byte gq * 16 (all 8 issued first) -> 4 sdot4 -> exact int32 over the chunk's 8 lanes -> lane gq == 0 holds dot_0,
// xor 8 brings dot_1 -> gate -> the ascending-stream mix fmaf chain from 0.0f -> x.
__global__ __launch_bounds__(kThreads) void k_hc_up_mix_x_i8_sdot4_t1_p24(const float* __restrict__ hn,
                                                                            const float* __restrict__ dws,
                                                                            const int8_t* __restrict__ w_up_i8,
                                                                            const float* __restrict__ w_up_s,
                                                                            uint16_t* __restrict__ x_out) {
    const uint32_t tid = threadIdx.x;
    const uint32_t gq  = tid & 15u;
    const uint32_t d0  = blockIdx.x * kP24UpCols + (tid >> 4) * 2u;
    uint4          wv[2][4];
    float          hv[2][4], ws[2][4];
#pragma unroll
    for (uint32_t dd = 0u; dd < 2u; ++dd) {
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            wv[dd][s] = *reinterpret_cast<const uint4*>(w_up_i8 + uint64_t(s * 2048u + d0 + dd) * 256u + gq * 16u);
        }
    }
#pragma unroll
    for (uint32_t dd = 0u; dd < 2u; ++dd) {
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            hv[dd][s] = hn[s * 2048u + d0 + dd];
            ws[dd][s] = w_up_s[s * 2048u + d0 + dd];
        }
    }
    const float* xp  = dws + gq * 16u;
    const float4 x0  = *reinterpret_cast<const float4*>(xp);
    const float4 x1  = *reinterpret_cast<const float4*>(xp + 4u);
    const float4 x2  = *reinterpret_cast<const float4*>(xp + 8u);
    const float4 x3  = *reinterpret_cast<const float4*>(xp + 12u);
    float        mx  = hc_p24_amax4(x3, hc_p24_amax4(x2, hc_p24_amax4(x1, hc_p24_amax4(x0, 0.0f))));
    mx               = fmaxf(mx, __shfl_xor(mx, 1, 32));
    mx               = fmaxf(mx, __shfl_xor(mx, 2, 32));
    mx               = fmaxf(mx, __shfl_xor(mx, 4, 32));
    const float inv  = hc_p24_inv(mx);
    const float sc   = hc_p24_scale(mx);           // lanes 0..7: sc_0, lanes 8..15: sc_1
    const float sc_x = __shfl_xor(sc, 8, 32);      // lanes 0..7: sc_1
    const uint4 qv   = make_uint4(hc_p24_pack4(x0, inv), hc_p24_pack4(x1, inv), hc_p24_pack4(x2, inv), hc_p24_pack4(x3, inv));
#pragma unroll
    for (uint32_t dd = 0u; dd < 2u; ++dd) {
        float sum = 0.0f;
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const int32_t dot   = hc_p24_isum8(hc_p24_sdot16(wv[dd][s], qv));  // lanes 0..7: dot_0, 8..15: dot_1
            const int32_t dot_x = __shfl_xor(dot, 8, 32);                       // lanes 0..7: dot_1
            const float   sig   = hc_p24_up_gate(dot, sc, dot_x, sc_x, ws[dd][s]);  // meaningful on lanes 0..7
            sum                 = fmaf(sig, hv[dd][s], sum);
        }
        if (gq == 0u) x_out[d0 + dd] = f2bf_rne(sum / 4.0f);
    }
}

// T = 2..16 up + mix LDS: the dws staging of ONE 128-wide chunk, aliased with the stream-mix exchange (4,096 B).
struct HcP24UpStage {
    uint2 dq[kP24MaxTokens][17];  // 2,176 B: [token][8 B column group] (136 B rows: conflict-free 8 B column reads)
    float dsc[kP24MaxTokens];     //    64 B
};
union HcP24UpLds {
    HcP24UpStage q;
    float        mix[2][kP24MaxTokens][kP24UpCols];  // 4,096 B
};
static_assert(sizeof(HcP24UpLds) <= 4096u, "P24 WMMA up + mix LDS footprint");

// T = 2..16 up + mix: grid kP24UpWgs, block 256 = 8 waves, WG b -> hidden columns d0 = 32 b .. d0 + 31. Wave w = (stream s = w >> 1,
// column tile c_sub = 16 (w & 1)): A = W_up rows s * 2048 + d0 + c_sub + l_idx (lane half h: bytes c * 128 + h * 64 + 16 u; both chunks
// preloaded, 32 VGPRs), B = the INT8 dws token columns. dws is staged one 128-wide chunk at a time (thread (tr = tid >> 4, gq): token
// tr, elements gq * 8 .. + 7; amax over the chunk's 16 lanes), 8 iu8 WMMAs per chunk -> dot_0, dot_1 (C lane (h, l_idx): token l_idx,
// hidden columns d0 + c_sub + 8 h + e); gate; then the stream mix in ascending s through LDS: s = 0 stores fmaf(sig_0, hn_0, 0) and s = 1
// stores sig_1; barrier; s = 2 forms fmaf(sig_2, hn_2, fmaf(sig_1, hn_1, sum_0)); barrier; s = 3 adds fmaf(sig_3, hn_3, .) and stores x
// (one uint4 of 8 BF16 per lane when x16, else 8 BF16 stores; bf_pack2 is f2bf_rne). <= 4 KiB LDS, 6 LDS-only barriers.
__global__ __launch_bounds__(kThreads) void k_hc_up_mix_x_i8_wmma_p24(const float* __restrict__ hn,
                                                                        const float* __restrict__ dws,
                                                                        const int8_t* __restrict__ w_up_i8,
                                                                        const float* __restrict__ w_up_s,
                                                                        uint16_t* __restrict__ x_out, uint32_t T, uint32_t x16) {
    __shared__ HcP24UpLds sh;
    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t wid    = tid >> 5;
    const uint32_t s      = wid >> 1;           // stream of this wave
    const uint32_t c_sub  = (wid & 1u) * 16u;   // column tile of this wave
    const uint32_t h_hlf  = lane >> 4;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t d0     = blockIdx.x * kP24UpCols;
    const uint32_t col    = c_sub + h_hlf * 8u;  // first of this lane's 8 C columns within the WG
    const uint32_t dc     = d0 + col;
    const bool     tok_ok = l_idx < T;
    const uint32_t gq     = tid & 15u;  // staging: elements gq * 8 .. + 7 of the chunk
    const uint32_t tr     = tid >> 4;   // staging: token

    const int8_t* wrow = w_up_i8 + uint64_t(s * 2048u + d0 + c_sub + l_idx) * 256u + h_hlf * 64u;
    uint4         wv0[4], wv1[4];
#pragma unroll
    for (uint32_t u = 0u; u < 4u; ++u) {
        wv0[u] = *reinterpret_cast<const uint4*>(wrow + u * 16u);
        wv1[u] = *reinterpret_cast<const uint4*>(wrow + 128u + u * 16u);
    }
    float ws[8], hv[8], hp[8];
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) ws[e] = w_up_s[s * 2048u + dc + e];
    {
        float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), a1 = a0, b0 = a0, b1 = a0;
        if (tok_ok) {
            const float* hrow = hn + (uint64_t(l_idx) * 4u + s) * 2048u + dc;
            a0                = *reinterpret_cast<const float4*>(hrow);
            a1                = *reinterpret_cast<const float4*>(hrow + 4u);
            if (s == 2u) {  // wave-uniform: s = 2 also folds stream 1's term
                const float* prow = hn + (uint64_t(l_idx) * 4u + 1u) * 2048u + dc;
                b0                = *reinterpret_cast<const float4*>(prow);
                b1                = *reinterpret_cast<const float4*>(prow + 4u);
            }
        }
        hv[0] = a0.x; hv[1] = a0.y; hv[2] = a0.z; hv[3] = a0.w;
        hv[4] = a1.x; hv[5] = a1.y; hv[6] = a1.z; hv[7] = a1.w;
        hp[0] = b0.x; hp[1] = b0.y; hp[2] = b0.z; hp[3] = b0.w;
        hp[4] = b1.x; hp[5] = b1.y; hp[6] = b1.z; hp[7] = b1.w;
    }

    auto stage = [&](uint32_t c) __attribute__((always_inline)) {
        float4 x0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 x1 = x0;
        if (tr < T) {  // half-wave uniform
            const float* xp = dws + uint64_t(tr) * 256u + c * 128u + gq * 8u;
            x0              = *reinterpret_cast<const float4*>(xp);
            x1              = *reinterpret_cast<const float4*>(xp + 4u);
        }
        const float mx  = group16_max_w16(hc_p24_amax4(x1, hc_p24_amax4(x0, 0.0f)));  // the chunk's 16 lanes
        const float inv = hc_p24_inv(mx);
        sh.q.dq[tr][gq] = make_uint2(hc_p24_pack4(x0, inv), hc_p24_pack4(x1, inv));
        if (gq == 0u) sh.q.dsc[tr] = hc_p24_scale(mx);
    };
    auto mma = [&](const uint4 (&wv)[4]) __attribute__((always_inline)) {
        v8i32_w16 ci = v8i32_w16{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            ci = wmma_iu8_w16(make_uint2(wv[u].x, wv[u].y), sh.q.dq[l_idx][h_hlf * 8u + u * 2u], ci);
            ci = wmma_iu8_w16(make_uint2(wv[u].z, wv[u].w), sh.q.dq[l_idx][h_hlf * 8u + u * 2u + 1u], ci);
        }
        return ci;
    };

    stage(0u);
    q4_lds_barrier();
    const v8i32_w16 dot0 = mma(wv0);
    const float     sc0  = sh.q.dsc[l_idx];
    q4_lds_barrier();
    stage(1u);
    q4_lds_barrier();
    const v8i32_w16 dot1 = mma(wv1);
    const float     sc1  = sh.q.dsc[l_idx];
    q4_lds_barrier();  // every read of the chunk stage is done before sh.mix (aliased) is written

    float sig[8];
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) sig[e] = hc_p24_up_gate(dot0[e], sc0, dot1[e], sc1, ws[e]);
    if (s == 0u) {  // wave-uniform
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) sh.mix[0][l_idx][col + e] = fmaf(sig[e], hv[e], 0.0f);
    } else if (s == 1u) {
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) sh.mix[1][l_idx][col + e] = sig[e];
    }
    q4_lds_barrier();
    if (s == 2u) {  // the only waves touching sh.mix in this phase; each lane rewrites only its own 8 cells
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const float sum1          = fmaf(sh.mix[1][l_idx][col + e], hp[e], sh.mix[0][l_idx][col + e]);
            sh.mix[0][l_idx][col + e] = fmaf(sig[e], hv[e], sum1);
        }
    }
    q4_lds_barrier();
    if (s == 3u && tok_ok) {
        float o[8];
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) o[e] = fmaf(sig[e], hv[e], sh.mix[0][l_idx][col + e]) / 4.0f;
        uint16_t* xo = x_out + uint64_t(l_idx) * 2048u + dc;
        if (x16 != 0u) {  // kernel-uniform
            *reinterpret_cast<uint4*>(xo) =
                make_uint4(bf_pack2(o[0], o[1]), bf_pack2(o[2], o[3]), bf_pack2(o[4], o[5]), bf_pack2(o[6], o[7]));
        } else {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) xo[e] = f2bf_rne(o[e]);
        }
    }
}

bool hc_p24_dec_applies(const HcWeights& w, uint32_t T, bool with_inj) noexcept {
    const int ov = g_mhc_dec_i8_p24_override.load(std::memory_order_relaxed);
    if (ov == 0 || (ov < 0 && !hc_dec_i8_p24_env())) return false;
    if (T == 0u || T > kP24MaxTokens) return false;
    if (w.hc != 4u || w.hidden != 2048u || w.lowrank != 256u) return false;
    // Explicitly opted-in experimental decode paths own the dispatch (they are routed before / around launch_down_x_i8).
    if (hc_wmma_exact_on() || hc_mt_wmma_on() || hc_dec_wmma_p17_on() || hc_du64_on() || hc_down_wmma_p20_on() ||
        hc_up_wmma_p20_on()) {
        return false;
    }
    if (ov < 0) {
        // env / default: a legacy decode knob switched off or a pinned legacy decode dispatch (test A/B of the SIMT kernels / their
        // counters) keeps the FP32 SIMT kernels; an explicit override > 0 forces P24 over these.
        if (!hc_t1_vec16_enabled() || !hc_x_mtile_enabled() || !hc_mt_opt_on()) return false;
        if (hc_p20_legacy_decode_pinned()) return false;
        if (g_mhc_dec_fast_p22_override.load(std::memory_order_relaxed) >= 0 ||
            g_dec_mhc_p2p_p23_override.load(std::memory_order_relaxed) >= 0) {
            return false;
        }
    }
    constexpr uint64_t K = kP24K, R = 256u;
    if (!fits(w.w_down_i8, R * K) || !aligned16(w.w_down_i8) || !fits(w.w_down_s, R * 4u)) return false;
    if (!fits(w.w_up_i8, K * R) || !aligned16(w.w_up_i8) || !fits(w.w_up_s, K * 4u)) return false;
    if (with_inj && (!fits(w.w_inj, 4u * K * 2u) || !aligned16(w.w_inj))) return false;
    return true;
}

bool hc_p24_down_try(hipStream_t st, const float* hn, const HcWeights& w, float* dws, float* inj, uint32_t T, uint32_t K) {
    if (K != kP24K || !hc_p24_dec_applies(w, T, inj != nullptr)) return false;
    if ((reinterpret_cast<uintptr_t>(hn) & 15u) != 0u) return false;
    const auto*    wdi  = static_cast<const int8_t*>(w.w_down_i8.dev_ptr);
    const auto*    wds  = static_cast<const float*>(w.w_down_s.dev_ptr);
    const auto*    wip  = (inj != nullptr) ? static_cast<const uint16_t*>(w.w_inj.dev_ptr) : nullptr;
    const uint32_t grid = kP24DnWgs + (inj != nullptr ? 4u * T : 0u);  // <= 128 WGs = 1,024 waves; fixed per (T, inj)
    if (T == 1u) {
        hipLaunchKernelGGL(k_hc_down_x_i8_sdot4_t1_p24, dim3(grid), dim3(kThreads), 0, st, hn, wdi, wds, wip, dws, inj);
    } else {
        hipLaunchKernelGGL(k_hc_down_x_i8_wmma_p24, dim3(grid), dim3(kThreads), 0, st, hn, wdi, wds, wip, dws, inj, T);
    }
    g_mhc_dec_i8_p24_down_launches.fetch_add(1u, std::memory_order_relaxed);
    return true;
}

bool hc_p24_up_try(hipStream_t st, const float* hn, const float* dws, const HcWeights& w, uint16_t* x_out, uint32_t T) {
    if (!hc_p24_dec_applies(w, T, /*with_inj=*/false)) return false;
    if (((reinterpret_cast<uintptr_t>(hn) | reinterpret_cast<uintptr_t>(dws)) & 15u) != 0u) return false;
    const auto* wui = static_cast<const int8_t*>(w.w_up_i8.dev_ptr);
    const auto* wus = static_cast<const float*>(w.w_up_s.dev_ptr);
    if (T == 1u) {
        hipLaunchKernelGGL(k_hc_up_mix_x_i8_sdot4_t1_p24, dim3(kP24UpWgs), dim3(kThreads), 0, st, hn, dws, wui, wus, x_out);
    } else {
        const uint32_t x16 = (reinterpret_cast<uintptr_t>(x_out) & 15u) == 0u ? 1u : 0u;
        hipLaunchKernelGGL(k_hc_up_mix_x_i8_wmma_p24, dim3(kP24UpWgs), dim3(kThreads), 0, st, hn, dws, wui, wus, x_out, T,
                           x16);
    }
    g_mhc_dec_i8_p24_up_launches.fetch_add(1u, std::memory_order_relaxed);
    return true;
}

// =====================================================================================================================
// [P25] Policy + launch helpers for MAGNETO_Q4_MHC_CU_P25 and MAGNETO_Q4_HC_WN_DOWN_P25.
// =====================================================================================================================
bool hc_p25_legacy_pinned() noexcept {
    if (hc_p20_legacy_decode_pinned()) return true;
    return g_mhc_dec_fast_p22_override.load(std::memory_order_relaxed) >= 0 ||
           g_dec_mhc_p2p_p23_override.load(std::memory_order_relaxed) >= 0 ||
           g_mhc_dec_i8_p24_override.load(std::memory_order_relaxed) >= 0 ||
           hc_dec_fast_p22_on() || hc_dec_mhc_p2p_p23_on() || hc_dec_i8_p24_on();
}

bool hc_p25_cu_down_try(hipStream_t st, const float* hn, const HcWeights& w, const uint16_t* wi, float* dws, float* inj,
                        uint32_t T, uint32_t K, uint32_t rows) {
    const int ov = g_mhc_cu_p25_override.load(std::memory_order_relaxed);
    if (ov == 0 || (ov < 0 && !hc_cu_p25_env())) return false;
    if (T < 2u || T > kXTokens || K != 8192u || w.hc != 4u || (w.lowrank & 3u) != 0u) return false;
    if (rows != w.lowrank + (inj != nullptr ? 4u : 0u)) return false;
    if (!aligned16(w.w_down_i8) || (inj != nullptr && !aligned16(w.w_inj))) return false;
    if ((reinterpret_cast<uintptr_t>(hn) & 15u) != 0u) return false;
    if (ov < 0) {
        if (!hc_t1_vec16_enabled() || !hc_x_mtile_enabled() || !hc_mt_opt_on() || !q4_hc_mt_wide_enabled() || !hc_dec_w10_on()) {
            return false;
        }
        if (hc_p25_legacy_pinned()) return false;
    }
    const uint32_t nb   = w.lowrank / 4u;
    const uint32_t tgrp = (T <= 4u) ? 2u : 4u;
    if (inj != nullptr && nb < 4u * tgrp) return false;
    const auto*    wdi = static_cast<const int8_t*>(w.w_down_i8.dev_ptr);
    const auto*    wds = static_cast<const float*>(w.w_down_s.dev_ptr);
    const uint32_t gy  = (T + tgrp - 1u) / tgrp;
    const uint32_t gx  = detail::moe_grid_avoid_stall(gy, nb, kWaves);
    if (tgrp == 2u) {
        hipLaunchKernelGGL((k_hc_down_x_i8_cu_p25<2u>), dim3(gx, gy), dim3(kThreads), 0, st, hn, wdi, wds, wi, dws, inj, T,
                           w.lowrank);
    } else {
        hipLaunchKernelGGL((k_hc_down_x_i8_cu_p25<4u>), dim3(gx, gy), dim3(kThreads), 0, st, hn, wdi, wds, wi, dws, inj, T,
                           w.lowrank);
    }
    g_mhc_cu_p25_down_launches.fetch_add(1u, std::memory_order_relaxed);
    return true;
}

bool hc_p25_cu_up_try(hipStream_t st, const float* hn, const float* dws, const HcWeights& w, uint16_t* x_out, uint32_t T) {
    const int ov = g_mhc_cu_p25_override.load(std::memory_order_relaxed);
    if (ov == 0 || (ov < 0 && !hc_cu_p25_env())) return false;
    if (T < 2u || T > kXTokens || w.hc != 4u || w.lowrank == 0u || w.lowrank > 256u || (w.lowrank & 15u) != 0u) return false;
    if (!aligned16(w.w_up_i8) || ((reinterpret_cast<uintptr_t>(dws) | reinterpret_cast<uintptr_t>(hn)) & 15u) != 0u) return false;
    if (ov < 0) {
        if (!hc_t1_vec16_enabled() || !hc_x_mtile_enabled() || !hc_mt_opt_on() || !q4_hc_mt_wide_enabled() || !hc_dec_w10_on()) {
            return false;
        }
        if (hc_p25_legacy_pinned()) return false;
    }
    const auto*    wui  = static_cast<const int8_t*>(w.w_up_i8.dev_ptr);
    const auto*    wus  = static_cast<const float*>(w.w_up_s.dev_ptr);
    const uint32_t tgrp = (T <= 4u) ? 2u : 4u;
    const uint32_t nb   = (w.hidden + 31u) / 32u;
    const uint32_t gy   = (T + tgrp - 1u) / tgrp;
    const uint32_t gx   = detail::moe_grid_avoid_stall(gy, nb, kWaves);
    const uint32_t x16  = ((reinterpret_cast<uintptr_t>(x_out) & 15u) == 0u && (w.hidden & 7u) == 0u) ? 1u : 0u;
    const bool     full = (w.lowrank == 256u);
    if (tgrp == 2u) {
        if (full) {
            hipLaunchKernelGGL((k_hc_up_mix_x_i8_cu_p25<true, false, 2u>), dim3(gx, gy), dim3(kThreads), 0, st, hn, dws, wui,
                               wus, x_out, T, w.hidden, w.lowrank, x16, HcCommit{});
        } else {
            hipLaunchKernelGGL((k_hc_up_mix_x_i8_cu_p25<false, false, 2u>), dim3(gx, gy), dim3(kThreads), 0, st, hn, dws, wui,
                               wus, x_out, T, w.hidden, w.lowrank, x16, HcCommit{});
        }
    } else if (full) {
        hipLaunchKernelGGL((k_hc_up_mix_x_i8_cu_p25<true, false, 4u>), dim3(gx, gy), dim3(kThreads), 0, st, hn, dws, wui, wus,
                           x_out, T, w.hidden, w.lowrank, x16, HcCommit{});
    } else {
        hipLaunchKernelGGL((k_hc_up_mix_x_i8_cu_p25<false, false, 4u>), dim3(gx, gy), dim3(kThreads), 0, st, hn, dws, wui, wus,
                           x_out, T, w.hidden, w.lowrank, x16, HcCommit{});
    }
    g_mhc_cu_p25_up_launches.fetch_add(1u, std::memory_order_relaxed);
    return true;
}

bool hc_p25_wn_down_applies(const HcWeights& w, uint32_t T, bool force_override_check) noexcept {
    const int ov = g_hc_wn_down_p25_override.load(std::memory_order_relaxed);
    if (ov == 0 || (ov < 0 && !hc_wn_down_p25_env())) return false;
    if (T == 0u || T > kXTokens || w.hc != 4u || w.hidden != 2048u || w.lowrank == 0u || w.lowrank > 256u ||
        (w.lowrank & 15u) != 0u) {
        return false;
    }
    const uint32_t nb   = w.lowrank / 4u;
    const uint32_t tgrp = (T == 1u) ? 1u : ((T <= 4u) ? 2u : 4u);
    if (nb < 4u * tgrp) return false;
    if (force_override_check && ov < 0) {
        if (hc_p25_legacy_pinned()) return false;
        if (g_mhc_cu_p25_override.load(std::memory_order_relaxed) >= 0) return false;
    }
    return true;
}

Status hc_p25_wn_down_launch(hipStream_t st, const HcWeights& w, uint16_t* hp, const void* yp, Q4DType y_dtype, float* ip,
                             const uint16_t* nwp, uint16_t* h_new, float* hnw, const int8_t* wdi, const float* wds,
                             const uint16_t* wi, float* dws, float* inj_new, uint16_t* xo, uint32_t T, float eps) {
    const uint32_t nb   = w.lowrank / 4u;
    const uint32_t tgrp = (T == 1u) ? 1u : ((T <= 4u) ? 2u : 4u);
    const uint32_t gy   = (T + tgrp - 1u) / tgrp;
    const uint32_t gxd  = detail::moe_grid_avoid_stall(gy, nb, kWaves);
    const bool     ybf  = (y_dtype == Q4DType::BF16);
    if (tgrp == 1u) {
        if (ybf) {
            hipLaunchKernelGGL((k_hc_write_norm_down_p25<true, 1u>), dim3(gxd, gy), dim3(kThreads), 0, st, hp, yp, ip, nwp, h_new,
                               hnw, wdi, wds, wi, dws, inj_new, T, w.lowrank, eps);
        } else {
            hipLaunchKernelGGL((k_hc_write_norm_down_p25<false, 1u>), dim3(gxd, gy), dim3(kThreads), 0, st, hp, yp, ip, nwp,
                               h_new, hnw, wdi, wds, wi, dws, inj_new, T, w.lowrank, eps);
        }
    } else if (tgrp == 2u) {
        if (ybf) {
            hipLaunchKernelGGL((k_hc_write_norm_down_p25<true, 2u>), dim3(gxd, gy), dim3(kThreads), 0, st, hp, yp, ip, nwp, h_new,
                               hnw, wdi, wds, wi, dws, inj_new, T, w.lowrank, eps);
        } else {
            hipLaunchKernelGGL((k_hc_write_norm_down_p25<false, 2u>), dim3(gxd, gy), dim3(kThreads), 0, st, hp, yp, ip, nwp,
                               h_new, hnw, wdi, wds, wi, dws, inj_new, T, w.lowrank, eps);
        }
    } else if (ybf) {
        hipLaunchKernelGGL((k_hc_write_norm_down_p25<true, 4u>), dim3(gxd, gy), dim3(kThreads), 0, st, hp, yp, ip, nwp, h_new,
                           hnw, wdi, wds, wi, dws, inj_new, T, w.lowrank, eps);
    } else {
        hipLaunchKernelGGL((k_hc_write_norm_down_p25<false, 4u>), dim3(gxd, gy), dim3(kThreads), 0, st, hp, yp, ip, nwp, h_new,
                           hnw, wdi, wds, wi, dws, inj_new, T, w.lowrank, eps);
    }
    Status sp = hip_err(hipGetLastError(), "hc_p25_wn_down_launch(write_norm_down)");
    if (!sp.ok()) return sp;

    const auto* const wui  = static_cast<const int8_t*>(w.w_up_i8.dev_ptr);
    const auto* const wus  = static_cast<const float*>(w.w_up_s.dev_ptr);
    const uint32_t    nbu  = (w.hidden + 31u) / 32u;
    const uint32_t    gxu  = detail::moe_grid_avoid_stall(gy, nbu, kWaves);
    const uint32_t    x16  = ((reinterpret_cast<uintptr_t>(xo) & 15u) == 0u && (w.hidden & 7u) == 0u) ? 1u : 0u;
    const bool        full = (w.lowrank == 256u);
    const HcCommit    cm{hp, h_new, ip, inj_new};
    if (tgrp == 1u) {
        if (full) {
            hipLaunchKernelGGL((k_hc_up_mix_x_i8_cu_p25<true, true, 1u>), dim3(gxu, gy), dim3(kThreads), 0, st, hnw, dws, wui, wus,
                               xo, T, w.hidden, w.lowrank, x16, cm);
        } else {
            hipLaunchKernelGGL((k_hc_up_mix_x_i8_cu_p25<false, true, 1u>), dim3(gxu, gy), dim3(kThreads), 0, st, hnw, dws, wui,
                               wus, xo, T, w.hidden, w.lowrank, x16, cm);
        }
    } else if (tgrp == 2u) {
        if (full) {
            hipLaunchKernelGGL((k_hc_up_mix_x_i8_cu_p25<true, true, 2u>), dim3(gxu, gy), dim3(kThreads), 0, st, hnw, dws, wui, wus,
                               xo, T, w.hidden, w.lowrank, x16, cm);
        } else {
            hipLaunchKernelGGL((k_hc_up_mix_x_i8_cu_p25<false, true, 2u>), dim3(gxu, gy), dim3(kThreads), 0, st, hnw, dws, wui,
                               wus, xo, T, w.hidden, w.lowrank, x16, cm);
        }
    } else if (full) {
        hipLaunchKernelGGL((k_hc_up_mix_x_i8_cu_p25<true, true, 4u>), dim3(gxu, gy), dim3(kThreads), 0, st, hnw, dws, wui, wus, xo,
                           T, w.hidden, w.lowrank, x16, cm);
    } else {
        hipLaunchKernelGGL((k_hc_up_mix_x_i8_cu_p25<false, true, 4u>), dim3(gxu, gy), dim3(kThreads), 0, st, hnw, dws, wui, wus,
                           xo, T, w.hidden, w.lowrank, x16, cm);
    }
    g_hc_wn_down_p25_launches.fetch_add(1u, std::memory_order_relaxed);
    return hip_err(hipGetLastError(), "hc_p25_wn_down_launch(up_mix_commit)");
}

// Launches the W16 down kernel of block size kBM (inj / fused-write variants).
template <uint32_t kBM>
void hc_launch_down_w16(hipStream_t st, uint32_t grid, uint16_t* hp, const uint16_t* nwp, const int8_t* wdi,
                        const float* wds, const uint16_t* wip, float* rinv, float* dws, float* ip, uint32_t num_tokens,
                        uint32_t R, float eps, const void* yp, Q4DType y_dtype, bool with_inj) {
    if (yp != nullptr) {  // fused hc_write (inj_out is the previous inj and the new inj)
        if constexpr (kBM == kBM32) {
            if (y_dtype == Q4DType::BF16) {
                hipLaunchKernelGGL((k_hc_norm_down_wmma_i8_bm32_w16<true, 1u>), dim3(grid), dim3(kThreads), 0, st, hp, nwp, wdi,
                                   wds, wip, rinv, dws, ip, num_tokens, R, eps, yp, ip);
            } else {
                hipLaunchKernelGGL((k_hc_norm_down_wmma_i8_bm32_w16<true, 2u>), dim3(grid), dim3(kThreads), 0, st, hp, nwp, wdi,
                                   wds, wip, rinv, dws, ip, num_tokens, R, eps, yp, ip);
            }
        } else {
            if (y_dtype == Q4DType::BF16) {
                hipLaunchKernelGGL((k_hc_norm_down_wmma_i8_bm64_w16<true, 1u>), dim3(grid), dim3(kThreads), 0, st, hp, nwp,
                                   wdi, wds, wip, rinv, dws, ip, num_tokens, R, eps, yp, ip);
            } else {
                hipLaunchKernelGGL((k_hc_norm_down_wmma_i8_bm64_w16<true, 2u>), dim3(grid), dim3(kThreads), 0, st, hp, nwp,
                                   wdi, wds, wip, rinv, dws, ip, num_tokens, R, eps, yp, ip);
            }
        }
    } else if (with_inj) {
        if constexpr (kBM == kBM32) {
            hipLaunchKernelGGL((k_hc_norm_down_wmma_i8_bm32_w16<true>), dim3(grid), dim3(kThreads), 0, st, hp, nwp, wdi, wds,
                               wip, rinv, dws, ip, num_tokens, R, eps);
        } else {
            hipLaunchKernelGGL((k_hc_norm_down_wmma_i8_bm64_w16<true>), dim3(grid), dim3(kThreads), 0, st, hp, nwp, wdi, wds,
                               wip, rinv, dws, ip, num_tokens, R, eps);
        }
    } else {
        if constexpr (kBM == kBM32) {
            hipLaunchKernelGGL((k_hc_norm_down_wmma_i8_bm32_w16<false>), dim3(grid), dim3(kThreads), 0, st, hp, nwp, wdi, wds,
                               static_cast<const uint16_t*>(nullptr), rinv, dws, static_cast<float*>(nullptr), num_tokens, R,
                               eps);
        } else {
            hipLaunchKernelGGL((k_hc_norm_down_wmma_i8_bm64_w16<false>), dim3(grid), dim3(kThreads), 0, st, hp, nwp, wdi, wds,
                               static_cast<const uint16_t*>(nullptr), rinv, dws, static_cast<float*>(nullptr), num_tokens, R,
                               eps);
        }
    }
}

// [P23] MAGNETO_Q4_PF_MHC_P23 (default 1; exactly "0" disables): k_hc_norm_down_wmma_i8_p21<.., kWPf = true> (W_down / W_inj
// register prefetch one 128-wide chunk ahead) in exactly P21's dispatch slot (same grid / block / args; the P21 counter still
// counts the slot). 0-bit-diff. Env read once and cached (HipGraph-invariant); the test override (>= 0) wins.
std::atomic<int>      g_pf_mhc_p23_override{-1};
std::atomic<uint64_t> g_pf_mhc_p23_launches{0u};

bool hc_pf_mhc_p23_on() noexcept {
    const int ov = g_pf_mhc_p23_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_PF_MHC_P23");
        return e != nullptr && e[0] != '\0' && std::string_view(e) != "0";
    }();
    return enabled;
}

template <bool kWPf>
void hc_launch_down_p21_t(hipStream_t st, uint32_t grid, uint16_t* hp, const uint16_t* nwp, const int8_t* wdi, const float* wds,
                          const uint16_t* wip, float* rinv, float* dws, float* ip, uint32_t num_tokens, uint32_t R, float eps,
                          const void* yp, Q4DType y_dtype, bool with_inj) {
    if (yp != nullptr) {  // fused hc_write (inj_out is the previous inj and the new inj)
        if (y_dtype == Q4DType::BF16) {
            hipLaunchKernelGGL((k_hc_norm_down_wmma_i8_p21<true, 1u, kWPf>), dim3(grid), dim3(kP21DnThreads), 0, st, hp, nwp,
                               wdi, wds, wip, rinv, dws, ip, num_tokens, R, eps, yp, ip);
        } else {
            hipLaunchKernelGGL((k_hc_norm_down_wmma_i8_p21<true, 2u, kWPf>), dim3(grid), dim3(kP21DnThreads), 0, st, hp, nwp,
                               wdi, wds, wip, rinv, dws, ip, num_tokens, R, eps, yp, ip);
        }
    } else if (with_inj) {
        hipLaunchKernelGGL((k_hc_norm_down_wmma_i8_p21<true, 0u, kWPf>), dim3(grid), dim3(kP21DnThreads), 0, st, hp, nwp, wdi,
                           wds, wip, rinv, dws, ip, num_tokens, R, eps, static_cast<const void*>(nullptr),
                           static_cast<const float*>(nullptr));
    } else {
        hipLaunchKernelGGL((k_hc_norm_down_wmma_i8_p21<false, 0u, kWPf>), dim3(grid), dim3(kP21DnThreads), 0, st, hp, nwp, wdi,
                           wds, static_cast<const uint16_t*>(nullptr), rinv, dws, static_cast<float*>(nullptr), num_tokens, R,
                           eps, static_cast<const void*>(nullptr), static_cast<const float*>(nullptr));
    }
}

// [P21] Launches k_hc_norm_down_wmma_i8_p21 (the same four variants as hc_launch_down_w16: fused write BF16 / F32 y, inj, no inj);
// [P23] with the W prefetch when MAGNETO_Q4_PF_MHC_P23 is on.
void hc_launch_down_p21(hipStream_t st, uint32_t grid, uint16_t* hp, const uint16_t* nwp, const int8_t* wdi, const float* wds,
                        const uint16_t* wip, float* rinv, float* dws, float* ip, uint32_t num_tokens, uint32_t R, float eps,
                        const void* yp, Q4DType y_dtype, bool with_inj) {
    if (hc_pf_mhc_p23_on()) {
        hc_launch_down_p21_t<true>(st, grid, hp, nwp, wdi, wds, wip, rinv, dws, ip, num_tokens, R, eps, yp, y_dtype, with_inj);
        g_pf_mhc_p23_launches.fetch_add(1u, std::memory_order_relaxed);
    } else {
        hc_launch_down_p21_t<false>(st, grid, hp, nwp, wdi, wds, wip, rinv, dws, ip, num_tokens, R, eps, yp, y_dtype, with_inj);
    }
}

// =====================================================================================================================
// [P24] MAGNETO_Q4_MHC_PF_BM128_P24 (default 1; exactly "0" disables = the P21 / P23 BM = 64 and BM = 32 selection byte for byte;
// read once, set_mhc_pf_bm128_p24_override wins; with the override at -1 it yields to an explicit DOWN_OCC_P21 / PF_MHC_P23 test
// override): k_hc_norm_down_wmma_i8_bm128_p24 for every hc_variant_tokens(T) >= 1024 Class F W16 INT8 down. BM = 128 tokens per WG
// (W_down 2 MiB read once per 128 tokens: half the BM = 64 traffic at >= 2K, a quarter of the BM = 32 traffic at 1K), 512 threads =
// 16 waves (wave w: W_down rows 16 w .. 16 w + 15 x the 8 token tiles, acc[8] = 64 VGPRs), staging thread (tr = tid >> 4, gq =
// tid & 15) owns elements gq * 8 of the 128-wide chunk for tokens pp * 32 + tr, pp = 0..3 (ia0..3[4] = 16 VGPRs with inj; the 4
// W_inj rows are streamed ONE uint4 at a time right before their dot8, fenced per pass, instead of 16 VGPRs live across the passes).
// SINGLE-buffered s_q / s_hsc (19,968 B LDS): per chunk stage -> barrier -> (W_down fragment) WMMAs -> barrier, with no activation /
// weight prefetch carried across the WMMAs. __launch_bounds__(512, kWithInj ? 2 : 4): no inj keeps the 128-VGPR budget of (512, 4)
// (~80 loop-carried + <= ~42 transient; ISA audit PRIV = VSP = SSP = 0); the inj variants (which spilled 15 VGPRs at (512, 4)) get
// the 256-VGPR ceiling of (512, 2) (one 16-wave WG = 4 waves / SIMD; the real occupancy is set by the allocated VGPRs). Every
// per-token expression is k_hc_norm_down_wmma_i8_p21's / bm64_w16's / bm32_w16's verbatim (pass 1 r_inv / fused hc_write of exactly the tokens the wave stages, the quantizer with inv =
// 127 / mx and sc = mx * (1 / 127), 8 iu8 WMMAs per (row tile, token tile, chunk), the ascending-chunk fmaf chain, the dot8 inj chains
// + group8 / xor-8 merge, the w_down_s scale + store_silu8) => d / r_inv / inj / h 0-bit-diff vs every other W16 down variant.
// Host contract: as hc_launch_down_w16 (hc_w16_weights_ok(w, 256), y != nullptr implies inj != nullptr).
// =====================================================================================================================
constexpr uint32_t kBM128        = 128u;
constexpr uint32_t kP24PfPasses  = kBM128 / (kP21DnThreads / 16u);  // 4 staging passes of 32 token rows
constexpr uint32_t kP24PfMinVT   = 1024u;                           // hc_variant_tokens(T) threshold
static_assert(kP24PfPasses == 4u, "P24 BM128 down: 128-token tile staged in 4 passes of 32 token rows");
static_assert(kBM128 * 4u == kP21DnWaves * 32u, "P24 BM128 down pass 1: 32 (token, stream) rows per wave");

std::atomic<int>      g_mhc_pf_bm128_p24_override{-1};
std::atomic<uint64_t> g_mhc_pf_bm128_p24_launches{0u};

bool hc_pf_bm128_p24_on() noexcept {
    const int ov = g_mhc_pf_bm128_p24_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_MHC_PF_BM128_P24");
        return e != nullptr && e[0] != '\0' && std::string_view(e) != "0";
    }();
    return enabled;
}

// True when the W16 down of a call keyed on `variant_tokens` (hc_variant_tokens: the FULL T of a token-sliced call) runs BM = 128.
bool hc_pf_bm128_p24_applies(uint32_t variant_tokens) noexcept {
    if (variant_tokens < kP24PfMinVT) return false;
    const int ov = g_mhc_pf_bm128_p24_override.load(std::memory_order_relaxed);
    if (ov == 0) return false;
    if (ov < 0) {
        if (!hc_pf_bm128_p24_on()) return false;
        // A test pinning the P21 / P23 down slot (either value) asserts its counters / kernels: keep the BM = 32 / 64 selection.
        if (g_mhc_down_occ_p21_override.load(std::memory_order_relaxed) >= 0 ||
            g_pf_mhc_p23_override.load(std::memory_order_relaxed) >= 0) {
            return false;
        }
    }
    return true;
}

// Replaces register ia0..3[NP] accumulators with 2,048 B LDS `s_ia` so kWithInj=true stays well under 128 VGPRs (PRIV=VSP=SSP=0).
template <bool kWithInj, uint32_t kWriteMode = 0u>
__global__ __launch_bounds__(kP21DnThreads, kWithInj ? 2 : 4) void k_hc_norm_down_wmma_i8_bm128_p24(
    uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, const int8_t* __restrict__ w_down_i8,
    const float* __restrict__ w_down_s, const uint16_t* __restrict__ w_inj, float* __restrict__ r_inv,
    float* __restrict__ d, float* inj, uint32_t num_tokens, uint32_t lowrank, float eps,
    [[maybe_unused]] const void* __restrict__ y = nullptr, [[maybe_unused]] const float* prev_inj = nullptr) {
    __shared__ float s_rinv[kBM128][4];  //  2,048 B
    __shared__ uint2 s_q[kBM128][17];    // 17,408 B (136 B rows: conflict-free 8 B column reads, 8 B aligned)
    __shared__ float s_hsc[kBM128];      //    512 B
    [[maybe_unused]] __shared__ float s_ia[kWithInj ? kBM128 : 1u][4];  //  2,048 B
    static_assert(sizeof(s_rinv) + sizeof(s_q) + sizeof(s_hsc) + sizeof(s_ia) <= 32768u, "P24 BM128 down LDS footprint");
    constexpr uint32_t NT = kBM128 / 16u;  // 8 token tiles
    constexpr uint32_t NP = kP24PfPasses;  // 4 staging passes
    const uint32_t     t0 = blockIdx.x * kBM128;
    if (t0 >= num_tokens) return;  // block-uniform before any barrier (also the stall-padding blocks)
    const uint32_t m_valid = (num_tokens - t0) < kBM128 ? (num_tokens - t0) : kBM128;
    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & 31u;
    const uint32_t wid     = tid >> 5;
    uint16_t*      hb      = h + uint64_t(t0) * kFK;

    // ---- pass 1: r_inv[t, s] (the W10 / bm64_w16 / P21 arithmetic verbatim) ----
    if constexpr (kWriteMode == 0u) {
        constexpr uint32_t kRowsPerWave = (kBM128 * 4u) / kP21DnWaves;  // 32
#pragma unroll 2
        for (uint32_t q = 0u; q < kRowsPerWave; ++q) {
            const uint32_t g   = wid * kRowsPerWave + q;
            const uint32_t tmr = g >> 2;
            const uint32_t sr  = g & 3u;
            float          r   = 0.0f;
            if (tmr < m_valid) {  // wave-uniform
                const uint16_t* row = hb + uint64_t(tmr) * kFK + sr * kFH + lane * 8u;
                float           ss  = 0.0f;
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint4 v = *reinterpret_cast<const uint4*>(row + i * 256u);
                    ss            = hc_acc_ss8(v, ss);
                }
                ss = wave32_sum(ss);
                r  = rsqrtf(ss * (1.0f / float(kFH)) + eps);
                if (lane == 0u) r_inv[uint64_t(t0 + tmr) * 4u + sr] = r;
            }
            if (lane == 0u) s_rinv[tmr][sr] = r;
        }
    } else {
        // Wave `wid` writes the exact 2 * NP tokens its lanes stage / read in pass 2 (tr = 2 wid, 2 wid + 1; tokens pp * 32 + tr).
#pragma unroll 1
        for (uint32_t qt = 0u; qt < 2u * NP; ++qt) {
            const uint32_t tm = (qt >> 1) * 32u + wid * 2u + (qt & 1u);
            hc_write_norm_token_row<kWriteMode>(hb, y, prev_inj, r_inv, s_rinv[tm], t0, tm, m_valid, lane, eps);
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    }
    if constexpr (kWithInj) {
        if (tid < kBM128) {
            s_ia[tid][0] = 0.0f;
            s_ia[tid][1] = 0.0f;
            s_ia[tid][2] = 0.0f;
            s_ia[tid][3] = 0.0f;
        }
    }
    q4_lds_barrier();
    if constexpr (kWriteMode != 0u) q4_compiler_fence();

    // ---- pass 2 ----
    const uint32_t  gq    = tid & 15u;
    const uint32_t  tr    = tid >> 4;  // 0..31
    const uint32_t  h_hlf = lane >> 4;
    const uint32_t  l_idx = lane & 15u;
    const uint32_t  r_t   = wid * 16u;  // < lowrank == 256 (host contract)
    const uint4     z4    = make_uint4(0u, 0u, 0u, 0u);
    const v8f32     z8    = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int8_t*   wd    = w_down_i8 + uint64_t(r_t + l_idx) * kFK + h_hlf * 64u;
    const uint16_t* nwp   = norm_w + gq * 8u;
    v8f32           acc[NT];
#pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) acc[t] = z8;

    // hn chunk kb (this thread's 8 K elements of the NP tokens, ONE activation fragment live at a time) -> per-(token, 128-chunk) INT8
    // in s_q / s_hsc; exact F32 inj dots.
    auto stage = [&](uint32_t kb) __attribute__((always_inline)) {
        const uint4    nw   = *reinterpret_cast<const uint4*>(nwp + kb);
        const uint32_t sidx = kb >> 11;  // stream (a 128 chunk never straddles streams)
#pragma unroll
        for (uint32_t pp = 0u; pp < NP; ++pp) {
            const uint32_t tm = pp * 32u + tr;
            const bool     ok = tm < m_valid;
            const uint4    hx = ok ? *reinterpret_cast<const uint4*>(hb + uint64_t(tm) * kFK + kb + gq * 8u) : z4;
            const float    r  = s_rinv[tm][sidx];
            const float o0 = ok ? (bf_lo(hx.x) * r) * (1.0f + bf_lo(nw.x)) : 0.0f;
            const float o1 = ok ? (bf_hi(hx.x) * r) * (1.0f + bf_hi(nw.x)) : 0.0f;
            const float o2 = ok ? (bf_lo(hx.y) * r) * (1.0f + bf_lo(nw.y)) : 0.0f;
            const float o3 = ok ? (bf_hi(hx.y) * r) * (1.0f + bf_hi(nw.y)) : 0.0f;
            const float o4 = ok ? (bf_lo(hx.z) * r) * (1.0f + bf_lo(nw.z)) : 0.0f;
            const float o5 = ok ? (bf_hi(hx.z) * r) * (1.0f + bf_hi(nw.z)) : 0.0f;
            const float o6 = ok ? (bf_lo(hx.w) * r) * (1.0f + bf_lo(nw.w)) : 0.0f;
            const float o7 = ok ? (bf_hi(hx.w) * r) * (1.0f + bf_hi(nw.w)) : 0.0f;
            float mx = fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3)));
            mx       = fmaxf(mx, fmaxf(fmaxf(fabsf(o4), fabsf(o5)), fmaxf(fabsf(o6), fabsf(o7))));
            mx       = group16_max_w16(mx);  // all 16 lanes of the token (the 128-wide chunk)
            const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
            const float sc  = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 0.0f;
            s_q[tm][gq]     = make_uint2(pack_i8x4_w16(o0, o1, o2, o3, inv), pack_i8x4_w16(o4, o5, o6, o7, inv));
            if (gq == 0u) s_hsc[tm] = sc;
            if constexpr (kWithInj) {
                const float4 x0 = make_float4(o0, o1, o2, o3);
                const float4 x1 = make_float4(o4, o5, o6, o7);
                q4_compiler_fence();
                const uint16_t* wip         = w_inj + kb + gq * 8u;  // W_inj row j at wip + j * kFK (w_inj is null without inj)
                auto            acc_inj_row = [&](uint32_t j) __attribute__((always_inline)) {
                    const uint4 wi = *reinterpret_cast<const uint4*>(wip + uint64_t(j) * kFK);
                    const float e  = group8_sum(dot8(wi, x0, x1, 0.0f));
                    const float a  = e + __shfl_xor(e, 8, 32);
                    if (gq == 0u) s_ia[tm][j] += a;
                };
                acc_inj_row(0u);
                acc_inj_row(1u);
                acc_inj_row(2u);
                acc_inj_row(3u);
            }
        }
    };

    // The wave's row tile x one 128-wide chunk x all NT token tiles: 8 iu8 WMMAs per tile, then acc += float(int32) * chunk scale.
    auto mma = [&](const uint4 (&wv)[4]) __attribute__((always_inline)) {
#pragma unroll
        for (uint32_t t = 0u; t < NT; ++t) {
            v8i32_w16 c = v8i32_w16{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                c = wmma_iu8_w16(make_uint2(wv[u].x, wv[u].y), s_q[t * 16u + l_idx][h_hlf * 8u + u * 2u], c);
                c = wmma_iu8_w16(make_uint2(wv[u].z, wv[u].w), s_q[t * 16u + l_idx][h_hlf * 8u + u * 2u + 1u], c);
            }
            const float sc = s_hsc[t * 16u + l_idx];
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) acc[t][e] = fmaf(static_cast<float>(c[e]), sc, acc[t][e]);
        }
    };

#pragma unroll 1
    for (uint32_t c = 0u; c < kFK / 128u; ++c) {
        const uint32_t kb = c * 128u;
        stage(kb);
        q4_compiler_fence();  // every stage temporary is dead before the W_down fragment below is loaded
        uint4 wv[4];          // this wave's W_down fragment (rows r_t + l_idx, K kb + 64 h_hlf .. + 63), in flight across the barrier
#pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) wv[u] = *reinterpret_cast<const uint4*>(wd + kb + u * 16u);
        q4_lds_barrier();
        mma(wv);
        q4_compiler_fence();
        if (c + 1u < kFK / 128u) q4_lds_barrier();  // block-uniform: every wave's WMMA reads of s_q / s_hsc precede the next stage
    }

    if constexpr (kWithInj) {
#pragma unroll
        for (uint32_t pp = 0u; pp < NP; ++pp) {
            const uint32_t tm = pp * 32u + tr;
            if (gq == 0u && tm < m_valid) {
                float* ip = inj + uint64_t(t0 + tm) * 4u;
                ip[0]     = 2.0f * sigmoid_f32(s_ia[tm][0] * 0.25f);
                ip[1]     = 2.0f * sigmoid_f32(s_ia[tm][1] * 0.25f);
                ip[2]     = 2.0f * sigmoid_f32(s_ia[tm][2] * 0.25f);
                ip[3]     = 2.0f * sigmoid_f32(s_ia[tm][3] * 0.25f);
            }
        }
    }

    // d[t, r] = silu(w_down_s[r] * acc / 4); the per-row weight scale is applied here once (constant over the K loop).
    const float4 s0 = *reinterpret_cast<const float4*>(w_down_s + r_t + h_hlf * 8u);
    const float4 s1 = *reinterpret_cast<const float4*>(w_down_s + r_t + h_hlf * 8u + 4u);
#pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) {
        const uint32_t trow = t * 16u + l_idx;
        if (trow < m_valid) {
            v8f32 a = acc[t];
            a[0] *= s0.x; a[1] *= s0.y; a[2] *= s0.z; a[3] *= s0.w;
            a[4] *= s1.x; a[5] *= s1.y; a[6] *= s1.z; a[7] *= s1.w;
            store_silu8(d + uint64_t(t0 + trow) * lowrank + r_t + h_hlf * 8u, a);
        }
    }
}

// Launches k_hc_norm_down_wmma_i8_bm128_p24 (the same four variants as hc_launch_down_p21: fused write BF16 / F32 y, inj, no inj).
void hc_launch_down_bm128_p24(hipStream_t st, uint32_t grid, uint16_t* hp, const uint16_t* nwp, const int8_t* wdi,
                              const float* wds, const uint16_t* wip, float* rinv, float* dws, float* ip, uint32_t num_tokens,
                              uint32_t R, float eps, const void* yp, Q4DType y_dtype, bool with_inj) {
    if (yp != nullptr) {  // fused hc_write (inj_out is the previous inj and the new inj)
        if (y_dtype == Q4DType::BF16) {
            hipLaunchKernelGGL((k_hc_norm_down_wmma_i8_bm128_p24<true, 1u>), dim3(grid), dim3(kP21DnThreads), 0, st, hp, nwp, wdi,
                               wds, wip, rinv, dws, ip, num_tokens, R, eps, yp, static_cast<const float*>(ip));
        } else {
            hipLaunchKernelGGL((k_hc_norm_down_wmma_i8_bm128_p24<true, 2u>), dim3(grid), dim3(kP21DnThreads), 0, st, hp, nwp, wdi,
                               wds, wip, rinv, dws, ip, num_tokens, R, eps, yp, static_cast<const float*>(ip));
        }
    } else if (with_inj) {
        hipLaunchKernelGGL((k_hc_norm_down_wmma_i8_bm128_p24<true, 0u>), dim3(grid), dim3(kP21DnThreads), 0, st, hp, nwp, wdi, wds,
                           wip, rinv, dws, ip, num_tokens, R, eps, static_cast<const void*>(nullptr),
                           static_cast<const float*>(nullptr));
    } else {
        hipLaunchKernelGGL((k_hc_norm_down_wmma_i8_bm128_p24<false, 0u>), dim3(grid), dim3(kP21DnThreads), 0, st, hp, nwp, wdi,
                           wds, static_cast<const uint16_t*>(nullptr), rinv, dws, static_cast<float*>(nullptr), num_tokens, R,
                           eps, static_cast<const void*>(nullptr), static_cast<const float*>(nullptr));
    }
}

// [P16-W16] Down + up pair. Host contract: hc_w16_weights_ok(w, R), 64 <= T <= 65535 (the caller's W10 gate), y != nullptr implies
// inj_out != nullptr. Enqueue-only (HipGraph-capturable); the launch counter counts one per successful pair.
// [P21] Also the token-slice worker of launch_*_tokens_p21 (num_tokens = slice count, views pre-offset, HcSpScope(full T) set).
Status hc_collapse_f_i8_w16(hipStream_t st, const HcWeights& w, uint16_t* hp, const uint16_t* nwp, uint16_t* xo,
                            const DeviceView* inj_out, float* rinv, float* dws, uint32_t num_tokens, uint32_t R, float eps,
                            const DeviceView* y, Q4DType y_dtype) {
    const auto* const wdi = static_cast<const int8_t*>(w.w_down_i8.dev_ptr);
    const auto* const wds = static_cast<const float*>(w.w_down_s.dev_ptr);
    const auto* const wui = static_cast<const int8_t*>(w.w_up_i8.dev_ptr);
    const auto* const wus = static_cast<const float*>(w.w_up_s.dev_ptr);
    const uint16_t*   wip = inj_out != nullptr ? static_cast<const uint16_t*>(w.w_inj.dev_ptr) : nullptr;
    float*            ip  = inj_out != nullptr ? static_cast<float*>(inj_out->dev_ptr) : nullptr;
    const void*       yp  = y != nullptr ? y->dev_ptr : nullptr;
    const uint32_t    vt   = hc_variant_tokens(num_tokens);
    const bool        bm32 = vt < 2048u;  // T < 2048: BM = 32 (>= 2 WGs / CU); else BM = 64 (one WG / CU, half the weight traffic)
    const uint32_t    bm   = bm32 ? kBM32 : kBM64;
    // [P24] vt >= 1024: BM = 128 (same per-token arithmetic, 0-bit-diff; W_down read once per 128 tokens) in front of BM = 32 / 64 / P21.
    const bool        bm128 = hc_pf_bm128_p24_applies(vt);
    // [P21] the BM = 64 slot runs the 16-wave register-lean twin (same tile, 0-bit-diff) on FITQ 2048 and INT8 >= 8K (avoids T=4096); BM = 32 is unchanged.
    const bool        p21  = !bm128 && !bm32 && hc_down_occ_p21_on() && (num_tokens <= 2560u || num_tokens >= 6144u);
    const uint32_t    g1   = bm128 ? detail::moe_grid_avoid_stall(1u, (num_tokens + kBM128 - 1u) / kBM128, kP21DnWaves)
                                   : detail::moe_grid_avoid_stall(1u, (num_tokens + bm - 1u) / bm, p21 ? kP21DnWaves : kWaves);
    if (bm128) {
        hc_launch_down_bm128_p24(st, g1, hp, nwp, wdi, wds, wip, rinv, dws, ip, num_tokens, R, eps, yp, y_dtype,
                                 inj_out != nullptr);
    } else if (p21) {
        hc_launch_down_p21(st, g1, hp, nwp, wdi, wds, wip, rinv, dws, ip, num_tokens, R, eps, yp, y_dtype, inj_out != nullptr);
    } else if (bm32) {
        hc_launch_down_w16<kBM32>(st, g1, hp, nwp, wdi, wds, wip, rinv, dws, ip, num_tokens, R, eps, yp, y_dtype,
                                  inj_out != nullptr);
    } else {
        hc_launch_down_w16<kBM64>(st, g1, hp, nwp, wdi, wds, wip, rinv, dws, ip, num_tokens, R, eps, yp, y_dtype,
                                  inj_out != nullptr);
    }
    Status sd = hip_err(hipGetLastError(), bm128 ? "hc_collapse_f(norm_down_wmma_i8_bm128_p24)"
                                           : p21 ? "hc_collapse_f(norm_down_wmma_i8_p21)"
                                                 : "hc_collapse_f(norm_down_wmma_i8_w16)");
    if (!sd.ok()) return sd;
    if (bm128) g_mhc_pf_bm128_p24_launches.fetch_add(1u, std::memory_order_relaxed);
    if (p21) g_mhc_down_occ_p21_launches.fetch_add(1u, std::memory_order_relaxed);
    const uint32_t gx = kFH / kFBC;
    const uint32_t gy = detail::moe_grid_avoid_stall(gx, (num_tokens + kBM64 - 1u) / kBM64, kWaves);
    hipLaunchKernelGGL(k_hc_up_mix_wmma_i8_bm64_w16, dim3(gx, gy), dim3(kThreads), 0, st, hp, nwp, wui, wus,
                       static_cast<const float*>(rinv), static_cast<const float*>(dws), xo, num_tokens, R);
    Status su = hip_err(hipGetLastError(), "hc_collapse_f(up_mix_wmma_i8_bm64_w16)");
    if (su.ok()) g_hc_prefill_i8_w16_launches.fetch_add(1u, std::memory_order_relaxed);
    return su;
}

// ---------------------------------------------------------------------------------------------------------
// [P16-W13] MAGNETO_Q4_HC_DOWN_W13 (default 1 for num_tokens < 2048; "0" = bm64_w10) & MAGNETO_Q4_HC_UP_W13 (default 0, opt-in "1"):
// High-occupancy BM = 32 prefill kernels (<= 112 VGPRs under __launch_bounds__(kThreads, 2), >= 2 WGs/CU on gfx1201,
// 0-bit-diff vs bm64_w10, PRIV = VSP = SSP = 0, LDS-only barriers):
//   * k_hc_norm_down_wmma_f16_bm32_w13: double-buffered s_f16[2][32][8] (8,960 B total LDS -> 1 barrier / 64-wide chunk),
//     immediate 16-VGPR W_down half loads around each tile pair, single transient v8f32 `c` in down32_w13_half,
//     and late hvN/nwN stage + 1-row-at-a-time w_inj dot8 after WMMAs.
//   * k_hc_up_mix_wmma_f16_bm32_w13: stages ALL of d[32, lowrank <= 256] ONCE (17,408 B total LDS, 1 single barrier for the
//     entire kernel), 1 stream at a time with 16-VGPR 32-wide W_up ping-pong, single transient `c`, late hv/nw loads after
//     q4_compiler_fence(), and (c_base, token_tile) grid ordering so adjacent blocks share the token tile / L2 working set.
// ---------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void down32_w13_half(v8f32& a0, v8f32& a1, v8f16 wf0, v8f16 wf1,
                                                const uint4 (&sf)[kBM32][8], const float (&hsc)[kBM32], uint32_t hf,
                                                uint32_t l_idx, uint32_t h_hlf, bool two) {
    const uint32_t swz = l_idx & 7u;
    const uint32_t cb  = hf * 4u + h_hlf * 2u;
    const uint32_t ca  = cb ^ swz;
    const uint32_t cc  = (cb + 1u) ^ swz;
    auto           tile = [&](v8f32& a, uint32_t row) __attribute__((always_inline)) {
        v8f32 c = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        c       = wmma_f16(wf0, u4_to_v8f16(sf[row][ca]), c);
        c       = wmma_f16(wf1, u4_to_v8f16(sf[row][cc]), c);
        const float sc = hsc[row];
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) a[e] = fmaf(c[e], sc, a[e]);
    };
    tile(a0, l_idx);
    if (two) tile(a1, 16u + l_idx);
}

template <bool kWithInj, uint32_t kWriteMode = 0u>
__global__ __launch_bounds__(kThreads, 2) void k_hc_norm_down_wmma_f16_bm32_w13(
    uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, const uint16_t* __restrict__ w_down,
    const uint16_t* __restrict__ w_inj, float* __restrict__ r_inv, float* __restrict__ d, float* inj,
    uint32_t num_tokens, uint32_t lowrank, float eps, [[maybe_unused]] const void* __restrict__ y = nullptr,
    [[maybe_unused]] const float* prev_inj = nullptr) {
    __shared__ float s_rinv[kBM32][4];     //    512 B
    __shared__ uint4 s_f16[2][kBM32][8];   //  8,192 B  (double-buffered 64-wide chunk, [tm][c ^ (tm & 7)])
    __shared__ float s_hsc[2][kBM32];      //    256 B
    static_assert(sizeof(s_rinv) + sizeof(s_f16) + sizeof(s_hsc) == 8960u, "bm32 w13 down LDS footprint");
    static_assert(kThreads == kBM32 * 8u, "one staging thread per (token, uint4 column)");
    const uint32_t t0 = blockIdx.x * kBM32;
    if (t0 >= num_tokens) return;  // block-uniform before any barrier (also stall-padding blocks)
    const uint32_t m_valid = (num_tokens - t0) < kBM32 ? (num_tokens - t0) : kBM32;
    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & 31u;
    const uint32_t wid     = tid >> 5;
    uint16_t*      hb      = h + uint64_t(t0) * kFK;

    // ---- pass 1: r_inv[t, s] (32 tokens x 4 streams = 128 rows, 16 per wave), exact bm64_w10 arithmetic ----
    if constexpr (kWriteMode == 0u) {
#pragma unroll 1
        for (uint32_t q = 0u; q < 16u; ++q) {
            const uint32_t g  = wid * 16u + q;
            const uint32_t tm = g >> 2;
            const uint32_t s  = g & 3u;
            float          r  = 0.0f;
            if (tm < m_valid) {  // wave-uniform
                const uint16_t* row = hb + uint64_t(tm) * kFK + s * kFH + lane * 8u;
                float           ss  = 0.0f;
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint4 v  = *reinterpret_cast<const uint4*>(row + i * 256u);
                    const float x0 = bf_lo(v.x), x1 = bf_hi(v.x), x2 = bf_lo(v.y), x3 = bf_hi(v.y);
                    const float x4 = bf_lo(v.z), x5 = bf_hi(v.z), x6 = bf_lo(v.w), x7 = bf_hi(v.w);
                    ss = fmaf(x0, x0, ss); ss = fmaf(x1, x1, ss); ss = fmaf(x2, x2, ss); ss = fmaf(x3, x3, ss);
                    ss = fmaf(x4, x4, ss); ss = fmaf(x5, x5, ss); ss = fmaf(x6, x6, ss); ss = fmaf(x7, x7, ss);
                }
                ss = wave32_sum(ss);
                r  = rsqrtf(ss * (1.0f / float(kFH)) + eps);
                if (lane == 0u) r_inv[uint64_t(t0 + tm) * 4u + s] = r;
            }
            if (lane == 0u) s_rinv[tm][s] = r;
        }
    } else {
        // Wave `wid` writes the exact 4 tokens (wid*4+0..3) it reads in Pass 2.
#pragma unroll 1
        for (uint32_t qt = 0u; qt < 4u; ++qt) {
            const uint32_t tm = wid * 4u + qt;
            hc_write_norm_token_row<kWriteMode>(hb, y, prev_inj, r_inv, s_rinv[tm], t0, tm, m_valid, lane, eps);
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    }
    q4_lds_barrier();
    q4_compiler_fence();

    // ---- pass 2 ----
    const uint32_t tm    = tid >> 3;  // 0..31
    const uint32_t c8    = tid & 7u;
    const bool     ok    = tm < m_valid;
    const uint32_t h_hlf = lane >> 4;
    const uint32_t l_idx = lane & 15u;
    const uint32_t r_t0  = wid * 16u;
    const uint32_t r_t1  = r_t0 + kWaves * 16u;
    const bool     has0  = r_t0 < lowrank;
    const bool     has1  = r_t1 < lowrank;
    const bool     two   = 16u < m_valid;  // wave-uniform: token tile 1 holds a valid row
    const uint16_t* hrow = hb + uint64_t(ok ? tm : 0u) * kFK + c8 * 8u;
    const uint16_t* nwp  = norm_w + c8 * 8u;
    const uint16_t* wd0  = w_down + uint64_t(has0 ? (r_t0 + l_idx) : 0u) * kFK + h_hlf * 16u;
    const uint16_t* wd1  = w_down + uint64_t(has1 ? (r_t1 + l_idx) : 0u) * kFK + h_hlf * 16u;
    const uint4     z4   = make_uint4(0u, 0u, 0u, 0u);
    const v8f32     z8   = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32           acc0_0 = z8, acc0_1 = z8;
    v8f32           acc1_0 = z8, acc1_1 = z8;
    [[maybe_unused]] float4 iaE = make_float4(0.0f, 0.0f, 0.0f, 0.0f), iaO = iaE;

    auto stage_hn = [&](uint32_t buf, uint4 hv, uint4 nw, float r, float4& x0, float4& x1)
                        __attribute__((always_inline)) {
        const float o0 = ok ? (bf_lo(hv.x) * r) * (1.0f + bf_lo(nw.x)) : 0.0f;
        const float o1 = ok ? (bf_hi(hv.x) * r) * (1.0f + bf_hi(nw.x)) : 0.0f;
        const float o2 = ok ? (bf_lo(hv.y) * r) * (1.0f + bf_lo(nw.y)) : 0.0f;
        const float o3 = ok ? (bf_hi(hv.y) * r) * (1.0f + bf_hi(nw.y)) : 0.0f;
        const float o4 = ok ? (bf_lo(hv.z) * r) * (1.0f + bf_lo(nw.z)) : 0.0f;
        const float o5 = ok ? (bf_hi(hv.z) * r) * (1.0f + bf_hi(nw.z)) : 0.0f;
        const float o6 = ok ? (bf_lo(hv.w) * r) * (1.0f + bf_lo(nw.w)) : 0.0f;
        const float o7 = ok ? (bf_hi(hv.w) * r) * (1.0f + bf_hi(nw.w)) : 0.0f;
        x0 = make_float4(o0, o1, o2, o3);
        x1 = make_float4(o4, o5, o6, o7);
        float mx = fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3)));
        mx       = fmaxf(mx, fmaxf(fmaxf(fabsf(o4), fabsf(o5)), fmaxf(fabsf(o6), fabsf(o7))));
        mx       = group8_max(mx);
        float inv_s, sc;
        f16_chunk_scale(mx, inv_s, sc);
        s_f16[buf][tm][c8 ^ (tm & 7u)] = ok ? f32x8_to_f16_u4(x0, x1, inv_s) : z4;
        if (c8 == 0u) s_hsc[buf][tm] = ok ? sc : 0.0f;
    };
    auto ld_h = [&](uint32_t kb) -> uint4 {
        return ok ? *reinterpret_cast<const uint4*>(__builtin_assume_aligned(hrow + kb, 16)) : z4;
    };
    auto ld_n = [&](uint32_t kb) -> uint4 {
        return *reinterpret_cast<const uint4*>(__builtin_assume_aligned(nwp + kb, 16));
    };
    // One w_inj row at a time (4 VGPRs peak, not 16) in exact dot8 order; compiler fences keep LLVM from issuing all 4 loads at once.
    [[maybe_unused]] auto inj_dot = [&](uint32_t kb, float4& ia, const float4& x0, const float4& x1)
                                        __attribute__((always_inline)) {
        const uint16_t* wip = w_inj + kb + c8 * 8u;
        {
            const uint4 wi = *reinterpret_cast<const uint4*>(__builtin_assume_aligned(wip, 16));
            ia.x           = dot8(wi, x0, x1, ia.x);
        }
        q4_compiler_fence();
        {
            const uint4 wi = *reinterpret_cast<const uint4*>(__builtin_assume_aligned(wip + uint64_t(kFK), 16));
            ia.y           = dot8(wi, x0, x1, ia.y);
        }
        q4_compiler_fence();
        {
            const uint4 wi = *reinterpret_cast<const uint4*>(__builtin_assume_aligned(wip + 2ull * kFK, 16));
            ia.z           = dot8(wi, x0, x1, ia.z);
        }
        q4_compiler_fence();
        {
            const uint4 wi = *reinterpret_cast<const uint4*>(__builtin_assume_aligned(wip + 3ull * kFK, 16));
            ia.w           = dot8(wi, x0, x1, ia.w);
        }
    };

    // chunk 0 -> buffer 0 (even parity: iaE)
    {
        const uint4 hv = ld_h(0u);
        const uint4 nw = ld_n(0u);
        float4      x0, x1;
        stage_hn(0u, hv, nw, s_rinv[tm][0], x0, x1);
        if constexpr (kWithInj) inj_dot(0u, iaE, x0, x1);
    }
    q4_lds_barrier();

#pragma unroll 1
    for (uint32_t kb = 0u; kb < kFK; kb += kBKC) {
        const uint32_t p        = (kb >> 6) & 1u;
        const uint32_t kn       = kb + kBKC;
        const bool     has_next = kn < kFK;
        // Half 0 (kb + 0..31): convert & consume row tile 0 before loading row tile 1 so w0/wf and w1 never overlap (-8 VGPRs).
        if (has0) {
            const uint4 w0a = *reinterpret_cast<const uint4*>(__builtin_assume_aligned(wd0 + kb, 16));
            const uint4 w0b = *reinterpret_cast<const uint4*>(__builtin_assume_aligned(wd0 + kb + 8u, 16));
            const v8f16 wf0 = u4_to_v8f16(bf_u4_to_f16_u4(w0a));
            const v8f16 wf1 = u4_to_v8f16(bf_u4_to_f16_u4(w0b));
            down32_w13_half(acc0_0, acc0_1, wf0, wf1, s_f16[p], s_hsc[p], 0u, l_idx, h_hlf, two);
        }
        q4_compiler_fence();
        if (has1) {
            const uint4 w1a = *reinterpret_cast<const uint4*>(__builtin_assume_aligned(wd1 + kb, 16));
            const uint4 w1b = *reinterpret_cast<const uint4*>(__builtin_assume_aligned(wd1 + kb + 8u, 16));
            const v8f16 wf0 = u4_to_v8f16(bf_u4_to_f16_u4(w1a));
            const v8f16 wf1 = u4_to_v8f16(bf_u4_to_f16_u4(w1b));
            down32_w13_half(acc1_0, acc1_1, wf0, wf1, s_f16[p], s_hsc[p], 0u, l_idx, h_hlf, two);
        }
        q4_compiler_fence();
        if (has0) {
            const uint4 w0a = *reinterpret_cast<const uint4*>(__builtin_assume_aligned(wd0 + kb + 32u, 16));
            const uint4 w0b = *reinterpret_cast<const uint4*>(__builtin_assume_aligned(wd0 + kb + 40u, 16));
            const v8f16 wf0 = u4_to_v8f16(bf_u4_to_f16_u4(w0a));
            const v8f16 wf1 = u4_to_v8f16(bf_u4_to_f16_u4(w0b));
            down32_w13_half(acc0_0, acc0_1, wf0, wf1, s_f16[p], s_hsc[p], 1u, l_idx, h_hlf, two);
        }
        q4_compiler_fence();
        if (has1) {
            const uint4 w1a = *reinterpret_cast<const uint4*>(__builtin_assume_aligned(wd1 + kb + 32u, 16));
            const uint4 w1b = *reinterpret_cast<const uint4*>(__builtin_assume_aligned(wd1 + kb + 40u, 16));
            const v8f16 wf0 = u4_to_v8f16(bf_u4_to_f16_u4(w1a));
            const v8f16 wf1 = u4_to_v8f16(bf_u4_to_f16_u4(w1b));
            down32_w13_half(acc1_0, acc1_1, wf0, wf1, s_f16[p], s_hsc[p], 1u, l_idx, h_hlf, two);
        }
        if (has_next) {
            q4_compiler_fence();  // W_down / WMMAs are dead: hvN / nwN / w_inj reuse their VGPRs
            const uint4 hvN = ld_h(kn);
            const uint4 nwN = ld_n(kn);
            float4      x0, x1;
            stage_hn(p ^ 1u, hvN, nwN, s_rinv[tm][kn >> 11], x0, x1);
            if constexpr (kWithInj) {
                if (p == 0u) {
                    inj_dot(kn, iaO, x0, x1);
                } else {
                    inj_dot(kn, iaE, x0, x1);
                }
            }
            q4_lds_barrier();
            q4_compiler_fence();  // keep next chunk's W_down loads below this barrier
        }
    }

    if constexpr (kWithInj) {
        const float a0 = group8_sum(iaE.x) + group8_sum(iaO.x);
        const float a1 = group8_sum(iaE.y) + group8_sum(iaO.y);
        const float a2 = group8_sum(iaE.z) + group8_sum(iaO.z);
        const float a3 = group8_sum(iaE.w) + group8_sum(iaO.w);
        if (c8 == 0u && ok) {
            float* ip = inj + uint64_t(t0 + tm) * 4u;
            ip[0]     = 2.0f * sigmoid_f32(a0 * 0.25f);
            ip[1]     = 2.0f * sigmoid_f32(a1 * 0.25f);
            ip[2]     = 2.0f * sigmoid_f32(a2 * 0.25f);
            ip[3]     = 2.0f * sigmoid_f32(a3 * 0.25f);
        }
    }
    if (l_idx < m_valid) {
        float* drow = d + uint64_t(t0 + l_idx) * lowrank + h_hlf * 8u;
        if (has0) store_silu8(drow + r_t0, acc0_0);
        if (has1) store_silu8(drow + r_t1, acc1_0);
    }
    if (16u + l_idx < m_valid) {
        float* drow = d + uint64_t(t0 + 16u + l_idx) * lowrank + h_hlf * 8u;
        if (has0) store_silu8(drow + r_t0, acc0_1);
        if (has1) store_silu8(drow + r_t1, acc1_1);
    }
}

__device__ __forceinline__ void up32_w13_half(v8f32& u0, v8f32& u1, v8f16 wf0, v8f16 wf1, const uint4 (&sd)[kBM32][32],
                                              const float (&dsc)[kBM32][4], uint32_t rk, uint32_t hf, uint32_t l_idx,
                                              uint32_t h_hlf, bool two) {
    const uint32_t swz = l_idx & 7u;
    const uint32_t cb  = (rk >> 3) + hf * 4u + h_hlf * 2u;
    const uint32_t ca  = cb ^ swz;
    const uint32_t cc  = (cb + 1u) ^ swz;
    auto           tile = [&](v8f32& u, uint32_t row) __attribute__((always_inline)) {
        v8f32 c = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        c       = wmma_f16(wf0, u4_to_v8f16(sd[row][ca]), c);
        c       = wmma_f16(wf1, u4_to_v8f16(sd[row][cc]), c);
        const float sc = dsc[row][rk >> 6];
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) u[e] = fmaf(c[e], sc, u[e]);
    };
    tile(u0, l_idx);
    if (two) tile(u1, 16u + l_idx);
}

__global__ __launch_bounds__(kThreads, 2) void k_hc_up_mix_wmma_f16_bm32_w13(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ norm_w, const uint16_t* __restrict__ w_up,
    const float* __restrict__ r_inv, const float* __restrict__ d, uint16_t* __restrict__ x_out, uint32_t num_tokens,
    uint32_t lowrank) {
    __shared__ float s_rinv[kBM32][4];  //    512 B
    __shared__ uint4 s_d[kBM32][32];    // 16,384 B  ([tm][c8 ^ (tm & 7)], c8 = r / 8 over whole lowrank <= 256)
    __shared__ float s_dsc[kBM32][4];   //    512 B  one scale per (token, 64-wide r chunk)
    static_assert(sizeof(s_rinv) + sizeof(s_d) + sizeof(s_dsc) == 17408u, "bm32 w13 up LDS footprint");
    const uint32_t t0 = blockIdx.y * kBM32;
    if (t0 >= num_tokens) return;  // block-uniform before the (only) barrier (also stall-padding blocks)
    const uint32_t m_valid = (num_tokens - t0) < kBM32 ? (num_tokens - t0) : kBM32;
    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & 31u;
    const uint32_t wid     = tid >> 5;

    if (tid < kBM32 * 4u) {
        const uint32_t tm = tid >> 2;
        const uint32_t s  = tid & 3u;
        s_rinv[tm][s]     = tm < m_valid ? r_inv[uint64_t(t0 + tm) * 4u + s] : 0.0f;
    }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t idx = q * kThreads + tid;
        const uint32_t tm  = idx >> 5;
        const uint32_t c8  = idx & 31u;
        const bool     act = (tm < m_valid) && (c8 * 8u < lowrank);
        float4         a   = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4         b   = a;
        if (act) {
            const float* dp = d + uint64_t(t0 + tm) * lowrank + c8 * 8u;
            a               = *reinterpret_cast<const float4*>(dp);
            b               = *reinterpret_cast<const float4*>(dp + 4u);
        }
        float mx = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
        mx       = fmaxf(mx, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
        mx       = group8_max(mx);
        float inv_s, sc;
        f16_chunk_scale(mx, inv_s, sc);
        s_d[tm][c8 ^ (tm & 7u)] = act ? f32x8_to_f16_u4(a, b, inv_s) : z4;
        if ((c8 & 7u) == 0u) s_dsc[tm][c8 >> 3] = (tm < m_valid) ? sc : 0.0f;
    }
    q4_lds_barrier();  // ONLY block barrier in the kernel
    q4_compiler_fence();

    const uint32_t h_hlf  = lane >> 4;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t c_base = blockIdx.x * kFBC + wid * 16u;
    const v8f32    z8     = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const bool     ok0    = l_idx < m_valid;
    const bool     ok1    = (16u + l_idx) < m_valid;
    const bool     two    = 16u < m_valid;  // wave-uniform
    v8f32          out0   = z8;
    v8f32          out1   = z8;

#pragma unroll 1
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint32_t  col  = s * kFH;
        const uint16_t* wrow = w_up + uint64_t(col + c_base + l_idx) * lowrank + h_hlf * 16u;
        v8f32           u0   = z8;
        v8f32           u1   = z8;
        uint4           wa0  = z4, wa1 = z4;
        if (h_hlf * 16u < lowrank) {
            wa0 = *reinterpret_cast<const uint4*>(wrow);
            wa1 = *reinterpret_cast<const uint4*>(wrow + 8u);
        }
#pragma unroll 1
        for (uint32_t rk = 0u; rk < lowrank; rk += kBKC) {
            const v8f16 wfa0 = u4_to_v8f16(bf_u4_to_f16_u4(wa0));
            const v8f16 wfa1 = u4_to_v8f16(bf_u4_to_f16_u4(wa1));
            uint4 wb0 = z4, wb1 = z4;
            if (rk + 32u + h_hlf * 16u < lowrank) {
                wb0 = *reinterpret_cast<const uint4*>(__builtin_assume_aligned(wrow + rk + 32u, 16));
                wb1 = *reinterpret_cast<const uint4*>(__builtin_assume_aligned(wrow + rk + 40u, 16));
            }
            up32_w13_half(u0, u1, wfa0, wfa1, s_d, s_dsc, rk, 0u, l_idx, h_hlf, two);
            const v8f16 wfb0 = u4_to_v8f16(bf_u4_to_f16_u4(wb0));
            const v8f16 wfb1 = u4_to_v8f16(bf_u4_to_f16_u4(wb1));
            const uint32_t rn  = rk + kBKC;
            uint4          na0 = z4, na1 = z4;
            if (rn < lowrank && (rn + h_hlf * 16u < lowrank)) {
                na0 = *reinterpret_cast<const uint4*>(__builtin_assume_aligned(wrow + rn, 16));
                na1 = *reinterpret_cast<const uint4*>(__builtin_assume_aligned(wrow + rn + 8u, 16));
            }
            if (rk + 32u < lowrank) {
                up32_w13_half(u0, u1, wfb0, wfb1, s_d, s_dsc, rk, 1u, l_idx, h_hlf, two);
            }
            wa0 = na0;
            wa1 = na1;
        }
        q4_compiler_fence();
        const uint4 nw  = *reinterpret_cast<const uint4*>(norm_w + col + c_base + h_hlf * 8u);
        const uint4 hv0 = ok0 ? *reinterpret_cast<const uint4*>(h + uint64_t(t0 + l_idx) * kFK + col + c_base + h_hlf * 8u) : z4;
        fold_up8(out0, u0, hv0, nw, s_rinv[l_idx][s]);
        if (two) {
            const uint4 hv1 = ok1 ? *reinterpret_cast<const uint4*>(h + uint64_t(t0 + 16u + l_idx) * kFK + col + c_base + h_hlf * 8u)
                                  : z4;
            fold_up8(out1, u1, hv1, nw, s_rinv[16u + l_idx][s]);
        }
    }
    if (ok0) {
        *reinterpret_cast<uint4*>(x_out + uint64_t(t0 + l_idx) * kFH + c_base + h_hlf * 8u) =
            make_uint4(bf_pack2(out0[0] * 0.25f, out0[1] * 0.25f), bf_pack2(out0[2] * 0.25f, out0[3] * 0.25f),
                       bf_pack2(out0[4] * 0.25f, out0[5] * 0.25f), bf_pack2(out0[6] * 0.25f, out0[7] * 0.25f));
    }
    if (ok1) {
        *reinterpret_cast<uint4*>(x_out + uint64_t(t0 + 16u + l_idx) * kFH + c_base + h_hlf * 8u) =
            make_uint4(bf_pack2(out1[0] * 0.25f, out1[1] * 0.25f), bf_pack2(out1[2] * 0.25f, out1[3] * 0.25f),
                       bf_pack2(out1[4] * 0.25f, out1[5] * 0.25f), bf_pack2(out1[6] * 0.25f, out1[7] * 0.25f));
    }
}

bool hc_up_w13_on() noexcept {
    const int ov = g_hc_up_w13_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_UP_W13");
        return e != nullptr && e[0] != '\0' && std::string_view(e) != "0";
    }();
    return enabled;
}

bool hc_down_w13_on() noexcept {
    const int ov = g_hc_down_w13_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_DOWN_W13");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

// [P16-W12] MAGNETO_Q4_HC_DOWN_W12 (default 0; "1" enables; "0" = the W10 bm64 down kernel): only meaningful inside the W10 branch (the
// launcher reads it there; yields to W13 only if MAGNETO_Q4_HC_DOWN_W13 is explicitly env-set or test-overridden). Read once per
// process; the test override (-1 env / default, 0 off, nonzero on) is host-side only and must not flip while a graph of the prefill is alive.
bool hc_down_w12_on() noexcept {
    const int ov = g_hc_down_w12_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_DOWN_W12");
        return e != nullptr && e[0] != '\0' && std::string_view(e) != "0";
    }();
    return enabled;
}

// [P16-W10] MAGNETO_Q4_HC_PREFILL_W10 (default 1; "0" = the W8 / Wave 7 bm32 down / up): read once per process; the test override
// (-1 env / default, 0 off, 1 on) is host-side only and must not flip while a graph of the prefill is alive.
bool hc_prefill_w10_on() noexcept {
    const int ov = g_hc_prefill_w10_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_PREFILL_W10");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

// [P16-W8] MAGNETO_Q4_HC_PREFILL_W8 (default 1; "0" = the Wave 7 kernels as they were): only meaningful on top of the W7 pair
// (the launcher reads it inside the W7 branch). Read once per process; the test override (-1 env / default, 0 off, 1 on) is
// host-side only and must not flip while a graph of the prefill is alive.
bool hc_prefill_w8_on() noexcept {
    const int ov = g_hc_prefill_w8_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_PREFILL_W8");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}
std::atomic<int> g_hc_up_bm64_override{-1};  // [P16-W6] MAGNETO_Q4_HC_UP_BM64 test override

// MAGNETO_Q4_HC_F16_WMMA (default 1; "0" disables): single-pass chunk-scaled FP16 WMMA for Class F mHC prefill.
bool mhc_f16_wmma_enabled() noexcept {
    const int ov = g_hc_f16_wmma_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_F16_WMMA");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

std::atomic<uint64_t> g_hc_down_w13_launches{0};
std::atomic<uint64_t> g_hc_up_w13_launches{0};
std::atomic<uint64_t> g_hc_write_down_w14_launches{0};

bool hc_write_down_w14_on() noexcept {
    const int ov = g_hc_write_down_w14_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_WRITE_DOWN_W14");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

bool hc_down_w13_env_explicit() noexcept {
    static const bool set = std::getenv("MAGNETO_Q4_HC_DOWN_W13") != nullptr;
    return set;
}

bool hc_w10_branch_active(uint32_t R) noexcept {
    const int  ov_f16    = g_hc_f16_wmma_override.load(std::memory_order_relaxed);
    const int  ov_1p     = g_hc_prefill_1pass_override.load(std::memory_order_relaxed);
    const int  ov_w10    = g_hc_prefill_w10_override.load(std::memory_order_relaxed);
    const int  ov_w8     = g_hc_prefill_w8_override.load(std::memory_order_relaxed);
    const bool use_1pass = q4_hc_prefill_1pass_enabled() && !(ov_f16 > 0 && ov_1p < 0);
    return mhc_f16_wmma_enabled() && !use_1pass && q4_hc_prefill_w7_enabled() && hc_prefill_w10_on() &&
           R <= 256u && (ov_w10 >= 0 || ov_w8 != 0);
}

bool hc_w13_force_min_tokens(uint32_t R) noexcept {
    const int ov_up = g_hc_up_w13_override.load(std::memory_order_relaxed);
    const int ov_dn = g_hc_down_w13_override.load(std::memory_order_relaxed);
    return (ov_up >= 0 || ov_dn >= 0) && hc_w10_branch_active(R);
}

enum class HcF16W10DownKind : uint8_t { None = 0, Bm64W10 = 1, Bm32W13 = 2 };

// Shared down-kernel selector for Class F W10/W13 (used by both hc_write_read_f_supported and hc_collapse_f_wmma).
HcF16W10DownKind hc_f16_w10_down_kind(uint32_t num_tokens, uint32_t R) noexcept {
    if (R == 0u || R > 256u || (R & 15u) != 0u || num_tokens > 65535u) return HcF16W10DownKind::None;
    const int  ov_f16    = g_hc_f16_wmma_override.load(std::memory_order_relaxed);
    const int  ov_1p     = g_hc_prefill_1pass_override.load(std::memory_order_relaxed);
    const bool force_w13 = hc_w13_force_min_tokens(R);
    const bool force_w64 = ov_1p >= 0 ||
                           g_hc_prefill_w7_override.load(std::memory_order_relaxed) >= 0 ||
                           g_hc_prefill_w8_override.load(std::memory_order_relaxed) >= 0 ||
                           g_hc_prefill_w10_override.load(std::memory_order_relaxed) >= 0 ||
                           g_hc_prefill_i8_w16_override.load(std::memory_order_relaxed) > 0;  // [P16-W16]
    const uint32_t fused_min_t = force_w13 ? 17u : (force_w64 ? 64u : 256u);
    if (num_tokens < fused_min_t) return HcF16W10DownKind::None;
    if (!mhc_f16_wmma_enabled()) return HcF16W10DownKind::None;
    const bool use_1pass = q4_hc_prefill_1pass_enabled() && !(ov_f16 > 0 && ov_1p < 0);
    if (use_1pass || !q4_hc_prefill_w7_enabled()) return HcF16W10DownKind::None;
    if (!(hc_w10_branch_active(R) && (num_tokens >= kBM64 || force_w13))) return HcF16W10DownKind::None;
    const int  ov_dn13   = g_hc_down_w13_override.load(std::memory_order_relaxed);
    const int  ov_dn12   = g_hc_down_w12_override.load(std::memory_order_relaxed);
    const int  ov_w10    = g_hc_prefill_w10_override.load(std::memory_order_relaxed);
    const bool yield_dn13 = (ov_dn13 < 0) &&
                            (ov_dn12 >= 0 || ov_w10 >= 0 ||
                             (!hc_down_w13_env_explicit() && hc_down_w12_on()));
    const bool use_down_w13 = hc_down_w13_on() && hc_variant_tokens(num_tokens) < 2048u && !yield_dn13;
    if (use_down_w13) return HcF16W10DownKind::Bm32W13;
    if (hc_down_w12_on()) return HcF16W10DownKind::None;
    return HcF16W10DownKind::Bm64W10;
}

bool hc_write_read_f_geometry_ok(const HcWeights& w, const DeviceView& h, const DeviceView& y, Q4DType y_dtype,
                                 const DeviceView& inj, const DeviceView& x_out, const DeviceView& workspace,
                                 uint32_t num_tokens) noexcept {
    const uint32_t H = w.hidden, S = w.hc, R = w.lowrank;
    if (num_tokens <= 16u || num_tokens > 65535u) return false;
    if (S != 4u || H != kFH || (H & 7u) != 0u || R == 0u || R > 256u || (R & 15u) != 0u) return false;
    if (y_dtype != Q4DType::BF16 && y_dtype != Q4DType::F32) return false;
    if (hc_f16_w10_down_kind(num_tokens, R) == HcF16W10DownKind::None) return false;
    const uint64_t K = uint64_t(S) * H;
    if (!fits(h, uint64_t(num_tokens) * K * 2u) || !aligned16(h)) return false;
    if (!fits(y, uint64_t(num_tokens) * H * q4_dtype_bytes(y_dtype)) || !aligned16(y)) return false;
    if (!fits(inj, uint64_t(num_tokens) * S * 4u) || !aligned16(inj)) return false;
    if (!fits(x_out, uint64_t(num_tokens) * H * 2u) || !aligned16(x_out)) return false;
    if (!fits(w.norm_w, K * 2u) || !aligned16(w.norm_w)) return false;
    if (!fits(w.w_down, uint64_t(R) * K * 2u) || !aligned16(w.w_down)) return false;
    if (!fits(w.w_up, K * R * 2u) || !aligned16(w.w_up)) return false;
    if (!fits(w.w_inj, uint64_t(S) * K * 2u) || !aligned16(w.w_inj)) return false;
    return fits(workspace, hc_class_f_workspace_bytes(num_tokens, H, S, R)) && aligned16(workspace);
}

// Fused Class F host side. Workspace: r_inv F32 [T, 4] | d F32 [T, lowrank] (a tiny prefix of the Class F layout,
// which the caller already validated). Enqueue-only (HipGraph-capturable), deterministic for a given T.
Status hc_collapse_f_wmma(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& x_out,
                          const DeviceView* inj_out, const DeviceView& workspace, uint32_t num_tokens, float eps,
                          const DeviceView* y = nullptr, Q4DType y_dtype = Q4DType::BF16) {
    const uint32_t R          = w.lowrank;
    if (y != nullptr && (inj_out == nullptr || hc_f16_w10_down_kind(num_tokens, R) == HcF16W10DownKind::None)) {
        return bad("hc_write_read_f: unsupported down path / missing inj_out");
    }
    const uint64_t rinv_bytes = q4_align256(uint64_t(num_tokens) * 4u * sizeof(float));
    const uint64_t d_bytes    = q4_align256(uint64_t(num_tokens) * R * sizeof(float));
    if (!fits(workspace, rinv_bytes + d_bytes)) return bad("class F workspace too small");
    auto* const     ws   = static_cast<uint8_t*>(workspace.dev_ptr);
    float* const    rinv = reinterpret_cast<float*>(ws);
    float* const    dws  = reinterpret_cast<float*>(ws + rinv_bytes);
    const auto      st   = static_cast<hipStream_t>(stream.native_handle());
    auto* const     hp   = static_cast<uint16_t*>(h.dev_ptr);
    const auto*     nwp  = static_cast<const uint16_t*>(w.norm_w.dev_ptr);
    const auto*     wdp  = static_cast<const uint16_t*>(w.w_down.dev_ptr);
    const auto*     wup  = static_cast<const uint16_t*>(w.w_up.dev_ptr);
    uint16_t* const xo   = static_cast<uint16_t*>(x_out.dev_ptr);
    const uint32_t  n_m  = (num_tokens + kFBM - 1u) / kFBM;

    const int  ov_bm64       = g_hc_bm64_override.load(std::memory_order_relaxed);
    const int  ov_f16        = g_hc_f16_wmma_override.load(std::memory_order_relaxed);
    const bool f16_on        = mhc_f16_wmma_enabled();
    const int  ov_1p         = g_hc_prefill_1pass_override.load(std::memory_order_relaxed);
    const bool force_1p      = ov_1p >= 0;  // test-only (see hc_collapse_f)
    // An explicit f16 override (the [9c] test's A/B: f16 = 1 vs 0, inj bit-compared) without an explicit 1PASS override keeps
    // the legacy f16 kernels (their inj is bit-identical to the BF16 path; 1PASS inj = sum_s r_s * partial_s is not).
    const bool use_1pass     = q4_hc_prefill_1pass_enabled() && !(ov_f16 > 0 && ov_1p < 0);
    // [P16-W7] Test-only: any explicit hc_set_prefill_w7_override_for_test(0 / 1) lowers the fused minimum to 64 tokens exactly
    // like the 1PASS override (production T < 256 stays on hipBLASLt, see hc_collapse_f).
    // [P16-W8] hc_set_prefill_w8_override_for_test(0 / 1) does the same.
    // [P16-W10] hc_set_prefill_w10_override_for_test(0 / 1) does the same.
    // [P16-W12] qwen4_hc_set_down_w12_override_for_test(0 / 1) does the same.
    // [P16-W13] qwen4_hc_set_up_w13_override_for_test / qwen4_hc_set_down_w13_override_for_test (0 / 1) lower fused minimum to 17 tokens
    // strictly when the W10/W13 branch itself is active.
    const bool force_w13     = hc_w13_force_min_tokens(R);
    const bool force_w7      = g_hc_prefill_w7_override.load(std::memory_order_relaxed) >= 0 ||
                               g_hc_prefill_w8_override.load(std::memory_order_relaxed) >= 0 ||
                               g_hc_prefill_w10_override.load(std::memory_order_relaxed) >= 0 ||
                               g_hc_down_w12_override.load(std::memory_order_relaxed) >= 0 ||
                               g_hc_prefill_i8_w16_override.load(std::memory_order_relaxed) > 0;  // [P16-W16]
    if (f16_on && num_tokens >= (force_w13 ? 17u : ((ov_f16 > 0 || force_1p || force_w7) ? 64u : 256u))) {
        const uint32_t n_m64 = (num_tokens + kBM64 - 1u) / kBM64;
        const uint32_t g1    = detail::moe_grid_avoid_stall(1u, n_m64, kWaves);
        if (use_1pass) {
            // [P16-W2] single pass over h (RMSNorm linearity) + BM = 64 up + mix, both chunk-scaled FP16 WMMA. The low-rank
            // rows are tiled across grid.y (kWaves * 16 rows per y-block); y-block 0 alone publishes r_inv / inj.
            const uint32_t gy_lr  = (R + kWaves * 16u - 1u) / (kWaves * 16u);
            const uint32_t g1_1p  = detail::moe_grid_avoid_stall(gy_lr, n_m64, kWaves);
            if (inj_out != nullptr) {
                hipLaunchKernelGGL((k_hc_norm_down_wmma_f16_1p_bm64<true>), dim3(g1_1p, gy_lr), dim3(kThreads), 0, st,
                                   hp, nwp, wdp, static_cast<const uint16_t*>(w.w_inj.dev_ptr), rinv, dws,
                                   static_cast<float*>(inj_out->dev_ptr), num_tokens, R, eps);
            } else {
                hipLaunchKernelGGL((k_hc_norm_down_wmma_f16_1p_bm64<false>), dim3(g1_1p, gy_lr), dim3(kThreads), 0, st,
                                   hp, nwp, wdp, static_cast<const uint16_t*>(nullptr), rinv, dws,
                                   static_cast<float*>(nullptr), num_tokens, R, eps);
            }
            Status s1 = hip_err(hipGetLastError(), "hc_collapse_f(norm_down_wmma_f16_1p)");
            if (!s1.ok()) return s1;
            const uint32_t gx1  = kFH / kFBC;
            const uint32_t gy64 = detail::moe_grid_avoid_stall(gx1, n_m64, kWaves);
            hipLaunchKernelGGL(k_hc_up_mix_wmma_f16_bm64, dim3(gx1, gy64), dim3(kThreads), 0, st, hp, nwp, wup,
                               static_cast<const float*>(rinv), static_cast<const float*>(dws), xo, num_tokens, R);
            return hip_err(hipGetLastError(), "hc_collapse_f(up_mix_wmma_f16_bm64)");
        }
        if (q4_hc_prefill_w7_enabled()) {
            // [P16-W10] BM = 64 down + up (0-bit-diff vs the bm32 pair below). An explicit W10 override wins; otherwise the env
            // default applies, except that an explicit W8 = 0 test override keeps the Wave 7 kernels reachable. T < 64 and
            // lowrank > 256 (the s_d staging bound) stay on the bm32 pair.
            const bool w10 = hc_w10_branch_active(R) && (num_tokens >= kBM64 || force_w13);
            if (w10) {
                // [P16-W16] INT8 WMMA down + up (read_f / mixer_f / write_read_f); anything unsupported falls through to W13 / W10.
                if (hc_prefill_i8_w16_on() && hc_w16_weights_ok(w, R)) {
                    return hc_collapse_f_i8_w16(st, w, hp, nwp, xo, inj_out, rinv, dws, num_tokens, R, eps, y, y_dtype);
                }
                const HcF16W10DownKind down_kind = hc_f16_w10_down_kind(num_tokens, R);
                if (down_kind == HcF16W10DownKind::Bm32W13) {
                    // [P16-W13] BM = 32 / >= 2 WGs per CU / low-VGPR double-buffered 64-wide chunk (0-bit-diff vs bm64_w10).
                    const uint32_t n_m32w13 = (num_tokens + kBM32 - 1u) / kBM32;
                    const uint32_t g1w13    = detail::moe_grid_avoid_stall(1u, n_m32w13, kWaves);
                    if (y != nullptr) {
                        const void* const  yp  = y->dev_ptr;
                        float* const       ip  = static_cast<float*>(inj_out->dev_ptr);
                        const uint16_t*    wip = static_cast<const uint16_t*>(w.w_inj.dev_ptr);
                        if (y_dtype == Q4DType::BF16) {
                            hipLaunchKernelGGL((k_hc_norm_down_wmma_f16_bm32_w13<true, 1u>), dim3(g1w13), dim3(kThreads),
                                               0, st, hp, nwp, wdp, wip, rinv, dws, ip, num_tokens, R, eps, yp, ip);
                        } else {
                            hipLaunchKernelGGL((k_hc_norm_down_wmma_f16_bm32_w13<true, 2u>), dim3(g1w13), dim3(kThreads),
                                               0, st, hp, nwp, wdp, wip, rinv, dws, ip, num_tokens, R, eps, yp, ip);
                        }
                        Status s14d = hip_err(hipGetLastError(), "hc_write_read_f(norm_down_wmma_f16_bm32_w13)");
                        if (!s14d.ok()) return s14d;
                        g_hc_down_w13_launches.fetch_add(1u, std::memory_order_relaxed);
                        g_hc_write_down_w14_launches.fetch_add(1u, std::memory_order_relaxed);
                    } else {
                        if (inj_out != nullptr) {
                            hipLaunchKernelGGL((k_hc_norm_down_wmma_f16_bm32_w13<true>), dim3(g1w13), dim3(kThreads), 0,
                                               st, hp, nwp, wdp, static_cast<const uint16_t*>(w.w_inj.dev_ptr), rinv,
                                               dws, static_cast<float*>(inj_out->dev_ptr), num_tokens, R, eps);
                        } else {
                            hipLaunchKernelGGL((k_hc_norm_down_wmma_f16_bm32_w13<false>), dim3(g1w13), dim3(kThreads), 0,
                                               st, hp, nwp, wdp, static_cast<const uint16_t*>(nullptr), rinv, dws,
                                               static_cast<float*>(nullptr), num_tokens, R, eps);
                        }
                        Status s13d = hip_err(hipGetLastError(), "hc_collapse_f(norm_down_wmma_f16_bm32_w13)");
                        if (!s13d.ok()) return s13d;
                        g_hc_down_w13_launches.fetch_add(1u, std::memory_order_relaxed);
                    }
                } else if (down_kind == HcF16W10DownKind::None && hc_down_w12_on()) {
                    // [P16-W12] BM = 32 / 2 blocks per CU / 128-wide K chunk down (0-bit-diff vs bm64_w10); same r_inv / d / inj.
                    const uint32_t n_m32w12 = (num_tokens + kBM32 - 1u) / kBM32;
                    const uint32_t g1w12    = detail::moe_grid_avoid_stall(1u, n_m32w12, kWaves);
                    if (inj_out != nullptr) {
                        hipLaunchKernelGGL((k_hc_norm_down_wmma_f16_bm32_w12<true>), dim3(g1w12), dim3(kThreads), 0, st, hp,
                                           nwp, wdp, static_cast<const uint16_t*>(w.w_inj.dev_ptr), rinv, dws,
                                           static_cast<float*>(inj_out->dev_ptr), num_tokens, R, eps);
                    } else {
                        hipLaunchKernelGGL((k_hc_norm_down_wmma_f16_bm32_w12<false>), dim3(g1w12), dim3(kThreads), 0, st, hp,
                                           nwp, wdp, static_cast<const uint16_t*>(nullptr), rinv, dws,
                                           static_cast<float*>(nullptr), num_tokens, R, eps);
                    }
                    Status s12 = hip_err(hipGetLastError(), "hc_collapse_f(norm_down_wmma_f16_bm32_w12)");
                    if (!s12.ok()) return s12;
                } else {
                    if (y != nullptr) {
                        const void* const  yp  = y->dev_ptr;
                        float* const       ip  = static_cast<float*>(inj_out->dev_ptr);
                        const uint16_t*    wip = static_cast<const uint16_t*>(w.w_inj.dev_ptr);
                        if (y_dtype == Q4DType::BF16) {
                            hipLaunchKernelGGL((k_hc_norm_down_wmma_f16_bm64_w10<true, 1u>), dim3(g1), dim3(kThreads),
                                               0, st, hp, nwp, wdp, wip, rinv, dws, ip, num_tokens, R, eps, yp, ip);
                        } else {
                            hipLaunchKernelGGL((k_hc_norm_down_wmma_f16_bm64_w10<true, 2u>), dim3(g1), dim3(kThreads),
                                               0, st, hp, nwp, wdp, wip, rinv, dws, ip, num_tokens, R, eps, yp, ip);
                        }
                        Status s14 = hip_err(hipGetLastError(), "hc_write_read_f(norm_down_wmma_f16_bm64_w10)");
                        if (!s14.ok()) return s14;
                        g_hc_write_down_w14_launches.fetch_add(1u, std::memory_order_relaxed);
                    } else {
                        if (inj_out != nullptr) {
                            hipLaunchKernelGGL((k_hc_norm_down_wmma_f16_bm64_w10<true>), dim3(g1), dim3(kThreads), 0, st, hp, nwp,
                                               wdp, static_cast<const uint16_t*>(w.w_inj.dev_ptr), rinv, dws,
                                               static_cast<float*>(inj_out->dev_ptr), num_tokens, R, eps);
                        } else {
                            hipLaunchKernelGGL((k_hc_norm_down_wmma_f16_bm64_w10<false>), dim3(g1), dim3(kThreads), 0, st, hp, nwp,
                                               wdp, static_cast<const uint16_t*>(nullptr), rinv, dws, static_cast<float*>(nullptr),
                                               num_tokens, R, eps);
                        }
                        Status s10 = hip_err(hipGetLastError(), "hc_collapse_f(norm_down_wmma_f16_bm64_w10)");
                        if (!s10.ok()) return s10;
                    }
                }
                const int  ov_w10     = g_hc_prefill_w10_override.load(std::memory_order_relaxed);
                const int  ov_up13    = g_hc_up_w13_override.load(std::memory_order_relaxed);
                const bool yield_up13 = (ov_up13 < 0) && (ov_w10 >= 0);
                if (hc_up_w13_on() && R <= 256u && !yield_up13) {  // outer gate ensures num_tokens >= 17u
                    const uint32_t gx13     = kFH / kFBC;
                    const uint32_t n_m32w13 = (num_tokens + kBM32 - 1u) / kBM32;
                    const uint32_t gy13     = detail::moe_grid_avoid_stall(gx13, n_m32w13, kWaves);
                    hipLaunchKernelGGL(k_hc_up_mix_wmma_f16_bm32_w13, dim3(gx13, gy13), dim3(kThreads), 0, st, hp, nwp, wup,
                                       static_cast<const float*>(rinv), static_cast<const float*>(dws), xo, num_tokens, R);
                    Status s13u = hip_err(hipGetLastError(), "hc_collapse_f(up_mix_wmma_f16_bm32_w13)");
                    if (s13u.ok()) g_hc_up_w13_launches.fetch_add(1u, std::memory_order_relaxed);
                    return s13u;
                }
                const uint32_t gx10 = kFH / kFBC;
                const uint32_t gy10 = detail::moe_grid_avoid_stall(gx10, n_m64, kWaves);
                hipLaunchKernelGGL(k_hc_up_mix_wmma_f16_bm64_w10, dim3(gx10, gy10), dim3(kThreads), 0, st, hp, nwp, wup,
                                   static_cast<const float*>(rinv), static_cast<const float*>(dws), xo, num_tokens, R);
                return hip_err(hipGetLastError(), "hc_collapse_f(up_mix_wmma_f16_bm64_w10)");
            }
            // [P16-W7] BM = 32 down (2 WG / CU, direct-register W_down, double-buffered staging, 1 barrier / chunk) + BM = 32 up
            // (d staged once for all 4 streams, direct-register W_up). Same r_inv [T, 4] / d [T, lowrank] layout as Wave 6.
            const uint32_t n_m32 = (num_tokens + kBM32 - 1u) / kBM32;
            const uint32_t g1w   = detail::moe_grid_avoid_stall(1u, n_m32, kWaves);
            // [P16-W8] bit-identical live-range reshuffle of the same two kernels (w_inj / h / norm_w loads issued late).
            const bool w8 = hc_prefill_w8_on();
            if (inj_out != nullptr) {
                if (w8) {
                    hipLaunchKernelGGL((k_hc_norm_down_wmma_f16_bm32_w7<true, true>), dim3(g1w), dim3(kThreads), 0, st, hp,
                                       nwp, wdp, static_cast<const uint16_t*>(w.w_inj.dev_ptr), rinv, dws,
                                       static_cast<float*>(inj_out->dev_ptr), num_tokens, R, eps);
                } else {
                    hipLaunchKernelGGL((k_hc_norm_down_wmma_f16_bm32_w7<true, false>), dim3(g1w), dim3(kThreads), 0, st, hp,
                                       nwp, wdp, static_cast<const uint16_t*>(w.w_inj.dev_ptr), rinv, dws,
                                       static_cast<float*>(inj_out->dev_ptr), num_tokens, R, eps);
                }
            } else {  // no w_inj: the W8 kernel would be the same code, so both settings run the Wave 7 instance
                hipLaunchKernelGGL((k_hc_norm_down_wmma_f16_bm32_w7<false, false>), dim3(g1w), dim3(kThreads), 0, st, hp, nwp,
                                   wdp, static_cast<const uint16_t*>(nullptr), rinv, dws, static_cast<float*>(nullptr),
                                   num_tokens, R, eps);
            }
            Status sw = hip_err(hipGetLastError(), "hc_collapse_f(norm_down_wmma_f16_bm32_w7)");
            if (!sw.ok()) return sw;
            const uint32_t gxw = kFH / kFBC;
            const uint32_t gyw = detail::moe_grid_avoid_stall(gxw, n_m32, kWaves);
            if (w8) {
                hipLaunchKernelGGL((k_hc_up_mix_wmma_f16_bm32_w7<true>), dim3(gxw, gyw), dim3(kThreads), 0, st, hp, nwp, wup,
                                   static_cast<const float*>(rinv), static_cast<const float*>(dws), xo, num_tokens, R);
            } else {
                hipLaunchKernelGGL((k_hc_up_mix_wmma_f16_bm32_w7<false>), dim3(gxw, gyw), dim3(kThreads), 0, st, hp, nwp, wup,
                                   static_cast<const float*>(rinv), static_cast<const float*>(dws), xo, num_tokens, R);
            }
            return hip_err(hipGetLastError(), "hc_collapse_f(up_mix_wmma_f16_bm32_w7)");
        }
        if (inj_out != nullptr) {
            hipLaunchKernelGGL((k_hc_norm_down_wmma_f16_bm64<true>), dim3(g1), dim3(kThreads), 0, st, hp, nwp, wdp,
                               static_cast<const uint16_t*>(w.w_inj.dev_ptr), rinv, dws,
                               static_cast<float*>(inj_out->dev_ptr), num_tokens, R, eps);
        } else {
            hipLaunchKernelGGL((k_hc_norm_down_wmma_f16_bm64<false>), dim3(g1), dim3(kThreads), 0, st, hp, nwp, wdp,
                               static_cast<const uint16_t*>(nullptr), rinv, dws, static_cast<float*>(nullptr),
                               num_tokens, R, eps);
        }
        Status sd = hip_err(hipGetLastError(), "hc_collapse_f(norm_down_wmma_f16)");
        if (!sd.ok()) return sd;

        if (q4_hc_up_bm64_enabled()) {
            // [P16-W6] BM = 64 up + mix over the legacy down's r_inv / d (same layout and meaning as the 1-pass kernel's).
            const uint32_t gx1  = kFH / kFBC;
            const uint32_t gy64 = detail::moe_grid_avoid_stall(gx1, n_m64, kWaves);
            hipLaunchKernelGGL(k_hc_up_mix_wmma_f16_bm64, dim3(gx1, gy64), dim3(kThreads), 0, st, hp, nwp, wup,
                               static_cast<const float*>(rinv), static_cast<const float*>(dws), xo, num_tokens, R);
            return hip_err(hipGetLastError(), "hc_collapse_f(up_mix_wmma_f16_bm64)");
        }
        const uint32_t gx    = kFH / kFBC;
        const uint32_t n_m32 = (num_tokens + kBM32 - 1u) / kBM32;
        const uint32_t gy32  = detail::moe_grid_avoid_stall(gx, n_m32, kWaves);
        hipLaunchKernelGGL(k_hc_up_mix_wmma_f16_bm32, dim3(gx, gy32), dim3(kThreads), 0, st, hp, nwp, wup,
                           static_cast<const float*>(rinv), static_cast<const float*>(dws), xo, num_tokens, R);
        return hip_err(hipGetLastError(), "hc_collapse_f(up_mix_wmma_f16)");
    }

    const bool bm64_on       = mhc_bm64_enabled();
    const bool bm32_on       = mhc_bm32_enabled();
    const bool use_down_bm64 = bm64_on && (num_tokens >= (ov_bm64 > 0 ? 256u : 2048u));
    const bool use_up_bm64   = bm64_on && (num_tokens >= 256u);

    if (use_down_bm64 || use_up_bm64 || (num_tokens >= kBM32 && bm32_on)) {
        if (use_down_bm64) {
            const uint32_t n_m64 = (num_tokens + kBM64 - 1u) / kBM64;
            const uint32_t g1    = detail::moe_grid_avoid_stall(1u, n_m64, kWaves);
            if (inj_out != nullptr) {
                hipLaunchKernelGGL((k_hc_norm_down_wmma_f_bm64<true>), dim3(g1), dim3(kThreads), 0, st, hp, nwp, wdp,
                                   static_cast<const uint16_t*>(w.w_inj.dev_ptr), rinv, dws,
                                   static_cast<float*>(inj_out->dev_ptr), num_tokens, R, eps);
            } else {
                hipLaunchKernelGGL((k_hc_norm_down_wmma_f_bm64<false>), dim3(g1), dim3(kThreads), 0, st, hp, nwp, wdp,
                                   static_cast<const uint16_t*>(nullptr), rinv, dws, static_cast<float*>(nullptr),
                                   num_tokens, R, eps);
            }
        } else if (num_tokens >= kBM32 && bm32_on) {
            const uint32_t n_m32 = (num_tokens + kBM32 - 1u) / kBM32;
            const uint32_t g1    = detail::moe_grid_avoid_stall(1u, n_m32, kWaves);
            if (inj_out != nullptr) {
                hipLaunchKernelGGL((k_hc_norm_down_wmma_f_bm32<true>), dim3(g1), dim3(kThreads), 0, st, hp, nwp, wdp,
                                   static_cast<const uint16_t*>(w.w_inj.dev_ptr), rinv, dws,
                                   static_cast<float*>(inj_out->dev_ptr), num_tokens, R, eps);
            } else {
                hipLaunchKernelGGL((k_hc_norm_down_wmma_f_bm32<false>), dim3(g1), dim3(kThreads), 0, st, hp, nwp, wdp,
                                   static_cast<const uint16_t*>(nullptr), rinv, dws, static_cast<float*>(nullptr),
                                   num_tokens, R, eps);
            }
        } else {
            const uint32_t g1 = detail::moe_grid_avoid_stall(1u, n_m, kWaves);
            if (inj_out != nullptr) {
                hipLaunchKernelGGL((k_hc_norm_down_wmma_f<true>), dim3(g1), dim3(kThreads), 0, st, hp, nwp, wdp,
                                   static_cast<const uint16_t*>(w.w_inj.dev_ptr), rinv, dws,
                                   static_cast<float*>(inj_out->dev_ptr), num_tokens, R, eps);
            } else {
                hipLaunchKernelGGL((k_hc_norm_down_wmma_f<false>), dim3(g1), dim3(kThreads), 0, st, hp, nwp, wdp,
                                   static_cast<const uint16_t*>(nullptr), rinv, dws, static_cast<float*>(nullptr),
                                   num_tokens, R, eps);
            }
        }
        Status sd = hip_err(hipGetLastError(), "hc_collapse_f(norm_down_wmma)");
        if (!sd.ok()) return sd;

        const uint32_t gx = kFH / kFBC;
        if (use_up_bm64) {
            const uint32_t n_m64 = (num_tokens + kBM64 - 1u) / kBM64;
            const uint32_t gy64  = detail::moe_grid_avoid_stall(gx, n_m64, kWaves);
            hipLaunchKernelGGL(k_hc_up_mix_wmma_f_bm64, dim3(gx, gy64), dim3(kThreads), 0, st, hp, nwp, wup,
                               static_cast<const float*>(rinv), static_cast<const float*>(dws), xo, num_tokens, R);
        } else if (num_tokens >= kBM32 && bm32_on) {
            const uint32_t n_m32 = (num_tokens + kBM32 - 1u) / kBM32;
            const uint32_t gy32  = detail::moe_grid_avoid_stall(gx, n_m32, kWaves);
            hipLaunchKernelGGL(k_hc_up_mix_wmma_f_bm32, dim3(gx, gy32), dim3(kThreads), 0, st, hp, nwp, wup,
                               static_cast<const float*>(rinv), static_cast<const float*>(dws), xo, num_tokens, R);
        } else {
            const uint32_t gy = detail::moe_grid_avoid_stall(gx, n_m, kWaves);
            hipLaunchKernelGGL(k_hc_up_mix_wmma_f, dim3(gx, gy), dim3(kThreads), 0, st, hp, nwp, wup,
                               static_cast<const float*>(rinv), static_cast<const float*>(dws), xo, num_tokens, R);
        }
        return hip_err(hipGetLastError(), "hc_collapse_f(up_mix_wmma)");
    }

    // T = 4096: 256 tiles x 8 = 2048 waves -> padded to 265 blocks (2120 waves).
    const uint32_t g1 = detail::moe_grid_avoid_stall(1u, n_m, kWaves);
    if (inj_out != nullptr) {
        hipLaunchKernelGGL((k_hc_norm_down_wmma_f<true>), dim3(g1), dim3(kThreads), 0, st, hp, nwp, wdp,
                           static_cast<const uint16_t*>(w.w_inj.dev_ptr), rinv, dws,
                           static_cast<float*>(inj_out->dev_ptr), num_tokens, R, eps);
    } else {
        hipLaunchKernelGGL((k_hc_norm_down_wmma_f<false>), dim3(g1), dim3(kThreads), 0, st, hp, nwp, wdp,
                           static_cast<const uint16_t*>(nullptr), rinv, dws, static_cast<float*>(nullptr), num_tokens,
                           R, eps);
    }
    Status s = hip_err(hipGetLastError(), "hc_collapse_f(norm_down_wmma)");
    if (!s.ok()) return s;
    // T = 4096: 16 x 256 x 8 = 32,768 waves (16 x 2048) -> gy padded out of the window.
    const uint32_t gx = kFH / kFBC;
    const uint32_t gy = detail::moe_grid_avoid_stall(gx, n_m, kWaves);
    hipLaunchKernelGGL(k_hc_up_mix_wmma_f, dim3(gx, gy), dim3(kThreads), 0, st, hp, nwp, wup,
                       static_cast<const float*>(rinv), static_cast<const float*>(dws), xo, num_tokens, R);
    return hip_err(hipGetLastError(), "hc_collapse_f(up_mix_wmma)");
}

// ---------------------------------------------------------------------------------------------------------
// Exact int8->bf16 WMMA hc_i8 for !rows_exact small/medium batches T in [9, 16] (e.g. c=16 decode):
//   MAGNETO_Q4_HC_I8_WMMA_HILO (default 1 = full hi+lo & 16 KiB LDS; 0 = hi-only BF16 WMMA, 1x WMMA ops & 8 KiB LDS).
//   - k_hc_down_x_i8_wmma_p1<kWithInj, kHiLo>: Split-K=4 over K=8192, grid (R/16 + kWithInj, 4) = 64..68 blocks.
//     Stages hn[T, 128] (hi-only or hi+lo) in LDS; each wave reads uint2 (8 int8) of w_down_i8 directly into
//     i8x8_to_v8bf16 + wmma_bf16. kWithInj tail block accumulates exact BF16 w_inj F32 dots across 256 threads.
//   - k_hc_down_x_i8_wmma_p2<kWithInj>: reduces the 4 Split-K partials -> w_down_s / 4 + silu -> dws (& inj).
//   - k_hc_up_mix_x_i8_wmma<kHiLo>: grid (H/32 = 64) blocks x 8 waves (s = wid & 3, c16 = wid >> 2); stages dws[T, R]
//     (hi-only or hi+lo) once, runs w_up_i8 WMMA across K=R, scales by w_up_s, folds sigmoid * hn, reduces over
//     s=0..3 -> BF16.
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kI8WmmaSplits = 4u;

template <bool kHiLo>
struct DownSharedHL;
template <>
struct DownSharedHL<true> {
    uint4 hi[2][kFBM][16];
    uint4 lo[2][kFBM][16];
};
template <>
struct DownSharedHL<false> {
    uint4 hi[2][kFBM][16];
};

template <bool kHiLo>
struct UpSharedLo {
    uint4 dlo[kFBM][32];  // 8 KiB
};
template <>
struct UpSharedLo<false> {
    uint32_t unused;
};

template <bool kWithInj, bool kHiLo>
__global__ __launch_bounds__(kThreads) void k_hc_down_x_i8_wmma_p1(
    const float* __restrict__ hn, const int8_t* __restrict__ w_down_i8, const uint16_t* __restrict__ w_inj,
    float* __restrict__ partial, float* __restrict__ partial_inj, uint32_t num_tokens, uint32_t lowrank) {
    constexpr uint32_t kSliceK = kFK / kI8WmmaSplits;  // 2048
    const uint32_t     r_tiles = lowrank >> 4;
    const uint32_t     b_tile  = blockIdx.x;
    const uint32_t     split   = blockIdx.y;
    const uint32_t     tid     = threadIdx.x;
    const uint32_t     lane    = tid & 31u;
    const uint32_t     wid     = tid >> 5;
    const uint32_t     k0_sp   = split * kSliceK;

    if (b_tile < r_tiles) {
        union DownShared {
            DownSharedHL<kHiLo> hl;                      // 16 KiB (hi+lo) or 8 KiB (hi-only)
            float               red[8][kFBM][16];        // 8 KiB, aliases hl
        };
        __shared__ DownShared sh;

        const uint32_t r0     = b_tile * 16u;
        const uint32_t tm     = tid >> 4;
        const uint32_t c8     = tid & 15u;
        const bool     tm_ok  = tm < num_tokens;
        const uint32_t l_idx  = lane & 15u;
        const uint32_t h_hlf  = lane >> 4;
        const uint4    z4     = make_uint4(0u, 0u, 0u, 0u);
        v8f32          acc_hi = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        [[maybe_unused]] v8f32 acc_lo = acc_hi;

        auto load_hn_128 = [&](uint32_t k_cur, float4& a, float4& b) {
            if (tm_ok) {
                const float* xp = hn + uint64_t(tm) * kFK + k_cur + c8 * 8u;
                a = *reinterpret_cast<const float4*>(xp);
                b = *reinterpret_cast<const float4*>(xp + 4u);
            } else {
                a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                b = a;
            }
        };
        auto store_hl = [&](uint32_t buf_idx, const float4& a, const float4& b) {
            uint4 hi = z4;
            if (tm_ok) {
                hi = make_uint4(bf_pack2(a.x, a.y), bf_pack2(a.z, a.w), bf_pack2(b.x, b.y), bf_pack2(b.z, b.w));
            }
            sh.hl.hi[buf_idx][tm][c8 ^ tm] = hi;
            if constexpr (kHiLo) {
                uint4 lo = z4;
                if (tm_ok) {
                    lo = make_uint4(bf_pack2(a.x - bf_lo(hi.x), a.y - bf_hi(hi.x)),
                                    bf_pack2(a.z - bf_lo(hi.y), a.w - bf_hi(hi.y)),
                                    bf_pack2(b.x - bf_lo(hi.z), b.y - bf_hi(hi.z)),
                                    bf_pack2(b.z - bf_lo(hi.w), b.w - bf_hi(hi.w)));
                }
                sh.hl.lo[buf_idx][tm][c8 ^ tm] = lo;
            }
        };

        float4 a0, b0;
        load_hn_128(k0_sp, a0, b0);
        store_hl(0u, a0, b0);
        const uint64_t w_base = uint64_t(r0 + l_idx) * kFK + k0_sp + wid * 16u + h_hlf * 8u;
        uint2          wv_cur = *reinterpret_cast<const uint2*>(w_down_i8 + w_base);
        q4_lds_barrier();

        uint32_t buf = 0u;
        for (uint32_t kc = 0u; kc < kSliceK; kc += 128u) {
            const bool has_next = (kc + 128u) < kSliceK;
            float4     an, bn;
            uint2      wv_nxt = make_uint2(0u, 0u);
            if (has_next) {
                load_hn_128(k0_sp + kc + 128u, an, bn);
                wv_nxt = *reinterpret_cast<const uint2*>(w_down_i8 + w_base + kc + 128u);
            }
            const v8bf16   wf = i8x8_to_v8bf16(wv_cur);
            const uint32_t xc = (wid * 2u + h_hlf) ^ l_idx;
            acc_hi = wmma_bf16(wf, u4_to_v8bf16(sh.hl.hi[buf][l_idx][xc]), acc_hi);
            if constexpr (kHiLo) {
                acc_lo = wmma_bf16(wf, u4_to_v8bf16(sh.hl.lo[buf][l_idx][xc]), acc_lo);
            }
            if (has_next) {
                store_hl(buf ^ 1u, an, bn);
                q4_lds_barrier();
                buf ^= 1u;
                wv_cur = wv_nxt;
            }
        }
        q4_lds_barrier();
        v8f32 acc = acc_hi;
        if constexpr (kHiLo) acc += acc_lo;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) sh.red[wid][l_idx][h_hlf * 8u + j] = acc[j];
        q4_lds_barrier();

        if (tid < num_tokens * 16u) {
            const uint32_t t = tid >> 4;
            const uint32_t r = tid & 15u;
            float          s = sh.red[0][t][r];
#pragma unroll
            for (uint32_t w = 1u; w < kWaves; ++w) s += sh.red[w][t][r];
            partial[(uint64_t(split) * num_tokens + t) * lowrank + r0 + r] = s;
        }
    } else if constexpr (kWithInj) {
        if (b_tile == r_tiles) {
            __shared__ float s_inj_red[kFBM][4][kWaves];
            const uint64_t   k_col = uint64_t(k0_sp) + tid * 8u;
            const uint4      wi0   = *reinterpret_cast<const uint4*>(w_inj + k_col);
            const uint4      wi1   = *reinterpret_cast<const uint4*>(w_inj + uint64_t(kFK) + k_col);
            const uint4      wi2   = *reinterpret_cast<const uint4*>(w_inj + 2ull * kFK + k_col);
            const uint4      wi3   = *reinterpret_cast<const uint4*>(w_inj + 3ull * kFK + k_col);
            for (uint32_t t = 0u; t < num_tokens; ++t) {
                const float* xp = hn + uint64_t(t) * kFK + k_col;
                const float4 x0 = *reinterpret_cast<const float4*>(xp);
                const float4 x1 = *reinterpret_cast<const float4*>(xp + 4u);
                const float  d0 = wave32_sum(dot8(wi0, x0, x1, 0.0f));
                const float  d1 = wave32_sum(dot8(wi1, x0, x1, 0.0f));
                const float  d2 = wave32_sum(dot8(wi2, x0, x1, 0.0f));
                const float  d3 = wave32_sum(dot8(wi3, x0, x1, 0.0f));
                if (lane == 0u) {
                    s_inj_red[t][0][wid] = d0;
                    s_inj_red[t][1][wid] = d1;
                    s_inj_red[t][2][wid] = d2;
                    s_inj_red[t][3][wid] = d3;
                }
            }
            q4_lds_barrier();
            if (tid < num_tokens * 4u) {
                const uint32_t t = tid >> 2;
                const uint32_t s = tid & 3u;
                float          acc = s_inj_red[t][s][0];
#pragma unroll
                for (uint32_t w = 1u; w < kWaves; ++w) acc += s_inj_red[t][s][w];
                partial_inj[(uint64_t(split) * num_tokens + t) * 4u + s] = acc;
            }
        }
    }
}

template <bool kWithInj>
__global__ __launch_bounds__(kThreads) void k_hc_down_x_i8_wmma_p2(
    const float* __restrict__ partial, const float* __restrict__ partial_inj, const float* __restrict__ w_down_s,
    float* __restrict__ dws, float* __restrict__ inj, uint32_t num_tokens, uint32_t lowrank) {
    const uint32_t r_tiles = lowrank >> 4;
    const uint32_t b_tile  = blockIdx.x;
    const uint32_t tid     = threadIdx.x;
    if (b_tile < r_tiles) {
        if (tid < num_tokens * 16u) {
            const uint32_t t = tid >> 4;
            const uint32_t r = b_tile * 16u + (tid & 15u);
            const uint64_t s_stride = uint64_t(num_tokens) * lowrank;
            float          sum      = partial[uint64_t(t) * lowrank + r];
#pragma unroll
            for (uint32_t sp = 1u; sp < kI8WmmaSplits; ++sp) {
                sum += partial[uint64_t(sp) * s_stride + uint64_t(t) * lowrank + r];
            }
            dws[uint64_t(t) * lowrank + r] = silu_f32_fast((sum * w_down_s[r]) * 0.25f);
        }
    } else if constexpr (kWithInj) {
        if (b_tile == r_tiles && tid < num_tokens * 4u) {
            const uint32_t t        = tid >> 2;
            const uint32_t s        = tid & 3u;
            const uint64_t s_stride = uint64_t(num_tokens) * 4u;
            float          sum      = partial_inj[uint64_t(t) * 4u + s];
#pragma unroll
            for (uint32_t sp = 1u; sp < kI8WmmaSplits; ++sp) {
                sum += partial_inj[uint64_t(sp) * s_stride + uint64_t(t) * 4u + s];
            }
            inj[uint64_t(t) * 4u + s] = 2.0f * sigmoid_f32(sum * 0.25f);
        }
    }
}

template <bool kHiLo>
__global__ __launch_bounds__(kThreads) void k_hc_up_mix_x_i8_wmma(
    const float* __restrict__ hn, const float* __restrict__ dws, const int8_t* __restrict__ w_up_i8,
    const float* __restrict__ w_up_s, uint16_t* __restrict__ x_out, uint32_t num_tokens, uint32_t lowrank) {
    __shared__ UpSharedLo<kHiLo> s_lo_buf;  // 8 KiB when kHiLo, 4 B unused otherwise
    (void)s_lo_buf;
    __shared__ union {
        uint4 dhi[kFBM][32];           // 8 KiB
        float acc[4][kFBM][32];        // 8 KiB
    } sh;

    const uint32_t tid = threadIdx.x;
    const uint32_t r8  = lowrank >> 3;
    for (uint32_t idx = tid; idx < kFBM * r8; idx += kThreads) {
        const uint32_t tm = idx / r8;
        const uint32_t c8 = idx % r8;
        float4         a  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4         b  = a;
        if (tm < num_tokens) {
            const float* dp = dws + uint64_t(tm) * lowrank + c8 * 8u;
            a = *reinterpret_cast<const float4*>(dp);
            b = *reinterpret_cast<const float4*>(dp + 4u);
        }
        const uint4 hi = make_uint4(bf_pack2(a.x, a.y), bf_pack2(a.z, a.w), bf_pack2(b.x, b.y), bf_pack2(b.z, b.w));
        sh.dhi[tm][c8 ^ tm] = hi;
        if constexpr (kHiLo) {
            const uint4 lo = make_uint4(bf_pack2(a.x - bf_lo(hi.x), a.y - bf_hi(hi.x)),
                                        bf_pack2(a.z - bf_lo(hi.y), a.w - bf_hi(hi.y)),
                                        bf_pack2(b.x - bf_lo(hi.z), b.y - bf_hi(hi.z)),
                                        bf_pack2(b.z - bf_lo(hi.w), b.w - bf_hi(hi.w)));
            s_lo_buf.dlo[tm][c8 ^ tm] = lo;
        }
    }
    q4_lds_barrier();

    const uint32_t lane   = tid & 31u;
    const uint32_t wid    = tid >> 5;
    const uint32_t s      = wid & 3u;
    const uint32_t c16    = wid >> 2;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t h_hlf  = lane >> 4;
    const uint32_t c_tile = blockIdx.x * 32u + c16 * 16u;
    v8f32          u_hi   = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    [[maybe_unused]] v8f32 u_lo = u_hi;

    const int8_t* w_base = w_up_i8 + uint64_t(s * kFH + c_tile + l_idx) * lowrank + h_hlf * 8u;
    uint2         wv_cur = *reinterpret_cast<const uint2*>(w_base);
#pragma unroll 1
    for (uint32_t rk = 0u; rk < lowrank; rk += 16u) {
        uint2 wv_nxt = make_uint2(0u, 0u);
        if (rk + 16u < lowrank) {
            wv_nxt = *reinterpret_cast<const uint2*>(w_base + rk + 16u);
        }
        const v8bf16   wf = i8x8_to_v8bf16(wv_cur);
        const uint32_t xc = ((rk >> 3) + h_hlf) ^ l_idx;
        u_hi = wmma_bf16(wf, u4_to_v8bf16(sh.dhi[l_idx][xc]), u_hi);
        if constexpr (kHiLo) {
            u_lo = wmma_bf16(wf, u4_to_v8bf16(s_lo_buf.dlo[l_idx][xc]), u_lo);
        }
        wv_cur = wv_nxt;
    }
    q4_lds_barrier();  // ensure all waves finished reading sh.dhi before reusing sh.acc

    if (l_idx < num_tokens) {
        v8f32 u = u_hi;
        if constexpr (kHiLo) u += u_lo;
        const float* wsp = w_up_s + s * kFH + c_tile + h_hlf * 8u;
        const float4 ws0 = *reinterpret_cast<const float4*>(wsp);
        const float4 ws1 = *reinterpret_cast<const float4*>(wsp + 4u);
        const float* hnp = hn + uint64_t(l_idx) * kFK + s * kFH + c_tile + h_hlf * 8u;
        const float4 hn0 = *reinterpret_cast<const float4*>(hnp);
        const float4 hn1 = *reinterpret_cast<const float4*>(hnp + 4u);
        const uint32_t c_off = c16 * 16u + h_hlf * 8u;
        sh.acc[s][l_idx][c_off + 0u] = sigmoid_f32_fast(u[0] * ws0.x) * hn0.x;
        sh.acc[s][l_idx][c_off + 1u] = sigmoid_f32_fast(u[1] * ws0.y) * hn0.y;
        sh.acc[s][l_idx][c_off + 2u] = sigmoid_f32_fast(u[2] * ws0.z) * hn0.z;
        sh.acc[s][l_idx][c_off + 3u] = sigmoid_f32_fast(u[3] * ws0.w) * hn0.w;
        sh.acc[s][l_idx][c_off + 4u] = sigmoid_f32_fast(u[4] * ws1.x) * hn1.x;
        sh.acc[s][l_idx][c_off + 5u] = sigmoid_f32_fast(u[5] * ws1.y) * hn1.y;
        sh.acc[s][l_idx][c_off + 6u] = sigmoid_f32_fast(u[6] * ws1.z) * hn1.z;
        sh.acc[s][l_idx][c_off + 7u] = sigmoid_f32_fast(u[7] * ws1.w) * hn1.w;
    }
    q4_lds_barrier();

    if (tid < num_tokens * 4u) {
        const uint32_t t   = tid >> 2;
        const uint32_t c8  = (tid & 3u) * 8u;
        float          v[8];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) v[j] = sh.acc[0][t][c8 + j];
#pragma unroll
        for (uint32_t ss = 1u; ss < 4u; ++ss) {
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) v[j] += sh.acc[ss][t][c8 + j];
        }
        *reinterpret_cast<uint4*>(x_out + uint64_t(t) * kFH + blockIdx.x * 32u + c8) = make_uint4(
            bf_pack2(v[0] * 0.25f, v[1] * 0.25f), bf_pack2(v[2] * 0.25f, v[3] * 0.25f),
            bf_pack2(v[4] * 0.25f, v[5] * 0.25f), bf_pack2(v[6] * 0.25f, v[7] * 0.25f));
    }
}

bool hc_i8_wmma_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_I8_WMMA");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

bool hc_i8_wmma_hilo_enabled() noexcept {
    const int ov = g_hc_i8_wmma_hilo_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_I8_WMMA_HILO");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

// ---------------------------------------------------------------------------------------------------------
// [P13-W3] rows_exact single-read split-K=16 INT8-shadow WMMA collapse (MAGNETO_Q4_HC_WMMA_EXACT; [P14-W2] default mode
// 2 = T >= 2 only, "1" = every T): serves Class X (launch_hc_read / launch_hc_mixer / launch_hc_write_read) AND Class
// F-i8 T in [9, 16] with the SAME kernels, so a row is bit-identical for every T in the enabled range and for both
// classes. Production geometry only (hc == 4, H == 2048, lowrank == 256, K = hc * H = 8192).
//   k_hc_down_x_i8_wmma_sk16_p1<kWithInj, kHiLo>: grid (lowrank / 16 [+ 1 inj tile], 16 splits) x 4 waves
//     (1024 / 1088 waves: clear of the 2048 +- 64 window). Block = (16 weight rows, K slice of 512); wave w = K
//     [w * 128, +128) of the slice = 4 groups of 32 K. Lane (l_idx = lane & 15, h = lane >> 4) owns weight row
//     r0 + l_idx and token column l_idx; per group it loads 16 B of ITS row (K offset g * 32 + 16 h; the 2 halves tile a
//     contiguous 32 B, the 4 groups a contiguous 128 B) and the matching 16 F32 of its token row -- every load of the
//     wave is issued before the first WMMA, there is no LDS and no barrier in the main loop and W_down (2 MiB) is read
//     exactly once for all T. K permutation: any ordering shared by A (weights) and B (activations) is exact for WMMA;
//     here K-step 2 g + j of a wave covers the 8 K at g * 32 + 16 h + 8 j. hn is split in registers into hi = bf16(hn),
//     lo = bf16(hn - hi) (MAGNETO_Q4_HC_I8_WMMA_HILO, default 1; hi-only when 0), the int8 weights convert to BF16
//     exactly, so the hi / lo chains are summed (hi + lo) once per wave. Per (row, token) the order is: 8 WMMA K-steps
//     (fixed hardware accumulation) -> waves 0..3 ascending (LDS) -> splits 0..15 ascending (p2): independent of T and
//     of the token column; padded token columns are zero B operands and are never stored.
//     The extra block (b_tile == lowrank / 16, kWithInj) computes the 4 exact BF16 w_inj rows . F32 hn per split with
//     the SIMT order (wave = stream, lane = 16 K, fmaf chain, wave32 butterfly).
//   (former k_hc_down_x_i8_wmma_sk16_p2, fused into p1 since [P14-W2]: the last-arriving block of each row tile -- workspace
//   done counter, see kQ4HcDoneBytes -- does, for every token, the ascending 16-split sum -> * w_down_s -> / hc -> exact silu_f32 (-> dws), inj gains 2 * sigmoid_f32.)
//   k_hc_up_mix_x_i8_wmma_sk16<kHiLo>: [P16-W6] grid 128 blocks x 4 waves (s = wave = stream, 16 hidden columns per block):
//     the wave's W_up weights (16 rows x 256, 8 x 16 B per lane) are loaded BEFORE the dws hi / lo LDS stage (only the nt real
//     token rows) + barrier, then 16 K-steps (K-step 2 g + j = the 8 K at g * 32 + 16 h + 8 j, B from LDS; zero B for lanes
//     with l_idx >= nt), scale, sigmoid * hn (loaded after the K loop), ascending stream sum, * 1 / hc.
// Both launches (p1 + fused p2, up + mix) are fixed-grid functions of T => HipGraph-capturable; the p2 election
// counters self-reset inside every launch.
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kXwWaves    = 4u;
constexpr uint32_t kXwThreads  = kXwWaves * 32u;
constexpr uint32_t kXwSliceK   = kFK / kXwSplits;          // 512 K per split
constexpr uint32_t kXwWaveK    = kXwSliceK / kXwWaves;     // 128 K per wave
constexpr uint32_t kXwGroups   = kXwWaveK / 32u;           // 4 groups of 32 K per wave
constexpr uint32_t kXwLowrank  = 256u;
constexpr uint32_t kXwUpGroups = kXwLowrank / 32u;         // 8
static_assert(kXwWaveK % 32u == 0u && kXwSliceK * kXwSplits == kFK, "split-K=16 slicing must tile K = 8192 exactly");

__device__ __forceinline__ uint4 xw_pack_hi(float4 a, float4 b) {
    return make_uint4(bf_pack2(a.x, a.y), bf_pack2(a.z, a.w), bf_pack2(b.x, b.y), bf_pack2(b.z, b.w));
}

__device__ __forceinline__ uint4 xw_pack_lo(float4 a, float4 b, uint4 hi) {
    return make_uint4(bf_pack2(a.x - bf_lo(hi.x), a.y - bf_hi(hi.x)), bf_pack2(a.z - bf_lo(hi.y), a.w - bf_hi(hi.y)),
                      bf_pack2(b.x - bf_lo(hi.z), b.y - bf_hi(hi.z)), bf_pack2(b.z - bf_lo(hi.w), b.w - bf_hi(hi.w)));
}

// The 8 int8 weights of K-step j (0: low half, 1: high half of the lane's 16 B) as an exact BF16 A operand.
__device__ __forceinline__ v8bf16 xw_w_step(uint4 wv, uint32_t j) {
    return i8x8_to_v8bf16(j == 0u ? make_uint2(wv.x, wv.y) : make_uint2(wv.z, wv.w));
}

// [P14-W2] Last-split election counters of the fused p1 + p2: done[b_tile] (row tile 0..15 [+ inj tile 16] <=
// kHcDoneSlots), a per-launch U32 slice of the caller's workspace (no device globals, AGENTS rule 8). Every block of
// tile b_tile -- 16 splits x every real 16-token group -- counts in once, so the counter runs 0 .. 16 * ceil(T / 16) and
// the elected (last) block stores 0 back. The slice is additionally zeroed by the norm launch that precedes p1 (its
// workspace offset depends on T, so other launches may have overwritten it since the previous reset).
static_assert(kXwLowrank / 16u + 1u <= kHcDoneSlots, "done slice must hold every row tile + the inj tile");

// p1 + fused p2. Every block writes its split's partials, then all blocks of one row tile (16 splits x every token
// group) count in on done[b_tile]; the last one reduces splits 0..15 in ASCENDING order for every token of the launch --
// the exact arithmetic of the former k_hc_down_x_i8_wmma_sk16_p2 -- and applies the scale + exact silu_f32 /
// sigmoid_f32. Release: each thread's agent-scope release fence (its partial stores are performed at L2) precedes the
// workgroup barrier, which precedes thread 0's counter RMW. Acquire: the elected block runs an agent-scope acquire fence
// (L0 invalidate) before reading the other blocks' partials. `partial` / `partial_inj` / `done` are deliberately not
// __restrict__ (other blocks write what this block reads back).
template <bool kWithInj, bool kHiLo>
__global__ __launch_bounds__(kXwThreads) void k_hc_down_x_i8_wmma_sk16_p1(
    const float* __restrict__ hn, const int8_t* __restrict__ w_down_i8, const uint16_t* __restrict__ w_inj,
    float* partial, float* partial_inj, uint32_t* done, const float* __restrict__ w_down_s, float* __restrict__ dws,
    float* __restrict__ inj, uint32_t num_tokens, uint32_t lowrank) {
    __shared__ uint32_t s_last;
    // blockIdx.z = 16-token group (T > 16 re-reads the weights once per group, exactly like every other Class X kernel);
    // padding groups added by moe_grid_avoid_stall exit here, block-uniformly, before any barrier / counter access.
    const uint32_t t0 = blockIdx.z * kFBM;
    if (t0 >= num_tokens) return;
    const uint32_t nt      = (num_tokens - t0) < kFBM ? (num_tokens - t0) : kFBM;
    const uint32_t r_tiles = lowrank >> 4;
    const uint32_t b_tile  = blockIdx.x;
    const uint32_t split   = blockIdx.y;
    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & 31u;
    const uint32_t wid     = tid >> 5;
    const uint32_t k0_sp   = split * kXwSliceK;

    if (b_tile < r_tiles) {
        __shared__ float s_red[kXwWaves][kFBM][16];  // [wave][token][weight row], 4 KiB

        const uint32_t l_idx  = lane & 15u;
        const uint32_t h_hlf  = lane >> 4;
        const uint32_t k_w    = k0_sp + wid * kXwWaveK + h_hlf * 16u;
        const bool     tok_ok = l_idx < nt;
        const int8_t*  wp     = w_down_i8 + uint64_t(b_tile * 16u + l_idx) * kFK + k_w;
        const float*   xp     = hn + uint64_t(t0 + (tok_ok ? l_idx : 0u)) * kFK + k_w;

        // [P16-W6] The 4 weight chunks (16 VGPRs) are issued first; the F32 activations are streamed in two 2-group halves
        // (32 VGPRs live instead of 64), the second half's loads issued right after the first half's WMMAs. The WMMA order
        // (g ascending, j = 0, 1, hi then lo) is unchanged => bit-identical accumulators.
        uint4 wv[kXwGroups];
#pragma unroll
        for (uint32_t g = 0u; g < kXwGroups; ++g) wv[g] = *reinterpret_cast<const uint4*>(wp + g * 32u);

        v8f32 acc_hi = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        [[maybe_unused]] v8f32 acc_lo = acc_hi;
#pragma unroll
        for (uint32_t hf = 0u; hf < kXwGroups / 2u; ++hf) {
            float4 xv[2][4];
#pragma unroll
            for (uint32_t gg = 0u; gg < 2u; ++gg) {
#pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    xv[gg][q] = tok_ok ? *reinterpret_cast<const float4*>(xp + (hf * 2u + gg) * 32u + q * 4u)
                                       : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
#pragma unroll
            for (uint32_t gg = 0u; gg < 2u; ++gg) {
#pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) {
                    const v8bf16 wf = xw_w_step(wv[hf * 2u + gg], j);
                    const float4 a  = xv[gg][2u * j];
                    const float4 b  = xv[gg][2u * j + 1u];
                    const uint4  hi = xw_pack_hi(a, b);
                    acc_hi = wmma_bf16(wf, u4_to_v8bf16(hi), acc_hi);
                    if constexpr (kHiLo) {
                        acc_lo = wmma_bf16(wf, u4_to_v8bf16(xw_pack_lo(a, b, hi)), acc_lo);
                    }
                }
            }
        }
        v8f32 acc = acc_hi;
        if constexpr (kHiLo) acc += acc_lo;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) s_red[wid][l_idx][h_hlf * 8u + j] = acc[j];
        q4_lds_barrier();

        for (uint32_t e = tid; e < nt * 16u; e += kXwThreads) {
            const uint32_t t = e >> 4;
            const uint32_t r = e & 15u;
            float          s = s_red[0][t][r];
#pragma unroll
            for (uint32_t w = 1u; w < kXwWaves; ++w) s += s_red[w][t][r];
            partial[(uint64_t(split) * num_tokens + t0 + t) * lowrank + b_tile * 16u + r] = s;
        }
    } else if constexpr (kWithInj) {
        if (b_tile == r_tiles) {
            const uint32_t  k_l  = k0_sp + lane * 16u;
            const uint16_t* wrow = w_inj + uint64_t(wid) * kFK + k_l;  // wave = stream s
            const uint4     wa   = *reinterpret_cast<const uint4*>(wrow);
            const uint4     wb   = *reinterpret_cast<const uint4*>(wrow + 8u);
            for (uint32_t t = 0u; t < nt; ++t) {
                const float* xp = hn + uint64_t(t0 + t) * kFK + k_l;
                const float4 x0 = *reinterpret_cast<const float4*>(xp);
                const float4 x1 = *reinterpret_cast<const float4*>(xp + 4u);
                const float4 x2 = *reinterpret_cast<const float4*>(xp + 8u);
                const float4 x3 = *reinterpret_cast<const float4*>(xp + 12u);
                float        d  = dot8(wa, x0, x1, 0.0f);
                d               = dot8(wb, x2, x3, d);
                d               = wave32_sum(d);
                if (lane == 0u) partial_inj[(uint64_t(split) * num_tokens + t0 + t) * 4u + wid] = d;
            }
        }
    }

    // ---- [P14-W2] fused p2: elect the last block of this row tile (16 splits x every real token group) ----
    // (grid.x == r_tiles [+ 1 inj tile], so every block reaching this point owns a real tile; block-uniform flow.)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    q4_lds_barrier();
    if (tid == 0u) {
        const uint32_t arrivals = kXwSplits * ((num_tokens + kFBM - 1u) / kFBM);
        const uint32_t prev     = atomicAdd(&done[b_tile], 1u);
        const uint32_t last     = (prev == arrivals - 1u) ? 1u : 0u;
        if (last != 0u) atomicExch(&done[b_tile], 0u);  // reset: every arrival of this launch is in
        s_last = last;
    }
    q4_lds_barrier();
    if (s_last == 0u) return;  // block-uniform
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    // Every token of the launch (all groups) for this tile; per element the ascending 16-split order of the old p2.
    if (b_tile < r_tiles) {
        const uint64_t s_stride = uint64_t(num_tokens) * lowrank;
        // [P16-W6] (e & 15) == (tid & 15) for every e = tid + k * kXwThreads (kXwThreads % 16 == 0): hoist the row scale.
        static_assert(kXwThreads % 16u == 0u, "the p2 row index must be invariant across the token loop");
        const float w_scale = w_down_s[b_tile * 16u + (tid & 15u)];
        for (uint32_t e = tid; e < num_tokens * 16u; e += kXwThreads) {
            const uint32_t t   = e >> 4;
            const uint32_t r   = b_tile * 16u + (e & 15u);
            const uint64_t off = uint64_t(t) * lowrank + r;
            float          sum = partial[off];
#pragma unroll
            for (uint32_t sp = 1u; sp < kXwSplits; ++sp) sum += partial[uint64_t(sp) * s_stride + off];
            dws[off] = silu_f32((sum * w_scale) * 0.25f);  // [P14-W2] exact (was silu_f32_fast)
        }
    } else if constexpr (kWithInj) {
        if (b_tile == r_tiles) {
            const uint64_t s_stride = uint64_t(num_tokens) * 4u;
            for (uint32_t e = tid; e < num_tokens * 4u; e += kXwThreads) {
                const uint64_t off = e;  // == t * 4 + s
                float          sum = partial_inj[off];
#pragma unroll
                for (uint32_t sp = 1u; sp < kXwSplits; ++sp) sum += partial_inj[uint64_t(sp) * s_stride + off];
                inj[off] = 2.0f * sigmoid_f32(sum * 0.25f);
            }
        }
    }
}

// [P16-W6] 4 waves (s = wave = stream) x 16 hidden columns per block. `lo` is only sized when kHiLo.
static_assert(kXwWaves == 4u && kFH % 16u == 0u, "up + mix: one wave per stream (hc == 4), 16-column tiles");
template <bool kHiLo>
struct XwUpDh {
    uint4 hi[kFBM][32];                 // 8 KiB  (dws hi, XOR-swizzled by token; only rows < nt are staged)
    uint4 lo[kHiLo ? kFBM : 1u][32];    // 8 KiB when kHiLo (dws lo), 512 B placeholder otherwise
};
template <bool kHiLo>
union XwUpShared {
    XwUpDh<kHiLo> d;
    float         acc[4][kFBM][16];  // 4 KiB, aliases d after the K loop
};

template <bool kHiLo>
__global__ __launch_bounds__(kXwThreads) void k_hc_up_mix_x_i8_wmma_sk16(
    const float* __restrict__ hn, const float* __restrict__ dws, const int8_t* __restrict__ w_up_i8,
    const float* __restrict__ w_up_s, uint16_t* __restrict__ x_out, uint32_t num_tokens) {
    const uint32_t t0 = blockIdx.y * kFBM;  // 16-token group (padding groups exit before the barrier)
    if (t0 >= num_tokens) return;
    const uint32_t nt = (num_tokens - t0) < kFBM ? (num_tokens - t0) : kFBM;
    __shared__ XwUpShared<kHiLo> sh;

    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & 31u;
    const uint32_t s       = tid >> 5;  // stream = wave (kXwWaves == 4 == hc)
    const uint32_t l_idx   = lane & 15u;
    const uint32_t h_hlf   = lane >> 4;
    const uint32_t c_tile  = blockIdx.x * 16u;
    const bool     tok_ok  = l_idx < nt;

    // Weights first: the whole W_up tile of this wave (16 rows x 256 int8) is in flight while the dws stage runs.
    const int8_t* wp = w_up_i8 + uint64_t(s * kFH + c_tile + l_idx) * kXwLowrank + h_hlf * 16u;
    uint4         wv[kXwUpGroups];
#pragma unroll
    for (uint32_t g = 0u; g < kXwUpGroups; ++g) wv[g] = *reinterpret_cast<const uint4*>(wp + g * 32u);

    // Only the nt real token rows are staged: a B column (token l_idx) only feeds C column l_idx, and lanes with l_idx >= nt
    // feed a zero operand below (never read from LDS) and never store.
    for (uint32_t idx = tid; idx < nt * 32u; idx += kXwThreads) {
        const uint32_t tm = idx >> 5;
        const uint32_t c8 = idx & 31u;
        const float*   dp = dws + uint64_t(t0 + tm) * kXwLowrank + c8 * 8u;
        const float4   a  = *reinterpret_cast<const float4*>(dp);
        const float4   b  = *reinterpret_cast<const float4*>(dp + 4u);
        const uint4    hi = xw_pack_hi(a, b);
        sh.d.hi[tm][c8 ^ tm] = hi;
        if constexpr (kHiLo) sh.d.lo[tm][c8 ^ tm] = xw_pack_lo(a, b, hi);
    }
    q4_lds_barrier();

    const uint4 zb = make_uint4(0u, 0u, 0u, 0u);
    v8f32 u_hi = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    [[maybe_unused]] v8f32 u_lo = u_hi;
#pragma unroll
    for (uint32_t g = 0u; g < kXwUpGroups; ++g) {
#pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            const v8bf16   wf = xw_w_step(wv[g], j);
            const uint32_t xc = (g * 4u + h_hlf * 2u + j) ^ l_idx;  // K = g * 32 + 16 h + 8 j, i.e. 8-chunk g * 4 + 2 h + j
            const uint4    bh = tok_ok ? sh.d.hi[l_idx][xc] : zb;
            u_hi = wmma_bf16(wf, u4_to_v8bf16(bh), u_hi);
            if constexpr (kHiLo) {
                const uint4 bl = tok_ok ? sh.d.lo[l_idx][xc] : zb;
                u_lo = wmma_bf16(wf, u4_to_v8bf16(bl), u_lo);
            }
        }
    }
    q4_lds_barrier();  // every wave finished reading sh.d before sh.acc aliases it

    if (tok_ok) {
        // Epilogue operands (scales of the lane's 8 output columns and hn) are loaded here, after the K loop, so they are
        // not live across the 16 WMMA steps.
        const float4 ws0 = *reinterpret_cast<const float4*>(w_up_s + s * kFH + c_tile + h_hlf * 8u);
        const float4 ws1 = *reinterpret_cast<const float4*>(w_up_s + s * kFH + c_tile + h_hlf * 8u + 4u);
        const float* hnp = hn + uint64_t(t0 + l_idx) * kFK + s * kFH + c_tile + h_hlf * 8u;
        const float4 hn0 = *reinterpret_cast<const float4*>(hnp);
        const float4 hn1 = *reinterpret_cast<const float4*>(hnp + 4u);
        v8f32 u = u_hi;
        if constexpr (kHiLo) u += u_lo;
        const uint32_t c_off = h_hlf * 8u;
        // [P14-W2] exact IEEE sigmoid_f32 (was the v_exp / v_rcp sigmoid_f32_fast).
        sh.acc[s][l_idx][c_off + 0u] = sigmoid_f32(u[0] * ws0.x) * hn0.x;
        sh.acc[s][l_idx][c_off + 1u] = sigmoid_f32(u[1] * ws0.y) * hn0.y;
        sh.acc[s][l_idx][c_off + 2u] = sigmoid_f32(u[2] * ws0.z) * hn0.z;
        sh.acc[s][l_idx][c_off + 3u] = sigmoid_f32(u[3] * ws0.w) * hn0.w;
        sh.acc[s][l_idx][c_off + 4u] = sigmoid_f32(u[4] * ws1.x) * hn1.x;
        sh.acc[s][l_idx][c_off + 5u] = sigmoid_f32(u[5] * ws1.y) * hn1.y;
        sh.acc[s][l_idx][c_off + 6u] = sigmoid_f32(u[6] * ws1.z) * hn1.z;
        sh.acc[s][l_idx][c_off + 7u] = sigmoid_f32(u[7] * ws1.w) * hn1.w;
    }
    q4_lds_barrier();

    if (tid < nt * 2u) {
        const uint32_t t  = tid >> 1;
        const uint32_t c8 = (tid & 1u) * 8u;
        float          v[8];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) v[j] = sh.acc[0][t][c8 + j];
#pragma unroll
        for (uint32_t ss = 1u; ss < 4u; ++ss) {
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) v[j] += sh.acc[ss][t][c8 + j];
        }
        *reinterpret_cast<uint4*>(x_out + uint64_t(t0 + t) * kFH + blockIdx.x * 16u + c8) = make_uint4(
            bf_pack2(v[0] * 0.25f, v[1] * 0.25f), bf_pack2(v[2] * 0.25f, v[3] * 0.25f),
            bf_pack2(v[4] * 0.25f, v[5] * 0.25f), bf_pack2(v[6] * 0.25f, v[7] * 0.25f));
    }
}

Status hc_wmma_x_launch(hipStream_t st, const HcWeights& w, const float* hn, float* dws, float* inj, float* part,
                        float* part_inj, uint32_t* done, uint16_t* x_out, uint32_t T) {
    const uint32_t R    = w.lowrank;
    const uint32_t gx   = (R >> 4) + (inj != nullptr ? 1u : 0u);
    const bool     hilo = hc_i8_wmma_hilo_enabled();
    const auto*    wdi  = static_cast<const int8_t*>(w.w_down_i8.dev_ptr);
    const auto*    wds  = static_cast<const float*>(w.w_down_s.dev_ptr);
    const auto*    wip  = static_cast<const uint16_t*>(w.w_inj.dev_ptr);
    const auto*    wui  = static_cast<const int8_t*>(w.w_up_i8.dev_ptr);
    const auto*    wus  = static_cast<const float*>(w.w_up_s.dev_ptr);

    // Token groups of 16 (T <= 16: one group). Waves per group: p1 (+ fused p2, [P14-W2]) gx * 16 * 4 = 1024 (no inj) /
    // 1088 (inj); up + mix 128 * 4 = 512. Each grid's group dimension is padded out of the 2048 * k +- 64 stall windows
    // (padding groups exit block-uniformly in the kernels); the padding depends on T only => HipGraph-invariant.
    if (R != kXwLowrank || T == 0u || T > 65535u) return bad("hc_wmma_x: needs lowrank == 256 and T in [1, 65535]");
    if (done == nullptr || (reinterpret_cast<uintptr_t>(done) & 3u) != 0u) {
        return bad("hc_wmma_x: done counter slice null / unaligned");
    }
    const uint32_t tg  = (T + kFBM - 1u) / kFBM;
    const uint32_t gz1 = detail::moe_grid_avoid_stall(uint64_t(gx) * kXwSplits, tg, kXwWaves);
    const uint32_t gy3 = detail::moe_grid_avoid_stall(kFH / 16u, tg, kXwWaves);
    const dim3     g1(gx, kXwSplits, gz1);
    if (inj != nullptr) {
        if (hilo) {
            hipLaunchKernelGGL((k_hc_down_x_i8_wmma_sk16_p1<true, true>), g1, dim3(kXwThreads), 0, st, hn, wdi, wip, part,
                               part_inj, done, wds, dws, inj, T, R);
        } else {
            hipLaunchKernelGGL((k_hc_down_x_i8_wmma_sk16_p1<true, false>), g1, dim3(kXwThreads), 0, st, hn, wdi, wip,
                               part, part_inj, done, wds, dws, inj, T, R);
        }
    } else {
        if (hilo) {
            hipLaunchKernelGGL((k_hc_down_x_i8_wmma_sk16_p1<false, true>), g1, dim3(kXwThreads), 0, st, hn, wdi, wip,
                               part, part_inj, done, wds, dws, inj, T, R);
        } else {
            hipLaunchKernelGGL((k_hc_down_x_i8_wmma_sk16_p1<false, false>), g1, dim3(kXwThreads), 0, st, hn, wdi, wip,
                               part, part_inj, done, wds, dws, inj, T, R);
        }
    }
    Status s = hip_err(hipGetLastError(), "hc_wmma_x(down)");
    if (!s.ok()) return s;

    if (hilo) {
        hipLaunchKernelGGL((k_hc_up_mix_x_i8_wmma_sk16<true>), dim3(kFH / 16u, gy3), dim3(kXwThreads), 0, st, hn, dws,
                           wui, wus, x_out, T);
    } else {
        hipLaunchKernelGGL((k_hc_up_mix_x_i8_wmma_sk16<false>), dim3(kFH / 16u, gy3), dim3(kXwThreads), 0, st, hn, dws,
                           wui, wus, x_out, T);
    }
    return hip_err(hipGetLastError(), "hc_wmma_x(up_mix)");
}

// ---------------------------------------------------------------------------------------------------------
// [P16-W7] MAGNETO_Q4_HC_MT_WMMA (default 1): exact (hi, lo) BF16 WMMA Class X decode collapse for M = T = 5..16 (hc == 4, H == 2048,
// lowrank == 256, per-row INT8 shadows). W_down (2 MiB) is read ONCE for all <= 16 tokens (the SIMT wide kernel reads it once per
// 8-token group through 130 row-pair blocks of 8 waves) and the work is spread over 128 / 144 blocks x 8 waves; there is NO atomic
// counter (launch_hc_read_from_hn on TP = 2 cannot rely on a zeroed done slice: the p2p write + norm only zeroes it in the
// WMMA-exact mode) -- the split reduction is a separate tiny launch.
//   k_hc_down_x_i8_mt_wmma_p1<kWithInj>: grid (gx = stall-padded 16 [+ 2] tiles, 8 splits) x 256 threads (8 waves).
//     b_tile < 16: 16 W_down rows x a 1024-wide K slice; wave w = K [w * 128, +128) = 4 groups of 32 K, lane (l_idx = lane & 15,
//       h = lane >> 4) owns weight row b_tile * 16 + l_idx and token column l_idx (hn split in registers hi = bf16, lo =
//       bf16(hn - hi); int8 -> BF16 exact; hi / lo chains summed once per wave). Inactive token columns (l_idx >= T) are zero B
//       operands. Per (row, token) the order is 8 WMMA K-steps (fixed hardware accumulation) -> waves 0..7 ascending (LDS)
//       -> splits 0..7 ascending (p2): independent of T and of the token column => rows_exact across M = 5..16.
//     b_tile = 16 / 17 (kWithInj): W_inj row pair ib = b_tile - 16 for tokens 2 * split, 2 * split + 1: the SIMT
//       k_hc_down_x_i8_wide_vec16 inj order verbatim (thread tid's dot8 chain over j = 0..3 from 0.0f at K chunks
//       (j * 256 + tid) * 8, wave32_sum, waves 0..7 ascending LDS merge, 2 * sigmoid_f32(sum / 4)) => inj is 0-bit-diff vs the SIMT path.
//   k_hc_down_x_i8_mt_wmma_p2: 16 blocks x 256 threads: sum of the 8 partials in ascending split order, * w_down_s, / 4, EXACT silu_f32.
//   k_hc_up_mix_x_i8_mt_wmma: 128 blocks x 4 waves (s = wave = stream, 16 hidden columns per block, 4 WG / CU): the sk16 up + mix
//     (W_up preloaded before the dws hi / lo LDS stage of the T real rows, 16 K-steps, exact sigmoid_f32, ascending stream sum)
//     with a bank-conflict-free (stride 20) epilogue tile.
// Every launch's grid / args depend only on T and DeviceView pointers (HipGraph-capturable); padding blocks exit block-uniformly
// before any barrier. PRIV = VSP = SSP = 0 (register arrays are indexed by unrolled constants only).
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kMtSliceK = kFK / kMtSplits;         // 1024 K per split
constexpr uint32_t kMtWaveK  = kMtSliceK / kWaves;      // 128 K per wave
constexpr uint32_t kMtGroups = kMtWaveK / 32u;          // 4 groups of 32 K per wave
static_assert(kMtWaveK % 32u == 0u && kMtSliceK * kMtSplits == kFK && kMtGroups == 4u,
              "split-K=8 slicing must tile K = 8192 exactly (4 x 32-K groups per wave)");
constexpr uint32_t kMtDownTiles = kXwLowrank / 16u;  // 16 W_down row tiles
constexpr uint32_t kMtUpStride  = 20u;               // epilogue tile row stride (floats): conflict-free column-per-lane writes

template <bool kWithInj>
__global__ __launch_bounds__(kThreads, 2) void k_hc_down_x_i8_mt_wmma_p1(
    const float* __restrict__ hn, const int8_t* __restrict__ w_down_i8, const uint16_t* __restrict__ w_inj,
    float* __restrict__ partial, float* __restrict__ inj, uint32_t num_tokens) {
    const uint32_t b_tile = blockIdx.x;
    const uint32_t split  = blockIdx.y;
    if (b_tile >= kMtDownTiles + (kWithInj ? 2u : 0u)) return;  // stall-avoidance padding: block-uniform, before any barrier
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid  = tid >> 5;

    if (b_tile < kMtDownTiles) {
        __shared__ float s_red[kWaves][kFBM][16];  // [wave][token][weight row], 8 KiB

        const uint32_t l_idx  = lane & 15u;
        const uint32_t h_hlf  = lane >> 4;
        const uint32_t k_w    = split * kMtSliceK + wid * kMtWaveK + h_hlf * 16u;
        const bool     tok_ok = l_idx < num_tokens;
        const int8_t*  wp     = w_down_i8 + uint64_t(b_tile * 16u + l_idx) * kFK + k_w;
        const float*   xp     = hn + uint64_t(tok_ok ? l_idx : 0u) * kFK + k_w;

        uint4 wv[kMtGroups];
#pragma unroll
        for (uint32_t g = 0u; g < kMtGroups; ++g) wv[g] = *reinterpret_cast<const uint4*>(wp + g * 32u);

        v8f32 acc_hi = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        v8f32 acc_lo = acc_hi;
#pragma unroll
        for (uint32_t hf = 0u; hf < kMtGroups / 2u; ++hf) {
            float4 xv[2][4];
#pragma unroll
            for (uint32_t gg = 0u; gg < 2u; ++gg) {
#pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    xv[gg][q] = tok_ok ? *reinterpret_cast<const float4*>(xp + (hf * 2u + gg) * 32u + q * 4u)
                                       : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
#pragma unroll
            for (uint32_t gg = 0u; gg < 2u; ++gg) {
#pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) {
                    const v8bf16 wf = xw_w_step(wv[hf * 2u + gg], j);
                    const float4 a  = xv[gg][2u * j];
                    const float4 b  = xv[gg][2u * j + 1u];
                    const uint4  hi = xw_pack_hi(a, b);
                    acc_hi          = wmma_bf16(wf, u4_to_v8bf16(hi), acc_hi);
                    acc_lo          = wmma_bf16(wf, u4_to_v8bf16(xw_pack_lo(a, b, hi)), acc_lo);
                }
            }
        }
        const v8f32 acc = acc_hi + acc_lo;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) s_red[wid][l_idx][h_hlf * 8u + j] = acc[j];
        q4_lds_barrier();

        for (uint32_t e = tid; e < num_tokens * 16u; e += kThreads) {
            const uint32_t t = e >> 4;
            const uint32_t r = e & 15u;
            float          s = s_red[0][t][r];
#pragma unroll
            for (uint32_t w = 1u; w < kWaves; ++w) s += s_red[w][t][r];
            partial[(uint64_t(split) * num_tokens + t) * kXwLowrank + b_tile * 16u + r] = s;
        }
    } else if constexpr (kWithInj) {
        // W_inj streams ib * 2, ib * 2 + 1 for the token pair (2 split, 2 split + 1): the wide_vec16 inj arithmetic.
        __shared__ float s_inj[2][2][kWaves];  // [row][token][wave]
        const uint32_t ib  = b_tile - kMtDownTiles;
        const uint32_t tt0 = split * 2u;
        if (tt0 >= num_tokens) return;  // block-uniform, before the barrier
        const bool      two   = (tt0 + 1u) < num_tokens;
        const uint16_t* wrow0 = w_inj + uint64_t(ib * 2u) * kFK;
        const uint16_t* wrow1 = wrow0 + kFK;
        uint4           wv0[4], wv1[4];
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            wv0[j] = *reinterpret_cast<const uint4*>(wrow0 + (j * 256u + tid) * 8u);
            wv1[j] = *reinterpret_cast<const uint4*>(wrow1 + (j * 256u + tid) * 8u);
        }
        const float*   xb = hn + uint64_t(tt0) * kFK;
        const uint64_t x1 = two ? uint64_t(kFK) : 0u;  // token 1 of the pair (clamped to token 0)
        float          a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t c  = (j * 256u + tid) * 8u;
            const float4   p0 = *reinterpret_cast<const float4*>(xb + c);
            const float4   p1 = *reinterpret_cast<const float4*>(xb + c + 4u);
            const float4   q0 = *reinterpret_cast<const float4*>(xb + x1 + c);
            const float4   q1 = *reinterpret_cast<const float4*>(xb + x1 + c + 4u);
            a00               = dot8(wv0[j], p0, p1, a00);
            a01               = dot8(wv0[j], q0, q1, a01);
            a10               = dot8(wv1[j], p0, p1, a10);
            a11               = dot8(wv1[j], q0, q1, a11);
        }
        a00 = wave32_sum(a00);
        a01 = wave32_sum(a01);
        a10 = wave32_sum(a10);
        a11 = wave32_sum(a11);
        if (lane == 0u) {
            s_inj[0][0][wid] = a00;
            s_inj[0][1][wid] = a01;
            s_inj[1][0][wid] = a10;
            s_inj[1][1][wid] = a11;
        }
        q4_lds_barrier();
        if (tid < 4u) {
            const uint32_t q = tid >> 1;
            const uint32_t m = tid & 1u;
            if (m == 0u || two) {
                float sum = s_inj[q][m][0];
#pragma unroll
                for (uint32_t w = 1u; w < kWaves; ++w) sum += s_inj[q][m][w];
                inj[uint64_t(tt0 + m) * 4u + ib * 2u + q] = 2.0f * sigmoid_f32(sum * 0.25f);
            }
        }
    } else {
        (void)w_inj;
        (void)inj;
    }
}

__global__ __launch_bounds__(kThreads) void k_hc_down_x_i8_mt_wmma_p2(const float* __restrict__ partial,
                                                                       const float* __restrict__ w_down_s,
                                                                       float* __restrict__ dws, uint32_t num_tokens) {
    const uint32_t b_tile = blockIdx.x;
    if (b_tile >= kMtDownTiles) return;  // stall-avoidance padding
    const uint32_t tid = threadIdx.x;
    if (tid < num_tokens * 16u) {
        const uint32_t t        = tid >> 4;
        const uint32_t r        = b_tile * 16u + (tid & 15u);
        const uint64_t off      = uint64_t(t) * kXwLowrank + r;
        const uint64_t s_stride = uint64_t(num_tokens) * kXwLowrank;
        float          sum      = partial[off];
#pragma unroll
        for (uint32_t sp = 1u; sp < kMtSplits; ++sp) sum += partial[uint64_t(sp) * s_stride + off];
        dws[off] = silu_f32((sum * w_down_s[r]) * 0.25f);
    }
}

struct MtUpDh {
    uint4 hi[kFBM][32];  // 8 KiB (dws hi, XOR-swizzled by token; only the T real rows are staged)
    uint4 lo[kFBM][32];  // 8 KiB (dws lo)
};
union MtUpShared {
    MtUpDh d;                                  // 16 KiB
    float  acc[4][kFBM][kMtUpStride];          // 5 KiB, aliases d after the K loop
};

__global__ __launch_bounds__(kXwThreads, 2) void k_hc_up_mix_x_i8_mt_wmma(
    const float* __restrict__ hn, const float* __restrict__ dws, const int8_t* __restrict__ w_up_i8,
    const float* __restrict__ w_up_s, uint16_t* __restrict__ x_out, uint32_t num_tokens) {
    if (blockIdx.x >= kFH / 16u) return;  // stall-avoidance padding: block-uniform, before any barrier
    const uint32_t nt = num_tokens;       // 5..16 (host contract)
    __shared__ MtUpShared sh;

    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t s      = tid >> 5;  // stream = wave (kXwWaves == 4 == hc)
    const uint32_t l_idx  = lane & 15u;
    const uint32_t h_hlf  = lane >> 4;
    const uint32_t c_tile = blockIdx.x * 16u;
    const bool     tok_ok = l_idx < nt;

    // Weights first: the whole W_up tile of this wave (16 rows x 256 int8) is in flight while the dws stage runs.
    const int8_t* wp = w_up_i8 + uint64_t(s * kFH + c_tile + l_idx) * kXwLowrank + h_hlf * 16u;
    uint4         wv[kXwUpGroups];
#pragma unroll
    for (uint32_t g = 0u; g < kXwUpGroups; ++g) wv[g] = *reinterpret_cast<const uint4*>(wp + g * 32u);

    for (uint32_t idx = tid; idx < nt * 32u; idx += kXwThreads) {
        const uint32_t tm = idx >> 5;
        const uint32_t c8 = idx & 31u;
        const float*   dp = dws + uint64_t(tm) * kXwLowrank + c8 * 8u;
        const float4   a  = *reinterpret_cast<const float4*>(dp);
        const float4   b  = *reinterpret_cast<const float4*>(dp + 4u);
        const uint4    hi = xw_pack_hi(a, b);
        sh.d.hi[tm][c8 ^ tm] = hi;
        sh.d.lo[tm][c8 ^ tm] = xw_pack_lo(a, b, hi);
    }
    q4_lds_barrier();

    const uint4 zb   = make_uint4(0u, 0u, 0u, 0u);
    v8f32       u_hi = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32       u_lo = u_hi;
#pragma unroll
    for (uint32_t g = 0u; g < kXwUpGroups; ++g) {
#pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            const v8bf16   wf = xw_w_step(wv[g], j);
            const uint32_t xc = (g * 4u + h_hlf * 2u + j) ^ l_idx;  // K = g * 32 + 16 h + 8 j
            const uint4    bh = tok_ok ? sh.d.hi[l_idx][xc] : zb;
            const uint4    bl = tok_ok ? sh.d.lo[l_idx][xc] : zb;
            u_hi              = wmma_bf16(wf, u4_to_v8bf16(bh), u_hi);
            u_lo              = wmma_bf16(wf, u4_to_v8bf16(bl), u_lo);
        }
    }
    q4_lds_barrier();  // every wave finished reading sh.d before sh.acc aliases it

    if (tok_ok) {
        const float4 ws0 = *reinterpret_cast<const float4*>(w_up_s + s * kFH + c_tile + h_hlf * 8u);
        const float4 ws1 = *reinterpret_cast<const float4*>(w_up_s + s * kFH + c_tile + h_hlf * 8u + 4u);
        const float* hnp = hn + uint64_t(l_idx) * kFK + s * kFH + c_tile + h_hlf * 8u;
        const float4 hn0 = *reinterpret_cast<const float4*>(hnp);
        const float4 hn1 = *reinterpret_cast<const float4*>(hnp + 4u);
        const v8f32  u   = u_hi + u_lo;
        const uint32_t c_off = h_hlf * 8u;
        sh.acc[s][l_idx][c_off + 0u] = sigmoid_f32(u[0] * ws0.x) * hn0.x;
        sh.acc[s][l_idx][c_off + 1u] = sigmoid_f32(u[1] * ws0.y) * hn0.y;
        sh.acc[s][l_idx][c_off + 2u] = sigmoid_f32(u[2] * ws0.z) * hn0.z;
        sh.acc[s][l_idx][c_off + 3u] = sigmoid_f32(u[3] * ws0.w) * hn0.w;
        sh.acc[s][l_idx][c_off + 4u] = sigmoid_f32(u[4] * ws1.x) * hn1.x;
        sh.acc[s][l_idx][c_off + 5u] = sigmoid_f32(u[5] * ws1.y) * hn1.y;
        sh.acc[s][l_idx][c_off + 6u] = sigmoid_f32(u[6] * ws1.z) * hn1.z;
        sh.acc[s][l_idx][c_off + 7u] = sigmoid_f32(u[7] * ws1.w) * hn1.w;
    }
    q4_lds_barrier();

    if (tid < nt * 2u) {
        const uint32_t t  = tid >> 1;
        const uint32_t c8 = (tid & 1u) * 8u;
        float          v[8];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) v[j] = sh.acc[0][t][c8 + j];
#pragma unroll
        for (uint32_t ss = 1u; ss < 4u; ++ss) {
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) v[j] += sh.acc[ss][t][c8 + j];
        }
        *reinterpret_cast<uint4*>(x_out + uint64_t(t) * kFH + blockIdx.x * 16u + c8) = make_uint4(
            bf_pack2(v[0] * 0.25f, v[1] * 0.25f), bf_pack2(v[2] * 0.25f, v[3] * 0.25f),
            bf_pack2(v[4] * 0.25f, v[5] * 0.25f), bf_pack2(v[6] * 0.25f, v[7] * 0.25f));
    }
}

Status hc_mt_wmma_launch(hipStream_t st, const HcWeights& w, const float* hn, float* dws, float* inj, float* part,
                         uint16_t* x_out, uint32_t T) {
    if (w.lowrank != kXwLowrank || T < 5u || T > kFBM) return bad("hc_mt_wmma: needs lowrank == 256 and T in [5, 16]");
    const auto* wdi = static_cast<const int8_t*>(w.w_down_i8.dev_ptr);
    const auto* wds = static_cast<const float*>(w.w_down_s.dev_ptr);
    const auto* wip = static_cast<const uint16_t*>(w.w_inj.dev_ptr);
    const auto* wui = static_cast<const int8_t*>(w.w_up_i8.dev_ptr);
    const auto* wus = static_cast<const float*>(w.w_up_s.dev_ptr);

    // p1: (16 [+ 2 inj] tiles) x 8 splits x 8 waves = 1024 / 1152 waves (clear of the 2048 +- 64 window; the helper is a no-op here).
    const dim3 g1(detail::moe_grid_avoid_stall(kMtSplits, kMtDownTiles + (inj != nullptr ? 2u : 0u), kWaves), kMtSplits);
    if (inj != nullptr) {
        hipLaunchKernelGGL((k_hc_down_x_i8_mt_wmma_p1<true>), g1, dim3(kThreads), 0, st, hn, wdi, wip, part, inj, T);
    } else {
        hipLaunchKernelGGL((k_hc_down_x_i8_mt_wmma_p1<false>), g1, dim3(kThreads), 0, st, hn, wdi, wip, part,
                           static_cast<float*>(nullptr), T);
    }
    Status s = hip_err(hipGetLastError(), "hc_mt_wmma(down_p1)");
    if (!s.ok()) return s;

    hipLaunchKernelGGL(k_hc_down_x_i8_mt_wmma_p2, dim3(detail::moe_grid_avoid_stall(1u, kMtDownTiles, kWaves)),
                       dim3(kThreads), 0, st, static_cast<const float*>(part), wds, dws, T);
    s = hip_err(hipGetLastError(), "hc_mt_wmma(down_p2)");
    if (!s.ok()) return s;

    hipLaunchKernelGGL(k_hc_up_mix_x_i8_mt_wmma, dim3(detail::moe_grid_avoid_stall(1u, kFH / 16u, kXwWaves)),
                       dim3(kXwThreads), 0, st, hn, static_cast<const float*>(dws), wui, wus, x_out, T);
    return hip_err(hipGetLastError(), "hc_mt_wmma(up_mix)");
}

Status hc_collapse_f_i8_wmma(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& x_out,
                             const DeviceView* inj_out, const DeviceView& workspace, uint32_t num_tokens, float eps) {
    const uint32_t R = w.lowrank;
    const HcClassFLayout L = hc_class_f_layout(num_tokens, kFH, 4u, R);
    const DeviceView hn    = workspace.slice(L.hn, uint64_t(num_tokens) * kFK * 4u);

    // [P13-W3] The same rows_exact single-read split-K=16 launcher as Class X (hn / dws / partial layouts are the only
    // Class F-specific parts): Class F-i8 == Class X for the same row, bit for bit. Partials live in the hi|lo / u region
    // (dead here; >= 32 KiB * T before L.draw >= 16.25 KiB * T + the 256 B done slice needed).
    if (hc_wmma_x_supported(w, h, x_out, num_tokens, inj_out != nullptr)) {
        const uint64_t xp_bytes = xw_part_bytes(num_tokens, R);
        const uint64_t xi_bytes = xw_part_inj_bytes(num_tokens);
        if (L.u + xp_bytes + xi_bytes + kQ4HcDoneBytes > L.draw) return bad("hc_i8_wmma(sk16) workspace too small");
        if (!fits(workspace, L.total)) return bad("hc_i8_wmma(sk16) workspace too small");
        const auto  st   = static_cast<hipStream_t>(stream.native_handle());
        auto* const wsb  = static_cast<uint8_t*>(workspace.dev_ptr);
        auto* const done = reinterpret_cast<uint32_t*>(wsb + L.u + xp_bytes + xi_bytes);  // [P14-W2] p1 counters
        // [P14-W2] hn via k_hc_norm_w32_x<0, false> (0-bit-diff vs launch_zero_centered_rmsnorm, the Class X norm of
        // this sequence) whose block (0, 0) also zeroes the done slice; hc_wmma_x_supported() guarantees its geometry
        // (hc == 4, H == 2048) and 16 B aligned h / norm_w.
        launch_norm_w32(st, static_cast<uint16_t*>(h.dev_ptr), nullptr, Q4DType::BF16, nullptr,
                        static_cast<const uint16_t*>(w.norm_w.dev_ptr), static_cast<float*>(hn.dev_ptr), nullptr,
                        nullptr, num_tokens, eps, /*quant=*/false, done);
        Status sx = hip_err(hipGetLastError(), "hc_collapse_f(i8_wmma norm)");
        if (!sx.ok()) return sx;
        return hc_wmma_x_launch(st, w, static_cast<const float*>(hn.dev_ptr), reinterpret_cast<float*>(wsb + L.draw),
                                inj_out != nullptr ? static_cast<float*>(inj_out->dev_ptr) : nullptr,
                                reinterpret_cast<float*>(wsb + L.u), reinterpret_cast<float*>(wsb + L.u + xp_bytes), done,
                                static_cast<uint16_t*>(x_out.dev_ptr), num_tokens);
    }

    const uint64_t part_bytes = q4_align256(uint64_t(kI8WmmaSplits) * num_tokens * R * 4u);
    const uint64_t inj_bytes  = q4_align256(uint64_t(kI8WmmaSplits) * num_tokens * 4u * 4u);
    if (!fits(workspace.slice(L.u, workspace.size - L.u), part_bytes + inj_bytes)) {
        return bad("hc_i8_wmma workspace too small");
    }
    const auto* part_ptr    = static_cast<float*>(workspace.slice(L.u, part_bytes).dev_ptr);
    const auto* part_inj    = static_cast<float*>(workspace.slice(L.u + part_bytes, inj_bytes).dev_ptr);
    auto*       part        = const_cast<float*>(part_ptr);
    auto*       part_inj_rw = const_cast<float*>(part_inj);
    float*      dws         = static_cast<float*>(workspace.slice(L.draw, uint64_t(num_tokens) * R * 4u).dev_ptr);

    Status s = launch_zero_centered_rmsnorm(stream, h, Q4DType::BF16, w.norm_w, hn, Q4DType::F32,
                                            num_tokens * 4u, kFH, eps, /*weight_groups=*/4u);
    if (!s.ok()) return s;

    const auto     st      = static_cast<hipStream_t>(stream.native_handle());
    const uint32_t r_tiles = R >> 4;
    const uint32_t gx1     = r_tiles + (inj_out != nullptr ? 1u : 0u);
    const auto*    hnp     = static_cast<const float*>(hn.dev_ptr);
    const auto*    wdi     = static_cast<const int8_t*>(w.w_down_i8.dev_ptr);
    const auto*    wds     = static_cast<const float*>(w.w_down_s.dev_ptr);
    const auto*    wip     = static_cast<const uint16_t*>(w.w_inj.dev_ptr);
    const auto*    wui     = static_cast<const int8_t*>(w.w_up_i8.dev_ptr);
    const auto*    wus     = static_cast<const float*>(w.w_up_s.dev_ptr);
    float*         injp    = inj_out != nullptr ? static_cast<float*>(inj_out->dev_ptr) : nullptr;
    const bool     hilo    = hc_i8_wmma_hilo_enabled();

    if (inj_out != nullptr) {
        if (hilo) {
            hipLaunchKernelGGL((k_hc_down_x_i8_wmma_p1<true, true>), dim3(gx1, kI8WmmaSplits), dim3(kThreads), 0, st,
                               hnp, wdi, wip, part, part_inj_rw, num_tokens, R);
        } else {
            hipLaunchKernelGGL((k_hc_down_x_i8_wmma_p1<true, false>), dim3(gx1, kI8WmmaSplits), dim3(kThreads), 0, st,
                               hnp, wdi, wip, part, part_inj_rw, num_tokens, R);
        }
        hipLaunchKernelGGL((k_hc_down_x_i8_wmma_p2<true>), dim3(gx1), dim3(kThreads), 0, st,
                           part, part_inj_rw, wds, dws, injp, num_tokens, R);
    } else {
        if (hilo) {
            hipLaunchKernelGGL((k_hc_down_x_i8_wmma_p1<false, true>), dim3(gx1, kI8WmmaSplits), dim3(kThreads), 0, st,
                               hnp, wdi, nullptr, part, nullptr, num_tokens, R);
        } else {
            hipLaunchKernelGGL((k_hc_down_x_i8_wmma_p1<false, false>), dim3(gx1, kI8WmmaSplits), dim3(kThreads), 0, st,
                               hnp, wdi, nullptr, part, nullptr, num_tokens, R);
        }
        hipLaunchKernelGGL((k_hc_down_x_i8_wmma_p2<false>), dim3(gx1), dim3(kThreads), 0, st,
                           part, nullptr, wds, dws, nullptr, num_tokens, R);
    }
    s = hip_err(hipGetLastError(), "hc_collapse_f(i8_wmma_down)");
    if (!s.ok()) return s;

    if (hilo) {
        hipLaunchKernelGGL((k_hc_up_mix_x_i8_wmma<true>), dim3(kFH / 32u), dim3(kThreads), 0, st,
                           hnp, dws, wui, wus, static_cast<uint16_t*>(x_out.dev_ptr), num_tokens, R);
    } else {
        hipLaunchKernelGGL((k_hc_up_mix_x_i8_wmma<false>), dim3(kFH / 32u), dim3(kThreads), 0, st,
                           hnp, dws, wui, wus, static_cast<uint16_t*>(x_out.dev_ptr), num_tokens, R);
    }
    return hip_err(hipGetLastError(), "hc_collapse_f(i8_wmma_up)");
}

// Class F collapse (see the header comment): fused WMMA path above when the shape allows, else norm + split -> [inj]
// -> hi/lo down GEMMs -> silu + split -> hi/lo up GEMMs -> sigmoid * hn mean epilogue. Enqueue-only
// (HipGraph-capturable), deterministic for a given T.
Status hc_collapse_f(HipStream& stream, HipBlasLtContext& blt, const HcWeights& w, const DeviceView& h,
                     const DeviceView& x_out, const DeviceView* inj_out, const DeviceView& workspace,
                     uint32_t num_tokens, float eps) {
    if (num_tokens == 0u) return Status::Ok();
    const uint32_t H = w.hidden;
    const uint32_t S = w.hc;
    const uint32_t R = w.lowrank;
    if (!hc_class_f_supported(kQ4HcClassFMinTokens, H, S, R) || num_tokens < 9u) {
        return bad("class F needs hc == 4, hc*H and lowrank % 16 == 0, T >= 9");
    }
    const uint64_t K = uint64_t(S) * H;
    const bool use_down_i8 = w.w_down_i8.dev_ptr != nullptr && w.w_down_s.dev_ptr != nullptr &&
                             fits(w.w_down_i8, uint64_t(R) * K) && fits(w.w_down_s, uint64_t(R) * 4u) &&
                             aligned8(w.w_down_i8);
    const bool use_up_i8   = w.w_up_i8.dev_ptr != nullptr && w.w_up_s.dev_ptr != nullptr &&
                             fits(w.w_up_i8, K * R) && fits(w.w_up_s, K * 4u) && aligned8(w.w_up_i8);
    const bool can_i8_wmma = num_tokens <= 16u && S == 4u && H == kFH && (R % 16u) == 0u && R <= 256u &&
                             use_down_i8 && use_up_i8 && aligned16(h) && aligned16(w.norm_w) &&
                             aligned16(x_out) && (inj_out == nullptr || aligned16(w.w_inj)) &&
                             hc_i8_wmma_enabled();
    if (num_tokens < kQ4HcClassFMinTokens && !can_i8_wmma) {
        return bad("class F needs T >= 16 (or hc_i8_wmma for T in 9..15)");
    }
    if (!fits(h, uint64_t(num_tokens) * K * 2u)) return bad("h too small");
    if (!fits(x_out, uint64_t(num_tokens) * H * 2u)) return bad("x_out too small");
    if (!fits(w.norm_w, K * 2u)) return bad("norm_w too small (need [hc * H] BF16)");
    if (!fits(w.w_down, uint64_t(R) * K * 2u) || !aligned16(w.w_down)) return bad("w_down too small / unaligned");
    if (!fits(w.w_up, K * R * 2u) || !aligned16(w.w_up)) return bad("w_up too small / unaligned");
    if (inj_out != nullptr) {
        if (!fits(w.w_inj, uint64_t(S) * K * 2u) || !aligned16(w.w_inj)) return bad("w_inj too small / unaligned");
        if (!fits(*inj_out, uint64_t(num_tokens) * S * 4u)) return bad("inj_out too small");
    }
    if (!fits(workspace, hc_class_f_workspace_bytes(num_tokens, H, S, R)) || !aligned16(workspace)) {
        return bad("class F workspace too small / unaligned");
    }
    if (can_i8_wmma) {
        return hc_collapse_f_i8_wmma(stream, w, h, x_out, inj_out, workspace, num_tokens, eps);
    }
    // Fused 2-kernel WMMA path (covers the production hc = 4, H = 2048, lowrank = 256 for large prefills T >= 256):
    // below 256 tokens (1..8 blocks on 64 CUs, including chat KL21 T = 16 and T = 128 short prefill) hipBLASLt is both
    // higher-precision (rel_l2 1.1e-5 at T = 16) and faster; at T >= 256 the fused WMMA saturates CUs and eliminates
    // hn / u global-memory round trips.
    // [P16-W2] Test-only: any explicit hc_set_prefill_1pass_override_for_test(0 / 1) (never set in production; -1 = env /
    // default) lowers the fused-WMMA minimum to 64 tokens so the 1PASS and legacy f16 kernels are both reachable at
    // T = 64..255; otherwise unchanged.
    // [P16-W7] hc_set_prefill_w7_override_for_test(0 / 1) lowers it the same way (T = 65 reachable; production T < 256 unchanged).
    // [P16-W8] hc_set_prefill_w8_override_for_test(0 / 1) lowers it the same way.
    const bool force_w13 = hc_w13_force_min_tokens(static_cast<uint32_t>(R));
    const bool force_w64 = g_hc_prefill_1pass_override.load(std::memory_order_relaxed) >= 0 ||
                           g_hc_prefill_w7_override.load(std::memory_order_relaxed) >= 0 ||
                           g_hc_prefill_w8_override.load(std::memory_order_relaxed) >= 0 ||
                           g_hc_prefill_w10_override.load(std::memory_order_relaxed) >= 0 ||
                           g_hc_prefill_i8_w16_override.load(std::memory_order_relaxed) > 0;  // [P16-W16]
    const uint32_t fused_min_t = force_w13 ? 17u : (force_w64 ? 64u : 256u);
    if (num_tokens >= fused_min_t && S == 4u && H == kFH && (R % 16u) == 0u && R <= 256u && num_tokens <= 65535u &&
        aligned16(h) && aligned16(w.norm_w) && aligned16(w.w_down) && aligned16(w.w_up) && aligned16(x_out)) {
        return hc_collapse_f_wmma(stream, w, h, x_out, inj_out, workspace, num_tokens, eps);
    }
    const HcClassFLayout L  = hc_class_f_layout(num_tokens, H, S, R);
    const uint64_t       TK = uint64_t(num_tokens) * K, TR = uint64_t(num_tokens) * R;
    const DeviceView hn   = workspace.slice(L.hn, TK * 4u);
    const DeviceView hi   = workspace.slice(L.hi, TK * 2u);
    const DeviceView lo   = workspace.slice(L.lo, TK * 2u);
    const DeviceView u    = workspace.slice(L.u, TK * 4u);  // aliases hi | lo: both are dead after the down GEMMs
    const DeviceView draw = workspace.slice(L.draw, TR * 4u);
    const DeviceView dhi  = workspace.slice(L.dhi, TR * 2u);
    const DeviceView dlo  = workspace.slice(L.dlo, TR * 2u);
    const auto       st   = static_cast<hipStream_t>(stream.native_handle());
    const uint32_t   Ku   = static_cast<uint32_t>(K);
    const float      ihc  = 1.0f / float(S);

    const uint32_t groups = num_tokens * S;
    const bool fused_norm = (S == 4u && H == 2048u && aligned16(h) && aligned16(w.norm_w));
    Status s = Status::Ok();
    if (fused_norm) {
        const uint32_t g_tok = detail::moe_grid_avoid_stall(1u, num_tokens, kWaves);
        if (inj_out != nullptr) {
            hipLaunchKernelGGL((k_hc_norm_split_inj<true>), dim3(g_tok), dim3(kThreads), 0, st,
                               static_cast<const uint16_t*>(h.dev_ptr), static_cast<const uint16_t*>(w.norm_w.dev_ptr),
                               static_cast<const uint16_t*>(w.w_inj.dev_ptr), static_cast<float*>(hn.dev_ptr),
                               static_cast<uint16_t*>(hi.dev_ptr), static_cast<uint16_t*>(lo.dev_ptr),
                               static_cast<float*>(inj_out->dev_ptr), num_tokens, eps);
        } else {
            hipLaunchKernelGGL((k_hc_norm_split_inj<false>), dim3(g_tok), dim3(kThreads), 0, st,
                               static_cast<const uint16_t*>(h.dev_ptr), static_cast<const uint16_t*>(w.norm_w.dev_ptr),
                               nullptr, static_cast<float*>(hn.dev_ptr), static_cast<uint16_t*>(hi.dev_ptr),
                               static_cast<uint16_t*>(lo.dev_ptr), nullptr, num_tokens, eps);
        }
        s = hip_err(hipGetLastError(), "hc_collapse_f(norm_split_inj)");
        if (!s.ok()) return s;
    } else {
        if (H <= 256u) {
            hipLaunchKernelGGL((k_hc_norm_split<32u>), dim3(detail::moe_grid_avoid_stall(1u, groups, 1u)), dim3(32), 0, st,
                               static_cast<const uint16_t*>(h.dev_ptr), static_cast<const uint16_t*>(w.norm_w.dev_ptr),
                               static_cast<float*>(hn.dev_ptr), static_cast<uint16_t*>(hi.dev_ptr),
                               static_cast<uint16_t*>(lo.dev_ptr), groups, H, S, eps);
        } else {
            hipLaunchKernelGGL((k_hc_norm_split<256u>), dim3(detail::moe_grid_avoid_stall(1u, groups, 8u)), dim3(256), 0, st,
                               static_cast<const uint16_t*>(h.dev_ptr), static_cast<const uint16_t*>(w.norm_w.dev_ptr),
                               static_cast<float*>(hn.dev_ptr), static_cast<uint16_t*>(hi.dev_ptr),
                               static_cast<uint16_t*>(lo.dev_ptr), groups, H, S, eps);
        }
        s = hip_err(hipGetLastError(), "hc_collapse_f(norm_split)");
        if (!s.ok()) return s;
        if (inj_out != nullptr) {
            hipLaunchKernelGGL(k_hc_inj_f, dim3(detail::moe_grid_avoid_stall(1u, num_tokens, 8u)), dim3(kThreads), 0, st, static_cast<const float*>(hn.dev_ptr),
                               static_cast<const uint16_t*>(w.w_inj.dev_ptr), static_cast<float*>(inj_out->dev_ptr), Ku, ihc, num_tokens);
            s = hip_err(hipGetLastError(), "hc_collapse_f(inj)");
            if (!s.ok()) return s;
        }
    }
    // z = hn_hi . W_down^T (+)= hn_lo . W_down^T  (F32 [T, R])
    s = blt.gemm_bf16_to_f32(stream, hi, w.w_down, draw, num_tokens, R, Ku, false, true, 1.0f, 0.0f);
    if (!s.ok()) return s;
    s = blt.gemm_bf16_to_f32(stream, lo, w.w_down, draw, num_tokens, R, Ku, false, true, 1.0f, 1.0f);
    if (!s.ok()) return s;
    hipLaunchKernelGGL(k_hc_silu_split, dim3(elementwise_blocks(TR)), dim3(256), 0, st,
                       static_cast<const float*>(draw.dev_ptr), static_cast<uint16_t*>(dhi.dev_ptr),
                       static_cast<uint16_t*>(dlo.dev_ptr), TR, ihc);
    s = hip_err(hipGetLastError(), "hc_collapse_f(silu_split)");
    if (!s.ok()) return s;
    // u = d_hi . W_up^T (+)= d_lo . W_up^T  (F32 [T, hc*H])
    s = blt.gemm_bf16_to_f32(stream, dhi, w.w_up, u, num_tokens, Ku, R, false, true, 1.0f, 0.0f);
    if (!s.ok()) return s;
    s = blt.gemm_bf16_to_f32(stream, dlo, w.w_up, u, num_tokens, Ku, R, false, true, 1.0f, 1.0f);
    if (!s.ok()) return s;
    const bool      epi_vec = S == 4u && aligned16(u) && aligned16(hn) && num_tokens <= 65535u;
    const uintptr_t xo_addr = reinterpret_cast<uintptr_t>(x_out.dev_ptr);
    if (epi_vec && (H & 7u) == 0u && (xo_addr & 15u) == 0u) {
        // Grid from host shapes only (HipGraph-safe); padding rows exit before touching memory.
        const uint32_t gx = (H / 8u + 255u) / 256u;
        const uint32_t gy = detail::moe_grid_avoid_stall(gx, num_tokens, 8u);
        hipLaunchKernelGGL(k_hc_up_epilogue_vec8, dim3(gx, gy), dim3(256), 0, st,
                           static_cast<const float*>(u.dev_ptr), static_cast<const float*>(hn.dev_ptr),
                           static_cast<uint16_t*>(x_out.dev_ptr), num_tokens, H);
    } else if (epi_vec && (H & 3u) == 0u && (xo_addr & 7u) == 0u) {
        const uint32_t gx = (H / 4u + 255u) / 256u;
        const uint32_t gy = detail::moe_grid_avoid_stall(gx, num_tokens, 8u);
        hipLaunchKernelGGL(k_hc_up_epilogue_vec4, dim3(gx, gy), dim3(256), 0, st,
                           static_cast<const float*>(u.dev_ptr), static_cast<const float*>(hn.dev_ptr),
                           static_cast<uint16_t*>(x_out.dev_ptr), num_tokens, H);
    } else {
        const uint64_t TH = uint64_t(num_tokens) * H;
        hipLaunchKernelGGL(k_hc_up_epilogue, dim3(elementwise_blocks(TH)), dim3(256), 0, st,
                           static_cast<const float*>(u.dev_ptr), static_cast<const float*>(hn.dev_ptr),
                           static_cast<uint16_t*>(x_out.dev_ptr), TH, H, S);
    }
    return hip_err(hipGetLastError(), "hc_collapse_f(up_epilogue)");
}

// Embedding row gather: one 256-thread block per token. x_out[t, :] = table[ids[t], :] and, when kEnter,
// h_out[t, s, :] = the same row for every stream s (fused `enter`). Pure 16 B copies (bit-exact).
template <bool kEnter>
__global__ __launch_bounds__(256) void k_embed_rows(const uint16_t* __restrict__ table, const int32_t* __restrict__ ids,
                                                    uint16_t* __restrict__ x_out, uint16_t* __restrict__ h_out,
                                                    uint32_t hidden, uint32_t hc, uint32_t num_tokens) {
    if (blockIdx.x >= num_tokens) return;
    const uint32_t t   = blockIdx.x;
    const uint32_t n8  = hidden >> 3;
    const uint4*   src = reinterpret_cast<const uint4*>(table + uint64_t(uint32_t(ids[t])) * hidden);
    uint4*         dx  = reinterpret_cast<uint4*>(x_out + uint64_t(t) * hidden);
    uint4*         dh  = reinterpret_cast<uint4*>(h_out + uint64_t(t) * hc * hidden);
    for (uint32_t c = threadIdx.x; c < n8; c += 256u) {
        const uint4 v = src[c];
        dx[c]         = v;
        if constexpr (kEnter) {
            for (uint32_t s = 0u; s < hc; ++s) dh[uint64_t(s) * n8 + c] = v;
        }
    }
}

Status embed_rows_impl(HipStream& stream, const DeviceView& table, const DeviceView& ids, const DeviceView& x_out,
                       const DeviceView* h_out, uint32_t num_tokens, uint32_t hidden, uint32_t hc) {
    if (num_tokens == 0u) return Status::Ok();
    if ((hidden & 7u) != 0u) return bad("embed hidden % 8 != 0");
    if (!fits(ids, uint64_t(num_tokens) * 4u)) return bad("embed ids too small");
    if (!fits(x_out, uint64_t(num_tokens) * hidden * 2u)) return bad("embed x_out too small");
    if (table.dev_ptr == nullptr) return bad("embed table null");
    const bool aligned = ((reinterpret_cast<uintptr_t>(table.dev_ptr) | reinterpret_cast<uintptr_t>(x_out.dev_ptr)) & 15u) == 0u;
    if (!aligned) return bad("embed table / x_out must be 16 B aligned");
    const auto st = static_cast<hipStream_t>(stream.native_handle());
    if (h_out == nullptr) {
        hipLaunchKernelGGL(k_embed_rows<false>, dim3(detail::moe_grid_avoid_stall(1u, num_tokens, 8u)), dim3(256), 0, st,
                           static_cast<const uint16_t*>(table.dev_ptr), static_cast<const int32_t*>(ids.dev_ptr),
                           static_cast<uint16_t*>(x_out.dev_ptr), static_cast<uint16_t*>(nullptr), hidden, hc, num_tokens);
    } else {
        if (!fits(*h_out, uint64_t(num_tokens) * hc * hidden * 2u)) return bad("embed h_out too small");
        if ((reinterpret_cast<uintptr_t>(h_out->dev_ptr) & 15u) != 0u) return bad("embed h_out must be 16 B aligned");
        hipLaunchKernelGGL(k_embed_rows<true>, dim3(detail::moe_grid_avoid_stall(1u, num_tokens, 8u)), dim3(256), 0, st,
                           static_cast<const uint16_t*>(table.dev_ptr), static_cast<const int32_t*>(ids.dev_ptr),
                           static_cast<uint16_t*>(x_out.dev_ptr), static_cast<uint16_t*>(h_out->dev_ptr), hidden, hc, num_tokens);
    }
    return hip_err(hipGetLastError(), "launch_embed_rows");
}

} // namespace

void hc_set_t1_vec16_override_for_test(int mode) {
    g_hc_t1_vec16_override.store(mode, std::memory_order_relaxed);
}

void hc_set_x_mtile_override_for_test(int mode) {
    g_hc_x_mtile_override.store(mode, std::memory_order_relaxed);
}

// ---- [P15-W2] MAGNETO_Q4_HC_MT8 ----------------------------------------------------------------------------------------
void hc_set_mt8_override_for_test(int mode) {
    g_hc_mt8_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool hc_mt8_enabled() noexcept { return hc_mt8_on(); }

void hc_set_mt_opt_override_for_test(int mode) {
    g_hc_mt_opt_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool hc_mt_opt_enabled() noexcept { return hc_mt_opt_on(); }

bool hc_norm_down_mt_supported(const HcWeights& w, const DeviceView& h, uint32_t num_tokens) noexcept {
    return hc_norm_down_mt_geometry_ok(w, h, num_tokens);
}

Status launch_hc_norm_down_x_i8_mt(HipStream& stream, const HcWeights& w, const DeviceView& h,
                                   const DeviceView& inj_out, const DeviceView& workspace, uint32_t num_tokens,
                                   float eps) {
    if (num_tokens == 0u) return Status::Ok();
    if (!hc_norm_down_mt_geometry_ok(w, h, num_tokens)) {
        return bad("launch_hc_norm_down_x_i8_mt: unsupported geometry / alignment / T (see hc_norm_down_mt_supported)");
    }
    constexpr uint64_t K        = 8192u;
    const bool         with_inj = inj_out.dev_ptr != nullptr;
    if (with_inj) {
        if (!fits(inj_out, uint64_t(num_tokens) * 4u * 4u)) return bad("launch_hc_norm_down_x_i8_mt: inj_out too small");
        if (!fits(w.w_inj, 4u * K * 2u) || !aligned16(w.w_inj)) {
            return bad("launch_hc_norm_down_x_i8_mt: w_inj too small / unaligned");
        }
    }
    if (!fits(workspace, hc_workspace_bytes(num_tokens, w.hidden, w.hc, w.lowrank)) || !aligned16(workspace)) {
        return bad("launch_hc_norm_down_x_i8_mt: workspace too small / unaligned");
    }
    const uint64_t hn_bytes = q4_align256(uint64_t(num_tokens) * K * 4u);
    auto* const    wsb      = static_cast<uint8_t*>(workspace.dev_ptr);
    const uint32_t rows     = w.lowrank + (with_inj ? 4u : 0u);
    launch_norm_down_mt(static_cast<hipStream_t>(stream.native_handle()), w, static_cast<const uint16_t*>(h.dev_ptr),
                        reinterpret_cast<float*>(wsb), with_inj ? static_cast<const uint16_t*>(w.w_inj.dev_ptr) : nullptr,
                        reinterpret_cast<float*>(wsb + hn_bytes),
                        with_inj ? static_cast<float*>(inj_out.dev_ptr) : nullptr, num_tokens, rows, eps);
    return hip_err(hipGetLastError(), "launch_hc_norm_down_x_i8_mt");
}

void hc_set_bm64_override_for_test(int mode) {
    g_hc_bm64_override.store(mode, std::memory_order_relaxed);
}

void hc_set_i8_wmma_hilo_override_for_test(int mode) {
    g_hc_i8_wmma_hilo_override.store(mode, std::memory_order_relaxed);
}

void hc_set_f16_wmma_override_for_test(int mode) {
    g_hc_f16_wmma_override.store(mode, std::memory_order_relaxed);
}

// [P16-W2] MAGNETO_Q4_HC_PREFILL_1PASS (default 0 = legacy f16_bm64 + f16_bm32; "1" enables 1-pass): see qwen4_kernels.hpp.
void hc_set_prefill_1pass_override_for_test(int mode) {
    g_hc_prefill_1pass_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

// [P16-W6] MAGNETO_Q4_HC_UP_BM64 (default 1; "0" disables): the legacy f16 prefill pair's up + mix is the BM = 64 kernel.
void hc_set_up_bm64_override_for_test(int mode) {
    g_hc_up_bm64_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_hc_up_bm64_enabled() noexcept {
    const int ov = g_hc_up_bm64_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_UP_BM64");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

// [P16-W6] MAGNETO_Q4_HC_MT_WIDE (default 1; "0" = the MT_OPT kernels): see qwen4_kernels.hpp.
void hc_set_mt_wide_override_for_test(int mode) {
    g_hc_mt_wide_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_hc_mt_wide_enabled() noexcept { return hc_mt_wide_on(); }

// [P16-W7] MAGNETO_Q4_HC_PREFILL_W7 (default 1; "0" = the Wave 6 down / up pair): see qwen4_kernels.hpp.
void hc_set_prefill_w7_override_for_test(int mode) {
    g_hc_prefill_w7_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_hc_prefill_w7_enabled() noexcept {
    const int ov = g_hc_prefill_w7_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_PREFILL_W7");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

// [P16-W8] MAGNETO_Q4_HC_PREFILL_W8 (default 1; "0" = the Wave 7 bm32 down / up as they were). Declared in test_p15_w2.inc (the
// project header is not touched by this wave); an explicit override (0 / 1) also lowers the fused minimum to 64 tokens.
void qwen4_hc_set_prefill_w8_override_for_test(int mode);
bool q4_hc_prefill_w8_enabled() noexcept;

void qwen4_hc_set_prefill_w8_override_for_test(int mode) {
    g_hc_prefill_w8_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_hc_prefill_w8_enabled() noexcept { return hc_prefill_w8_on(); }

// [P16-W10] MAGNETO_Q4_HC_PREFILL_W10 / MAGNETO_Q4_HC_DEC_W10 (default 1; "0" = the W8 bm32 prefill pair / the Wave 6 decode
// dispatch). Declared in test_p15_w2.inc (the project header is not touched by this wave); an explicit prefill override
// (0 / 1) also lowers the fused minimum to 64 tokens.
void qwen4_hc_set_prefill_w10_override_for_test(int mode);
bool q4_hc_prefill_w10_enabled() noexcept;
void qwen4_hc_set_dec_w10_override_for_test(int mode);
bool q4_hc_dec_w10_enabled() noexcept;

void qwen4_hc_set_prefill_w10_override_for_test(int mode) {
    g_hc_prefill_w10_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_hc_prefill_w10_enabled() noexcept { return hc_prefill_w10_on(); }

void qwen4_hc_set_dec_w10_override_for_test(int mode) {
    g_hc_dec_w10_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_hc_dec_w10_enabled() noexcept { return hc_dec_w10_on(); }

// [P16-W12] MAGNETO_Q4_HC_DOWN_W12 (prefill k_hc_norm_down_wmma_f16_bm32_w12) and MAGNETO_Q4_HC_DEC_W12 (default 1; "0" =
// the W10 decode dispatch). -1 = env / default, 0 = off, nonzero = on.
void qwen4_hc_set_down_w12_override_for_test(int mode);
bool q4_hc_down_w12_enabled() noexcept;
void qwen4_hc_set_dec_w12_override_for_test(int mode);
bool q4_hc_dec_w12_enabled() noexcept;

void qwen4_hc_set_down_w12_override_for_test(int mode) {
    g_hc_down_w12_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_hc_down_w12_enabled() noexcept { return hc_down_w12_on(); }

void qwen4_hc_set_dec_w12_override_for_test(int mode) {
    g_hc_dec_w12_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_hc_dec_w12_enabled() noexcept { return hc_dec_w12_on(); }

// [P16-W13] MAGNETO_Q4_HC_UP_W13 (default 0, opt-in "1") / MAGNETO_Q4_HC_DOWN_W13 (default 1 for T < 2048; "0" = bm64_w10). -1 = env / default, 0 = off, nonzero = on.
void     qwen4_hc_set_up_w13_override_for_test(int mode);
bool     q4_hc_up_w13_enabled() noexcept;
void     qwen4_hc_set_down_w13_override_for_test(int mode);
bool     q4_hc_down_w13_enabled() noexcept;
uint64_t qwen4_hc_down_w13_launches_for_test() noexcept;
uint64_t qwen4_hc_up_w13_launches_for_test() noexcept;
void     qwen4_hc_reset_w13_launches_for_test() noexcept;

void qwen4_hc_set_up_w13_override_for_test(int mode) {
    g_hc_up_w13_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_hc_up_w13_enabled() noexcept { return hc_up_w13_on(); }

void qwen4_hc_set_down_w13_override_for_test(int mode) {
    g_hc_down_w13_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_hc_down_w13_enabled() noexcept { return hc_down_w13_on(); }

uint64_t qwen4_hc_down_w13_launches_for_test() noexcept {
    return g_hc_down_w13_launches.load(std::memory_order_relaxed);
}

uint64_t qwen4_hc_up_w13_launches_for_test() noexcept {
    return g_hc_up_w13_launches.load(std::memory_order_relaxed);
}

void qwen4_hc_reset_w13_launches_for_test() noexcept {
    g_hc_down_w13_launches.store(0u, std::memory_order_relaxed);
    g_hc_up_w13_launches.store(0u, std::memory_order_relaxed);
}

// [P16-W14] MAGNETO_Q4_HC_WRITE_DOWN_W14 (default 1; "0" disables): fused Class F hc_write + norm + down.
void     qwen4_hc_set_write_down_w14_override_for_test(int mode);
bool     q4_hc_write_down_w14_enabled() noexcept;
uint64_t qwen4_hc_write_down_w14_launches_for_test() noexcept;
void     qwen4_hc_reset_w14_launches_for_test() noexcept;
bool     hc_write_read_f_supported(const HcWeights& w, const DeviceView& h, const DeviceView& y, Q4DType y_dtype,
                                   const DeviceView& inj, const DeviceView& x_out, const DeviceView& workspace,
                                   uint32_t num_tokens) noexcept;
Status   launch_hc_write_read_f(HipStream& stream, HipBlasLtContext& blt, const HcWeights& w, const DeviceView& h,
                                const DeviceView& y, Q4DType y_dtype, const DeviceView& inj, const DeviceView& x_out,
                                const DeviceView& workspace, uint32_t num_tokens, float eps);

void qwen4_hc_set_write_down_w14_override_for_test(int mode) {
    g_hc_write_down_w14_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_hc_write_down_w14_enabled() noexcept { return hc_write_down_w14_on(); }

uint64_t qwen4_hc_write_down_w14_launches_for_test() noexcept {
    return g_hc_write_down_w14_launches.load(std::memory_order_relaxed);
}

void qwen4_hc_reset_w14_launches_for_test() noexcept {
    g_hc_write_down_w14_launches.store(0u, std::memory_order_relaxed);
}

// [P16-W15] MAGNETO_Q4_HC_DEC_W15 (default 1; "0" = the W12 / W10 decode dispatch): T = 2..16 k_hc_down_x_i8_wide16_w15 (launch_down_x_i8)
// and k_hc_up_mix_x_i8_rd16_w15 (launch_up_mix_x_i8<4>). Override: -1 = env / default, 0 = off, nonzero = on. Launch counters are
// host-side enqueue counts (a HipGraph capture counts once; replays do not count). Declared in test_p16_w15_mhc.inc (the project
// header is owned by the coordinator).
void     qwen4_hc_set_dec_w15_override_for_test(int mode);
bool     q4_hc_dec_w15_enabled() noexcept;
uint64_t qwen4_hc_dec_w15_launches_for_test() noexcept;       // down + up
uint64_t qwen4_hc_dec_w15_down_launches_for_test() noexcept;  // k_hc_down_x_i8_wide16_w15 only
uint64_t qwen4_hc_dec_w15_up_launches_for_test() noexcept;    // k_hc_up_mix_x_i8_rd16_w15 only
void     qwen4_hc_reset_dec_w15_launches_for_test() noexcept;

void qwen4_hc_set_dec_w15_override_for_test(int mode) {
    g_hc_dec_w15_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_hc_dec_w15_enabled() noexcept { return hc_dec_w15_on(); }

uint64_t qwen4_hc_dec_w15_launches_for_test() noexcept {
    return g_hc_dec_w15_down_launches.load(std::memory_order_relaxed) +
           g_hc_dec_w15_up_launches.load(std::memory_order_relaxed);
}

uint64_t qwen4_hc_dec_w15_down_launches_for_test() noexcept {
    return g_hc_dec_w15_down_launches.load(std::memory_order_relaxed);
}

uint64_t qwen4_hc_dec_w15_up_launches_for_test() noexcept {
    return g_hc_dec_w15_up_launches.load(std::memory_order_relaxed);
}

void qwen4_hc_reset_dec_w15_launches_for_test() noexcept {
    g_hc_dec_w15_down_launches.store(0u, std::memory_order_relaxed);
    g_hc_dec_w15_up_launches.store(0u, std::memory_order_relaxed);
}

// [P17-W3] MAGNETO_Q4_HC_DEC_WMMA_P17 / MAGNETO_Q4_HC_PF_W3_P17 (default 1; "0" disables). Overrides: -1 = env / default, 0 = off,
// nonzero = on. The two *_override_for_test hooks are declared in qwen4_kernels.hpp; the rest are declared in
// test_p17_w3_mhc_wmma.inc. Launch counters are host-side enqueue counts (a HipGraph capture counts once, replays never).
bool     q4_hc_dec_wmma_p17_enabled() noexcept;
bool     q4_hc_pf_w3_p17_enabled() noexcept;
uint64_t qwen4_hc_dec_wmma_p17_down_launches_for_test() noexcept;  // k_hc_down_wmma_i8_bm16_p17 + k_hc_down_reduce_p17 pairs
uint64_t qwen4_hc_dec_wmma_p17_up_launches_for_test() noexcept;    // k_hc_up_mix_wmma_i8_bm16_p17
uint64_t qwen4_hc_pf_w3_p17_launches_for_test() noexcept;          // bm64 prefetch (kPf) Class F down launches
void     qwen4_hc_reset_p17w3_launches_for_test() noexcept;

void q4_set_hc_dec_wmma_p17_override_for_test(int mode) {
    g_hc_dec_wmma_p17_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

void q4_set_hc_pf_w3_p17_override_for_test(int mode) {
    g_hc_pf_w3_p17_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_hc_dec_wmma_p17_enabled() noexcept { return hc_dec_wmma_p17_on(); }

bool q4_hc_pf_w3_p17_enabled() noexcept { return hc_pf_w3_p17_on(); }

uint64_t qwen4_hc_dec_wmma_p17_down_launches_for_test() noexcept {
    return g_hc_dec_wmma_p17_down_launches.load(std::memory_order_relaxed);
}

uint64_t qwen4_hc_dec_wmma_p17_up_launches_for_test() noexcept {
    return g_hc_dec_wmma_p17_up_launches.load(std::memory_order_relaxed);
}

uint64_t qwen4_hc_pf_w3_p17_launches_for_test() noexcept {
    return g_hc_pf_w3_p17_launches.load(std::memory_order_relaxed);
}

void qwen4_hc_reset_p17w3_launches_for_test() noexcept {
    g_hc_dec_wmma_p17_down_launches.store(0u, std::memory_order_relaxed);
    g_hc_dec_wmma_p17_up_launches.store(0u, std::memory_order_relaxed);
    g_hc_pf_w3_p17_launches.store(0u, std::memory_order_relaxed);
}

// [P17-W1] MAGNETO_Q4_HC_DU_64WG_P17: single-launch 64-WG fused decode HC (see the header block / k_hc_du_64wg_p17).
bool q4_hc_du_64wg_p17_enabled() noexcept { return hc_du64_on(); }

void qwen4_hc_set_du_64wg_p17_override_for_test(int mode) {
    g_hc_du64_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

uint64_t qwen4_hc_du_64wg_p17_launches_for_test() noexcept {
    return g_hc_du64_launches.load(std::memory_order_relaxed);
}

void qwen4_hc_reset_du_64wg_p17_launches_for_test() noexcept { g_hc_du64_launches.store(0u, std::memory_order_relaxed); }

// [P18-W4] MAGNETO_Q4_HC_DOWN_P18 / MAGNETO_Q4_HC_UP_P18 (see k_hc_down_x_i8_wide_p18 / k_hc_up_mix_x_i8_lds_p18). Override: -1 = env /
// default (on), 0 = off, non-zero = on. Counters are host enqueue counts; declared in qwen4_kernels.hpp.
void q4_set_hc_down_p18_override_for_test(int mode) {
    g_hc_down_p18_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}
void q4_set_hc_up_p18_override_for_test(int mode) {
    g_hc_up_p18_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}
bool     q4_hc_down_p18_enabled() noexcept { return hc_down_p18_on(); }
bool     q4_hc_up_p18_enabled() noexcept { return hc_up_p18_on(); }
uint64_t q4_hc_down_p18_launches_for_test() noexcept { return g_hc_down_p18_launches.load(std::memory_order_relaxed); }
uint64_t q4_hc_up_p18_launches_for_test() noexcept { return g_hc_up_p18_launches.load(std::memory_order_relaxed); }
void     q4_hc_p18_reset_launches_for_test() noexcept {
    g_hc_down_p18_launches.store(0u, std::memory_order_relaxed);
    g_hc_up_p18_launches.store(0u, std::memory_order_relaxed);
}

// [P20-W1] MAGNETO_Q4_HC_DOWN_WMMA_P20 / MAGNETO_Q4_HC_UP_WMMA_P20 (default 1; "0" disables): T = 1..16 rows_exact INT8 WMMA decode /
// verify down (+ W_inj) and up + mix (see the knob block / k_hc_down_x_wmma_i8_p20 / k_hc_up_mix_x_wmma_i8_p20). Override: -1 = env /
// default, 0 = off, non-zero = on. *_enabled report the knob alone; *_supported the full dispatch predicate (knob + precedence + geometry
// [+ workspace]). Counters are host enqueue counts (down = one p1 + reduce pair; a HipGraph capture counts once, replays never).
// Prototypes repeated here (the project header is owned by the coordinator; test_p20_w1_mhc_router.inc declares them too).
void     qwen4_mhc_set_down_wmma_p20_override_for_test(int mode);
void     qwen4_mhc_set_up_wmma_p20_override_for_test(int mode);
bool     q4_hc_down_wmma_p20_enabled() noexcept;
bool     q4_hc_up_wmma_p20_enabled() noexcept;
bool     hc_down_wmma_p20_supported(const HcWeights& w, const DeviceView& workspace, uint32_t num_tokens, bool with_inj) noexcept;
bool     hc_up_wmma_p20_supported(const HcWeights& w, uint32_t num_tokens) noexcept;
uint64_t qwen4_hc_down_wmma_p20_launches_for_test() noexcept;
uint64_t qwen4_hc_up_wmma_p20_launches_for_test() noexcept;
void     qwen4_hc_reset_p20_launches_for_test() noexcept;

void qwen4_mhc_set_down_wmma_p20_override_for_test(int mode) {
    g_hc_down_wmma_p20_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}
void qwen4_mhc_set_up_wmma_p20_override_for_test(int mode) {
    g_hc_up_wmma_p20_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}
bool q4_hc_down_wmma_p20_enabled() noexcept { return hc_down_wmma_p20_on(); }
bool q4_hc_up_wmma_p20_enabled() noexcept { return hc_up_wmma_p20_on(); }
bool hc_down_wmma_p20_supported(const HcWeights& w, const DeviceView& workspace, uint32_t num_tokens, bool with_inj) noexcept {
    return hc_p20_down_scratch(w, workspace, num_tokens, with_inj) != nullptr;
}
bool hc_up_wmma_p20_supported(const HcWeights& w, uint32_t num_tokens) noexcept { return hc_p20_up_applies(w, num_tokens); }
uint64_t qwen4_hc_down_wmma_p20_launches_for_test() noexcept {
    return g_hc_down_wmma_p20_launches.load(std::memory_order_relaxed);
}
uint64_t qwen4_hc_up_wmma_p20_launches_for_test() noexcept { return g_hc_up_wmma_p20_launches.load(std::memory_order_relaxed); }
void     qwen4_hc_reset_p20_launches_for_test() noexcept {
    g_hc_down_wmma_p20_launches.store(0u, std::memory_order_relaxed);
    g_hc_up_wmma_p20_launches.store(0u, std::memory_order_relaxed);
}

namespace {
// y_mode of a public call: `y` given = write (BF16 -> 1, F32 -> 2); no `y` and an empty `h` = hn precomputed (3); else plain norm (0).
uint32_t hc_du64_public_mode(const DeviceView& h, const DeviceView* y, Q4DType y_dtype) noexcept {
    if (y != nullptr) return y_dtype == Q4DType::BF16 ? 1u : 2u;
    return h.dev_ptr == nullptr ? 3u : 0u;
}
}  // namespace

bool hc_du_64wg_p17_supported(const HcWeights& w, const DeviceView& h, const DeviceView* y, Q4DType y_dtype,
                              const DeviceView* inj, const DeviceView& x_out, const DeviceView& workspace,
                              uint32_t num_tokens) noexcept {
    return hc_du64_ok(w, &h, y, y_dtype, inj, x_out, workspace, num_tokens, hc_du64_public_mode(h, y, y_dtype));
}

Status launch_hc_du_64wg_p17(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView* y,
                             Q4DType y_dtype, const DeviceView* inj, const DeviceView& x_out,
                             const DeviceView& workspace, uint32_t num_tokens, float eps) {
    if (num_tokens == 0u) return Status::Ok();
    return hc_du64_launch(stream, w, &h, y, y_dtype, inj, x_out, workspace, num_tokens, eps,
                          hc_du64_public_mode(h, y, y_dtype));
}

// [P16-W16] MAGNETO_Q4_HC_PREFILL_I8_W16 (default 1; "0" = the W13 / W10 FP16 WMMA down + up): INT8 WMMA Class F prefill over the
// HcWeights INT8 shadows. Override: -1 = env / default, 0 = off, nonzero = on; an explicit 0 / 1 also lowers the fused minimum to 64
// tokens (like the W7 / W8 / W10 overrides). The launch counter is a host enqueue count (one per down + up pair; a HipGraph capture
// counts once, replays do not). Declared in test_p16_w16_mhc.inc (the project header is owned by the coordinator).
void     qwen4_hc_set_prefill_i8_w16_override_for_test(int mode);
bool     q4_hc_prefill_i8_w16_enabled() noexcept;
uint64_t qwen4_hc_prefill_i8_w16_launches_for_test() noexcept;
void     qwen4_hc_reset_w16_launches_for_test() noexcept;

void qwen4_hc_set_prefill_i8_w16_override_for_test(int mode) {
    g_hc_prefill_i8_w16_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_hc_prefill_i8_w16_enabled() noexcept { return hc_prefill_i8_w16_on(); }

uint64_t qwen4_hc_prefill_i8_w16_launches_for_test() noexcept {
    return g_hc_prefill_i8_w16_launches.load(std::memory_order_relaxed);
}

void qwen4_hc_reset_w16_launches_for_test() noexcept {
    g_hc_prefill_i8_w16_launches.store(0u, std::memory_order_relaxed);
}

bool q4_hc_prefill_1pass_enabled() noexcept {
    const int ov = g_hc_prefill_1pass_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_HC_PREFILL_1PASS");
        return e != nullptr && std::string_view(e) == "1";
    }();
    return enabled;
}

// Test hook: -1 = env / default, 0 = force the unfused sequence, 1 = force the [12-7] split (write + norm once),
// 2 = force the legacy [12-3] 3-in-1 kernel (each where supported; any other positive value selects 1).
void hc_set_fuse_write_norm_override_for_test(int mode) {
    g_hc_fuse_write_norm_override.store(mode < 0 ? -1 : (mode == 0 || mode == 2 ? mode : 1),
                                        std::memory_order_relaxed);
}

// Test hook: -1 = env / default, 0 = ignore native int8_w32 tensors (per-row shadow / BF16 dispatch), 1 = use them.
void hc_set_int8_direct_override_for_test(int mode) {
    g_hc_int8_direct_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

// Test hook: -1 = env / default, 0 = k_rmsnorm in the unfused shadow / BF16 collapse, 1 = k_hc_norm_w32_x<0, false>.
void hc_set_norm_x_override_for_test(int mode) {
    g_hc_norm_x_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

// Test hook: -1 = env / default, 0 = pre-P13 dispatch (SIMT vec16 Class X, 4-split Class F-i8), 2 = WMMA for T >= 2
// only ([P14-W2] default), any other non-zero = P13-W3 WMMA sequence for every T.
void hc_set_wmma_exact_override_for_test(int mode) {
    g_hc_wmma_exact_override.store(mode < 0 ? -1 : (mode == 0 ? 0 : (mode == 2 ? 2 : 1)), std::memory_order_relaxed);
}

bool hc_wmma_exact_enabled() noexcept { return hc_wmma_exact_on(); }

// [P16-W7] MAGNETO_Q4_HC_MT_WMMA (default 1; "0" disables): see qwen4_kernels.hpp.
void hc_set_mt_wmma_override_for_test(int mode) {
    g_hc_mt_wmma_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_hc_mt_wmma_enabled() noexcept { return hc_mt_wmma_on(); }

bool hc_wmma_exact_supported(const HcWeights& w, const DeviceView& h, const DeviceView& x_out, uint32_t num_tokens,
                             bool with_inj) noexcept {
    // [12-8] native int8_w32 modules keep their own kernels (dispatched first by hc_collapse / hc_write_collapse).
    if (hc_w32_native(w, h, with_inj)) return false;
    return hc_wmma_x_supported(w, h, x_out, num_tokens, with_inj);
}

// ---- [P14] helpers pairing an external write + norm launch (k_p2p::launch_p2p_allreduce_hc_write_norm) with the
// post-norm collapse ----
bool hc_p2p_write_norm_supported(const HcWeights& w, const DeviceView& h, const DeviceView& x_out,
                                 uint32_t num_tokens) noexcept {
    if (hc_w32_native(w, h, /*with_inj=*/true)) return false;
    return hc_from_hn_geometry_ok(w, num_tokens) && aligned16(h) && aligned16(w.norm_w) && aligned16(x_out);
}

uint64_t hc_wmma_done_offset_bytes(uint32_t num_tokens, uint32_t hidden, uint32_t hc, uint32_t lowrank) noexcept {
    return xw_layout_x(num_tokens, hidden, hc, lowrank).done;
}

Status launch_hc_read_from_hn(HipStream& stream, const HcWeights& w, const DeviceView& x_out,
                              const DeviceView& inj_out, const DeviceView& workspace, uint32_t num_tokens) {
    return hc_read_from_hn(stream, w, x_out, inj_out, workspace, num_tokens);
}

Status launch_hc_norm_w32_x(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& workspace,
                            uint32_t num_tokens, float eps) {
    if (num_tokens == 0u) return Status::Ok();
    if (!hc_from_hn_geometry_ok(w, num_tokens) || !aligned16(h)) return bad("norm_w32_x: unsupported geometry");
    if (!fits(h, uint64_t(num_tokens) * 8192u * 2u)) return bad("norm_w32_x: h too small");
    if (!fits(workspace, hc_workspace_bytes(num_tokens, w.hidden, w.hc, w.lowrank)) || !aligned16(workspace)) {
        return bad("norm_w32_x: workspace too small / unaligned");
    }
    // hn at workspace + 0; the done slice of the WMMA-exact path is zeroed by block (0, 0) (harmless when unused).
    auto* const done = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(workspace.dev_ptr) +
                                                   hc_wmma_done_offset_bytes(num_tokens, w.hidden, w.hc, w.lowrank));
    launch_norm_w32(static_cast<hipStream_t>(stream.native_handle()), static_cast<uint16_t*>(h.dev_ptr), nullptr,
                    Q4DType::BF16, nullptr, static_cast<const uint16_t*>(w.norm_w.dev_ptr),
                    static_cast<float*>(workspace.dev_ptr), nullptr, nullptr, num_tokens, eps, /*quant=*/false, done);
    return hip_err(hipGetLastError(), "launch_hc_norm_w32_x");
}

bool hc_int8_direct_enabled() noexcept { return hc_int8_direct_on(); }

bool hc_quant_q8_enabled() noexcept { return hc_quant_q8_on(); }

bool hc_w32_supported(const HcWeights& w, bool with_inj) noexcept {
    return hc_int8_direct_on() && hc_w32_views_ok(w, with_inj);
}

bool hc_fuse_write_norm_enabled() noexcept { return hc_fuse_write_norm_on(); }

bool hc_write_read_supported(const HcWeights& w, const DeviceView& h, const DeviceView& y, Q4DType y_dtype,
                             const DeviceView& inj, const DeviceView& x_out, const DeviceView& workspace,
                             uint32_t num_tokens) noexcept {
    if (!hc_fuse_write_norm_on()) return false;
    // [12-8] A native int8_w32 module fuses through the native norm launch, never through the shadow kernels.
    if (hc_w32_native(w, h, /*with_inj=*/true)) return hc_w32_write_ok(h, y, y_dtype, inj, x_out, workspace, num_tokens);
    return hc_write_read_geometry_ok(w, h, y, y_dtype, inj, x_out, workspace, num_tokens);
}

Status launch_hc_write_read(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& y,
                            Q4DType y_dtype, const DeviceView& inj, const DeviceView& x_out,
                            const DeviceView& workspace, uint32_t num_tokens, float eps) {
    return hc_write_collapse(stream, w, h, y, y_dtype, inj, x_out, workspace, num_tokens, eps);
}

Status launch_embed_gather(HipStream& stream, const DeviceView& table, const DeviceView& token_ids,
                           const DeviceView& x_out, uint32_t num_tokens, uint32_t hidden) {
    return embed_rows_impl(stream, table, token_ids, x_out, nullptr, num_tokens, hidden, 0u);
}

Status launch_hc_enter_embed(HipStream& stream, const DeviceView& table, const DeviceView& token_ids,
                             const DeviceView& x_out, const DeviceView& h_out, uint32_t num_tokens, uint32_t hidden,
                             uint32_t hc) {
    return embed_rows_impl(stream, table, token_ids, x_out, &h_out, num_tokens, hidden, hc);
}

Status launch_hc_enter(HipStream& stream, const DeviceView& x, const DeviceView& h, uint32_t num_tokens,
                       uint32_t hidden, uint32_t hc) {
    const uint64_t n = uint64_t(num_tokens) * hc * hidden;
    if (n == 0u) return Status::Ok();
    if (!fits(x, uint64_t(num_tokens) * hidden * 2u) || !fits(h, n * 2u)) return bad("enter x/h too small");
    const auto st = static_cast<hipStream_t>(stream.native_handle());
    hipLaunchKernelGGL(k_hc_enter, dim3(elementwise_blocks(n)), dim3(256), 0, st,
                       static_cast<const uint16_t*>(x.dev_ptr), static_cast<uint16_t*>(h.dev_ptr),
                       num_tokens, hidden, hc);
    return hip_err(hipGetLastError(), "launch_hc_enter");
}

Status launch_hc_read(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& x_out,
                      const DeviceView& inj_out, const DeviceView& workspace, uint32_t num_tokens, float eps) {
    return hc_collapse(stream, w, h, x_out, &inj_out, workspace, num_tokens, eps);
}

Status launch_hc_mixer(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& x_out,
                       const DeviceView& workspace, uint32_t num_tokens, float eps) {
    return hc_collapse(stream, w, h, x_out, nullptr, workspace, num_tokens, eps);
}

Status launch_hc_read_f(HipStream& stream, HipBlasLtContext& blt, const HcWeights& w, const DeviceView& h,
                        const DeviceView& x_out, const DeviceView& inj_out, const DeviceView& workspace,
                        uint32_t num_tokens, float eps) {
    return hc_collapse_f(stream, blt, w, h, x_out, &inj_out, workspace, num_tokens, eps);
}

Status launch_hc_mixer_f(HipStream& stream, HipBlasLtContext& blt, const HcWeights& w, const DeviceView& h,
                         const DeviceView& x_out, const DeviceView& workspace, uint32_t num_tokens, float eps) {
    return hc_collapse_f(stream, blt, w, h, x_out, nullptr, workspace, num_tokens, eps);
}

bool hc_write_read_f_supported(const HcWeights& w, const DeviceView& h, const DeviceView& y, Q4DType y_dtype,
                               const DeviceView& inj, const DeviceView& x_out, const DeviceView& workspace,
                               uint32_t num_tokens) noexcept {
    if (!hc_write_down_w14_on()) return false;
    return hc_write_read_f_geometry_ok(w, h, y, y_dtype, inj, x_out, workspace, num_tokens);
}

Status launch_hc_write_read_f(HipStream& stream, HipBlasLtContext& blt, const HcWeights& w, const DeviceView& h,
                              const DeviceView& y, Q4DType y_dtype, const DeviceView& inj, const DeviceView& x_out,
                              const DeviceView& workspace, uint32_t num_tokens, float eps) {
    if (num_tokens == 0u) return Status::Ok();
    if (!hc_write_read_f_supported(w, h, y, y_dtype, inj, x_out, workspace, num_tokens)) {
        Status s = launch_hc_write(stream, h, y, y_dtype, inj, num_tokens, w.hidden, w.hc);
        if (!s.ok()) return s;
        return launch_hc_read_f(stream, blt, w, h, x_out, inj, workspace, num_tokens, eps);
    }
    return hc_collapse_f_wmma(stream, w, h, x_out, &inj, workspace, num_tokens, eps, &y, y_dtype);
}

// ---- [P17-W1] sequence-parallel prefill HC: row-slice entry points (see the header block) ----------------------------------------
namespace {
std::atomic<int> g_pf_hc_sp_override{-1};  // [P17-W1] MAGNETO_Q4_PF_HC_SP_P17 test override
}  // namespace

bool q4_pf_hc_sp_p17_enabled() noexcept {
    const int ov = g_pf_hc_sp_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_PF_HC_SP_P17");
        return e != nullptr && std::string_view(e) == "1";  // [P17-W1 pruned: prefill regression] opt-in only
    }();
    return enabled;
}

void qwen4_set_pf_hc_sp_p17_override_for_test(int mode) {
    g_pf_hc_sp_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool hc_sp_rows_supported_p17(const HcWeights& w, uint32_t full_tokens, uint32_t row_off, uint32_t row_cnt) noexcept {
    if (!q4_pf_hc_sp_p17_enabled()) return false;
    if (w.hc != 4u || w.hidden != 2048u || w.lowrank != 256u) return false;
    if (!hc_prefill_i8_w16_on() || !hc_w16_weights_ok(w, 256u)) return false;  // only the INT8 WMMA W16 pair is slice-exact here
    if (full_tokens > 65535u || row_cnt < kQ4HcSpMinRows || (row_off % kQ4HcSpRowAlign) != 0u) return false;
    return uint64_t(row_off) + row_cnt <= full_tokens;
}

namespace {
// Row views of the full-M tensors for the slice. All offsets are multiples of 64 rows => 16 B aligned.
struct HcSpViews {
    DeviceView h, x, inj, y;
};
bool hc_sp_views(const DeviceView& h, const DeviceView& x_out, const DeviceView* inj, const DeviceView* y, Q4DType y_dtype,
                 uint32_t full, uint32_t off, uint32_t cnt, HcSpViews* out) noexcept {
    constexpr uint64_t K = 8192u, H = 2048u;
    if (!fits(h, uint64_t(full) * K * 2u) || !aligned16(h)) return false;
    if (!fits(x_out, uint64_t(full) * H * 2u) || !aligned16(x_out)) return false;
    out->h = h.slice(uint64_t(off) * K * 2u, uint64_t(cnt) * K * 2u);
    out->x = x_out.slice(uint64_t(off) * H * 2u, uint64_t(cnt) * H * 2u);
    if (inj != nullptr) {
        if (!fits(*inj, uint64_t(full) * 4u * 4u) || !aligned16(*inj)) return false;
        out->inj = inj->slice(uint64_t(off) * 4u * 4u, uint64_t(cnt) * 4u * 4u);
    }
    if (y != nullptr) {
        if (y_dtype != Q4DType::BF16 && y_dtype != Q4DType::F32) return false;
        const uint64_t eb = q4_dtype_bytes(y_dtype);
        if (!fits(*y, uint64_t(full) * H * eb) || !aligned16(*y)) return false;
        out->y = y->slice(uint64_t(off) * H * eb, uint64_t(cnt) * H * eb);
    }
    return true;
}
}  // namespace

Status launch_hc_read_f_rows_p17(HipStream& stream, HipBlasLtContext& blt, const HcWeights& w, const DeviceView& h,
                                 const DeviceView& x_out, const DeviceView* inj_out, const DeviceView& workspace,
                                 uint32_t full_tokens, uint32_t row_off, uint32_t row_cnt, float eps) {
    if (row_cnt == 0u) return Status::Ok();
    if (!hc_sp_rows_supported_p17(w, full_tokens, row_off, row_cnt)) return bad("sp rows: unsupported call (read_f)");
    HcSpViews v;
    if (!hc_sp_views(h, x_out, inj_out, nullptr, Q4DType::BF16, full_tokens, row_off, row_cnt, &v)) {
        return bad("sp rows: h / x_out / inj_out too small or unaligned (read_f)");
    }
    const HcSpScope scope(full_tokens);  // BM = 32 / 64 variant of the FULL launch
    if (inj_out != nullptr) return launch_hc_read_f(stream, blt, w, v.h, v.x, v.inj, workspace, row_cnt, eps);
    return launch_hc_mixer_f(stream, blt, w, v.h, v.x, workspace, row_cnt, eps);
}

Status launch_hc_write_read_f_rows_p17(HipStream& stream, HipBlasLtContext& blt, const HcWeights& w, const DeviceView& h,
                                       const DeviceView& y, Q4DType y_dtype, const DeviceView& inj, const DeviceView& x_out,
                                       const DeviceView& workspace, uint32_t full_tokens, uint32_t row_off, uint32_t row_cnt,
                                       float eps) {
    if (row_cnt == 0u) return Status::Ok();
    if (!hc_sp_rows_supported_p17(w, full_tokens, row_off, row_cnt)) return bad("sp rows: unsupported call (write_read_f)");
    HcSpViews v;
    if (!hc_sp_views(h, x_out, &inj, &y, y_dtype, full_tokens, row_off, row_cnt, &v)) {
        return bad("sp rows: h / y / inj / x_out too small or unaligned (write_read_f)");
    }
    const HcSpScope scope(full_tokens);
    return launch_hc_write_read_f(stream, blt, w, v.h, v.y, y_dtype, v.inj, v.x, workspace, row_cnt, eps);
}

// ---- [P21] knobs / launch counters (qwen4_mhc.hpp) -------------------------------------------------------------------------------
bool q4_mhc_down_occ_p21_enabled() noexcept { return hc_down_occ_p21_on(); }
void set_mhc_down_occ_p21_override(int mode) noexcept {
    g_mhc_down_occ_p21_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}
int      get_mhc_down_occ_p21_override() noexcept { return g_mhc_down_occ_p21_override.load(std::memory_order_relaxed); }
uint64_t get_mhc_down_occ_p21_launches() noexcept { return g_mhc_down_occ_p21_launches.load(std::memory_order_relaxed); }
void     reset_mhc_down_occ_p21_launches() noexcept { g_mhc_down_occ_p21_launches.store(0u, std::memory_order_relaxed); }

bool q4_mhc_dec_occ_p21_enabled() noexcept { return hc_dec_occ_p21_on(); }
void set_mhc_dec_occ_p21_override(int mode) noexcept {
    g_mhc_dec_occ_p21_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}
int      get_mhc_dec_occ_p21_override() noexcept { return g_mhc_dec_occ_p21_override.load(std::memory_order_relaxed); }
uint64_t get_mhc_dec_occ_p21_down_launches() noexcept {
    return g_mhc_dec_occ_p21_down_launches.load(std::memory_order_relaxed);
}
uint64_t get_mhc_dec_occ_p21_up_launches() noexcept { return g_mhc_dec_occ_p21_up_launches.load(std::memory_order_relaxed); }
void     reset_mhc_dec_occ_p21_launches() noexcept {
    g_mhc_dec_occ_p21_down_launches.store(0u, std::memory_order_relaxed);
    g_mhc_dec_occ_p21_up_launches.store(0u, std::memory_order_relaxed);
}

// ---- [P22] MAGNETO_Q4_MHC_DEC_FAST_P22 (qwen4_mhc.hpp) ----------------------------------------------------------------------------
bool q4_mhc_dec_fast_p22_enabled() noexcept { return hc_dec_fast_p22_on(); }
void set_mhc_dec_fast_p22_override(int mode) noexcept {
    g_mhc_dec_fast_p22_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}
int      get_mhc_dec_fast_p22_override() noexcept { return g_mhc_dec_fast_p22_override.load(std::memory_order_relaxed); }
uint64_t get_mhc_dec_fast_p22_launches() noexcept { return g_mhc_dec_fast_p22_launches.load(std::memory_order_relaxed); }
void     reset_mhc_dec_fast_p22_launches() noexcept { g_mhc_dec_fast_p22_launches.store(0u, std::memory_order_relaxed); }

// ---- [P23] MAGNETO_Q4_DEC_MHC_P2P_P23 (qwen4_mhc.hpp) ----------------------------------------------------------------------------
bool q4_dec_mhc_p2p_p23_enabled() noexcept { return hc_dec_mhc_p2p_p23_on(); }
void set_dec_mhc_p2p_p23_override(int mode) noexcept {
    g_dec_mhc_p2p_p23_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}
int      get_dec_mhc_p2p_p23_override() noexcept { return g_dec_mhc_p2p_p23_override.load(std::memory_order_relaxed); }
uint64_t get_dec_mhc_p2p_p23_launches() noexcept { return g_dec_mhc_p2p_p23_launches.load(std::memory_order_relaxed); }
void     reset_dec_mhc_p2p_p23_launches() noexcept { g_dec_mhc_p2p_p23_launches.store(0u, std::memory_order_relaxed); }

// ---- [P23] MAGNETO_Q4_PF_MHC_P23 (qwen4_mhc.hpp) ---------------------------------------------------------------------------------
bool q4_pf_mhc_p23_enabled() noexcept { return hc_pf_mhc_p23_on(); }
void set_pf_mhc_p23_override(int mode) noexcept {
    g_pf_mhc_p23_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}
int      get_pf_mhc_p23_override() noexcept { return g_pf_mhc_p23_override.load(std::memory_order_relaxed); }
uint64_t get_pf_mhc_p23_launches() noexcept { return g_pf_mhc_p23_launches.load(std::memory_order_relaxed); }
void     reset_pf_mhc_p23_launches() noexcept { g_pf_mhc_p23_launches.store(0u, std::memory_order_relaxed); }

// ---- [P24] MAGNETO_Q4_MHC_DEC_I8_P24 (qwen4_mhc.hpp) -----------------------------------------------------------------------------
bool q4_mhc_dec_i8_p24_enabled() noexcept { return hc_dec_i8_p24_on(); }
void set_mhc_dec_i8_p24_override(int mode) noexcept {
    g_mhc_dec_i8_p24_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}
int      get_mhc_dec_i8_p24_override() noexcept { return g_mhc_dec_i8_p24_override.load(std::memory_order_relaxed); }
uint64_t get_mhc_dec_i8_p24_down_launches() noexcept {
    return g_mhc_dec_i8_p24_down_launches.load(std::memory_order_relaxed);
}
uint64_t get_mhc_dec_i8_p24_up_launches() noexcept { return g_mhc_dec_i8_p24_up_launches.load(std::memory_order_relaxed); }
void     reset_mhc_dec_i8_p24_launches() noexcept {
    g_mhc_dec_i8_p24_down_launches.store(0u, std::memory_order_relaxed);
    g_mhc_dec_i8_p24_up_launches.store(0u, std::memory_order_relaxed);
}

// ---- [P24] MAGNETO_Q4_MHC_PF_BM128_P24 (qwen4_mhc.hpp) ---------------------------------------------------------------------------
bool q4_mhc_pf_bm128_p24_enabled() noexcept { return hc_pf_bm128_p24_on(); }
void set_mhc_pf_bm128_p24_override(int mode) noexcept {
    g_mhc_pf_bm128_p24_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}
int      get_mhc_pf_bm128_p24_override() noexcept { return g_mhc_pf_bm128_p24_override.load(std::memory_order_relaxed); }
uint64_t get_mhc_pf_bm128_p24_launches() noexcept { return g_mhc_pf_bm128_p24_launches.load(std::memory_order_relaxed); }
void     reset_mhc_pf_bm128_p24_launches() noexcept { g_mhc_pf_bm128_p24_launches.store(0u, std::memory_order_relaxed); }

// ---- [P25] MAGNETO_Q4_MHC_CU_P25 (qwen4_mhc.hpp) ---------------------------------------------------------------------------------
bool q4_mhc_cu_p25_enabled() noexcept { return hc_cu_p25_on(); }
void set_mhc_cu_p25_override(int mode) noexcept {
    g_mhc_cu_p25_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}
int      get_mhc_cu_p25_override() noexcept { return g_mhc_cu_p25_override.load(std::memory_order_relaxed); }
uint64_t get_mhc_cu_p25_down_launches() noexcept { return g_mhc_cu_p25_down_launches.load(std::memory_order_relaxed); }
uint64_t get_mhc_cu_p25_up_launches() noexcept { return g_mhc_cu_p25_up_launches.load(std::memory_order_relaxed); }
void     reset_mhc_cu_p25_launches() noexcept {
    g_mhc_cu_p25_down_launches.store(0u, std::memory_order_relaxed);
    g_mhc_cu_p25_up_launches.store(0u, std::memory_order_relaxed);
}

// ---- [P25] MAGNETO_Q4_HC_WN_DOWN_P25 (qwen4_mhc.hpp) -----------------------------------------------------------------------------
bool qwen4_hc_wn_down_p25_enabled() noexcept { return hc_wn_down_p25_on(); }
void set_hc_wn_down_p25_override(int mode) noexcept {
    g_hc_wn_down_p25_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}
int      get_hc_wn_down_p25_override() noexcept { return g_hc_wn_down_p25_override.load(std::memory_order_relaxed); }
uint64_t get_hc_wn_down_p25_launches() noexcept { return g_hc_wn_down_p25_launches.load(std::memory_order_relaxed); }
void     reset_hc_wn_down_p25_launches() noexcept { g_hc_wn_down_p25_launches.store(0u, std::memory_order_relaxed); }

bool hc_write_norm_down_p25_supported(const HcWeights& w, const DeviceView& h, const DeviceView& y, Q4DType y_dtype,
                                      const DeviceView& inj, const DeviceView& x_out, const DeviceView& workspace,
                                      uint32_t num_tokens) noexcept {
    if (!hc_wn_down_p25_on() || !hc_fuse_write_norm_on()) return false;
    if (hc_w32_native(w, h, /*with_inj=*/true)) return false;
    if (hc_wmma_x_supported(w, h, x_out, num_tokens, /*with_inj=*/true) ||
        hc_mt_wmma_supported(w, h, x_out, num_tokens, /*with_inj=*/true) ||
        hc_p20_down_applies(w, num_tokens, /*with_inj=*/true) || hc_p20_up_applies(w, num_tokens) ||
        hc_p24_dec_applies(w, num_tokens, /*with_inj=*/true) ||
        hc_du64_ok(w, &h, &y, y_dtype, &inj, x_out, workspace, num_tokens, y_dtype == Q4DType::BF16 ? 1u : 2u)) {
        return false;
    }
    return hc_write_read_geometry_ok(w, h, y, y_dtype, inj, x_out, workspace, num_tokens) &&
           hc_p25_wn_down_applies(w, num_tokens, /*force_override_check=*/true);
}

Status launch_hc_write_norm_down_p25(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& y,
                                     Q4DType y_dtype, const DeviceView& inj, const DeviceView& x_out,
                                     const DeviceView& workspace, uint32_t num_tokens, float eps) {
    if (num_tokens == 0u) return Status::Ok();
    if (!hc_write_norm_down_p25_supported(w, h, y, y_dtype, inj, x_out, workspace, num_tokens)) {
        return hc_write_collapse(stream, w, h, y, y_dtype, inj, x_out, workspace, num_tokens, eps);
    }
    const uint32_t H        = w.hidden;
    const uint32_t S        = w.hc;
    const uint32_t R        = w.lowrank;
    const uint64_t K        = uint64_t(S) * H;
    auto* const    wsb      = static_cast<uint8_t*>(workspace.dev_ptr);
    const uint64_t hn_bytes = q4_align256(uint64_t(num_tokens) * K * 4u);
    const uint64_t x_bytes  = hc_workspace_bytes(num_tokens, H, S, R);
    float* const   hnw      = reinterpret_cast<float*>(wsb);
    float* const   dws      = reinterpret_cast<float*>(wsb + hn_bytes);
    auto* const    h_new    = reinterpret_cast<uint16_t*>(wsb + x_bytes);
    auto* const    inj_new  = reinterpret_cast<float*>(wsb + x_bytes + q4_align256(uint64_t(num_tokens) * K * 2u));
    return hc_p25_wn_down_launch(static_cast<hipStream_t>(stream.native_handle()), w, static_cast<uint16_t*>(h.dev_ptr),
                                 y.dev_ptr, y_dtype, static_cast<float*>(inj.dev_ptr),
                                 static_cast<const uint16_t*>(w.norm_w.dev_ptr), h_new, hnw,
                                 static_cast<const int8_t*>(w.w_down_i8.dev_ptr), static_cast<const float*>(w.w_down_s.dev_ptr),
                                 static_cast<const uint16_t*>(w.w_inj.dev_ptr), dws, inj_new,
                                 static_cast<uint16_t*>(x_out.dev_ptr), num_tokens, eps);
}

// ---- [P21] token-sliced Class F (qwen4_mhc.hpp) ----------------------------------------------------------------------------------
namespace {
std::atomic<uint64_t> g_mhc_tokens_p21_launches{0u};

// true iff hc_collapse_f_wmma, called for an UNSLICED T-token collapse, routes to hc_collapse_f_i8_w16 (its exact gate sequence:
// f16 on, the fused-WMMA min T, no 1PASS, W7 on, the W10 branch, then the W16 knob + INT8 shadows). Production geometry only.
bool hc_wmma_reaches_w16_p21(const HcWeights& w, uint32_t T) noexcept {
    const uint32_t R = w.lowrank;
    if (T == 0u || T > 65535u || w.hc != 4u || w.hidden != kFH || R != 256u) return false;
    if (!hc_prefill_i8_w16_on() || !hc_w16_weights_ok(w, R)) return false;
    const int  ov_f16    = g_hc_f16_wmma_override.load(std::memory_order_relaxed);
    const int  ov_1p     = g_hc_prefill_1pass_override.load(std::memory_order_relaxed);
    const bool use_1pass = q4_hc_prefill_1pass_enabled() && !(ov_f16 > 0 && ov_1p < 0);
    const bool force_w13 = hc_w13_force_min_tokens(R);
    const bool force_w7  = g_hc_prefill_w7_override.load(std::memory_order_relaxed) >= 0 ||
                          g_hc_prefill_w8_override.load(std::memory_order_relaxed) >= 0 ||
                          g_hc_prefill_w10_override.load(std::memory_order_relaxed) >= 0 ||
                          g_hc_down_w12_override.load(std::memory_order_relaxed) >= 0 ||
                          g_hc_prefill_i8_w16_override.load(std::memory_order_relaxed) > 0;
    const uint32_t min_t = force_w13 ? 17u : ((ov_f16 > 0 || ov_1p >= 0 || force_w7) ? 64u : 256u);
    if (!mhc_f16_wmma_enabled() || T < min_t || use_1pass || !q4_hc_prefill_w7_enabled()) return false;
    return hc_w10_branch_active(R) && (T >= kBM64 || force_w13);
}

// hc_collapse_f's own gate in front of hc_collapse_f_wmma (launch_hc_read_f / launch_hc_mixer_f, T > 16).
bool hc_read_f_reaches_wmma_p21(const HcWeights& w, const DeviceView& h, const DeviceView& x_out, uint32_t T) noexcept {
    const bool force_w13 = hc_w13_force_min_tokens(w.lowrank);
    const bool force_w64 = g_hc_prefill_1pass_override.load(std::memory_order_relaxed) >= 0 ||
                           g_hc_prefill_w7_override.load(std::memory_order_relaxed) >= 0 ||
                           g_hc_prefill_w8_override.load(std::memory_order_relaxed) >= 0 ||
                           g_hc_prefill_w10_override.load(std::memory_order_relaxed) >= 0 ||
                           g_hc_prefill_i8_w16_override.load(std::memory_order_relaxed) > 0;
    const uint32_t fused_min_t = force_w13 ? 17u : (force_w64 ? 64u : 256u);
    return T > 16u && T >= fused_min_t && T <= 65535u && aligned16(h) && aligned16(w.norm_w) && aligned16(w.w_down) &&
           aligned16(w.w_up) && aligned16(x_out);
}

bool hc_tokens_p21_range_ok(uint32_t full, uint32_t off, uint32_t cnt) noexcept {
    return full != 0u && cnt != 0u && off < full && cnt <= full - off;
}

// The slice worker: the views are the FULL-T ones; every per-token operand is offset by tok_offset rows with its exact stride, the
// workspace keeps the full-T layout (r_inv at + 0, d at + q4_align256(full * 16)), and the BM variant is keyed on the full T.
Status hc_tokens_p21_launch(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& x_out,
                            const DeviceView* inj_out, const DeviceView& workspace, uint32_t full, uint32_t off, uint32_t cnt,
                            float eps, const DeviceView* y, Q4DType y_dtype) {
    const uint32_t  R    = w.lowrank;
    auto* const     hp   = static_cast<uint16_t*>(h.dev_ptr) + uint64_t(off) * kFK;
    auto* const     xo   = static_cast<uint16_t*>(x_out.dev_ptr) + uint64_t(off) * kFH;
    const auto*     nwp  = static_cast<const uint16_t*>(w.norm_w.dev_ptr);
    auto* const     ws8  = static_cast<uint8_t*>(workspace.dev_ptr);
    const uint64_t  rinv_bytes = q4_align256(uint64_t(full) * 4u * sizeof(float));
    float* const    rinv = reinterpret_cast<float*>(ws8) + uint64_t(off) * 4u;
    float* const    dws  = reinterpret_cast<float*>(ws8 + rinv_bytes) + uint64_t(off) * R;
    DeviceView      inj_s;
    DeviceView      y_s;
    if (inj_out != nullptr) inj_s = inj_out->slice(uint64_t(off) * 4u * sizeof(float), uint64_t(cnt) * 4u * sizeof(float));
    if (y != nullptr) {
        const uint64_t eb = q4_dtype_bytes(y_dtype);
        y_s               = y->slice(uint64_t(off) * kFH * eb, uint64_t(cnt) * kFH * eb);
    }
    const HcSpScope scope(full);  // BM = 32 / 64 / P21 down variant of the FULL launch
    const auto      st = static_cast<hipStream_t>(stream.native_handle());
    Status s = hc_collapse_f_i8_w16(st, w, hp, nwp, xo, inj_out != nullptr ? &inj_s : nullptr, rinv, dws, cnt, R, eps,
                                    y != nullptr ? &y_s : nullptr, y_dtype);
    if (s.ok()) g_mhc_tokens_p21_launches.fetch_add(1u, std::memory_order_relaxed);
    return s;
}
}  // namespace

bool hc_write_read_f_tokens_p21_supported(const HcWeights& w, const DeviceView& h, const DeviceView& y, Q4DType y_dtype,
                                          const DeviceView& inj, const DeviceView& x_out, const DeviceView& workspace,
                                          uint32_t full_tokens, uint32_t tok_offset, uint32_t tok_count) noexcept {
    if (!hc_tokens_p21_range_ok(full_tokens, tok_offset, tok_count)) return false;
    // The unsliced call: fused write + read supported (W14 knob, geometry, 16 B alignment of h / y / inj / x_out, full-T workspace)
    // AND routed to the W16 INT8 pair.
    return hc_write_read_f_supported(w, h, y, y_dtype, inj, x_out, workspace, full_tokens) &&
           hc_wmma_reaches_w16_p21(w, full_tokens);
}

Status launch_hc_write_read_f_tokens_p21(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& y,
                                         Q4DType y_dtype, const DeviceView& inj, const DeviceView& x_out,
                                         const DeviceView& workspace, uint32_t full_tokens, uint32_t tok_offset,
                                         uint32_t tok_count, float eps) {
    if (tok_count == 0u) return Status::Ok();
    if (!hc_write_read_f_tokens_p21_supported(w, h, y, y_dtype, inj, x_out, workspace, full_tokens, tok_offset, tok_count)) {
        return bad("write_read_f tokens_p21: unsupported slice (range, geometry, workspace, or the unsliced call is not W16)");
    }
    return hc_tokens_p21_launch(stream, w, h, x_out, &inj, workspace, full_tokens, tok_offset, tok_count, eps, &y, y_dtype);
}

bool hc_read_f_tokens_p21_supported(const HcWeights& w, const DeviceView& h, const DeviceView& x_out, const DeviceView* inj_out,
                                    const DeviceView& workspace, uint32_t full_tokens, uint32_t tok_offset,
                                    uint32_t tok_count) noexcept {
    if (!hc_tokens_p21_range_ok(full_tokens, tok_offset, tok_count)) return false;
    if (!hc_wmma_reaches_w16_p21(w, full_tokens) || !hc_read_f_reaches_wmma_p21(w, h, x_out, full_tokens)) return false;
    const uint32_t H = w.hidden, S = w.hc, R = w.lowrank;
    const uint64_t K = uint64_t(S) * H;
    if (!fits(h, uint64_t(full_tokens) * K * 2u) || !fits(x_out, uint64_t(full_tokens) * H * 2u)) return false;
    if (!fits(w.norm_w, K * 2u)) return false;
    if (!fits(w.w_down, uint64_t(R) * K * 2u) || !fits(w.w_up, K * R * 2u)) return false;
    if (inj_out != nullptr) {
        if (!fits(w.w_inj, uint64_t(S) * K * 2u) || !aligned16(w.w_inj)) return false;
        if (!fits(*inj_out, uint64_t(full_tokens) * S * 4u) || !aligned16(*inj_out)) return false;
    }
    return fits(workspace, hc_class_f_workspace_bytes(full_tokens, H, S, R)) && aligned16(workspace);
}

Status launch_hc_read_f_tokens_p21(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& x_out,
                                   const DeviceView* inj_out, const DeviceView& workspace, uint32_t full_tokens,
                                   uint32_t tok_offset, uint32_t tok_count, float eps) {
    if (tok_count == 0u) return Status::Ok();
    if (!hc_read_f_tokens_p21_supported(w, h, x_out, inj_out, workspace, full_tokens, tok_offset, tok_count)) {
        return bad("read_f tokens_p21: unsupported slice (range, geometry, workspace, or the unsliced call is not W16)");
    }
    return hc_tokens_p21_launch(stream, w, h, x_out, inj_out, workspace, full_tokens, tok_offset, tok_count, eps, nullptr,
                                Q4DType::BF16);
}

uint64_t get_mhc_tokens_p21_launches() noexcept { return g_mhc_tokens_p21_launches.load(std::memory_order_relaxed); }
void     reset_mhc_tokens_p21_launches() noexcept { g_mhc_tokens_p21_launches.store(0u, std::memory_order_relaxed); }

Status launch_hc_quantize_i8(HipStream& stream, const DeviceView& w_bf16, const DeviceView& w_i8,
                             const DeviceView& w_scale_f32, uint32_t rows, uint32_t cols) {
    if (rows == 0u || cols == 0u) return Status::Ok();
    if ((cols & 7u) != 0u) return bad("hc_quantize_i8: cols must be multiple of 8");
    const uint64_t n = uint64_t(rows) * cols;
    if (!fits(w_bf16, n * 2u) || !aligned16(w_bf16)) return bad("hc_quantize_i8: w_bf16 too small / unaligned");
    if (!fits(w_i8, n) || !aligned8(w_i8)) return bad("hc_quantize_i8: w_i8 too small / unaligned");
    if (!fits(w_scale_f32, uint64_t(rows) * 4u)) return bad("hc_quantize_i8: w_scale too small");
    const auto     st = static_cast<hipStream_t>(stream.native_handle());
    const uint32_t gx = detail::moe_grid_avoid_stall(1u, (rows + kWaves - 1u) / kWaves, kWaves);
    hipLaunchKernelGGL(k_hc_quantize_i8, dim3(gx), dim3(kThreads), 0, st,
                       static_cast<const uint16_t*>(w_bf16.dev_ptr),
                       static_cast<int8_t*>(w_i8.dev_ptr),
                       static_cast<float*>(w_scale_f32.dev_ptr),
                       rows, cols);
    return hip_err(hipGetLastError(), "launch_hc_quantize_i8");
}

Status launch_hc_quantize_w32(HipStream& stream, const DeviceView& w_bf16, const DeviceView& w_q,
                              const DeviceView& w_scale_f16, uint32_t rows, uint32_t cols) {
    if (rows == 0u || cols == 0u) return Status::Ok();
    if ((cols % kQ4HcW32Group) != 0u) return bad("hc_quantize_w32: cols must be a multiple of 32");
    const uint64_t n      = uint64_t(rows) * cols;
    const uint64_t groups = n / kQ4HcW32Group;
    if (!fits(w_bf16, n * 2u) || !aligned16(w_bf16)) return bad("hc_quantize_w32: w_bf16 too small / unaligned");
    if (!fits(w_q, n) || !aligned16(w_q)) return bad("hc_quantize_w32: w_q too small / unaligned");
    if (!fits(w_scale_f16, groups * 2u) || !aligned16(w_scale_f16)) {
        return bad("hc_quantize_w32: w_scale too small / unaligned");
    }
    const auto st = static_cast<hipStream_t>(stream.native_handle());
    hipLaunchKernelGGL(k_hc_quantize_w32, dim3(elementwise_blocks(groups)), dim3(256), 0, st,
                       static_cast<const uint16_t*>(w_bf16.dev_ptr), static_cast<int8_t*>(w_q.dev_ptr),
                       static_cast<uint16_t*>(w_scale_f16.dev_ptr), groups);
    return hip_err(hipGetLastError(), "launch_hc_quantize_w32");
}

Status launch_hc_write(HipStream& stream, const DeviceView& h, const DeviceView& y, Q4DType y_dtype,
                       const DeviceView& inj, uint32_t num_tokens, uint32_t hidden, uint32_t hc) {
    const uint64_t n = uint64_t(num_tokens) * hc * hidden;
    if (n == 0u) return Status::Ok();
    if (!fits(h, n * 2u)) return bad("write h too small");
    if (!fits(y, uint64_t(num_tokens) * hidden * q4_dtype_bytes(y_dtype))) return bad("write y too small");
    if (!fits(inj, uint64_t(num_tokens) * hc * 4u)) return bad("write inj too small");
    const auto st = static_cast<hipStream_t>(stream.native_handle());
    if (hc == 4u && (hidden & 7u) == 0u && num_tokens <= 65535u && aligned16(h) && aligned16(y) && aligned16(inj)) {
        const uint32_t gx = (hidden / 8u + 255u) / 256u;
        const uint32_t gy = detail::moe_grid_avoid_stall(gx, num_tokens, 8u);
        if (y_dtype == Q4DType::BF16) {
            hipLaunchKernelGGL((k_hc_write_vec8<true>), dim3(gx, gy), dim3(256), 0, st,
                               static_cast<uint16_t*>(h.dev_ptr), static_cast<const void*>(y.dev_ptr),
                               static_cast<const float*>(inj.dev_ptr), num_tokens, hidden);
        } else {
            hipLaunchKernelGGL((k_hc_write_vec8<false>), dim3(gx, gy), dim3(256), 0, st,
                               static_cast<uint16_t*>(h.dev_ptr), static_cast<const void*>(y.dev_ptr),
                               static_cast<const float*>(inj.dev_ptr), num_tokens, hidden);
        }
        return hip_err(hipGetLastError(), "launch_hc_write");
    }
    if (y_dtype == Q4DType::BF16) {
        hipLaunchKernelGGL((k_hc_write<true>), dim3(elementwise_blocks(n)), dim3(256), 0, st,
                           static_cast<uint16_t*>(h.dev_ptr), static_cast<const void*>(y.dev_ptr),
                           static_cast<const float*>(inj.dev_ptr), num_tokens, hidden, hc);
    } else {
        hipLaunchKernelGGL((k_hc_write<false>), dim3(elementwise_blocks(n)), dim3(256), 0, st,
                           static_cast<uint16_t*>(h.dev_ptr), static_cast<const void*>(y.dev_ptr),
                           static_cast<const float*>(inj.dev_ptr), num_tokens, hidden, hc);
    }
    return hip_err(hipGetLastError(), "launch_hc_write");
}

} // namespace magneto::qwen4
