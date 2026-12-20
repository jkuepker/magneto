// models/qwen4/kernels/qwen4_moe_fp8.hip — Qwen4 256-expert MoE (§3.7): FP32 router softmax + top-8,
// exact OCP E4M3FN + 128x128 block-scaled routed experts, BF16 shared expert + sigmoid gate.
//
// Class X (rows_exact, this TU, IEEE-strict): device-side bucketing of (token, k) pairs by expert, then one
// wave per gate/up row (two adjacent rows for down) with the expert's weight rows cached in registers across all
// of its pairs; each lane owns fixed 16 B (gate/up) / 8 B (down) FP8 chunks, the chunk partial is scaled by its
// `weight_scale_inv` block in FP32 and accumulated per lane in ascending chunk order, then one fixed butterfly
// reduction. Unweighted down partials go to `part[pair, n]` and `k_moe_combine` sums k ascending; for T <= 8,
// topk == 8, I == 256, `k_moe_down_combine_x8` fuses down + combine with the SAME per-pair dot and k order, so
// the result of token row t never depends on how many rows are in the launch. Zero global atomics, zero host
// readbacks.
// Class F (rows_exact == false): grouped BF16-WMMA (in-register FP8 weight dequant) prefill lives in `qwen4_moe_fp8_wmma.hip` (fast-math).

#include "qwen4_moe_internal.hpp"

#include "common.cuh"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace magneto::qwen4 {
namespace {

using kernels::bf_dot8;
using kernels::bf_hi;
using kernels::bf_lo;
using kernels::f2bf_rne;
using kernels::wave32_sum;

constexpr uint32_t kWaves   = 8u;
constexpr uint32_t kThreads = kWaves * 32u;

// Exact OCP F8_E4M3FN (torch.float8_e4m3fn) -> FP32: S(1) E(4, bias 7) M(3); E == 0 subnormal m * 2^-9;
// 0x7F / 0xFF -> quiet NaN; no infinities. Pure bit construction (no FNUZ ambiguity, no FTZ).
__device__ __forceinline__ float fp8_e4m3fn_to_f32(uint32_t b) {
    const uint32_t s = (b & 0x80u) << 24;
    const uint32_t u = b & 0x7Fu;
    if (u == 0x7Fu) return __uint_as_float(0x7FC00000u);
    const uint32_t e = u >> 3;
    const uint32_t m = u & 7u;
    if (e == 0u) {
        const float mag = float(m) * 0.001953125f;  // m * 2^-9, exact
        return __uint_as_float(s | __float_as_uint(mag));
    }
    return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}

// 4 FP8 bytes (little-endian in `w`) . 4 BF16 activations (packed in `xa` = elements 0,1 and `xb` = 2,3),
// continuing the fixed fmaf chain `p`. On gfx1200/1201 the hardware v_cvt_pk_f32_fp8 does the OCP E4M3FN decode
// branch-free (no per-byte compare masks, which previously blew the SGPR budget in unrolled loops).
typedef float v2f32 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float fp8x4_fma_bf16x4(uint32_t w, uint32_t xa, uint32_t xb, float p) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    const v2f32 w01 = __builtin_amdgcn_cvt_pk_f32_fp8(w, false);
    const v2f32 w23 = __builtin_amdgcn_cvt_pk_f32_fp8(w, true);
    p = fmaf(w01[0], bf_lo(xa), p);
    p = fmaf(w01[1], bf_hi(xa), p);
    p = fmaf(w23[0], bf_lo(xb), p);
    p = fmaf(w23[1], bf_hi(xb), p);
#else
    p = fmaf(fp8_e4m3fn_to_f32(w & 0xFFu), bf_lo(xa), p);
    p = fmaf(fp8_e4m3fn_to_f32((w >> 8) & 0xFFu), bf_hi(xa), p);
    p = fmaf(fp8_e4m3fn_to_f32((w >> 16) & 0xFFu), bf_lo(xb), p);
    p = fmaf(fp8_e4m3fn_to_f32(w >> 24), bf_hi(xb), p);
#endif
    return p;
}

// 16 FP8 (one 16 B chunk) . 16 BF16 (two 16 B chunks), fixed ascending chain from 0.
__device__ __forceinline__ float fp8x16_dot_bf16x16(uint4 w, uint4 x0, uint4 x1) {
    float p = fp8x4_fma_bf16x4(w.x, x0.x, x0.y, 0.0f);
    p = fp8x4_fma_bf16x4(w.y, x0.z, x0.w, p);
    p = fp8x4_fma_bf16x4(w.z, x1.x, x1.y, p);
    p = fp8x4_fma_bf16x4(w.w, x1.z, x1.w, p);
    return p;
}

// Hoisted-decode variants: decode the FP8 weights to FP32 ONCE (same hardware / bit construction as
// fp8x4_fma_bf16x4), then dot against several activation rows. The fmaf chains below are operand-for-operand and
// order-for-order identical to fp8x16_dot_bf16x16 / fp8x8_dot_bf16x8 (chain starts from 0.0f, ascending element
// order, fmaf(w, x, p)), so every result is bit-identical. `f` is only ever indexed with compile-time constants after
// inlining (register arrays, no scratch).
__device__ __forceinline__ void fp8x4_decode_f32(uint32_t w, float* f) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    const v2f32 w01 = __builtin_amdgcn_cvt_pk_f32_fp8(w, false);
    const v2f32 w23 = __builtin_amdgcn_cvt_pk_f32_fp8(w, true);
    f[0] = w01[0];
    f[1] = w01[1];
    f[2] = w23[0];
    f[3] = w23[1];
#else
    f[0] = fp8_e4m3fn_to_f32(w & 0xFFu);
    f[1] = fp8_e4m3fn_to_f32((w >> 8) & 0xFFu);
    f[2] = fp8_e4m3fn_to_f32((w >> 16) & 0xFFu);
    f[3] = fp8_e4m3fn_to_f32(w >> 24);
#endif
}

__device__ __forceinline__ float f32x4_fma_bf16x4(const float* f, uint32_t xa, uint32_t xb, float p) {
    p = fmaf(f[0], bf_lo(xa), p);
    p = fmaf(f[1], bf_hi(xa), p);
    p = fmaf(f[2], bf_lo(xb), p);
    p = fmaf(f[3], bf_hi(xb), p);
    return p;
}

// f[0..15] . 16 BF16 (two 16 B chunks) == fp8x16_dot_bf16x16 on the pre-decoded weights.
__device__ __forceinline__ float f32x16_dot_bf16x16(const float* f, uint4 x0, uint4 x1) {
    float p = f32x4_fma_bf16x4(f, x0.x, x0.y, 0.0f);
    p = f32x4_fma_bf16x4(f + 4, x0.z, x0.w, p);
    p = f32x4_fma_bf16x4(f + 8, x1.x, x1.y, p);
    p = f32x4_fma_bf16x4(f + 12, x1.z, x1.w, p);
    return p;
}

// 8 FP8 (one 8 B chunk) . 8 BF16 (one 16 B chunk), fixed ascending chain from 0.
__device__ __forceinline__ float fp8x8_dot_bf16x8(uint2 w, uint4 m) {
    float p = fp8x4_fma_bf16x4(w.x, m.x, m.y, 0.0f);
    p = fp8x4_fma_bf16x4(w.y, m.z, m.w, p);
    return p;
}

// f[0..7] (pre-decoded, see fp8x4_decode_f32) . 8 BF16 == fp8x8_dot_bf16x8.
__device__ __forceinline__ float f32x8_dot_bf16x8(const float* f, uint4 m) {
    float p = f32x4_fma_bf16x4(f, m.x, m.y, 0.0f);
    p = f32x4_fma_bf16x4(f + 4, m.z, m.w, p);
    return p;
}

__device__ __forceinline__ float sigmoid_f32(float v) { return 1.0f / (1.0f + expf(-v)); }
__device__ __forceinline__ float silu_f32(float v) { return v / (1.0f + expf(-v)); }

// ---------------------------------------------------------------------------------------------------------
// Router: one wave per token; lane owns experts {lane + 32 j}, j < 8.
// ---------------------------------------------------------------------------------------------------------
// One wave routes one token (`lg` = its [E] logits). ids/wts get [t * topk + lane]; `ids_mirror` (optional, LDS)
// gets the same ids at the same index so a fused consumer needs no global-memory visibility.
__device__ __forceinline__ void router_topk_token(const float* __restrict__ lg, uint32_t lane, uint32_t t,
                                                  int32_t* __restrict__ ids, float* __restrict__ wts,
                                                  int32_t* ids_mirror, uint32_t num_experts, uint32_t topk,
                                                  uint32_t renorm) {
    const float kNegInf = __uint_as_float(0xFF800000u);

    float p[8];
    float m = kNegInf;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t e = j * 32u + lane;
        p[j] = (e < num_experts) ? lg[e] : kNegInf;
        m = fmaxf(m, p[j]);
    }
#pragma unroll
    for (uint32_t off = 16u; off >= 1u; off >>= 1) m = fmaxf(m, __shfl_xor(m, off, 32));

    float s = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t e = j * 32u + lane;
        p[j] = (e < num_experts) ? expf(p[j] - m) : 0.0f;
        s += p[j];
    }
    s = wave32_sum(s);
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t e = j * 32u + lane;
        p[j] = (e < num_experts) ? (p[j] / s) : -1.0f;  // probabilities are >= 0; -1 never wins
    }

    float    my_w   = 0.0f;
    int32_t  my_id  = 0;
    float    selsum = 0.0f;
    for (uint32_t k = 0u; k < topk; ++k) {
        float    bv = -3.0f;
        uint32_t bi = 0xFFFFFFFFu;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {  // ascending expert id within the lane: strict '>' keeps the lowest
            if (p[j] > bv) { bv = p[j]; bi = j * 32u + lane; }
        }
#pragma unroll
        for (uint32_t off = 16u; off >= 1u; off >>= 1) {
            const float    ov = __shfl_xor(bv, off, 32);
            const uint32_t oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            if (j * 32u + lane == bi) p[j] = -2.0f;  // removed (< any valid probability)
        }
        if (lane == k) { my_w = bv; my_id = static_cast<int32_t>(bi); }
        selsum += bv;  // identical in every lane, k ascending
    }
    if (lane < topk) {
        ids[uint64_t(t) * topk + lane] = my_id;
        wts[uint64_t(t) * topk + lane] = (renorm != 0u) ? (my_w / selsum) : my_w;
        if (ids_mirror != nullptr) ids_mirror[t * topk + lane] = my_id;
    }
}

__global__ __launch_bounds__(kThreads) void k_router_topk(const float* __restrict__ logits,
                                                          int32_t* __restrict__ ids, float* __restrict__ wts,
                                                          uint32_t num_tokens, uint32_t num_experts,
                                                          uint32_t topk, uint32_t renorm) {
    const uint32_t t = blockIdx.x * kWaves + (threadIdx.x >> 5);
    if (t >= num_tokens) return;
    router_topk_token(logits + uint64_t(t) * num_experts, threadIdx.x & 31u, t, ids, wts, nullptr, num_experts, topk,
                      renorm);
}

// ---------------------------------------------------------------------------------------------------------
// 128x128 block dequant (exactly one FP32 rounding per element).
// ---------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void k_fp8_block_dequant(const uint8_t* __restrict__ w, const float* __restrict__ s,
                                                           float* __restrict__ out, uint32_t rows, uint32_t cols) {
    const uint64_t n      = uint64_t(rows) * cols;
    const uint32_t sc     = (cols + kQ4Fp8Block - 1u) / kQ4Fp8Block;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint32_t r = static_cast<uint32_t>(i / cols);
        const uint32_t c = static_cast<uint32_t>(i % cols);
        out[i] = fp8_e4m3fn_to_f32(w[i]) * s[uint64_t(r / kQ4Fp8Block) * sc + c / kQ4Fp8Block];
    }
}

// ---------------------------------------------------------------------------------------------------------
// Device-side bucketing (ONE block, no global atomics, no host readback, graph-capturable):
//   pass 1: stride-256 loop, LDS atomicAdd assigns each pair a slot inside its expert (pair_pos);
//   scan  : thread e owns expert e; three parallel wave32 + 8-wave-total scans give offsets[], the
//           compacted active-expert list act_e[] (ascending) and the Class F tile list (BM-row slices);
//   pass 2: the same threads re-read the pair_pos they wrote (program order) and scatter
//           sorted[offsets[e] + pos] = pair id.
// The slot order inside an expert follows LDS-atomic arrival order and may differ run to run; every consumer
// computes each pair independently of its slot, so the outputs are invariant.
// ---------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void q4_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ uint32_t wave32_scan_incl(uint32_t v, uint32_t lane) {
#pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1) {
        const uint32_t n = __shfl_up(v, off, 32);
        if (lane >= off) v += n;
    }
    return v;
}

// Block-wide (256 threads) bucketing body; `ids` may point at global memory or LDS (generic pointer).
__device__ __forceinline__ void moe_bucket_body(const int32_t* ids, uint32_t* __restrict__ cnt,
                                                uint32_t* __restrict__ offs, int32_t* __restrict__ act,
                                                uint32_t* __restrict__ scal, uint2* __restrict__ tiles,
                                                uint32_t* __restrict__ pair_pos, uint32_t* __restrict__ sorted,
                                                uint32_t pairs, uint32_t num_experts) {
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_off[256];
    __shared__ uint32_t s_wt[3][8];
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wv   = tid >> 5;

    s_cnt[tid] = 0u;
    q4_lds_barrier();
    for (uint32_t p = tid; p < pairs; p += 256u) {
        const uint32_t e = static_cast<uint32_t>(ids[p]);  // negative ids wrap to >= num_experts
        pair_pos[p] = (e < num_experts) ? atomicAdd(&s_cnt[e], 1u) : 0xFFFFFFFFu;
    }
    q4_lds_barrier();

    const uint32_t c  = s_cnt[tid];
    const uint32_t f  = (c != 0u) ? 1u : 0u;
    const uint32_t tc = (c + kQ4MoeTileM - 1u) / kQ4MoeTileM;
    const uint32_t ic = wave32_scan_incl(c, lane);
    const uint32_t if_ = wave32_scan_incl(f, lane);
    const uint32_t it = wave32_scan_incl(tc, lane);
    if (lane == 31u) {
        s_wt[0][wv] = ic;
        s_wt[1][wv] = if_;
        s_wt[2][wv] = it;
    }
    q4_lds_barrier();
    uint32_t bc = 0u, bf = 0u, bt = 0u;
#pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        if (w < wv) {
            bc += s_wt[0][w];
            bf += s_wt[1][w];
            bt += s_wt[2][w];
        }
    }
    const uint32_t ex_c = bc + ic - c;
    const uint32_t ex_f = bf + if_ - f;
    const uint32_t ex_t = bt + it - tc;
    s_off[tid] = ex_c;
    cnt[tid]   = c;
    offs[tid]  = ex_c;
    if (f != 0u) act[ex_f] = static_cast<int32_t>(tid);
    for (uint32_t j = 0u; j < tc; ++j) tiles[ex_t + j] = make_uint2(tid, j * kQ4MoeTileM);
    if (tid == 255u) {
        offs[256] = bc + ic;
        scal[0]   = bf + if_;
        scal[1]   = bt + it;
    }
    q4_lds_barrier();

    for (uint32_t p = tid; p < pairs; p += 256u) {
        const uint32_t pos = pair_pos[p];  // written above by this same thread
        if (pos != 0xFFFFFFFFu) sorted[s_off[static_cast<uint32_t>(ids[p])] + pos] = p;
    }
}

__global__ __launch_bounds__(256) void k_moe_bucket(const int32_t* __restrict__ ids, uint32_t* __restrict__ cnt,
                                                    uint32_t* __restrict__ offs, int32_t* __restrict__ act,
                                                    uint32_t* __restrict__ scal, uint2* __restrict__ tiles,
                                                    uint32_t* __restrict__ pair_pos, uint32_t* __restrict__ sorted,
                                                    uint32_t pairs, uint32_t num_experts) {
    moe_bucket_body(ids, cnt, offs, act, scal, tiles, pair_pos, sorted, pairs, num_experts);
}

// Fused router + bucketing for T <= 16, K <= 8 (pairs <= 128): ONE block of 8 waves; wave w routes tokens w, w+8;
// ids are mirrored to LDS and bucketed in the same launch (same ids / wts / cnt / offs / act / tiles / sorted
// contract as k_router_topk + k_moe_bucket).
__global__ __launch_bounds__(256) void k_router_topk_bucket(const float* __restrict__ logits,
                                                            int32_t* __restrict__ ids, float* __restrict__ wts,
                                                            uint32_t* __restrict__ cnt, uint32_t* __restrict__ offs,
                                                            int32_t* __restrict__ act, uint32_t* __restrict__ scal,
                                                            uint2* __restrict__ tiles, uint32_t* __restrict__ pair_pos,
                                                            uint32_t* __restrict__ sorted, uint32_t num_tokens,
                                                            uint32_t num_experts, uint32_t topk, uint32_t renorm) {
    __shared__ int32_t s_ids[128];
    const uint32_t wave = threadIdx.x >> 5;
    for (uint32_t t = wave; t < num_tokens; t += kWaves) {
        router_topk_token(logits + uint64_t(t) * num_experts, threadIdx.x & 31u, t, ids, wts, s_ids, num_experts, topk,
                          renorm);
    }
    q4_lds_barrier();
    moe_bucket_body(s_ids, cnt, offs, act, scal, tiles, pair_pos, sorted, num_tokens * topk, num_experts);
}

// ---------------------------------------------------------------------------------------------------------
// Class X routed gate/up: grid (ceil(I / 8), E_cap); block y -> active expert act[y] (early exit past n_act);
// wave -> intermediate row i. Lane l owns the 16 B FP8 chunks ci = 32 j + l (j < NJ, ci < H / 16) of the gate and
// up rows (one global_load_b128 per chunk, 512 B per wave instruction) plus the per-chunk block scale
// scale[ci / 8] (lane-varying index => VGPR, no LDS staging, no barrier); the weights stay in registers while the
// wave walks every pair of the expert. Per pair: fixed 16-element fmaf chain per chunk, fmaf(partial, scale, acc)
// in ascending j, one butterfly. The op sequence depends only on (row, H), never on the batch => rows_exact.
// mid[pair, i] = bf16(silu(g) * u).
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kXMaxH = 2048u;  // Class X: H <= 2048 (NJ <= 4 gate/up chunks per lane)
constexpr uint32_t kXMaxI = 512u;   // Class X: I <= 512  (NJ <= 2 down chunks per lane)

template <bool kTopk8, uint32_t NJ, bool kFull>
__global__ __launch_bounds__(kThreads) void k_moe_gate_up_x(const uint16_t* __restrict__ x,
                                                            const uint32_t* __restrict__ ws_u32,
                                                            uint32_t off_meta, uint32_t off_sorted,
                                                            const uint8_t* __restrict__ gw,
                                                            const float* __restrict__ gs,
                                                            const uint8_t* __restrict__ uw,
                                                            const float* __restrict__ us,
                                                            uint16_t* __restrict__ mid,
                                                            uint32_t hidden, uint32_t inter, uint32_t topk) {
    // Workspace slices are 4B-aligned sub-ranges of one base: meta words (cnt/offs/act/scal at fixed
    // compile-time word offsets) and the sorted array. Offsets are in uint32 words from ws_u32.
    const uint32_t* cnt    = ws_u32 + off_meta + kQ4MoeMetaCnt;
    const uint32_t* offs   = ws_u32 + off_meta + kQ4MoeMetaOffs;
    const int32_t*  act    = reinterpret_cast<const int32_t*>(ws_u32 + off_meta + kQ4MoeMetaAct);
    const uint32_t* scal   = ws_u32 + off_meta + kQ4MoeMetaScal;
    const uint32_t* sorted = ws_u32 + off_sorted;
    const uint32_t  y      = blockIdx.y;
    // n_act and act[y] are independent loads (act[] is always in bounds); issue both before the exit test.
    const uint32_t  n_act  = scal[0];
    const int32_t   e_raw  = act[(y < kQ4MoeMaxExperts) ? y : 0u];
    if (y >= n_act) return;  // block-uniform; this kernel has no barriers
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t i    = blockIdx.x * kWaves + (threadIdx.x >> 5);
    if (i >= inter) return;  // wave-uniform
    const uint64_t e    = static_cast<uint64_t>(static_cast<uint32_t>(e_raw));
    const uint32_t nch  = hidden / 16u;  // 16 B FP8 chunks per row
    const uint32_t kb_n = hidden / kQ4Fp8Block;
    const uint8_t* grow = gw + (e * inter + i) * hidden;
    const uint8_t* urow = uw + (e * inter + i) * hidden;
    const float*   gsr  = gs + (e * (inter / kQ4Fp8Block) + i / kQ4Fp8Block) * kb_n;
    const float*   usr  = us + (e * (inter / kQ4Fp8Block) + i / kQ4Fp8Block) * kb_n;

    // Stream K chunks in 4-token tiles with 1-step weight/scale prefetch: keeps VGPRs low (~2x occupancy)
    // while keeping the exact ascending j = 0..NJ-1 fmaf chain -> 0-bit-diff (rows_exact).
    const uint32_t c = cnt[e];
    const uint32_t o = offs[e];
    for (uint32_t m0 = 0u; m0 < c; m0 += 4u) {
        const uint32_t  mc = (c - m0) < 4u ? (c - m0) : 4u;
        uint32_t        pair[4];
        const uint16_t* xr[4];
#pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
            pair[m] = (m < mc) ? sorted[o + m0 + m] : 0u;
            xr[m]   = (m < mc) ? (x + uint64_t(kTopk8 ? (pair[m] >> 3) : (pair[m] / topk)) * hidden) : x;
        }
        float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        uint4 wg_cur = make_uint4(0u, 0u, 0u, 0u);
        uint4 wu_cur = make_uint4(0u, 0u, 0u, 0u);
        float sg_cur = 0.0f;
        float su_cur = 0.0f;
        if (kFull || lane < nch) {
            wg_cur = *reinterpret_cast<const uint4*>(grow + lane * 16u);
            wu_cur = *reinterpret_cast<const uint4*>(urow + lane * 16u);
            sg_cur = gsr[lane >> 3];
            su_cur = usr[lane >> 3];
        }
#pragma unroll
        for (uint32_t j = 0u; j < NJ; ++j) {
            uint4 wg_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint4 wu_nxt = make_uint4(0u, 0u, 0u, 0u);
            float sg_nxt = 0.0f;
            float su_nxt = 0.0f;
            if (j + 1u < NJ) {
                const uint32_t ci_n = (j + 1u) * 32u + lane;
                if (kFull || ci_n < nch) {
                    wg_nxt = *reinterpret_cast<const uint4*>(grow + ci_n * 16u);
                    wu_nxt = *reinterpret_cast<const uint4*>(urow + ci_n * 16u);
                    sg_nxt = gsr[ci_n >> 3];
                    su_nxt = usr[ci_n >> 3];
                }
            }
            const uint32_t ci = j * 32u + lane;
            if (kFull || ci < nch) {
                if (mc == 1u) {  // wave-uniform; one token: nothing to hoist, no extra live FP32 weights
                    const uint4 x0 = *reinterpret_cast<const uint4*>(xr[0] + ci * 16u);
                    const uint4 x1 = *reinterpret_cast<const uint4*>(xr[0] + ci * 16u + 8u);
                    ag[0] = fmaf(fp8x16_dot_bf16x16(wg_cur, x0, x1), sg_cur, ag[0]);
                    au[0] = fmaf(fp8x16_dot_bf16x16(wu_cur, x0, x1), su_cur, au[0]);
                } else {
                    // Decode the 16 gate + 16 up FP8 weights ONCE for all 2..4 tokens of this step.
                    float gf[16];
                    float uf[16];
                    fp8x4_decode_f32(wg_cur.x, gf);
                    fp8x4_decode_f32(wg_cur.y, gf + 4);
                    fp8x4_decode_f32(wg_cur.z, gf + 8);
                    fp8x4_decode_f32(wg_cur.w, gf + 12);
                    fp8x4_decode_f32(wu_cur.x, uf);
                    fp8x4_decode_f32(wu_cur.y, uf + 4);
                    fp8x4_decode_f32(wu_cur.z, uf + 8);
                    fp8x4_decode_f32(wu_cur.w, uf + 12);
#pragma unroll
                    for (uint32_t m = 0u; m < 4u; ++m) {
                        if (m < mc) {
                            const uint4 x0 = *reinterpret_cast<const uint4*>(xr[m] + ci * 16u);
                            const uint4 x1 = *reinterpret_cast<const uint4*>(xr[m] + ci * 16u + 8u);
                            ag[m] = fmaf(f32x16_dot_bf16x16(gf, x0, x1), sg_cur, ag[m]);
                            au[m] = fmaf(f32x16_dot_bf16x16(uf, x0, x1), su_cur, au[m]);
                        }
                    }
                }
            }
            wg_cur = wg_nxt;
            wu_cur = wu_nxt;
            sg_cur = sg_nxt;
            su_cur = su_nxt;
        }
#pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
            if (m < mc) {
                const float gtot = wave32_sum(ag[m]);
                const float utot = wave32_sum(au[m]);
                if (lane == 0u) mid[uint64_t(pair[m]) * inter + i] = f2bf_rne(silu_f32(gtot) * utot);
            }
        }
    }
}

// T == 1 specialization of Class X routed gate/up: streams K chunks j = 0..NJ-1 sequentially with 1-step
// weight/scale prefetch (cuts weight VGPRs from 10*NJ to ~20, lifting occupancy). Every pair in a 1-token
// chunk shares token 0's activation row `x`, and the per-lane fmaf(fp8x16_dot_bf16x16(...), scale, acc)
// ascending-j order + wave32_sum + f2bf_rne(silu(ag) * au) are bit-identical to `k_moe_gate_up_x`.
template <uint32_t NJ, bool kFull>
__global__ __launch_bounds__(kThreads) void k_moe_gate_up_x_t1(const uint16_t* __restrict__ x,
                                                               const uint32_t* __restrict__ ws_u32,
                                                               uint32_t off_meta, uint32_t off_sorted,
                                                               const uint8_t* __restrict__ gw,
                                                               const float* __restrict__ gs,
                                                               const uint8_t* __restrict__ uw,
                                                               const float* __restrict__ us,
                                                               uint16_t* __restrict__ mid,
                                                               uint32_t hidden, uint32_t inter) {
    const uint32_t* cnt    = ws_u32 + off_meta + kQ4MoeMetaCnt;
    const uint32_t* offs   = ws_u32 + off_meta + kQ4MoeMetaOffs;
    const int32_t*  act    = reinterpret_cast<const int32_t*>(ws_u32 + off_meta + kQ4MoeMetaAct);
    const uint32_t* scal   = ws_u32 + off_meta + kQ4MoeMetaScal;
    const uint32_t* sorted = ws_u32 + off_sorted;
    const uint32_t  y      = blockIdx.y;
    const uint32_t  n_act  = scal[0];
    const int32_t   e_raw  = act[(y < kQ4MoeMaxExperts) ? y : 0u];
    if (y >= n_act) return;  // block-uniform; no barriers
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t i    = blockIdx.x * kWaves + (threadIdx.x >> 5);
    if (i >= inter) return;  // wave-uniform
    const uint64_t e    = static_cast<uint64_t>(static_cast<uint32_t>(e_raw));
    const uint32_t nch  = hidden / 16u;
    const uint32_t kb_n = hidden / kQ4Fp8Block;
    const uint8_t* grow = gw + (e * inter + i) * hidden;
    const uint8_t* urow = uw + (e * inter + i) * hidden;
    const float*   gsr  = gs + (e * (inter / kQ4Fp8Block) + i / kQ4Fp8Block) * kb_n;
    const float*   usr  = us + (e * (inter / kQ4Fp8Block) + i / kQ4Fp8Block) * kb_n;

    // Issue chunk-0 weight/scale loads first, then scalar bucket metadata.
    uint4 wg_c = make_uint4(0u, 0u, 0u, 0u);
    uint4 wu_c = make_uint4(0u, 0u, 0u, 0u);
    float sg_c = 0.0f;
    float su_c = 0.0f;
    if (kFull || lane < nch) {
        wg_c = *reinterpret_cast<const uint4*>(grow + lane * 16u);
        wu_c = *reinterpret_cast<const uint4*>(urow + lane * 16u);
        sg_c = gsr[lane >> 3];
        su_c = usr[lane >> 3];
    }
    const uint32_t c = cnt[e];
    const uint32_t o = offs[e];
    if (c == 0u) return;

    float ag = 0.0f;
    float au = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < NJ; ++j) {
        const uint32_t ci = j * 32u + lane;
        uint4 x0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 x1 = make_uint4(0u, 0u, 0u, 0u);
        if (kFull || ci < nch) {
            x0 = *reinterpret_cast<const uint4*>(x + ci * 16u);
            x1 = *reinterpret_cast<const uint4*>(x + ci * 16u + 8u);
        }
        if constexpr (NJ > 1u) {
            uint4 wg_n = make_uint4(0u, 0u, 0u, 0u);
            uint4 wu_n = make_uint4(0u, 0u, 0u, 0u);
            float sg_n = 0.0f;
            float su_n = 0.0f;
            if (j + 1u < NJ) {
                const uint32_t cn = (j + 1u) * 32u + lane;
                if (kFull || cn < nch) {
                    wg_n = *reinterpret_cast<const uint4*>(grow + cn * 16u);
                    wu_n = *reinterpret_cast<const uint4*>(urow + cn * 16u);
                    sg_n = gsr[cn >> 3];
                    su_n = usr[cn >> 3];
                }
            }
            if (kFull || ci < nch) {
                ag = fmaf(fp8x16_dot_bf16x16(wg_c, x0, x1), sg_c, ag);
                au = fmaf(fp8x16_dot_bf16x16(wu_c, x0, x1), su_c, au);
            }
            if (j + 1u < NJ) {
                wg_c = wg_n;
                wu_c = wu_n;
                sg_c = sg_n;
                su_c = su_n;
            }
        } else {
            if (kFull || ci < nch) {
                ag = fmaf(fp8x16_dot_bf16x16(wg_c, x0, x1), sg_c, ag);
                au = fmaf(fp8x16_dot_bf16x16(wu_c, x0, x1), su_c, au);
            }
        }
    }
    ag = wave32_sum(ag);
    au = wave32_sum(au);
    if (lane == 0u) {
        const uint16_t out_val = f2bf_rne(silu_f32(ag) * au);
        for (uint32_t m = 0u; m < c; ++m) {
            const uint32_t pair = sorted[o + m];
            mid[uint64_t(pair) * inter + i] = out_val;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Class X routed down. ONE per-lane partial shared by the bucketed kernel and the fused small-T kernel below, so
// both produce the same bits for every (pair, n): lane l owns the 8-element FP8 chunks ci = 32 j + l (j < NJ,
// ci < I / 8) of the down row, chunk scale = scale[ci / 16]; fixed 8-element chain, fmaf(partial, scale, a) in
// ascending j from 0.0f, then wave32_sum by the caller.
// ---------------------------------------------------------------------------------------------------------
template <uint32_t NJ>
__device__ __forceinline__ float down_lane_partial(const uint2* w, const float* s, const uint4* m, uint32_t lane,
                                                   uint32_t nch) {
    float a = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < NJ; ++j) {
        if (j * 32u + lane < nch) a = fmaf(fp8x8_dot_bf16x8(w[j], m[j]), s[j], a);
    }
    return a;
}

// Bucketed Class X down: grid (ceil(H / 16), E_cap); wave -> the two adjacent output columns n0 = 2 w', n0 + 1
// (same 128-row scale block since n0 is even; 2 x 256 B FP8 rows per wave). The rows stay in registers across the
// expert's pairs; the mid chunk of each pair is loaded once for both columns. Writes the UNWEIGHTED dot part[pair, n].
template <uint32_t NJ>
__global__ __launch_bounds__(kThreads) void k_moe_down_x(const uint16_t* __restrict__ mid,
                                                         const uint32_t* __restrict__ cnt,
                                                         const uint32_t* __restrict__ offs,
                                                         const int32_t* __restrict__ act,
                                                         const uint32_t* __restrict__ scal,
                                                         const uint32_t* __restrict__ sorted,
                                                         const uint8_t* __restrict__ dw,
                                                         const float* __restrict__ ds,
                                                         float* __restrict__ part,
                                                         uint32_t hidden, uint32_t inter) {
    const uint32_t y     = blockIdx.y;
    const uint32_t n_act = scal[0];
    const int32_t  e_raw = act[(y < kQ4MoeMaxExperts) ? y : 0u];  // always in bounds; used only if y < n_act
    if (y >= n_act) return;  // block-uniform; no barriers in this kernel
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n0   = (blockIdx.x * kWaves + (threadIdx.x >> 5)) * 2u;
    if (n0 >= hidden) return;  // wave-uniform (hidden is even, so n0 + 1 < hidden too)
    const uint64_t e    = static_cast<uint64_t>(static_cast<uint32_t>(e_raw));
    const uint32_t nch  = inter / 8u;
    const uint32_t ib_n = inter / kQ4Fp8Block;
    const uint8_t* r0   = dw + (e * hidden + n0) * inter;
    const uint8_t* r1   = r0 + inter;
    const float*   sr   = ds + (e * (hidden / kQ4Fp8Block) + n0 / kQ4Fp8Block) * ib_n;

    uint2 w0[NJ];
    uint2 w1[NJ];
    float sd[NJ];
#pragma unroll
    for (uint32_t j = 0u; j < NJ; ++j) {
        const uint32_t ci = j * 32u + lane;
        w0[j] = make_uint2(0u, 0u);
        w1[j] = make_uint2(0u, 0u);
        sd[j] = 0.0f;
        if (ci < nch) {
            w0[j] = *reinterpret_cast<const uint2*>(r0 + ci * 8u);
            w1[j] = *reinterpret_cast<const uint2*>(r1 + ci * 8u);
            sd[j] = sr[ci >> 4];
        }
    }
    const uint32_t c = cnt[e];
    const uint32_t o = offs[e];
    for (uint32_t m = 0u; m < c; ++m) {
        const uint32_t  pair = sorted[o + m];
        const uint16_t* mr   = mid + uint64_t(pair) * inter;
        uint4 mv[NJ];
#pragma unroll
        for (uint32_t j = 0u; j < NJ; ++j) {
            const uint32_t ci = j * 32u + lane;
            mv[j] = make_uint4(0u, 0u, 0u, 0u);
            if (ci < nch) mv[j] = *reinterpret_cast<const uint4*>(mr + ci * 8u);
        }
        const float a0 = wave32_sum(down_lane_partial<NJ>(w0, sd, mv, lane, nch));
        const float a1 = wave32_sum(down_lane_partial<NJ>(w1, sd, mv, lane, nch));
        if (lane == 0u) *reinterpret_cast<float2*>(part + uint64_t(pair) * hidden + n0) = make_float2(a0, a1);
    }
}

// 4-column Class X down specialization for NJ == 1 (I <= 256) and (hidden & 3) == 0: wave owns 4 adjacent output
// columns n0..n0+3 (same 128-row scale block n0 / 128; 8 VGPRs total for w0..w3). Halves mid global loads and
// grid.x vs k_moe_down_x<1u> with identical down_lane_partial<1u> + wave32_sum -> 0-bit-diff.
__global__ __launch_bounds__(kThreads) void k_moe_down_x_4col(const uint16_t* __restrict__ mid,
                                                              const uint32_t* __restrict__ cnt,
                                                              const uint32_t* __restrict__ offs,
                                                              const int32_t* __restrict__ act,
                                                              const uint32_t* __restrict__ scal,
                                                              const uint32_t* __restrict__ sorted,
                                                              const uint8_t* __restrict__ dw,
                                                              const float* __restrict__ ds,
                                                              float* __restrict__ part,
                                                              uint32_t hidden, uint32_t inter) {
    const uint32_t y     = blockIdx.y;
    const uint32_t n_act = scal[0];
    const int32_t  e_raw = act[(y < kQ4MoeMaxExperts) ? y : 0u];
    if (y >= n_act) return;  // block-uniform; no barriers
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n0   = (blockIdx.x * kWaves + (threadIdx.x >> 5)) * 4u;
    if (n0 >= hidden) return;  // wave-uniform (hidden % 4 == 0 => n0..n0+3 all < hidden)
    const uint64_t e    = static_cast<uint64_t>(static_cast<uint32_t>(e_raw));
    const uint32_t nch  = inter / 8u;
    const uint32_t ib_n = inter / kQ4Fp8Block;
    const uint8_t* r0   = dw + (e * hidden + n0) * inter;
    const uint8_t* r1   = r0 + inter;
    const uint8_t* r2   = r0 + 2u * inter;
    const uint8_t* r3   = r0 + 3u * inter;
    const float*   sr   = ds + (e * (hidden / kQ4Fp8Block) + n0 / kQ4Fp8Block) * ib_n;

    uint2 w0 = make_uint2(0u, 0u);
    uint2 w1 = make_uint2(0u, 0u);
    uint2 w2 = make_uint2(0u, 0u);
    uint2 w3 = make_uint2(0u, 0u);
    float sd = 0.0f;
    if (lane < nch) {
        w0 = *reinterpret_cast<const uint2*>(r0 + lane * 8u);
        w1 = *reinterpret_cast<const uint2*>(r1 + lane * 8u);
        w2 = *reinterpret_cast<const uint2*>(r2 + lane * 8u);
        w3 = *reinterpret_cast<const uint2*>(r3 + lane * 8u);
        sd = sr[lane >> 4];
    }
    const uint32_t c = cnt[e];
    const uint32_t o = offs[e];
    for (uint32_t m = 0u; m < c; ++m) {
        const uint32_t  pair = sorted[o + m];
        const uint16_t* mr   = mid + uint64_t(pair) * inter;
        uint4           mv   = make_uint4(0u, 0u, 0u, 0u);
        if (lane < nch) mv = *reinterpret_cast<const uint4*>(mr + lane * 8u);
        const float a0 = wave32_sum(down_lane_partial<1u>(&w0, &sd, &mv, lane, nch));
        const float a1 = wave32_sum(down_lane_partial<1u>(&w1, &sd, &mv, lane, nch));
        const float a2 = wave32_sum(down_lane_partial<1u>(&w2, &sd, &mv, lane, nch));
        const float a3 = wave32_sum(down_lane_partial<1u>(&w3, &sd, &mv, lane, nch));
        if (lane == 0u) {
            float* dst = part + uint64_t(pair) * hidden + n0;
            *reinterpret_cast<float2*>(dst)      = make_float2(a0, a1);
            *reinterpret_cast<float2*>(dst + 2u) = make_float2(a2, a3);
        }
    }
}

// 8-column Class X down specialization for NJ == 1 (I <= 256), (hidden & 7) == 0, and 16B-aligned `part`:
// wave owns 8 adjacent output columns n0..n0+7 (same 128-row scale block n0 / 128; 16 VGPRs total for w[8]),
// with 1-step (pair, mv) prefetch and two 16B float4 stores per pair. Halves mid global loads and grid.x vs
// k_moe_down_x_4col with identical down_lane_partial<1u> + wave32_sum -> 0-bit-diff.
template <bool kFull>
__global__ __launch_bounds__(kThreads) void k_moe_down_x_8col(const uint16_t* __restrict__ mid,
                                                              const uint32_t* __restrict__ cnt,
                                                              const uint32_t* __restrict__ offs,
                                                              const int32_t* __restrict__ act,
                                                              const uint32_t* __restrict__ scal,
                                                              const uint32_t* __restrict__ sorted,
                                                              const uint8_t* __restrict__ dw,
                                                              const float* __restrict__ ds,
                                                              float* __restrict__ part,
                                                              uint32_t hidden, uint32_t inter) {
    const uint32_t y     = blockIdx.y;
    const uint32_t n_act = scal[0];
    const int32_t  e_raw = act[(y < kQ4MoeMaxExperts) ? y : 0u];
    if (y >= n_act) return;  // block-uniform; no barriers
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n0   = (blockIdx.x * kWaves + (threadIdx.x >> 5)) * 8u;
    if (n0 >= hidden) return;  // wave-uniform (hidden % 8 == 0 => n0..n0+7 all < hidden)
    const uint64_t e    = static_cast<uint64_t>(static_cast<uint32_t>(e_raw));
    const uint32_t nch  = inter / 8u;
    const uint32_t ib_n = inter / kQ4Fp8Block;
    const uint8_t* r0   = dw + (e * hidden + n0) * inter;
    const float*   sr   = ds + (e * (hidden / kQ4Fp8Block) + n0 / kQ4Fp8Block) * ib_n;

    uint2 w[8];
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) w[k] = make_uint2(0u, 0u);
    float sd = 0.0f;
    if (kFull || lane < nch) {
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            w[k] = *reinterpret_cast<const uint2*>(r0 + uint64_t(k) * inter + lane * 8u);
        }
        sd = sr[lane >> 4];
    }
    const uint32_t c = cnt[e];
    if (c == 0u) return;
    const uint32_t o        = offs[e];
    const uint32_t eff_nch  = kFull ? 32u : nch;
    const bool     lane_act = lane < eff_nch;  // == the `j * 32 + lane < nch` test of down_lane_partial<1u>
    // Tokens are processed in consecutive pairs (m, m + 1): each FP8 weight row is decoded ONCE and dotted against
    // both mid rows. Per (token, column) the arithmetic is exactly down_lane_partial<1u> + wave32_sum, so the bits
    // equal the one-token-at-a-time path (rows_exact). A trailing odd token takes the original single-token path.
    // Two-step (pair) software prefetch: slot 0 = token m, slot 1 = token m + 1.
    uint32_t pair0 = sorted[o];
    uint32_t pair1 = 0u;
    uint4    mv0   = make_uint4(0u, 0u, 0u, 0u);
    uint4    mv1   = make_uint4(0u, 0u, 0u, 0u);
    if (kFull || lane < nch) {
        mv0 = *reinterpret_cast<const uint4*>(mid + uint64_t(pair0) * inter + lane * 8u);
    }
    if (c > 1u) {
        pair1 = sorted[o + 1u];
        if (kFull || lane < nch) {
            mv1 = *reinterpret_cast<const uint4*>(mid + uint64_t(pair1) * inter + lane * 8u);
        }
    }
    uint32_t m = 0u;
    for (; m + 1u < c; m += 2u) {
        uint32_t pair0_n = 0u;
        uint32_t pair1_n = 0u;
        uint4    mv0_n   = make_uint4(0u, 0u, 0u, 0u);
        uint4    mv1_n   = make_uint4(0u, 0u, 0u, 0u);
        if (m + 2u < c) {
            pair0_n = sorted[o + m + 2u];
            if (kFull || lane < nch) {
                mv0_n = *reinterpret_cast<const uint4*>(mid + uint64_t(pair0_n) * inter + lane * 8u);
            }
        }
        if (m + 3u < c) {
            pair1_n = sorted[o + m + 3u];
            if (kFull || lane < nch) {
                mv1_n = *reinterpret_cast<const uint4*>(mid + uint64_t(pair1_n) * inter + lane * 8u);
            }
        }
        float a0[8];
        float a1[8];
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            float f[8];  // one column's weights at a time: 8 live FP32, not 64
            fp8x4_decode_f32(w[k].x, f);
            fp8x4_decode_f32(w[k].y, f + 4);
            float t0 = 0.0f;
            float t1 = 0.0f;
            if (lane_act) {
                t0 = fmaf(f32x8_dot_bf16x8(f, mv0), sd, t0);
                t1 = fmaf(f32x8_dot_bf16x8(f, mv1), sd, t1);
            }
            a0[k] = wave32_sum(t0);
            a1[k] = wave32_sum(t1);
        }
        if (lane == 0u) {
            float* dst0 = part + uint64_t(pair0) * hidden + n0;
            float* dst1 = part + uint64_t(pair1) * hidden + n0;
            *reinterpret_cast<float4*>(dst0)      = make_float4(a0[0], a0[1], a0[2], a0[3]);
            *reinterpret_cast<float4*>(dst0 + 4u) = make_float4(a0[4], a0[5], a0[6], a0[7]);
            *reinterpret_cast<float4*>(dst1)      = make_float4(a1[0], a1[1], a1[2], a1[3]);
            *reinterpret_cast<float4*>(dst1 + 4u) = make_float4(a1[4], a1[5], a1[6], a1[7]);
        }
        pair0 = pair0_n;
        pair1 = pair1_n;
        mv0   = mv0_n;
        mv1   = mv1_n;
    }
    if (m < c) {  // trailing odd token (slot 0 holds token m == c - 1)
        float a[8];
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            a[k] = wave32_sum(down_lane_partial<1u>(&w[k], &sd, &mv0, lane, eff_nch));
        }
        if (lane == 0u) {
            float* dst = part + uint64_t(pair0) * hidden + n0;
            *reinterpret_cast<float4*>(dst)      = make_float4(a[0], a[1], a[2], a[3]);
            *reinterpret_cast<float4*>(dst + 4u) = make_float4(a[4], a[5], a[6], a[7]);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Fused Class X down + top-8 combine for small batches (T <= kXFuseMaxTokens, topk == 8, I == 256): grid
// (ceil(H / 16), T'), block 256; block y -> token t (rows t >= T are stall-avoidance padding and exit), wave -> the
// two adjacent output columns n0, n0 + 1. All 8 (expert row pair, scale, mid chunk, weight) loads of the token are
// issued up front (topk compile-time 8: fully unrolled, register arrays only), then
//   dot_k = wave32_sum(down_lane_partial<1>(...))        -- the exact bits k_moe_down_x writes to part[pair, n]
//   out   = 0.0f; for k = 0..7 ascending: if id_k in [0, E): out = fmaf(w_k, dot_k, out)  -- k_moe_combine's order
// so the fused row is bit-identical to the bucketed down + combine path (rows_exact across the T threshold).
// Invalid ids load expert 0 / the pair's (unwritten, in-bounds) mid row and are discarded by the select.
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kXFuseMaxTokens = 8u;
constexpr uint32_t kXFuseInter     = 256u;  // one 8-element chunk per lane (NJ = 1, nch = 32)

__global__ __launch_bounds__(kThreads) void k_moe_down_combine_x8(const uint16_t* __restrict__ mid,
                                                                  const int32_t* __restrict__ ids,
                                                                  const float* __restrict__ wts,
                                                                  const uint8_t* __restrict__ dw,
                                                                  const float* __restrict__ ds,
                                                                  float* __restrict__ out, uint32_t tokens,
                                                                  uint32_t hidden, uint32_t num_experts) {
    const uint32_t t = blockIdx.y;
    if (t >= tokens) return;  // block-uniform padding row; no barriers in this kernel
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n0   = (blockIdx.x * kWaves + (threadIdx.x >> 5)) * 2u;
    if (n0 >= hidden) return;  // wave-uniform
    constexpr uint32_t kI   = kXFuseInter;
    constexpr uint32_t kIbN = kXFuseInter / kQ4Fp8Block;  // 2
    const uint32_t     hb   = n0 / kQ4Fp8Block;

    uint2 w0[8];
    uint2 w1[8];
    float sd[8];
    uint4 mv[8];
    float wk[8];
    bool  ok[8];
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t pair  = t * 8u + k;
        const int32_t  e_raw = ids[pair];
        ok[k] = !(e_raw < 0 || static_cast<uint32_t>(e_raw) >= num_experts);
        const uint64_t e   = static_cast<uint64_t>(ok[k] ? static_cast<uint32_t>(e_raw) : 0u);
        const uint8_t* r0  = dw + (e * hidden + n0) * kI;
        w0[k] = *reinterpret_cast<const uint2*>(r0 + lane * 8u);
        w1[k] = *reinterpret_cast<const uint2*>(r0 + kI + lane * 8u);
        sd[k] = ds[(e * (hidden / kQ4Fp8Block) + hb) * kIbN + (lane >> 4)];
        mv[k] = *reinterpret_cast<const uint4*>(mid + uint64_t(pair) * kI + lane * 8u);
        wk[k] = wts[pair];
    }
    float acc0 = 0.0f;
    float acc1 = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const float a0 = wave32_sum(down_lane_partial<1>(&w0[k], &sd[k], &mv[k], lane, kI / 8u));
        const float a1 = wave32_sum(down_lane_partial<1>(&w1[k], &sd[k], &mv[k], lane, kI / 8u));
        if (ok[k]) {
            acc0 = fmaf(wk[k], a0, acc0);
            acc1 = fmaf(wk[k], a1, acc1);
        }
    }
    if (lane == 0u) *reinterpret_cast<float2*>(out + uint64_t(t) * hidden + n0) = make_float2(acc0, acc1);
}

// 4-output-column variant of k_moe_down_combine_x8 (launcher fast path when H % (4 * kWaves) == 0): wave owns the
// adjacent columns n0..n0 + 3 (n0 % 4 == 0 => one 128-row scale block, ONE scale load per expert), so each of the 8
// experts' `mid` chunks is loaded once for 4 columns (2x fewer mid loads than the 2-col kernel) and the grid is
// halved (gx = H / (4 * kWaves)). ids / wts / sd / mv are issued up front (small); the 4 x 8 B down_w rows of the 8
// experts stream through a 2-stage software pipeline (experts k and k + 1 in flight while k - 1 / k compute).
// Per (token, column): dot_k = wave32_sum(down_lane_partial<1>(...)) and out = fmaf(w_k, dot_k, out) for k = 0..7
// ascending over ids in [0, E) -> bit-identical to k_moe_down_combine_x8 (and the bucketed down + combine path).
// VGPRs: weights 2 stages x 8 + mv 8 x 4 + sd 8 + 4 accumulators ~ 60; no scratch.
__global__ __launch_bounds__(kThreads) void k_moe_down_combine_x8_4col(const uint16_t* __restrict__ mid,
                                                                       const int32_t* __restrict__ ids,
                                                                       const float* __restrict__ wts,
                                                                       const uint8_t* __restrict__ dw,
                                                                       const float* __restrict__ ds,
                                                                       float* __restrict__ out, uint32_t tokens,
                                                                       uint32_t hidden, uint32_t num_experts) {
    const uint32_t t = blockIdx.y;
    if (t >= tokens) return;  // block-uniform padding row; no barriers in this kernel
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n0   = (blockIdx.x * kWaves + (threadIdx.x >> 5)) * 4u;
    if (n0 >= hidden) return;  // wave-uniform (hidden % 4 == 0 => n0..n0 + 3 all < hidden)
    constexpr uint32_t kI   = kXFuseInter;
    constexpr uint32_t kIbN = kXFuseInter / kQ4Fp8Block;  // 2
    const uint32_t     hb   = n0 / kQ4Fp8Block;

    const uint8_t* rp[8];  // row n0 of expert k (rows n0 + 1..3 follow at +kI each)
    float          sd[8];
    uint4          mv[8];
    float          wk[8];
    bool           ok[8];
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t pair  = t * 8u + k;
        const int32_t  e_raw = ids[pair];
        ok[k] = !(e_raw < 0 || static_cast<uint32_t>(e_raw) >= num_experts);
        const uint64_t e = static_cast<uint64_t>(ok[k] ? static_cast<uint32_t>(e_raw) : 0u);
        rp[k] = dw + (e * hidden + n0) * kI + lane * 8u;
        sd[k] = ds[(e * (hidden / kQ4Fp8Block) + hb) * kIbN + (lane >> 4)];
        mv[k] = *reinterpret_cast<const uint4*>(mid + uint64_t(pair) * kI + lane * 8u);
        wk[k] = wts[pair];
    }
    // Two weight stages (buffer k & 1); a stage is refilled with expert k + 2 right after expert k consumed it.
    uint2 wb[2][4];
#pragma unroll
    for (uint32_t k = 0u; k < 2u; ++k) {
#pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) wb[k][c] = *reinterpret_cast<const uint2*>(rp[k] + c * kI);
    }
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        float dot[4];
#pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            dot[c] = wave32_sum(down_lane_partial<1>(&wb[k & 1u][c], &sd[k], &mv[k], lane, kI / 8u));
        }
        if (k + 2u < 8u) {
#pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                wb[k & 1u][c] = *reinterpret_cast<const uint2*>(rp[(k + 2u) & 7u] + c * kI);
            }
        }
        if (ok[k]) {
#pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) acc[c] = fmaf(wk[k], dot[c], acc[c]);
        }
    }
    if (lane == 0u) {
        float* dst = out + uint64_t(t) * hidden + n0;
        *reinterpret_cast<float2*>(dst)      = make_float2(acc[0], acc[1]);
        *reinterpret_cast<float2*>(dst + 2u) = make_float2(acc[2], acc[3]);
    }
}

// ---------------------------------------------------------------------------------------------------------
// Combine (both classes): grid (ceil(H / 256), rows); thread -> n. out[t, n] = sum_k w_k * part[t * topk + k, n],
// k ascending from 0.0f with fmaf (the Phase 2 order); ids outside [0, E) are skipped. Every load is unconditional
// (part / wts rows of skipped pairs are in bounds and discarded by the select), so the topk loads are issued back to
// back instead of one dependent ids -> part round trip per k. Same arithmetic, same bits.
// ---------------------------------------------------------------------------------------------------------
template <bool kTopk8>
__global__ __launch_bounds__(256) void k_moe_combine(const float* __restrict__ part, const int32_t* __restrict__ ids,
                                                     const float* __restrict__ wts, float* __restrict__ out,
                                                     uint32_t tokens, uint32_t hidden, uint32_t num_experts,
                                                     uint32_t topk) {
    const uint32_t t = blockIdx.y;
    const uint32_t n = blockIdx.x * 256u + threadIdx.x;
    if (t >= tokens || n >= hidden) return;
    const uint32_t kk  = kTopk8 ? 8u : topk;
    float          acc = 0.0f;
#pragma unroll 8
    for (uint32_t k = 0u; k < kk; ++k) {
        const uint32_t pair  = t * kk + k;
        const int32_t  e_raw = ids[pair];
        const float    w     = wts[pair];
        const float    p     = part[uint64_t(pair) * hidden + n];
        const bool     skip  = e_raw < 0 || static_cast<uint32_t>(e_raw) >= num_experts;
        acc = skip ? acc : fmaf(w, p, acc);
    }
    out[uint64_t(t) * hidden + n] = acc;
}

// Vectorized combine (topk == 8, H % 4 == 0, 16B-aligned part & out): 4 output floats per thread, identical fmaf order.
__global__ __launch_bounds__(256) void k_moe_combine_vec4(const float* __restrict__ part, const int32_t* __restrict__ ids,
                                                          const float* __restrict__ wts, float* __restrict__ out,
                                                          uint32_t tokens, uint32_t hidden, uint32_t num_experts) {
    const uint32_t t  = blockIdx.y;
    const uint32_t n0 = (blockIdx.x * 256u + threadIdx.x) * 4u;
    if (t >= tokens || n0 >= hidden) return;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll 8
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t pair  = t * 8u + k;
        const int32_t  e_raw = ids[pair];
        const float    w     = wts[pair];
        const float4   pv    = *reinterpret_cast<const float4*>(part + uint64_t(pair) * hidden + n0);
        const bool     skip  = e_raw < 0 || static_cast<uint32_t>(e_raw) >= num_experts;
        a0 = skip ? a0 : fmaf(w, pv.x, a0);
        a1 = skip ? a1 : fmaf(w, pv.y, a1);
        a2 = skip ? a2 : fmaf(w, pv.z, a2);
        a3 = skip ? a3 : fmaf(w, pv.w, a3);
    }
    *reinterpret_cast<float4*>(out + uint64_t(t) * hidden + n0) = make_float4(a0, a1, a2, a3);
}

// Class F BF16-`part` combine (topk == 8, H % 8 == 0, 16B-aligned part & out): 8 output floats per thread. `part` is
// BF16 [pairs, H] (written by k_moe_down_wmma<., true>); each pair row slice is one 16 B load, unpacked to FP32 (exact)
// and accumulated with the same k-ascending fmaf chain from 0.0f / invalid-id skip as k_moe_combine_vec4.
__global__ __launch_bounds__(256) void k_moe_combine_bf16_vec8(const uint16_t* __restrict__ part,
                                                               const int32_t* __restrict__ ids,
                                                               const float* __restrict__ wts, float* __restrict__ out,
                                                               uint32_t tokens, uint32_t hidden,
                                                               uint32_t num_experts) {
    const uint32_t t  = blockIdx.y;
    const uint32_t n0 = (blockIdx.x * 256u + threadIdx.x) * 8u;
    if (t >= tokens || n0 >= hidden) return;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
#pragma unroll 8
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t pair  = t * 8u + k;
        const int32_t  e_raw = ids[pair];
        const float    w     = wts[pair];
        const uint4    pv    = *reinterpret_cast<const uint4*>(part + uint64_t(pair) * hidden + n0);
        const bool     skip  = e_raw < 0 || static_cast<uint32_t>(e_raw) >= num_experts;
        a0 = skip ? a0 : fmaf(w, bf_lo(pv.x), a0);
        a1 = skip ? a1 : fmaf(w, bf_hi(pv.x), a1);
        a2 = skip ? a2 : fmaf(w, bf_lo(pv.y), a2);
        a3 = skip ? a3 : fmaf(w, bf_hi(pv.y), a3);
        a4 = skip ? a4 : fmaf(w, bf_lo(pv.z), a4);
        a5 = skip ? a5 : fmaf(w, bf_hi(pv.z), a5);
        a6 = skip ? a6 : fmaf(w, bf_lo(pv.w), a6);
        a7 = skip ? a7 : fmaf(w, bf_hi(pv.w), a7);
    }
    float* dst = out + uint64_t(t) * hidden + n0;
    *reinterpret_cast<float4*>(dst)      = make_float4(a0, a1, a2, a3);
    *reinterpret_cast<float4*>(dst + 4u) = make_float4(a4, a5, a6, a7);
}

// ---------------------------------------------------------------------------------------------------------
// Shared expert gate/up (+ shared_expert_gate scalar as row `inter`): grid (ceil((I + 1) / 8), T).
// ---------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float bf_row_dot(const uint16_t* __restrict__ w, const uint16_t* __restrict__ x,
                                            uint32_t len, uint32_t lane) {
    float a = 0.0f;
    for (uint32_t c = lane * 8u; c < len; c += 256u) {
        const uint4 wv = *reinterpret_cast<const uint4*>(w + c);
        const uint4 xv = *reinterpret_cast<const uint4*>(x + c);
        a += bf_dot8(wv, xv);
    }
    return wave32_sum(a);
}

__global__ __launch_bounds__(kThreads) void k_shared_gate_up(const uint16_t* __restrict__ x,
                                                             const uint16_t* __restrict__ gw,
                                                             const uint16_t* __restrict__ uw,
                                                             const uint16_t* __restrict__ ginp,
                                                             uint16_t* __restrict__ mid, float* __restrict__ sgate,
                                                             uint32_t hidden, uint32_t inter) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t i    = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const uint32_t t    = blockIdx.y;
    if (i > inter) return;
    const uint16_t* xr = x + uint64_t(t) * hidden;
    if (i == inter) {
        const float a = bf_row_dot(ginp, xr, hidden, lane);
        if (lane == 0u) sgate[t] = sigmoid_f32(a);
        return;
    }
    const float g = bf_row_dot(gw + uint64_t(i) * hidden, xr, hidden, lane);
    const float u = bf_row_dot(uw + uint64_t(i) * hidden, xr, hidden, lane);
    if (lane == 0u) mid[uint64_t(t) * inter + i] = f2bf_rne(silu_f32(g) * u);
}

// Shared down + combine: grid (ceil(H / 8), T); wave -> n. out = routed + sgate * (down . mid).
template <bool kOutBf16>
__global__ __launch_bounds__(kThreads) void k_shared_down_combine(const uint16_t* __restrict__ mid,
                                                                  const float* __restrict__ sgate,
                                                                  const uint16_t* __restrict__ dw,
                                                                  const float* routed, void* out,
                                                                  uint32_t hidden, uint32_t inter) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const uint32_t t    = blockIdx.y;
    if (n >= hidden) return;
    const float ys = bf_row_dot(dw + uint64_t(n) * inter, mid + uint64_t(t) * inter, inter, lane);
    if (lane != 0u) return;
    const uint64_t o = uint64_t(t) * hidden + n;
    const float    r = (routed != nullptr) ? routed[o] : 0.0f;
    const float    v = r + sgate[t] * ys;
    if constexpr (kOutBf16) static_cast<uint16_t*>(out)[o] = f2bf_rne(v);
    else                    static_cast<float*>(out)[o] = v;
}

// Fast weight-reuse + stall-free Class X shared expert (deterministic fixed per-(row, token) order -> rows_exact).
constexpr uint32_t kSharedXTokens = 16u;

template <bool kFullK>
__global__ __launch_bounds__(kThreads) void k_shared_gate_up_x(const uint16_t* __restrict__ x,
                                                               const uint16_t* __restrict__ gw,
                                                               const uint16_t* __restrict__ uw,
                                                               const uint16_t* __restrict__ ginp,
                                                               uint16_t* __restrict__ mid, float* __restrict__ sgate,
                                                               uint32_t tokens, uint32_t hidden, uint32_t inter) {
    __shared__ float s_part[kSharedXTokens * 2u * 2u * kWaves];  // 2 KB: [t][q in 0..1][g=0|u=1][wave]
    const uint32_t r0   = blockIdx.x * 2u;
    const uint32_t rows = inter + 1u;
    if (r0 >= rows) return;  // block-uniform, before any barrier
    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t wave   = tid >> 5;
    const uint32_t t0     = blockIdx.y * kSharedXTokens;
    const uint32_t nt     = (tokens - t0) < kSharedXTokens ? (tokens - t0) : kSharedXTokens;
    const uint32_t c      = tid * 8u;
    const bool     active = kFullK || (c < hidden);
    const bool     has_r1 = (r0 + 1u) < rows;
    const uint32_t r1     = has_r1 ? (r0 + 1u) : r0;

    uint4 wg0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wu0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wg1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wu1 = make_uint4(0u, 0u, 0u, 0u);
    if (active) {
        const uint16_t* g0p = (r0 < inter) ? (gw + uint64_t(r0) * hidden + c) : (ginp + c);
        wg0 = *reinterpret_cast<const uint4*>(g0p);
        if (r0 < inter) wu0 = *reinterpret_cast<const uint4*>(uw + uint64_t(r0) * hidden + c);
        if (has_r1) {
            const uint16_t* g1p = (r1 < inter) ? (gw + uint64_t(r1) * hidden + c) : (ginp + c);
            wg1 = *reinterpret_cast<const uint4*>(g1p);
            if (r1 < inter) wu1 = *reinterpret_cast<const uint4*>(uw + uint64_t(r1) * hidden + c);
        }
    }

    for (uint32_t t = 0u; t < nt; ++t) {
        const uint4 xv = active ? *reinterpret_cast<const uint4*>(x + uint64_t(t0 + t) * hidden + c)
                                : make_uint4(0u, 0u, 0u, 0u);
        const float g0 = wave32_sum(bf_dot8(wg0, xv));
        const float u0 = wave32_sum(bf_dot8(wu0, xv));
        const float g1 = wave32_sum(bf_dot8(wg1, xv));
        const float u1 = wave32_sum(bf_dot8(wu1, xv));
        if (lane == 0u) {
            s_part[((t * 2u + 0u) * 2u + 0u) * kWaves + wave] = g0;
            s_part[((t * 2u + 0u) * 2u + 1u) * kWaves + wave] = u0;
            s_part[((t * 2u + 1u) * 2u + 0u) * kWaves + wave] = g1;
            s_part[((t * 2u + 1u) * 2u + 1u) * kWaves + wave] = u1;
        }
    }
    q4_lds_barrier();
    if (tid < nt * 2u) {
        const uint32_t tt = tid >> 1;
        const uint32_t q  = tid & 1u;
        if (q == 0u || has_r1) {
            const uint32_t r   = r0 + q;
            const float*   spg = &s_part[((tt * 2u + q) * 2u + 0u) * kWaves];
            float          g   = spg[0];
#pragma unroll
            for (uint32_t w = 1u; w < kWaves; ++w) g += spg[w];
            if (r == inter) {
                sgate[t0 + tt] = sigmoid_f32(g);
            } else {
                const float* spu = &s_part[((tt * 2u + q) * 2u + 1u) * kWaves];
                float        u   = spu[0];
#pragma unroll
                for (uint32_t w = 1u; w < kWaves; ++w) u += spu[w];
                mid[uint64_t(t0 + tt) * inter + r] = f2bf_rne(silu_f32(g) * u);
            }
        }
    }
}

template <bool kOutBf16, uint32_t NJ>
__global__ __launch_bounds__(kThreads) void k_shared_down_combine_x(const uint16_t* __restrict__ mid,
                                                                    const float* __restrict__ sgate,
                                                                    const uint16_t* __restrict__ dw,
                                                                    const float* routed, void* out,
                                                                    uint32_t tokens, uint32_t hidden,
                                                                    uint32_t inter) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n0   = (blockIdx.x * kWaves + (threadIdx.x >> 5)) * 2u;
    if (n0 >= hidden) return;  // wave-uniform; no barriers
    const bool     has_n1 = (n0 + 1u) < hidden;
    const uint32_t nch    = inter / 8u;
    const uint64_t base0  = uint64_t(n0) * inter;

    uint4 w0[NJ];
    uint4 w1[NJ];
#pragma unroll
    for (uint32_t j = 0u; j < NJ; ++j) {
        const uint32_t ci = j * 32u + lane;
        w0[j] = make_uint4(0u, 0u, 0u, 0u);
        w1[j] = make_uint4(0u, 0u, 0u, 0u);
        if (ci < nch) {
            w0[j] = *reinterpret_cast<const uint4*>(dw + base0 + ci * 8u);
            if (has_n1) w1[j] = *reinterpret_cast<const uint4*>(dw + base0 + inter + ci * 8u);
        }
    }

    const uint32_t t0 = blockIdx.y * kSharedXTokens;
    const uint32_t nt = (tokens - t0) < kSharedXTokens ? (tokens - t0) : kSharedXTokens;
    for (uint32_t t = 0u; t < nt; ++t) {
        const uint16_t* mr = mid + uint64_t(t0 + t) * inter;
        float a0 = 0.0f;
        float a1 = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < NJ; ++j) {
            const uint32_t ci = j * 32u + lane;
            if (ci < nch) {
                const uint4 mv = *reinterpret_cast<const uint4*>(mr + ci * 8u);
                a0 += bf_dot8(w0[j], mv);
                a1 += bf_dot8(w1[j], mv);
            }
        }
        a0 = wave32_sum(a0);
        a1 = wave32_sum(a1);
        if (lane == 0u) {
            const uint64_t o   = uint64_t(t0 + t) * hidden + n0;
            const float    sgt = sgate[t0 + t];
            const float    r0  = (routed != nullptr) ? routed[o] : 0.0f;
            const float    v0  = r0 + sgt * a0;
            if constexpr (kOutBf16) static_cast<uint16_t*>(out)[o] = f2bf_rne(v0);
            else                    static_cast<float*>(out)[o] = v0;
            if (has_n1) {
                const float r1 = (routed != nullptr) ? routed[o + 1u] : 0.0f;
                const float v1 = r1 + sgt * a1;
                if constexpr (kOutBf16) static_cast<uint16_t*>(out)[o + 1u] = f2bf_rne(v1);
                else                    static_cast<float*>(out)[o + 1u] = v1;
            }
        }
    }
}

// Stall-free high-MLP T == 1 shared expert gate/up (+ shared_expert_gate scalar as row `inter`):
// 4 output rows/block -> 129 blocks = 1,032 waves for I=512 (clear of the 2048+-64 wave stall window); 8 uint4
// weight loads in flight per thread; minimal 256 B LDS; PRIV=0; 0-bit-diff vs k_shared_gate_up_x.
template <bool kFullK>
__global__ __launch_bounds__(kThreads) void k_shared_gate_up_x_t1(const uint16_t* __restrict__ x,
                                                                  const uint16_t* __restrict__ gw,
                                                                  const uint16_t* __restrict__ uw,
                                                                  const uint16_t* __restrict__ ginp,
                                                                  uint16_t* __restrict__ mid, float* __restrict__ sgate,
                                                                  uint32_t hidden, uint32_t inter) {
    __shared__ float s_part[4u * 2u * kWaves];  // 256 B: [q in 0..3][g=0|u=1][wave]
    const uint32_t   r0   = blockIdx.x * 4u;
    const uint32_t   rows = inter + 1u;
    if (r0 >= rows) return;  // block-uniform, before any barrier
    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t wave   = tid >> 5;
    const uint32_t c      = tid * 8u;
    const bool     active = kFullK || (c < hidden);
    const uint32_t r1     = r0 + 1u;
    const uint32_t r2     = r0 + 2u;
    const uint32_t r3     = r0 + 3u;
    const bool     has_r1 = r1 < rows;
    const bool     has_r2 = r2 < rows;
    const bool     has_r3 = r3 < rows;

    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    uint4       wg0 = z4, wu0 = z4, wg1 = z4, wu1 = z4, wg2 = z4, wu2 = z4, wg3 = z4, wu3 = z4;
    uint4       xv  = z4;
    if (active) {
        xv  = *reinterpret_cast<const uint4*>(x + c);
        wg0 = *reinterpret_cast<const uint4*>((r0 < inter ? gw + uint64_t(r0) * hidden : ginp) + c);
        if (r0 < inter) wu0 = *reinterpret_cast<const uint4*>(uw + uint64_t(r0) * hidden + c);
        if (has_r1) {
            wg1 = *reinterpret_cast<const uint4*>((r1 < inter ? gw + uint64_t(r1) * hidden : ginp) + c);
            if (r1 < inter) wu1 = *reinterpret_cast<const uint4*>(uw + uint64_t(r1) * hidden + c);
        }
        if (has_r2) {
            wg2 = *reinterpret_cast<const uint4*>((r2 < inter ? gw + uint64_t(r2) * hidden : ginp) + c);
            if (r2 < inter) wu2 = *reinterpret_cast<const uint4*>(uw + uint64_t(r2) * hidden + c);
        }
        if (has_r3) {
            wg3 = *reinterpret_cast<const uint4*>((r3 < inter ? gw + uint64_t(r3) * hidden : ginp) + c);
            if (r3 < inter) wu3 = *reinterpret_cast<const uint4*>(uw + uint64_t(r3) * hidden + c);
        }
    }

    const float g0 = wave32_sum(bf_dot8(wg0, xv));
    const float u0 = wave32_sum(bf_dot8(wu0, xv));
    const float g1 = wave32_sum(bf_dot8(wg1, xv));
    const float u1 = wave32_sum(bf_dot8(wu1, xv));
    const float g2 = wave32_sum(bf_dot8(wg2, xv));
    const float u2 = wave32_sum(bf_dot8(wu2, xv));
    const float g3 = wave32_sum(bf_dot8(wg3, xv));
    const float u3 = wave32_sum(bf_dot8(wu3, xv));
    if (lane == 0u) {
        s_part[(0u * 2u + 0u) * kWaves + wave] = g0;
        s_part[(0u * 2u + 1u) * kWaves + wave] = u0;
        s_part[(1u * 2u + 0u) * kWaves + wave] = g1;
        s_part[(1u * 2u + 1u) * kWaves + wave] = u1;
        s_part[(2u * 2u + 0u) * kWaves + wave] = g2;
        s_part[(2u * 2u + 1u) * kWaves + wave] = u2;
        s_part[(3u * 2u + 0u) * kWaves + wave] = g3;
        s_part[(3u * 2u + 1u) * kWaves + wave] = u3;
    }
    q4_lds_barrier();
    if (tid < 4u) {
        const uint32_t r = r0 + tid;
        if (r < rows) {
            const float* spg = &s_part[(tid * 2u + 0u) * kWaves];
            float        g   = spg[0];
#pragma unroll
            for (uint32_t w = 1u; w < kWaves; ++w) g += spg[w];
            if (r == inter) {
                sgate[0] = sigmoid_f32(g);
            } else {
                const float* spu = &s_part[(tid * 2u + 1u) * kWaves];
                float        u   = spu[0];
#pragma unroll
                for (uint32_t w = 1u; w < kWaves; ++w) u += spu[w];
                mid[r] = f2bf_rne(silu_f32(g) * u);
            }
        }
    }
}

// High-MLP T == 1 shared down + combine: 4 output rows/wave sharing loaded `mid` registers (2x weight MLP vs 2-col),
// PRIV=0, exact 0-bit-diff vs k_shared_down_combine_x.
template <bool kOutBf16, uint32_t NJ>
__global__ __launch_bounds__(kThreads) void k_shared_down_combine_x_t1(const uint16_t* __restrict__ mid,
                                                                       const float* __restrict__ sgate,
                                                                       const uint16_t* __restrict__ dw,
                                                                       const float* routed, void* out,
                                                                       uint32_t hidden, uint32_t inter) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n0   = (blockIdx.x * kWaves + (threadIdx.x >> 5)) * 4u;
    if (n0 >= hidden) return;  // wave-uniform; no barriers
    const bool     has_n1 = (n0 + 1u) < hidden;
    const bool     has_n2 = (n0 + 2u) < hidden;
    const bool     has_n3 = (n0 + 3u) < hidden;
    const uint32_t nch    = inter / 8u;
    const uint64_t base0  = uint64_t(n0) * inter;

    uint4 mv[NJ];
    uint4 w0[NJ];
    uint4 w1[NJ];
    uint4 w2[NJ];
    uint4 w3[NJ];
#pragma unroll
    for (uint32_t j = 0u; j < NJ; ++j) {
        const uint32_t ci = j * 32u + lane;
        const uint4    z4 = make_uint4(0u, 0u, 0u, 0u);
        mv[j] = z4;
        w0[j] = z4;
        w1[j] = z4;
        w2[j] = z4;
        w3[j] = z4;
        if (ci < nch) {
            mv[j] = *reinterpret_cast<const uint4*>(mid + ci * 8u);
            w0[j] = *reinterpret_cast<const uint4*>(dw + base0 + ci * 8u);
            if (has_n1) w1[j] = *reinterpret_cast<const uint4*>(dw + base0 + uint64_t(inter) + ci * 8u);
            if (has_n2) w2[j] = *reinterpret_cast<const uint4*>(dw + base0 + 2ull * inter + ci * 8u);
            if (has_n3) w3[j] = *reinterpret_cast<const uint4*>(dw + base0 + 3ull * inter + ci * 8u);
        }
    }

    float a0 = 0.0f;
    float a1 = 0.0f;
    float a2 = 0.0f;
    float a3 = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < NJ; ++j) {
        const uint32_t ci = j * 32u + lane;
        if (ci < nch) {
            a0 += bf_dot8(w0[j], mv[j]);
            if (has_n1) a1 += bf_dot8(w1[j], mv[j]);
            if (has_n2) a2 += bf_dot8(w2[j], mv[j]);
            if (has_n3) a3 += bf_dot8(w3[j], mv[j]);
        }
    }
    a0 = wave32_sum(a0);
    a1 = wave32_sum(a1);
    a2 = wave32_sum(a2);
    a3 = wave32_sum(a3);
    if (lane == 0u) {
        const float sgt = sgate[0];
        const float r0  = (routed != nullptr) ? routed[n0] : 0.0f;
        const float v0  = r0 + sgt * a0;
        if constexpr (kOutBf16) static_cast<uint16_t*>(out)[n0] = f2bf_rne(v0);
        else                    static_cast<float*>(out)[n0] = v0;
        if (has_n1) {
            const float r1 = (routed != nullptr) ? routed[n0 + 1u] : 0.0f;
            const float v1 = r1 + sgt * a1;
            if constexpr (kOutBf16) static_cast<uint16_t*>(out)[n0 + 1u] = f2bf_rne(v1);
            else                    static_cast<float*>(out)[n0 + 1u] = v1;
        }
        if (has_n2) {
            const float r2 = (routed != nullptr) ? routed[n0 + 2u] : 0.0f;
            const float v2 = r2 + sgt * a2;
            if constexpr (kOutBf16) static_cast<uint16_t*>(out)[n0 + 2u] = f2bf_rne(v2);
            else                    static_cast<float*>(out)[n0 + 2u] = v2;
        }
        if (has_n3) {
            const float r3 = (routed != nullptr) ? routed[n0 + 3u] : 0.0f;
            const float v3 = r3 + sgt * a3;
            if constexpr (kOutBf16) static_cast<uint16_t*>(out)[n0 + 3u] = f2bf_rne(v3);
            else                    static_cast<float*>(out)[n0 + 3u] = v3;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Class F shared expert (hipBLASLt GEMMs with F32 outputs run between these elementwise stages).
// No __restrict__ on the aliasing-capable pointers (out may alias routed).
// ---------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void k_shared_silu_mul(const float* g, const float* u, uint16_t* mid, uint64_t n) {
    const uint64_t i = uint64_t(blockIdx.x) * 256u + threadIdx.x;
    if (i >= n) return;
    mid[i] = f2bf_rne(silu_f32(g[i]) * u[i]);
}

__global__ __launch_bounds__(kThreads) void k_shared_sgate(const uint16_t* __restrict__ x,
                                                           const uint16_t* __restrict__ ginp,
                                                           float* __restrict__ sgate, uint32_t hidden,
                                                           uint32_t tokens) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t t    = blockIdx.x * kWaves + (threadIdx.x >> 5);
    if (t >= tokens) return;
    const float a = bf_row_dot(ginp, x + uint64_t(t) * hidden, hidden, lane);
    if (lane == 0u) sgate[t] = sigmoid_f32(a);
}

template <bool kOutBf16>
__global__ __launch_bounds__(256) void k_shared_scale_add(const float* routed, const float* shared,
                                                          const float* sgate, void* out, uint64_t n,
                                                          uint32_t hidden) {
    const uint64_t i = uint64_t(blockIdx.x) * 256u + threadIdx.x;
    if (i >= n) return;
    const float r = (routed != nullptr) ? routed[i] : 0.0f;
    const float v = r + sgate[i / hidden] * shared[i];
    if constexpr (kOutBf16) static_cast<uint16_t*>(out)[i] = f2bf_rne(v);
    else                    static_cast<float*>(out)[i] = v;
}

// ---------------------------------------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------------------------------------
Status hip_err(hipError_t err, const char* op) {
    if (err == hipSuccess) return Status::Ok();
    const char* name = hipGetErrorName(err);
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::BackendError,
                       std::string(op) + " failed: " + (name ? name : "unknown"));
}

Status bad(const char* what) {
    return Status::Err(ErrorCode::InvalidArgument, std::string("qwen4_moe_fp8: ") + what);
}

bool fits(const DeviceView& v, uint64_t bytes) { return v.dev_ptr != nullptr && v.size >= bytes; }

bool aligned16(const DeviceView& v) { return (reinterpret_cast<uintptr_t>(v.dev_ptr) & 15u) == 0u; }

uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

} // namespace

Status launch_moe_topk_softmax(HipStream& stream, const DeviceView& logits, const DeviceView& topk_ids,
                               const DeviceView& topk_w, uint32_t num_tokens, uint32_t num_experts,
                               uint32_t topk, bool norm_topk_prob) {
    if (num_tokens == 0u) return Status::Ok();
    if (num_experts == 0u || num_experts > kQ4MoeMaxExperts || (num_experts % 32u) != 0u) {
        return bad("num_experts must be a multiple of 32 in [32, 256]");
    }
    if (topk == 0u || topk > 32u || topk > num_experts) return bad("topk out of range");
    if (!fits(logits, uint64_t(num_tokens) * num_experts * 4u)) return bad("logits too small");
    if (!fits(topk_ids, uint64_t(num_tokens) * topk * 4u) || !fits(topk_w, uint64_t(num_tokens) * topk * 4u)) {
        return bad("topk outputs too small");
    }
    const auto st = static_cast<hipStream_t>(stream.native_handle());
    hipLaunchKernelGGL(k_router_topk, dim3(ceil_div(num_tokens, kWaves)), dim3(kThreads), 0, st,
                       static_cast<const float*>(logits.dev_ptr), static_cast<int32_t*>(topk_ids.dev_ptr),
                       static_cast<float*>(topk_w.dev_ptr), num_tokens, num_experts, topk,
                       norm_topk_prob ? 1u : 0u);
    return hip_err(hipGetLastError(), "launch_moe_topk_softmax");
}

Status launch_moe_topk_and_bucket(HipStream& stream, const DeviceView& logits, const DeviceView& topk_ids,
                                  const DeviceView& topk_w, const DeviceView& workspace, uint32_t num_tokens,
                                  uint32_t num_experts, uint32_t topk, bool norm_topk_prob) {
    if (num_tokens == 0u) return Status::Ok();
    if (num_tokens > kQ4MoeNSplitMaxTokens) return bad("topk_and_bucket: num_tokens must be <= 16");
    if (num_experts == 0u || num_experts > kQ4MoeMaxExperts || (num_experts % 32u) != 0u) {
        return bad("num_experts must be a multiple of 32 in [32, 256]");
    }
    if (topk == 0u || topk > 8u || topk > num_experts) return bad("topk_and_bucket: topk must be in [1, 8]");
    if (!fits(logits, uint64_t(num_tokens) * num_experts * 4u)) return bad("logits too small");
    if (!fits(topk_ids, uint64_t(num_tokens) * topk * 4u) || !fits(topk_w, uint64_t(num_tokens) * topk * 4u)) {
        return bad("topk outputs too small");
    }
    // meta / pair_pos / sorted / tiles offsets depend only on (num_tokens, topk): same carve as launch_moe_fp8_routed.
    const auto L = moe_routed_ws_layout(num_tokens, topk, 0u);
    if (!fits(workspace, L.mid) || !aligned16(workspace)) return bad("workspace too small / unaligned");
    const auto st   = static_cast<hipStream_t>(stream.native_handle());
    auto*      wsb  = static_cast<uint8_t*>(workspace.dev_ptr);
    auto*      meta = reinterpret_cast<uint32_t*>(wsb + L.meta);
    hipLaunchKernelGGL(k_router_topk_bucket, dim3(1), dim3(256), 0, st, static_cast<const float*>(logits.dev_ptr),
                       static_cast<int32_t*>(topk_ids.dev_ptr), static_cast<float*>(topk_w.dev_ptr),
                       meta + kQ4MoeMetaCnt, meta + kQ4MoeMetaOffs, reinterpret_cast<int32_t*>(meta + kQ4MoeMetaAct),
                       meta + kQ4MoeMetaScal, reinterpret_cast<uint2*>(wsb + L.tiles),
                       reinterpret_cast<uint32_t*>(wsb + L.pair_pos), reinterpret_cast<uint32_t*>(wsb + L.sorted),
                       num_tokens, num_experts, topk, norm_topk_prob ? 1u : 0u);
    return hip_err(hipGetLastError(), "launch_moe_topk_and_bucket");
}

Status launch_fp8_block_dequant_f32(HipStream& stream, const DeviceView& w_fp8, const DeviceView& scale_inv,
                                    const DeviceView& out_f32, uint32_t rows, uint32_t cols) {
    if (rows == 0u || cols == 0u) return Status::Ok();
    const uint64_t n = uint64_t(rows) * cols;
    if (!fits(w_fp8, n) || !fits(out_f32, n * 4u)) return bad("dequant w/out too small");
    if (!fits(scale_inv, uint64_t(ceil_div(rows, kQ4Fp8Block)) * ceil_div(cols, kQ4Fp8Block) * 4u)) {
        return bad("dequant scale_inv too small");
    }
    const uint64_t blocks = std::min<uint64_t>((n + 255u) / 256u, 8192u);
    const auto st = static_cast<hipStream_t>(stream.native_handle());
    hipLaunchKernelGGL(k_fp8_block_dequant, dim3(static_cast<uint32_t>(blocks)), dim3(256), 0, st,
                       static_cast<const uint8_t*>(w_fp8.dev_ptr), static_cast<const float*>(scale_inv.dev_ptr),
                       static_cast<float*>(out_f32.dev_ptr), rows, cols);
    return hip_err(hipGetLastError(), "launch_fp8_block_dequant_f32");
}

Status launch_moe_fp8_routed(HipStream& stream, const DeviceView& x, const DeviceView& topk_ids,
                             const DeviceView& topk_w, const MoeFp8Experts& ex, const DeviceView& out_f32,
                             const DeviceView& workspace, uint32_t num_tokens, uint32_t topk, bool rows_exact,
                             bool prebucketed) {
    if (num_tokens == 0u) return Status::Ok();
    if (prebucketed && (num_tokens > kQ4MoeNSplitMaxTokens || topk > 8u)) {
        return bad("prebucketed routing requires num_tokens <= 16 and topk <= 8");
    }
    const uint32_t H = ex.hidden;
    const uint32_t I = ex.inter;
    const uint32_t E = ex.num_experts;
    if (H == 0u || I == 0u || E == 0u || (H % kQ4Fp8Block) != 0u || (I % kQ4Fp8Block) != 0u) {
        return bad("hidden / inter must be non-zero multiples of 128");
    }
    if (E > kQ4MoeMaxExperts) return bad("num_experts must be <= 256");
    if (topk == 0u || topk > E) return bad("topk out of range");
    if (rows_exact && (H > kXMaxH || I > kXMaxI)) {
        return bad("rows_exact (Class X) supports hidden <= 2048 and inter <= 512");
    }
    const uint64_t pairs = uint64_t(num_tokens) * topk;
    const uint64_t wbytes = uint64_t(E) * I * H;
    const uint64_t sbytes = uint64_t(E) * (I / kQ4Fp8Block) * (H / kQ4Fp8Block) * 4u;
    if (!fits(ex.gate_w, wbytes) || !fits(ex.up_w, wbytes) || !fits(ex.down_w, wbytes)) return bad("expert weights too small");
    if (!fits(ex.gate_s, sbytes) || !fits(ex.up_s, sbytes) || !fits(ex.down_s, sbytes)) return bad("expert scales too small");
    if (!fits(x, uint64_t(num_tokens) * H * 2u) || !aligned16(x)) return bad("x too small / unaligned");
    if (!fits(topk_ids, pairs * 4u) || !fits(topk_w, pairs * 4u)) return bad("topk inputs too small");
    if (!fits(out_f32, uint64_t(num_tokens) * H * 4u)) return bad("out too small");
    if (!fits(workspace, moe_routed_workspace_bytes(num_tokens, topk, I, H)) || !aligned16(workspace)) {
        return bad("workspace too small / unaligned");
    }
    if (!aligned16(ex.gate_w) || !aligned16(ex.up_w) || !aligned16(ex.down_w)) return bad("expert weights unaligned");

    const auto     st  = static_cast<hipStream_t>(stream.native_handle());
    const auto     L   = moe_routed_ws_layout(num_tokens, topk, I, H);  // one chunk's layout, reused per chunk
    auto*          wsb = static_cast<uint8_t*>(workspace.dev_ptr);
    auto*          meta = reinterpret_cast<uint32_t*>(wsb + L.meta);
    uint32_t*      cnt  = meta + kQ4MoeMetaCnt;
    uint32_t*      offs = meta + kQ4MoeMetaOffs;
    auto*          act  = reinterpret_cast<int32_t*>(meta + kQ4MoeMetaAct);
    uint32_t*      scal = meta + kQ4MoeMetaScal;
    auto*          tiles    = reinterpret_cast<uint2*>(wsb + L.tiles);
    auto*          pair_pos = reinterpret_cast<uint32_t*>(wsb + L.pair_pos);
    auto*          sorted   = reinterpret_cast<uint32_t*>(wsb + L.sorted);
    auto*          mid      = reinterpret_cast<uint16_t*>(wsb + L.mid);
    auto*          part     = reinterpret_cast<float*>(wsb + L.part);
    const auto*    xb   = static_cast<const uint16_t*>(x.dev_ptr);
    const auto*    ids  = static_cast<const int32_t*>(topk_ids.dev_ptr);
    const auto*    wts  = static_cast<const float*>(topk_w.dev_ptr);
    auto*          out  = static_cast<float*>(out_f32.dev_ptr);

    for (uint32_t t0 = 0u; t0 < num_tokens; t0 += kQ4MoeChunkTokens) {
        const uint32_t tc = std::min<uint32_t>(kQ4MoeChunkTokens, num_tokens - t0);
        const uint32_t pc = tc * topk;
        const uint16_t* xc   = xb + uint64_t(t0) * H;
        const int32_t*  idc  = ids + uint64_t(t0) * topk;
        const float*    wc   = wts + uint64_t(t0) * topk;
        float*          outc = out + uint64_t(t0) * H;

        // Class F prefill (tc > 16, default BF16 WMMA, topk == 8, 16B-aligned part / out): the down WMMA stores `part`
        // as BF16 (half the bytes) and k_moe_combine_bf16_vec8 reads it. NEVER set for rows_exact (Class X keeps F32).
        const bool part_bf16 = !rows_exact && topk == 8u && (H & 7u) == 0u &&
                               ((reinterpret_cast<uintptr_t>(part) | reinterpret_cast<uintptr_t>(outc)) & 15u) == 0u &&
                               detail::moe_class_f_part_bf16_supported(tc);

        Status s = Status::Ok();
        if (!prebucketed) {
            hipLaunchKernelGGL(k_moe_bucket, dim3(1), dim3(256), 0, st, idc, cnt, offs, act, scal, tiles, pair_pos,
                               sorted, pc, E);
            s = hip_err(hipGetLastError(), "launch_moe_fp8_routed(bucket)");
            if (!s.ok()) return s;
        }

        // Small Class X batches fuse down + top-8 combine (bit-identical to the bucketed down + combine path).
        const bool fuse_down = rows_exact && tc <= kXFuseMaxTokens && topk == 8u && I == kXFuseInter;
        if (rows_exact) {
            const uint32_t cap = static_cast<uint32_t>(std::min<uint64_t>(E, pc));
            // Full-width blocks (kWaves waves). An N-split reloads the activation row 2-4x more per output column and
            // measured +0.55 ms/token at c = 1, so it is intentionally NOT used.
            const uint32_t gx1 = ceil_div(I, kWaves);
            const uint32_t gy1 = detail::moe_grid_avoid_stall(gx1, cap, kWaves);
            // L.* are 256B-aligned byte offsets from wsb, so /4 is exact.
            const auto*    ws_u32     = reinterpret_cast<const uint32_t*>(wsb);
            const uint32_t off_meta   = static_cast<uint32_t>(L.meta / 4u);
            const uint32_t off_sorted = static_cast<uint32_t>(L.sorted / 4u);
            const auto*    gwp = static_cast<const uint8_t*>(ex.gate_w.dev_ptr);
            const auto*    gsp = static_cast<const float*>(ex.gate_s.dev_ptr);
            const auto*    uwp = static_cast<const uint8_t*>(ex.up_w.dev_ptr);
            const auto*    usp = static_cast<const float*>(ex.up_s.dev_ptr);
            const uint32_t nj1 = ceil_div(H / 16u, 32u);  // 16 B gate/up chunks per lane (H <= 2048 => <= 4)
            const dim3     g1(gx1, gy1);
            const dim3     b1(kThreads);
#define Q4_MOE_GATE_UP(TK8, NJ, FULL)                                                                                 \
    hipLaunchKernelGGL((k_moe_gate_up_x<TK8, NJ, FULL>), g1, b1, 0, st, xc, ws_u32, off_meta, off_sorted, gwp, gsp,   \
                       uwp, usp, mid, H, I, topk)
#define Q4_MOE_GATE_UP_T1(NJ, FULL)                                                                                   \
    hipLaunchKernelGGL((k_moe_gate_up_x_t1<NJ, FULL>), g1, b1, 0, st, xc, ws_u32, off_meta, off_sorted, gwp, gsp, uwp, \
                       usp, mid, H, I)
            if (tc == 1u) {
                if (nj1 <= 1u) {
                    if (H == 512u)  Q4_MOE_GATE_UP_T1(1u, true);
                    else            Q4_MOE_GATE_UP_T1(1u, false);
                } else if (nj1 <= 2u) {
                    if (H == 1024u) Q4_MOE_GATE_UP_T1(2u, true);
                    else            Q4_MOE_GATE_UP_T1(2u, false);
                } else {
                    if (H == 2048u) Q4_MOE_GATE_UP_T1(4u, true);
                    else            Q4_MOE_GATE_UP_T1(4u, false);
                }
            } else if (topk == 8u) {
                if (nj1 <= 1u) {
                    if (H == 512u)  Q4_MOE_GATE_UP(true, 1u, true);
                    else            Q4_MOE_GATE_UP(true, 1u, false);
                } else if (nj1 <= 2u) {
                    if (H == 1024u) Q4_MOE_GATE_UP(true, 2u, true);
                    else            Q4_MOE_GATE_UP(true, 2u, false);
                } else {
                    if (H == 2048u) Q4_MOE_GATE_UP(true, 4u, true);
                    else            Q4_MOE_GATE_UP(true, 4u, false);
                }
            } else {
                if (nj1 <= 1u) {
                    if (H == 512u)  Q4_MOE_GATE_UP(false, 1u, true);
                    else            Q4_MOE_GATE_UP(false, 1u, false);
                } else if (nj1 <= 2u) {
                    if (H == 1024u) Q4_MOE_GATE_UP(false, 2u, true);
                    else            Q4_MOE_GATE_UP(false, 2u, false);
                } else {
                    if (H == 2048u) Q4_MOE_GATE_UP(false, 4u, true);
                    else            Q4_MOE_GATE_UP(false, 4u, false);
                }
            }
#undef Q4_MOE_GATE_UP_T1
#undef Q4_MOE_GATE_UP
            s = hip_err(hipGetLastError(), "launch_moe_fp8_routed(gate_up)");
            if (!s.ok()) return s;
            const auto* dwp = static_cast<const uint8_t*>(ex.down_w.dev_ptr);
            const auto* dsp = static_cast<const float*>(ex.down_s.dev_ptr);
            if (fuse_down) {
                // Four output columns per wave when H % (4 * kWaves) == 0 (halves mid loads and the grid), else two.
                // Padding rows (t >= tc) exit immediately; gy2 is swept away from the 2048-wave stall window.
                if ((H % (4u * kWaves)) == 0u) {
                    const uint32_t gx2 = H / (4u * kWaves);
                    const uint32_t gy2 = detail::moe_grid_avoid_stall(gx2, tc, kWaves);
                    hipLaunchKernelGGL(k_moe_down_combine_x8_4col, dim3(gx2, gy2), dim3(kThreads), 0, st,
                                       static_cast<const uint16_t*>(mid), idc, wc, dwp, dsp, outc, tc, H, E);
                } else {
                    const uint32_t gx2 = ceil_div(H, 2u * kWaves);
                    const uint32_t gy2 = detail::moe_grid_avoid_stall(gx2, tc, kWaves);
                    hipLaunchKernelGGL(k_moe_down_combine_x8, dim3(gx2, gy2), dim3(kThreads), 0, st,
                                       static_cast<const uint16_t*>(mid), idc, wc, dwp, dsp, outc, tc, H, E);
                }
                s = hip_err(hipGetLastError(), "launch_moe_fp8_routed(down_combine)");
                if (!s.ok()) return s;
            } else if (I <= 256u && (H & 7u) == 0u && (reinterpret_cast<uintptr_t>(part) & 15u) == 0u) {
                // Eight output columns per wave, kWaves waves per block.
                uint32_t gx2 = ceil_div(H, 8u * kWaves);
                if (((uint64_t(gx2) * kWaves) & 2047u) == 0u) ++gx2;
                const uint32_t gy2 = detail::moe_grid_avoid_stall(gx2, cap, kWaves);
                if (I == 256u) {
                    hipLaunchKernelGGL((k_moe_down_x_8col<true>), dim3(gx2, gy2), dim3(kThreads), 0, st,
                                       static_cast<const uint16_t*>(mid), cnt, offs, act, scal, sorted, dwp, dsp, part,
                                       H, I);
                } else {
                    hipLaunchKernelGGL((k_moe_down_x_8col<false>), dim3(gx2, gy2), dim3(kThreads), 0, st,
                                       static_cast<const uint16_t*>(mid), cnt, offs, act, scal, sorted, dwp, dsp, part,
                                       H, I);
                }
                s = hip_err(hipGetLastError(), "launch_moe_fp8_routed(down_8col)");
                if (!s.ok()) return s;
            } else if (I <= 256u && (H & 3u) == 0u) {
                // Four output columns per wave, kWaves waves per block.
                uint32_t gx2 = ceil_div(H, 4u * kWaves);
                if (((uint64_t(gx2) * kWaves) & 2047u) == 0u) ++gx2;
                const uint32_t gy2 = detail::moe_grid_avoid_stall(gx2, cap, kWaves);
                hipLaunchKernelGGL(k_moe_down_x_4col, dim3(gx2, gy2), dim3(kThreads), 0, st,
                                   static_cast<const uint16_t*>(mid), cnt, offs, act, scal, sorted, dwp, dsp, part,
                                   H, I);
                s = hip_err(hipGetLastError(), "launch_moe_fp8_routed(down)");
                if (!s.ok()) return s;
            } else {
                // Two output columns per wave, kWaves waves per block.
                uint32_t gx2 = ceil_div(H, 2u * kWaves);
                // Extra column blocks early-return (`n0 >= hidden`); breaks a 2048-multiple waves/row so rows can
                // escape the stall window.
                if (((uint64_t(gx2) * kWaves) & 2047u) == 0u) ++gx2;
                const uint32_t gy2 = detail::moe_grid_avoid_stall(gx2, cap, kWaves);
                if (I <= 256u) {
                    hipLaunchKernelGGL((k_moe_down_x<1u>), dim3(gx2, gy2), dim3(kThreads), 0, st,
                                       static_cast<const uint16_t*>(mid), cnt, offs, act, scal, sorted, dwp, dsp, part,
                                       H, I);
                } else {
                    hipLaunchKernelGGL((k_moe_down_x<2u>), dim3(gx2, gy2), dim3(kThreads), 0, st,
                                       static_cast<const uint16_t*>(mid), cnt, offs, act, scal, sorted, dwp, dsp, part,
                                       H, I);
                }
                s = hip_err(hipGetLastError(), "launch_moe_fp8_routed(down)");
                if (!s.ok()) return s;
            }
        } else {
            detail::MoeClassFArgs fa;
            fa.stream      = stream.native_handle();
            fa.x           = xc;
            fa.cnt         = cnt;
            fa.offs        = offs;
            fa.sorted      = sorted;
            fa.tiles       = tiles;
            fa.scal        = scal;
            fa.gate_w      = static_cast<const uint8_t*>(ex.gate_w.dev_ptr);
            fa.gate_s      = static_cast<const float*>(ex.gate_s.dev_ptr);
            fa.up_w        = static_cast<const uint8_t*>(ex.up_w.dev_ptr);
            fa.up_s        = static_cast<const float*>(ex.up_s.dev_ptr);
            fa.down_w      = static_cast<const uint8_t*>(ex.down_w.dev_ptr);
            fa.down_s      = static_cast<const float*>(ex.down_s.dev_ptr);
            fa.mid         = mid;
            fa.part        = part;
            fa.tokens      = tc;
            fa.topk        = topk;
            fa.hidden      = H;
            fa.inter       = I;
            fa.num_experts = E;
            fa.part_bf16   = part_bf16;
            s = detail::moe_class_f_run(fa);
            if (!s.ok()) return s;
        }

        if (fuse_down) continue;  // k_moe_down_combine_x8 already wrote outc
        if (part_bf16) {
            const uint32_t gx3 = ceil_div(H / 8u, 256u);
            const uint32_t gy3 = detail::moe_grid_avoid_stall(gx3, tc, kWaves);
            hipLaunchKernelGGL(k_moe_combine_bf16_vec8, dim3(gx3, gy3), dim3(256), 0, st,
                               static_cast<const uint16_t*>(static_cast<const void*>(part)), idc, wc, outc, tc, H, E);
        } else if (topk == 8u && (H & 3u) == 0u && ((reinterpret_cast<uintptr_t>(part) | reinterpret_cast<uintptr_t>(outc)) & 15u) == 0u) {
            const uint32_t gx3 = ceil_div(H / 4u, 256u);
            const uint32_t gy3 = detail::moe_grid_avoid_stall(gx3, tc, kWaves);
            hipLaunchKernelGGL(k_moe_combine_vec4, dim3(gx3, gy3), dim3(256), 0, st, static_cast<const float*>(part),
                               idc, wc, outc, tc, H, E);
        } else {
            const uint32_t gx3 = ceil_div(H, 256u);
            const uint32_t gy3 = detail::moe_grid_avoid_stall(gx3, tc, kWaves);
            if (topk == 8u) {
                hipLaunchKernelGGL((k_moe_combine<true>), dim3(gx3, gy3), dim3(256), 0, st, static_cast<const float*>(part),
                                   idc, wc, outc, tc, H, E, topk);
            } else {
                hipLaunchKernelGGL((k_moe_combine<false>), dim3(gx3, gy3), dim3(256), 0, st, static_cast<const float*>(part),
                                   idc, wc, outc, tc, H, E, topk);
            }
        }
        s = hip_err(hipGetLastError(), "launch_moe_fp8_routed(combine)");
        if (!s.ok()) return s;
    }
    return Status::Ok();
}

std::atomic<int> g_shared_t1_opt_override{-1};

inline bool shared_t1_opt_enabled() {
    const int ov = g_shared_t1_opt_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on = []() {
        const char* v = std::getenv("MAGNETO_Q4_SHARED_T1_OPT");
        return !(v != nullptr && v[0] == '0');
    }();
    return on;
}

inline bool shared_wmma_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("MAGNETO_Q4_SHARED_WMMA");
        return !(v != nullptr && v[0] == '0');
    }();
    return on;
}

void shared_set_t1_opt_override_for_test(int mode) {
    g_shared_t1_opt_override.store(mode, std::memory_order_relaxed);
}

Status launch_moe_shared_combine(HipStream& stream, const DeviceView& x, const MoeSharedExpert& sh,
                                 const DeviceView& routed_f32, const DeviceView& out, Q4DType out_dtype,
                                 const DeviceView& workspace, uint32_t num_tokens, bool rows_exact) {
    if (num_tokens == 0u) return Status::Ok();
    const uint32_t H = sh.hidden;
    const uint32_t I = sh.inter;
    if (H == 0u || I == 0u || (H % 8u) != 0u || (I % 8u) != 0u) return bad("shared hidden / inter must be multiples of 8");
    if (num_tokens > 65535u) return bad("num_tokens exceeds grid.y (65535)");
    if (!fits(x, uint64_t(num_tokens) * H * 2u) || !aligned16(x)) return bad("x too small / unaligned");
    if (!fits(sh.gate_w, uint64_t(I) * H * 2u) || !fits(sh.up_w, uint64_t(I) * H * 2u) ||
        !fits(sh.down_w, uint64_t(H) * I * 2u) || !fits(sh.gate_inp, uint64_t(H) * 2u)) {
        return bad("shared weights too small");
    }
    if (!aligned16(sh.gate_w) || !aligned16(sh.up_w) || !aligned16(sh.down_w) || !aligned16(sh.gate_inp)) {
        return bad("shared weights unaligned");
    }
    const bool has_routed = routed_f32.dev_ptr != nullptr;
    if (has_routed && !fits(routed_f32, uint64_t(num_tokens) * H * 4u)) return bad("routed too small");
    if (!fits(out, uint64_t(num_tokens) * H * q4_dtype_bytes(out_dtype))) return bad("out too small");
    if (!fits(workspace, moe_shared_ws_off_gate_f32(num_tokens, I)) || !aligned16(workspace)) {  // mid + sgate only
        return bad("workspace too small / unaligned");
    }
    auto* mid   = static_cast<uint16_t*>(workspace.dev_ptr);
    auto* sgate = reinterpret_cast<float*>(static_cast<uint8_t*>(workspace.dev_ptr) +
                                           q4_align256(uint64_t(num_tokens) * I * 2u));
    if (!rows_exact && shared_wmma_enabled() && num_tokens >= 9u && num_tokens <= 16u && H == 2048u &&
        (I % 64u) == 0u && I <= 512u && fits(workspace, moe_shared_ws_wmma_bytes(num_tokens, I))) {
        auto* const   base   = static_cast<uint8_t*>(workspace.dev_ptr);
        const uint64_t p_off = moe_shared_ws_off_gate_f32(num_tokens, I);
        const uint64_t p_sz  = q4_align256(4ull * num_tokens * I * 4u);
        detail::MoeSharedWmmaArgs sa{};
        sa.stream   = stream.native_handle();
        sa.x        = static_cast<const uint16_t*>(x.dev_ptr);
        sa.gate_w   = static_cast<const uint16_t*>(sh.gate_w.dev_ptr);
        sa.up_w     = static_cast<const uint16_t*>(sh.up_w.dev_ptr);
        sa.down_w   = static_cast<const uint16_t*>(sh.down_w.dev_ptr);
        sa.gate_inp = static_cast<const uint16_t*>(sh.gate_inp.dev_ptr);
        sa.routed   = has_routed ? static_cast<const float*>(routed_f32.dev_ptr) : nullptr;
        sa.out      = out.dev_ptr;
        sa.mid      = mid;
        sa.sgate    = sgate;
        sa.part_g   = reinterpret_cast<float*>(base + p_off);
        sa.part_u   = reinterpret_cast<float*>(base + p_off + p_sz);
        sa.tokens   = num_tokens;
        sa.hidden   = H;
        sa.inter    = I;
        sa.out_bf16 = (out_dtype == Q4DType::BF16);
        return detail::moe_shared_wmma_bm16_run(sa);
    }
    const auto st = static_cast<hipStream_t>(stream.native_handle());
    const bool t1_opt = (num_tokens == 1u && shared_t1_opt_enabled());
    if (H <= 2048u && num_tokens <= 65535u) {
        if (t1_opt) {
            const uint32_t gx1 = detail::moe_grid_avoid_stall(1u, ceil_div(I + 1u, 4u), kWaves);
            if (H == 2048u) {
                hipLaunchKernelGGL((k_shared_gate_up_x_t1<true>), dim3(gx1), dim3(kThreads), 0, st,
                                   static_cast<const uint16_t*>(x.dev_ptr),
                                   static_cast<const uint16_t*>(sh.gate_w.dev_ptr),
                                   static_cast<const uint16_t*>(sh.up_w.dev_ptr),
                                   static_cast<const uint16_t*>(sh.gate_inp.dev_ptr), mid, sgate, H, I);
            } else {
                hipLaunchKernelGGL((k_shared_gate_up_x_t1<false>), dim3(gx1), dim3(kThreads), 0, st,
                                   static_cast<const uint16_t*>(x.dev_ptr),
                                   static_cast<const uint16_t*>(sh.gate_w.dev_ptr),
                                   static_cast<const uint16_t*>(sh.up_w.dev_ptr),
                                   static_cast<const uint16_t*>(sh.gate_inp.dev_ptr), mid, sgate, H, I);
            }
        } else {
            const uint32_t tg  = ceil_div(num_tokens, kSharedXTokens);
            const uint32_t gx1 = detail::moe_grid_avoid_stall(tg, ceil_div(I + 1u, 2u), kWaves);
            if (H == 2048u) {
                hipLaunchKernelGGL((k_shared_gate_up_x<true>), dim3(gx1, tg), dim3(kThreads), 0, st,
                                   static_cast<const uint16_t*>(x.dev_ptr),
                                   static_cast<const uint16_t*>(sh.gate_w.dev_ptr),
                                   static_cast<const uint16_t*>(sh.up_w.dev_ptr),
                                   static_cast<const uint16_t*>(sh.gate_inp.dev_ptr), mid, sgate, num_tokens, H, I);
            } else {
                hipLaunchKernelGGL((k_shared_gate_up_x<false>), dim3(gx1, tg), dim3(kThreads), 0, st,
                                   static_cast<const uint16_t*>(x.dev_ptr),
                                   static_cast<const uint16_t*>(sh.gate_w.dev_ptr),
                                   static_cast<const uint16_t*>(sh.up_w.dev_ptr),
                                   static_cast<const uint16_t*>(sh.gate_inp.dev_ptr), mid, sgate, num_tokens, H, I);
            }
        }
    } else {
        hipLaunchKernelGGL(k_shared_gate_up, dim3(ceil_div(I + 1u, kWaves), num_tokens), dim3(kThreads), 0, st,
                           static_cast<const uint16_t*>(x.dev_ptr), static_cast<const uint16_t*>(sh.gate_w.dev_ptr),
                           static_cast<const uint16_t*>(sh.up_w.dev_ptr), static_cast<const uint16_t*>(sh.gate_inp.dev_ptr),
                           mid, sgate, H, I);
    }
    Status s = hip_err(hipGetLastError(), "launch_moe_shared_combine(gate_up)");
    if (!s.ok()) return s;
    const float* routed = has_routed ? static_cast<const float*>(routed_f32.dev_ptr) : nullptr;
    if (I <= 512u && num_tokens <= 65535u) {
        const uint32_t nj = ceil_div(I / 8u, 32u);
        if (t1_opt) {
            const uint32_t gx2 = detail::moe_grid_avoid_stall(1u, ceil_div(H, 4u * kWaves), kWaves);
#define Q4_SHARED_DOWN_X_T1(BF16, NJ)                                                                                 \
    hipLaunchKernelGGL((k_shared_down_combine_x_t1<BF16, NJ>), dim3(gx2), dim3(kThreads), 0, st,                      \
                       static_cast<const uint16_t*>(mid), static_cast<const float*>(sgate),                           \
                       static_cast<const uint16_t*>(sh.down_w.dev_ptr), routed, out.dev_ptr, H, I)
            if (out_dtype == Q4DType::BF16) {
                if (nj <= 1u) Q4_SHARED_DOWN_X_T1(true, 1u);
                else          Q4_SHARED_DOWN_X_T1(true, 2u);
            } else {
                if (nj <= 1u) Q4_SHARED_DOWN_X_T1(false, 1u);
                else          Q4_SHARED_DOWN_X_T1(false, 2u);
            }
#undef Q4_SHARED_DOWN_X_T1
        } else {
            const uint32_t tg  = ceil_div(num_tokens, kSharedXTokens);
            const uint32_t gx2 = detail::moe_grid_avoid_stall(tg, ceil_div(H, 2u * kWaves), kWaves);
#define Q4_SHARED_DOWN_X(BF16, NJ)                                                                                    \
    hipLaunchKernelGGL((k_shared_down_combine_x<BF16, NJ>), dim3(gx2, tg), dim3(kThreads), 0, st,                     \
                       static_cast<const uint16_t*>(mid), static_cast<const float*>(sgate),                           \
                       static_cast<const uint16_t*>(sh.down_w.dev_ptr), routed, out.dev_ptr, num_tokens, H, I)
            if (out_dtype == Q4DType::BF16) {
                if (nj <= 1u) Q4_SHARED_DOWN_X(true, 1u);
                else          Q4_SHARED_DOWN_X(true, 2u);
            } else {
                if (nj <= 1u) Q4_SHARED_DOWN_X(false, 1u);
                else          Q4_SHARED_DOWN_X(false, 2u);
            }
#undef Q4_SHARED_DOWN_X
        }
    } else if (out_dtype == Q4DType::BF16) {
        hipLaunchKernelGGL((k_shared_down_combine<true>), dim3(ceil_div(H, kWaves), num_tokens), dim3(kThreads), 0, st,
                           static_cast<const uint16_t*>(mid), static_cast<const float*>(sgate),
                           static_cast<const uint16_t*>(sh.down_w.dev_ptr), routed, out.dev_ptr, H, I);
    } else {
        hipLaunchKernelGGL((k_shared_down_combine<false>), dim3(ceil_div(H, kWaves), num_tokens), dim3(kThreads), 0, st,
                           static_cast<const uint16_t*>(mid), static_cast<const float*>(sgate),
                           static_cast<const uint16_t*>(sh.down_w.dev_ptr), routed, out.dev_ptr, H, I);
    }
    return hip_err(hipGetLastError(), "launch_moe_shared_combine(down)");
}

Status launch_moe_shared_act(HipStream& stream, const DeviceView& gate_f32, const DeviceView& up_f32,
                             const DeviceView& x, const DeviceView& gate_inp, const DeviceView& mid,
                             const DeviceView& sgate, uint32_t num_tokens, uint32_t hidden, uint32_t inter) {
    if (num_tokens == 0u) return Status::Ok();
    if (hidden == 0u || inter == 0u || (hidden % 8u) != 0u) return bad("shared_act: hidden % 8 / inter");
    const uint64_t n = uint64_t(num_tokens) * inter;
    if (!fits(gate_f32, n * 4u) || !fits(up_f32, n * 4u) || !fits(mid, n * 2u)) return bad("shared_act: buffers too small");
    if (!fits(x, uint64_t(num_tokens) * hidden * 2u) || !aligned16(x) || !fits(gate_inp, uint64_t(hidden) * 2u) ||
        !aligned16(gate_inp)) {
        return bad("shared_act: x / gate_inp too small / unaligned");
    }
    if (!fits(sgate, uint64_t(num_tokens) * 4u)) return bad("shared_act: sgate too small");
    const auto     st = static_cast<hipStream_t>(stream.native_handle());
    const uint32_t b1 = detail::moe_grid_avoid_stall(1u, static_cast<uint32_t>((n + 255u) / 256u), kWaves);
    hipLaunchKernelGGL(k_shared_silu_mul, dim3(b1), dim3(256), 0, st, static_cast<const float*>(gate_f32.dev_ptr),
                       static_cast<const float*>(up_f32.dev_ptr), static_cast<uint16_t*>(mid.dev_ptr), n);
    const uint32_t b2 = detail::moe_grid_avoid_stall(1u, ceil_div(num_tokens, kWaves), kWaves);
    hipLaunchKernelGGL(k_shared_sgate, dim3(b2), dim3(kThreads), 0, st, static_cast<const uint16_t*>(x.dev_ptr),
                       static_cast<const uint16_t*>(gate_inp.dev_ptr), static_cast<float*>(sgate.dev_ptr), hidden,
                       num_tokens);
    return hip_err(hipGetLastError(), "launch_moe_shared_act");
}

Status launch_moe_shared_scale_add(HipStream& stream, const DeviceView& routed_f32, const DeviceView& shared_f32,
                                   const DeviceView& sgate, const DeviceView& out, Q4DType out_dtype,
                                   uint32_t num_tokens, uint32_t hidden) {
    if (num_tokens == 0u) return Status::Ok();
    if (hidden == 0u) return bad("shared_scale_add: hidden");
    const uint64_t n = uint64_t(num_tokens) * hidden;
    const bool has_routed = routed_f32.dev_ptr != nullptr;
    if (has_routed && !fits(routed_f32, n * 4u)) return bad("shared_scale_add: routed too small");
    if (!fits(shared_f32, n * 4u) || !fits(sgate, uint64_t(num_tokens) * 4u) ||
        !fits(out, n * q4_dtype_bytes(out_dtype))) {
        return bad("shared_scale_add: buffers too small");
    }
    const auto     st = static_cast<hipStream_t>(stream.native_handle());
    const uint32_t b  = detail::moe_grid_avoid_stall(1u, static_cast<uint32_t>((n + 255u) / 256u), kWaves);
    const float*   routed = has_routed ? static_cast<const float*>(routed_f32.dev_ptr) : nullptr;
    if (out_dtype == Q4DType::BF16) {
        hipLaunchKernelGGL((k_shared_scale_add<true>), dim3(b), dim3(256), 0, st, routed,
                           static_cast<const float*>(shared_f32.dev_ptr), static_cast<const float*>(sgate.dev_ptr),
                           out.dev_ptr, n, hidden);
    } else {
        hipLaunchKernelGGL((k_shared_scale_add<false>), dim3(b), dim3(256), 0, st, routed,
                           static_cast<const float*>(shared_f32.dev_ptr), static_cast<const float*>(sgate.dev_ptr),
                           out.dev_ptr, n, hidden);
    }
    return hip_err(hipGetLastError(), "launch_moe_shared_scale_add");
}

void moe_routed_ws_offs_and_mid(uint32_t num_tokens, uint32_t topk, uint32_t inter, uint32_t hidden,
                                uint64_t* off_offs, uint64_t* off_sorted, uint64_t* off_mid) noexcept {
    const auto L = moe_routed_ws_layout(num_tokens, topk, inter, hidden);
    if (off_offs != nullptr) *off_offs = L.meta + uint64_t(kQ4MoeMetaOffs) * 4u;
    if (off_sorted != nullptr) *off_sorted = L.sorted;
    if (off_mid != nullptr) *off_mid = L.mid;
}

} // namespace magneto::qwen4
