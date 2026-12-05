// models/qwen4/kernels/qwen4_moe_fp8.hip — Qwen4 256-expert MoE (§3.7): FP32 router softmax + top-8,
// exact OCP E4M3FN + 128x128 block-scaled routed experts, BF16 shared expert + sigmoid gate.
//
// Class X (rows_exact, this TU, IEEE-strict): device-side bucketing of (token, k) pairs by expert, then one
// wave per output row with the expert's weight row cached in registers across all of its pairs; each lane owns
// a fixed 4-element slice of every 128-wide K block, the block partial is scaled by `weight_scale_inv[n/128,
// kb]` in FP32 and accumulated per lane in ascending kb, then one fixed butterfly reduction. Unweighted down
// partials go to `part[pair, n]` and `k_moe_combine` sums k ascending, so the result of token row t never
// depends on how many rows are in the launch. Zero global atomics, zero host readbacks.
// Class F (rows_exact == false): grouped BF16-WMMA (in-register FP8 weight dequant) prefill lives in `qwen4_moe_fp8_wmma.hip` (fast-math).

#include "qwen4_moe_internal.hpp"

#include "common.cuh"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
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

// 4 FP8 bytes (little-endian in `w`) . 4 BF16 activations (packed in `xv`), fixed FMA chain.
// On gfx1200/1201 the hardware v_cvt_pk_f32_fp8 does the OCP E4M3FN decode branch-free (no per-byte
// compare masks, which previously blew the SGPR budget in the unrolled kXMaxKb loop).
typedef float v2f32 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float fp8x4_dot_bf16x4(uint32_t w, uint2 xv) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    const v2f32 w01 = __builtin_amdgcn_cvt_pk_f32_fp8(w, false);
    const v2f32 w23 = __builtin_amdgcn_cvt_pk_f32_fp8(w, true);
    float p = w01[0] * bf_lo(xv.x);
    p = fmaf(w01[1], bf_hi(xv.x), p);
    p = fmaf(w23[0], bf_lo(xv.y), p);
    p = fmaf(w23[1], bf_hi(xv.y), p);
    return p;
#else
    float p = fp8_e4m3fn_to_f32(w & 0xFFu) * bf_lo(xv.x);
    p = fmaf(fp8_e4m3fn_to_f32((w >> 8) & 0xFFu), bf_hi(xv.x), p);
    p = fmaf(fp8_e4m3fn_to_f32((w >> 16) & 0xFFu), bf_lo(xv.y), p);
    p = fmaf(fp8_e4m3fn_to_f32(w >> 24), bf_hi(xv.y), p);
    return p;
#endif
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
// wave -> intermediate row i. The row's gate / up FP8 words and block scales stay in registers while the wave
// walks every pair of the expert. Per pair the FP32 op sequence is exactly the Phase 2 kernel's (fixed 4-element
// lane slice, fmaf(partial, scale, acc) in ascending kb, one butterfly), so it is independent of the batch.
// mid[pair, i] = bf16(silu(g) * u).
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kXMaxKb = 16u;  // H <= 2048
constexpr uint32_t kXMaxIb = 4u;   // I <= 512

template <bool kTopk8>
__global__ __launch_bounds__(kThreads) void k_moe_gate_up_x(const uint16_t* __restrict__ x,
                                                            const uint32_t* __restrict__ ws_u32,
                                                            uint32_t off_meta, uint32_t off_sorted,
                                                            const uint8_t* __restrict__ gw,
                                                            const float* __restrict__ gs,
                                                            const uint8_t* __restrict__ uw,
                                                            const float* __restrict__ us,
                                                            uint16_t* __restrict__ mid,
                                                            uint32_t hidden, uint32_t inter, uint32_t topk,
                                                            uint32_t wpb) {
    // Workspace slices are 4B-aligned sub-ranges of one base: meta words (cnt/offs/act/scal at fixed
    // compile-time word offsets) and the sorted array. Offsets are in uint32 words from ws_u32.
    const uint32_t* cnt    = ws_u32 + off_meta + kQ4MoeMetaCnt;
    const uint32_t* offs   = ws_u32 + off_meta + kQ4MoeMetaOffs;
    const int32_t*  act    = reinterpret_cast<const int32_t*>(ws_u32 + off_meta + kQ4MoeMetaAct);
    const uint32_t* scal   = ws_u32 + off_meta + kQ4MoeMetaScal;
    const uint32_t* sorted = ws_u32 + off_sorted;
    if (blockIdx.y >= scal[0]) return;
    // Block scales live in LDS (1 KB): ds_read_b32 lands in VGPRs, so LICM cannot hoist them into SGPRs.
    __shared__ float s_sc[kWaves][2][kXMaxKb];
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t wave   = threadIdx.x >> 5;
    const uint32_t i      = blockIdx.x * wpb + wave;  // wpb = waves per block (== kWaves)
    const bool     active = (i < inter);
    const uint64_t e      = static_cast<uint64_t>(act[blockIdx.y]);
    const uint32_t c      = cnt[e];
    if (c == 0u) return;  // block-uniform (e depends only on blockIdx.y): safe before the barrier
    const uint32_t o    = offs[e];
    const uint32_t kb_n = hidden / kQ4Fp8Block;
    const uint8_t* grow = gw;
    const uint8_t* urow = uw;
    if (active) {
        grow = gw + (e * inter + i) * hidden;
        urow = uw + (e * inter + i) * hidden;
        const float* gsr = gs + (e * (inter / kQ4Fp8Block) + i / kQ4Fp8Block) * kb_n;
        const float* usr = us + (e * (inter / kQ4Fp8Block) + i / kQ4Fp8Block) * kb_n;
        if (lane < kb_n) {
            s_sc[wave][0][lane] = gsr[lane];
            s_sc[wave][1][lane] = usr[lane];
        }
    }
    q4_lds_barrier();
    if (!active) return;

    uint32_t wg[kXMaxKb];
    uint32_t wu[kXMaxKb];
#pragma unroll
    for (uint32_t kb = 0u; kb < kXMaxKb; ++kb) {
        wg[kb] = 0u;
        wu[kb] = 0u;
        if (kb < kb_n) {
            const uint32_t off = kb * kQ4Fp8Block + lane * 4u;
            wg[kb] = *reinterpret_cast<const uint32_t*>(grow + off);
            wu[kb] = *reinterpret_cast<const uint32_t*>(urow + off);
        }
    }
    for (uint32_t m = 0u; m < c; ++m) {
        const uint32_t  pair = sorted[o + m];
        const uint16_t* xr   = x + uint64_t(kTopk8 ? (pair >> 3) : (pair / topk)) * hidden;
        float ag = 0.0f;
        float au = 0.0f;
#pragma unroll
        for (uint32_t kb = 0u; kb < kXMaxKb; ++kb) {
            if (kb < kb_n) {
                const uint2 xv = *reinterpret_cast<const uint2*>(xr + kb * kQ4Fp8Block + lane * 4u);
                ag = fmaf(fp8x4_dot_bf16x4(wg[kb], xv), s_sc[wave][0][kb], ag);
                au = fmaf(fp8x4_dot_bf16x4(wu[kb], xv), s_sc[wave][1][kb], au);
            }
        }
        ag = wave32_sum(ag);
        au = wave32_sum(au);
        if (lane == 0u) mid[uint64_t(pair) * inter + i] = f2bf_rne(silu_f32(ag) * au);
    }
}

// ---------------------------------------------------------------------------------------------------------
// Class X routed down: grid (ceil(H / 8), E_cap); wave -> output column n; the down row (<= 4 words + scales)
// stays in registers across the expert's pairs. Writes the UNWEIGHTED dot part[pair, n].
// ---------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(kThreads) void k_moe_down_x(const uint16_t* __restrict__ mid,
                                                         const uint32_t* __restrict__ cnt,
                                                         const uint32_t* __restrict__ offs,
                                                         const int32_t* __restrict__ act,
                                                         const uint32_t* __restrict__ scal,
                                                         const uint32_t* __restrict__ sorted,
                                                         const uint8_t* __restrict__ dw,
                                                         const float* __restrict__ ds,
                                                         float* __restrict__ part,
                                                         uint32_t hidden, uint32_t inter, uint32_t wpb) {
    if (blockIdx.y >= scal[0]) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * wpb + (threadIdx.x >> 5);
    if (n >= hidden) return;
    const uint64_t e    = static_cast<uint64_t>(act[blockIdx.y]);
    const uint32_t c    = cnt[e];
    const uint32_t o    = offs[e];
    const uint32_t ib_n = inter / kQ4Fp8Block;
    const uint8_t* row  = dw + (e * hidden + n) * inter;
    const float*   sr   = ds + (e * (hidden / kQ4Fp8Block) + n / kQ4Fp8Block) * ib_n;

    uint32_t wd[kXMaxIb];
    float    sd[kXMaxIb];
#pragma unroll
    for (uint32_t ib = 0u; ib < kXMaxIb; ++ib) {
        wd[ib] = 0u;
        sd[ib] = 0.0f;
        if (ib < ib_n) {
            wd[ib] = *reinterpret_cast<const uint32_t*>(row + ib * kQ4Fp8Block + lane * 4u);
            sd[ib] = sr[ib];
        }
    }
    for (uint32_t m = 0u; m < c; ++m) {
        const uint32_t  pair = sorted[o + m];
        const uint16_t* mr   = mid + uint64_t(pair) * inter;
        float a = 0.0f;
#pragma unroll
        for (uint32_t ib = 0u; ib < kXMaxIb; ++ib) {
            if (ib < ib_n) {
                const uint2 mv = *reinterpret_cast<const uint2*>(mr + ib * kQ4Fp8Block + lane * 4u);
                a = fmaf(fp8x4_dot_bf16x4(wd[ib], mv), sd[ib], a);
            }
        }
        a = wave32_sum(a);
        if (lane == 0u) part[uint64_t(pair) * hidden + n] = a;
    }
}

// ---------------------------------------------------------------------------------------------------------
// Combine (both classes): grid (ceil(H / 256), rows); thread -> n. out[t, n] = sum_k w_k * part[t * topk + k, n],
// k ascending from 0.0f with fmaf (the Phase 2 order); ids outside [0, E) are skipped.
// ---------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void k_moe_combine(const float* __restrict__ part, const int32_t* __restrict__ ids,
                                                     const float* __restrict__ wts, float* __restrict__ out,
                                                     uint32_t tokens, uint32_t hidden, uint32_t num_experts,
                                                     uint32_t topk) {
    const uint32_t t = blockIdx.y;
    const uint32_t n = blockIdx.x * 256u + threadIdx.x;
    if (t >= tokens || n >= hidden) return;
    float acc = 0.0f;
    for (uint32_t k = 0u; k < topk; ++k) {
        const uint32_t pair  = t * topk + k;
        const int32_t  e_raw = ids[pair];
        if (e_raw < 0 || static_cast<uint32_t>(e_raw) >= num_experts) continue;
        acc = fmaf(wts[pair], part[uint64_t(pair) * hidden + n], acc);
    }
    out[uint64_t(t) * hidden + n] = acc;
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
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::HipError,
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
    if (rows_exact && (H > kXMaxKb * kQ4Fp8Block || I > kXMaxIb * kQ4Fp8Block)) {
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

        Status s = Status::Ok();
        if (!prebucketed) {
            hipLaunchKernelGGL(k_moe_bucket, dim3(1), dim3(256), 0, st, idc, cnt, offs, act, scal, tiles, pair_pos,
                               sorted, pc, E);
            s = hip_err(hipGetLastError(), "launch_moe_fp8_routed(bucket)");
            if (!s.ok()) return s;
        }

        if (rows_exact) {
            const uint32_t cap = static_cast<uint32_t>(std::min<uint64_t>(E, pc));
            // Full-width blocks (wpb == kWaves). An N-split (wpb = 2 / 4) reloads the activation row 2-4x more per
            // output column and measured +0.55 ms/token at c = 1, so it is intentionally NOT used.
            const uint32_t wpb = kWaves;
            const uint32_t gx1 = ceil_div(I, wpb);
            const uint32_t gy1 = detail::moe_grid_avoid_stall(gx1, cap, wpb);
            // L.* are 256B-aligned byte offsets from wsb, so /4 is exact.
            const auto*    ws_u32     = reinterpret_cast<const uint32_t*>(wsb);
            const uint32_t off_meta   = static_cast<uint32_t>(L.meta / 4u);
            const uint32_t off_sorted = static_cast<uint32_t>(L.sorted / 4u);
            if (topk == 8u) {
                hipLaunchKernelGGL(k_moe_gate_up_x<true>, dim3(gx1, gy1), dim3(wpb * 32u), 0, st, xc, ws_u32, off_meta,
                                   off_sorted, static_cast<const uint8_t*>(ex.gate_w.dev_ptr),
                                   static_cast<const float*>(ex.gate_s.dev_ptr), static_cast<const uint8_t*>(ex.up_w.dev_ptr),
                                   static_cast<const float*>(ex.up_s.dev_ptr), mid, H, I, topk, wpb);
            } else {
                hipLaunchKernelGGL(k_moe_gate_up_x<false>, dim3(gx1, gy1), dim3(wpb * 32u), 0, st, xc, ws_u32, off_meta,
                                   off_sorted, static_cast<const uint8_t*>(ex.gate_w.dev_ptr),
                                   static_cast<const float*>(ex.gate_s.dev_ptr), static_cast<const uint8_t*>(ex.up_w.dev_ptr),
                                   static_cast<const float*>(ex.up_s.dev_ptr), mid, H, I, topk, wpb);
            }
            s = hip_err(hipGetLastError(), "launch_moe_fp8_routed(gate_up)");
            if (!s.ok()) return s;
            uint32_t gx2 = ceil_div(H, wpb);
            // Extra column blocks early-return (`n >= hidden`); breaks a 2048-multiple waves/row so rows can escape the stall window.
            if (((uint64_t(gx2) * wpb) & 2047u) == 0u) ++gx2;
            const uint32_t gy2 = detail::moe_grid_avoid_stall(gx2, cap, wpb);
            hipLaunchKernelGGL(k_moe_down_x, dim3(gx2, gy2), dim3(wpb * 32u), 0, st, static_cast<const uint16_t*>(mid),
                               cnt, offs, act, scal, sorted, static_cast<const uint8_t*>(ex.down_w.dev_ptr),
                               static_cast<const float*>(ex.down_s.dev_ptr), part, H, I, wpb);
            s = hip_err(hipGetLastError(), "launch_moe_fp8_routed(down)");
            if (!s.ok()) return s;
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
            s = detail::moe_class_f_run(fa);
            if (!s.ok()) return s;
        }

        const uint32_t gx3 = ceil_div(H, 256u);
        const uint32_t gy3 = detail::moe_grid_avoid_stall(gx3, tc, kWaves);
        hipLaunchKernelGGL(k_moe_combine, dim3(gx3, gy3), dim3(256), 0, st, static_cast<const float*>(part), idc, wc,
                           outc, tc, H, E, topk);
        s = hip_err(hipGetLastError(), "launch_moe_fp8_routed(combine)");
        if (!s.ok()) return s;
    }
    return Status::Ok();
}

Status launch_moe_shared_combine(HipStream& stream, const DeviceView& x, const MoeSharedExpert& sh,
                                 const DeviceView& routed_f32, const DeviceView& out, Q4DType out_dtype,
                                 const DeviceView& workspace, uint32_t num_tokens, bool rows_exact) {
    (void)rows_exact;  // scalar bitwise-exact route; the prefill (hipBLASLt) route is launch_moe_shared_act + friends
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
    const auto st = static_cast<hipStream_t>(stream.native_handle());
    hipLaunchKernelGGL(k_shared_gate_up, dim3(ceil_div(I + 1u, kWaves), num_tokens), dim3(kThreads), 0, st,
                       static_cast<const uint16_t*>(x.dev_ptr), static_cast<const uint16_t*>(sh.gate_w.dev_ptr),
                       static_cast<const uint16_t*>(sh.up_w.dev_ptr), static_cast<const uint16_t*>(sh.gate_inp.dev_ptr),
                       mid, sgate, H, I);
    Status s = hip_err(hipGetLastError(), "launch_moe_shared_combine(gate_up)");
    if (!s.ok()) return s;
    const float* routed = has_routed ? static_cast<const float*>(routed_f32.dev_ptr) : nullptr;
    if (out_dtype == Q4DType::BF16) {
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

} // namespace magneto::qwen4
