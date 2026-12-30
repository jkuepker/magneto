// models/qwen4/kernels/qwen4_router.hip — Qwen4 MoE router, rows_exact split-K BF16-WMMA (IEEE-strict TU).
//
// Deliberately NOT named `*_wmma*.hip`: cmake/HipR9700.cmake compiles `*_wmma*.hip` with `-ffast-math
// -ffp-contract=fast`, which is unsafe for the router (the split-K partial sum order and the F32 logits feeding
// top-k must be reproducible). This TU gets the default IEEE-strict flags (`-fno-fast-math -ffp-contract=off`).
//
// Contract: see `launch_q4_router_bf16_wmma` / `q4_router_wmma_enabled` in qwen4_kernels.hpp.
// [P14-W2] Also hosts the SIMT split-K router `launch_q4_router_bf16_fast` (exact FP32 fmaf, rows_exact) and
// `launch_q4_topk_softmax_fast` (E == 256, topk <= 8; bit-identical to `k_router_topk` in qwen4_moe_fp8.hip, which is
// compiled with the same IEEE-strict flags).
// [P15-W2] `launch_q4_router_bf16_exact_fast`: 64-WG split-K SIMT router reproducing dense_gemv_bf16_p12_kernel's exact
// FP32 K-summation order (0-bit-diff logits vs the rows_exact dense GEMV router; MAGNETO_Q4_ROUTER_EXACT_FAST, default 1).
// [P20-W1] `k_q4_router_topk_p20` (MAGNETO_Q4_ROUTER_NO_SPLIT_P20, default 1): 16-WG x 8-wave no-split twin of the w15 fused
// router + top-k (one ticket, no split-K partials), 0-bit-diff logits / ids / weights vs w15.
// [P22-W2] `k_q4_router_topk_dedup_p22` (MAGNETO_Q4_ROUTER_DEDUP_FUSE_P22, default 1): k_q4_router_topk_p20 verbatim whose 16th
// arriver also runs the W4A8 MoE `dedup_small` bucketing on the ids it produced (contract: qwen4_router.hpp).

#include "qwen4_kernels.hpp"
#include "qwen4_router.hpp"

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdlib>
#include <cstdint>
#include <string>
#include <string_view>

namespace magneto::qwen4 {
namespace {

typedef float  v8f32 __attribute__((ext_vector_type(8)));
typedef __bf16 v8bf16 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ void q4_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ v8bf16 u4_to_v8bf16(uint4 u) { return __builtin_bit_cast(v8bf16, u); }

__device__ __forceinline__ v8f32 wmma_bf16(v8bf16 a, v8bf16 b, v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

Status hip_err(hipError_t err, const char* op) {
    if (err == hipSuccess) return Status::Ok();
    const char* name = hipGetErrorName(err);
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::BackendError,
                       std::string(op) + " failed: " + (name ? name : "unknown"));
}

// ---------------------------------------------------------------------------------------------------------
// [P13-W3] rows_exact split-K BF16-WMMA router: y[m, n] = x[m, 2048] @ w[n, 2048]^T, m <= 16, ONE launch.
// Grid n / 16 blocks (16 at production n = 256 => 16 * kSk waves, far from the 2048-wave stall window) of kSk waves.
// Wave `wid` owns K slice [wid * 2048 / kSk, (wid + 1) * 2048 / kSk): kGroups = 2048 / (kSk * 64) groups of 64 K, each
// = 4 WMMA K-steps. K permutation (WMMA sums over K, so any ordering shared by A and B is exact): lane (row l & 15,
// half h = l >> 4) loads 32 contiguous BF16 (4 x 16 B = one 64 B burst, a full 128 B line per row across the 2 halves)
// at K offset g * 64 + 32 h of BOTH its weight row (A operand, expert n0 + (l & 15)) and its token row (B operand,
// token l & 15) and feeds the q-th uint4 to K-step 4 g + q. Every global load of the wave is issued before the first
// WMMA (all-in-flight latency hiding; no LDS staging, no barrier in the main loop). acc[j] of lane l = D[expert
// n0 + 8 h + j][token l & 15]. The kSk partials are summed in ascending wave order from LDS: the arithmetic of one
// (token, expert) cell depends on neither m nor its column position, so M = 1 == 4 == 8 == 16 bit for bit.
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kRouterK = 2048u;

template <uint32_t kSk>
__global__ __launch_bounds__(kSk * 32u) void k_q4_router_bf16_wmma(const uint16_t* __restrict__ x,
                                                                   const uint16_t* __restrict__ w,
                                                                   float* __restrict__ y, uint32_t m, uint32_t n) {
    constexpr uint32_t kSlice  = kRouterK / kSk;
    constexpr uint32_t kGroups = kSlice / 64u;
    static_assert(kSlice % 64u == 0u, "router K slice must be a multiple of 64");

    __shared__ float s_red[kSk][16][16];  // [wave][token][expert col] (8 KiB at kSk = 8)

    const uint32_t n0    = blockIdx.x * 16u;
    const uint32_t tid   = threadIdx.x;
    const uint32_t wid   = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t l_idx = lane & 15u;
    const uint32_t h_hlf = lane >> 4;
    if (n0 >= n) return;  // block-uniform, before any barrier

    const bool      tok_ok = l_idx < m;
    const uint32_t  k_off  = wid * kSlice + h_hlf * 32u;
    const uint16_t* wp     = w + uint64_t(n0 + l_idx) * kRouterK + k_off;
    const uint16_t* xp     = x + uint64_t(tok_ok ? l_idx : 0u) * kRouterK + k_off;

    // At most 4 groups (16 + 16 uint4 = 128 VGPRs) are in flight at once: kSk = 4 (8 groups) runs 2 batches in order,
    // so no kernel needs more than ~140 VGPRs (PRIV = 0 / VSP = 0). The batch loop is not unrolled, so the compiler
    // cannot hoist the second batch's loads above the first batch's WMMAs; the accumulation order is unchanged.
    constexpr uint32_t kBatch = kGroups < 4u ? kGroups : 4u;
    static_assert(kGroups % kBatch == 0u, "router groups must split into whole batches");
    v8f32 acc = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
    for (uint32_t gb = 0u; gb < kGroups; gb += kBatch) {
        uint4 wv[kBatch][4];
        uint4 xv[kBatch][4];
#pragma unroll
        for (uint32_t g = 0u; g < kBatch; ++g) {
#pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                wv[g][q] = *reinterpret_cast<const uint4*>(wp + (gb + g) * 64u + q * 8u);
            }
        }
#pragma unroll
        for (uint32_t g = 0u; g < kBatch; ++g) {
#pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                xv[g][q] = tok_ok ? *reinterpret_cast<const uint4*>(xp + (gb + g) * 64u + q * 8u)
                                  : make_uint4(0u, 0u, 0u, 0u);
            }
        }
#pragma unroll
        for (uint32_t g = 0u; g < kBatch; ++g) {
#pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) acc = wmma_bf16(u4_to_v8bf16(wv[g][q]), u4_to_v8bf16(xv[g][q]), acc);
        }
    }

#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) s_red[wid][l_idx][h_hlf * 8u + j] = acc[j];
    q4_lds_barrier();

    for (uint32_t e = tid; e < m * 16u; e += kSk * 32u) {
        const uint32_t t = e >> 4;
        const uint32_t c = e & 15u;
        float          s = s_red[0][t][c];
#pragma unroll
        for (uint32_t i = 1u; i < kSk; ++i) s += s_red[i][t][c];
        y[uint64_t(t) * n + n0 + c] = s;
    }
}

std::atomic<int> g_router_wmma_override{-1};

// ---------------------------------------------------------------------------------------------------------
// [P14-W2] rows_exact split-K SIMT router: y[m, n] = x[m, 2048] @ w[n, 2048]^T, 1 <= m <= 16, n % 4 == 0, ONE launch.
// Grid n / 4 blocks (64 at n = 256; padded out of the 2048 * k +- 64 wave windows, padding blocks exit before the
// barrier) of 256 threads = 8 waves. Wave `wid` owns the K slice [256 wid, 256 wid + 256). Lane l = 8 e + kl owns
// expert n0 + e (e = l >> 3) and the 32 K at 256 wid + 8 kl + 64 i + j (i < 4 ascending, j < 8 ascending): per i the
// 8 lanes of an expert read 128 contiguous bytes of its weight row, the 4 weight uint4 stay in registers for all
// tokens and the 4 x uint4 of a token row are shared (same address) by the 4 expert groups of the wave. Per (token,
// expert): ONE exact FP32 fmaf chain over the lane's 32 products (bf16 x bf16 is exact in FP32) -> 8-lane butterfly
// (xor 1, 2, 4) -> the 8 wave partials summed in ascending wave order from LDS. No step depends on m or on the
// token's row in the launch, so row t of an m-row launch is 0-bit-diff vs the row alone (M = 1 == 4 == 8 == 16).
// Tokens run in batches of 4 (16 x uint4 of x in flight, compile-time register indices, PRIV = 0).
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kRfExperts = 4u;                     // experts per block
constexpr uint32_t kRfWaves   = 8u;                     // K splits per block (one per wave)
constexpr uint32_t kRfThreads = kRfWaves * 32u;         // 256
constexpr uint32_t kRfSlice   = kRouterK / kRfWaves;    // 256 K per wave
constexpr uint32_t kRfTokBat  = 4u;                     // tokens per register batch
constexpr uint32_t kRfMaxM    = 16u;
static_assert(kRfSlice == 4u * 64u, "a wave's K slice is 4 steps of 8 lanes x 8 BF16");

__device__ __forceinline__ float rf_bf_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float rf_bf_hi(uint32_t u) { return __uint_as_float(u & 0xFFFF0000u); }

// Exact FP32 fmaf chain over 8 BF16 pairs, element order 0..7.
__device__ __forceinline__ float rf_dot8(uint4 w, uint4 x, float a) {
    a = fmaf(rf_bf_lo(w.x), rf_bf_lo(x.x), a);
    a = fmaf(rf_bf_hi(w.x), rf_bf_hi(x.x), a);
    a = fmaf(rf_bf_lo(w.y), rf_bf_lo(x.y), a);
    a = fmaf(rf_bf_hi(w.y), rf_bf_hi(x.y), a);
    a = fmaf(rf_bf_lo(w.z), rf_bf_lo(x.z), a);
    a = fmaf(rf_bf_hi(w.z), rf_bf_hi(x.z), a);
    a = fmaf(rf_bf_lo(w.w), rf_bf_lo(x.w), a);
    a = fmaf(rf_bf_hi(w.w), rf_bf_hi(x.w), a);
    return a;
}

__global__ __launch_bounds__(kRfThreads) void k_q4_router_bf16_fast(const uint16_t* __restrict__ x,
                                                                   const uint16_t* __restrict__ w,
                                                                   float* __restrict__ y, uint32_t m, uint32_t n) {
    __shared__ float s_red[kRfWaves][kRfMaxM][kRfExperts];  // [wave][token][expert] (2 KiB)

    const uint32_t n0 = blockIdx.x * kRfExperts;
    if (n0 >= n) return;  // block-uniform stall-avoidance padding, before the barrier
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t e    = lane >> 3;
    const uint32_t kl   = lane & 7u;
    const uint32_t koff = wid * kRfSlice + kl * 8u;

    const uint16_t* wp = w + uint64_t(n0 + e) * kRouterK + koff;
    uint4           wv[4];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) wv[i] = *reinterpret_cast<const uint4*>(wp + i * 64u);

    const uint16_t* xp = x + koff;
#pragma unroll 1
    for (uint32_t t0 = 0u; t0 < m; t0 += kRfTokBat) {
        uint4 xv[kRfTokBat][4];
#pragma unroll
        for (uint32_t b = 0u; b < kRfTokBat; ++b) {
            const bool ok = (t0 + b) < m;
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                xv[b][i] = ok ? *reinterpret_cast<const uint4*>(xp + uint64_t(t0 + b) * kRouterK + i * 64u)
                              : make_uint4(0u, 0u, 0u, 0u);
            }
        }
#pragma unroll
        for (uint32_t b = 0u; b < kRfTokBat; ++b) {
            float a = 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) a = rf_dot8(wv[i], xv[b][i], a);
            a += __shfl_xor(a, 1, 32);
            a += __shfl_xor(a, 2, 32);
            a += __shfl_xor(a, 4, 32);
            if (kl == 0u && (t0 + b) < m) s_red[wid][t0 + b][e] = a;
        }
    }
    q4_lds_barrier();

    if (tid < m * kRfExperts) {
        const uint32_t t = tid / kRfExperts;
        const uint32_t c = tid % kRfExperts;
        float          s = s_red[0][t][c];
#pragma unroll
        for (uint32_t i = 1u; i < kRfWaves; ++i) s += s_red[i][t][c];
        y[uint64_t(t) * n + n0 + c] = s;
    }
}

// ---------------------------------------------------------------------------------------------------------
// [P14-W2] FP32 softmax + top-k (E == 256, topk <= 8), one wave per token row, 4 rows per 128-thread block.
// Bit-identical (ids AND weights, ties, NaN / inf rows) to `k_router_topk` (qwen4_moe_fp8.hip): the SAME expression
// sequence -- lane owns experts lane + 32 j; max: fmaxf over j ascending then xor 16, 8, 4, 2, 1; p = expf(l - m); sum:
// j ascending then the xor 1, 2, 4, 8, 16 butterfly; p / s; per round the lane's strict '>' scan over j ascending from
// (-3, 0xFFFFFFFF), the (value desc, id asc) butterfly xor 16 .. 1, removal to -2, selsum += bv in round order, w / selsum.
// Both TUs are IEEE-strict (-fno-fast-math -ffp-contract=off), so expf / division are the same correctly-ordered code.
// Faster through the compile-time E (no bounds tests), the 4-row block and the cached per-lane candidate: a round only
// rescans the lane that owned the winner (every other lane's p[] is unchanged, so its rescan would reproduce the same
// candidate bit for bit).
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kTkE     = 256u;
constexpr uint32_t kTkWaves = 4u;

__device__ __forceinline__ void tk_lane_best(const float (&p)[8], uint32_t lane, float& bv, uint32_t& bi) {
    bv = -3.0f;
    bi = 0xFFFFFFFFu;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {  // ascending expert id within the lane: strict '>' keeps the lowest
        if (p[j] > bv) {
            bv = p[j];
            bi = j * 32u + lane;
        }
    }
}

// One token row of the fast top-k (the body of k_q4_topk_softmax_fast, verbatim; shared with the [P16-W2] fused router).
// kAtomic: the logits row was written by OTHER workgroups of the same launch (fused router tail) -> agent-scope relaxed
// loads (cache-coherent, no buffer_inv / global_inv) instead of plain loads. Same values either way.
// [P22-W2] kLdsIds: the selected ids are ALSO stored to s_ids[t * topk + lane] (LDS) next to the global store (the fused dedup
// tail reads them back from LDS); kLdsIds == false generates exactly the pre-P22 code.
template <bool kAtomic, bool kLdsIds = false>
__device__ __forceinline__ void tk_row(const float* lg, int32_t* __restrict__ ids, float* __restrict__ wts, uint32_t t,
                                       uint32_t lane, uint32_t topk, uint32_t renorm,
                                       [[maybe_unused]] int32_t* s_ids = nullptr) {
    const float kNegInf = __uint_as_float(0xFF800000u);

    float p[8];
    float m = kNegInf;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        if constexpr (kAtomic) {
            p[j] = __uint_as_float(__hip_atomic_load(const_cast<uint32_t*>(reinterpret_cast<const uint32_t*>(
                                                         lg + j * 32u + lane)),
                                                     __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
        } else {
            p[j] = lg[j * 32u + lane];
        }
        m = fmaxf(m, p[j]);
    }
#pragma unroll
    for (uint32_t off = 16u; off >= 1u; off >>= 1) m = fmaxf(m, __shfl_xor(m, off, 32));

    float s = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        p[j] = expf(p[j] - m);
        s += p[j];
    }
    s += __shfl_xor(s, 1, 32);
    s += __shfl_xor(s, 2, 32);
    s += __shfl_xor(s, 4, 32);
    s += __shfl_xor(s, 8, 32);
    s += __shfl_xor(s, 16, 32);
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) p[j] = p[j] / s;

    float    lbv;
    uint32_t lbi;
    tk_lane_best(p, lane, lbv, lbi);

    float   my_w   = 0.0f;
    int32_t my_id  = 0;
    float   selsum = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        if (k >= topk) break;  // uniform
        float    bv = lbv;
        uint32_t bi = lbi;
#pragma unroll
        for (uint32_t off = 16u; off >= 1u; off >>= 1) {
            const float    ov = __shfl_xor(bv, off, 32);
            const uint32_t oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        // Removal (exactly the reference's predicate); only the owner lane's candidate can change.
        bool hit = false;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            if (j * 32u + lane == bi) {
                p[j] = -2.0f;
                hit  = true;
            }
        }
        if (hit) tk_lane_best(p, lane, lbv, lbi);
        if (lane == k) {
            my_w  = bv;
            my_id = static_cast<int32_t>(bi);
        }
        selsum += bv;  // identical in every lane, k ascending
    }
    if (lane < topk) {
        ids[uint64_t(t) * topk + lane] = my_id;
        wts[uint64_t(t) * topk + lane] = (renorm != 0u) ? (my_w / selsum) : my_w;
        if constexpr (kLdsIds) s_ids[t * topk + lane] = my_id;
    }
}

__global__ __launch_bounds__(kTkWaves * 32u) void k_q4_topk_softmax_fast(const float* __restrict__ logits,
                                                                         int32_t* __restrict__ ids,
                                                                         float* __restrict__ wts, uint32_t num_tokens,
                                                                         uint32_t topk, uint32_t renorm) {
    const uint32_t t = blockIdx.x * kTkWaves + (threadIdx.x >> 5);
    if (t >= num_tokens) return;  // wave-uniform; no barrier in this kernel
    tk_row<false>(logits + uint64_t(t) * kTkE, ids, wts, t, threadIdx.x & 31u, topk, renorm);
}

std::atomic<int> g_router_fast_override{-1};

// ---------------------------------------------------------------------------------------------------------
// [P15-W2] High-CU split-K SIMT router with the EXACT IEEE-FP32 K-summation order of dense_gemv_bf16_p12_kernel (BF16
// weights, F32 out, any MB): y[m, n] = x[m, 2048] @ w[n, 2048]^T, 1 <= m <= 16, n % 4 == 0, ONE launch, 0-bit-diff logits.
// The dense GEMV order for one (token, expert) cell at K = 2048 (k8 = 256 uint4 chunks of 8 BF16):
//   lane l (0..31) : acc_l = 0.0f; for i = 0..7 ascending: acc_l += dot8(chunk 32 i + l)
//                    dot8 = w0 * x0 (plain multiply), then 7 fmaf in element order 1..7 (bf_dot8_f4)
//   wave           : acc = wave32_sum(acc_l) = xor 1, 2, 4, 8, 16 butterfly.
// The 8 dot8 terms of a lane chain are independent; only the `acc += term` chain is ordered. So the K split is free:
// wave w of a block computes term i = w of every lane chain (chunk 32 w + l, i.e. the contiguous K slice [256 w, 256 w +
// 256): one 512 B burst per weight row and per token row), parks the raw term in LDS, and the reduction replays each lane
// chain from 0.0f in ascending w (exactly acc_l, including the -0 -> +0 of the first add) before the identical butterfly
// with the chain of lane l held by lane l. Grid n / 4 blocks (64 WGs at n = 256 = 512 waves, stall-window padded) of 8
// waves; the 4 expert rows' weight uint4 stay in registers across all tokens, tokens run in batches of 4. Nothing depends
// on m or on the token's row in the launch (padding tokens are zero, never stored): rows_exact, M = 1 == 4 == 8 == 16.
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kRxExperts = 4u;                    // experts per block
constexpr uint32_t kRxWaves   = 8u;                    // = the 8 terms of a dense-GEMV lane chain at K = 2048
constexpr uint32_t kRxThreads = kRxWaves * 32u;        // 256
constexpr uint32_t kRxTokBat  = 4u;                    // tokens per batch
constexpr uint32_t kRxPairs   = kRxTokBat * kRxExperts;  // 16 (token, expert) cells per batch
static_assert(kRouterK == kRxWaves * 32u * 8u, "one dense-GEMV chain term per wave");
static_assert(kRxPairs == 2u * kRxWaves, "each reduction wave replays exactly two cells");

// bf_dot8_f4 (core/kernels/common.cuh) verbatim on raw uint4: first product a plain multiply, then 7 fmaf (IEEE-strict TU,
// -ffp-contract=off, so the multiply is never contracted).
__device__ __forceinline__ float rx_dot8(uint4 w, uint4 x) {
    float a = rf_bf_lo(w.x) * rf_bf_lo(x.x);
    a       = fmaf(rf_bf_hi(w.x), rf_bf_hi(x.x), a);
    a       = fmaf(rf_bf_lo(w.y), rf_bf_lo(x.y), a);
    a       = fmaf(rf_bf_hi(w.y), rf_bf_hi(x.y), a);
    a       = fmaf(rf_bf_lo(w.z), rf_bf_lo(x.z), a);
    a       = fmaf(rf_bf_hi(w.z), rf_bf_hi(x.z), a);
    a       = fmaf(rf_bf_lo(w.w), rf_bf_lo(x.w), a);
    a       = fmaf(rf_bf_hi(w.w), rf_bf_hi(x.w), a);
    return a;
}

// kernels::wave32_sum verbatim.
__device__ __forceinline__ float rx_wave32_sum(float v) {
    v += __shfl_xor(v, 1, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 16, 32);
    return v;
}

// [P16-W2] Fused-tail ticket: the number of finished logits workgroups of the in-flight k_q4_router_topk_bf16_exact
// launch. Zero at module load; the LAST workgroup resets it before it exits, so every launch (and every HipGraph replay)
// starts from 0. One in-flight fused launch per device (two concurrent streams on one device would share it).
__device__ uint32_t g_rtf_ticket = 0u;

// kFused == false: the [P15-W2] logits kernel, unchanged (the trailing parameters are unused).
// kFused == true : same logits arithmetic + store (y is REQUIRED: it is the staging buffer the tail reads back and ends
//                  up holding the exact logits), then the last-finishing workgroup runs the exact fast top-k + softmax
//                  (tk_row, E == 256) for every token (wave tt of the block takes tokens tt, tt + 8): ONE launch.
//   Hand-off: every thread release-fences its y stores at agent scope (s_wait_storecnt only), LDS barrier, thread 0
//   bumps the ticket (relaxed agent atomic), LDS barrier broadcasts "last"; the last block reads the logits with
//   agent-scope relaxed atomic loads, so there is no acquire fence / buffer_inv / global_inv anywhere in the kernel.
template <bool kFused>
__global__ __launch_bounds__(kRxThreads) void k_q4_router_bf16_exact_fast(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, float* __restrict__ y, uint32_t m, uint32_t n,
    [[maybe_unused]] int32_t* __restrict__ ids, [[maybe_unused]] float* __restrict__ wts,
    [[maybe_unused]] uint32_t topk, [[maybe_unused]] uint32_t renorm) {
    __shared__ float s_term[kRxPairs][kRxWaves][32u];  // [cell][chain term (wave)][lane] -- 16 KiB, conflict-free

    const uint32_t n0 = blockIdx.x * kRxExperts;
    if (n0 >= n) return;  // block-uniform stall-avoidance padding, before any barrier
    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t koff = (wid * 32u + lane) * 8u;  // chunk 32 wid + lane

    uint4 wv[kRxExperts];
#pragma unroll
    for (uint32_t e = 0u; e < kRxExperts; ++e) {
        wv[e] = *reinterpret_cast<const uint4*>(w + uint64_t(n0 + e) * kRouterK + koff);
    }

    // Reduction role of this thread: wave wid replays cells p = wid and wid + 8 (p = b * 4 + e) for lane `lane`.
#pragma unroll 1
    for (uint32_t t0 = 0u; t0 < m; t0 += kRxTokBat) {
        uint4 xv[kRxTokBat];
#pragma unroll
        for (uint32_t b = 0u; b < kRxTokBat; ++b) {
            xv[b] = ((t0 + b) < m) ? *reinterpret_cast<const uint4*>(x + uint64_t(t0 + b) * kRouterK + koff)
                                   : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (uint32_t b = 0u; b < kRxTokBat; ++b) {
#pragma unroll
            for (uint32_t e = 0u; e < kRxExperts; ++e) s_term[b * kRxExperts + e][wid][lane] = rx_dot8(wv[e], xv[b]);
        }
        q4_lds_barrier();

#pragma unroll
        for (uint32_t r = 0u; r < 2u; ++r) {
            const uint32_t p = wid + r * kRxWaves;
            float          a = 0.0f;  // dense: acc = 0.0f; acc += term_0; ...
#pragma unroll
            for (uint32_t i = 0u; i < kRxWaves; ++i) a += s_term[p][i][lane];
            a                = rx_wave32_sum(a);
            const uint32_t b = p / kRxExperts;
            const uint32_t e = p % kRxExperts;
            if (lane == 0u && (t0 + b) < m) y[uint64_t(t0 + b) * n + n0 + e] = a;
        }
        if (t0 + kRxTokBat < m) q4_lds_barrier();  // block-uniform: the next batch overwrites s_term
    }

    if constexpr (kFused) {
        __shared__ uint32_t s_last;
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");  // this thread's y stores are visible device-wide ...
        q4_lds_barrier();                                    // ... for every thread of the block before the ticket
        if (tid == 0u) {
            const uint32_t prev = __hip_atomic_fetch_add(&g_rtf_ticket, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            s_last              = (prev + 1u == n / kRxExperts) ? 1u : 0u;  // padding blocks returned at the top
        }
        q4_lds_barrier();
        if (s_last == 0u) return;  // block-uniform
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");  // pair with the other blocks' released logits before reading them
        // Last block: every other block's ticket increment (hence its logits) precedes ours.
        if (tid == 0u) __hip_atomic_store(&g_rtf_ticket, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#pragma unroll 1
        for (uint32_t tt = wid; tt < m; tt += kRxWaves) {
            tk_row<true>(y + uint64_t(tt) * kTkE, ids, wts, tt, lane, topk, renorm);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// [P16-W15] 64-WG fused BF16-WMMA router + top-k / softmax, ONE launch, 1 WG / CU on gfx1201 (64 CUs).
//   grid dim3(n / 16 = 16 expert tiles, 4 K splits) = 64 WGs x 128 threads (4 waves). WG (e_tile, sp) owns the 16 experts
//   [16 e_tile, +16) over K [512 sp, +512); wave w of it owns K [512 sp + 128 w, +128) = 2 groups of 64 K = 8 BF16 WMMA
//   K-steps (the [P13-W3] lane / K permutation: lane (row l & 15, half h = l >> 4) loads 32 contiguous BF16 = 4 uint4 at K
//   offset 64 g + 32 h of BOTH its weight row (A operand, expert n0 + (l & 15)) and its token row (B operand, token
//   l & 15), uint4 q feeds K-step 4 g + q; padded token lanes (>= m) have a ZERO B operand and are never stored).
//   acc[j] of lane l = D[expert n0 + 8 h + j][token l & 15].
//   Arithmetic (independent of m and of the cell's position => M = 1 == 4 == 8 == 16 bit for bit):
//     split partial  = (((w0 + w1) + w2) + w3)   (the 4 wave accumulators, LDS, ascending wave)
//     logit          = (((p0 + p1) + p2) + p3)   (the 4 split partials, ascending split)
//   Hand-off (last-arriver, NO spin-wait => no co-residency requirement; NO acquire fence => no global_inv):
//     every WG stores its split partials to ws.part[sp][t][n0 + c] -> agent RELEASE fence (s_wait_storecnt) -> LDS
//     barrier -> tid 0 bumps done[e_tile] (relaxed agent RMW) -> LDS barrier broadcast. The 4th arriver of a tile reads
//     the 4 partials with agent-scope relaxed atomic loads (device-coherent, bypass the non-coherent L0 -- same mechanism
//     as tk_row<true>), sums them ascending, stores logits[t, n0 + c], agent RELEASE fence, LDS barrier, resets
//     done[e_tile] = 0 and bumps done[16]; the 16th finishing tile resets done[16] = 0 and runs tk_row<true> (relaxed
//     agent atomic reads of the logits) for every token (wave tt of the block takes tokens tt, tt + 4, ...).
//   Self-resetting: all 17 counters are 0 again when the kernel retires (zeroed ONCE by the caller), so every launch and
//   every HipGraph replay starts from 0. The workspace is caller-provided PER RANK (no process-global __device__ state,
//   AGENTS.md rule 8): at most one in-flight launch per workspace.
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kW15Tiles   = 16u;                         // n / 16 expert tiles (n == 256)
constexpr uint32_t kW15Splits  = 4u;                          // K splits (one per WG column)
constexpr uint32_t kW15Waves   = 4u;                          // waves per WG
constexpr uint32_t kW15Threads = kW15Waves * 32u;             // 128
constexpr uint32_t kW15SplitK  = kRouterK / kW15Splits;       // 512 K per split
constexpr uint32_t kW15WaveK   = kW15SplitK / kW15Waves;      // 128 K per wave = 2 groups of 64 = 8 WMMA K-steps
constexpr uint32_t kW15Groups  = kW15WaveK / 64u;             // 2
constexpr uint32_t kW15MaxM    = 16u;
constexpr uint64_t kW15PartBytes = uint64_t(kW15Splits) * kW15MaxM * kTkE * 4u;  // 64 KiB
constexpr uint64_t kW15DoneOff   = kW15PartBytes;
constexpr uint64_t kW15WsBytes   = kW15PartBytes + uint64_t(kW15Tiles + 1u) * 4u;  // + done[17] = 65604 B
static_assert(kW15Tiles * 16u == kTkE, "one 16-expert tile per WG column at n == 256");
static_assert(kW15WaveK % 64u == 0u && kW15Groups == 2u, "a wave owns two 64-K groups (8 WMMA K-steps)");
static_assert(kW15Tiles * kW15Splits == 64u, "exactly one WG per CU on the 64-CU gfx1201");

__global__ __launch_bounds__(kW15Threads) void k_q4_router_topk_bf16_wmma_w15(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, float* __restrict__ lg, int32_t* __restrict__ ids,
    float* __restrict__ wts, uint8_t* __restrict__ ws, uint32_t m, uint32_t topk, uint32_t renorm) {
    __shared__ float    s_red[kW15Waves][kW15MaxM][16];  // [wave][token][expert col] = 4 KiB
    __shared__ uint32_t s_flag;

    float*    part = reinterpret_cast<float*>(ws);
    uint32_t* done = reinterpret_cast<uint32_t*>(ws + kW15DoneOff);

    const uint32_t e_tile = blockIdx.x;
    const uint32_t sp     = blockIdx.y;
    const uint32_t n0     = e_tile * 16u;
    const uint32_t tid    = threadIdx.x;
    const uint32_t wid    = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t h_hlf  = lane >> 4;

    // ---- main loop: 16 + 16 uint4 in flight, then 8 chained WMMA K-steps (no LDS staging, no barrier) ----
    const bool      tok_ok = l_idx < m;
    const uint32_t  k_off  = sp * kW15SplitK + wid * kW15WaveK + h_hlf * 32u;
    const uint16_t* wp     = w + uint64_t(n0 + l_idx) * kRouterK + k_off;
    const uint16_t* xp     = x + uint64_t(tok_ok ? l_idx : 0u) * kRouterK + k_off;
    uint4           wv[kW15Groups][4];
    uint4           xv[kW15Groups][4];
#pragma unroll
    for (uint32_t g = 0u; g < kW15Groups; ++g) {
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) wv[g][q] = *reinterpret_cast<const uint4*>(wp + g * 64u + q * 8u);
    }
#pragma unroll
    for (uint32_t g = 0u; g < kW15Groups; ++g) {
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            xv[g][q] = tok_ok ? *reinterpret_cast<const uint4*>(xp + g * 64u + q * 8u) : make_uint4(0u, 0u, 0u, 0u);
        }
    }
    v8f32 acc = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (uint32_t g = 0u; g < kW15Groups; ++g) {
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) acc = wmma_bf16(u4_to_v8bf16(wv[g][q]), u4_to_v8bf16(xv[g][q]), acc);
    }
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) s_red[wid][l_idx][h_hlf * 8u + j] = acc[j];
    q4_lds_barrier();

    // ---- split partial: 4 waves ascending, stored for the tile's reducer (only t < m cells) ----
    for (uint32_t e = tid; e < m * 16u; e += kW15Threads) {
        const uint32_t t = e >> 4;
        const uint32_t c = e & 15u;
        float          s = s_red[0][t][c];
#pragma unroll
        for (uint32_t i = 1u; i < kW15Waves; ++i) s += s_red[i][t][c];
        part[(uint64_t(sp) * kW15MaxM + t) * kTkE + n0 + c] = s;
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");  // this thread's partial stores are device-visible ...
    q4_lds_barrier();                                    // ... for every thread of the WG before the ticket
    if (tid == 0u) {
        const uint32_t prev = __hip_atomic_fetch_add(&done[e_tile], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        s_flag              = (prev + 1u == kW15Splits) ? 1u : 0u;
    }
    q4_lds_barrier();
    if (s_flag == 0u) return;  // WG-uniform; not the 4th arriver of this expert tile

    // ---- 4th arriver: logits[t, n0 + c] = (((p0 + p1) + p2) + p3) ----
    for (uint32_t e = tid; e < m * 16u; e += kW15Threads) {
        const uint32_t t    = e >> 4;
        const uint32_t c    = e & 15u;
        const uint32_t base = t * kTkE + n0 + c;
        float          p[kW15Splits];
#pragma unroll
        for (uint32_t i = 0u; i < kW15Splits; ++i) {
            p[i] = __uint_as_float(__hip_atomic_load(
                reinterpret_cast<uint32_t*>(part + uint64_t(i) * kW15MaxM * kTkE + base), __ATOMIC_RELAXED,
                __HIP_MEMORY_SCOPE_AGENT));
        }
        float s = p[0];
#pragma unroll
        for (uint32_t i = 1u; i < kW15Splits; ++i) s += p[i];
        lg[uint64_t(t) * kTkE + n0 + c] = s;
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");  // the logits stores are device-visible ...
    q4_lds_barrier();                                    // ... for every thread of the WG before the tile ticket
    if (tid == 0u) {
        __hip_atomic_store(&done[e_tile], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);  // self-reset (all 4 splits arrived)
        const uint32_t prev = __hip_atomic_fetch_add(&done[kW15Tiles], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const bool     last = (prev + 1u == kW15Tiles);
        if (last) __hip_atomic_store(&done[kW15Tiles], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        s_flag = last ? 1u : 0u;
    }
    q4_lds_barrier();
    if (s_flag == 0u) return;  // WG-uniform; not the 16th finishing tile

    // ---- 16th finishing tile: exact fast top-k + softmax (E == 256) for every token; no acquire fence / global_inv ----
#pragma unroll 1
    for (uint32_t tt = wid; tt < m; tt += kW15Waves) {
        tk_row<true>(lg + uint64_t(tt) * kTkE, ids, wts, tt, lane, topk, renorm);
    }
}

// ---------------------------------------------------------------------------------------------------------
// [P18-W2] k_q4_router_topk_p18: k_q4_router_topk_bf16_wmma_w15 with a ONE-ticket hand-off (0-bit-diff: logits, ids, weights).
//   The WMMA main loop, the per-WG split partial (ascending 4 waves) and the workspace layout are verbatim w15's. What changes is the
//   serial chain behind the partial stores: w15 runs  partial store -> fence -> tile ticket -> [4th arriver] 4 loads -> logit store ->
//   fence -> global ticket -> [16th tile] logit reload -> top-k  (3 dependent device-memory round trips). Here the 64 WGs share ONE
//   ticket: partial store -> release fence -> LDS barrier -> ticket RMW; the 64th arriver (self-resets the counter) reads every split
//   partial with agent-scope relaxed 64-bit atomic loads (no acquire fence / global_inv, the same coherence mechanism as tk_row<true>),
//   forms logit = (((p0 + p1) + p2) + p3) (the w15 expression, ascending split), writes the logits to `lg` AND to LDS, and runs the
//   w15 tk_row top-k from LDS (kAtomic = false; the logits never round-trip through device memory before the top-k).
//   Workspace: the w15 layout (part f32 [4][16][256] | done u32[17]); only done[0] is used and it is 0 again when the kernel retires.
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kP18Wgs = kW15Tiles * kW15Splits;  // 64 arrivals

__global__ __launch_bounds__(kW15Threads) void k_q4_router_topk_p18(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, float* __restrict__ lg, int32_t* __restrict__ ids,
    float* __restrict__ wts, uint8_t* __restrict__ ws, uint32_t m, uint32_t topk, uint32_t renorm) {
    __shared__ float    s_red[kW15Waves][kW15MaxM][16];  // 4 KiB
    __shared__ float    s_lg[kW15MaxM][kTkE];            // 16 KiB, only the last arriver writes / reads it
    __shared__ uint32_t s_flag;

    float*    part = reinterpret_cast<float*>(ws);
    uint32_t* done = reinterpret_cast<uint32_t*>(ws + kW15DoneOff);

    const uint32_t e_tile = blockIdx.x;
    const uint32_t sp     = blockIdx.y;
    const uint32_t n0     = e_tile * 16u;
    const uint32_t tid    = threadIdx.x;
    const uint32_t wid    = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t h_hlf  = lane >> 4;

    // ---- main loop (w15 verbatim): 16 + 16 uint4 in flight, then 8 chained WMMA K-steps ----
    const bool      tok_ok = l_idx < m;
    const uint32_t  k_off  = sp * kW15SplitK + wid * kW15WaveK + h_hlf * 32u;
    const uint16_t* wp     = w + uint64_t(n0 + l_idx) * kRouterK + k_off;
    const uint16_t* xp     = x + uint64_t(tok_ok ? l_idx : 0u) * kRouterK + k_off;
    uint4           wv[kW15Groups][4];
    uint4           xv[kW15Groups][4];
#pragma unroll
    for (uint32_t g = 0u; g < kW15Groups; ++g) {
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) wv[g][q] = *reinterpret_cast<const uint4*>(wp + g * 64u + q * 8u);
    }
#pragma unroll
    for (uint32_t g = 0u; g < kW15Groups; ++g) {
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            xv[g][q] = tok_ok ? *reinterpret_cast<const uint4*>(xp + g * 64u + q * 8u) : make_uint4(0u, 0u, 0u, 0u);
        }
    }
    v8f32 acc = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (uint32_t g = 0u; g < kW15Groups; ++g) {
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) acc = wmma_bf16(u4_to_v8bf16(wv[g][q]), u4_to_v8bf16(xv[g][q]), acc);
    }
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) s_red[wid][l_idx][h_hlf * 8u + j] = acc[j];
    q4_lds_barrier();

    // ---- split partial: 4 waves ascending (w15 verbatim) ----
    for (uint32_t e = tid; e < m * 16u; e += kW15Threads) {
        const uint32_t t = e >> 4;
        const uint32_t c = e & 15u;
        float          s = s_red[0][t][c];
#pragma unroll
        for (uint32_t i = 1u; i < kW15Waves; ++i) s += s_red[i][t][c];
        part[(uint64_t(sp) * kW15MaxM + t) * kTkE + n0 + c] = s;
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");  // this thread's partial stores are device-visible ...
    q4_lds_barrier();                                    // ... for every thread of the WG before the ticket
    if (tid == 0u) {
        const uint32_t prev = __hip_atomic_fetch_add(&done[0], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const bool     last = (prev + 1u == kP18Wgs);
        if (last) __hip_atomic_store(&done[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);  // self-reset
        s_flag = last ? 1u : 0u;
    }
    q4_lds_barrier();
    if (s_flag == 0u) return;  // WG-uniform; not the 64th arriver

    // ---- 64th arriver: logits of every (token, expert pair) from the 4 split partials, ascending split ----
    // Layout: part f32 [sp][t][256]; an expert pair (2 c2, 2 c2 + 1) is one aligned 64-bit word (low half = even expert).
    uint64_t* const part64 = reinterpret_cast<uint64_t*>(part);
#pragma unroll 2
    for (uint32_t e = tid; e < m * (kTkE / 2u); e += kW15Threads) {
        const uint32_t t    = e >> 7;
        const uint32_t c2   = e & 127u;
        const uint64_t base = uint64_t(t) * (kTkE / 2u) + c2;
        uint64_t       pv[kW15Splits];
#pragma unroll
        for (uint32_t i = 0u; i < kW15Splits; ++i) {
            pv[i] = __hip_atomic_load(part64 + uint64_t(i) * kW15MaxM * (kTkE / 2u) + base, __ATOMIC_RELAXED,
                                      __HIP_MEMORY_SCOPE_AGENT);
        }
        float lo = __uint_as_float(static_cast<uint32_t>(pv[0]));
        float hi = __uint_as_float(static_cast<uint32_t>(pv[0] >> 32));
#pragma unroll
        for (uint32_t i = 1u; i < kW15Splits; ++i) {
            lo += __uint_as_float(static_cast<uint32_t>(pv[i]));
            hi += __uint_as_float(static_cast<uint32_t>(pv[i] >> 32));
        }
        s_lg[t][2u * c2]      = lo;
        s_lg[t][2u * c2 + 1u] = hi;
        lg[uint64_t(t) * kTkE + 2u * c2]      = lo;
        lg[uint64_t(t) * kTkE + 2u * c2 + 1u] = hi;
    }
    q4_lds_barrier();

    // ---- exact fast top-k + softmax (E == 256) from LDS, wave tt takes tokens tt, tt + 4, ... ----
#pragma unroll 1
    for (uint32_t tt = wid; tt < m; tt += kW15Waves) {
        tk_row<false>(&s_lg[tt][0], ids, wts, tt, lane, topk, renorm);
    }
}

// ---------------------------------------------------------------------------------------------------------
// [P20-W1] k_q4_router_topk_p20: the w15 router WITHOUT the split-K hand-off (0-bit-diff vs w15 / p18: logits, ids, weights).
//   grid 16 WGs (one 16-expert tile each, n == 256) x 256 threads (8 waves) = 128 waves (far from 2048 * k +- 64). Wave w owns K
//   [256 w, 256 w + 256) = the TWO w15 wave chunks j = 2 w, 2 w + 1 (w15 chunk j = 4 sp + wid covers K [128 j, 128 j + 128)); each
//   chunk is w15's wave loop verbatim (same lane / K permutation, 8 chained BF16 WMMA K-steps from a zero accumulator), kept in its
//   own accumulator, so the 16 chunk partials are exactly w15's 16 (split, wave) partials. They meet in LDS (16 KiB) and every
//   (token, expert) cell is summed in w15's order:  split sp = (((c[4sp] + c[4sp+1]) + c[4sp+2]) + c[4sp+3]),
//   logit = (((s0 + s1) + s2) + s3)  -> bit-identical to w15 (whose split partials only round-trip through global memory).
//   ZERO split-K part[] stores, ZERO first agent fence, ZERO done[e_tile] tickets: ONE release fence + ONE relaxed agent RMW on
//   done[0] per WG. The 16th arriver self-resets done[0] and runs tk_row<true> on 8 waves (wave tt takes tokens tt, tt + 8:
//   m <= 8 = one token per wave, m = 9..16 = a second pass on waves 0..m-9).
//   Coherence (no acquire fence / buffer_inv / global_inv anywhere): every thread's logits stores drain (agent RELEASE fence =
//   s_wait_storecnt + write-back to the device-coherent L2) BEFORE the LDS barrier that precedes the WG's ticket RMW; the last WG
//   learns "last" from the RMW's return value (control dependency through the LDS broadcast), then reads EVERY logit with
//   agent-scope relaxed atomic loads (SCOPE_DEV: served by L2, never by a possibly stale per-CU L0 line) -- the w15 tail mechanism.
//   Workspace: the w15 layout (only done[0] is touched; it is 0 again when the kernel retires, so every launch / HipGraph replay
//   starts from 0 without a memset). One in-flight launch per workspace (as w15).
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kP20RtWaves   = 8u;
constexpr uint32_t kP20RtThreads = kP20RtWaves * 32u;                 // 256
constexpr uint32_t kP20RtWaveK   = kRouterK / kP20RtWaves;           // 256 K per wave
constexpr uint32_t kP20RtChunks  = kW15Splits * kW15Waves;          // 16 w15 (split, wave) chunks
static_assert(kP20RtWaveK == 2u * kW15WaveK, "a P20 wave owns exactly two w15 wave chunks");
static_assert(kP20RtChunks == 2u * kP20RtWaves, "16 chunks over 8 waves");
static_assert(kW15MaxM * 16u <= kP20RtThreads, "one logit cell per thread");

// [P22-W2] The P20 kernel body up to (and including) the one-ticket hand-off, shared verbatim by k_q4_router_topk_p20 and
// k_q4_router_topk_dedup_p22 (force-inlined: each kernel compiles exactly the pre-P22 instruction sequence). Returns true
// (WG-uniform) in the 16th arriver only; every other WG must return right away. s_red / s_flag are the caller's LDS.
__device__ __forceinline__ bool router_p20_logits_ticket(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                                         float* __restrict__ lg, uint8_t* __restrict__ ws, uint32_t m,
                                                         float (&s_red)[kP20RtChunks][kW15MaxM][16], uint32_t& s_flag) {
    uint32_t* done = reinterpret_cast<uint32_t*>(ws + kW15DoneOff);

    const uint32_t e_tile = blockIdx.x;
    const uint32_t n0     = e_tile * 16u;
    const uint32_t tid    = threadIdx.x;
    const uint32_t wid    = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t h_hlf  = lane >> 4;

    // ---- main loop: 16 + 16 uint4 (128 VGPRs) in flight, then two independent 8-step WMMA chains (w15's chunk loop, twice) ----
    const bool      tok_ok = l_idx < m;
    const uint32_t  k_off  = wid * kP20RtWaveK + h_hlf * 32u;
    const uint16_t* wp     = w + uint64_t(n0 + l_idx) * kRouterK + k_off;
    const uint16_t* xp     = x + uint64_t(tok_ok ? l_idx : 0u) * kRouterK + k_off;
    uint4           wv[2][kW15Groups][4];
    uint4           xv[2][kW15Groups][4];
#pragma unroll
    for (uint32_t c = 0u; c < 2u; ++c) {
#pragma unroll
        for (uint32_t g = 0u; g < kW15Groups; ++g) {
#pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                wv[c][g][q] = *reinterpret_cast<const uint4*>(wp + c * kW15WaveK + g * 64u + q * 8u);
            }
        }
    }
#pragma unroll
    for (uint32_t c = 0u; c < 2u; ++c) {
#pragma unroll
        for (uint32_t g = 0u; g < kW15Groups; ++g) {
#pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                xv[c][g][q] = tok_ok ? *reinterpret_cast<const uint4*>(xp + c * kW15WaveK + g * 64u + q * 8u)
                                     : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    v8f32 acc0 = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32 acc1 = acc0;
#pragma unroll
    for (uint32_t g = 0u; g < kW15Groups; ++g) {
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) acc0 = wmma_bf16(u4_to_v8bf16(wv[0][g][q]), u4_to_v8bf16(xv[0][g][q]), acc0);
    }
#pragma unroll
    for (uint32_t g = 0u; g < kW15Groups; ++g) {
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) acc1 = wmma_bf16(u4_to_v8bf16(wv[1][g][q]), u4_to_v8bf16(xv[1][g][q]), acc1);
    }
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        s_red[2u * wid][l_idx][h_hlf * 8u + j]      = acc0[j];
        s_red[2u * wid + 1u][l_idx][h_hlf * 8u + j] = acc1[j];
    }
    q4_lds_barrier();

    // ---- logits: w15's split partial (4 waves ascending) then w15's logit (4 splits ascending) ----
    if (tid < m * 16u) {
        const uint32_t t = tid >> 4;
        const uint32_t c = tid & 15u;
        float          p[kW15Splits];
#pragma unroll
        for (uint32_t sp = 0u; sp < kW15Splits; ++sp) {
            float s = s_red[sp * kW15Waves][t][c];
#pragma unroll
            for (uint32_t i = 1u; i < kW15Waves; ++i) s += s_red[sp * kW15Waves + i][t][c];
            p[sp] = s;
        }
        float s = p[0];
#pragma unroll
        for (uint32_t sp = 1u; sp < kW15Splits; ++sp) s += p[sp];
        lg[uint64_t(t) * kTkE + n0 + c] = s;
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");  // this thread's logits stores are device-visible ...
    q4_lds_barrier();                                    // ... for every thread of the WG before the ticket
    if (tid == 0u) {
        const uint32_t prev = __hip_atomic_fetch_add(&done[0], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const bool     last = (prev + 1u == kW15Tiles);
        if (last) __hip_atomic_store(&done[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);  // self-reset
        s_flag = last ? 1u : 0u;
    }
    q4_lds_barrier();
    return s_flag != 0u;  // WG-uniform; false = not the 16th arriver
}

__global__ __launch_bounds__(kP20RtThreads) void k_q4_router_topk_p20(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, float* __restrict__ lg, int32_t* __restrict__ ids,
    float* __restrict__ wts, uint8_t* __restrict__ ws, uint32_t m, uint32_t topk, uint32_t renorm) {
    __shared__ float    s_red[kP20RtChunks][kW15MaxM][16];  // [w15 chunk][token][expert col] = 16 KiB
    __shared__ uint32_t s_flag;
    static_assert(sizeof(s_red) + sizeof(s_flag) <= 32768u, "P20 router LDS footprint");

    if (!router_p20_logits_ticket(x, w, lg, ws, m, s_red, s_flag)) return;  // WG-uniform; not the 16th arriver

    // ---- 16th arriver: exact fast top-k + softmax (E == 256) on 8 waves; agent-scope relaxed atomic logits loads ----
    const uint32_t wid  = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
#pragma unroll 1
    for (uint32_t tt = wid; tt < m; tt += kP20RtWaves) {
        tk_row<true>(lg + uint64_t(tt) * kTkE, ids, wts, tt, lane, topk, renorm);
    }
}

// ---------------------------------------------------------------------------------------------------------
// [P22-W2] k_q4_router_topk_dedup_p22 (MAGNETO_Q4_ROUTER_DEDUP_FUSE_P22, default 1): k_q4_router_topk_p20 + the W4A8 MoE
// `k_exl3_w4a8_moe_dedup_small` bucketing in ONE launch.
//   Router: router_p20_logits_ticket + the P20 tk_row<true> tail, verbatim (same grid 16 x 256, same done[0] ticket of the w15
//   workspace) -> logits / ids / weights 0-bit-diff vs P20 (hence vs w15 / P18) and rows_exact. The only addition inside tk_row
//   is an LDS mirror of every selected id (s_tk[t * topk + k], P = m * topk <= 128 words).
//   Dedup: after one LDS-only barrier the same (16th-arriver) WG runs the dedup_small body verbatim on threads 0..127 (one
//   thread per pair slot, P <= 128; threads 128..255 only take the barriers): ids come from LDS (the values tk_row stored to
//   `ids`), eid = (v >= 0 && v < E) ? v : -1, grouped position / rank / per-expert count over q < P, sorted[pos] = pair,
//   tile leaders -> off[u] = eid, toff[u] = pos | min(cnt - rank, tile) << 16, thread 0 -> counts[0] = U, counts[1] = n_valid.
//   Integer-only, so the written words are bit-identical to dedup_small(ids, E, P, tile) on the same ids.
//   Cross-WG state: NONE beyond P20's own self-resetting done[0] (the dedup runs entirely inside the last arriver). The W4A8 MoE
//   workspace's done[256] header is never read or written. Plain global stores: the stream-ordered MoE launch that consumes the
//   table sees them at kernel end.
// ---------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(kP20RtThreads) void k_q4_router_topk_dedup_p22(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, float* __restrict__ lg, int32_t* __restrict__ ids,
    float* __restrict__ wts, uint8_t* __restrict__ ws, uint32_t m, uint32_t topk, uint32_t renorm,
    uint32_t* __restrict__ d_counts, uint32_t* __restrict__ d_off, uint32_t* __restrict__ d_toff,
    uint32_t* __restrict__ d_sorted, uint32_t E, uint32_t tile) {
    __shared__ float    s_red[kP20RtChunks][kW15MaxM][16];  // 16 KiB (P20)
    __shared__ uint32_t s_flag;
    __shared__ int32_t  s_tk[kQ4RouterDedupP22MaxP];        // top-k ids of the launch, [t * topk + k]
    __shared__ int32_t  s_id[kQ4RouterDedupP22MaxP];        // dedup_small s_id (valid expert id or -1)
    __shared__ uint32_t s_lead[kQ4RouterDedupP22MaxP];      // dedup_small s_lead (indexed by grouped position)
    static_assert(sizeof(s_red) + sizeof(s_flag) + sizeof(s_tk) + sizeof(s_id) + sizeof(s_lead) <= 32768u,
                  "P22 router LDS footprint");
    static_assert(kW15MaxM * 8u == kQ4RouterDedupP22MaxP && kQ4RouterDedupP22MaxP <= kP20RtThreads,
                  "P = m * topk <= 16 * 8 = 128 pairs, one thread per pair");

    if (!router_p20_logits_ticket(x, w, lg, ws, m, s_red, s_flag)) return;  // WG-uniform; not the 16th arriver

    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5;
    const uint32_t lane = tid & 31u;
#pragma unroll 1
    for (uint32_t tt = wid; tt < m; tt += kP20RtWaves) {
        tk_row<true, true>(lg + uint64_t(tt) * kTkE, ids, wts, tt, lane, topk, renorm, s_tk);
    }
    q4_lds_barrier();  // s_tk complete

    // ---- k_exl3_w4a8_moe_dedup_small, verbatim (block 128 -> threads < 128 of this 256-thread WG) ----
    const uint32_t P   = m * topk;
    const bool     own = tid < kQ4RouterDedupP22MaxP;  // the 128 dedup_small threads
    int32_t        eid = -1;
    if (tid < P) {
        const int32_t v = s_tk[tid];
        eid             = (v >= 0 && static_cast<uint32_t>(v) < E) ? v : -1;
    }
    if (own) {
        s_id[tid]   = eid;
        s_lead[tid] = 0u;
    }
    q4_lds_barrier();

    // Grouped position = #valid pairs with a smaller expert id + #earlier pairs of the same expert.
    uint32_t pos = 0u, rank = 0u, cnt_e = 0u;
    if (eid >= 0) {  // implies tid < P <= 128
        for (uint32_t q = 0u; q < P; ++q) {
            const int32_t o = s_id[q];
            pos   += (o >= 0 && o < eid) ? 1u : 0u;
            rank  += (o == eid && q < tid) ? 1u : 0u;
            cnt_e += (o == eid) ? 1u : 0u;
        }
        pos += rank;
        d_sorted[pos] = tid;
        if ((rank % tile) == 0u) s_lead[pos] = 1u;
    }
    q4_lds_barrier();

    if (eid >= 0 && (rank % tile) == 0u) {
        uint32_t u = 0u;
        for (uint32_t q = 0u; q < pos; ++q) u += s_lead[q];
        const uint32_t rem = cnt_e - rank;
        d_off[u]           = static_cast<uint32_t>(eid);
        d_toff[u]          = pos | (((rem < tile) ? rem : tile) << 16);
    }
    if (tid == 0u) {
        uint32_t total = 0u, n_valid = 0u;
        for (uint32_t q = 0u; q < kQ4RouterDedupP22MaxP; ++q) {
            total   += s_lead[q];
            n_valid += (s_id[q] >= 0) ? 1u : 0u;
        }
        d_counts[0] = total;
        d_counts[1] = n_valid;  // #grouped positions (sorted[0 .. n_valid - 1]), consumed by moe_dedup_preq
    }
}

std::atomic<int>      g_router_p20_override{-1};
std::atomic<uint64_t> g_router_p20_launches{0};
std::atomic<int>      g_router_p18_override{-1};
std::atomic<uint64_t> g_router_p18_launches{0};
std::atomic<int>      g_router_exact_fast_override{-1};
std::atomic<int>      g_topk_fast_override{-1};
std::atomic<int>      g_router_topk_fused_override{-1};
std::atomic<int>      g_router_wmma_fused_w15_override{-1};
std::atomic<uint64_t> g_router_wmma_fused_w15_launches{0};
std::atomic<int>      g_router_dedup_p22_override{-1};
std::atomic<uint64_t> g_router_dedup_p22_launches{0};

} // namespace

// ---- [P15-W2] top-k fast knob (independent of MAGNETO_Q4_ROUTER_FAST) ------------------------------------------------
void q4_topk_set_fast_override_for_test(int mode) {
    g_topk_fast_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_topk_fast_enabled() noexcept {
    const int ov = g_topk_fast_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_TOPK_FAST");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

void q4_router_set_wmma_override_for_test(int mode) {
    g_router_wmma_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_router_wmma_enabled() noexcept {
    const int ov = g_router_wmma_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_ROUTER_WMMA");
        return e != nullptr && std::string_view(e) == "1";
    }();
    return enabled;
}

Status launch_q4_router_bf16_wmma(HipStream& stream, const DeviceView& x, const DeviceView& w, const DeviceView& y_f32,
                                  uint32_t m, uint32_t n, uint32_t k, uint32_t split_k) {
    auto err = [](const char* what) {
        return Status::Err(ErrorCode::InvalidArgument, std::string("launch_q4_router_bf16_wmma: ") + what);
    };
    if (m == 0u || m > 16u || n == 0u || (n & 15u) != 0u || n > 4096u || k != kRouterK ||
        (split_k != 4u && split_k != 8u)) {
        return err("unsupported shape (need 1 <= m <= 16, n % 16 == 0, k == 2048, split_k in {4, 8})");
    }
    if (x.size < uint64_t(m) * k * 2u || w.size < uint64_t(n) * k * 2u || y_f32.size < uint64_t(m) * n * 4u) {
        return err("views too small");
    }
    if (((reinterpret_cast<uintptr_t>(x.dev_ptr) | reinterpret_cast<uintptr_t>(w.dev_ptr) |
          reinterpret_cast<uintptr_t>(y_f32.dev_ptr)) &
         15u) != 0u) {
        return err("16B alignment required");
    }
    const auto     st = static_cast<hipStream_t>(stream.native_handle());
    const uint32_t gx = n >> 4;
    if (split_k == 8u) {
        hipLaunchKernelGGL((k_q4_router_bf16_wmma<8u>), dim3(gx), dim3(256), 0, st,
                           static_cast<const uint16_t*>(x.dev_ptr), static_cast<const uint16_t*>(w.dev_ptr),
                           static_cast<float*>(y_f32.dev_ptr), m, n);
    } else {
        hipLaunchKernelGGL((k_q4_router_bf16_wmma<4u>), dim3(gx), dim3(128), 0, st,
                           static_cast<const uint16_t*>(x.dev_ptr), static_cast<const uint16_t*>(w.dev_ptr),
                           static_cast<float*>(y_f32.dev_ptr), m, n);
    }
    return hip_err(hipGetLastError(), "launch_q4_router_bf16_wmma");
}

// ---- [P14-W2] fast SIMT router + fast top-k --------------------------------------------------------------------------
void q4_router_set_fast_override_for_test(int mode) {
    g_router_fast_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_router_fast_enabled() noexcept {
    const int ov = g_router_fast_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_ROUTER_FAST");
        return e != nullptr && std::string_view(e) == "1";
    }();
    return enabled;
}

Status launch_q4_router_bf16_fast(HipStream& stream, const DeviceView& x, const DeviceView& w, const DeviceView& y_f32,
                                  uint32_t m, uint32_t n, uint32_t k) {
    auto err = [](const char* what) {
        return Status::Err(ErrorCode::InvalidArgument, std::string("launch_q4_router_bf16_fast: ") + what);
    };
    if (m == 0u || m > kRfMaxM || n == 0u || (n % kRfExperts) != 0u || n > 65536u || k != kRouterK) {
        return err("unsupported shape (need 1 <= m <= 16, n % 4 == 0, n <= 65536, k == 2048)");
    }
    if (x.dev_ptr == nullptr || w.dev_ptr == nullptr || y_f32.dev_ptr == nullptr) return err("null view");
    if (x.size < uint64_t(m) * k * 2u || w.size < uint64_t(n) * k * 2u || y_f32.size < uint64_t(m) * n * 4u) {
        return err("views too small");
    }
    if (((reinterpret_cast<uintptr_t>(x.dev_ptr) | reinterpret_cast<uintptr_t>(w.dev_ptr)) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(y_f32.dev_ptr) & 3u) != 0u) {
        return err("x / w must be 16 B aligned, y 4 B aligned");
    }
    const auto     st = static_cast<hipStream_t>(stream.native_handle());
    // n / 4 blocks (+ stall-window padding: pure function of n, so HipGraph-invariant).
    const uint32_t gx = detail::moe_grid_avoid_stall(1u, n / kRfExperts, kRfWaves);
    hipLaunchKernelGGL(k_q4_router_bf16_fast, dim3(gx), dim3(kRfThreads), 0, st,
                       static_cast<const uint16_t*>(x.dev_ptr), static_cast<const uint16_t*>(w.dev_ptr),
                       static_cast<float*>(y_f32.dev_ptr), m, n);
    return hip_err(hipGetLastError(), "launch_q4_router_bf16_fast");
}

Status launch_q4_topk_softmax_fast(HipStream& stream, const DeviceView& logits, const DeviceView& topk_ids,
                                   const DeviceView& topk_w, uint32_t num_tokens, uint32_t num_experts, uint32_t topk,
                                   bool norm_topk_prob) {
    auto err = [](const char* what) {
        return Status::Err(ErrorCode::InvalidArgument, std::string("launch_q4_topk_softmax_fast: ") + what);
    };
    if (num_tokens == 0u) return Status::Ok();
    if (num_experts != kTkE) return err("num_experts must be 256");
    if (topk == 0u || topk > 8u) return err("topk must be in [1, 8]");
    if (logits.dev_ptr == nullptr || logits.size < uint64_t(num_tokens) * kTkE * 4u) return err("logits too small");
    if (topk_ids.dev_ptr == nullptr || topk_w.dev_ptr == nullptr ||
        topk_ids.size < uint64_t(num_tokens) * topk * 4u || topk_w.size < uint64_t(num_tokens) * topk * 4u) {
        return err("topk outputs too small");
    }
    const auto     st = static_cast<hipStream_t>(stream.native_handle());
    const uint32_t gx = (num_tokens + kTkWaves - 1u) / kTkWaves;
    hipLaunchKernelGGL(k_q4_topk_softmax_fast, dim3(gx), dim3(kTkWaves * 32u), 0, st,
                       static_cast<const float*>(logits.dev_ptr), static_cast<int32_t*>(topk_ids.dev_ptr),
                       static_cast<float*>(topk_w.dev_ptr), num_tokens, topk, norm_topk_prob ? 1u : 0u);
    return hip_err(hipGetLastError(), "launch_q4_topk_softmax_fast");
}

// ---- [P15-W2] exact-order high-CU router ----------------------------------------------------------------------------
void q4_router_set_exact_fast_override_for_test(int mode) {
    g_router_exact_fast_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_router_exact_fast_enabled() noexcept {
    const int ov = g_router_exact_fast_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_ROUTER_EXACT_FAST");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

Status launch_q4_router_bf16_exact_fast(HipStream& stream, const DeviceView& x, const DeviceView& w,
                                        const DeviceView& y_f32, uint32_t m, uint32_t n, uint32_t k) {
    auto err = [](const char* what) {
        return Status::Err(ErrorCode::InvalidArgument, std::string("launch_q4_router_bf16_exact_fast: ") + what);
    };
    if (m == 0u || m > 16u || n == 0u || (n % kRxExperts) != 0u || n > 65536u || k != kRouterK) {
        return err("unsupported shape (need 1 <= m <= 16, n % 4 == 0, n <= 65536, k == 2048)");
    }
    if (x.dev_ptr == nullptr || w.dev_ptr == nullptr || y_f32.dev_ptr == nullptr) return err("null view");
    if (x.size < uint64_t(m) * k * 2u || w.size < uint64_t(n) * k * 2u || y_f32.size < uint64_t(m) * n * 4u) {
        return err("views too small");
    }
    if (((reinterpret_cast<uintptr_t>(x.dev_ptr) | reinterpret_cast<uintptr_t>(w.dev_ptr)) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(y_f32.dev_ptr) & 3u) != 0u) {
        return err("x / w must be 16 B aligned, y 4 B aligned");
    }
    const auto     st = static_cast<hipStream_t>(stream.native_handle());
    // n / 4 blocks of 8 waves (+ stall-window padding: a pure function of n, HipGraph-invariant).
    const uint32_t gx = detail::moe_grid_avoid_stall(1u, n / kRxExperts, kRxWaves);
    hipLaunchKernelGGL((k_q4_router_bf16_exact_fast<false>), dim3(gx), dim3(kRxThreads), 0, st,
                       static_cast<const uint16_t*>(x.dev_ptr), static_cast<const uint16_t*>(w.dev_ptr),
                       static_cast<float*>(y_f32.dev_ptr), m, n, static_cast<int32_t*>(nullptr),
                       static_cast<float*>(nullptr), 0u, 0u);
    return hip_err(hipGetLastError(), "launch_q4_router_bf16_exact_fast");
}

// ---- [P16-W2] fused exact router + top-k / softmax (ONE launch) -----------------------------------------------------
void q4_router_set_topk_fused_override_for_test(int mode) {
    g_router_topk_fused_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_router_topk_fused_enabled() noexcept {
    const int ov = g_router_topk_fused_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_ROUTER_TOPK_FUSED");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

Status launch_q4_router_topk_bf16_exact(HipStream& stream, const DeviceView& x, const DeviceView& w,
                                        const DeviceView& logits_f32, const DeviceView& topk_ids,
                                        const DeviceView& topk_w, uint32_t m, uint32_t n, uint32_t k, uint32_t topk,
                                        bool norm_topk_prob) {
    auto err = [](const char* what) {
        return Status::Err(ErrorCode::InvalidArgument, std::string("launch_q4_router_topk_bf16_exact: ") + what);
    };
    if (m == 0u || m > 16u || n != kTkE || k != kRouterK || topk == 0u || topk > 8u) {
        return err("unsupported shape (need 1 <= m <= 16, n == 256, k == 2048, 1 <= topk <= 8)");
    }
    if (x.dev_ptr == nullptr || w.dev_ptr == nullptr || logits_f32.dev_ptr == nullptr || topk_ids.dev_ptr == nullptr ||
        topk_w.dev_ptr == nullptr) {
        return err("null view (the logits buffer is required: it is the staging buffer of the in-kernel tail)");
    }
    if (x.size < uint64_t(m) * k * 2u || w.size < uint64_t(n) * k * 2u || logits_f32.size < uint64_t(m) * n * 4u ||
        topk_ids.size < uint64_t(m) * topk * 4u || topk_w.size < uint64_t(m) * topk * 4u) {
        return err("views too small");
    }
    if (((reinterpret_cast<uintptr_t>(x.dev_ptr) | reinterpret_cast<uintptr_t>(w.dev_ptr)) & 15u) != 0u ||
        ((reinterpret_cast<uintptr_t>(logits_f32.dev_ptr) | reinterpret_cast<uintptr_t>(topk_ids.dev_ptr) |
          reinterpret_cast<uintptr_t>(topk_w.dev_ptr)) &
         3u) != 0u) {
        return err("x / w must be 16 B aligned, logits / ids / weights 4 B aligned");
    }
    const auto     st = static_cast<hipStream_t>(stream.native_handle());
    const uint32_t gx = detail::moe_grid_avoid_stall(1u, n / kRxExperts, kRxWaves);
    hipLaunchKernelGGL((k_q4_router_bf16_exact_fast<true>), dim3(gx), dim3(kRxThreads), 0, st,
                       static_cast<const uint16_t*>(x.dev_ptr), static_cast<const uint16_t*>(w.dev_ptr),
                       static_cast<float*>(logits_f32.dev_ptr), m, n, static_cast<int32_t*>(topk_ids.dev_ptr),
                       static_cast<float*>(topk_w.dev_ptr), topk, norm_topk_prob ? 1u : 0u);
    return hip_err(hipGetLastError(), "launch_q4_router_topk_bf16_exact");
}

// ---- [P16-W15] 64-WG fused BF16-WMMA router + top-k (ONE launch, caller-provided per-rank workspace) -----------------
// Prototypes are repeated here so this TU is self-contained; keep them in sync with qwen4_kernels.hpp.
void     q4_router_set_wmma_fused_w15_override_for_test(int mode);
bool     q4_router_wmma_fused_w15_enabled() noexcept;
uint64_t q4_router_wmma_fused_w15_launches_for_test() noexcept;
uint64_t q4_router_wmma_fused_w15_ws_bytes() noexcept;
// [P18-W2] one-ticket twin (MAGNETO_Q4_ROUTER_P18; also what launch_q4_router_topk_bf16_wmma_w15 runs while the knob is on).
void     q4_router_set_p18_override_for_test(int mode);
bool     q4_router_p18_enabled() noexcept;
uint64_t q4_router_p18_launches_for_test() noexcept;
Status   launch_q4_router_topk_p18(HipStream& stream, const DeviceView& x, const DeviceView& w, const DeviceView& lg,
                                   const DeviceView& ids, const DeviceView& wts, const DeviceView& wmma_ws, uint32_t m,
                                   uint32_t n, uint32_t k, uint32_t topk, bool renorm);
Status   launch_q4_router_topk_bf16_wmma_w15(HipStream& stream, const DeviceView& x, const DeviceView& w,
                                             const DeviceView& lg, const DeviceView& ids, const DeviceView& wts,
                                             const DeviceView& wmma_ws, uint32_t m, uint32_t n, uint32_t k,
                                             uint32_t topk, bool renorm);
// [P20-W1] no-split 16-WG twin (MAGNETO_Q4_ROUTER_NO_SPLIT_P20, default 1; what launch_q4_router_topk_bf16_wmma_w15 runs while the
// knob is on and the opt-in P18 knob is off). Same arguments / workspace, 0-bit-diff outputs vs w15.
void     qwen4_router_set_no_split_p20_override_for_test(int mode);
bool     q4_router_no_split_p20_enabled() noexcept;
uint64_t q4_router_no_split_p20_launches_for_test() noexcept;
Status   launch_q4_router_topk_p20(HipStream& stream, const DeviceView& x, const DeviceView& w, const DeviceView& lg,
                                   const DeviceView& ids, const DeviceView& wts, const DeviceView& wmma_ws, uint32_t m,
                                   uint32_t n, uint32_t k, uint32_t topk, bool renorm);

void q4_router_set_wmma_fused_w15_override_for_test(int mode) {
    g_router_wmma_fused_w15_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

// MAGNETO_Q4_ROUTER_WMMA_FUSED_W15 (default 1; "0" disables). Read once per process (HipGraph-invariant).
bool q4_router_wmma_fused_w15_enabled() noexcept {
    const int ov = g_router_wmma_fused_w15_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_ROUTER_WMMA_FUSED_W15");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

uint64_t q4_router_wmma_fused_w15_launches_for_test() noexcept {
    return g_router_wmma_fused_w15_launches.load(std::memory_order_relaxed);
}

// Workspace layout: part_f32[4][16][256] (64 KiB) | done_u32[17] (68 B). Zero it ONCE at startup (self-resetting).
uint64_t q4_router_wmma_fused_w15_ws_bytes() noexcept { return kW15WsBytes; }

// [P18-W2] Shared validation + launch of the w15 kernel (kind 0), its one-ticket twin k_q4_router_topk_p18 (kind 1) or [P20-W1] the
// no-split 16-WG twin k_q4_router_topk_p20 (kind 2). All three share the arguments, the workspace and (bit for bit) the outputs.
namespace {
enum class RouterW15Kind : uint32_t { kW15 = 0u, kP18 = 1u, kP20 = 2u, kP22 = 3u };

// [P22-W2] Device pointers of the W4MoeWs words the fused dedup tail writes (kind == kP22 only).
struct RouterDedupDev {
    uint32_t* counts = nullptr;
    uint32_t* off    = nullptr;
    uint32_t* toff   = nullptr;
    uint32_t* sorted = nullptr;
    uint32_t  E      = 0u;
    uint32_t  tile   = 0u;
};
}  // namespace

static Status launch_router_w15_impl(HipStream& stream, const DeviceView& x, const DeviceView& w, const DeviceView& lg,
                                     const DeviceView& ids, const DeviceView& wts, const DeviceView& wmma_ws, uint32_t m,
                                     uint32_t n, uint32_t k, uint32_t topk, bool renorm, RouterW15Kind kind,
                                     const RouterDedupDev* dd = nullptr) {
    auto err = [](const char* what) {
        return Status::Err(ErrorCode::InvalidArgument, std::string("launch_q4_router_topk_bf16_wmma_w15: ") + what);
    };
    if (m == 0u || m > kW15MaxM || n != kTkE || k != kRouterK || topk == 0u || topk > 8u) {
        return err("unsupported shape (need 1 <= m <= 16, n == 256, k == 2048, 1 <= topk <= 8)");
    }
    if (x.dev_ptr == nullptr || w.dev_ptr == nullptr || lg.dev_ptr == nullptr || ids.dev_ptr == nullptr ||
        wts.dev_ptr == nullptr || wmma_ws.dev_ptr == nullptr) {
        return err("null view (logits are required: they are the staging buffer of the in-kernel tail)");
    }
    if (x.size < uint64_t(m) * k * 2u || w.size < uint64_t(n) * k * 2u || lg.size < uint64_t(m) * n * 4u ||
        ids.size < uint64_t(m) * topk * 4u || wts.size < uint64_t(m) * topk * 4u) {
        return err("views too small");
    }
    if (wmma_ws.size < kW15WsBytes) return err("workspace too small (need q4_router_wmma_fused_w15_ws_bytes())");
    if (((reinterpret_cast<uintptr_t>(x.dev_ptr) | reinterpret_cast<uintptr_t>(w.dev_ptr) |
          reinterpret_cast<uintptr_t>(wmma_ws.dev_ptr)) &
         15u) != 0u ||
        ((reinterpret_cast<uintptr_t>(lg.dev_ptr) | reinterpret_cast<uintptr_t>(ids.dev_ptr) |
          reinterpret_cast<uintptr_t>(wts.dev_ptr)) &
         3u) != 0u) {
        return err("x / w / workspace must be 16 B aligned, logits / ids / weights 4 B aligned");
    }
    const auto st = static_cast<hipStream_t>(stream.native_handle());
    // Exactly 16 x 4 = 64 WGs of 4 waves (256 waves, no stall-window padding: far from 2048 * k +- 64).
    // [P18-W2] MAGNETO_Q4_ROUTER_P18 (opt-in): the one-ticket twin (same arguments, same workspace, 0-bit-diff outputs).
    // [P20-W1] MAGNETO_Q4_ROUTER_NO_SPLIT_P20 (default 1): 16 WGs x 8 waves = 128 waves, one ticket, no split-K partials.
    const bool use_p18 = kind == RouterW15Kind::kP18;
    const bool use_p20 = kind == RouterW15Kind::kP20;
    const bool use_p22 = kind == RouterW15Kind::kP22;
    if (use_p22 && dd == nullptr) return err("internal: P22 launch without dedup pointers");
    if (use_p22) {
        // [P22-W2] P20 grid / block / workspace + the dedup tail (the caller validated the W4MoeWs side).
        hipLaunchKernelGGL(k_q4_router_topk_dedup_p22, dim3(kW15Tiles), dim3(kP20RtThreads), 0, st,
                           static_cast<const uint16_t*>(x.dev_ptr), static_cast<const uint16_t*>(w.dev_ptr),
                           static_cast<float*>(lg.dev_ptr), static_cast<int32_t*>(ids.dev_ptr),
                           static_cast<float*>(wts.dev_ptr), static_cast<uint8_t*>(wmma_ws.dev_ptr), m, topk,
                           renorm ? 1u : 0u, dd->counts, dd->off, dd->toff, dd->sorted, dd->E, dd->tile);
    } else if (use_p20) {
        hipLaunchKernelGGL(k_q4_router_topk_p20, dim3(kW15Tiles), dim3(kP20RtThreads), 0, st,
                           static_cast<const uint16_t*>(x.dev_ptr), static_cast<const uint16_t*>(w.dev_ptr),
                           static_cast<float*>(lg.dev_ptr), static_cast<int32_t*>(ids.dev_ptr),
                           static_cast<float*>(wts.dev_ptr), static_cast<uint8_t*>(wmma_ws.dev_ptr), m, topk,
                           renorm ? 1u : 0u);
    } else if (use_p18) {
        hipLaunchKernelGGL(k_q4_router_topk_p18, dim3(kW15Tiles, kW15Splits), dim3(kW15Threads), 0, st,
                           static_cast<const uint16_t*>(x.dev_ptr), static_cast<const uint16_t*>(w.dev_ptr),
                           static_cast<float*>(lg.dev_ptr), static_cast<int32_t*>(ids.dev_ptr),
                           static_cast<float*>(wts.dev_ptr), static_cast<uint8_t*>(wmma_ws.dev_ptr), m, topk,
                           renorm ? 1u : 0u);
    } else {
        hipLaunchKernelGGL(k_q4_router_topk_bf16_wmma_w15, dim3(kW15Tiles, kW15Splits), dim3(kW15Threads), 0, st,
                           static_cast<const uint16_t*>(x.dev_ptr), static_cast<const uint16_t*>(w.dev_ptr),
                           static_cast<float*>(lg.dev_ptr), static_cast<int32_t*>(ids.dev_ptr),
                           static_cast<float*>(wts.dev_ptr), static_cast<uint8_t*>(wmma_ws.dev_ptr), m, topk,
                           renorm ? 1u : 0u);
    }
    const Status s = hip_err(hipGetLastError(), "launch_q4_router_topk_bf16_wmma_w15");
    if (s.ok()) {
        g_router_wmma_fused_w15_launches.fetch_add(1u, std::memory_order_relaxed);
        if (use_p18) g_router_p18_launches.fetch_add(1u, std::memory_order_relaxed);
        if (use_p20) g_router_p20_launches.fetch_add(1u, std::memory_order_relaxed);
        if (use_p22) g_router_dedup_p22_launches.fetch_add(1u, std::memory_order_relaxed);
    }
    return s;
}

// Precedence (a pure function of the cached knobs: HipGraph-invariant): the opt-in P18 twin when explicitly enabled, else the
// [P20-W1] no-split twin (default on), else the w15 kernel. All three are 0-bit-diff, so the choice never changes the outputs.
Status launch_q4_router_topk_bf16_wmma_w15(HipStream& stream, const DeviceView& x, const DeviceView& w,
                                           const DeviceView& lg, const DeviceView& ids, const DeviceView& wts,
                                           const DeviceView& wmma_ws, uint32_t m, uint32_t n, uint32_t k,
                                           uint32_t topk, bool renorm) {
    const RouterW15Kind kind = q4_router_p18_enabled()            ? RouterW15Kind::kP18
                               : q4_router_no_split_p20_enabled() ? RouterW15Kind::kP20
                                                                  : RouterW15Kind::kW15;
    return launch_router_w15_impl(stream, x, w, lg, ids, wts, wmma_ws, m, n, k, topk, renorm, kind);
}

Status launch_q4_router_topk_p18(HipStream& stream, const DeviceView& x, const DeviceView& w, const DeviceView& lg,
                                 const DeviceView& ids, const DeviceView& wts, const DeviceView& wmma_ws, uint32_t m,
                                 uint32_t n, uint32_t k, uint32_t topk, bool renorm) {
    return launch_router_w15_impl(stream, x, w, lg, ids, wts, wmma_ws, m, n, k, topk, renorm, RouterW15Kind::kP18);
}

// [P20-W1] Explicit no-split launch (independent of the knobs; validation, workspace and counters as the w15 launcher).
Status launch_q4_router_topk_p20(HipStream& stream, const DeviceView& x, const DeviceView& w, const DeviceView& lg,
                                 const DeviceView& ids, const DeviceView& wts, const DeviceView& wmma_ws, uint32_t m,
                                 uint32_t n, uint32_t k, uint32_t topk, bool renorm) {
    return launch_router_w15_impl(stream, x, w, lg, ids, wts, wmma_ws, m, n, k, topk, renorm, RouterW15Kind::kP20);
}

void qwen4_router_set_no_split_p20_override_for_test(int mode) {
    g_router_p20_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

// MAGNETO_Q4_ROUTER_NO_SPLIT_P20 (default 1; "0" disables). Read once per process (HipGraph-invariant); the override wins.
bool q4_router_no_split_p20_enabled() noexcept {
    const int ov = g_router_p20_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_ROUTER_NO_SPLIT_P20");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

uint64_t q4_router_no_split_p20_launches_for_test() noexcept {
    return g_router_p20_launches.load(std::memory_order_relaxed);
}

void q4_router_set_p18_override_for_test(int mode) {
    g_router_p18_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

// MAGNETO_Q4_ROUTER_P18 (default 0 after P18 A/B; "1" enables). Read once per process (HipGraph-invariant); the override wins.
bool q4_router_p18_enabled() noexcept {
    const int ov = g_router_p18_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_ROUTER_P18");
        return e != nullptr && std::string_view(e) == "1";
    }();
    return enabled;
}

uint64_t q4_router_p18_launches_for_test() noexcept { return g_router_p18_launches.load(std::memory_order_relaxed); }

// ---- [P22-W2] MAGNETO_Q4_ROUTER_DEDUP_FUSE_P22: router + top-k + W4A8 MoE dedup bucketing (contract: qwen4_router.hpp) ----
void qwen4_router_set_dedup_fuse_p22_override_for_test(int mode) {
    g_router_dedup_p22_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

// Default 1; "0" disables. Read once per process (HipGraph-invariant); the override wins.
bool q4_router_dedup_fuse_p22_enabled() noexcept {
    const int ov = g_router_dedup_p22_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_ROUTER_DEDUP_FUSE_P22");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

uint64_t q4_router_dedup_fuse_p22_launches_for_test() noexcept {
    return g_router_dedup_p22_launches.load(std::memory_order_relaxed);
}

void q4_router_reset_dedup_fuse_p22_launches_for_test() noexcept {
    g_router_dedup_p22_launches.store(0u, std::memory_order_relaxed);
}

Status launch_q4_router_topk_dedup_p22(HipStream& stream, const DeviceView& x, const DeviceView& w, const DeviceView& lg,
                                       const DeviceView& ids, const DeviceView& wts, const DeviceView& router_ws, uint32_t m,
                                       uint32_t n, uint32_t k, uint32_t topk, bool renorm, const Q4RouterDedupP22Moe& moe,
                                       bool* out_dedup_done) {
    if (out_dedup_done != nullptr) *out_dedup_done = false;
    // Fusion predicate: pure function of host shapes / pointers and the cached knob (HipGraph-invariant). Router-side
    // arguments are validated by the shared impl (identical rules for the fused and the unfused launch).
    const uint64_t               P   = uint64_t(m) * topk;
    const uint32_t               Pc  = static_cast<uint32_t>(P < kQ4RouterDedupP22MaxP ? P : kQ4RouterDedupP22MaxP);
    const Q4RouterDedupP22Layout L   = q4_router_dedup_p22_layout(n, moe.n, Pc);  // E = n (one router column per expert)
    const uintptr_t              mws = reinterpret_cast<uintptr_t>(moe.ws.dev_ptr);
    const bool fuse = out_dedup_done != nullptr && q4_router_dedup_fuse_p22_enabled() && m >= 2u && m <= kQ4RouterDedupP22MaxM &&
                      n == kTkE && k == kRouterK && topk >= 1u && topk <= 8u && P <= kQ4RouterDedupP22MaxP &&
                      moe.ws.dev_ptr != nullptr && (mws & 3u) == 0u && moe.n != 0u && (moe.n & 127u) == 0u &&
                      q4_router_dedup_p22_tile_ok(moe.tile) && moe.ws.size >= L.end;
    if (!fuse) {
        // Unfused: exactly what Qwen4Graph::router_and_topk launches today (w15 dispatch: P18 / P20 / w15 by knob).
        return launch_q4_router_topk_bf16_wmma_w15(stream, x, w, lg, ids, wts, router_ws, m, n, k, topk, renorm);
    }
    auto* const          base = static_cast<uint8_t*>(moe.ws.dev_ptr);
    const RouterDedupDev dd{reinterpret_cast<uint32_t*>(base + L.counts), reinterpret_cast<uint32_t*>(base + L.off),
                            reinterpret_cast<uint32_t*>(base + L.toff),   reinterpret_cast<uint32_t*>(base + L.sorted),
                            n,                                            moe.tile};
    const Status s = launch_router_w15_impl(stream, x, w, lg, ids, wts, router_ws, m, n, k, topk, renorm, RouterW15Kind::kP22,
                                            &dd);
    if (s.ok()) *out_dedup_done = true;
    return s;
}

// ============================================================================
// [SubFrame] 1-Term FP16 WMMA 64x256x32 + Wave32 DPP Top-8 Prefill Router
// (MAGNETO_Q4_PF_ROUTER_WMMA=1, opt-in default OFF, bypassed when strict or M < 64)
// ============================================================================
namespace {

std::atomic<int>      g_pf_router_wmma_override{-1};
std::atomic<uint64_t> g_pf_router_wmma_launches{0u};

constexpr int kPfRtBM      = 64;
constexpr int kPfRtBN      = 256;
constexpr int kPfRtEpiRows = 16;
constexpr int kPfRtLogLd   = kPfRtBN + 4;  // 260 (4-float pad avoids bank conflicts)

typedef _Float16 v8f16_rt __attribute__((ext_vector_type(8)));

__device__ __forceinline__ int pf_rt_swiz32_c8(int r, int c8) { return r * 32 + ((c8 ^ (r & 3)) * 8); }

__device__ __forceinline__ uint16_t pf_rt_f32_to_f16_bits(float v) {
    const float    clamped = fminf(fmaxf(v, -65504.0f), 65504.0f);
    const _Float16 h       = static_cast<_Float16>(clamped);
    return __builtin_bit_cast(uint16_t, h);
}

// Scalar-only BF16x8 -> FP16x8 conversion (zero ext_vector_type element bit-cast inside #pragma unroll).
__device__ __forceinline__ uint4 pf_rt_bf16x8_to_f16x8_u4(uint4 b) {
    const uint32_t w0 = static_cast<uint32_t>(pf_rt_f32_to_f16_bits(__uint_as_float((b.x & 0xFFFFu) << 16))) |
                        (static_cast<uint32_t>(pf_rt_f32_to_f16_bits(__uint_as_float(b.x & 0xFFFF0000u))) << 16);
    const uint32_t w1 = static_cast<uint32_t>(pf_rt_f32_to_f16_bits(__uint_as_float((b.y & 0xFFFFu) << 16))) |
                        (static_cast<uint32_t>(pf_rt_f32_to_f16_bits(__uint_as_float(b.y & 0xFFFF0000u))) << 16);
    const uint32_t w2 = static_cast<uint32_t>(pf_rt_f32_to_f16_bits(__uint_as_float((b.z & 0xFFFFu) << 16))) |
                        (static_cast<uint32_t>(pf_rt_f32_to_f16_bits(__uint_as_float(b.z & 0xFFFF0000u))) << 16);
    const uint32_t w3 = static_cast<uint32_t>(pf_rt_f32_to_f16_bits(__uint_as_float((b.w & 0xFFFFu) << 16))) |
                        (static_cast<uint32_t>(pf_rt_f32_to_f16_bits(__uint_as_float(b.w & 0xFFFF0000u))) << 16);
    return make_uint4(w0, w1, w2, w3);
}

__device__ __forceinline__ v8f32 pf_rt_wmma_f16(v8f16_rt a, v8f16_rt b, v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ void pf_rt_wave_argmax_f32(float& bv, int& bi) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    auto step = [&](auto xchg) {
        const float ov = __uint_as_float(xchg(__float_as_uint(bv)));
        const int   oi = static_cast<int>(xchg(static_cast<uint32_t>(bi)));
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    };
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0xb1, 0xf, 0xf, true)); });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0x4e, 0xf, 0xf, true)); });
    step([](uint32_t u) {
        return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, false));
    });
    step([](uint32_t u) {
        return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, false));
    });
    step([](uint32_t u) {
        return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
    });
#else
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        const float ov = __shfl_xor(bv, mask, 32);
        const int   oi = __shfl_xor(bi, mask, 32);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
#endif
}

__device__ __forceinline__ float pf_rt_wave_sum_f32(float v) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    auto step = [&](auto xchg) { v += __uint_as_float(xchg(__float_as_uint(v))); };
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0xb1, 0xf, 0xf, true)); });
    step([](uint32_t u) { return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(u, 0x4e, 0xf, 0xf, true)); });
    step([](uint32_t u) {
        return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, false));
    });
    step([](uint32_t u) {
        return static_cast<uint32_t>(__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, false));
    });
    step([](uint32_t u) {
        return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
    });
#else
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor(v, mask, 32);
#endif
    return v;
}

__device__ __forceinline__ float pf_rt_wave_max_f32(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v = fmaxf(v, __shfl_xor(v, mask, 32));
    return v;
}

__global__ __launch_bounds__(256) void k_q4_pf_router_f16_wmma_64x256(const uint16_t* __restrict__ x,
                                                                      const uint16_t* __restrict__ w,
                                                                      int32_t* __restrict__ ids,
                                                                      float* __restrict__ wts, uint32_t m,
                                                                      uint32_t topk, uint32_t renorm) {
    const int m0  = static_cast<int>(blockIdx.y) * kPfRtBM;
    const int rem = static_cast<int>(m) - m0;
    const int cnt = rem < kPfRtBM ? rem : kPfRtBM;
    if (cnt <= 0) return;  // block-uniform (handles stall-avoidance padding blocks cleanly)

    union StageMem {
        struct {
            uint16_t xs[kPfRtBM * 32];  // 4,096 B
            uint16_t ws[kPfRtBN * 32];  // 16,384 B
        } k;
        float slog[kPfRtEpiRows][kPfRtLogLd];  // 16,640 B (< 20 KiB total!)
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;
    static_assert(sizeof(StageMem) <= 24576u, "PF FP16 WMMA router stays <= 24 KiB LDS (2+ WGs/CU)");

    const int tid   = static_cast<int>(threadIdx.x);
    const int wave  = tid >> 5;
    const int lane  = tid & 31;
    const int wr    = wave >> 2;  // 0..1 (rows 0..31 / 32..63)
    const int wc    = wave & 3;   // 0..3 (expert cols 0..63 / 64..127 / 128..191 / 192..255)
    const int h     = lane >> 4;  // 0..1
    const int c     = lane & 15;  // 0..15
    const int r0    = tid >> 2;   // 0..63
    const int c8    = tid & 3;    // 0..3 (each thread loads 8 elems = 16 B along K=32)
    const int steps = static_cast<int>(kRouterK / 32u);

    const int    r0_c = r0 < (cnt - 1) ? r0 : (cnt - 1);
    const uint4* xsrc = reinterpret_cast<const uint4*>(
                            x + static_cast<uint64_t>(m0 + r0_c) * kRouterK) +
                        c8;

    v8f32 acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    uint4 rx{};
    uint4 rw[4];
    auto fetch = [&](int step) __attribute__((always_inline)) {
        const int koff = step * 32 + c8 * 8;
        rx             = xsrc[step * 4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint16_t* wp = w + static_cast<uint64_t>(r0 + 64 * q) * kRouterK + koff;
            rw[q]              = *reinterpret_cast<const uint4*>(wp);
        }
    };
    auto stash = [&]() __attribute__((always_inline)) {
        *reinterpret_cast<uint4*>(sm.k.xs + pf_rt_swiz32_c8(r0, c8)) = pf_rt_bf16x8_to_f16x8_u4(rx);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            *reinterpret_cast<uint4*>(sm.k.ws + pf_rt_swiz32_c8(r0 + 64 * q, c8)) = pf_rt_bf16x8_to_f16x8_u4(rw[q]);
        }
    };

    const int arow = wr * 32 + c;
    const int bcol = wc * 64 + c;
    fetch(0);
    stash();
    q4_lds_barrier();

#pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        if (step + 1 < steps) fetch(step + 1);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int      kc = ks * 2 + h;
            const v8f16_rt a0 = *reinterpret_cast<const v8f16_rt*>(sm.k.xs + pf_rt_swiz32_c8(arow, kc));
            const v8f16_rt a1 = *reinterpret_cast<const v8f16_rt*>(sm.k.xs + pf_rt_swiz32_c8(arow + 16, kc));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const v8f16_rt b0 = *reinterpret_cast<const v8f16_rt*>(sm.k.ws + pf_rt_swiz32_c8(bcol + 16 * j, kc));
                acc[0][j]         = pf_rt_wmma_f16(a0, b0, acc[0][j]);
                acc[1][j]         = pf_rt_wmma_f16(a1, b0, acc[1][j]);
            }
        }
        if (step + 1 < steps) {
            q4_lds_barrier();
            stash();
            q4_lds_barrier();
        }
    }

    // 4-pass epilogue (16 rows per pass, 2 rows per wave): wave32 DPP top-k + softmax.
    auto select_16 = [&](int rp) __attribute__((always_inline)) {
#pragma unroll 1
        for (int p = 0; p < 2; ++p) {
            const int rloc = wave + 8 * p;
            if (rp + rloc >= cnt) continue;
            const uint64_t grow = static_cast<uint64_t>(m0 + rp + rloc);
            float v0 = sm.slog[rloc][lane];
            float v1 = sm.slog[rloc][lane + 32];
            float v2 = sm.slog[rloc][lane + 64];
            float v3 = sm.slog[rloc][lane + 96];
            float v4 = sm.slog[rloc][lane + 128];
            float v5 = sm.slog[rloc][lane + 160];
            float v6 = sm.slog[rloc][lane + 192];
            float v7 = sm.slog[rloc][lane + 224];

            // Compute full softmax denominator only if renorm == 0 (when renorm != 0, Z cancels out).
            float full_denom = 1.0f;
            float max_all    = 0.0f;
            if (renorm == 0u) {
                float lm = fmaxf(fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)), fmaxf(fmaxf(v4, v5), fmaxf(v6, v7)));
                max_all  = pf_rt_wave_max_f32(lm);
                const float ls = expf(v0 - max_all) + expf(v1 - max_all) + expf(v2 - max_all) + expf(v3 - max_all) +
                                 expf(v4 - max_all) + expf(v5 - max_all) + expf(v6 - max_all) + expf(v7 - max_all);
                full_denom = pf_rt_wave_sum_f32(ls);
            }

            float my_v = -__builtin_inff();
            int   my_i = 0;
#pragma unroll 1
            for (int k = 0; k < static_cast<int>(topk); ++k) {
                float bv = v0;
                int   bi = lane;
                auto  upd = [&](float val, int idx) __attribute__((always_inline)) {
                    if (val > bv || (val == bv && idx < bi)) {
                        bv = val;
                        bi = idx;
                    }
                };
                upd(v1, lane + 32);
                upd(v2, lane + 64);
                upd(v3, lane + 96);
                upd(v4, lane + 128);
                upd(v5, lane + 160);
                upd(v6, lane + 192);
                upd(v7, lane + 224);
                pf_rt_wave_argmax_f32(bv, bi);
                if (lane == k) {
                    my_v = bv;
                    my_i = bi;
                }
                if (lane == bi) v0 = -__builtin_inff();
                if (lane + 32 == bi) v1 = -__builtin_inff();
                if (lane + 64 == bi) v2 = -__builtin_inff();
                if (lane + 96 == bi) v3 = -__builtin_inff();
                if (lane + 128 == bi) v4 = -__builtin_inff();
                if (lane + 160 == bi) v5 = -__builtin_inff();
                if (lane + 192 == bi) v6 = -__builtin_inff();
                if (lane + 224 == bi) v7 = -__builtin_inff();
            }

            if (renorm != 0u) {
                const float top0  = __shfl(my_v, 0, 32);
                const float my_ex = (lane < static_cast<int>(topk)) ? expf(my_v - top0) : 0.0f;
                const float total = pf_rt_wave_sum_f32(my_ex);
                if (lane < static_cast<int>(topk)) {
                    ids[grow * topk + lane] = static_cast<int32_t>(my_i);
                    wts[grow * topk + lane] = my_ex / total;
                }
            } else {
                if (lane < static_cast<int>(topk)) {
                    ids[grow * topk + lane] = static_cast<int32_t>(my_i);
                    wts[grow * topk + lane] = expf(my_v - max_all) / full_denom;
                }
            }
        }
    };

    auto run_pass = [&](int tw, int rp, const v8f32 (&row_acc)[4]) __attribute__((always_inline)) {
        if (rp >= cnt) return;
        q4_lds_barrier();
        if (wr == tw) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = wc * 64 + 16 * j + c;
                // Copy ext_vector_type elements to scalar floats before LDS store (Clang 20 hygiene).
                const float a0 = row_acc[j][0];
                const float a1 = row_acc[j][1];
                const float a2 = row_acc[j][2];
                const float a3 = row_acc[j][3];
                const float a4 = row_acc[j][4];
                const float a5 = row_acc[j][5];
                const float a6 = row_acc[j][6];
                const float a7 = row_acc[j][7];
                sm.slog[8 * h + 0][col] = a0;
                sm.slog[8 * h + 1][col] = a1;
                sm.slog[8 * h + 2][col] = a2;
                sm.slog[8 * h + 3][col] = a3;
                sm.slog[8 * h + 4][col] = a4;
                sm.slog[8 * h + 5][col] = a5;
                sm.slog[8 * h + 6][col] = a6;
                sm.slog[8 * h + 7][col] = a7;
            }
        }
        q4_lds_barrier();
        select_16(rp);
    };

    run_pass(0, 0, acc[0]);
    run_pass(0, 16, acc[1]);
    run_pass(1, 32, acc[0]);
    run_pass(1, 48, acc[1]);
}

uint32_t pf_rt_avoid_stall(uint32_t gy) noexcept {
    // 8 waves/WG: avoid 2048*k +- 64 waves (ROCm/TheRock#8634).
    const uint32_t waves = gy * 8u;
    const uint32_t rem   = waves & 2047u;
    if (waves >= 1984u && (rem <= 64u || rem >= 1984u)) {
        return gy + 16u;  // +128 waves -> cleanly outside the +-64 band; padding blocks exit at cnt <= 0
    }
    return gy;
}

}  // namespace

bool q4_pf_router_wmma_enabled() noexcept {
    const int ov = g_pf_router_wmma_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_PF_ROUTER_WMMA");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return enabled;
}

void qwen4_router_set_pf_wmma_override_for_test(int mode) noexcept {
    g_pf_router_wmma_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

int qwen4_router_get_pf_wmma_override_for_test() noexcept {
    return g_pf_router_wmma_override.load(std::memory_order_relaxed);
}

uint64_t q4_pf_router_wmma_launches_for_test() noexcept {
    return g_pf_router_wmma_launches.load(std::memory_order_relaxed);
}

void q4_pf_router_wmma_reset_launches_for_test() noexcept {
    g_pf_router_wmma_launches.store(0u, std::memory_order_relaxed);
}

bool q4_pf_router_wmma_supported(uint32_t m, uint32_t n, uint32_t k, uint32_t topk, bool rows_exact) noexcept {
    return q4_pf_router_wmma_enabled() && !rows_exact && m >= kQ4PfRouterWmmaMinM && n == kTkE && k == kRouterK &&
           topk >= 1u && topk <= 8u;
}

Status launch_q4_pf_router_f16_wmma(HipStream& stream, const DeviceView& x, const DeviceView& w,
                                    const DeviceView& ids, const DeviceView& wts, uint32_t m, uint32_t n, uint32_t k,
                                    uint32_t topk, bool renorm) {
    auto err = [](const char* what) {
        return Status::Err(ErrorCode::InvalidArgument, std::string("launch_q4_pf_router_f16_wmma: ") + what);
    };
    if (m < kQ4PfRouterWmmaMinM || n != kTkE || k != kRouterK || topk == 0u || topk > 8u) {
        return err("unsupported shape (need m >= 64, n == 256, k == 2048, 1 <= topk <= 8)");
    }
    if (x.dev_ptr == nullptr || w.dev_ptr == nullptr || ids.dev_ptr == nullptr || wts.dev_ptr == nullptr) {
        return err("null view");
    }
    if (x.size < uint64_t(m) * k * 2u || w.size < uint64_t(n) * k * 2u || ids.size < uint64_t(m) * topk * 4u ||
        wts.size < uint64_t(m) * topk * 4u) {
        return err("views too small");
    }
    if (((reinterpret_cast<uintptr_t>(x.dev_ptr) | reinterpret_cast<uintptr_t>(w.dev_ptr)) & 15u) != 0u ||
        ((reinterpret_cast<uintptr_t>(ids.dev_ptr) | reinterpret_cast<uintptr_t>(wts.dev_ptr)) & 3u) != 0u) {
        return err("x / w must be 16 B aligned, ids / wts 4 B aligned");
    }
    const uint32_t    gy = pf_rt_avoid_stall((m + static_cast<uint32_t>(kPfRtBM) - 1u) / static_cast<uint32_t>(kPfRtBM));
    const hipStream_t st = static_cast<hipStream_t>(stream.native_handle());
    hipLaunchKernelGGL(k_q4_pf_router_f16_wmma_64x256, dim3(1u, gy, 1u), dim3(256u), 0, st,
                       static_cast<const uint16_t*>(x.dev_ptr), static_cast<const uint16_t*>(w.dev_ptr),
                       static_cast<int32_t*>(ids.dev_ptr), static_cast<float*>(wts.dev_ptr), m, topk,
                       renorm ? 1u : 0u);
    const Status s = hip_err(hipGetLastError(), "launch_q4_pf_router_f16_wmma");
    if (s.ok()) g_pf_router_wmma_launches.fetch_add(1u, std::memory_order_relaxed);
    return s;
}

} // namespace magneto::qwen4
