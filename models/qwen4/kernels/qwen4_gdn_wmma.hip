// models/qwen4/kernels/qwen4_gdn_wmma.hip — Qwen4 GDN chunk-64 WY prefill (Class F; fast-math TU: `*_wmma*.hip`).
//
//   k_gdn_chunk_prep : pass 1, grid (chunk slots, nv), 256 thr, one chunk per block:
//                        L = -beta_i (k_i . k_j) e^{G_i - G_j} (j < i), P = (q_i . k_j) e^{G_i - G_j} (j <= i)
//                          [k_gdn_chunk_prep_opt defaults to exact FP32 L (4x4 register tiles) + wmma3 P
//                           (MAGNETO_Q4_GDN_PREP_WMMA3_P=0: exact FP32 for both; MAGNETO_Q4_GDN_PREP_WMMA_P=1:
//                           single-BF16 WMMA P; MAGNETO_Q4_GDN_PREP_WMMA_LP=1: experimental wmma3 L / P) --
//                           (I - L)^-1 amplifies L error, so L is never quantized on the default path; re-run the
//                           G0-Q chunk-vs-recurrent gate with each setting]
//                        Gs = inclusive prefix sum of g: one wave32 __shfl_up scan (chunk_gates, 1 barrier)
//                        A = (I - L)^-1                              [FP32 SIMT, one thread per column, registers]
//                        W = A (beta e^G k),  U = A (beta v)          [WMMA]       -> workspace W, U, P (F32)
//   k_gdn_chunk_scan : pass 2, grid (nv * 8, seq slots), 256 thr: a block owns S[:, 16 v columns] (F32, registers;
//                      its (hi, lo) BF16 split is published transposed in LDS each chunk) and sweeps the chunks of its
//                      sequence:
//                        v' = U - W S,  o = e^G (Q S) + P v',  S = S e^{G_last} + (k e^{G_last - G})^T v'
//                      All matmuls are WMMA; the state S, gates, A, and every accumulation stay FP32.
//
// MAGNETO_Q4_GDN_FAST_PREFILL (default 6; ignored -> 0 whenever a legacy FP16 / FP16_RC / PREP_* selection is set):
//   6: (default) prep_opt<9> + scan<7>: prep<9> computes L_raw = K K^T and P_raw = Q K^T on pow2-scaled (hi, lo) FP16
//      3-term WMMA (~2^-22 operand error) over the 10 lower-triangular tiles, A = (I - L)^-1 in exact FP32 and W / U on
//      the exact wmma3 (F32 workspace, as mode 0); scan<7> = scan<6> with the output-only P v' also on single-pass
//      pow2-scaled FP16 WMMA (W S and the state update stay exact wmma3).
//   5: prep_opt<9> + scan<6> (as 4 for the scan: P v' on exact wmma3).
//   4: prep_opt<0> (exact FP32 L / P / A, F32 W / U / P workspace, no prep quantization) + scan<6>: exact F32
//      W / U / P operands, W S / (k e^{..})^T v' / P v' on accurate (hi, lo) wmma3, only Q S on single-pass pow2-scaled
//      FP16 WMMA (S stays FP32). Same F32 workspace as mode 0.
//   0: the exact path above (prep_opt<0> + scan<0>, F32 W/U/P = 1280 B per (token, v-head)).
//   1: prep_opt<8>: L in EXACT FP32 (4x4 micro-tiles) and A = (I - L)^-1 in EXACT FP32 (never quantized); P = Q K^T,
//      W = A (beta e^G k), U = A (beta v) on single-pass per-row x per-column power-of-two-scaled FP16 WMMA (FP32
//      accumulation); W/U/P stored as compact per-(token, head)-row-scaled FP16 (652 B instead of 1280 B per
//      (token, v-head); layout detail::gdn::gdn_compact_layout) + scan<3>: the same wmma3 math as scan<0> on the
//      exactly dequantized W/U/P.
//   2: prep_opt<8> + scan<4>: Q S, W S, P v', (k e^{..})^T v' on single-pass pow2-scaled FP16 WMMA; S stays FP32.
//   3: prep_opt<8> + scan<5> (opt-in): the cancellation-sensitive W S (v' = U - W S) and the state update
//      (k e^{..})^T v' stay on accurate (hi, lo) BF16 wmma3 (exactly dequantized W / v'); only the output-only products
//      Q S and P v' use single-pass pow2-scaled FP16 WMMA. S stays FP32 (LDS holds both the BF16 and FP16 tile sets).
//   Phase 9D MAGNETO_Q4_GDN_FP16_RC (still available, unchanged): rc=1 quantized L itself (prep_opt<6> runs L_raw on
//   wmma_f16_rc; (I - L)^-1 amplifies that error), rc=2 used single-rounding BF16 P (prep_opt<7>), rc=3 kept the exact
//   prep; ALL three ran the FP16 scan<2> (v' = U - W S cancellation on FP16 operands), the shared KL21 floor.
//
// Numerics: every FP32 WMMA operand x is split into (hi, lo) BF16 (hi = RNE(x), lo = RNE(x - hi)) and a product
// a * b is accumulated as ah*bh + ah*bl + al*bh (`v_wmma_f32_16x16x16_bf16`, FP32 accumulation): relative operand
// error ~2^-16, so the kernel pair stays within the rel_l2 gates against the exact recurrent step.
//
// Operand layout (gfx12 wave32 16x16x16): A lane l = row l & 15, K elements 8 (l >> 4) .. +8; B lane l = column
// l & 15, same K elements; accumulator lane l = column l & 15, rows 8 (l >> 4) .. +8.
//
// Masking rules (the workspace is NOT initialized past what pass 1 writes): fragments are zero-filled by SELECT
// (never multiply-by-zero) for rows >= n; WMMA is only skipped on wave-uniform conditions, stores are masked per lane.
// Zero spills: every v8f32 array is fully unrolled with compile-time indices; barriers are LDS-only.

#include "qwen4_gdn_internal.hpp"
#include "qwen4_gdn.hpp"
#include "qwen4_gdn_wmma.hpp"

#include "common.cuh"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>

namespace magneto::qwen4 {
namespace {

using kernels::bf_pack2;
using kernels::f2bf_rne;

typedef float    v8f32 __attribute__((ext_vector_type(8)));
typedef __bf16   v8bf16 __attribute__((ext_vector_type(8)));
typedef _Float16 v8f16 __attribute__((ext_vector_type(8)));

constexpr uint32_t kD        = detail::gdn::kHeadDim;  // 128
constexpr uint32_t kC        = detail::gdn::kChunk;    // 64
constexpr uint32_t kKS       = kD + 4u;                // padded F32 row stride of a [64][128] LDS tile (528 B)
constexpr uint32_t kAS       = kC + 4u;                // padded F32 row stride of the [64][64] A / L tile (272 B)
constexpr uint32_t kScanV    = 16u;                    // v columns per scan block
constexpr uint32_t kScanTile = kD / kScanV;            // 8 v tiles per head

__device__ __forceinline__ void q4_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// [P16-W8] Compiler-only memory fence (no instruction): global / LDS loads can neither be hoisted above nor sunk below it.
__device__ __forceinline__ void gdn_compiler_fence() { asm volatile("" ::: "memory"); }

__device__ __forceinline__ v8f32 wmma_bf16(v8bf16 a, v8bf16 b, v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ v8f32 wmma_f16(v8f16 a, v8f16 b, v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ float wave32_amax8(v8f32 x) {
    float mx = 0.0f;
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) mx = fmaxf(mx, fabsf(x[e]));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
    return mx;
}

// Per-row (for WMMA A, row = l&15) or per-column (for WMMA B, col = l&15) amax across both k-halves (l vs l^16).
__device__ __forceinline__ float row_amax8(v8f32 x) {
    float mx = 0.0f;
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) mx = fmaxf(mx, fabsf(x[e]));
    return fmaxf(mx, __shfl_xor(mx, 16, 32));
}

__device__ __forceinline__ void f16_tile_scale(float amax, float& inv_s, float& sc) {
    if (amax > 0.0f) {
        inv_s = 16384.0f / amax;
        sc    = amax * (1.0f / 16384.0f);
    } else {
        inv_s = 0.0f;
        sc    = 0.0f;
    }
}

__device__ __forceinline__ v8f16 f32_to_f16_scale(v8f32 x, float inv_s) {
    v8f16 r;
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const float v = fminf(fmaxf(x[e] * inv_s, -65504.0f), 65504.0f);
        r[e]          = static_cast<_Float16>(v);
    }
    return r;
}

__device__ __forceinline__ v8f32 wmma_f16_a_scaled_b_tile(v8f32 a, v8f16 b_f16, float b_sc, v8f32 c) {
    if (b_sc == 0.0f) return c;
    const float ma = wave32_amax8(a);
    if (ma == 0.0f) return c;
    float ia, sa;
    f16_tile_scale(ma, ia, sa);
    const v8f32 p = wmma_f16(f32_to_f16_scale(a, ia), b_f16, v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
    const float s = sa * b_sc;
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) c[e] = fmaf(p[e], s, c[e]);
    return c;
}

// Branchless per-row A scale x per-column B scale FP16 WMMA (never skips wave-divergently before __shfl).
__device__ __forceinline__ v8f32 wmma_f16_rc(v8f32 a, v8f16 b_f16, float b_sc_col, uint32_t hh, v8f32 c) {
    float ia, sa;
    f16_tile_scale(row_amax8(a), ia, sa);
    const v8f32 p = wmma_f16(f32_to_f16_scale(a, ia), b_f16, v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const float sa_row = __shfl(sa, static_cast<int>(hh * 8u + e), 32);
        c[e]               = fmaf(p[e], sa_row * b_sc_col, c[e]);
    }
    return c;
}

struct HL {
    v8bf16 hi;
    v8bf16 lo;
};

// hi = RNE_bf16(x), lo = RNE_bf16(x - hi); the conversion is integer bit math so fast-math cannot fold x - hi.
__device__ __forceinline__ HL split_hl(v8f32 x) {
    uint32_t hp[4];
    uint32_t lp[4];
#pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const float    x0 = x[2u * p], x1 = x[2u * p + 1u];
        const uint32_t h0 = f2bf_rne(x0), h1 = f2bf_rne(x1);
        hp[p]             = h0 | (h1 << 16);
        lp[p]             = bf_pack2(x0 - __uint_as_float(h0 << 16), x1 - __uint_as_float(h1 << 16));
    }
    HL r;
    r.hi = __builtin_bit_cast(v8bf16, make_uint4(hp[0], hp[1], hp[2], hp[3]));
    r.lo = __builtin_bit_cast(v8bf16, make_uint4(lp[0], lp[1], lp[2], lp[3]));
    return r;
}

// c += a * b with (hi, lo) operands: ah*bh + ah*bl + al*bh.
__device__ __forceinline__ v8f32 wmma3(v8f32 c, const HL& a, const HL& b) {
    c = wmma_bf16(a.hi, b.hi, c);
    c = wmma_bf16(a.hi, b.lo, c);
    return wmma_bf16(a.lo, b.hi, c);
}

__device__ __forceinline__ v8f32 zero8() {
    v8f32 r;
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) r[e] = 0.0f;
    return r;
}

// 8 consecutive F32 (16 B aligned) -> fragment registers.
__device__ __forceinline__ v8f32 load8(const float* p) {
    const float4 a = *reinterpret_cast<const float4*>(p);
    const float4 b = *reinterpret_cast<const float4*>(p + 4);
    v8f32        r;
    r[0] = a.x;
    r[1] = a.y;
    r[2] = a.z;
    r[3] = a.w;
    r[4] = b.x;
    r[5] = b.y;
    r[6] = b.z;
    r[7] = b.w;
    return r;
}

// ---- MAGNETO_Q4_GDN_FAST_PREFILL helpers (power-of-two FP16 scaling; exact dequantization) ----
//
// inv_s = 2^(141 - e), sc = 2^(e - 141) for amax = m * 2^(e - 127): amax * inv_s = m * 2^14 in [16384, 32768) (never
// overflows FP16, no clamp needed), and half * sc is EXACT in FP32. Rows with amax < 2^-112 (biased e < 15, incl. 0,
// FTZ denormals) are zero rows (inv_s = sc = 0: never 16384 / tiny = inf -> 0 * inf = NaN). Non-finite amax
// (e == 255) propagates: inv_s = 1, sc = amax.
__device__ __forceinline__ void f16_pow2_scale(float amax, float& inv_s, float& sc) {
    const uint32_t e  = (__float_as_uint(amax) >> 23) & 0xFFu;
    const bool     ok = e >= 15u && e < 255u;
    inv_s             = ok ? __uint_as_float((268u - e) << 23) : (e == 255u ? 1.0f : 0.0f);
    sc                = ok ? __uint_as_float((e - 14u) << 23) : (e == 255u ? amax : 0.0f);
}

__device__ __forceinline__ v8f16 f32_to_f16_pow2(v8f32 x, float inv_s) {
    v8f16 r;
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) r[e] = static_cast<_Float16>(x[e] * inv_s);
    return r;
}

__device__ __forceinline__ uint16_t f16_bits(float x) { return __builtin_bit_cast(uint16_t, static_cast<_Float16>(x)); }

__device__ __forceinline__ float h2f(uint32_t bits) {
    return static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(bits)));
}

// 8 packed halves (16 B) * sc -> F32 fragment (exact for a power-of-two sc).
__device__ __forceinline__ v8f32 h8_to_f32(uint4 raw, float sc) {
    const v8f16 hv = __builtin_bit_cast(v8f16, raw);
    v8f32       r;
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) r[e] = static_cast<float>(hv[e]) * sc;
    return r;
}

// Per-row (A, 16-K slice) x per-column (B) power-of-two FP16 WMMA (zero-row safe variant of wmma_f16_rc).
__device__ __forceinline__ v8f32 wmma_f16_rc_p2(v8f32 a, v8f16 b_f16, float b_sc_col, uint32_t hh, v8f32 c) {
    float ia, sa;
    f16_pow2_scale(row_amax8(a), ia, sa);
    const v8f32 p = wmma_f16(f32_to_f16_pow2(a, ia), b_f16, zero8());
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const float sa_row = __shfl(sa, static_cast<int>(hh * 8u + e), 32);
        c[e]               = fmaf(p[e], sa_row * b_sc_col, c[e]);
    }
    return c;
}

// Accumulator-layout row max: x[k] holds row 8 hh + k of column (lane & 15). Butterfly reduce-scatter over the 16
// lanes of the half (xor 8 / 4 / 2 / 1, 8 shuffles instead of 32): lane l returns max over the 16 columns of |x[k]|
// for k = (l >> 1) & 7 (lanes l and l ^ 1 agree). Must be called by all 32 lanes.
__device__ __forceinline__ float rows8_amax16(v8f32 x, uint32_t lane) {
    const bool s3 = (lane & 8u) != 0u, s2 = (lane & 4u) != 0u, s1 = (lane & 2u) != 0u;
    float      b[4];
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const float keep = fabsf(s3 ? x[4u + j] : x[j]);
        const float send = fabsf(s3 ? x[j] : x[4u + j]);
        b[j]             = fmaxf(keep, __shfl_xor(send, 8, 32));
    }
    float c[2];
#pragma unroll
    for (uint32_t j = 0u; j < 2u; ++j) {
        const float keep = s2 ? b[2u + j] : b[j];
        const float send = s2 ? b[j] : b[2u + j];
        c[j]             = fmaxf(keep, __shfl_xor(send, 4, 32));
    }
    const float d = fmaxf(s1 ? c[1] : c[0], __shfl_xor(s1 ? c[0] : c[1], 2, 32));
    return fmaxf(d, __shfl_xor(d, 1, 32));
}

// Raw (not yet converted) scan A-operand registers: Q rows as 8 F32 bit patterns (a, b) or W rows as 8 halves (a).
struct XRaw {
    uint4 a;
    uint4 b;
};

__device__ __forceinline__ v8f32 xraw_f32(const XRaw& x) {
    v8f32 r;
    r[0] = __uint_as_float(x.a.x);
    r[1] = __uint_as_float(x.a.y);
    r[2] = __uint_as_float(x.a.z);
    r[3] = __uint_as_float(x.a.w);
    r[4] = __uint_as_float(x.b.x);
    r[5] = __uint_as_float(x.b.y);
    r[6] = __uint_as_float(x.b.z);
    r[7] = __uint_as_float(x.b.w);
    return r;
}

typedef uint32_t v8u32 __attribute__((ext_vector_type(8)));

// [T, nv] scalar index and [T, nv, 128] row base of chunk-relative row i (chunk starts at token tc).
__device__ __forceinline__ uint64_t ri(uint32_t tc, uint32_t i, uint32_t nv, uint32_t h) {
    return uint64_t(tc + i) * nv + h;
}
__device__ __forceinline__ uint64_t rb(uint32_t tc, uint32_t i, uint32_t nv, uint32_t h) {
    return ri(tc, i, nv, h) * kD;
}

// A linear chunk index g enumerates the chunks of all sequences in order (sequence s has ceil(len_s / 64) chunks);
// the grid is a fixed upper bound and blocks past the device-side total exit immediately (HipGraph-safe).
__device__ __forceinline__ bool locate_chunk(const int32_t* __restrict__ cu, uint32_t num_seqs, uint32_t g,
                                             uint32_t& c0, uint32_t& n) {
    uint32_t acc = 0u;
    for (uint32_t s = 0u; s < num_seqs; ++s) {
        const int32_t  t0  = cu[s];
        const int32_t  t1  = cu[s + 1u];
        const uint32_t len = t1 > t0 ? static_cast<uint32_t>(t1 - t0) : 0u;
        const uint32_t cs  = (len + kC - 1u) / kC;
        if (g < acc + cs) {
            const uint32_t off = (g - acc) * kC;
            c0 = static_cast<uint32_t>(t0) + off;
            n  = (len - off) < kC ? (len - off) : kC;
            return true;
        }
        acc += cs;
    }
    return false;
}

// Sub-chunk sentinel: tok_end == kNoSubChunk selects the whole-batch path (identical to the pre-10A-4 behaviour).
constexpr uint32_t kNoSubChunk = 0xFFFFFFFFu;

// Sub-chunk variant of locate_chunk for num_seqs == 1: chunk g of the token range
// [cu[0] + tok_begin, min(cu[1], cu[0] + tok_end)). Returns the GLOBAL chunk start c0 (for q/k/v/beta/g) and the
// global token `ws_base` = cu[0] + tok_begin that maps to workspace row 0 (W/U/P are sub-chunk-local).
__device__ __forceinline__ bool locate_chunk_sub(const int32_t* __restrict__ cu, uint32_t g, uint32_t tok_begin,
                                                 uint32_t tok_end, uint32_t& c0, uint32_t& n, uint32_t& ws_base) {
    const int32_t seq_t0 = cu[0];
    const int32_t seq_t1 = cu[1];
    const int32_t st0    = seq_t0 + static_cast<int32_t>(tok_begin);
    const int32_t lim    = seq_t0 + static_cast<int32_t>(tok_end);
    const int32_t st1    = lim < seq_t1 ? lim : seq_t1;
    ws_base              = static_cast<uint32_t>(st0);
    if (st1 <= st0) return false;
    const uint32_t len = static_cast<uint32_t>(st1 - st0);
    const uint32_t off = g * kC;
    if (off >= len) return false;
    c0 = static_cast<uint32_t>(st0) + off;
    n  = (len - off) < kC ? (len - off) : kC;
    return true;
}

// Inclusive prefix sum of the 64 chunk gates on ONE full wave (two 32-element segments, wave32 __shfl_up
// Hillis-Steele, 5 steps, both segments interleaved): lane l holds x0 = g of row l and x1 = g of row 32 + l (0 past n).
// The upper segment is offset by the lower segment's total (= Gs[31] exactly), so Gs[32] = Gs[31] + g[32] exactly as
// in the serial scan; the tree order elsewhere changes the FP32 sum by O(log2 64) roundings (|dG| <~ 1e-6 relative).
// Writes Gs[0..63] (0 past n). No barrier inside; must be called by all 32 lanes of one wave (shuffles).
__device__ __forceinline__ void gates_scan_wave(float x0, float x1, float* Gs, uint32_t n, uint32_t lane) {
#pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1) {
        const float u0 = __shfl_up(x0, d, 32);
        const float u1 = __shfl_up(x1, d, 32);
        if (lane >= d) {
            x0 += u0;
            x1 += u1;
        }
    }
    const float tot0 = __shfl(x0, 31, 32);
    Gs[lane]       = lane < n ? x0 : 0.0f;
    Gs[32u + lane] = lane + 32u < n ? x1 + tot0 : 0.0f;
}

// Gs[i] = inclusive cumulative log decay of the chunk (0 past n), computed by wave 0 (gates_scan_wave); Bs[i] = beta
// (skipped if Bs == nullptr), loaded by threads 32..95 (waves 1, 2) in parallel. Requires blockDim.x >= 96 (every
// caller runs 256 threads). Exactly ONE barrier, executed uniformly by every thread: Gs / Bs (and every LDS write the
// caller issued before the call) are visible to the whole block on return. Callers that sweep several chunks (the
// scan uses gates_scan_wave directly with prefetched gates) must have finished all Gs reads of the previous chunk
// before a barrier that precedes this call's Gs writes.
__device__ __forceinline__ void chunk_gates(const float* __restrict__ g, const float* __restrict__ beta, float* Gs,
                                            float* Bs, uint32_t tc, uint32_t n, uint32_t nv, uint32_t h,
                                            uint32_t tid) {
    const uint32_t lane = tid & 31u;
    if (tid < 32u) {  // wave 0 (all 32 lanes)
        const float x0 = lane < n ? g[ri(tc, lane, nv, h)] : 0.0f;
        const float x1 = lane + 32u < n ? g[ri(tc, lane + 32u, nv, h)] : 0.0f;
        gates_scan_wave(x0, x1, Gs, n, lane);
    } else if (Bs != nullptr && tid < 32u + kC) {
        const uint32_t i = tid - 32u;
        Bs[i]            = i < n ? beta[ri(tc, i, nv, h)] : 0.0f;
    }
    q4_lds_barrier();
}

// Stage rows [0, n) of a [T, nv, 128] F32 tensor chunk into a padded [64][kKS] LDS tile (rows >= n zeroed).
// When kSwizzle == true, float4 columns d4 are XOR-swizzled by (row >> 2) & 7 to eliminate 8-way LDS bank conflicts.
template <bool kSwizzle = false>
__device__ __forceinline__ void stage_rows(const float* __restrict__ src, float* dst, uint32_t tc, uint32_t n,
                                           uint32_t nv, uint32_t h, uint32_t tid) {
    for (uint32_t idx = tid; idx < kC * (kD / 4u); idx += 256u) {
        const uint32_t i       = idx >> 5, d4 = idx & 31u;
        const uint32_t d4_phys = kSwizzle ? (d4 ^ ((i >> 2) & 7u)) : d4;
        float4         val     = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (i < n) val = *reinterpret_cast<const float4*>(src + rb(tc, i, nv, h) + d4 * 4u);
        *reinterpret_cast<float4*>(dst + i * kKS + d4_phys * 4u) = val;
    }
}

// out[i][16 w + (l & 15)] = sum_j A[i][j] sc[j] X[j][16 w + (l & 15)] for the chunk rows i < n (X = Ks tile, rows >= n
// are zero; A is lower triangular so the k-step ks only feeds row tiles ti >= ks). Wave w owns d-tile w.
// kW7 ([P16-W7], !kFp16 only): the A fragment of row tile ti + 1 is loaded and split before the wmma3 of tile ti (same
// ascending-ks / ti accumulation per acc[ti] -> bit-identical, +1 HL pair of transient VGPRs).
template <bool kSwizzle = false, bool kFp16 = false, bool kW7 = false>
__device__ __forceinline__ void apply_A(const float* __restrict__ Am, const float* __restrict__ Ks,
                                        const float* __restrict__ sc, float* __restrict__ out, uint32_t tc,
                                        uint32_t n, uint32_t nv, uint32_t h, uint32_t w, uint32_t lane) {
    const uint32_t r16 = lane & 15u, hh = lane >> 4;
    const uint32_t dc  = w * 16u + r16;
    v8f32          acc[4];
#pragma unroll
    for (uint32_t ti = 0u; ti < 4u; ++ti) acc[ti] = zero8();
#pragma unroll
    for (uint32_t ks = 0u; ks < 4u; ++ks) {
        if (ks * 16u < n) {  // wave-uniform
            v8f32 bv;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t j   = ks * 16u + hh * 8u + e;
                const uint32_t col = kSwizzle ? ((((dc >> 2) ^ ((j >> 2) & 7u)) << 2) | (dc & 3u)) : dc;
                bv[e]              = sc[j] * Ks[j * kKS + col];
            }
            if constexpr (kFp16) {
                const float mb = wave32_amax8(bv);
                if (mb > 0.0f) {
                    float ib, sb;
                    f16_tile_scale(mb, ib, sb);
                    const v8f16 bf = f32_to_f16_scale(bv, ib);
#pragma unroll
                    for (uint32_t ti = 0u; ti < 4u; ++ti) {
                        if (ti >= ks && ti * 16u < n) {
                            const v8f32 av = load8(Am + (ti * 16u + r16) * kAS + ks * 16u + hh * 8u);
                            acc[ti]        = wmma_f16_a_scaled_b_tile(av, bf, sb, acc[ti]);
                        }
                    }
                }
            } else if constexpr (kW7) {
                const HL bh = split_hl(bv);
                // Tile ti = ks always runs (ks * 16 < n by the enclosing test); n is monotone in ti.
                HL ah_cur = split_hl(load8(Am + (ks * 16u + r16) * kAS + ks * 16u + hh * 8u));
#pragma unroll
                for (uint32_t ti = 0u; ti < 4u; ++ti) {
                    if (ti >= ks && ti * 16u < n) {  // wave-uniform
                        HL ah_nxt = ah_cur;
                        if (ti + 1u < 4u && (ti + 1u) * 16u < n) {  // wave-uniform
                            ah_nxt = split_hl(load8(Am + ((ti + 1u) * 16u + r16) * kAS + ks * 16u + hh * 8u));
                        }
                        acc[ti] = wmma3(acc[ti], ah_cur, bh);
                        ah_cur  = ah_nxt;
                    }
                }
            } else {
                const HL bh = split_hl(bv);
#pragma unroll
                for (uint32_t ti = 0u; ti < 4u; ++ti) {
                    if (ti >= ks && ti * 16u < n) {
                        const HL ah = split_hl(load8(Am + (ti * 16u + r16) * kAS + ks * 16u + hh * 8u));
                        acc[ti]     = wmma3(acc[ti], ah, bh);
                    }
                }
            }
        }
    }
#pragma unroll
    for (uint32_t ti = 0u; ti < 4u; ++ti) {
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) {
            const uint32_t i = ti * 16u + hh * 8u + v;
            if (i < n) out[rb(tc, i, nv, h) + dc] = acc[ti][v];
        }
    }
}

template <bool kSwizzle = false>
__device__ __forceinline__ void apply_A_rc(const float* __restrict__ Am, const float* __restrict__ Ks,
                                           const float* __restrict__ sc, float* __restrict__ out, uint32_t tc,
                                           uint32_t n, uint32_t nv, uint32_t h, uint32_t w, uint32_t lane) {
    const uint32_t r16 = lane & 15u, hh = lane >> 4;
    const uint32_t dc  = w * 16u + r16;
    v8f32          acc[4];
#pragma unroll
    for (uint32_t ti = 0u; ti < 4u; ++ti) acc[ti] = zero8();
#pragma unroll
    for (uint32_t ks = 0u; ks < 4u; ++ks) {
        if (ks * 16u < n) {
            v8f32 bv;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t j   = ks * 16u + hh * 8u + e;
                const uint32_t col = kSwizzle ? ((((dc >> 2) ^ ((j >> 2) & 7u)) << 2) | (dc & 3u)) : dc;
                bv[e]              = sc[j] * Ks[j * kKS + col];
            }
            float ib, sb;
            f16_tile_scale(row_amax8(bv), ib, sb);
            const v8f16 bf = f32_to_f16_scale(bv, ib);
#pragma unroll
            for (uint32_t ti = 0u; ti < 4u; ++ti) {
                if (ti >= ks && ti * 16u < n) {
                    const v8f32 av = load8(Am + (ti * 16u + r16) * kAS + ks * 16u + hh * 8u);
                    acc[ti]        = wmma_f16_rc(av, bf, sb, hh, acc[ti]);
                }
            }
        }
    }
#pragma unroll
    for (uint32_t ti = 0u; ti < 4u; ++ti) {
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) {
            const uint32_t i = ti * 16u + hh * 8u + v;
            if (i < n) out[rb(tc, i, nv, h) + dc] = acc[ti][v];
        }
    }
}

// Fast-prefill (kMode 8) W / U: out[i][d] = sum_j A[i][j] sc[j] X[j][d] on per-row x per-column power-of-two FP16
// WMMA (FP32 accumulation; A = (I - L)^-1 itself is exact FP32 in LDS), stored as compact per-head-row-scaled FP16:
//   (1) wave w computes d-tile w of every row (as apply_A_rc);
//   (2) per-row |max| over this wave's 16 columns (rows8_amax16) -> ds_max_u32 into rm[64] (non-negative F32 bits are
//       ordered as uint; rm zeroed by the caller before an earlier barrier) -> ONE barrier (executed by all threads);
//   (3) each lane quantizes its accumulators with the row's pow2 scale; thread i < n writes the row scale.
// Every half of rows < n (all 128 columns: 8 waves x 16) and every scale of rows < n is written (NaN-poison safe).
template <bool kSwizzle>
__device__ __forceinline__ void apply_A_rc_h(const float* __restrict__ Am, const float* __restrict__ Ks,
                                             const float* __restrict__ sc, uint16_t* __restrict__ outh,
                                             float* __restrict__ outs, uint32_t* rm, uint32_t tc, uint32_t n,
                                             uint32_t nv, uint32_t h, uint32_t w, uint32_t lane, uint32_t tid) {
    const uint32_t r16 = lane & 15u, hh = lane >> 4;
    const uint32_t dc  = w * 16u + r16;
    v8f32          acc[4];
#pragma unroll
    for (uint32_t ti = 0u; ti < 4u; ++ti) acc[ti] = zero8();
#pragma unroll
    for (uint32_t ks = 0u; ks < 4u; ++ks) {
        if (ks * 16u < n) {  // wave-uniform
            v8f32 bv;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t j   = ks * 16u + hh * 8u + e;
                const uint32_t col = kSwizzle ? ((((dc >> 2) ^ ((j >> 2) & 7u)) << 2) | (dc & 3u)) : dc;
                bv[e]              = sc[j] * Ks[j * kKS + col];
            }
            float ib, sb;
            f16_pow2_scale(row_amax8(bv), ib, sb);
            const v8f16 bf = f32_to_f16_pow2(bv, ib);
#pragma unroll
            for (uint32_t ti = 0u; ti < 4u; ++ti) {
                if (ti >= ks && ti * 16u < n) {
                    const v8f32 av = load8(Am + (ti * 16u + r16) * kAS + ks * 16u + hh * 8u);
                    acc[ti]        = wmma_f16_rc_p2(av, bf, sb, hh, acc[ti]);
                }
            }
        }
    }
#pragma unroll
    for (uint32_t ti = 0u; ti < 4u; ++ti) {
        if (ti * 16u < n) {  // wave-uniform (rows >= n are exact zeros: A rows >= n are 0)
            const float m = rows8_amax16(acc[ti], lane);
            if ((lane & 1u) == 0u) atomicMax(rm + ti * 16u + hh * 8u + ((lane >> 1) & 7u), __float_as_uint(m));
        }
    }
    q4_lds_barrier();  // row maxima of all 8 d-tiles visible
#pragma unroll
    for (uint32_t ti = 0u; ti < 4u; ++ti) {
        if (ti * 16u < n) {
            const v8f32 mx = load8(reinterpret_cast<const float*>(rm) + ti * 16u + hh * 8u);
#pragma unroll
            for (uint32_t v = 0u; v < 8u; ++v) {
                const uint32_t i = ti * 16u + hh * 8u + v;
                float          inv, s;
                f16_pow2_scale(mx[v], inv, s);
                if (i < n) outh[rb(tc, i, nv, h) + dc] = f16_bits(acc[ti][v] * inv);
            }
        }
    }
    if (tid < n) {
        float inv, s;
        f16_pow2_scale(__uint_as_float(rm[tid]), inv, s);
        outs[ri(tc, tid, nv, h)] = s;
    }
}

// grid (chunk slots, nv), block 256 (8 waves). LDS ~52 KB.
__global__ __launch_bounds__(256) void k_gdn_chunk_prep(const float* __restrict__ q, const float* __restrict__ k,
                                                        const float* __restrict__ v, const float* __restrict__ beta,
                                                        const float* __restrict__ g,
                                                        const int32_t* __restrict__ cu_seqlens, uint32_t num_seqs,
                                                        uint32_t nv, float* __restrict__ Wbase, float* __restrict__ Ubase,
                                                        float* __restrict__ Pbase, uint32_t tok_begin = 0u,
                                                        uint32_t tok_end = kNoSubChunk) {
    __shared__ __attribute__((aligned(16))) float Ks[kC * kKS];  // K (then V) tile, padded rows
    __shared__ __attribute__((aligned(16))) float Am[kC * kAS];  // L -> A = (I - L)^-1 (lower triangular, rest 0)
    __shared__ float Ls[3u * 256u];                              // saved off-diagonal L blocks: L_{2,1}, L_{3,1}, L_{3,2}
    __shared__ float Ts[3u * 256u];                              // temporary block products for 16x16 inversion
    __shared__ float Gs[kC];
    __shared__ float Bs[kC];
    __shared__ float Cs[kC];  // beta * exp(G)

    uint32_t tc = 0u, n = 0u, ws_base = 0u;
    if (tok_end == kNoSubChunk) {
        if (!locate_chunk(cu_seqlens, num_seqs, blockIdx.x, tc, n)) return;  // uniform over the block
    } else if (!locate_chunk_sub(cu_seqlens, blockIdx.x, tok_begin, tok_end, tc, n, ws_base)) {
        return;  // uniform
    }
    // q/k/v/beta/g stay indexed by global token tc; W/U/P are sub-chunk-local (see k_gdn_chunk_prep_opt).
    float* __restrict__ Wout = Wbase - uint64_t(ws_base) * nv * kD;
    float* __restrict__ Uout = Ubase - uint64_t(ws_base) * nv * kD;
    float* __restrict__ Pout = Pbase - uint64_t(ws_base) * nv * kC;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t w    = tid >> 5;
    const uint32_t h    = blockIdx.y;

    stage_rows(k, Ks, tc, n, nv, h, tid);
    chunk_gates(g, beta, Gs, Bs, tc, n, nv, h, tid);  // barrier inside: Ks, Gs, Bs visible
    if (tid < kC) Cs[tid] = tid < n ? Bs[tid] * expf(Gs[tid]) : 0.0f;
    for (uint32_t idx = tid; idx < kC * kAS; idx += 256u) Am[idx] = 0.0f;
    q4_lds_barrier();

    // (1) L_raw = K K^T and P_raw = Q K^T in EXACT FP32 (4x4 register tiles, ascending-d fmaf chain): the (I - L)^-1
    //     amplifies any error in L, so L must not carry WMMA quantization. 16x16 threads, thread (ty, tx) owns
    //     rows 4 ty..4 ty + 3 x cols 4 tx..4 tx + 3; tiles strictly above the diagonal (tx > ty) are never used.
    {
        const uint32_t ty = tid >> 4, tx = tid & 15u;
        const uint32_t i0 = ty * 4u, j0 = tx * 4u;
        if (tx <= ty && i0 < n) {
            float accL[4][4], accP[4][4];
#pragma unroll
            for (uint32_t a = 0u; a < 4u; ++a) {
#pragma unroll
                for (uint32_t b = 0u; b < 4u; ++b) {
                    accL[a][b] = 0.0f;
                    accP[a][b] = 0.0f;
                }
            }
            for (uint32_t d4 = 0u; d4 < kD / 4u; ++d4) {
                float4 ak[4], aq[4], bk[4];
#pragma unroll
                for (uint32_t a = 0u; a < 4u; ++a) {
                    ak[a] = *reinterpret_cast<const float4*>(Ks + (i0 + a) * kKS + d4 * 4u);
                    aq[a] = (i0 + a < n) ? *reinterpret_cast<const float4*>(q + rb(tc, i0 + a, nv, h) + d4 * 4u)
                                         : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    bk[a] = *reinterpret_cast<const float4*>(Ks + (j0 + a) * kKS + d4 * 4u);
                }
#pragma unroll
                for (uint32_t a = 0u; a < 4u; ++a) {
#pragma unroll
                    for (uint32_t b = 0u; b < 4u; ++b) {
                        accL[a][b] = fmaf(ak[a].x, bk[b].x, accL[a][b]);
                        accL[a][b] = fmaf(ak[a].y, bk[b].y, accL[a][b]);
                        accL[a][b] = fmaf(ak[a].z, bk[b].z, accL[a][b]);
                        accL[a][b] = fmaf(ak[a].w, bk[b].w, accL[a][b]);
                        accP[a][b] = fmaf(aq[a].x, bk[b].x, accP[a][b]);
                        accP[a][b] = fmaf(aq[a].y, bk[b].y, accP[a][b]);
                        accP[a][b] = fmaf(aq[a].z, bk[b].z, accP[a][b]);
                        accP[a][b] = fmaf(aq[a].w, bk[b].w, accP[a][b]);
                    }
                }
            }
#pragma unroll
            for (uint32_t a = 0u; a < 4u; ++a) {
                const uint32_t i = i0 + a;
#pragma unroll
                for (uint32_t b = 0u; b < 4u; ++b) {
                    const uint32_t j  = j0 + b;
                    const float    ex = expf((j <= i) ? Gs[i] - Gs[j] : 0.0f);
                    if (i < n && j < i) Am[i * kAS + j] = -(Bs[i] * accL[a][b]) * ex;
                    if (i < n) Pout[ri(tc, i, nv, h) * kC + j] = (j <= i) ? accP[a][b] * ex : 0.0f;
                }
            }
        } else if (tx > ty && i0 < n) {
            // Upper triangle of Pout: k_gdn_chunk_scan loads full 16x16 diagonal tiles and the workspace is NaN-poisoned.
#pragma unroll
            for (uint32_t a = 0u; a < 4u; ++a) {
                if (i0 + a < n) {
#pragma unroll
                    for (uint32_t b = 0u; b < 4u; ++b) Pout[ri(tc, i0 + a, nv, h) * kC + j0 + b] = 0.0f;
                }
            }
        }
    }
    q4_lds_barrier();  // L complete in Am

    // (2) A = (I - L)^-1 via 4x4 block (16x16) triangular solve (35 barriers instead of 124, parallel off-diag GEMMs):
    //     Stage 2.0: waves 0..3 invert the four diagonal 16x16 blocks A_{b,b} in parallel.
    for (uint32_t i = 2u; i < 16u; ++i) {
        float      nv0 = 0.0f;
        const bool on  = (w < 4u) && (lane < i);
        if (on) {
            const uint32_t b  = w * 16u;
            const uint32_t r  = b + i;
            const uint32_t c  = b + lane;
            float          a  = Am[r * kAS + c];
            for (uint32_t k = lane + 1u; k < i; ++k) {
                a = fmaf(Am[r * kAS + (b + k)], Am[(b + k) * kAS + c], a);
            }
            nv0 = a;
        }
        q4_lds_barrier();
        if (on) Am[(w * 16u + i) * kAS + (w * 16u + lane)] = nv0;
        q4_lds_barrier();
    }
    if (tid < n) Am[tid * kAS + tid] = 1.0f;
    // Save L_{2,1}, L_{3,1}, L_{3,2} before Step 2a overwrites (2,1) and (3,2).
    {
        const uint32_t br = tid >> 4;
        const uint32_t bc = tid & 15u;
        Ls[0u * 256u + tid] = Am[(32u + br) * kAS + (16u + bc)];  // L_{2,1}
        Ls[1u * 256u + tid] = Am[(48u + br) * kAS + (16u + bc)];  // L_{3,1}
        Ls[2u * 256u + tid] = Am[(48u + br) * kAS + (32u + bc)];  // L_{3,2}
    }
    q4_lds_barrier();

    // Off-diagonal solve helpers: C[br, bc] = sum_k X[br, k] * Y[k, bc].
    auto mul_blk_am = [&](uint32_t px, uint32_t qx, uint32_t py, uint32_t qy, uint32_t br, uint32_t bc) {
        float s = 0.0f;
        const uint32_t r = px * 16u + br, cx = qx * 16u, ry = py * 16u, c = qy * 16u + bc;
#pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) s = fmaf(Am[r * kAS + (cx + k)], Am[(ry + k) * kAS + c], s);
        return s;
    };
    auto mul_ls_am = [&](uint32_t l_idx, uint32_t py, uint32_t qy, uint32_t br, uint32_t bc) {
        float s = 0.0f;
        const uint32_t ry = py * 16u, c = qy * 16u + bc;
#pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) s = fmaf(Ls[l_idx * 256u + br * 16u + k], Am[(ry + k) * kAS + c], s);
        return s;
    };
    auto mul_am_ts = [&](uint32_t px, uint32_t qx, uint32_t t_idx, uint32_t br, uint32_t bc) {
        float s = 0.0f;
        const uint32_t r = px * 16u + br, cx = qx * 16u;
#pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) s = fmaf(Am[r * kAS + (cx + k)], Ts[t_idx * 256u + k * 16u + bc], s);
        return s;
    };

    {
        const uint32_t br = tid >> 4;
        const uint32_t bc = tid & 15u;
        // Step 2a: (1,0), (2,1), (3,2)
        if (n > 16u) Ts[0u * 256u + tid] = mul_blk_am(1u, 0u, 0u, 0u, br, bc);
        if (n > 32u) Ts[1u * 256u + tid] = mul_blk_am(2u, 1u, 1u, 1u, br, bc);
        if (n > 48u) Ts[2u * 256u + tid] = mul_blk_am(3u, 2u, 2u, 2u, br, bc);
        q4_lds_barrier();
        if (16u + br < n) Am[(16u + br) * kAS + (0u + bc)]  = mul_am_ts(1u, 1u, 0u, br, bc);
        if (32u + br < n) Am[(32u + br) * kAS + (16u + bc)] = mul_am_ts(2u, 2u, 1u, br, bc);
        if (48u + br < n) Am[(48u + br) * kAS + (32u + bc)] = mul_am_ts(3u, 3u, 2u, br, bc);
        q4_lds_barrier();

        // Step 2b: (2,0), (3,1)
        if (n > 32u) Ts[0u * 256u + tid] = mul_blk_am(2u, 0u, 0u, 0u, br, bc) + mul_ls_am(0u, 1u, 0u, br, bc);
        if (n > 48u) Ts[1u * 256u + tid] = mul_blk_am(3u, 1u, 1u, 1u, br, bc) + mul_ls_am(2u, 2u, 1u, br, bc);
        q4_lds_barrier();
        if (32u + br < n) Am[(32u + br) * kAS + (0u + bc)]  = mul_am_ts(2u, 2u, 0u, br, bc);
        if (48u + br < n) Am[(48u + br) * kAS + (16u + bc)] = mul_am_ts(3u, 3u, 1u, br, bc);
        q4_lds_barrier();

        // Step 2c: (3,0)
        if (n > 48u) {
            Ts[0u * 256u + tid] = mul_blk_am(3u, 0u, 0u, 0u, br, bc) + mul_ls_am(1u, 1u, 0u, br, bc) +
                                  mul_ls_am(2u, 2u, 0u, br, bc);
        }
        q4_lds_barrier();
        if (48u + br < n) Am[(48u + br) * kAS + (0u + bc)] = mul_am_ts(3u, 3u, 0u, br, bc);
        q4_lds_barrier();
    }

    // (3) W[i] = sum_{j <= i} A[i][j] (beta_j e^{G_j} k_j)
    apply_A(Am, Ks, Cs, Wout, tc, n, nv, h, w, lane);
    q4_lds_barrier();  // everyone is done reading K

    // (4) U[i] = sum_{j <= i} A[i][j] (beta_j v_j): the K tile is reused for V.
    stage_rows(v, Ks, tc, n, nv, h, tid);
    q4_lds_barrier();
    apply_A(Am, Ks, Bs, Uout, tc, n, nv, h, w, lane);
}

__device__ __forceinline__ void q4_wave_lds_wait() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    asm volatile("s_wait_dscnt 0" ::: "memory");
#else
    asm volatile("" ::: "memory");
#endif
}

// One lane's 8 consecutive F32 K elements d = 4 * d4a .. 4 * d4a + 7 of row `row` of a swizzled [64][kKS] tile
// (stage_rows<true>: float4 column d4 lives at d4 ^ ((row >> 2) & 7); d4a is even so d4a / d4a + 1 are a swizzle pair)
// as a (hi, lo) BF16 WMMA fragment.
__device__ __forceinline__ HL frag_hl_swz(const float* __restrict__ tile, uint32_t row, uint32_t d4a) {
    const uint32_t sw = (row >> 2) & 7u;
    const float*   p  = tile + row * kKS;
    const float4   a  = *reinterpret_cast<const float4*>(p + ((d4a ^ sw) * 4u));
    const float4   b  = *reinterpret_cast<const float4*>(p + (((d4a + 1u) ^ sw) * 4u));
    v8f32          x;
    x[0] = a.x;
    x[1] = a.y;
    x[2] = a.z;
    x[3] = a.w;
    x[4] = b.x;
    x[5] = b.y;
    x[6] = b.z;
    x[7] = b.w;
    return split_hl(x);
}

// One lane's 8 consecutive F32 elements (see frag_hl_swz) rounded RNE to a single BF16 WMMA fragment.
__device__ __forceinline__ v8bf16 frag_bf_swz(const float* __restrict__ tile, uint32_t row, uint32_t d4a) {
    const uint32_t sw = (row >> 2) & 7u;
    const float*   p  = tile + row * kKS;
    const float4   a  = *reinterpret_cast<const float4*>(p + ((d4a ^ sw) * 4u));
    const float4   b  = *reinterpret_cast<const float4*>(p + (((d4a + 1u) ^ sw) * 4u));
    return __builtin_bit_cast(v8bf16, make_uint4(bf_pack2(a.x, a.y), bf_pack2(a.z, a.w), bf_pack2(b.x, b.y),
                                                 bf_pack2(b.z, b.w)));
}

// One lane's 8 consecutive F32 elements (see frag_hl_swz) as an F32 fragment (no split).
__device__ __forceinline__ v8f32 frag_f32_swz(const float* __restrict__ tile, uint32_t row, uint32_t d4a) {
    const uint32_t sw = (row >> 2) & 7u;
    const float*   p  = tile + row * kKS;
    const float4   a  = *reinterpret_cast<const float4*>(p + ((d4a ^ sw) * 4u));
    const float4   b  = *reinterpret_cast<const float4*>(p + (((d4a + 1u) ^ sw) * 4u));
    v8f32          x;
    x[0] = a.x;
    x[1] = a.y;
    x[2] = a.z;
    x[3] = a.w;
    x[4] = b.x;
    x[5] = b.y;
    x[6] = b.z;
    x[7] = b.w;
    return x;
}

// ---- prep_opt<9> helpers: pow2-scaled (hi, lo) FP16 split + 3-term WMMA (~2^-22 relative operand error) ----
// A fragment x (row = lane & 15, 8 of the 16 K elements per lane half) = sc * (hi + lo / 2048) with a per-row power-of-two
// sc = 2^(e - 141) (amax = m 2^(e - 127)): scaled = x / sc in (-32768, 32768) so hi = f16(scaled) never overflows,
// |scaled - hi| <= 16 so lo = f16((scaled - hi) 2048) stays <= 32768. Zero / tiny rows (biased e < 15): sc = hi = lo = 0.
// Non-finite rows (e == 255): sc = 1, hi = f16(x) propagates Inf / NaN of the row's own elements, lo = 0 (never 0 * Inf).
struct HL16 {
    v8f16 hi;
    v8f16 lo;
    float sc;
};

// Must be called by all 32 lanes (row_amax8 shuffle).
__device__ __forceinline__ HL16 split_hl_f16(v8f32 x) {
    const float    am    = row_amax8(x);
    const uint32_t e     = (__float_as_uint(am) >> 23) & 0xFFu;
    const bool     ok    = e >= 15u && e < 255u;
    const bool     nonf  = e == 255u;
    const float    inv_s = ok ? __uint_as_float((268u - e) << 23) : 1.0f;
    HL16           r;
    r.sc = ok ? __uint_as_float((e - 14u) << 23) : (nonf ? 1.0f : 0.0f);
#pragma unroll
    for (uint32_t idx = 0u; idx < 8u; ++idx) {
        const float    scaled  = x[idx] * inv_s;
        const uint16_t hi_bits = f16_bits(scaled);
        float          hi_f    = h2f(hi_bits);
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+v"(hi_f));  // prevent -ffast-math from folding scaled - float(f16(scaled))
#endif
        const float    rem     = scaled - hi_f;
        const _Float16 lo_e    = static_cast<_Float16>(rem * 2048.0f);
        r.hi[idx]              = (ok || nonf) ? __builtin_bit_cast(_Float16, hi_bits) : static_cast<_Float16>(0.0f);
        r.lo[idx]              = ok ? lo_e : static_cast<_Float16>(0.0f);
    }
    return r;
}

// acc[e] += sa[row] sb[col] (a . b) for acc row 8 hh + e, column (lane & 15): (hi hi + (hi lo + lo hi) / 2048) in FP32.
__device__ __forceinline__ v8f32 wmma3_f16_acc(v8f32 acc, const HL16& a, const HL16& b, uint32_t hh) {
    const v8f32 p_hi = wmma_f16(a.hi, b.hi, zero8());
    const v8f32 p_lo = wmma_f16(a.hi, b.lo, wmma_f16(a.lo, b.hi, zero8()));
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const float sa_row = __shfl(a.sc, static_cast<int>(hh * 8u + e), 32);
        const float tot    = fmaf(p_lo[e], 1.0f / 2048.0f, p_hi[e]);
        acc[e]             = fmaf(tot * sa_row, b.sc, acc[e]);
    }
    return acc;
}

// sum_{k < 16} r[k] * c[k * cs], ascending-k fmaf chain (r: 16 contiguous 16 B aligned F32 -> 4 ds_load_b128).
__device__ __forceinline__ float dot16_rc(const float* r, const float* c, uint32_t cs) {
    float s = 0.0f;
#pragma unroll
    for (uint32_t k4 = 0u; k4 < 4u; ++k4) {
        const float4 a = *reinterpret_cast<const float4*>(r + 4u * k4);
        s              = fmaf(a.x, c[(4u * k4 + 0u) * cs], s);
        s              = fmaf(a.y, c[(4u * k4 + 1u) * cs], s);
        s              = fmaf(a.z, c[(4u * k4 + 2u) * cs], s);
        s              = fmaf(a.w, c[(4u * k4 + 3u) * cs], s);
    }
    return s;
}

__device__ __forceinline__ float fma4(float acc, const float4& u, const float4& vv) {
    acc = fmaf(u.x, vv.x, acc);
    acc = fmaf(u.y, vv.y, acc);
    acc = fmaf(u.z, vv.z, acc);
    acc = fmaf(u.w, vv.w, acc);
    return acc;
}

// Step (1) of k_gdn_chunk_prep_opt<3> (MAGNETO_Q4_GDN_PREP_WMMA3_P, default): called right after stage_rows<true>(k);
// contains chunk_gates (its single barrier) and ends WITHOUT a barrier (the caller's "L complete" barrier follows).
//   (1.0) Am := 0 (float4 stores) and this wave's Q P-fragments are issued from global memory (8 x v8f32, rows >= n
//         read row tc and are zeroed by SELECT), both BEFORE the chunk_gates barrier so the Q latency overlaps the
//         K staging; no Q LDS staging and no extra barrier.
//   (1.1) P = (Q K^T) e^{G_i - G_j} (j <= i) on wmma3 ((hi, lo) BF16 3-term product, FP32 accumulation, ~2^-16
//         relative operand error) over the 10 lower-triangular 16x16 tiles: waves 0, 1 take row tile 3 x column
//         tiles {0, 1} / {2, 3} (sharing the Q split), waves 2..7 take (2,0) (2,1) (2,2) (1,0) (1,1) (0,0).
//         e^{dG} and the causal mask are applied in FP32 in the epilogue; tiles above the diagonal store zeros, so
//         every Pout column of every row < n is written exactly once.
//   (1.2) L = -beta_i (K K^T) e^{G_i - G_j} (j < i) in EXACT FP32 (never quantized: (I - L)^-1 amplifies L error),
//         4x4 float4 register micro-tiles over the swizzled Ks tile:
//           waves 0..6: off-diagonal 4x4 blocks u = 0..111, lane pair (2u, 2u + 1) splits d into halves and combines
//             with one xor-1 shuffle; half 1 walks its 16 float4 columns in s ^ 4 order, so the two lanes of a pair
//             (same rows) never hit the same LDS bank (they were exactly 256 B apart before);
//           wave 7: off-diagonal blocks u = 112..119 (row block 15, column blocks 7..14) split over lane quads (d
//             quarters walked in s ^ 2 qq order: 4 distinct bank slots per quad, reduce-scatter with 2 xor
//             shuffles, lane qq finalizes row 4 by + qq), then the 16 diagonal 4x4 blocks split over lane pairs
//             (6 exact dots each). Wave 7 thus runs ONE path (8 + 16 iterations) instead of the former divergent
//             off-diagonal + 32-iteration diagonal tail.
__device__ __forceinline__ void prep_step1_w3p(const float* __restrict__ q, const float* __restrict__ g,
                                               const float* __restrict__ beta, const float* Ks, float* Am, float* Gs,
                                               float* Bs, float* Cs, float* __restrict__ Pout, uint32_t tc,
                                               uint32_t n, uint32_t nv, uint32_t h, uint32_t tid) {
    const uint32_t lane = tid & 31u;
    const uint32_t w    = tid >> 5;
    const uint32_t r16  = lane & 15u;
    const uint32_t hh   = lane >> 4;

    // (1.0) Am := 0 (L entries and the unit diagonal are scattered after the barrier below).
    for (uint32_t idx = tid; idx < kC * kAS / 4u; idx += 256u) {
        reinterpret_cast<float4*>(Am)[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    // P tile assignment (wave-uniform) and the Q A-fragments: lane row ia = 16 ti + r16, d = 16 ks + 8 hh .. + 8.
    const uint32_t ti   = w < 2u ? 3u : (w < 5u ? 2u : (w < 7u ? 1u : 0u));
    const uint32_t tj0  = w < 2u ? 2u * w : (w < 5u ? w - 2u : (w < 7u ? w - 5u : 0u));
    const uint32_t ia   = ti * 16u + r16;
    const bool     q_ok = ia < n;
    const float*   qrow = q + rb(tc, q_ok ? ia : 0u, nv, h) + hh * 8u;  // clamped: rows >= n may be past T
    v8f32          qf[kD / 16u];
#pragma unroll
    for (uint32_t ks = 0u; ks < kD / 16u; ++ks) {
        qf[ks] = load8(qrow + ks * 16u);
        if (!q_ok) qf[ks] = zero8();  // select, never multiply-by-zero
    }

    chunk_gates(g, beta, Gs, Bs, tc, n, nv, h, tid);  // the only barrier: Ks, Am = 0, Gs, Bs visible
    if (tid < kC) Cs[tid] = tid < n ? Bs[tid] * expf(Gs[tid]) : 0.0f;

    // (1.1) P on wmma3. acc[e] = C[i = 16 ti + 8 hh + e][j = 16 tj + r16].
    auto p_store = [&](const v8f32& acc, uint32_t tj) {
        const uint32_t j = tj * 16u + r16;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t i = ti * 16u + hh * 8u + e;
            if (i < n) {
                const float ex                  = expf((j <= i) ? Gs[i] - Gs[j] : 0.0f);  // argument kept finite
                Pout[ri(tc, i, nv, h) * kC + j] = (j <= i) ? acc[e] * ex : 0.0f;
            }
        }
    };
    if (ti * 16u < n) {  // wave-uniform
        const uint32_t ib0  = tj0 * 16u + r16;
        v8f32          acc0 = zero8();
        if (w < 2u) {  // wave-uniform: two column tiles share each Q split
            v8f32 acc1 = zero8();
#pragma unroll
            for (uint32_t ks = 0u; ks < kD / 16u; ++ks) {
                const uint32_t d4a = ks * 4u + hh * 2u;
                const HL       aq  = split_hl(qf[ks]);
                acc0               = wmma3(acc0, aq, frag_hl_swz(Ks, ib0, d4a));
                acc1               = wmma3(acc1, aq, frag_hl_swz(Ks, ib0 + 16u, d4a));
            }
            p_store(acc0, tj0);
            p_store(acc1, tj0 + 1u);
        } else {
#pragma unroll
            for (uint32_t ks = 0u; ks < kD / 16u; ++ks) {
                acc0 = wmma3(acc0, split_hl(qf[ks]), frag_hl_swz(Ks, ib0, ks * 4u + hh * 2u));
            }
            p_store(acc0, tj0);
        }
    }
    // Tiles strictly above the diagonal: zeros (float4 column cb covers cols 4 cb .. 4 cb + 3).
    for (uint32_t idx = tid; idx < kC * 16u; idx += 256u) {
        const uint32_t i  = idx >> 4;
        const uint32_t cb = idx & 15u;
        if (i < n && cb * 4u >= ((i >> 4) + 1u) * 16u) {
            *reinterpret_cast<float4*>(Pout + ri(tc, i, nv, h) * kC + cb * 4u) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    // (1.2) L in exact FP32.
    auto put_l = [&](uint32_t i, uint32_t j, float raw) { Am[i * kAS + j] = -(Bs[i] * raw) * expf(Gs[i] - Gs[j]); };
    if (w < 7u) {  // wave-uniform: off-diagonal blocks u = 0..111 on lane pairs
        const uint32_t u    = tid >> 1;
        const uint32_t half = tid & 1u;
        uint32_t       by   = static_cast<uint32_t>((1.0f + sqrtf(8.0f * static_cast<float>(u) + 1.0f)) * 0.5f);
        if (by * (by - 1u) / 2u > u) --by;
        if ((by + 1u) * by / 2u <= u) ++by;
        const uint32_t bx = u - by * (by - 1u) / 2u;  // u = by (by - 1) / 2 + bx, 0 <= bx < by <= 15
        const uint32_t i0 = by * 4u;
        const uint32_t j0 = bx * 4u;
        float          acc[4][4];
#pragma unroll
        for (uint32_t a = 0u; a < 4u; ++a) {
#pragma unroll
            for (uint32_t b = 0u; b < 4u; ++b) acc[a][b] = 0.0f;
        }
        if (i0 < n) {
            const uint32_t sw_i  = by & 7u;  // stage_rows<true> swizzle of rows i0 .. i0 + 3
            const uint32_t sw_j  = bx & 7u;
            const uint32_t dbase = half * 16u;
            const uint32_t drot  = half * 4u;
#pragma unroll 2
            for (uint32_t s = 0u; s < 16u; ++s) {
                const uint32_t dg4 = dbase + (s ^ drot);
                float4         ak[4], bk[4];
#pragma unroll
                for (uint32_t a = 0u; a < 4u; ++a) {
                    ak[a] = *reinterpret_cast<const float4*>(Ks + (i0 + a) * kKS + ((dg4 ^ sw_i) * 4u));
                    bk[a] = *reinterpret_cast<const float4*>(Ks + (j0 + a) * kKS + ((dg4 ^ sw_j) * 4u));
                }
#pragma unroll
                for (uint32_t a = 0u; a < 4u; ++a) {
#pragma unroll
                    for (uint32_t b = 0u; b < 4u; ++b) acc[a][b] = fma4(acc[a][b], ak[a], bk[b]);
                }
            }
        }
        // Lane pair: half 0 finalizes rows 0, 1 and half 1 rows 2, 3 (sum of the two d halves).
#pragma unroll
        for (uint32_t a = 0u; a < 2u; ++a) {
#pragma unroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                const float send = half ? acc[a][b] : acc[a + 2u][b];
                const float keep = half ? acc[a + 2u][b] : acc[a][b];
                const float fin  = keep + __shfl_xor(send, 1, 32);
                const uint32_t i = i0 + half * 2u + a;
                if (i < n) put_l(i, j0 + b, fin);
            }
        }
    } else {  // wave 7
        // (i) off-diagonal blocks (15, 7 + (lane >> 2)), d quarter qq = lane & 3.
        {
            const uint32_t qq = lane & 3u;
            const uint32_t bx = 7u + (lane >> 2);
            const uint32_t i0 = 60u;  // row block 15
            const uint32_t j0 = bx * 4u;
            float          acc[4][4];
#pragma unroll
            for (uint32_t a = 0u; a < 4u; ++a) {
#pragma unroll
                for (uint32_t b = 0u; b < 4u; ++b) acc[a][b] = 0.0f;
            }
            if (i0 < n) {  // wave-uniform
                const uint32_t sw_i  = 15u & 7u;
                const uint32_t sw_j  = bx & 7u;
                const uint32_t dbase = qq * 8u;
                const uint32_t drot  = qq * 2u;
#pragma unroll 2
                for (uint32_t s = 0u; s < 8u; ++s) {
                    const uint32_t dg4 = dbase + (s ^ drot);
                    float4         ak[4], bk[4];
#pragma unroll
                    for (uint32_t a = 0u; a < 4u; ++a) {
                        ak[a] = *reinterpret_cast<const float4*>(Ks + (i0 + a) * kKS + ((dg4 ^ sw_i) * 4u));
                        bk[a] = *reinterpret_cast<const float4*>(Ks + (j0 + a) * kKS + ((dg4 ^ sw_j) * 4u));
                    }
#pragma unroll
                    for (uint32_t a = 0u; a < 4u; ++a) {
#pragma unroll
                        for (uint32_t b = 0u; b < 4u; ++b) acc[a][b] = fma4(acc[a][b], ak[a], bk[b]);
                    }
                }
            }
            // Reduce-scatter over the quad: xor 2 keeps rows {0, 1} (qq < 2) / {2, 3} (qq >= 2), xor 1 keeps row qq.
            const uint32_t hi2 = qq >> 1;
            const uint32_t lo1 = qq & 1u;
            float          r2[2][4];
#pragma unroll
            for (uint32_t a = 0u; a < 2u; ++a) {
#pragma unroll
                for (uint32_t b = 0u; b < 4u; ++b) {
                    const float send = hi2 ? acc[a][b] : acc[a + 2u][b];
                    const float keep = hi2 ? acc[a + 2u][b] : acc[a][b];
                    r2[a][b]         = keep + __shfl_xor(send, 2, 32);
                }
            }
            const uint32_t i = i0 + qq;
#pragma unroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                const float send = lo1 ? r2[0][b] : r2[1][b];
                const float keep = lo1 ? r2[1][b] : r2[0][b];
                const float fin  = keep + __shfl_xor(send, 1, 32);
                if (i < n) put_l(i, j0 + b, fin);
            }
        }
        // (ii) diagonal 4x4 blocks dr = lane >> 1 (raw L (1,0) (2,0) (2,1) (3,0) (3,1) (3,2)), d half = lane & 1.
        {
            const uint32_t dr   = lane >> 1;
            const uint32_t half = lane & 1u;
            const uint32_t r0   = dr * 4u;
            float          dg[6];
#pragma unroll
            for (uint32_t e = 0u; e < 6u; ++e) dg[e] = 0.0f;
            if (r0 < n) {
                const uint32_t sw    = dr & 7u;
                const uint32_t dbase = half * 16u;
                const uint32_t drot  = half * 4u;
#pragma unroll 2
                for (uint32_t s = 0u; s < 16u; ++s) {
                    const uint32_t dg4 = dbase + (s ^ drot);
                    float4         rr[4];
#pragma unroll
                    for (uint32_t a = 0u; a < 4u; ++a) {
                        rr[a] = *reinterpret_cast<const float4*>(Ks + (r0 + a) * kKS + ((dg4 ^ sw) * 4u));
                    }
                    dg[0] = fma4(dg[0], rr[1], rr[0]);
                    dg[1] = fma4(dg[1], rr[2], rr[0]);
                    dg[2] = fma4(dg[2], rr[2], rr[1]);
                    dg[3] = fma4(dg[3], rr[3], rr[0]);
                    dg[4] = fma4(dg[4], rr[3], rr[1]);
                    dg[5] = fma4(dg[5], rr[3], rr[2]);
                }
            }
#pragma unroll
            for (uint32_t e = 0u; e < 6u; ++e) {
                const float    fin = dg[e] + __shfl_xor(dg[e], 1, 32);  // both lanes: h0 + h1 (commutative)
                const uint32_t ii  = (e == 0u) ? 1u : ((e < 3u) ? 2u : 3u);
                const uint32_t jj  = (e < 2u) ? 0u : ((e == 2u) ? 1u : (e - 3u));
                if ((e < 3u) == (half == 0u) && r0 + ii < n) put_l(r0 + ii, r0 + jj, fin);
            }
        }
    }
    if (tid < n) Am[tid * kAS + tid] = 1.0f;
}

// Step (1) of k_gdn_chunk_prep_opt<9> (MAGNETO_Q4_GDN_FAST_PREFILL = 5 / 6): called right after stage_rows<true>(k);
// contains chunk_gates (its single barrier) and ends WITHOUT a barrier (the caller's "L complete" barrier follows).
// BOTH L_raw = K K^T and P_raw = Q K^T run on the pow2-scaled (hi, lo) FP16 3-term WMMA (split_hl_f16 / wmma3_f16_acc,
// ~2^-22 relative operand error, FP32 accumulation) over the 10 lower-triangular 16x16 tiles (same wave-uniform tile
// assignment as prep_step1_w3p: waves 0, 1 take row tile 3 x column tiles {0, 1} / {2, 3} and share the Q / K row splits,
// waves 2..7 take (2,0) (2,1) (2,2) (1,0) (1,1) (0,0)). e^{dG}, beta and the causal mask are applied in FP32 in the
// epilogue. Am := 0 first (only the strictly-lower L entries and the unit diagonal are scattered), tiles above the diagonal
// of Pout store zeros, so every Am element and every Pout column of every row < n is written exactly once.
// Registers: software-pipelined qf_cur / qf_nxt (16) + <= 4 accumulators (32) + in-flight splits (#pragma unroll 1);
// everything dies before Step (2), keeping PRIV=0 / VSP=0 / SSP=0.
__device__ __forceinline__ void prep_step1_f16_hl(const float* __restrict__ q, const float* __restrict__ g,
                                                  const float* __restrict__ beta, const float* Ks, float* Am, float* Gs,
                                                  float* Bs, float* Cs, float* __restrict__ Pout, uint32_t tc,
                                                  uint32_t n, uint32_t nv, uint32_t h, uint32_t tid) {
    const uint32_t lane = tid & 31u;
    const uint32_t w    = tid >> 5;
    const uint32_t r16  = lane & 15u;
    const uint32_t hh   = lane >> 4;

    // Am := 0 (the upper triangle and rows >= n stay 0; L entries and the unit diagonal are scattered below).
    for (uint32_t idx = tid; idx < kC * kAS / 4u; idx += 256u) {
        reinterpret_cast<float4*>(Am)[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    const uint32_t ti   = w < 2u ? 3u : (w < 5u ? 2u : (w < 7u ? 1u : 0u));
    const uint32_t tj0  = w < 2u ? 2u * w : (w < 5u ? w - 2u : (w < 7u ? w - 5u : 0u));
    const uint32_t ia   = ti * 16u + r16;
    const bool     q_ok = ia < n;
    const float*   qrow = q + rb(tc, q_ok ? ia : 0u, nv, h) + hh * 8u;  // clamped: rows >= n may be past T
    v8f32          qf_cur = load8(qrow);
    if (!q_ok) qf_cur = zero8();  // select, never multiply-by-zero

    chunk_gates(g, beta, Gs, Bs, tc, n, nv, h, tid);  // the only barrier: Ks, Am = 0, Gs, Bs visible
    if (tid < kC) Cs[tid] = tid < n ? Bs[tid] * expf(Gs[tid]) : 0.0f;

    // acc[e] = C[i = 16 ti + 8 hh + e][j = 16 tj + r16].
    auto store_tile = [&](const v8f32& accL, const v8f32& accP, uint32_t tj) {
        const uint32_t j = tj * 16u + r16;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t i = ti * 16u + hh * 8u + e;
            if (i < n) {
                const float ex = expf((j <= i) ? Gs[i] - Gs[j] : 0.0f);  // argument kept finite
                if (j < i) Am[i * kAS + j] = -(Bs[i] * accL[e]) * ex;
                Pout[ri(tc, i, nv, h) * kC + j] = (j <= i) ? accP[e] * ex : 0.0f;
            }
        }
    };
    if (ti * 16u < n) {  // wave-uniform
        const uint32_t ib0   = tj0 * 16u + r16;
        v8f32          accL0 = zero8();
        v8f32          accP0 = zero8();
        if (w < 2u) {  // wave-uniform: two column tiles share the K row / Q splits
            v8f32 accL1 = zero8();
            v8f32 accP1 = zero8();
#pragma unroll 1
            for (uint32_t ks = 0u; ks < kD / 16u; ++ks) {
                v8f32 qf_nxt = zero8();
                if (ks + 1u < kD / 16u) {
                    qf_nxt = load8(qrow + (ks + 1u) * 16u);
                    if (!q_ok) qf_nxt = zero8();
                }
                const uint32_t d4a = ks * 4u + hh * 2u;
                const HL16     bk0 = split_hl_f16(frag_f32_swz(Ks, ib0, d4a));
                const HL16     bk1 = split_hl_f16(frag_f32_swz(Ks, ib0 + 16u, d4a));
                {
                    const HL16 ak = split_hl_f16(frag_f32_swz(Ks, ia, d4a));
                    accL0         = wmma3_f16_acc(accL0, ak, bk0, hh);
                    accL1         = wmma3_f16_acc(accL1, ak, bk1, hh);
                }
                {
                    const HL16 aq = split_hl_f16(qf_cur);
                    accP0         = wmma3_f16_acc(accP0, aq, bk0, hh);
                    accP1         = wmma3_f16_acc(accP1, aq, bk1, hh);
                }
                qf_cur = qf_nxt;
            }
            store_tile(accL0, accP0, tj0);
            store_tile(accL1, accP1, tj0 + 1u);
        } else {
#pragma unroll 1
            for (uint32_t ks = 0u; ks < kD / 16u; ++ks) {
                v8f32 qf_nxt = zero8();
                if (ks + 1u < kD / 16u) {
                    qf_nxt = load8(qrow + (ks + 1u) * 16u);
                    if (!q_ok) qf_nxt = zero8();
                }
                const uint32_t d4a = ks * 4u + hh * 2u;
                const HL16     bk0 = split_hl_f16(frag_f32_swz(Ks, ib0, d4a));
                {
                    const HL16 ak = split_hl_f16(frag_f32_swz(Ks, ia, d4a));
                    accL0         = wmma3_f16_acc(accL0, ak, bk0, hh);
                }
                {
                    const HL16 aq = split_hl_f16(qf_cur);
                    accP0         = wmma3_f16_acc(accP0, aq, bk0, hh);
                }
                qf_cur = qf_nxt;
            }
            store_tile(accL0, accP0, tj0);
        }
    }
    // Tiles strictly above the diagonal: zeros (float4 column cb covers cols 4 cb .. 4 cb + 3).
    for (uint32_t idx = tid; idx < kC * 16u; idx += 256u) {
        const uint32_t i  = idx >> 4;
        const uint32_t cb = idx & 15u;
        if (i < n && cb * 4u >= ((i >> 4) + 1u) * 16u) {
            *reinterpret_cast<float4*>(Pout + ri(tc, i, nv, h) * kC + cb * 4u) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    if (tid < n) Am[tid * kAS + tid] = 1.0f;
}

// [P16-W8] Step (1) of k_gdn_chunk_prep_opt<10, true> (MAGNETO_Q4_GDN_W8_OPT, FAST_PREFILL=4): called right after
// stage_rows<true>(k); contains chunk_gates (its single barrier) and ends WITHOUT a barrier (the caller's "L complete" barrier
// follows). The wave-6 / C3b prep<9> failed qwen4-check because its WMMA L_raw was amplified by A = (I - L)^-1; this step keeps
// L_raw = K K^T in EXACT FP32 with EXACTLY prep<0>'s per-element ascending-d fmaf chain and tile mapping (so L, A, W and U are
// bit-identical to prep<0>, hence so is the recurrent state S) and moves ONLY P_raw = Q K^T (output-only, never inverted, never
// fed back into S) onto the pow2-scaled (hi, lo) FP16 3-term WMMA of prep<9> (~2^-22 relative operand error):
//   (1.0) Am := 0 (float4 stores) and this wave's first Q A-fragment is issued before the chunk_gates barrier.
//   (1.1) P = (Q K^T) e^{G_i - G_j} over the 10 lower-triangular 16x16 tiles (prep<9>'s wave-uniform tile table: waves 0, 1 take
//         row tile 3 x column tiles {0, 1} / {2, 3} and share the Q split, waves 2..7 take (2,0) (2,1) (2,2) (1,0) (1,1) (0,0));
//         software-pipelined qf_cur / qf_nxt, `#pragma unroll 1`. Tiles above the diagonal store zeros.
//   (1.2) L: every thread's 2x4 tile (prep<0>'s tid -> (by, bx, sub) map; 240 off-diagonal tiles + 16 diagonal-bottom tiles) is one
//         32-step ascending-d float4 chain over the swizzled Ks tile (2-stage fragment pipeline; no Q staging, no extra barrier,
//         no P accumulators: 6 float4 per stage instead of 8). Wave 0 additionally computes L(1, 0) of every 4x4 diagonal block
//         (K1 . K0, the former d_a). Registers peak ~ 8 (acc) + 48 (two fragment stages) + addressing; everything dies before (2).
__device__ __forceinline__ void prep_step1_w8(const float* __restrict__ q, const float* __restrict__ g,
                                              const float* __restrict__ beta, const float* Ks, float* Am, float* Gs,
                                              float* Bs, float* Cs, float* __restrict__ Pout, uint32_t tc, uint32_t n,
                                              uint32_t nv, uint32_t h, uint32_t tid) {
    const uint32_t lane = tid & 31u;
    const uint32_t w    = tid >> 5;
    const uint32_t r16  = lane & 15u;
    const uint32_t hh   = lane >> 4;

    // (1.0) Am := 0 (L entries and the unit diagonal are scattered after the chunk_gates barrier).
    for (uint32_t idx = tid; idx < kC * kAS / 4u; idx += 256u) {
        reinterpret_cast<float4*>(Am)[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    const uint32_t ti     = w < 2u ? 3u : (w < 5u ? 2u : (w < 7u ? 1u : 0u));
    const uint32_t tj0    = w < 2u ? 2u * w : (w < 5u ? w - 2u : (w < 7u ? w - 5u : 0u));
    const uint32_t ia     = ti * 16u + r16;
    const bool     q_ok   = ia < n;
    const float*   qrow   = q + rb(tc, q_ok ? ia : 0u, nv, h) + hh * 8u;  // clamped: rows >= n may be past T
    v8f32          qf_cur = load8(qrow);
    if (!q_ok) qf_cur = zero8();  // select, never multiply-by-zero

    chunk_gates(g, beta, Gs, Bs, tc, n, nv, h, tid);  // the only barrier: Ks, Am = 0, Gs, Bs visible
    if (tid < kC) Cs[tid] = tid < n ? Bs[tid] * expf(Gs[tid]) : 0.0f;

    // (1.1) P on the (hi, lo) FP16 WMMA. acc[e] = P_raw[i = 16 ti + 8 hh + e][j = 16 tj + r16].
    auto p_store = [&](const v8f32& acc, uint32_t tj) {
        const uint32_t j = tj * 16u + r16;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t i = ti * 16u + hh * 8u + e;
            if (i < n) {
                const float ex                  = expf((j <= i) ? Gs[i] - Gs[j] : 0.0f);  // argument kept finite
                Pout[ri(tc, i, nv, h) * kC + j] = (j <= i) ? acc[e] * ex : 0.0f;
            }
        }
    };
    if (ti * 16u < n) {  // wave-uniform
        const uint32_t ib0   = tj0 * 16u + r16;
        v8f32          accP0 = zero8();
        if (w < 2u) {  // wave-uniform: two column tiles share each Q split
            v8f32 accP1 = zero8();
#pragma unroll 1
            for (uint32_t ks = 0u; ks < kD / 16u; ++ks) {
                v8f32 qf_nxt = zero8();
                if (ks + 1u < kD / 16u) {
                    qf_nxt = load8(qrow + (ks + 1u) * 16u);
                    if (!q_ok) qf_nxt = zero8();
                }
                const uint32_t d4a = ks * 4u + hh * 2u;
                const HL16     bk0 = split_hl_f16(frag_f32_swz(Ks, ib0, d4a));
                const HL16     bk1 = split_hl_f16(frag_f32_swz(Ks, ib0 + 16u, d4a));
                const HL16     aq  = split_hl_f16(qf_cur);
                accP0              = wmma3_f16_acc(accP0, aq, bk0, hh);
                accP1              = wmma3_f16_acc(accP1, aq, bk1, hh);
                qf_cur             = qf_nxt;
            }
            p_store(accP0, tj0);
            p_store(accP1, tj0 + 1u);
        } else {
#pragma unroll 1
            for (uint32_t ks = 0u; ks < kD / 16u; ++ks) {
                v8f32 qf_nxt = zero8();
                if (ks + 1u < kD / 16u) {
                    qf_nxt = load8(qrow + (ks + 1u) * 16u);
                    if (!q_ok) qf_nxt = zero8();
                }
                const uint32_t d4a = ks * 4u + hh * 2u;
                const HL16     bk0 = split_hl_f16(frag_f32_swz(Ks, ib0, d4a));
                const HL16     aq  = split_hl_f16(qf_cur);
                accP0              = wmma3_f16_acc(accP0, aq, bk0, hh);
                qf_cur             = qf_nxt;
            }
            p_store(accP0, tj0);
        }
    }
    // Tiles strictly above the diagonal: zeros (float4 column cb covers cols 4 cb .. 4 cb + 3).
    for (uint32_t idx = tid; idx < kC * 16u; idx += 256u) {
        const uint32_t i  = idx >> 4;
        const uint32_t cb = idx & 15u;
        if (i < n && cb * 4u >= ((i >> 4) + 1u) * 16u) {
            *reinterpret_cast<float4*>(Pout + ri(tc, i, nv, h) * kC + cb * 4u) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    // (1.2) L_raw in exact FP32: prep<0>'s 2x4 tile of this thread (rows i0, i0 + 1, columns j0 .. j0 + 3), ascending-d fmaf.
    uint32_t by = static_cast<uint32_t>(sqrtf(static_cast<float>(tid) + 0.5f));
    if (by * by > tid) --by;
    if ((by + 1u) * (by + 1u) <= tid) ++by;
    const uint32_t rem = tid - by * by;
    const uint32_t bx  = rem >> 1;
    const uint32_t sub = (bx == by) ? 1u : (rem & 1u);
    const uint32_t i0  = by * 4u + sub * 2u;
    const uint32_t j0  = bx * 4u;
    float          accL[2][4];
#pragma unroll
    for (uint32_t a = 0u; a < 2u; ++a) {
#pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) accL[a][b] = 0.0f;
    }
    if (i0 < n) {
        const uint32_t sw_i0 = (i0 >> 2) & 7u;
        const uint32_t sw_j0 = (j0 >> 2) & 7u;
        struct Frag {
            float4 ak0, ak1, bk0, bk1, bk2, bk3;
        };
        auto load_frag = [&](uint32_t d4) -> Frag {  // d4 = 0..31: float4 column of the 128-wide K row (physical ^ swizzle)
            const uint32_t di = d4 ^ sw_i0;
            const uint32_t dj = d4 ^ sw_j0;
            Frag           f;
            f.ak0 = *reinterpret_cast<const float4*>(Ks + (i0 + 0u) * kKS + di * 4u);
            f.ak1 = *reinterpret_cast<const float4*>(Ks + (i0 + 1u) * kKS + di * 4u);
            f.bk0 = *reinterpret_cast<const float4*>(Ks + (j0 + 0u) * kKS + dj * 4u);
            f.bk1 = *reinterpret_cast<const float4*>(Ks + (j0 + 1u) * kKS + dj * 4u);
            f.bk2 = *reinterpret_cast<const float4*>(Ks + (j0 + 2u) * kKS + dj * 4u);
            f.bk3 = *reinterpret_cast<const float4*>(Ks + (j0 + 3u) * kKS + dj * 4u);
            return f;
        };
        Frag cur = load_frag(0u);
#pragma unroll
        for (uint32_t d4 = 0u; d4 < kD / 4u; ++d4) {
            Frag nxt = cur;
            if (d4 + 1u < kD / 4u) nxt = load_frag(d4 + 1u);
            accL[0][0] = fma4(accL[0][0], cur.ak0, cur.bk0);
            accL[0][1] = fma4(accL[0][1], cur.ak0, cur.bk1);
            accL[0][2] = fma4(accL[0][2], cur.ak0, cur.bk2);
            accL[0][3] = fma4(accL[0][3], cur.ak0, cur.bk3);
            accL[1][0] = fma4(accL[1][0], cur.ak1, cur.bk0);
            accL[1][1] = fma4(accL[1][1], cur.ak1, cur.bk1);
            accL[1][2] = fma4(accL[1][2], cur.ak1, cur.bk2);
            accL[1][3] = fma4(accL[1][3], cur.ak1, cur.bk3);
            cur = nxt;
        }
    }
    // Wave 0: L_raw(1, 0) of the 16 diagonal 4x4 blocks (k_blk = lane & 15; lanes >= 16 recompute and store nothing).
    float d_a = 0.0f;
    if (w == 0u) {
        const uint32_t r_base = (lane & 15u) * 4u;
        if (r_base < n) {
            const uint32_t sw = (lane & 15u) & 7u;
#pragma unroll 2
            for (uint32_t d4 = 0u; d4 < kD / 4u; ++d4) {
                const uint32_t dk = d4 ^ sw;
                const float4   k0 = *reinterpret_cast<const float4*>(Ks + (r_base + 0u) * kKS + dk * 4u);
                const float4   k1 = *reinterpret_cast<const float4*>(Ks + (r_base + 1u) * kKS + dk * 4u);
                d_a               = fma4(d_a, k1, k0);
            }
        }
    }

    // L scatter (Am was zeroed before the barrier; j < i only, the unit diagonal is set below).
    if (i0 < n) {
#pragma unroll
        for (uint32_t a = 0u; a < 2u; ++a) {
            const uint32_t i = i0 + a;
            if (i < n) {
#pragma unroll
                for (uint32_t b = 0u; b < 4u; ++b) {
                    const uint32_t j = j0 + b;
                    if (j < i) Am[i * kAS + j] = -(Bs[i] * accL[a][b]) * expf(Gs[i] - Gs[j]);
                }
            }
        }
    }
    if (w == 0u && lane < 16u) {
        const uint32_t i = lane * 4u + 1u;
        const uint32_t j = lane * 4u;
        if (i < n) Am[i * kAS + j] = -(Bs[i] * d_a) * expf(Gs[i] - Gs[j]);
    }
    if (tid < n) Am[tid * kAS + tid] = 1.0f;
}

// Balanced 256-thread k_gdn_chunk_prep (Step 1 selectable by kMode; host precedence: MAGNETO_Q4_GDN_PREP_WMMA_LP=1
// -> 1, else MAGNETO_Q4_GDN_PREP_WMMA_P=1 -> 2, else MAGNETO_Q4_GDN_PREP_WMMA3_P (default 1) -> 3, "=0" -> 0):
//   kMode == 9 (MAGNETO_Q4_GDN_FAST_PREFILL = 5 / 6): L_raw and P_raw on pow2-scaled (hi, lo) FP16 3-term WMMA, see
//     prep_step1_f16_hl; Steps (2) .. (4) (exact FP32 A, wmma3 W / U on the F32 workspace) are those of kMode 0 / 3.
//   kMode == 3 (MAGNETO_Q4_GDN_PREP_WMMA3_P, default): exact FP32 L + wmma3 P, see prep_step1_w3p. Step (1) adds no
//     barrier beyond chunk_gates' single one (mode 0 / 2 stage Q in LDS behind 2 / 2 extra barriers).
//   kMode == 11 (MAGNETO_Q4_GDN_W9_PREP=1, FAST_PREFILL=4 / 7; kW7 optional): [P16-W9] prep_step1_w3p (exact FP32 L_raw, wmma3 P_raw,
//     no Q LDS staging, no split_hl_f16) + the W7 V-tile prefetch of Step (4); Steps (2) .. (4) are those of kMode 0 (exact FP32 A,
//     wmma3 W / U on the F32 workspace). Same __launch_bounds__(256) as every mode; qf[8] (Step 1) is dead before vpre[8] is issued.
//   kMode == 2 (MAGNETO_Q4_GDN_PREP_WMMA_P=1): L_raw = K K^T stays 100% exact FP32 (4x4 register micro-tiles,
//     the d range split in two halves d = 0..63 / 64..127 across a lane pair that exchange partial sums with one xor-1
//     shuffle; the 16 diagonal 4x4 blocks run 6 exact dots over all d on threads 240..255; zero Q traffic there), while
//     P_raw = Q K^T runs on BF16 WMMA (v_wmma_f32_16x16x16_bf16, FP32 accumulation) over ONLY the 10 lower-triangular
//     16x16 tiles (compact table entry e -> (ti, tj <= ti); wave w owns entries w and w + 8). Q is loaded from global
//     memory exactly once, rounded to BF16 into PrepScratch::Qb (17,408 B, aliasing the inverse scratch; dead before
//     Am is zeroed); K fragments are rounded from the swizzled F32 Ks tile.
//   kMode == 0: exact FP32 ascending-d fmaf for L_raw / P_raw.
//     - Q is staged into LDS in two 64-dim halves (aliasing Am/Ls/Ts) with bank-conflict-free (row >> 2) & 7 swizzle.
//     - All 256 threads compute 2x4 lower-triangular tiles (240 off-diag + 16 diag-bottom) in lockstep ascending-d
//       fmaf; Wave 0 handles the 48 diag-top pairs (16x3) in 2 dots/lane across all 32 lanes.
//   kMode == 1 (MAGNETO_Q4_GDN_PREP_WMMA_LP=1): L_raw = K K^T and P_raw = Q K^T on WMMA with the (hi, lo) BF16 3-term product (wmma3,
//     ah*bh + ah*bl + al*bh, FP32 accumulation; ~2^-16 relative operand error, NOT bit-equal to the FP32 path).
//     The 16 (ti, tj) 16x16 tiles of the 4x4 tile grid are enumerated as slot = 4 ti + tj; wave w owns slots w and
//     w + 8 (10 lower-triangular tiles -> <= 2 matmul tiles per wave; the 6 tiles above the diagonal only store
//     zeros). Fragments are split on the fly: K from the swizzled F32 Ks tile in LDS, Q straight from global memory
//     (rows >= n zero-filled by SELECT), so no extra LDS, no Q staging and no extra barrier is needed, and nothing
//     in PrepScratch is clobbered before Step 2. Step 1 writes EVERY Am element (L below the diagonal, 1.0 on the
//     diagonal of rows < n, 0 elsewhere) and every Pout column of rows < n (0 above the diagonal).
//   - Stage 2.0 (16x16 diagonal inversion) uses wave-local s_wait_dscnt 0 (1 barrier instead of 28).
//   kW7 (only with kMode == 0; MAGNETO_Q4_GDN_W7_OPT, default 1, FAST_PREFILL=4): [P16-W7] the V tile of Step (4) is
//     global-loaded into 8 float4 registers right after Step (1) (long before the K^T / V staging at Step (4)), so its
//     latency hides behind the serial 16x16 inversion (Step 2) and the W apply (Step 3) instead of stalling Step (4); the
//     LDS tile it is written to (same swizzle, same zero rows >= n) is bit-identical to `stage_rows<true>(v, ...)`. Every
//     arithmetic op, store and barrier is unchanged -> W / U / P are bit-identical to kW7 == false.
template <uint32_t kMode, bool kW7 = false>
__global__ __launch_bounds__(256) void k_gdn_chunk_prep_opt(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ beta, const float* __restrict__ g, const int32_t* __restrict__ cu_seqlens,
    uint32_t num_seqs, uint32_t nv, float* __restrict__ Wbase, float* __restrict__ Ubase, float* __restrict__ Pbase,
    uint32_t tok_begin = 0u, uint32_t tok_end = kNoSubChunk, [[maybe_unused]] float* __restrict__ Wsc = nullptr,
    [[maybe_unused]] float* __restrict__ Usc = nullptr, [[maybe_unused]] float* __restrict__ Psc = nullptr,
    uint32_t gx_real = 0xFFFFFFFFu) {
    // kMode == 8 (MAGNETO_Q4_GDN_FAST_PREFILL 1..3): Wbase / Ubase / Pbase point at the compact _Float16 arrays and
    // Wsc / Usc / Psc at the per-head-row F32 scales (detail::gdn::gdn_compact_layout).
    constexpr uint32_t kQH  = 64u;
    constexpr uint32_t kQHS = kQH + 4u;  // 68 floats (272 B)
    union alignas(16) PrepScratch {
        struct {
            float Am[kC * kAS];   // 17,408 B
            float Ls[3u * 256u];  //  3,072 B
            float Ts[3u * 256u];  //  3,072 B
        } inv;                    // 23,552 B
        float    Qs[kC * kQHS];       // 17,408 B (live during Step 1 only; kMode 0)
        uint16_t Qb[kC * (kD + 8u)];  // 17,408 B BF16 Q (live during Step 1 only; kMode 2)
    };
    __shared__ __attribute__((aligned(16))) float Ks[kC * kKS];  // K (then V) tile, swizzled
    __shared__ PrepScratch sh;
    __shared__ float Gs[kC];
    __shared__ float Bs[kC];
    __shared__ float Cs[kC];  // beta * exp(G)
    constexpr bool kQsc = (kMode == 4u || kMode == 8u);
    [[maybe_unused]] __shared__ __attribute__((aligned(16))) float Qsc[kQsc ? kC : 1u];
    // kMode 8: per-chunk-row |max| (F32 bits, ds_max_u32) of W (0..63), U (64..127), P (128..191).
    [[maybe_unused]] __shared__ __attribute__((aligned(16))) uint32_t Rm[kMode == 8u ? 3u * kC : 1u];
    static_assert(kC * kKS * sizeof(float) + sizeof(PrepScratch) +
                          (3u * kC + (kQsc ? kC : 1u) + (kMode == 8u ? 3u * kC : 1u)) * sizeof(float) <=
                      65536u,
                  "k_gdn_chunk_prep_opt LDS must stay <= 64 KiB");  // kMode 8: 33,792 + 23,552 + 768 + 256 + 768
    static_assert(kMode <= 11u, "k_gdn_chunk_prep_opt: unknown Step (1) mode");
    static_assert(!kW7 || kMode == 0u || kMode == 10u || kMode == 11u,
                  "k_gdn_chunk_prep_opt: the W7 V prefetch exists for kMode 0 / 10 / 11 only");
    static_assert(kMode != 10u || kW7, "k_gdn_chunk_prep_opt: kMode 10 (W8) is always paired with the W7 V prefetch");

    // Stall-avoidance padding blocks (launch_prep pads gx past gx_real): exit first (block-uniform, before any barrier).
    if (blockIdx.x >= gx_real) return;
    uint32_t tc = 0u, n = 0u, ws_base = 0u;
    if (tok_end == kNoSubChunk) {
        if (!locate_chunk(cu_seqlens, num_seqs, blockIdx.x, tc, n)) return;  // uniform over the block
    } else if (!locate_chunk_sub(cu_seqlens, blockIdx.x, tok_begin, tok_end, tc, n, ws_base)) {
        return;  // uniform
    }
    // q/k/v/beta/g stay indexed by global token tc; W/U/P are sub-chunk-local: rebase so row (tc + i) lands at
    // workspace row (tc + i - ws_base). Every Wout/Uout/Pout use (incl. apply_A*, prep_step1_w3p) is covered.
    [[maybe_unused]] float* __restrict__ Wout = Wbase - uint64_t(ws_base) * nv * kD;
    [[maybe_unused]] float* __restrict__ Uout = Ubase - uint64_t(ws_base) * nv * kD;
    [[maybe_unused]] float* __restrict__ Pout = Pbase - uint64_t(ws_base) * nv * kC;
    // kMode 8 compact outputs, rebased exactly like Wout / Uout / Pout (row index ri(tc, i, nv, h) is global).
    [[maybe_unused]] uint16_t* Wqo = nullptr;
    [[maybe_unused]] uint16_t* Uqo = nullptr;
    [[maybe_unused]] uint16_t* Pqo = nullptr;
    [[maybe_unused]] float*    Wso = nullptr;
    [[maybe_unused]] float*    Uso = nullptr;
    [[maybe_unused]] float*    Pso = nullptr;
    if constexpr (kMode == 8u) {
        Wqo = reinterpret_cast<uint16_t*>(Wbase) - uint64_t(ws_base) * nv * kD;
        Uqo = reinterpret_cast<uint16_t*>(Ubase) - uint64_t(ws_base) * nv * kD;
        Pqo = reinterpret_cast<uint16_t*>(Pbase) - uint64_t(ws_base) * nv * kC;
        Wso = Wsc - uint64_t(ws_base) * nv;
        Uso = Usc - uint64_t(ws_base) * nv;
        Pso = Psc - uint64_t(ws_base) * nv;
    }
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t w    = tid >> 5;
    const uint32_t h    = blockIdx.y;

    if constexpr (kMode == 8u) {
        if (tid < 3u * kC) Rm[tid] = 0u;  // visible at the (1a) barrier, long before the first atomic
    }
    // kMode 0: both 64-dim halves of this thread's Q staging elements (4 float4 per half: rows (tid >> 4) + 16 u, float4
    // column tid & 15) are loaded from global memory NOW, so their latency overlaps the K staging, chunk_gates and the
    // first half's FMAs instead of stalling the two LDS staging steps below (rows >= n are never read: zero).
    [[maybe_unused]] float4 qpre[2][4];
    if constexpr (kMode == 0u) {
#pragma unroll
        for (uint32_t dh = 0u; dh < 2u; ++dh) {
#pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint32_t idx = tid + u * 256u;
                const uint32_t i   = idx >> 4;
                const uint32_t d4  = idx & 15u;
                qpre[dh][u] = (i < n) ? *reinterpret_cast<const float4*>(q + rb(tc, i, nv, h) + (dh * 16u + d4) * 4u)
                                      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    }
    stage_rows<true>(k, Ks, tc, n, nv, h, tid);
    if constexpr (kMode == 3u || kMode == 11u) {
        // (1) exact FP32 L + wmma3 P; includes chunk_gates (Ks, Gs, Bs visible) and Cs. [P16-W9] kMode 11 = kMode 3 + kW7.
        prep_step1_w3p(q, g, beta, Ks, sh.inv.Am, Gs, Bs, Cs, Pout, tc, n, nv, h, tid);
    } else if constexpr (kMode == 9u) {
        // (1) L_raw and P_raw on pow2-scaled (hi, lo) FP16 3-term WMMA; includes chunk_gates (Ks, Gs, Bs visible) and Cs.
        //     Steps (2) .. (4) are exactly those of mode 0 / 3 (exact FP32 A, wmma3 W / U on the F32 workspace).
        prep_step1_f16_hl(q, g, beta, Ks, sh.inv.Am, Gs, Bs, Cs, Pout, tc, n, nv, h, tid);
    } else if constexpr (kMode == 10u) {
        // [P16-W8] (1) exact FP32 L_raw (prep<0>'s order) + P_raw on the (hi, lo) FP16 WMMA; includes chunk_gates and Cs.
        prep_step1_w8(q, g, beta, Ks, sh.inv.Am, Gs, Bs, Cs, Pout, tc, n, nv, h, tid);
    } else {
        chunk_gates(g, beta, Gs, Bs, tc, n, nv, h, tid);  // barrier inside: Ks, Gs, Bs visible
        if (tid < kC) Cs[tid] = tid < n ? Bs[tid] * expf(Gs[tid]) : 0.0f;
    }

    if constexpr (kMode == 1u || kMode == 5u || kMode == 6u) {
        // (1) wmma3 / tensor FP16 / per-row-col FP16 WMMA for L_raw and P_raw. No barrier inside: tile slots are
        //     wave-uniform and every Am / Pout element is written by exactly one lane.
        const uint32_t r16 = lane & 15u;
        const uint32_t hh  = lane >> 4;
#pragma unroll 1
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t slot  = w + pass * 8u;
            const uint32_t ti    = slot >> 2;
            const uint32_t tj    = slot & 3u;
            const bool     calc  = (tj <= ti) && (ti * 16u < n);  // wave-uniform
            v8f32          accL  = zero8();
            v8f32          accP  = zero8();
            if (calc) {
                const uint32_t ia   = ti * 16u + r16;  // A row (K / Q row i)
                const uint32_t ib   = tj * 16u + r16;  // B column (K row j)
                const bool     q_ok = ia < n;
                const float*   qrow = q + rb(tc, q_ok ? ia : 0u, nv, h) + hh * 8u;  // clamped: rows >= n may be OOB
#pragma unroll
                for (uint32_t ks = 0u; ks < kD / 16u; ++ks) {
                    const uint32_t d4a = ks * 4u + hh * 2u;
                    v8f32          qv  = load8(qrow + ks * 16u);
                    if (!q_ok) qv = zero8();  // select, never multiply-by-zero
                    if constexpr (kMode == 5u || kMode == 6u) {
                        const uint32_t swa = (ia >> 2) & 7u;
                        const uint32_t swb = (ib >> 2) & 7u;
                        const float*   pa  = Ks + ia * kKS;
                        const float*   pb  = Ks + ib * kKS;
                        const float4   ak0 = *reinterpret_cast<const float4*>(pa + ((d4a ^ swa) * 4u));
                        const float4   ak1 = *reinterpret_cast<const float4*>(pa + (((d4a + 1u) ^ swa) * 4u));
                        const float4   bk0 = *reinterpret_cast<const float4*>(pb + ((d4a ^ swb) * 4u));
                        const float4   bk1 = *reinterpret_cast<const float4*>(pb + (((d4a + 1u) ^ swb) * 4u));
                        v8f32          ak, bk;
                        ak[0] = ak0.x; ak[1] = ak0.y; ak[2] = ak0.z; ak[3] = ak0.w;
                        ak[4] = ak1.x; ak[5] = ak1.y; ak[6] = ak1.z; ak[7] = ak1.w;
                        bk[0] = bk0.x; bk[1] = bk0.y; bk[2] = bk0.z; bk[3] = bk0.w;
                        bk[4] = bk1.x; bk[5] = bk1.y; bk[6] = bk1.z; bk[7] = bk1.w;
                        if constexpr (kMode == 6u) {
                            float ibs, sbs;
                            f16_tile_scale(row_amax8(bk), ibs, sbs);
                            const v8f16 bkf = f32_to_f16_scale(bk, ibs);
                            accL            = wmma_f16_rc(ak, bkf, sbs, hh, accL);
                            accP            = wmma_f16_rc(qv, bkf, sbs, hh, accP);
                        } else {
                            const float mb = wave32_amax8(bk);
                            if (mb > 0.0f) {
                                float ibs, sbs;
                                f16_tile_scale(mb, ibs, sbs);
                                const v8f16 bkf = f32_to_f16_scale(bk, ibs);
                                accL            = wmma_f16_a_scaled_b_tile(ak, bkf, sbs, accL);
                                accP            = wmma_f16_a_scaled_b_tile(qv, bkf, sbs, accP);
                            }
                        }
                    } else {
                        const HL bk = frag_hl_swz(Ks, ib, d4a);
                        const HL ak = frag_hl_swz(Ks, ia, d4a);
                        const HL aq = split_hl(qv);
                        accL        = wmma3(accL, ak, bk);
                        accP        = wmma3(accP, aq, bk);
                    }
                }
            }
            // acc[e] = C[i = 16 ti + 8 hh + e][j = 16 tj + r16].
            const uint32_t j = tj * 16u + r16;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t i  = ti * 16u + hh * 8u + e;
                float          lv = 0.0f;
                float          pv = 0.0f;
                if (calc) {  // wave-uniform; j <= i is the per-lane triangle test (expf argument kept finite)
                    const float ex = expf((j <= i) ? Gs[i] - Gs[j] : 0.0f);
                    lv             = (j < i) ? -(Bs[i] * accL[e]) * ex : 0.0f;
                    pv             = (j <= i) ? accP[e] * ex : 0.0f;
                }
                sh.inv.Am[i * kAS + j] = (i < n) ? ((i == j) ? 1.0f : lv) : 0.0f;
                if (i < n) Pout[ri(tc, i, nv, h) * kC + j] = pv;
            }
        }
    } else if constexpr (kMode == 2u || kMode == 4u || kMode == 7u || kMode == 8u) {
        constexpr uint32_t kQbS = kD + 8u;  // 136 bf16/f16 (272 B) per staged Q row
        // kMode 8: P tiles kept in registers across (1c) until the per-row P max is known (see (1b-8) / (1d-8)).
        [[maybe_unused]] v8f32    pvk[2];
        [[maybe_unused]] uint32_t pti[2] = {0u, 0u};
        [[maybe_unused]] uint32_t ptj[2] = {0u, 0u};
        [[maybe_unused]] bool     pact[2] = {false, false};
        pvk[0] = zero8();
        pvk[1] = zero8();
        // (1a) Q -> BF16/F16 LDS (single global read of Q; rows >= n zero). For kMode == 4u, compute per-row amax
        //      into Qsc[i] and scale Q to [-16384, +16384] in FP16 for dynamic-range invariance (kMode 8: exact
        //      power-of-two row scale, row max in [2^14, 2^15)).
        if constexpr (kQsc) {
#pragma unroll
            for (uint32_t it = 0u; it < 8u; ++it) {
                const uint32_t i   = w + it * 8u;
                float4         val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (i < n) val = *reinterpret_cast<const float4*>(q + rb(tc, i, nv, h) + lane * 4u);
                float am = fmaxf(fmaxf(fabsf(val.x), fabsf(val.y)), fmaxf(fabsf(val.z), fabsf(val.w)));
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
                float inv_q, sc_q;
                if constexpr (kMode == 8u) {
                    f16_pow2_scale(am, inv_q, sc_q);
                } else {
                    f16_tile_scale(am, inv_q, sc_q);
                }
                if (lane == 0u) Qsc[i] = sc_q;
                _Float16* qp = reinterpret_cast<_Float16*>(sh.Qb + i * kQbS + lane * 4u);
                qp[0] = static_cast<_Float16>(fminf(fmaxf(val.x * inv_q, -65504.0f), 65504.0f));
                qp[1] = static_cast<_Float16>(fminf(fmaxf(val.y * inv_q, -65504.0f), 65504.0f));
                qp[2] = static_cast<_Float16>(fminf(fmaxf(val.z * inv_q, -65504.0f), 65504.0f));
                qp[3] = static_cast<_Float16>(fminf(fmaxf(val.w * inv_q, -65504.0f), 65504.0f));
            }
        } else {
            for (uint32_t idx = tid; idx < kC * (kD / 4u); idx += 256u) {
                const uint32_t i   = idx >> 5;
                const uint32_t d4  = idx & 31u;
                float4         val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (i < n) val = *reinterpret_cast<const float4*>(q + rb(tc, i, nv, h) + d4 * 4u);
                *reinterpret_cast<uint2*>(sh.Qb + i * kQbS + d4 * 4u) =
                    make_uint2(bf_pack2(val.x, val.y), bf_pack2(val.z, val.w));
            }
        }
        q4_lds_barrier();

        // (1b) P_raw = Q K^T on BF16/F16 WMMA over the 10 lower-triangular 16x16 tiles; the epilogue scales by
        //      e^{G_i - G_j} and writes every Pout element of rows < n of those tiles (0 above the diagonal).
        if constexpr (kMode == 8u) {
            // (1b-8) P = (Q K^T) e^{G_i - G_j} on single-pass FP16 WMMA: A = per-row pow2-scaled FP16 Q (Qb / Qsc),
            //        B = per-column (K row j) per-16-d-slice pow2-scaled FP16 K; FP32 accumulation, FP32 epilogue.
            //        Tile e = w + 8 pass (< 10) of the compact lower-triangular table. The F32 P values stay in
            //        pvk[pass]; their per-row |max| over the tile's 16 columns goes to Rm[128 + i] (ds_max_u32).
            const uint32_t r16 = lane & 15u;
            const uint32_t hh  = lane >> 4;
#pragma unroll
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                const uint32_t e  = w + pass * 8u;
                const uint32_t ti = (e >= 6u) ? 3u : ((e >= 3u) ? 2u : ((e >= 1u) ? 1u : 0u));
                const uint32_t tj = e - ti * (ti + 1u) / 2u;
                pti[pass]         = ti;
                ptj[pass]         = tj;
                pact[pass]        = (e < 10u) && (ti * 16u < n);  // wave-uniform
                if (pact[pass]) {
                    v8f32          accP = zero8();
                    const uint32_t ia   = ti * 16u + r16;
                    const uint32_t ib   = tj * 16u + r16;
                    const uint32_t swb  = (ib >> 2) & 7u;
                    const float*   pb   = Ks + ib * kKS;
#pragma unroll
                    for (uint32_t ks = 0u; ks < kD / 16u; ++ks) {
                        const uint4    qa  = *reinterpret_cast<const uint4*>(sh.Qb + ia * kQbS + ks * 16u + hh * 8u);
                        const uint32_t d4a = ks * 4u + hh * 2u;
                        const float4   bk0 = *reinterpret_cast<const float4*>(pb + ((d4a ^ swb) * 4u));
                        const float4   bk1 = *reinterpret_cast<const float4*>(pb + (((d4a + 1u) ^ swb) * 4u));
                        v8f32          bk;
                        bk[0] = bk0.x;
                        bk[1] = bk0.y;
                        bk[2] = bk0.z;
                        bk[3] = bk0.w;
                        bk[4] = bk1.x;
                        bk[5] = bk1.y;
                        bk[6] = bk1.z;
                        bk[7] = bk1.w;
                        float ibs, sbs;
                        f16_pow2_scale(row_amax8(bk), ibs, sbs);  // per column j (= lane & 15), this d slice
                        const v8f32 p = wmma_f16(__builtin_bit_cast(v8f16, qa), f32_to_f16_pow2(bk, ibs), zero8());
#pragma unroll
                        for (uint32_t ee = 0u; ee < 8u; ++ee) accP[ee] = fmaf(p[ee], sbs, accP[ee]);
                    }
                    const uint32_t j = tj * 16u + r16;
#pragma unroll
                    for (uint32_t e2 = 0u; e2 < 8u; ++e2) {
                        const uint32_t i  = ti * 16u + hh * 8u + e2;
                        const float    ex = expf((j <= i) ? Gs[i] - Gs[j] : 0.0f);  // argument kept finite
                        pvk[pass][e2]     = (i < n && j <= i) ? accP[e2] * Qsc[i] * ex : 0.0f;
                    }
                    const float m = rows8_amax16(pvk[pass], lane);
                    if ((lane & 1u) == 0u) {
                        atomicMax(Rm + 2u * kC + ti * 16u + hh * 8u + ((lane >> 1) & 7u), __float_as_uint(m));
                    }
                }
            }
            // Tiles strictly above the diagonal: zero halves (4 halves = 8 B per (row, float4 column cb)).
            for (uint32_t idx = tid; idx < kC * 16u; idx += 256u) {
                const uint32_t i  = idx >> 4;
                const uint32_t cb = idx & 15u;
                if (i < n && cb * 4u >= ((i >> 4) + 1u) * 16u) {
                    *reinterpret_cast<uint2*>(Pqo + ri(tc, i, nv, h) * kC + cb * 4u) = make_uint2(0u, 0u);
                }
            }
        } else {
            const uint32_t r16 = lane & 15u;
            const uint32_t hh  = lane >> 4;
#pragma unroll 1
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                const uint32_t e = w + pass * 8u;
                if (e < 10u) {  // wave-uniform
                    const uint32_t ti = (e >= 6u) ? 3u : ((e >= 3u) ? 2u : ((e >= 1u) ? 1u : 0u));
                    const uint32_t tj = e - ti * (ti + 1u) / 2u;
                    if (ti * 16u < n) {  // wave-uniform
                        v8f32          accP = zero8();
                        const uint32_t ia   = ti * 16u + r16;
                        const uint32_t ib   = tj * 16u + r16;
                        const uint32_t swb  = (ib >> 2) & 7u;
                        const float*   pb   = Ks + ib * kKS;
#pragma unroll
                        for (uint32_t ks = 0u; ks < kD / 16u; ++ks) {
                            const uint4 qa = *reinterpret_cast<const uint4*>(sh.Qb + ia * kQbS + ks * 16u + hh * 8u);
                            if constexpr (kMode == 4u) {
                                const uint32_t d4a = ks * 4u + hh * 2u;
                                const float4   bk0 = *reinterpret_cast<const float4*>(pb + ((d4a ^ swb) * 4u));
                                const float4   bk1 = *reinterpret_cast<const float4*>(pb + (((d4a + 1u) ^ swb) * 4u));
                                v8f32          bk;
                                bk[0] = bk0.x; bk[1] = bk0.y; bk[2] = bk0.z; bk[3] = bk0.w;
                                bk[4] = bk1.x; bk[5] = bk1.y; bk[6] = bk1.z; bk[7] = bk1.w;
                                const float mb = wave32_amax8(bk);
                                if (mb > 0.0f) {
                                    float ibs, sbs;
                                    f16_tile_scale(mb, ibs, sbs);
                                    const v8f32 p = wmma_f16(__builtin_bit_cast(v8f16, qa), f32_to_f16_scale(bk, ibs), zero8());
#pragma unroll
                                    for (uint32_t ee = 0u; ee < 8u; ++ee) accP[ee] = fmaf(p[ee], sbs, accP[ee]);
                                }
                            } else {
                                const v8bf16 bk = frag_bf_swz(Ks, ib, ks * 4u + hh * 2u);
                                accP            = wmma_bf16(__builtin_bit_cast(v8bf16, qa), bk, accP);
                            }
                        }
                        const uint32_t j = tj * 16u + r16;
#pragma unroll
                        for (uint32_t e2 = 0u; e2 < 8u; ++e2) {
                            const uint32_t i = ti * 16u + hh * 8u + e2;
                            if (i < n) {
                                const float ex    = expf((j <= i) ? Gs[i] - Gs[j] : 0.0f);
                                const float pv_un = (kMode == 4u) ? (accP[e2] * Qsc[i]) : accP[e2];
                                Pout[ri(tc, i, nv, h) * kC + j] = (j <= i) ? pv_un * ex : 0.0f;
                            }
                        }
                    }
                }
            }
            // Tiles strictly above the diagonal: zeros (float4 column cb covers cols 4 cb .. 4 cb + 3).
            for (uint32_t idx = tid; idx < kC * 16u; idx += 256u) {
                const uint32_t i  = idx >> 4;
                const uint32_t cb = idx & 15u;
                if (i < n && cb * 4u >= ((i >> 4) + 1u) * 16u) {
                    *reinterpret_cast<float4*>(Pout + ri(tc, i, nv, h) * kC + cb * 4u) =
                        make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
        }

        // (1c) L_raw = K K^T, exact FP32 ascending-d fmaf, 4x4 register micro-tiles (Ks only; Qb is not touched).
        auto fma4 = [](float acc, const float4& u, const float4& vv) {
            acc = fmaf(u.x, vv.x, acc);
            acc = fmaf(u.y, vv.y, acc);
            acc = fmaf(u.z, vv.z, acc);
            acc = fmaf(u.w, vv.w, acc);
            return acc;
        };
        float    fin[2][4];  // off-diagonal threads: raw L for rows 4 by + 2 half + a, cols 4 bx + b
        float    dg[6];      // diagonal-block threads: raw L (1,0) (2,0) (2,1) (3,0) (3,1) (3,2)
        uint32_t by = 0u, bx = 0u, half = 0u;
#pragma unroll
        for (uint32_t a = 0u; a < 2u; ++a) {
#pragma unroll
            for (uint32_t b = 0u; b < 4u; ++b) fin[a][b] = 0.0f;
        }
#pragma unroll
        for (uint32_t e = 0u; e < 6u; ++e) dg[e] = 0.0f;
        if (tid < 240u) {
            const uint32_t u = tid >> 1;
            half             = tid & 1u;
            by               = static_cast<uint32_t>((1.0f + sqrtf(8.0f * static_cast<float>(u) + 1.0f)) * 0.5f);
            if (by * (by - 1u) / 2u > u) --by;
            if ((by + 1u) * by / 2u <= u) ++by;
            bx                = u - by * (by - 1u) / 2u;  // 0 <= bx < by <= 15
            const uint32_t i0 = by * 4u;
            const uint32_t j0 = bx * 4u;
            float          acc[4][4];
#pragma unroll
            for (uint32_t a = 0u; a < 4u; ++a) {
#pragma unroll
                for (uint32_t b = 0u; b < 4u; ++b) acc[a][b] = 0.0f;
            }
            if (i0 < n) {
                const uint32_t sw_i = by & 7u;
                const uint32_t sw_j = bx & 7u;
#pragma unroll 2
                for (uint32_t d4 = 0u; d4 < 16u; ++d4) {
                    const uint32_t dg4 = half * 16u + d4;
                    float4         ak[4], bk[4];
#pragma unroll
                    for (uint32_t a = 0u; a < 4u; ++a) {
                        ak[a] = *reinterpret_cast<const float4*>(Ks + (i0 + a) * kKS + ((dg4 ^ sw_i) * 4u));
                        bk[a] = *reinterpret_cast<const float4*>(Ks + (j0 + a) * kKS + ((dg4 ^ sw_j) * 4u));
                    }
#pragma unroll
                    for (uint32_t a = 0u; a < 4u; ++a) {
#pragma unroll
                        for (uint32_t b = 0u; b < 4u; ++b) acc[a][b] = fma4(acc[a][b], ak[a], bk[b]);
                    }
                }
            }
            // Lane pair (2u, 2u + 1): half 0 finalizes rows 0, 1 and half 1 rows 2, 3 (sum of the two d halves).
#pragma unroll
            for (uint32_t a = 0u; a < 2u; ++a) {
#pragma unroll
                for (uint32_t b = 0u; b < 4u; ++b) {
                    const float send = half ? acc[a][b] : acc[a + 2u][b];
                    const float recv = __shfl_xor(send, 1, 32);
                    fin[a][b]        = (half ? acc[a + 2u][b] : acc[a][b]) + recv;
                }
            }
        } else {
            const uint32_t dr = tid - 240u;
            const uint32_t r0 = dr * 4u;
            if (r0 < n) {
                const uint32_t sw = dr & 7u;
#pragma unroll 2
                for (uint32_t d4 = 0u; d4 < kD / 4u; ++d4) {
                    float4 rr[4];
#pragma unroll
                    for (uint32_t a = 0u; a < 4u; ++a) {
                        rr[a] = *reinterpret_cast<const float4*>(Ks + (r0 + a) * kKS + ((d4 ^ sw) * 4u));
                    }
                    dg[0] = fma4(dg[0], rr[1], rr[0]);
                    dg[1] = fma4(dg[1], rr[2], rr[0]);
                    dg[2] = fma4(dg[2], rr[2], rr[1]);
                    dg[3] = fma4(dg[3], rr[3], rr[0]);
                    dg[4] = fma4(dg[4], rr[3], rr[1]);
                    dg[5] = fma4(dg[5], rr[3], rr[2]);
                }
            }
        }
        q4_lds_barrier();  // everyone is done reading Qb -> the inverse scratch (Am) may be overwritten

        if constexpr (kMode == 8u) {
            // (1d-8) P row maxima (Rm[128..191]) are complete: quantize the register tiles with the row pow2 scale
            //        (every column of the 10 lower-triangular tiles of rows < n, incl. the zeros j > i) + row scales.
            const uint32_t r16 = lane & 15u;
            const uint32_t hh  = lane >> 4;
#pragma unroll
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                if (pact[pass]) {  // wave-uniform
                    const v8f32    mx = load8(reinterpret_cast<const float*>(Rm) + 2u * kC + pti[pass] * 16u + hh * 8u);
                    const uint32_t j  = ptj[pass] * 16u + r16;
#pragma unroll
                    for (uint32_t e2 = 0u; e2 < 8u; ++e2) {
                        const uint32_t i = pti[pass] * 16u + hh * 8u + e2;
                        float          inv, s;
                        f16_pow2_scale(mx[e2], inv, s);
                        if (i < n) Pqo[ri(tc, i, nv, h) * kC + j] = f16_bits(pvk[pass][e2] * inv);
                    }
                }
            }
            if (tid < n) {
                float inv, s;
                f16_pow2_scale(__uint_as_float(Rm[2u * kC + tid]), inv, s);
                Pso[ri(tc, tid, nv, h)] = s;
            }
        }

        for (uint32_t idx = tid; idx < kC * kAS; idx += 256u) sh.inv.Am[idx] = 0.0f;
        q4_lds_barrier();

        if (tid < 240u) {
#pragma unroll
            for (uint32_t a = 0u; a < 2u; ++a) {
                const uint32_t i = by * 4u + half * 2u + a;
                if (i < n) {
#pragma unroll
                    for (uint32_t b = 0u; b < 4u; ++b) {
                        const uint32_t j       = bx * 4u + b;
                        sh.inv.Am[i * kAS + j] = -(Bs[i] * fin[a][b]) * expf(Gs[i] - Gs[j]);
                    }
                }
            }
        } else {
            const uint32_t r0 = (tid - 240u) * 4u;
#pragma unroll
            for (uint32_t e = 0u; e < 6u; ++e) {
                const uint32_t ii = (e == 0u) ? 1u : ((e < 3u) ? 2u : 3u);
                const uint32_t jj = (e < 2u) ? 0u : ((e == 2u) ? 1u : (e - 3u));
                const uint32_t i  = r0 + ii;
                const uint32_t j  = r0 + jj;
                if (i < n) sh.inv.Am[i * kAS + j] = -(Bs[i] * dg[e]) * expf(Gs[i] - Gs[j]);
            }
        }
        if (tid < n) sh.inv.Am[tid * kAS + tid] = 1.0f;
    } else if constexpr (kMode == 0u) {
        // (1) Exact FP32 ascending-d fmaf for L_raw and P_raw across all 256 threads.
        uint32_t by = static_cast<uint32_t>(sqrtf(static_cast<float>(tid) + 0.5f));
        if (by * by > tid) --by;
        if ((by + 1u) * (by + 1u) <= tid) ++by;
        const uint32_t rem = tid - by * by;
        const uint32_t bx  = rem >> 1;
        const uint32_t sub = (bx == by) ? 1u : (rem & 1u);
        const uint32_t i0  = by * 4u + sub * 2u;
        const uint32_t j0  = bx * 4u;

        float accL[2][4];
        float accP[2][4];
#pragma unroll
        for (uint32_t a = 0u; a < 2u; ++a) {
#pragma unroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                accL[a][b] = 0.0f;
                accP[a][b] = 0.0f;
            }
        }
        float d_a = 0.0f;
        float d_b = 0.0f;

#pragma unroll
        for (uint32_t dh = 0u; dh < 2u; ++dh) {
            const uint32_t d4_base = dh * 16u;
            // Stage this half's Q (prefetched into qpre[dh] at the top of the kernel; element (u, tid) is
            // row (tid >> 4) + 16 u, float4 column tid & 15, swizzled exactly as before).
#pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint32_t idx     = tid + u * 256u;
                const uint32_t i       = idx >> 4;
                const uint32_t d4      = idx & 15u;
                const uint32_t d4_phys = d4 ^ ((i >> 2) & 7u);
                *reinterpret_cast<float4*>(sh.Qs + i * kQHS + d4_phys * 4u) = qpre[dh][u];
            }
            q4_lds_barrier();

            if (i0 < n) {
                const uint32_t sw_i0 = (i0 >> 2) & 7u;
                const uint32_t sw_j0 = (j0 >> 2) & 7u;
                // Two-stage software pipeline over the 16 float4 columns (fully unrolled, every index compile-time):
                // the 8 LDS float4 of column d4 + 1 are issued before the 64 FMAs of column d4. Each accumulator keeps its
                // ascending-d fmaf chain (x, y, z, w per float4, d4 = 0..15 then the second half): 0-bit-diff.
                struct Frag {
                    float4 ak0, ak1, aq0, aq1, bk0, bk1, bk2, bk3;
                };
                auto load_frag = [&](uint32_t d4) -> Frag {
                    const uint32_t dq = d4 ^ sw_i0;
                    const uint32_t dk = (d4_base + d4) ^ sw_i0;
                    const uint32_t db = (d4_base + d4) ^ sw_j0;
                    Frag           f;
                    f.ak0 = *reinterpret_cast<const float4*>(Ks + (i0 + 0u) * kKS + dk * 4u);
                    f.ak1 = *reinterpret_cast<const float4*>(Ks + (i0 + 1u) * kKS + dk * 4u);
                    f.aq0 = *reinterpret_cast<const float4*>(sh.Qs + (i0 + 0u) * kQHS + dq * 4u);
                    f.aq1 = *reinterpret_cast<const float4*>(sh.Qs + (i0 + 1u) * kQHS + dq * 4u);
                    f.bk0 = *reinterpret_cast<const float4*>(Ks + (j0 + 0u) * kKS + db * 4u);
                    f.bk1 = *reinterpret_cast<const float4*>(Ks + (j0 + 1u) * kKS + db * 4u);
                    f.bk2 = *reinterpret_cast<const float4*>(Ks + (j0 + 2u) * kKS + db * 4u);
                    f.bk3 = *reinterpret_cast<const float4*>(Ks + (j0 + 3u) * kKS + db * 4u);
                    return f;
                };
                Frag cur = load_frag(0u);
#pragma unroll
                for (uint32_t d4 = 0u; d4 < 16u; ++d4) {
                    Frag nxt = cur;
                    if (d4 + 1u < 16u) nxt = load_frag(d4 + 1u);
                    accL[0][0] = fma4(accL[0][0], cur.ak0, cur.bk0);
                    accL[0][1] = fma4(accL[0][1], cur.ak0, cur.bk1);
                    accL[0][2] = fma4(accL[0][2], cur.ak0, cur.bk2);
                    accL[0][3] = fma4(accL[0][3], cur.ak0, cur.bk3);
                    accL[1][0] = fma4(accL[1][0], cur.ak1, cur.bk0);
                    accL[1][1] = fma4(accL[1][1], cur.ak1, cur.bk1);
                    accL[1][2] = fma4(accL[1][2], cur.ak1, cur.bk2);
                    accL[1][3] = fma4(accL[1][3], cur.ak1, cur.bk3);
                    accP[0][0] = fma4(accP[0][0], cur.aq0, cur.bk0);
                    accP[0][1] = fma4(accP[0][1], cur.aq0, cur.bk1);
                    accP[0][2] = fma4(accP[0][2], cur.aq0, cur.bk2);
                    accP[0][3] = fma4(accP[0][3], cur.aq0, cur.bk3);
                    accP[1][0] = fma4(accP[1][0], cur.aq1, cur.bk0);
                    accP[1][1] = fma4(accP[1][1], cur.aq1, cur.bk1);
                    accP[1][2] = fma4(accP[1][2], cur.aq1, cur.bk2);
                    accP[1][3] = fma4(accP[1][3], cur.aq1, cur.bk3);
                    cur = nxt;
                }
            }
            if (w == 0u) {
                // Branchless diagonal-pair dots (was a lane-divergent if / else): lanes 0..15 (!diag) accumulate
                // d_a += K1 . K0, d_b += Q1 . K0; lanes 16..31 (diag) d_a += Q0 . K0, d_b += Q1 . K1. All four rows are
                // loaded by every lane and the operand pair is SELECTed; fmaf is symmetric in its multiplicands, so every
                // dot keeps its exact ascending-d fmaf chain (bit-identical).
                const uint32_t k_blk      = lane & 15u;
                const uint32_t r_base     = k_blk * 4u;
                const bool     is_diag_pp = (lane >= 16u);
                if (r_base < n) {
                    const uint32_t sw = k_blk & 7u;
#pragma unroll
                    for (uint32_t d4 = 0u; d4 < 16u; ++d4) {
                        const uint32_t dq = d4 ^ sw;
                        const uint32_t dk = (d4_base + d4) ^ sw;
                        const float4   k0 = *reinterpret_cast<const float4*>(Ks + (r_base + 0u) * kKS + dk * 4u);
                        const float4   k1 = *reinterpret_cast<const float4*>(Ks + (r_base + 1u) * kKS + dk * 4u);
                        const float4   q0 = *reinterpret_cast<const float4*>(sh.Qs + (r_base + 0u) * kQHS + dq * 4u);
                        const float4   q1 = *reinterpret_cast<const float4*>(sh.Qs + (r_base + 1u) * kQHS + dq * 4u);
                        const float4   xa = is_diag_pp ? q0 : k1;
                        const float4   yb = is_diag_pp ? k1 : k0;
                        d_a               = fma4(d_a, xa, k0);
                        d_b               = fma4(d_b, q1, yb);
                    }
                }
            }
            q4_lds_barrier();
        }

        // Now sh.Qs is dead -> initialize sh.inv.Am to 0 (float4 stores; kC * kAS is a multiple of 4 and the union is
        // 16 B aligned) before scattering L into Am.
        for (uint32_t idx = tid; idx < kC * kAS / 4u; idx += 256u) {
            reinterpret_cast<float4*>(sh.inv.Am)[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        q4_lds_barrier();

        if (i0 < n) {
#pragma unroll
            for (uint32_t a = 0u; a < 2u; ++a) {
                const uint32_t i = i0 + a;
                if (i < n) {
                    float pr[4];
#pragma unroll
                    for (uint32_t b = 0u; b < 4u; ++b) {
                        const uint32_t j = j0 + b;
                        if (j <= i) {
                            const float ex = expf(Gs[i] - Gs[j]);
                            if (j < i) sh.inv.Am[i * kAS + j] = -(Bs[i] * accL[a][b]) * ex;
                            pr[b] = accP[a][b] * ex;
                        } else {
                            pr[b] = 0.0f;
                        }
                    }
                    *reinterpret_cast<float4*>(Pout + ri(tc, i, nv, h) * kC + j0) =
                        make_float4(pr[0], pr[1], pr[2], pr[3]);
                }
            }
        }
        if (w == 0u) {
            const uint32_t k_blk  = lane & 15u;
            const uint32_t r_base = k_blk * 4u;
            if (lane < 16u) {
                const uint32_t i = r_base + 1u;
                const uint32_t j = r_base;
                if (i < n) {
                    const float ex           = expf(Gs[i] - Gs[j]);
                    sh.inv.Am[i * kAS + j]   = -(Bs[i] * d_a) * ex;
                    Pout[ri(tc, i, nv, h) * kC + j] = d_b * ex;
                }
            } else {
                if (r_base < n) {
                    float* pr0 = Pout + ri(tc, r_base, nv, h) * kC + r_base;
                    pr0[0]     = d_a;
                    pr0[1]     = 0.0f;
                    pr0[2]     = 0.0f;
                    pr0[3]     = 0.0f;
                }
                if (r_base + 1u < n) {
                    float* pr1 = Pout + ri(tc, r_base + 1u, nv, h) * kC + r_base;
                    pr1[1]     = d_b;
                    pr1[2]     = 0.0f;
                    pr1[3]     = 0.0f;
                }
            }
        }
        for (uint32_t idx = tid; idx < 120u * 4u; idx += 256u) {
            const uint32_t u  = idx >> 2;
            const uint32_t a  = idx & 3u;
            uint32_t       ty = static_cast<uint32_t>((sqrtf(8.0f * static_cast<float>(u) + 1.0f) - 1.0f) * 0.5f + 1e-4f);
            while ((ty + 1u) * (ty + 2u) / 2u <= u) ++ty;
            while (ty * (ty + 1u) / 2u > u) --ty;
            const uint32_t tx   = u - ty * (ty + 1u) / 2u;
            const uint32_t by_u = 14u - ty;
            const uint32_t bx_u = 15u - tx;
            const uint32_t row  = by_u * 4u + a;
            if (row < n) {
                *reinterpret_cast<float4*>(Pout + ri(tc, row, nv, h) * kC + bx_u * 4u) =
                    make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        if (tid < n) sh.inv.Am[tid * kAS + tid] = 1.0f;
    }
    q4_lds_barrier();  // L complete in Am, diag set to 1.0

    // [P16-W7] V tile of Step (4) prefetched into registers (element u of this thread = stage_rows' idx = tid + 256 u: row
    // (tid >> 5) + 8 u, float4 column tid & 31; rows >= n zero). Constant-indexed, fully unrolled -> no private memory.
    [[maybe_unused]] float4 vpre[kW7 ? 8u : 1u];
    if constexpr (kW7) {
#pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) {
            const uint32_t idx = tid + u * 256u;
            const uint32_t i   = idx >> 5;
            const uint32_t d4  = idx & 31u;
            vpre[u] = (i < n) ? *reinterpret_cast<const float4*>(v + rb(tc, i, nv, h) + d4 * 4u)
                              : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    // (2) A = (I - L)^-1: waves 0..3 invert the four diagonal 16x16 blocks independently (wave-local s_wait_dscnt 0).
    if (w < 4u) {
        const uint32_t b = w * 16u;
        for (uint32_t i = 2u; i < 16u; ++i) {
            const bool on  = (lane < i);
            float      nv0 = 0.0f;
            if (on) {
                const uint32_t r = b + i;
                const uint32_t c = b + lane;
                float          a = sh.inv.Am[r * kAS + c];
                for (uint32_t k_idx = lane + 1u; k_idx < i; ++k_idx) {
                    a = fmaf(sh.inv.Am[r * kAS + (b + k_idx)], sh.inv.Am[(b + k_idx) * kAS + c], a);
                }
                nv0 = a;
            }
            q4_wave_lds_wait();
            if (on) sh.inv.Am[(b + i) * kAS + (b + lane)] = nv0;
            q4_wave_lds_wait();
        }
    }
    {
        const uint32_t br = tid >> 4;
        const uint32_t bc = tid & 15u;
        sh.inv.Ls[0u * 256u + tid] = sh.inv.Am[(32u + br) * kAS + (16u + bc)];
        sh.inv.Ls[1u * 256u + tid] = sh.inv.Am[(48u + br) * kAS + (16u + bc)];
        sh.inv.Ls[2u * 256u + tid] = sh.inv.Am[(48u + br) * kAS + (32u + bc)];
    }
    q4_lds_barrier();

    // Off-diagonal 16x16 block products C[br, bc] = sum_k X[br, k] Y[k, bc] (ascending-k fmaf chain, bit-identical
    // to the scalar form): the X row is read as 4 ds_load_b128 (row starts are 272 B / 64 B multiples -> 16 B
    // aligned; the 16 lanes of a row share the address -> broadcast), the Y column as 16 scalar reads over
    // consecutive bc (conflict-free). 20 LDS instructions per dot instead of 32.
    auto mul_blk_am = [&](uint32_t px, uint32_t qx, uint32_t py, uint32_t qy, uint32_t br, uint32_t bc) {
        return dot16_rc(sh.inv.Am + (px * 16u + br) * kAS + qx * 16u, sh.inv.Am + (py * 16u) * kAS + qy * 16u + bc,
                        kAS);
    };
    auto mul_ls_am = [&](uint32_t l_idx, uint32_t py, uint32_t qy, uint32_t br, uint32_t bc) {
        return dot16_rc(sh.inv.Ls + l_idx * 256u + br * 16u, sh.inv.Am + (py * 16u) * kAS + qy * 16u + bc, kAS);
    };
    auto mul_am_ts = [&](uint32_t px, uint32_t qx, uint32_t t_idx, uint32_t br, uint32_t bc) {
        return dot16_rc(sh.inv.Am + (px * 16u + br) * kAS + qx * 16u, sh.inv.Ts + t_idx * 256u + bc, 16u);
    };

    {
        const uint32_t br = tid >> 4;
        const uint32_t bc = tid & 15u;
        if (n > 16u) sh.inv.Ts[0u * 256u + tid] = mul_blk_am(1u, 0u, 0u, 0u, br, bc);
        if (n > 32u) sh.inv.Ts[1u * 256u + tid] = mul_blk_am(2u, 1u, 1u, 1u, br, bc);
        if (n > 48u) sh.inv.Ts[2u * 256u + tid] = mul_blk_am(3u, 2u, 2u, 2u, br, bc);
        q4_lds_barrier();
        if (16u + br < n) sh.inv.Am[(16u + br) * kAS + (0u + bc)]  = mul_am_ts(1u, 1u, 0u, br, bc);
        if (32u + br < n) sh.inv.Am[(32u + br) * kAS + (16u + bc)] = mul_am_ts(2u, 2u, 1u, br, bc);
        if (48u + br < n) sh.inv.Am[(48u + br) * kAS + (32u + bc)] = mul_am_ts(3u, 3u, 2u, br, bc);
        q4_lds_barrier();

        if (n > 32u) sh.inv.Ts[0u * 256u + tid] = mul_blk_am(2u, 0u, 0u, 0u, br, bc) + mul_ls_am(0u, 1u, 0u, br, bc);
        if (n > 48u) sh.inv.Ts[1u * 256u + tid] = mul_blk_am(3u, 1u, 1u, 1u, br, bc) + mul_ls_am(2u, 2u, 1u, br, bc);
        q4_lds_barrier();
        if (32u + br < n) sh.inv.Am[(32u + br) * kAS + (0u + bc)]  = mul_am_ts(2u, 2u, 0u, br, bc);
        if (48u + br < n) sh.inv.Am[(48u + br) * kAS + (16u + bc)] = mul_am_ts(3u, 3u, 1u, br, bc);
        q4_lds_barrier();

        if (n > 48u) {
            sh.inv.Ts[0u * 256u + tid] = mul_blk_am(3u, 0u, 0u, 0u, br, bc) + mul_ls_am(1u, 1u, 0u, br, bc) +
                                          mul_ls_am(2u, 2u, 0u, br, bc);
        }
        q4_lds_barrier();
        if (48u + br < n) sh.inv.Am[(48u + br) * kAS + (0u + bc)] = mul_am_ts(3u, 3u, 0u, br, bc);
        q4_lds_barrier();
    }

    // (3) W[i] = sum_{j <= i} A[i][j] (beta_j e^{G_j} k_j)
    if constexpr (kMode == 8u) {
        apply_A_rc_h<true>(sh.inv.Am, Ks, Cs, Wqo, Wso, Rm, tc, n, nv, h, w, lane, tid);  // 1 barrier inside
    } else if constexpr (kMode == 6u || kMode == 7u) {
        apply_A_rc<true>(sh.inv.Am, Ks, Cs, Wout, tc, n, nv, h, w, lane);
    } else {
        // kMode 9: W / U stay on the exact wmma3 (F32 workspace, identical to prep_opt<0>), never the FP16 path.
        apply_A<true, (kMode >= 4u && kMode != 9u && kMode != 10u && kMode != 11u), kW7>(sh.inv.Am, Ks, Cs, Wout, tc, n, nv, h, w,
                                                                                        lane);
    }
    q4_lds_barrier();  // everyone is done reading K

    // (4) U[i] = sum_{j <= i} A[i][j] (beta_j v_j): the K tile is reused for V.
    if constexpr (kW7) {
#pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) {
            const uint32_t idx     = tid + u * 256u;
            const uint32_t i       = idx >> 5;
            const uint32_t d4_phys = (idx & 31u) ^ ((i >> 2) & 7u);
            *reinterpret_cast<float4*>(Ks + i * kKS + d4_phys * 4u) = vpre[u];
        }
    } else {
        stage_rows<true>(v, Ks, tc, n, nv, h, tid);
    }
    q4_lds_barrier();
    if constexpr (kMode == 8u) {
        apply_A_rc_h<true>(sh.inv.Am, Ks, Bs, Uqo, Uso, Rm + kC, tc, n, nv, h, w, lane, tid);
    } else if constexpr (kMode == 6u || kMode == 7u) {
        apply_A_rc<true>(sh.inv.Am, Ks, Bs, Uout, tc, n, nv, h, w, lane);
    } else {
        apply_A<true, (kMode >= 4u && kMode != 9u && kMode != 10u && kMode != 11u), kW7>(sh.inv.Am, Ks, Bs, Uout, tc, n, nv, h, w,
                                                                                        lane);
    }
}

// [P16-W10] MAGNETO_Q4_GDN_W10_PREP: exact-FP32 prep (0-bit-diff vs k_gdn_chunk_prep_opt<0u, true>) in 26-32 KiB of static LDS.
struct FragW10 {
    float4 ak0, ak1, aq0, aq1, bk0, bk1, bk2, bk3;
};

union alignas(16) PrepLdsW10 {
    struct S1 {
        float Kh[kC * 64u];  // stride 64, XOR swizzle d4 ^ ((i >> 2) & 7)
        float Qh[kC * 64u];
    } s1;
    struct S234 {
        float Am[kC * kAS];
        float Gs[kC];
        float Bs[kC];
        float Cs[kC];
        union U {
            struct Inv {
                float Ls[3u * 256u];
                float Ts[3u * 256u];
            } inv;
            float tile_w[8][16][16];  // wave-private 16x16 staging for Steps 3 & 4
        } u;
    } s234;
};
static_assert(sizeof(PrepLdsW10) <= 32768u, "PrepLdsW10 must fit 32 KiB");

// Wave-private tile_w staging variant of apply_A<true, false, true> (exact split_hl + wmma3, same accumulation order).
struct KQPfW10 {
    float4 k0, k1, k2, k3, q0, q1, q2, q3;
};
struct Col8W10 {
    float4 r0, r1, r2, r3, r4, r5, r6, r7;
};

// Wave w's coalesced 16 columns of `src` (rows lane>>2 + 8u), by value (no private arrays).
__device__ __forceinline__ float4 load_col_w10(const float* src, uint32_t u, uint32_t tc, uint32_t n, uint32_t nv,
                                               uint32_t h, uint32_t w, uint32_t lane) {
    const uint32_t row = (lane >> 2) + 8u * u;
    const uint32_t col = w * 16u + (lane & 3u) * 4u;
    return (row < n) ? *reinterpret_cast<const float4*>(src + rb(tc, row, nv, h) + col)
                     : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}
__device__ __forceinline__ Col8W10 load_col8_w10(const float* src, uint32_t tc, uint32_t n, uint32_t nv, uint32_t h,
                                                 uint32_t w, uint32_t lane) {
    Col8W10 c;
    c.r0 = load_col_w10(src, 0u, tc, n, nv, h, w, lane);
    c.r1 = load_col_w10(src, 1u, tc, n, nv, h, w, lane);
    c.r2 = load_col_w10(src, 2u, tc, n, nv, h, w, lane);
    c.r3 = load_col_w10(src, 3u, tc, n, nv, h, w, lane);
    c.r4 = load_col_w10(src, 4u, tc, n, nv, h, w, lane);
    c.r5 = load_col_w10(src, 5u, tc, n, nv, h, w, lane);
    c.r6 = load_col_w10(src, 6u, tc, n, nv, h, w, lane);
    c.r7 = load_col_w10(src, 7u, tc, n, nv, h, w, lane);
    return c;
}

__device__ __forceinline__ HL apply_A_w10_ah(const float* Am, uint32_t ti, uint32_t ks, uint32_t r16, uint32_t hh) {
    return split_hl(load8(Am + (ti * 16u + r16) * kAS + ks * 16u + hh * 8u));
}

// One k-step ks (compile-time constant after inlining) of tile_w-staged A @ diag(sc) x; same math/order as the array form.
__device__ __forceinline__ void apply_A_w10_step(const float* Am, const float* sc, float (*tw)[16], float4 x_lo,
                                                 float4 x_hi, uint32_t ks, uint32_t n, uint32_t lane, v8f32& acc0,
                                                 v8f32& acc1, v8f32& acc2, v8f32& acc3) {
    if (ks * 16u >= n) return;  // wave-uniform
    const uint32_t r16 = lane & 15u, hh = lane >> 4;
    const uint32_t r = lane >> 2, c4 = lane & 3u;
    *reinterpret_cast<float4*>(&tw[r][(c4 ^ (r & 3u)) * 4u]) = x_lo;
    const uint32_t r2 = 8u + r;
    *reinterpret_cast<float4*>(&tw[r2][(c4 ^ (r2 & 3u)) * 4u]) = x_hi;
    q4_wave_lds_wait();
    v8f32 bv;
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const uint32_t rr = hh * 8u + e;
        bv[e]             = sc[ks * 16u + rr] * tw[rr][((r16 >> 2) ^ (rr & 3u)) * 4u + (r16 & 3u)];
    }
    q4_wave_lds_wait();
    const HL bh = split_hl(bv);
    if (0u >= ks && 0u * 16u < n) acc0 = wmma3(acc0, apply_A_w10_ah(Am, 0u, ks, r16, hh), bh);
    if (1u >= ks && 1u * 16u < n) acc1 = wmma3(acc1, apply_A_w10_ah(Am, 1u, ks, r16, hh), bh);
    if (2u >= ks && 2u * 16u < n) acc2 = wmma3(acc2, apply_A_w10_ah(Am, 2u, ks, r16, hh), bh);
    if (3u >= ks && 3u * 16u < n) acc3 = wmma3(acc3, apply_A_w10_ah(Am, 3u, ks, r16, hh), bh);
}

__device__ __forceinline__ void apply_A_w10_store(float (*tw)[16], float* out, const v8f32& acc, uint32_t ti,
                                                  uint32_t tc, uint32_t n, uint32_t nv, uint32_t h, uint32_t w,
                                                  uint32_t lane) {
    if (ti * 16u >= n) return;  // wave-uniform
    const uint32_t r16 = lane & 15u, hh = lane >> 4;
    const uint32_t r = lane >> 2, c4 = lane & 3u;
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const uint32_t rr = hh * 8u + e;
        tw[rr][((r16 >> 2) ^ (rr & 3u)) * 4u + (r16 & 3u)] = acc[e];
    }
    q4_wave_lds_wait();
#pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t rr = r + 8u * pass;
        const uint32_t i  = ti * 16u + rr;
        if (i < n) {
            *reinterpret_cast<float4*>(out + rb(tc, i, nv, h) + w * 16u + c4 * 4u) =
                *reinterpret_cast<const float4*>(&tw[rr][(c4 ^ (rr & 3u)) * 4u]);
        }
    }
    q4_wave_lds_wait();
}

// Wave-private tile_w staging variant of apply_A<true, false, true> (exact split_hl + wmma3, same accumulation order).
__device__ __forceinline__ void apply_A_w10(const float* Am, const float* sc, float (*tw)[16], const Col8W10& xw,
                                            float* out, uint32_t tc, uint32_t n, uint32_t nv, uint32_t h, uint32_t w,
                                            uint32_t lane) {
    v8f32 acc0 = zero8(), acc1 = zero8(), acc2 = zero8(), acc3 = zero8();
    apply_A_w10_step(Am, sc, tw, xw.r0, xw.r1, 0u, n, lane, acc0, acc1, acc2, acc3);
    apply_A_w10_step(Am, sc, tw, xw.r2, xw.r3, 1u, n, lane, acc0, acc1, acc2, acc3);
    apply_A_w10_step(Am, sc, tw, xw.r4, xw.r5, 2u, n, lane, acc0, acc1, acc2, acc3);
    apply_A_w10_step(Am, sc, tw, xw.r6, xw.r7, 3u, n, lane, acc0, acc1, acc2, acc3);
    apply_A_w10_store(tw, out, acc0, 0u, tc, n, nv, h, w, lane);
    apply_A_w10_store(tw, out, acc1, 1u, tc, n, nv, h, w, lane);
    apply_A_w10_store(tw, out, acc2, 2u, tc, n, nv, h, w, lane);
    apply_A_w10_store(tw, out, acc3, 3u, tc, n, nv, h, w, lane);
}

// Stage one prefetch slot u (K and Q rows) into the swizzled Kh / Qh tiles.
__device__ __forceinline__ void stage_kq_w10(PrepLdsW10& sh, uint32_t tid, uint32_t u, const float4& kv,
                                             const float4& qv) {
    const uint32_t idx     = tid + u * 256u;
    const uint32_t i       = idx >> 4;
    const uint32_t d4      = idx & 15u;
    const uint32_t d4_phys = d4 ^ ((i >> 2) & 7u);
    *reinterpret_cast<float4*>(sh.s1.Kh + i * 64u + d4_phys * 4u) = kv;
    *reinterpret_cast<float4*>(sh.s1.Qh + i * 64u + d4_phys * 4u) = qv;
}
__device__ __forceinline__ float4 load_kq_w10(const float* p, uint32_t tid, uint32_t u, uint32_t dh, uint32_t tc,
                                              uint32_t n, uint32_t nv, uint32_t h) {
    const uint32_t idx = tid + u * 256u;
    const uint32_t i   = idx >> 4;
    const uint32_t d4  = idx & 15u;
    return (i < n) ? *reinterpret_cast<const float4*>(p + rb(tc, i, nv, h) + (dh * 16u + d4) * 4u)
                   : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

// One lower-triangular element: writes L to Am (j < i) and returns the scaled P value.
__device__ __forceinline__ float prep_elem_w10(PrepLdsW10& sh, uint32_t i, uint32_t j, float accl, float accp) {
    if (j > i) return 0.0f;
    const float ex = expf(sh.s234.Gs[i] - sh.s234.Gs[j]);
    if (j < i) sh.s234.Am[i * kAS + j] = -(sh.s234.Bs[i] * accl) * ex;
    return accp * ex;
}

// Shared by k_gdn_chunk_prep_w10 / k_gdn_chunk_prep_w13_pair (all __forceinline__, same ops / order as the original inline bodies).
// Wave 0's inclusive scan of g over the chunk: x0 / x1 are the raw g of tokens lane / lane + 32 (0 beyond n); gs0 / gs1 out.
__device__ __forceinline__ void prep_gscan_w10(float x0, float x1, uint32_t lane, uint32_t n, float& gs0, float& gs1) {
#pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1) {
        const float u0 = __shfl_up(x0, d, 32);
        const float u1 = __shfl_up(x1, d, 32);
        if (lane >= d) {
            x0 += u0;
            x1 += u1;
        }
    }
    const float tot0 = __shfl(x0, 31, 32);
    gs0              = lane < n ? x0 : 0.0f;
    gs1              = lane + 32u < n ? x1 + tot0 : 0.0f;
}

// sh.s1 / the previous head's tables are dead: Gs / Bs and a zeroed Am. The caller fences with q4_lds_barrier().
// [P17-W17] diag_only (full 64-row chunks of k_gdn_chunk_prep_w10<true> only): zero just the four 16 x 16 diagonal blocks of Am
// (one float4 per thread). For n == kC prep_lp_w10 overwrites EVERY strictly-lower element of Am (all 2016 (i, j < i) pairs: the
// 4 x 4 tile threads + wave 0's (r_base + 1, r_base) element) and sets the diagonal to 1.0; the only other Am entries ever read
// are the zero upper triangles of the diagonal blocks (prep_inv_w10's in-block solve, apply_A_w10 ti == ks): strictly-upper
// off-diagonal blocks (px < qx) are never read (prep_inv reads blocks px >= qx, apply_A only ks <= ti). Bits unchanged.
__device__ __forceinline__ void prep_gb_init_w10(PrepLdsW10& sh, uint32_t tid, uint32_t w, uint32_t lane, float gs0,
                                                 float gs1, float bs_reg, bool diag_only = false) {
    if (w == 0u) {
        sh.s234.Gs[lane]       = gs0;
        sh.s234.Gs[32u + lane] = gs1;
    }
    if (tid >= 32u && tid < 32u + kC) sh.s234.Bs[tid - 32u] = bs_reg;
    const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (diag_only) {  // block-uniform: exactly 256 float4 = 4 blocks x 16 rows x 4 float4
        const uint32_t blk = tid >> 6;
        const uint32_t row = blk * 16u + ((tid >> 2) & 15u);
        const uint32_t col = blk * 16u + (tid & 3u) * 4u;
        *reinterpret_cast<float4*>(sh.s234.Am + row * kAS + col) = zero4;
        return;
    }
    for (uint32_t idx = tid; idx < kC * kAS / 4u; idx += 256u) {
        reinterpret_cast<float4*>(sh.s234.Am)[idx] = zero4;
    }
}

// Cs, the lower-triangular L (into Am) and the scaled P rows (to Pout) of head h from the exact FP32 Step-1 accumulators.
// Leaves Am with L below and 1.0 on the diagonal once the caller's following q4_lds_barrier() has run.
__device__ __forceinline__ void prep_lp_w10(PrepLdsW10& sh, float* __restrict__ Pout, uint32_t tc, uint32_t n,
                                            uint32_t nv, uint32_t h, uint32_t tid, uint32_t w, uint32_t lane,
                                            uint32_t i0, uint32_t j0, float aL00, float aL01, float aL02, float aL03,
                                            float aL10, float aL11, float aL12, float aL13, float aP00, float aP01,
                                            float aP02, float aP03, float aP10, float aP11, float aP12, float aP13,
                                            float d_a, float d_b) {
    const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float* Gs    = sh.s234.Gs;
    const float* Bs    = sh.s234.Bs;
    float*       Cs    = sh.s234.Cs;
    if (tid < kC) Cs[tid] = tid < n ? Bs[tid] * expf(Gs[tid]) : 0.0f;

    if (i0 < n) {
        {
            const uint32_t i = i0;
            const float pr0 = prep_elem_w10(sh, i, j0 + 0u, aL00, aP00);
            const float pr1 = prep_elem_w10(sh, i, j0 + 1u, aL01, aP01);
            const float pr2 = prep_elem_w10(sh, i, j0 + 2u, aL02, aP02);
            const float pr3 = prep_elem_w10(sh, i, j0 + 3u, aL03, aP03);
            *reinterpret_cast<float4*>(Pout + ri(tc, i, nv, h) * kC + j0) = make_float4(pr0, pr1, pr2, pr3);
        }
        if (i0 + 1u < n) {
            const uint32_t i = i0 + 1u;
            const float pr0 = prep_elem_w10(sh, i, j0 + 0u, aL10, aP10);
            const float pr1 = prep_elem_w10(sh, i, j0 + 1u, aL11, aP11);
            const float pr2 = prep_elem_w10(sh, i, j0 + 2u, aL12, aP12);
            const float pr3 = prep_elem_w10(sh, i, j0 + 3u, aL13, aP13);
            *reinterpret_cast<float4*>(Pout + ri(tc, i, nv, h) * kC + j0) = make_float4(pr0, pr1, pr2, pr3);
        }
    }
    if (w == 0u) {
        const uint32_t k_blk    = lane & 15u;
        const uint32_t r_base   = k_blk * 4u;
        const float    d_b_off  = __shfl_xor(d_b, 16, 32);  // all 32 lanes
        if (lane < 16u) {
            const uint32_t i = r_base + 1u;
            if (i < n) {
                const float ex                       = expf(Gs[i] - Gs[r_base]);
                sh.s234.Am[i * kAS + r_base]         = -(Bs[i] * d_a) * ex;
            }
        } else {
            if (r_base < n) {
                float* pr0                           = Pout + ri(tc, r_base, nv, h) * kC + r_base;
                *reinterpret_cast<float4*>(pr0)      = make_float4(d_a, 0.0f, 0.0f, 0.0f);
            }
            if (r_base + 1u < n) {
                float* pr1 = Pout + ri(tc, r_base + 1u, nv, h) * kC + r_base;
                *reinterpret_cast<float4*>(pr1) =
                    make_float4(d_b_off * expf(Gs[r_base + 1u] - Gs[r_base]), d_b, 0.0f, 0.0f);
            }
        }
    }
    for (uint32_t idx = tid; idx < kC * 16u; idx += 256u) {
        const uint32_t i  = idx >> 4;
        const uint32_t cb = idx & 15u;
        if (i < n && cb > (i >> 2)) *reinterpret_cast<float4*>(Pout + ri(tc, i, nv, h) * kC + cb * 4u) = zero4;
    }
    if (tid < n) sh.s234.Am[tid * kAS + tid] = 1.0f;
}

// Step 2: A = (I - L)^-1 in place in Am (L complete, diag 1.0 on entry; ends with a barrier-fenced Am; the aliased
// u.inv.Ls / Ts scratch is dead afterwards, u.tile_w is free for Steps 3 / 4).
__device__ __forceinline__ void prep_inv_w10(PrepLdsW10& sh, uint32_t n, uint32_t tid, uint32_t w, uint32_t lane) {
    if (w < 4u) {
        const uint32_t b = w * 16u;
        float          acol[16];
#pragma unroll
        for (uint32_t m = 0u; m < 16u; ++m) acol[m] = 0.0f;
        acol[1] = (lane == 0u) ? sh.s234.Am[(b + 1u) * kAS + b] : 0.0f;
#pragma unroll
        for (uint32_t i = 2u; i < 16u; ++i) {
            const float row_i = (lane < 16u) ? sh.s234.Am[(b + i) * kAS + (b + lane)] : 0.0f;
            float       a     = row_i;
#pragma unroll
            for (uint32_t k_idx = 1u; k_idx < i; ++k_idx) {
                const float lik = __shfl(row_i, static_cast<int>(k_idx), 32);
                if (lane < k_idx) a = fmaf(lik, acol[k_idx], a);
            }
            acol[i] = (lane < i) ? a : 0.0f;
        }
#pragma unroll
        for (uint32_t i = 2u; i < 16u; ++i) {
            if (lane < i) sh.s234.Am[(b + i) * kAS + (b + lane)] = acol[i];
        }
    }
    {
        const uint32_t br = tid >> 4;
        const uint32_t bc = tid & 15u;
        sh.s234.u.inv.Ls[0u * 256u + tid] = sh.s234.Am[(32u + br) * kAS + (16u + bc)];
        sh.s234.u.inv.Ls[1u * 256u + tid] = sh.s234.Am[(48u + br) * kAS + (16u + bc)];
        sh.s234.u.inv.Ls[2u * 256u + tid] = sh.s234.Am[(48u + br) * kAS + (32u + bc)];
    }
    q4_lds_barrier();

    float* Am = sh.s234.Am;
    float* Ls = sh.s234.u.inv.Ls;
    float* Ts = sh.s234.u.inv.Ts;
    auto   mul_blk_am = [&](uint32_t px, uint32_t qx, uint32_t py, uint32_t qy, uint32_t br, uint32_t bc) {
        return dot16_rc(Am + (px * 16u + br) * kAS + qx * 16u, Am + (py * 16u) * kAS + qy * 16u + bc, kAS);
    };
    auto mul_ls_am = [&](uint32_t l_idx, uint32_t py, uint32_t qy, uint32_t br, uint32_t bc) {
        return dot16_rc(Ls + l_idx * 256u + br * 16u, Am + (py * 16u) * kAS + qy * 16u + bc, kAS);
    };
    auto mul_am_ts = [&](uint32_t px, uint32_t qx, uint32_t t_idx, uint32_t br, uint32_t bc) {
        return dot16_rc(Am + (px * 16u + br) * kAS + qx * 16u, Ts + t_idx * 256u + bc, 16u);
    };
    {
        const uint32_t br = tid >> 4;
        const uint32_t bc = tid & 15u;
        if (n > 16u) {  // block-uniform
            Ts[0u * 256u + tid] = mul_blk_am(1u, 0u, 0u, 0u, br, bc);
            if (n > 32u) Ts[1u * 256u + tid] = mul_blk_am(2u, 1u, 1u, 1u, br, bc);
            if (n > 48u) Ts[2u * 256u + tid] = mul_blk_am(3u, 2u, 2u, 2u, br, bc);
            q4_lds_barrier();
            if (16u + br < n) Am[(16u + br) * kAS + (0u + bc)] = mul_am_ts(1u, 1u, 0u, br, bc);
            if (32u + br < n) Am[(32u + br) * kAS + (16u + bc)] = mul_am_ts(2u, 2u, 1u, br, bc);
            if (48u + br < n) Am[(48u + br) * kAS + (32u + bc)] = mul_am_ts(3u, 3u, 2u, br, bc);
            q4_lds_barrier();
        }
        if (n > 32u) {
            Ts[0u * 256u + tid] = mul_blk_am(2u, 0u, 0u, 0u, br, bc) + mul_ls_am(0u, 1u, 0u, br, bc);
            if (n > 48u) Ts[1u * 256u + tid] = mul_blk_am(3u, 1u, 1u, 1u, br, bc) + mul_ls_am(2u, 2u, 1u, br, bc);
            q4_lds_barrier();
            if (32u + br < n) Am[(32u + br) * kAS + (0u + bc)] = mul_am_ts(2u, 2u, 0u, br, bc);
            if (48u + br < n) Am[(48u + br) * kAS + (16u + bc)] = mul_am_ts(3u, 3u, 1u, br, bc);
            q4_lds_barrier();
        }
        if (n > 48u) {
            Ts[0u * 256u + tid] = mul_blk_am(3u, 0u, 0u, 0u, br, bc) + mul_ls_am(1u, 1u, 0u, br, bc) +
                                  mul_ls_am(2u, 2u, 0u, br, bc);
            q4_lds_barrier();
            if (48u + br < n) Am[(48u + br) * kAS + (0u + bc)] = mul_am_ts(3u, 3u, 0u, br, bc);
            q4_lds_barrier();
        }
    }
}

// [P17-W17] kW17 (MAGNETO_Q4_GDN_W17 modes 1 / 2): 0-bit-identical W / U / P to kW17 = false, two latency / LDS-store savings:
//   * full chunks (n == kC): only the 4 diagonal 16 x 16 blocks of Am are zeroed (prep_gb_init_w10 diag_only);
//   * the V column tile (32 VGPRs) is requested right after the last W k-step has consumed the K tile, i.e. BEFORE the four
//     W LDS transposes / global stores, instead of after them, so its HBM latency hides behind the W epilogue.
template <bool kW17 = false>
__global__ __launch_bounds__(256) void k_gdn_chunk_prep_w10(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ beta, const float* __restrict__ g, const int32_t* __restrict__ cu_seqlens,
    uint32_t num_seqs, uint32_t nv, float* __restrict__ Wbase, float* __restrict__ Ubase, float* __restrict__ Pbase,
    uint32_t tok_begin, uint32_t tok_end, uint32_t gx_real) {
    __shared__ __attribute__((aligned(16))) PrepLdsW10 sh;
    if (blockIdx.x >= gx_real) return;
    uint32_t tc = 0u, n = 0u, ws_base = 0u;
    if (tok_end == kNoSubChunk) {
        if (!locate_chunk(cu_seqlens, num_seqs, blockIdx.x, tc, n)) return;
    } else if (!locate_chunk_sub(cu_seqlens, blockIdx.x, tok_begin, tok_end, tc, n, ws_base)) {
        return;
    }
    float* __restrict__ Wout = Wbase - uint64_t(ws_base) * nv * kD;
    float* __restrict__ Uout = Ubase - uint64_t(ws_base) * nv * kD;
    float* __restrict__ Pout = Pbase - uint64_t(ws_base) * nv * kC;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t w    = tid >> 5;
    const uint32_t h    = blockIdx.y;

    // ---- prefetch: dh = 0 K / Q, wave-0 gate scan, beta ----
    auto issue = [&](uint32_t dh) -> KQPfW10 {
        KQPfW10 pf;
        pf.k0 = load_kq_w10(k, tid, 0u, dh, tc, n, nv, h);
        pf.q0 = load_kq_w10(q, tid, 0u, dh, tc, n, nv, h);
        pf.k1 = load_kq_w10(k, tid, 1u, dh, tc, n, nv, h);
        pf.q1 = load_kq_w10(q, tid, 1u, dh, tc, n, nv, h);
        pf.k2 = load_kq_w10(k, tid, 2u, dh, tc, n, nv, h);
        pf.q2 = load_kq_w10(q, tid, 2u, dh, tc, n, nv, h);
        pf.k3 = load_kq_w10(k, tid, 3u, dh, tc, n, nv, h);
        pf.q3 = load_kq_w10(q, tid, 3u, dh, tc, n, nv, h);
        return pf;
    };
    KQPfW10 kq_pf = issue(0u);
    float gs0 = 0.0f, gs1 = 0.0f;
    if (w == 0u) {
        const float x0 = lane < n ? g[ri(tc, lane, nv, h)] : 0.0f;
        const float x1 = lane + 32u < n ? g[ri(tc, lane + 32u, nv, h)] : 0.0f;
        prep_gscan_w10(x0, x1, lane, n, gs0, gs1);
    }
    float bs_reg = 0.0f;
    if (tid >= 32u && tid < 32u + kC) {
        const uint32_t i = tid - 32u;
        bs_reg           = i < n ? beta[ri(tc, i, nv, h)] : 0.0f;
    }

    // ---- Step 1: exact FP32 L_raw / P_raw ----
    uint32_t by = static_cast<uint32_t>(sqrtf(static_cast<float>(tid) + 0.5f));
    if (by * by > tid) --by;
    if ((by + 1u) * (by + 1u) <= tid) ++by;
    const uint32_t rem = tid - by * by;
    const uint32_t bx  = rem >> 1;
    const uint32_t sub = (bx == by) ? 1u : (rem & 1u);
    const uint32_t i0  = by * 4u + sub * 2u;
    const uint32_t j0  = bx * 4u;

    float aL00 = 0.0f, aL01 = 0.0f, aL02 = 0.0f, aL03 = 0.0f, aL10 = 0.0f, aL11 = 0.0f, aL12 = 0.0f, aL13 = 0.0f;
    float aP00 = 0.0f, aP01 = 0.0f, aP02 = 0.0f, aP03 = 0.0f, aP10 = 0.0f, aP11 = 0.0f, aP12 = 0.0f, aP13 = 0.0f;
    float d_a = 0.0f;
    float d_b = 0.0f;

#pragma unroll
    for (uint32_t dh = 0u; dh < 2u; ++dh) {
        stage_kq_w10(sh, tid, 0u, kq_pf.k0, kq_pf.q0);
        stage_kq_w10(sh, tid, 1u, kq_pf.k1, kq_pf.q1);
        stage_kq_w10(sh, tid, 2u, kq_pf.k2, kq_pf.q2);
        stage_kq_w10(sh, tid, 3u, kq_pf.k3, kq_pf.q3);
        if (dh == 0u) kq_pf = issue(1u);  // dh = 1 HBM loads fly across dh = 0's FMAs
        q4_lds_barrier();

        if (i0 < n) {
            const uint32_t sw_i0 = (i0 >> 2) & 7u;
            const uint32_t sw_j0 = (j0 >> 2) & 7u;
            auto           load_frag = [&](uint32_t d4) -> FragW10 {
                const uint32_t dk = d4 ^ sw_i0;
                const uint32_t db = d4 ^ sw_j0;
                FragW10        f;
                f.ak0 = *reinterpret_cast<const float4*>(sh.s1.Kh + (i0 + 0u) * 64u + dk * 4u);
                f.ak1 = *reinterpret_cast<const float4*>(sh.s1.Kh + (i0 + 1u) * 64u + dk * 4u);
                f.aq0 = *reinterpret_cast<const float4*>(sh.s1.Qh + (i0 + 0u) * 64u + dk * 4u);
                f.aq1 = *reinterpret_cast<const float4*>(sh.s1.Qh + (i0 + 1u) * 64u + dk * 4u);
                f.bk0 = *reinterpret_cast<const float4*>(sh.s1.Kh + (j0 + 0u) * 64u + db * 4u);
                f.bk1 = *reinterpret_cast<const float4*>(sh.s1.Kh + (j0 + 1u) * 64u + db * 4u);
                f.bk2 = *reinterpret_cast<const float4*>(sh.s1.Kh + (j0 + 2u) * 64u + db * 4u);
                f.bk3 = *reinterpret_cast<const float4*>(sh.s1.Kh + (j0 + 3u) * 64u + db * 4u);
                return f;
            };
            FragW10 cur = load_frag(0u);
#pragma unroll
            for (uint32_t d4 = 0u; d4 < 16u; ++d4) {
                FragW10 nxt = cur;
                if (d4 + 1u < 16u) nxt = load_frag(d4 + 1u);
                aL00 = fma4(aL00, cur.ak0, cur.bk0);
                aL01 = fma4(aL01, cur.ak0, cur.bk1);
                aL02 = fma4(aL02, cur.ak0, cur.bk2);
                aL03 = fma4(aL03, cur.ak0, cur.bk3);
                aL10 = fma4(aL10, cur.ak1, cur.bk0);
                aL11 = fma4(aL11, cur.ak1, cur.bk1);
                aL12 = fma4(aL12, cur.ak1, cur.bk2);
                aL13 = fma4(aL13, cur.ak1, cur.bk3);
                aP00 = fma4(aP00, cur.aq0, cur.bk0);
                aP01 = fma4(aP01, cur.aq0, cur.bk1);
                aP02 = fma4(aP02, cur.aq0, cur.bk2);
                aP03 = fma4(aP03, cur.aq0, cur.bk3);
                aP10 = fma4(aP10, cur.aq1, cur.bk0);
                aP11 = fma4(aP11, cur.aq1, cur.bk1);
                aP12 = fma4(aP12, cur.aq1, cur.bk2);
                aP13 = fma4(aP13, cur.aq1, cur.bk3);
                cur = nxt;
            }
        }
        if (w == 0u) {
            const uint32_t k_blk      = lane & 15u;
            const uint32_t r_base     = k_blk * 4u;
            const bool     is_diag_pp = (lane >= 16u);
            if (r_base < n) {
                const uint32_t sw = k_blk & 7u;
#pragma unroll
                for (uint32_t d4 = 0u; d4 < 16u; ++d4) {
                    const uint32_t dd = d4 ^ sw;
                    const float4   k0 = *reinterpret_cast<const float4*>(sh.s1.Kh + (r_base + 0u) * 64u + dd * 4u);
                    const float4   k1 = *reinterpret_cast<const float4*>(sh.s1.Kh + (r_base + 1u) * 64u + dd * 4u);
                    const float4   q0 = *reinterpret_cast<const float4*>(sh.s1.Qh + (r_base + 0u) * 64u + dd * 4u);
                    const float4   q1 = *reinterpret_cast<const float4*>(sh.s1.Qh + (r_base + 1u) * 64u + dd * 4u);
                    const float4   xa = is_diag_pp ? q0 : k1;
                    const float4   yb = is_diag_pp ? k1 : k0;
                    d_a               = fma4(d_a, xa, k0);
                    d_b               = fma4(d_b, q1, yb);
                }
            }
        }
        q4_lds_barrier();
    }

    // sh.s1 is dead: Gs / Bs / zeroed Am.
    prep_gb_init_w10(sh, tid, w, lane, gs0, gs1, bs_reg, kW17 && n == kC);
    q4_lds_barrier();

    prep_lp_w10(sh, Pout, tc, n, nv, h, tid, w, lane, i0, j0, aL00, aL01, aL02, aL03, aL10, aL11, aL12, aL13, aP00, aP01,
                aP02, aP03, aP10, aP11, aP12, aP13, d_a, d_b);

    // Wave w's coalesced 16 columns of K (flies during Step 2).
    const Col8W10 k_w = load_col8_w10(k, tc, n, nv, h, w, lane);
    q4_lds_barrier();  // L complete in Am, diag 1.0

    // ---- Step 2: A = (I - L)^-1 ----
    prep_inv_w10(sh, n, tid, w, lane);

    // ---- Steps 3 & 4: wave-private tile_w staging, no workgroup barriers ----
    const float* Am = sh.s234.Am;
    if constexpr (kW17) {
        // Same operations in the same order as apply_A_w10 (W), with the V tile issued between the last k-step and the stores.
        v8f32 acc0 = zero8(), acc1 = zero8(), acc2 = zero8(), acc3 = zero8();
        float (*tw)[16] = sh.s234.u.tile_w[w];
        apply_A_w10_step(Am, sh.s234.Cs, tw, k_w.r0, k_w.r1, 0u, n, lane, acc0, acc1, acc2, acc3);
        apply_A_w10_step(Am, sh.s234.Cs, tw, k_w.r2, k_w.r3, 1u, n, lane, acc0, acc1, acc2, acc3);
        apply_A_w10_step(Am, sh.s234.Cs, tw, k_w.r4, k_w.r5, 2u, n, lane, acc0, acc1, acc2, acc3);
        apply_A_w10_step(Am, sh.s234.Cs, tw, k_w.r6, k_w.r7, 3u, n, lane, acc0, acc1, acc2, acc3);
        gdn_compiler_fence();  // k_w is dead: v_w does not overlap it
        const Col8W10 v_w = load_col8_w10(v, tc, n, nv, h, w, lane);
        apply_A_w10_store(tw, Wout, acc0, 0u, tc, n, nv, h, w, lane);
        apply_A_w10_store(tw, Wout, acc1, 1u, tc, n, nv, h, w, lane);
        apply_A_w10_store(tw, Wout, acc2, 2u, tc, n, nv, h, w, lane);
        apply_A_w10_store(tw, Wout, acc3, 3u, tc, n, nv, h, w, lane);
        apply_A_w10(Am, sh.s234.Bs, tw, v_w, Uout, tc, n, nv, h, w, lane);
    } else {
        apply_A_w10(Am, sh.s234.Cs, sh.s234.u.tile_w[w], k_w, Wout, tc, n, nv, h, w, lane);
        const Col8W10 v_w = load_col8_w10(v, tc, n, nv, h, w, lane);  // after k_w's last use: live ranges do not overlap
        apply_A_w10(Am, sh.s234.Bs, sh.s234.u.tile_w[w], v_w, Uout, tc, n, nv, h, w, lane);
    }
}

// ==== [P27] MAGNETO_Q4_PF_GDN_P27 (default 1; exactly "0" disables): k_gdn_chunk_prep_p27 = k_gdn_chunk_prep_w10<true> in 21,504 B ====
// Why prep_w10<true> is slow: it is LDS-RESIDENCY bound, not VGPR / bandwidth bound. Its 32 KiB static LDS union (Step 1: K / Q half-d
// tiles 2 x 16 KiB; Steps 2-4: Am 17 KiB + Gs / Bs / Cs + tile_w 8 KiB) admits 2 blocks per WGP (64 KiB): per 1024-token P19 slice the
// (17 chunk slots x nv) grid needs 512 / 64 = 8 residency rounds at TP = 1 (nv = 32) and 256 / 64 = 4 (+ the 16-slot tail) at TP = 2,
// while 6 waves / SIMD of VGPRs (<= 256 each) would allow 3. The pruned P22 / P23 pair prep cut the BLOCK count (fewer, fatter blocks:
// Step 1 once, Steps 2-4 twice, same 32 KiB) and lost; P20 shrank only the Step-1 tile (the union stayed 32 KiB).
// P27 keeps the w10<true> block, grid, args and EVERY arithmetic operation and only re-lays-out LDS to exactly 21,504 B (3 blocks / WGP,
// 21 KiB x 3 <= 64 KiB at the 512 B allocation granule): 8 -> 6 rounds per slice at TP = 1 (512 / 96 = 5.3), 5 -> 3 at TP = 2.
//   * Step 1 runs in 4 quarter-d passes (32 dims each, Kh / Qh [64][32] = 2 x 8 KiB, same XOR swizzle d4 ^ ((i >> 2) & 7) on 8 float4
//     columns) instead of 2 half-d passes: the fma4 chains run over d ascending exactly as before (16 d4 steps of dims 0..63, then
//     64..127 == 4 x 8 steps) -> L_raw / P_raw / d_a / d_b bit-identical. Prefetch registers: 4 float4 (16 VGPRs) instead of 8. Cost:
//     4 more LDS-only barriers per block (8 Step-1 barriers instead of 4).
//   * Gs / Bs / Cs live in Am's pad columns 64 / 65 / 66 (kAS = 68; the pad was never read). The full (tail-chunk) Am zeroing skips the
//     pad float4 of every row (the race with the Gs / Bs stores of the same phase is impossible).
//   * Step 2's Ls / Ts scratch (6 x 16 x 16) lives in Am's six strictly-upper off-diagonal 16 x 16 blocks (never read by Steps 2-4:
//     prep_inv only reads blocks px >= qx, apply_A only ks <= ti; prep_lp / the inverse only write the lower triangle + diagonal).
//     Ls[l] -> block (0, l + 1), Ts[0..2] -> blocks (1, 2), (1, 3), (2, 3): the dot16_rc chains are unchanged (stride kAS for Ts).
//   * Steps 3 / 4 stage each wave's 16 x 16 x-tile / result tile through an 8-row half tile (wave-private, 512 B per wave) in two
//     passes (rows 0..7, then 8..15; the SAME swizzle (rr & 3) == (e & 3)): every bv[e] = sc[row] * x and every stored float4 is the
//     same value as w10's single-pass tile -> W / U bit-identical. Cost: 2 more wave-local s_wait_dscnt per k-step / store.
// W / U / P (hence the scan's o and S) are 0-bit-diff vs k_gdn_chunk_prep_w10<true>. VGPRs: <= w10<true>'s (8 fewer prefetch float4
// registers in Step 1; +8 transient t_lo floats in Steps 3 / 4 next to acc0..3 + one Col8W10 tile = w10's peak of acc (32) + x (32)),
// far below the 256 that 3 blocks / WGP allow. LDS-only barriers (q4_lds_barrier), none inside a lane- / wave-dependent branch.
union alignas(16) PrepLdsP27 {
    struct S1 {
        float Kh[kC * 32u];  // quarter-d K tile: stride 32, XOR swizzle d4 ^ ((i >> 2) & 7) on the 8 float4 columns
        float Qh[kC * 32u];
    } s1;
    struct S234 {
        float Am[kC * kAS];  // A / L in columns 0..63; Gs / Bs / Cs in pad columns 64 / 65 / 66; Ls / Ts in the strictly-upper blocks
        float tw[8][8][16];  // wave-private 8-row half tiles of Steps 3 & 4
    } s234;
};
static_assert(sizeof(PrepLdsP27) == 21504u, "PrepLdsP27 must be exactly 21 KiB (3 blocks / WGP)");
static_assert(sizeof(PrepLdsP27::S1) == 16384u && kAS >= kC + 3u && (kAS % 4u) == 0u,
              "PrepLdsP27: quarter-d Step-1 tiles; Gs / Bs / Cs fit the 16 B aligned Am pad");

constexpr uint32_t kP27Gs = kC;       // Am pad column of Gs[i] (element i * kAS + kP27Gs)
constexpr uint32_t kP27Bs = kC + 1u;  // Bs
constexpr uint32_t kP27Cs = kC + 2u;  // Cs

// Ls[l] (l = 0..2): Am block (0, l + 1); Ts[t] (t = 0..2): blocks (1, 2), (1, 3), (2, 3). Element (br, bc) at ptr[br * kAS + bc].
__device__ __forceinline__ float* p27_ls(float* Am, uint32_t l) { return Am + (l + 1u) * 16u; }
__device__ __forceinline__ float* p27_ts(float* Am, uint32_t t) {
    return t == 0u ? Am + 16u * kAS + 32u : (t == 1u ? Am + 16u * kAS + 48u : Am + 32u * kAS + 48u);
}

__device__ __forceinline__ float4 load_kq_p27(const float* p, uint32_t tid, uint32_t u, uint32_t dq, uint32_t tc, uint32_t n,
                                              uint32_t nv, uint32_t h) {
    const uint32_t idx = tid + u * 256u;
    const uint32_t i   = idx >> 3;
    const uint32_t d4  = idx & 7u;
    return (i < n) ? *reinterpret_cast<const float4*>(p + rb(tc, i, nv, h) + (dq * 8u + d4) * 4u)
                   : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}
__device__ __forceinline__ void stage_kq_p27(PrepLdsP27& sh, uint32_t tid, uint32_t u, const float4& kv, const float4& qv) {
    const uint32_t idx     = tid + u * 256u;
    const uint32_t i       = idx >> 3;
    const uint32_t d4      = idx & 7u;
    const uint32_t d4_phys = d4 ^ ((i >> 2) & 7u);
    *reinterpret_cast<float4*>(sh.s1.Kh + i * 32u + d4_phys * 4u) = kv;
    *reinterpret_cast<float4*>(sh.s1.Qh + i * 32u + d4_phys * 4u) = qv;
}

// prep_gb_init_w10 with Gs / Bs in the Am pad columns; the full zeroing skips the pad float4 of every row.
__device__ __forceinline__ void prep_gb_init_p27(float* Am, uint32_t tid, uint32_t w, uint32_t lane, float gs0, float gs1,
                                                 float bs_reg, bool diag_only) {
    if (w == 0u) {
        Am[lane * kAS + kP27Gs]         = gs0;
        Am[(32u + lane) * kAS + kP27Gs] = gs1;
    }
    if (tid >= 32u && tid < 32u + kC) Am[(tid - 32u) * kAS + kP27Bs] = bs_reg;
    const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (diag_only) {  // block-uniform: exactly 256 float4 = 4 blocks x 16 rows x 4 float4 (columns < 64)
        const uint32_t blk = tid >> 6;
        const uint32_t row = blk * 16u + ((tid >> 2) & 15u);
        const uint32_t col = blk * 16u + (tid & 3u) * 4u;
        *reinterpret_cast<float4*>(Am + row * kAS + col) = zero4;
        return;
    }
    constexpr uint32_t kRow4 = kAS / 4u;  // float4 per Am row (17); float4 kC / 4 (16) is the pad
    for (uint32_t idx = tid; idx < kC * kRow4; idx += 256u) {
        if ((idx % kRow4) != kC / 4u) reinterpret_cast<float4*>(Am)[idx] = zero4;
    }
}

__device__ __forceinline__ float prep_elem_p27(float* Am, uint32_t i, uint32_t j, float accl, float accp) {
    if (j > i) return 0.0f;
    const float ex = expf(Am[i * kAS + kP27Gs] - Am[j * kAS + kP27Gs]);
    if (j < i) Am[i * kAS + j] = -(Am[i * kAS + kP27Bs] * accl) * ex;
    return accp * ex;
}

// prep_lp_w10 with Gs / Bs / Cs in the Am pad columns (same expressions, same order).
__device__ __forceinline__ void prep_lp_p27(float* Am, float* __restrict__ Pout, uint32_t tc, uint32_t n, uint32_t nv, uint32_t h,
                                            uint32_t tid, uint32_t w, uint32_t lane, uint32_t i0, uint32_t j0, float aL00,
                                            float aL01, float aL02, float aL03, float aL10, float aL11, float aL12, float aL13,
                                            float aP00, float aP01, float aP02, float aP03, float aP10, float aP11, float aP12,
                                            float aP13, float d_a, float d_b) {
    const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (tid < kC) Am[tid * kAS + kP27Cs] = tid < n ? Am[tid * kAS + kP27Bs] * expf(Am[tid * kAS + kP27Gs]) : 0.0f;

    if (i0 < n) {
        {
            const uint32_t i = i0;
            const float pr0 = prep_elem_p27(Am, i, j0 + 0u, aL00, aP00);
            const float pr1 = prep_elem_p27(Am, i, j0 + 1u, aL01, aP01);
            const float pr2 = prep_elem_p27(Am, i, j0 + 2u, aL02, aP02);
            const float pr3 = prep_elem_p27(Am, i, j0 + 3u, aL03, aP03);
            *reinterpret_cast<float4*>(Pout + ri(tc, i, nv, h) * kC + j0) = make_float4(pr0, pr1, pr2, pr3);
        }
        if (i0 + 1u < n) {
            const uint32_t i = i0 + 1u;
            const float pr0 = prep_elem_p27(Am, i, j0 + 0u, aL10, aP10);
            const float pr1 = prep_elem_p27(Am, i, j0 + 1u, aL11, aP11);
            const float pr2 = prep_elem_p27(Am, i, j0 + 2u, aL12, aP12);
            const float pr3 = prep_elem_p27(Am, i, j0 + 3u, aL13, aP13);
            *reinterpret_cast<float4*>(Pout + ri(tc, i, nv, h) * kC + j0) = make_float4(pr0, pr1, pr2, pr3);
        }
    }
    if (w == 0u) {
        const uint32_t k_blk   = lane & 15u;
        const uint32_t r_base  = k_blk * 4u;
        const float    d_b_off = __shfl_xor(d_b, 16, 32);  // all 32 lanes
        if (lane < 16u) {
            const uint32_t i = r_base + 1u;
            if (i < n) {
                const float ex           = expf(Am[i * kAS + kP27Gs] - Am[r_base * kAS + kP27Gs]);
                Am[i * kAS + r_base]     = -(Am[i * kAS + kP27Bs] * d_a) * ex;
            }
        } else {
            if (r_base < n) {
                float* pr0                      = Pout + ri(tc, r_base, nv, h) * kC + r_base;
                *reinterpret_cast<float4*>(pr0) = make_float4(d_a, 0.0f, 0.0f, 0.0f);
            }
            if (r_base + 1u < n) {
                float* pr1 = Pout + ri(tc, r_base + 1u, nv, h) * kC + r_base;
                *reinterpret_cast<float4*>(pr1) =
                    make_float4(d_b_off * expf(Am[(r_base + 1u) * kAS + kP27Gs] - Am[r_base * kAS + kP27Gs]), d_b, 0.0f, 0.0f);
            }
        }
    }
    for (uint32_t idx = tid; idx < kC * 16u; idx += 256u) {
        const uint32_t i  = idx >> 4;
        const uint32_t cb = idx & 15u;
        if (i < n && cb > (i >> 2)) *reinterpret_cast<float4*>(Pout + ri(tc, i, nv, h) * kC + cb * 4u) = zero4;
    }
    if (tid < n) Am[tid * kAS + tid] = 1.0f;
}

// prep_inv_w10 with Ls / Ts in Am's strictly-upper off-diagonal blocks (same dot16_rc chains, same barriers).
__device__ __forceinline__ void prep_inv_p27(float* Am, uint32_t n, uint32_t tid, uint32_t w, uint32_t lane) {
    if (w < 4u) {
        const uint32_t b = w * 16u;
        float          acol[16];
#pragma unroll
        for (uint32_t m = 0u; m < 16u; ++m) acol[m] = 0.0f;
        acol[1] = (lane == 0u) ? Am[(b + 1u) * kAS + b] : 0.0f;
#pragma unroll
        for (uint32_t i = 2u; i < 16u; ++i) {
            const float row_i = (lane < 16u) ? Am[(b + i) * kAS + (b + lane)] : 0.0f;
            float       a     = row_i;
#pragma unroll
            for (uint32_t k_idx = 1u; k_idx < i; ++k_idx) {
                const float lik = __shfl(row_i, static_cast<int>(k_idx), 32);
                if (lane < k_idx) a = fmaf(lik, acol[k_idx], a);
            }
            acol[i] = (lane < i) ? a : 0.0f;
        }
#pragma unroll
        for (uint32_t i = 2u; i < 16u; ++i) {
            if (lane < i) Am[(b + i) * kAS + (b + lane)] = acol[i];
        }
    }
    {
        const uint32_t br = tid >> 4;
        const uint32_t bc = tid & 15u;
        p27_ls(Am, 0u)[br * kAS + bc] = Am[(32u + br) * kAS + (16u + bc)];
        p27_ls(Am, 1u)[br * kAS + bc] = Am[(48u + br) * kAS + (16u + bc)];
        p27_ls(Am, 2u)[br * kAS + bc] = Am[(48u + br) * kAS + (32u + bc)];
    }
    q4_lds_barrier();

    auto mul_blk_am = [&](uint32_t px, uint32_t qx, uint32_t py, uint32_t qy, uint32_t br, uint32_t bc) {
        return dot16_rc(Am + (px * 16u + br) * kAS + qx * 16u, Am + (py * 16u) * kAS + qy * 16u + bc, kAS);
    };
    auto mul_ls_am = [&](uint32_t l_idx, uint32_t py, uint32_t qy, uint32_t br, uint32_t bc) {
        return dot16_rc(p27_ls(Am, l_idx) + br * kAS, Am + (py * 16u) * kAS + qy * 16u + bc, kAS);
    };
    auto mul_am_ts = [&](uint32_t px, uint32_t qx, uint32_t t_idx, uint32_t br, uint32_t bc) {
        return dot16_rc(Am + (px * 16u + br) * kAS + qx * 16u, p27_ts(Am, t_idx) + bc, kAS);
    };
    {
        const uint32_t br = tid >> 4;
        const uint32_t bc = tid & 15u;
        if (n > 16u) {  // block-uniform
            p27_ts(Am, 0u)[br * kAS + bc] = mul_blk_am(1u, 0u, 0u, 0u, br, bc);
            if (n > 32u) p27_ts(Am, 1u)[br * kAS + bc] = mul_blk_am(2u, 1u, 1u, 1u, br, bc);
            if (n > 48u) p27_ts(Am, 2u)[br * kAS + bc] = mul_blk_am(3u, 2u, 2u, 2u, br, bc);
            q4_lds_barrier();
            if (16u + br < n) Am[(16u + br) * kAS + (0u + bc)] = mul_am_ts(1u, 1u, 0u, br, bc);
            if (32u + br < n) Am[(32u + br) * kAS + (16u + bc)] = mul_am_ts(2u, 2u, 1u, br, bc);
            if (48u + br < n) Am[(48u + br) * kAS + (32u + bc)] = mul_am_ts(3u, 3u, 2u, br, bc);
            q4_lds_barrier();
        }
        if (n > 32u) {
            p27_ts(Am, 0u)[br * kAS + bc] = mul_blk_am(2u, 0u, 0u, 0u, br, bc) + mul_ls_am(0u, 1u, 0u, br, bc);
            if (n > 48u) p27_ts(Am, 1u)[br * kAS + bc] = mul_blk_am(3u, 1u, 1u, 1u, br, bc) + mul_ls_am(2u, 2u, 1u, br, bc);
            q4_lds_barrier();
            if (32u + br < n) Am[(32u + br) * kAS + (0u + bc)] = mul_am_ts(2u, 2u, 0u, br, bc);
            if (48u + br < n) Am[(48u + br) * kAS + (16u + bc)] = mul_am_ts(3u, 3u, 1u, br, bc);
            q4_lds_barrier();
        }
        if (n > 48u) {
            p27_ts(Am, 0u)[br * kAS + bc] = mul_blk_am(3u, 0u, 0u, 0u, br, bc) + mul_ls_am(1u, 1u, 0u, br, bc) +
                                            mul_ls_am(2u, 2u, 0u, br, bc);
            q4_lds_barrier();
            if (48u + br < n) Am[(48u + br) * kAS + (0u + bc)] = mul_am_ts(3u, 3u, 0u, br, bc);
            q4_lds_barrier();
        }
    }
}

// apply_A_w10_step through the 8-row half tile: rows 0..7 (x_lo) then rows 8..15 (x_hi) of the k-step block. Lane (r16, hh) needs rows
// hh * 8 + e (e = 0..7) of column r16: pass 1 serves hh = 0, pass 2 hh = 1; bv[e] = sc[row] * x is the same product as w10's.
// `sc` = the Am pad column (Cs / Bs): element of row r at sc[r * kAS].
__device__ __forceinline__ void apply_A_p27_step(const float* Am, const float* sc, float (*tw)[16], float4 x_lo, float4 x_hi,
                                                 uint32_t ks, uint32_t n, uint32_t lane, v8f32& acc0, v8f32& acc1, v8f32& acc2,
                                                 v8f32& acc3) {
    if (ks * 16u >= n) return;  // wave-uniform
    const uint32_t r16 = lane & 15u, hh = lane >> 4;
    const uint32_t r = lane >> 2, c4 = lane & 3u;
    *reinterpret_cast<float4*>(&tw[r][(c4 ^ (r & 3u)) * 4u]) = x_lo;
    q4_wave_lds_wait();
    float t_lo[8];
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) t_lo[e] = tw[e][((r16 >> 2) ^ (e & 3u)) * 4u + (r16 & 3u)];
    q4_wave_lds_wait();
    *reinterpret_cast<float4*>(&tw[r][(c4 ^ (r & 3u)) * 4u]) = x_hi;
    q4_wave_lds_wait();
    v8f32 bv;
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const float    t_hi = tw[e][((r16 >> 2) ^ (e & 3u)) * 4u + (r16 & 3u)];
        const uint32_t rr   = hh * 8u + e;
        bv[e]               = sc[(ks * 16u + rr) * kAS] * (hh != 0u ? t_hi : t_lo[e]);
    }
    q4_wave_lds_wait();
    const HL bh = split_hl(bv);
    if (0u >= ks && 0u * 16u < n) acc0 = wmma3(acc0, apply_A_w10_ah(Am, 0u, ks, r16, hh), bh);
    if (1u >= ks && 1u * 16u < n) acc1 = wmma3(acc1, apply_A_w10_ah(Am, 1u, ks, r16, hh), bh);
    if (2u >= ks && 2u * 16u < n) acc2 = wmma3(acc2, apply_A_w10_ah(Am, 2u, ks, r16, hh), bh);
    if (3u >= ks && 3u * 16u < n) acc3 = wmma3(acc3, apply_A_w10_ah(Am, 3u, ks, r16, hh), bh);
}

// apply_A_w10_store through the 8-row half tile: pass `half` stages rows half * 8 .. + 7 (lanes hh == half) and stores them.
__device__ __forceinline__ void apply_A_p27_store(float (*tw)[16], float* out, const v8f32& acc, uint32_t ti, uint32_t tc,
                                                  uint32_t n, uint32_t nv, uint32_t h, uint32_t w, uint32_t lane) {
    if (ti * 16u >= n) return;  // wave-uniform
    const uint32_t r16 = lane & 15u, hh = lane >> 4;
    const uint32_t r = lane >> 2, c4 = lane & 3u;
#pragma unroll
    for (uint32_t half = 0u; half < 2u; ++half) {
        if (hh == half) {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) tw[e][((r16 >> 2) ^ (e & 3u)) * 4u + (r16 & 3u)] = acc[e];
        }
        q4_wave_lds_wait();
        const uint32_t i = ti * 16u + half * 8u + r;
        if (i < n) {
            *reinterpret_cast<float4*>(out + rb(tc, i, nv, h) + w * 16u + c4 * 4u) =
                *reinterpret_cast<const float4*>(&tw[r][(c4 ^ (r & 3u)) * 4u]);
        }
        q4_wave_lds_wait();
    }
}

__device__ __forceinline__ void apply_A_p27(const float* Am, const float* sc, float (*tw)[16], const Col8W10& xw, float* out,
                                            uint32_t tc, uint32_t n, uint32_t nv, uint32_t h, uint32_t w, uint32_t lane) {
    v8f32 acc0 = zero8(), acc1 = zero8(), acc2 = zero8(), acc3 = zero8();
    apply_A_p27_step(Am, sc, tw, xw.r0, xw.r1, 0u, n, lane, acc0, acc1, acc2, acc3);
    apply_A_p27_step(Am, sc, tw, xw.r2, xw.r3, 1u, n, lane, acc0, acc1, acc2, acc3);
    apply_A_p27_step(Am, sc, tw, xw.r4, xw.r5, 2u, n, lane, acc0, acc1, acc2, acc3);
    apply_A_p27_step(Am, sc, tw, xw.r6, xw.r7, 3u, n, lane, acc0, acc1, acc2, acc3);
    apply_A_p27_store(tw, out, acc0, 0u, tc, n, nv, h, w, lane);
    apply_A_p27_store(tw, out, acc1, 1u, tc, n, nv, h, w, lane);
    apply_A_p27_store(tw, out, acc2, 2u, tc, n, nv, h, w, lane);
    apply_A_p27_store(tw, out, acc3, 3u, tc, n, nv, h, w, lane);
}

struct KQPfP27 {
    float4 k0, k1, q0, q1;
};

// Same grid / block / args as k_gdn_chunk_prep_w10 (grid (chunk slots [+ stall padding], nv), 256 threads).
__global__ __launch_bounds__(256) void k_gdn_chunk_prep_p27(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ beta, const float* __restrict__ g, const int32_t* __restrict__ cu_seqlens,
    uint32_t num_seqs, uint32_t nv, float* __restrict__ Wbase, float* __restrict__ Ubase, float* __restrict__ Pbase,
    uint32_t tok_begin, uint32_t tok_end, uint32_t gx_real) {
    __shared__ __attribute__((aligned(16))) PrepLdsP27 sh;
    if (blockIdx.x >= gx_real) return;
    uint32_t tc = 0u, n = 0u, ws_base = 0u;
    if (tok_end == kNoSubChunk) {
        if (!locate_chunk(cu_seqlens, num_seqs, blockIdx.x, tc, n)) return;
    } else if (!locate_chunk_sub(cu_seqlens, blockIdx.x, tok_begin, tok_end, tc, n, ws_base)) {
        return;
    }
    float* __restrict__ Wout = Wbase - uint64_t(ws_base) * nv * kD;
    float* __restrict__ Uout = Ubase - uint64_t(ws_base) * nv * kD;
    float* __restrict__ Pout = Pbase - uint64_t(ws_base) * nv * kC;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t w    = tid >> 5;
    const uint32_t h    = blockIdx.y;

    // ---- prefetch: dq = 0 K / Q quarter, wave-0 gate scan, beta (w10 order) ----
    auto issue = [&](uint32_t dq) -> KQPfP27 {
        KQPfP27 pf;
        pf.k0 = load_kq_p27(k, tid, 0u, dq, tc, n, nv, h);
        pf.q0 = load_kq_p27(q, tid, 0u, dq, tc, n, nv, h);
        pf.k1 = load_kq_p27(k, tid, 1u, dq, tc, n, nv, h);
        pf.q1 = load_kq_p27(q, tid, 1u, dq, tc, n, nv, h);
        return pf;
    };
    KQPfP27 kq_pf = issue(0u);
    float gs0 = 0.0f, gs1 = 0.0f;
    if (w == 0u) {
        const float x0 = lane < n ? g[ri(tc, lane, nv, h)] : 0.0f;
        const float x1 = lane + 32u < n ? g[ri(tc, lane + 32u, nv, h)] : 0.0f;
        prep_gscan_w10(x0, x1, lane, n, gs0, gs1);
    }
    float bs_reg = 0.0f;
    if (tid >= 32u && tid < 32u + kC) {
        const uint32_t i = tid - 32u;
        bs_reg           = i < n ? beta[ri(tc, i, nv, h)] : 0.0f;
    }

    // ---- Step 1: exact FP32 L_raw / P_raw (w10's 4x2 tile mapping, d ascending in 4 quarter passes) ----
    uint32_t by = static_cast<uint32_t>(sqrtf(static_cast<float>(tid) + 0.5f));
    if (by * by > tid) --by;
    if ((by + 1u) * (by + 1u) <= tid) ++by;
    const uint32_t rem = tid - by * by;
    const uint32_t bx  = rem >> 1;
    const uint32_t sub = (bx == by) ? 1u : (rem & 1u);
    const uint32_t i0  = by * 4u + sub * 2u;
    const uint32_t j0  = bx * 4u;

    float aL00 = 0.0f, aL01 = 0.0f, aL02 = 0.0f, aL03 = 0.0f, aL10 = 0.0f, aL11 = 0.0f, aL12 = 0.0f, aL13 = 0.0f;
    float aP00 = 0.0f, aP01 = 0.0f, aP02 = 0.0f, aP03 = 0.0f, aP10 = 0.0f, aP11 = 0.0f, aP12 = 0.0f, aP13 = 0.0f;
    float d_a = 0.0f;
    float d_b = 0.0f;

#pragma unroll
    for (uint32_t dq = 0u; dq < 4u; ++dq) {
        stage_kq_p27(sh, tid, 0u, kq_pf.k0, kq_pf.q0);
        stage_kq_p27(sh, tid, 1u, kq_pf.k1, kq_pf.q1);
        if (dq + 1u < 4u) kq_pf = issue(dq + 1u);  // the next quarter's HBM loads fly across this quarter's FMAs
        q4_lds_barrier();

        if (i0 < n) {
            const uint32_t sw_i0 = (i0 >> 2) & 7u;
            const uint32_t sw_j0 = (j0 >> 2) & 7u;
            auto           load_frag = [&](uint32_t d4) -> FragW10 {
                const uint32_t dk = d4 ^ sw_i0;
                const uint32_t db = d4 ^ sw_j0;
                FragW10        f;
                f.ak0 = *reinterpret_cast<const float4*>(sh.s1.Kh + (i0 + 0u) * 32u + dk * 4u);
                f.ak1 = *reinterpret_cast<const float4*>(sh.s1.Kh + (i0 + 1u) * 32u + dk * 4u);
                f.aq0 = *reinterpret_cast<const float4*>(sh.s1.Qh + (i0 + 0u) * 32u + dk * 4u);
                f.aq1 = *reinterpret_cast<const float4*>(sh.s1.Qh + (i0 + 1u) * 32u + dk * 4u);
                f.bk0 = *reinterpret_cast<const float4*>(sh.s1.Kh + (j0 + 0u) * 32u + db * 4u);
                f.bk1 = *reinterpret_cast<const float4*>(sh.s1.Kh + (j0 + 1u) * 32u + db * 4u);
                f.bk2 = *reinterpret_cast<const float4*>(sh.s1.Kh + (j0 + 2u) * 32u + db * 4u);
                f.bk3 = *reinterpret_cast<const float4*>(sh.s1.Kh + (j0 + 3u) * 32u + db * 4u);
                return f;
            };
            FragW10 cur = load_frag(0u);
#pragma unroll
            for (uint32_t d4 = 0u; d4 < 8u; ++d4) {
                FragW10 nxt = cur;
                if (d4 + 1u < 8u) nxt = load_frag(d4 + 1u);
                aL00 = fma4(aL00, cur.ak0, cur.bk0);
                aL01 = fma4(aL01, cur.ak0, cur.bk1);
                aL02 = fma4(aL02, cur.ak0, cur.bk2);
                aL03 = fma4(aL03, cur.ak0, cur.bk3);
                aL10 = fma4(aL10, cur.ak1, cur.bk0);
                aL11 = fma4(aL11, cur.ak1, cur.bk1);
                aL12 = fma4(aL12, cur.ak1, cur.bk2);
                aL13 = fma4(aL13, cur.ak1, cur.bk3);
                aP00 = fma4(aP00, cur.aq0, cur.bk0);
                aP01 = fma4(aP01, cur.aq0, cur.bk1);
                aP02 = fma4(aP02, cur.aq0, cur.bk2);
                aP03 = fma4(aP03, cur.aq0, cur.bk3);
                aP10 = fma4(aP10, cur.aq1, cur.bk0);
                aP11 = fma4(aP11, cur.aq1, cur.bk1);
                aP12 = fma4(aP12, cur.aq1, cur.bk2);
                aP13 = fma4(aP13, cur.aq1, cur.bk3);
                cur = nxt;
            }
        }
        if (w == 0u) {
            const uint32_t k_blk      = lane & 15u;
            const uint32_t r_base     = k_blk * 4u;
            const bool     is_diag_pp = (lane >= 16u);
            if (r_base < n) {
                const uint32_t sw = k_blk & 7u;
#pragma unroll
                for (uint32_t d4 = 0u; d4 < 8u; ++d4) {
                    const uint32_t dd = d4 ^ sw;
                    const float4   k0 = *reinterpret_cast<const float4*>(sh.s1.Kh + (r_base + 0u) * 32u + dd * 4u);
                    const float4   k1 = *reinterpret_cast<const float4*>(sh.s1.Kh + (r_base + 1u) * 32u + dd * 4u);
                    const float4   q0 = *reinterpret_cast<const float4*>(sh.s1.Qh + (r_base + 0u) * 32u + dd * 4u);
                    const float4   q1 = *reinterpret_cast<const float4*>(sh.s1.Qh + (r_base + 1u) * 32u + dd * 4u);
                    const float4   xa = is_diag_pp ? q0 : k1;
                    const float4   yb = is_diag_pp ? k1 : k0;
                    d_a               = fma4(d_a, xa, k0);
                    d_b               = fma4(d_b, q1, yb);
                }
            }
        }
        q4_lds_barrier();
    }

    // sh.s1 is dead: Gs / Bs (Am pad) / zeroed Am.
    float* const Am = sh.s234.Am;
    prep_gb_init_p27(Am, tid, w, lane, gs0, gs1, bs_reg, n == kC);
    q4_lds_barrier();

    prep_lp_p27(Am, Pout, tc, n, nv, h, tid, w, lane, i0, j0, aL00, aL01, aL02, aL03, aL10, aL11, aL12, aL13, aP00, aP01, aP02,
                aP03, aP10, aP11, aP12, aP13, d_a, d_b);

    // Wave w's coalesced 16 columns of K (flies during Step 2).
    const Col8W10 k_w = load_col8_w10(k, tc, n, nv, h, w, lane);
    q4_lds_barrier();  // L complete in Am, diag 1.0

    // ---- Step 2: A = (I - L)^-1 ----
    prep_inv_p27(Am, n, tid, w, lane);

    // ---- Steps 3 & 4 (w10<true>'s order: V tile issued between the last W k-step and the W stores) ----
    const float* const cs = Am + kP27Cs;
    const float* const bs = Am + kP27Bs;
    float (*tw)[16]       = sh.s234.tw[w];
    v8f32 acc0 = zero8(), acc1 = zero8(), acc2 = zero8(), acc3 = zero8();
    apply_A_p27_step(Am, cs, tw, k_w.r0, k_w.r1, 0u, n, lane, acc0, acc1, acc2, acc3);
    apply_A_p27_step(Am, cs, tw, k_w.r2, k_w.r3, 1u, n, lane, acc0, acc1, acc2, acc3);
    apply_A_p27_step(Am, cs, tw, k_w.r4, k_w.r5, 2u, n, lane, acc0, acc1, acc2, acc3);
    apply_A_p27_step(Am, cs, tw, k_w.r6, k_w.r7, 3u, n, lane, acc0, acc1, acc2, acc3);
    gdn_compiler_fence();  // k_w is dead: v_w does not overlap it
    const Col8W10 v_w = load_col8_w10(v, tc, n, nv, h, w, lane);
    apply_A_p27_store(tw, Wout, acc0, 0u, tc, n, nv, h, w, lane);
    apply_A_p27_store(tw, Wout, acc1, 1u, tc, n, nv, h, w, lane);
    apply_A_p27_store(tw, Wout, acc2, 2u, tc, n, nv, h, w, lane);
    apply_A_p27_store(tw, Wout, acc3, 3u, tc, n, nv, h, w, lane);
    apply_A_p27(Am, bs, tw, v_w, Uout, tc, n, nv, h, w, lane);
}

// ==== [P30W2] MAGNETO_Q4_PF_GDN_BF16_P30W2 (default 1; exactly "0" disables): k_gdn_chunk_prep_p30w2 ===========================
// Replaces k_gdn_chunk_prep_w10<true> in the W17 prep slot (same grid / block / args / F32 W / U / P workspace layout).
// Why: w10<true>'s Step 1 (L_raw = K K^T, P_raw = Q K^T over the 10 lower 16 x 16 tiles, d = 128) is pure FP32 SIMT -- 16 fma4
// accumulators per thread fed by 8 LDS float4 reads per d4 step (1 MiB of LDS reads per block), staged through a 32 KiB LDS
// union (2 blocks / WGP) behind 4 barriers. P30W2 runs Step 1 on native BF16 WMMA with operands read straight from global
// memory (no LDS staging, no Step-1 barrier):
//   * every product uses the (hi, lo) BF16 split of the FP32 operands, accumulated ah*bh + ah*bl + al*bh in FP32
//     (wmma3: relative operand error ~2^-16; BF16 keeps FP32's exponent range, so no scaling / FP16 overflow is possible).
//     L_raw MUST stay 3-term ((I - L)^-1 amplifies L error, see the file header); P_raw uses the same 3-term product so the
//     output path stays within the FAST_PREFILL=4 o / S gates;
//   * wave w owns lower tile pair w = (bi, bj) of {(0,0),(1,0),(1,1),(2,0),(2,1),(2,2),(3,0),(3,1)} for BOTH L and P (they share
//     the K_bj B operand: 3 splits / 6 WMMAs per 16-d step); tiles (3,2) / (3,3) are spread over waves 0..3 (L32, P32, L33, P33);
//     fragments of d-step ks + 1 are loaded while ks is split / multiplied (rolled loop: bounded live ranges, no spill risk);
//     rows >= n are zero by SELECT (never multiply-by-zero on a stale row; addresses stay inside the chunk);
//   * the epilogue applies P27's element formulas verbatim: L_ij = -(beta_i L_raw) e^{G_i - G_j} (j < i) into Am,
//     P_ij = P_raw e^{G_i - G_j} (j <= i, 0 above the diagonal) to the workspace; Gs / Bs / Cs, softplus-free gates, the
//     Neumann / forward-substitution inverse (Step 2) and W / U (Steps 3 / 4) are P27's FP32 / wmma3 code unchanged.
// LDS: PrepLdsP27 (21,504 B: 3 blocks / WGP; its Step-1 half is simply unused). Barriers: 2 before Step 2 (Gs / Bs / zeroed Am;
// L / P written) instead of w10's 4 + 2 -- all q4_lds_barrier (LDS-only, no global_inv), none in a lane- / wave-dependent branch.
// VGPRs (estimate; the ISA dump decides): Step 1 = 3 accumulators (24) + 2 x 5 fragments (80) + 1 HL split pair (16) + addressing;
// Steps 2-4 = P27's (<= w10<true>'s peak of acc 32 + one Col8W10 tile 32 + transients).
__device__ __forceinline__ uint32_t p30w2_pair_bi(uint32_t w) { return w >= 6u ? 3u : (w >= 3u ? 2u : (w >= 1u ? 1u : 0u)); }

__global__ __launch_bounds__(256) void k_gdn_chunk_prep_p30w2(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ beta, const float* __restrict__ g, const int32_t* __restrict__ cu_seqlens,
    uint32_t num_seqs, uint32_t nv, float* __restrict__ Wbase, float* __restrict__ Ubase, float* __restrict__ Pbase,
    uint32_t tok_begin, uint32_t tok_end, uint32_t gx_real) {
    __shared__ __attribute__((aligned(16))) PrepLdsP27 sh;
    if (blockIdx.x >= gx_real) return;
    uint32_t tc = 0u, n = 0u, ws_base = 0u;
    if (tok_end == kNoSubChunk) {
        if (!locate_chunk(cu_seqlens, num_seqs, blockIdx.x, tc, n)) return;
    } else if (!locate_chunk_sub(cu_seqlens, blockIdx.x, tok_begin, tok_end, tc, n, ws_base)) {
        return;
    }
    float* __restrict__ Wout = Wbase - uint64_t(ws_base) * nv * kD;
    float* __restrict__ Uout = Ubase - uint64_t(ws_base) * nv * kD;
    float* __restrict__ Pout = Pbase - uint64_t(ws_base) * nv * kC;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t w    = tid >> 5;
    const uint32_t h    = blockIdx.y;
    const uint32_t r16  = lane & 15u;
    const uint32_t hh   = lane >> 4;

    // ---- gates (wave 0 scan) and beta: issued first, consumed after Step 1 (P27 order) ----
    float gs0 = 0.0f, gs1 = 0.0f;
    if (w == 0u) {
        const float x0 = lane < n ? g[ri(tc, lane, nv, h)] : 0.0f;
        const float x1 = lane + 32u < n ? g[ri(tc, lane + 32u, nv, h)] : 0.0f;
        prep_gscan_w10(x0, x1, lane, n, gs0, gs1);
    }
    float bs_reg = 0.0f;
    if (tid >= 32u && tid < 32u + kC) {
        const uint32_t i = tid - 32u;
        bs_reg           = i < n ? beta[ri(tc, i, nv, h)] : 0.0f;
    }

    // ---- Step 1: L_raw = K K^T, P_raw = Q K^T on BF16 wmma3 (FP32 accumulation), operands straight from global ----
    // Fragment of chunk row `row` (A: row of the tile, B: column of the tile), dims 16 ks + 8 hh .. + 7; rows >= n -> 0 (SELECT).
    auto ldf = [&](const float* __restrict__ src, uint32_t row, uint32_t ks) -> v8f32 {
        const uint32_t rr = row < n ? row : 0u;
        v8f32          x  = load8(src + rb(tc, rr, nv, h) + ks * 16u + hh * 8u);
        if (row >= n) x = zero8();
        return x;
    };
    const uint32_t bi     = p30w2_pair_bi(w);
    const uint32_t bj     = w - (bi * (bi + 1u)) / 2u;
    const uint32_t xbj    = (w < 2u) ? 2u : 3u;   // extra tile (3, xbj) of waves 0..3
    const bool     x_is_p = (w & 1u) != 0u;       // waves 1 / 3: P tile, waves 0 / 2: L tile
    const bool     run_m  = bi * 16u < n;         // wave-uniform
    const bool     run_x  = (w < 4u) && (48u < n);  // wave-uniform (implies run_m)
    v8f32          aL = zero8(), aP = zero8(), aX = zero8();
    if (run_m) {
        const float* const xsrc = x_is_p ? q : k;
        v8f32 fk = ldf(k, bi * 16u + r16, 0u);
        v8f32 fq = ldf(q, bi * 16u + r16, 0u);
        v8f32 fb = ldf(k, bj * 16u + r16, 0u);
        v8f32 fx = zero8(), fy = zero8();
        if (run_x) {
            fx = ldf(xsrc, 48u + r16, 0u);
            fy = ldf(k, xbj * 16u + r16, 0u);
        }
#pragma unroll 1
        for (uint32_t ks = 0u; ks < kD / 16u; ++ks) {
            v8f32 nk = fk, nq = fq, nbv = fb, nx = fx, ny = fy;
            if (ks + 1u < kD / 16u) {  // uniform: the next d-step's fragments fly under this step's splits / WMMAs
                nk  = ldf(k, bi * 16u + r16, ks + 1u);
                nq  = ldf(q, bi * 16u + r16, ks + 1u);
                nbv = ldf(k, bj * 16u + r16, ks + 1u);
                if (run_x) {
                    nx = ldf(xsrc, 48u + r16, ks + 1u);
                    ny = ldf(k, xbj * 16u + r16, ks + 1u);
                }
            }
            const HL hb = split_hl(fb);
            aL          = wmma3(aL, split_hl(fk), hb);
            aP          = wmma3(aP, split_hl(fq), hb);
            if (run_x) aX = wmma3(aX, split_hl(fx), split_hl(fy));
            fk = nk;
            fq = nq;
            fb = nbv;
            fx = nx;
            fy = ny;
        }
    }

    // Gs / Bs (Am pad) / zeroed Am (diagonal blocks only for full chunks: every strictly-lower element is written below).
    float* const Am = sh.s234.Am;
    prep_gb_init_p27(Am, tid, w, lane, gs0, gs1, bs_reg, n == kC);
    q4_lds_barrier();

    // ---- L / P epilogue (P27's prep_elem formulas; accumulator lane = column j, rows 8 hh + e) ----
    const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (tid < kC) Am[tid * kAS + kP27Cs] = tid < n ? Am[tid * kAS + kP27Bs] * expf(Am[tid * kAS + kP27Gs]) : 0.0f;
    auto emit_l = [&](const v8f32& acc, uint32_t ti, uint32_t tj) {
        const uint32_t j  = tj * 16u + r16;
        const float    gj = Am[j * kAS + kP27Gs];
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t i = ti * 16u + hh * 8u + e;
            if (i < n && j < i) {
                const float ex   = expf(Am[i * kAS + kP27Gs] - gj);
                Am[i * kAS + j] = -(Am[i * kAS + kP27Bs] * acc[e]) * ex;
            }
        }
    };
    auto emit_p = [&](const v8f32& acc, uint32_t ti, uint32_t tj) {
        const uint32_t j  = tj * 16u + r16;
        const float    gj = Am[j * kAS + kP27Gs];
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t i = ti * 16u + hh * 8u + e;
            if (i < n) Pout[ri(tc, i, nv, h) * kC + j] = (j <= i) ? acc[e] * expf(Am[i * kAS + kP27Gs] - gj) : 0.0f;
        }
    };
    if (run_m) {
        emit_l(aL, bi, bj);
        emit_p(aP, bi, bj);
    }
    if (run_x) {
        if (x_is_p) emit_p(aX, 3u, xbj);
        else        emit_l(aX, 3u, xbj);
    }
    // P strictly above the diagonal 16 x 16 tiles: zero (float4 granules of columns >= 16 (i / 16 + 1)).
    for (uint32_t idx = tid; idx < kC * 16u; idx += 256u) {
        const uint32_t i  = idx >> 4;
        const uint32_t cb = idx & 15u;
        if (i < n && cb >= ((i >> 4) + 1u) * 4u) *reinterpret_cast<float4*>(Pout + ri(tc, i, nv, h) * kC + cb * 4u) = zero4;
    }
    if (tid < n) Am[tid * kAS + tid] = 1.0f;

    // Wave w's coalesced 16 columns of K (flies during Step 2).
    const Col8W10 k_w = load_col8_w10(k, tc, n, nv, h, w, lane);
    q4_lds_barrier();  // L complete in Am, diag 1.0, Cs published

    // ---- Step 2: A = (I - L)^-1 (exact FP32, P27) ----
    prep_inv_p27(Am, n, tid, w, lane);

    // ---- Steps 3 & 4 (P27 verbatim: wmma3 W / U, V tile issued between the last W k-step and the W stores) ----
    const float* const cs = Am + kP27Cs;
    const float* const bs = Am + kP27Bs;
    float (*tw)[16]       = sh.s234.tw[w];
    v8f32 acc0 = zero8(), acc1 = zero8(), acc2 = zero8(), acc3 = zero8();
    apply_A_p27_step(Am, cs, tw, k_w.r0, k_w.r1, 0u, n, lane, acc0, acc1, acc2, acc3);
    apply_A_p27_step(Am, cs, tw, k_w.r2, k_w.r3, 1u, n, lane, acc0, acc1, acc2, acc3);
    apply_A_p27_step(Am, cs, tw, k_w.r4, k_w.r5, 2u, n, lane, acc0, acc1, acc2, acc3);
    apply_A_p27_step(Am, cs, tw, k_w.r6, k_w.r7, 3u, n, lane, acc0, acc1, acc2, acc3);
    gdn_compiler_fence();  // k_w is dead: v_w does not overlap it
    const Col8W10 v_w = load_col8_w10(v, tc, n, nv, h, w, lane);
    apply_A_p27_store(tw, Wout, acc0, 0u, tc, n, nv, h, w, lane);
    apply_A_p27_store(tw, Wout, acc1, 1u, tc, n, nv, h, w, lane);
    apply_A_p27_store(tw, Wout, acc2, 2u, tc, n, nv, h, w, lane);
    apply_A_p27_store(tw, Wout, acc3, 3u, tc, n, nv, h, w, lane);
    apply_A_p27(Am, bs, tw, v_w, Uout, tc, n, nv, h, w, lane);
}

// [P16-W13] MAGNETO_Q4_GDN_PREP_W13: KV-head pair prep. With qk_repeated_by_ratio and nv == 2 * nk, v-heads (2j, 2j + 1) read the
// bit-identical q / k rows, so one block owns the pair: the exact FP32 K K^T / Q K^T accumulators (Step 1) are computed ONCE and
// reused for both heads; everything head-dependent (g / beta, Gs / Bs / Cs, L, P, A, W, U) is redone per head through the same
// helpers as k_gdn_chunk_prep_w10 (prep_gb_init_w10 / prep_lp_w10 / prep_inv_w10; 0-bit-diff W / U / P). The K column tile k_w is
// re-read per head (L2 hit) so its live range ends before v_w's, as in w10. Grid (gx, nk); same 32 KiB LDS union.
// [P22-W4] The body is shared by k_gdn_chunk_prep_w13_pair (kW17 = false: the W13 code as it was) and k_gdn_chunk_prep_p22_pair
// (kW17 = true): per head, W17's two 0-bit changes of k_gdn_chunk_prep_w10<true> --
//   * full chunks (n == kC): prep_gb_init_w10(diag_only) zeroes only the four 16 x 16 diagonal blocks of Am. Valid for head h0 + 1
//     too: prep_lp_w10 rewrites EVERY strictly-lower element and the diagonal for n == kC, the in-block solve / apply_A only read
//     the (re-zeroed) upper triangles of the diagonal blocks, and the strictly-upper off-diagonal blocks are never read -- so
//     head h0's A left in Am is never observed;
//   * the V column tile v_w is requested right after the last W k-step consumed k_w (compiler fence: no live-range overlap) and
//     before the four W tile stores (apply_A_w10_step x 4 + apply_A_w10_store x 4 == apply_A_w10, op for op).
// Register budget: the W17 sequence keeps at most acc0..3 (32) + v_w (32) live where W13 kept acc0..3 + k_w (32) -- the same peak
// as both verified parents (w13_pair, w10<true>); every array index is a compile-time constant (Col8W10 / FragW10 scalar fields).
template <bool kW17 = false>
__global__ __launch_bounds__(256) void k_gdn_chunk_prep_pair_w10(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ beta, const float* __restrict__ g, const int32_t* __restrict__ cu_seqlens,
    uint32_t num_seqs, uint32_t nv, float* __restrict__ Wbase, float* __restrict__ Ubase, float* __restrict__ Pbase,
    uint32_t tok_begin, uint32_t tok_end, uint32_t gx_real) {
    __shared__ __attribute__((aligned(16))) PrepLdsW10 sh;
    if (blockIdx.x >= gx_real) return;
    uint32_t tc = 0u, n = 0u, ws_base = 0u;
    if (tok_end == kNoSubChunk) {
        if (!locate_chunk(cu_seqlens, num_seqs, blockIdx.x, tc, n)) return;
    } else if (!locate_chunk_sub(cu_seqlens, blockIdx.x, tok_begin, tok_end, tc, n, ws_base)) {
        return;
    }
    float* __restrict__ Wout = Wbase - uint64_t(ws_base) * nv * kD;
    float* __restrict__ Uout = Ubase - uint64_t(ws_base) * nv * kD;
    float* __restrict__ Pout = Pbase - uint64_t(ws_base) * nv * kC;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t w    = tid >> 5;
    const uint32_t h0   = 2u * blockIdx.y;  // q / k rows of heads h0 and h0 + 1 are bit-identical (qk_repeated_by_ratio)

    // ---- prefetch: dh = 0 K / Q (head h0's rows == head h0 + 1's), raw g / beta of h0 ----
    auto issue = [&](uint32_t dh) -> KQPfW10 {
        KQPfW10 pf;
        pf.k0 = load_kq_w10(k, tid, 0u, dh, tc, n, nv, h0);
        pf.q0 = load_kq_w10(q, tid, 0u, dh, tc, n, nv, h0);
        pf.k1 = load_kq_w10(k, tid, 1u, dh, tc, n, nv, h0);
        pf.q1 = load_kq_w10(q, tid, 1u, dh, tc, n, nv, h0);
        pf.k2 = load_kq_w10(k, tid, 2u, dh, tc, n, nv, h0);
        pf.q2 = load_kq_w10(q, tid, 2u, dh, tc, n, nv, h0);
        pf.k3 = load_kq_w10(k, tid, 3u, dh, tc, n, nv, h0);
        pf.q3 = load_kq_w10(q, tid, 3u, dh, tc, n, nv, h0);
        return pf;
    };
    KQPfW10 kq_pf = issue(0u);
    // Raw (unscanned) g of tokens lane / lane + 32 (wave 0) and beta of token tid - 32 (tids 32 .. 32 + kC): 3 VGPRs live.
    float gx0 = 0.0f, gx1 = 0.0f, bsr = 0.0f;
    auto  load_gb_raw = [&](uint32_t hh) {
        if (w == 0u) {
            gx0 = lane < n ? g[ri(tc, lane, nv, hh)] : 0.0f;
            gx1 = lane + 32u < n ? g[ri(tc, lane + 32u, nv, hh)] : 0.0f;
        }
        if (tid >= 32u && tid < 32u + kC) {
            const uint32_t i = tid - 32u;
            bsr              = i < n ? beta[ri(tc, i, nv, hh)] : 0.0f;
        }
    };
    load_gb_raw(h0);

    // ---- Step 1 (ONCE for the pair): exact FP32 L_raw / P_raw ----
    uint32_t by = static_cast<uint32_t>(sqrtf(static_cast<float>(tid) + 0.5f));
    if (by * by > tid) --by;
    if ((by + 1u) * (by + 1u) <= tid) ++by;
    const uint32_t rem = tid - by * by;
    const uint32_t bx  = rem >> 1;
    const uint32_t sub = (bx == by) ? 1u : (rem & 1u);
    const uint32_t i0  = by * 4u + sub * 2u;
    const uint32_t j0  = bx * 4u;

    float aL00 = 0.0f, aL01 = 0.0f, aL02 = 0.0f, aL03 = 0.0f, aL10 = 0.0f, aL11 = 0.0f, aL12 = 0.0f, aL13 = 0.0f;
    float aP00 = 0.0f, aP01 = 0.0f, aP02 = 0.0f, aP03 = 0.0f, aP10 = 0.0f, aP11 = 0.0f, aP12 = 0.0f, aP13 = 0.0f;
    float d_a = 0.0f;
    float d_b = 0.0f;

#pragma unroll
    for (uint32_t dh = 0u; dh < 2u; ++dh) {
        stage_kq_w10(sh, tid, 0u, kq_pf.k0, kq_pf.q0);
        stage_kq_w10(sh, tid, 1u, kq_pf.k1, kq_pf.q1);
        stage_kq_w10(sh, tid, 2u, kq_pf.k2, kq_pf.q2);
        stage_kq_w10(sh, tid, 3u, kq_pf.k3, kq_pf.q3);
        if (dh == 0u) kq_pf = issue(1u);  // dh = 1 HBM loads fly across dh = 0's FMAs
        q4_lds_barrier();

        if (i0 < n) {
            const uint32_t sw_i0 = (i0 >> 2) & 7u;
            const uint32_t sw_j0 = (j0 >> 2) & 7u;
            auto           load_frag = [&](uint32_t d4) -> FragW10 {
                const uint32_t dk = d4 ^ sw_i0;
                const uint32_t db = d4 ^ sw_j0;
                FragW10        f;
                f.ak0 = *reinterpret_cast<const float4*>(sh.s1.Kh + (i0 + 0u) * 64u + dk * 4u);
                f.ak1 = *reinterpret_cast<const float4*>(sh.s1.Kh + (i0 + 1u) * 64u + dk * 4u);
                f.aq0 = *reinterpret_cast<const float4*>(sh.s1.Qh + (i0 + 0u) * 64u + dk * 4u);
                f.aq1 = *reinterpret_cast<const float4*>(sh.s1.Qh + (i0 + 1u) * 64u + dk * 4u);
                f.bk0 = *reinterpret_cast<const float4*>(sh.s1.Kh + (j0 + 0u) * 64u + db * 4u);
                f.bk1 = *reinterpret_cast<const float4*>(sh.s1.Kh + (j0 + 1u) * 64u + db * 4u);
                f.bk2 = *reinterpret_cast<const float4*>(sh.s1.Kh + (j0 + 2u) * 64u + db * 4u);
                f.bk3 = *reinterpret_cast<const float4*>(sh.s1.Kh + (j0 + 3u) * 64u + db * 4u);
                return f;
            };
            FragW10 cur = load_frag(0u);
#pragma unroll
            for (uint32_t d4 = 0u; d4 < 16u; ++d4) {
                FragW10 nxt = cur;
                if (d4 + 1u < 16u) nxt = load_frag(d4 + 1u);
                aL00 = fma4(aL00, cur.ak0, cur.bk0);
                aL01 = fma4(aL01, cur.ak0, cur.bk1);
                aL02 = fma4(aL02, cur.ak0, cur.bk2);
                aL03 = fma4(aL03, cur.ak0, cur.bk3);
                aL10 = fma4(aL10, cur.ak1, cur.bk0);
                aL11 = fma4(aL11, cur.ak1, cur.bk1);
                aL12 = fma4(aL12, cur.ak1, cur.bk2);
                aL13 = fma4(aL13, cur.ak1, cur.bk3);
                aP00 = fma4(aP00, cur.aq0, cur.bk0);
                aP01 = fma4(aP01, cur.aq0, cur.bk1);
                aP02 = fma4(aP02, cur.aq0, cur.bk2);
                aP03 = fma4(aP03, cur.aq0, cur.bk3);
                aP10 = fma4(aP10, cur.aq1, cur.bk0);
                aP11 = fma4(aP11, cur.aq1, cur.bk1);
                aP12 = fma4(aP12, cur.aq1, cur.bk2);
                aP13 = fma4(aP13, cur.aq1, cur.bk3);
                cur = nxt;
            }
        }
        if (w == 0u) {
            const uint32_t k_blk      = lane & 15u;
            const uint32_t r_base     = k_blk * 4u;
            const bool     is_diag_pp = (lane >= 16u);
            if (r_base < n) {
                const uint32_t sw = k_blk & 7u;
#pragma unroll
                for (uint32_t d4 = 0u; d4 < 16u; ++d4) {
                    const uint32_t dd = d4 ^ sw;
                    const float4   k0 = *reinterpret_cast<const float4*>(sh.s1.Kh + (r_base + 0u) * 64u + dd * 4u);
                    const float4   k1 = *reinterpret_cast<const float4*>(sh.s1.Kh + (r_base + 1u) * 64u + dd * 4u);
                    const float4   q0 = *reinterpret_cast<const float4*>(sh.s1.Qh + (r_base + 0u) * 64u + dd * 4u);
                    const float4   q1 = *reinterpret_cast<const float4*>(sh.s1.Qh + (r_base + 1u) * 64u + dd * 4u);
                    const float4   xa = is_diag_pp ? q0 : k1;
                    const float4   yb = is_diag_pp ? k1 : k0;
                    d_a               = fma4(d_a, xa, k0);
                    d_b               = fma4(d_b, q1, yb);
                }
            }
        }
        q4_lds_barrier();  // fences every sh.s1 read before sh.s234 (aliased) is written below
    }

    // Helper for one head of the pair: Gs / Bs / Cs / L / P -> A = (I - L)^-1 -> W, U.
    // Unrolled explicitly (2 calls below instead of a rolled loop) so LLVM never extends acol/v_w/apply_A live ranges across
    // a loop backedge -> keeps PRIV=0.
    auto run_head = [&](uint32_t h, float hg0, float hg1, float hbs, bool preload_next_gb) __attribute__((always_inline)) {
        // sh.s1 (h == h0) / head h0's tables (h == h0 + 1) are dead: Gs / Bs / zeroed Am.
        float gs0 = 0.0f, gs1 = 0.0f;
        if (w == 0u) prep_gscan_w10(hg0, hg1, lane, n, gs0, gs1);
        prep_gb_init_w10(sh, tid, w, lane, gs0, gs1, hbs, kW17 && n == kC);
        if (preload_next_gb) load_gb_raw(h0 + 1u);  // head h0 + 1's g / beta fly across head h0's P writes / Step 2 / apply_A
        q4_lds_barrier();

        prep_lp_w10(sh, Pout, tc, n, nv, h, tid, w, lane, i0, j0, aL00, aL01, aL02, aL03, aL10, aL11, aL12, aL13, aP00,
                    aP01, aP02, aP03, aP10, aP11, aP12, aP13, d_a, d_b);

        // Wave w's coalesced 16 columns of K (flies during Step 2). Reloaded per head from head h0's rows (== head h0 + 1's;
        // an L2 hit the second time) so its live range ends before v_w's: no extra 32 VGPRs at the U apply.
        const Col8W10 k_w = load_col8_w10(k, tc, n, nv, h0, w, lane);
        q4_lds_barrier();  // L complete in Am, diag 1.0

        // ---- Step 2: A = (I - L)^-1 ----
        prep_inv_w10(sh, n, tid, w, lane);

        // ---- Steps 3 & 4: wave-private tile_w staging, no workgroup barriers ----
        const float* Am = sh.s234.Am;
        if constexpr (kW17) {
            // [P22-W4] k_gdn_chunk_prep_w10<true>'s sequence: same operations / order as apply_A_w10 (W), with the V tile
            // issued between the last k-step and the W stores.
            v8f32 acc0 = zero8(), acc1 = zero8(), acc2 = zero8(), acc3 = zero8();
            float (*tw)[16] = sh.s234.u.tile_w[w];
            apply_A_w10_step(Am, sh.s234.Cs, tw, k_w.r0, k_w.r1, 0u, n, lane, acc0, acc1, acc2, acc3);
            apply_A_w10_step(Am, sh.s234.Cs, tw, k_w.r2, k_w.r3, 1u, n, lane, acc0, acc1, acc2, acc3);
            apply_A_w10_step(Am, sh.s234.Cs, tw, k_w.r4, k_w.r5, 2u, n, lane, acc0, acc1, acc2, acc3);
            apply_A_w10_step(Am, sh.s234.Cs, tw, k_w.r6, k_w.r7, 3u, n, lane, acc0, acc1, acc2, acc3);
            gdn_compiler_fence();  // k_w is dead: v_w does not overlap it
            const Col8W10 v_w = load_col8_w10(v, tc, n, nv, h, w, lane);
            apply_A_w10_store(tw, Wout, acc0, 0u, tc, n, nv, h, w, lane);
            apply_A_w10_store(tw, Wout, acc1, 1u, tc, n, nv, h, w, lane);
            apply_A_w10_store(tw, Wout, acc2, 2u, tc, n, nv, h, w, lane);
            apply_A_w10_store(tw, Wout, acc3, 3u, tc, n, nv, h, w, lane);
            apply_A_w10(Am, sh.s234.Bs, tw, v_w, Uout, tc, n, nv, h, w, lane);
        } else {
            apply_A_w10(Am, sh.s234.Cs, sh.s234.u.tile_w[w], k_w, Wout, tc, n, nv, h, w, lane);
            const Col8W10 v_w = load_col8_w10(v, tc, n, nv, h, w, lane);  // after k_w's last use: live ranges do not overlap
            apply_A_w10(Am, sh.s234.Bs, sh.s234.u.tile_w[w], v_w, Uout, tc, n, nv, h, w, lane);
        }
    };

    run_head(h0, gx0, gx1, bsr, true);
    // Every wave's LDS reads of head h0 (Am / Bs / Cs in apply_A_w10, aliased tile_w / Ls / Ts) must complete before
    // Gs / Bs / Am (and later Cs / Ls) are overwritten for head h0 + 1.
    q4_lds_barrier();
    run_head(h0 + 1u, gx0, gx1, bsr, false);
}

// ---- [P16-W15] MAGNETO_Q4_GDN_W15 prep stage (modes 1 / 2): k_gdn_chunk_prep_w15 ----------------------------------------------
// k_gdn_chunk_prep_w10 with Step 1 (L_raw = K K^T, P_raw = Q K^T) moved from exact-FP32 SIMT (every thread: 2 x 4 L + 2 x 4 P
// outputs = 2048 FMAs and 256 ds_load_b128 per thread, LDS-bandwidth bound) onto FP16 WMMA (v_wmma_f32_16x16x16_f16, FP32
// accumulation) with a pow2-scaled (hi, lo) operand split (~2^-22 relative operand error; NOT BF16 (hi, lo): its ~2^-16 operand
// error is amplified by A = (I - L)^-1). Why prep_opt<9> / <10> (the existing (hi, lo) FP16 WMMA Step 1) lost to w10: their
// split_hl_f16 recomputes a per-(row, 16-dim k-step) scale (row_amax8 shuffle) for EVERY fragment of EVERY k-step on EVERY wave
// that uses it, and wmma3_f16_acc folds each k-step with 8 __shfl + 16 FMAs (the scale changes per k-step), so the WMMA loop
// is VALU / shuffle bound; prep<10> also kept the SIMT L next to the WMMA P (VGPR 254). Here:
//   * one pow2 scale per (row, tensor) over ALL 128 dims (16-lane |max| reduction of the staging loads, no barrier): the scale is
//     constant over K, so each product is 3 back-to-back WMMAs (hi hi + hi lo + lo hi) into ONE FP32 accumulator with no VALU in
//     the k-loop; the scales are applied once in the epilogue ((acc * s_row) * s_col: exact pow2 multiplies);
//   * K and Q are split ONCE at staging into FP16 hi / lo LDS tiles (64-dim halves, 16 B chunk XOR swizzle; 4 x 8 KiB = 32 KiB,
//     aliasing the W10 Step-2..4 tables exactly like PrepLdsW10::s1), so no wave re-splits a fragment;
//   * 10 lower-triangular 16 x 16 (L, P) tile pairs: waves 0, 1 take row tile 3 x column tiles {0, 1} / {2, 3} (sharing the K / Q
//     A fragments), waves 2..7 take (2,0) (2,1) (2,2) (1,0) (1,1) (0,0) (per SIMD: 240 WMMAs each);
//   * both halves of K / Q are loaded up front (16 x float4 per thread; the row scale needs the whole row), the second half's
//     registers are staged after the first half's WMMAs (same 4 barriers as w10's two dh passes).
// lo = f16(scaled - hi) (no 2048 pre-scale: |lo| <= ulp(hi) / 2, its own FP16 rounding is <= 2^-11 relative, the subnormal floor
// is 2^-24 absolute vs a row |max| in [2^14, 2^15)). Rows with |max| < 2^-112 are treated as zero rows (as split_hl_f16);
// non-finite rows propagate through hi (scale 1, lo = 0). Steps 2..4 (A = (I - L)^-1 exact FP32, W / U wmma3) are W10's helpers
// unchanged. Expected deviation vs w10: L / P ~1e-7 relative, W / U / o / S well inside rel_l2 5e-5 (G0-Q unit gate); the G1-Q /
// KL21 gates must be re-run before keeping the default (the L path is no longer exact FP32).
union alignas(16) PrepLdsW15 {
    PrepLdsW10 w10;  // Steps 2..4 (s234: Am / Gs / Bs / Cs / Ls / Ts / tile_w), handed to the W10 helpers as-is
    struct H {
        uint16_t kh[kC * 64u];  // FP16 hi of one 64-dim half of K, [row][64], 16 B chunk c at c ^ (row & 7)
        uint16_t kl[kC * 64u];  // FP16 lo
        uint16_t qh[kC * 64u];
        uint16_t ql[kC * 64u];
    } h;  // Step 1 (32,768 B)
    struct Sc {
        float pad[(sizeof(PrepLdsW10::S234) + 15u) / 16u * 4u];  // everything Steps 2..4 touch
        float sk[kC];  // K row scales (pow2) of the chunk rows
        float sq[kC];  // Q row scales
    } sc;  // written after the Step-1 "h dead" barrier, read by the Step-1 epilogue (never touched by Steps 2..4)
};
static_assert(sizeof(PrepLdsW15) <= 32768u, "PrepLdsW15 must fit 32 KiB");
static_assert(sizeof(PrepLdsW15::H) == 32768u, "PrepLdsW15 Step-1 tiles = 4 x 8 KiB");

// Pow2 row scale (split_hl_f16's rule) from a row |max|: scaled = x * inv in (-32768, 32768); sc = 1 / inv (exact).
__device__ __forceinline__ void w15_row_scale(float am, float& inv, float& sc, bool& ok, bool& nonf) {
    const uint32_t e = (__float_as_uint(am) >> 23) & 0xFFu;
    ok               = e >= 15u && e < 255u;
    nonf             = e == 255u;
    inv              = ok ? __uint_as_float((268u - e) << 23) : 1.0f;
    sc               = ok ? __uint_as_float((e - 14u) << 23) : (nonf ? 1.0f : 0.0f);
}

__device__ __forceinline__ float w15_amax4(const float4& v) {
    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}

// 4 F32 -> 4 FP16 hi + 4 FP16 lo (packed 2 per u32): hi = f16(x * inv), lo = f16(x * inv - hi).
__device__ __forceinline__ void w15_split4(const float4& x, float inv, bool ok, bool nonf, uint2& hi, uint2& lo) {
    const float xs[4] = {x.x * inv, x.y * inv, x.z * inv, x.w * inv};
    uint32_t    hb[4], lb[4];
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        uint32_t hbits = uint32_t(f16_bits(xs[j]));
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+v"(hbits));  // prevent -ffast-math InstCombine from folding fpext(fptrunc(xs)) -> xs
#endif
        const float hf  = h2f(hbits);
        const float rem = xs[j] - hf;
        hb[j]           = (ok || nonf) ? hbits : 0u;
        lb[j]           = ok ? uint32_t(f16_bits(rem)) : 0u;
    }
    hi = make_uint2(hb[0] | (hb[1] << 16), hb[2] | (hb[3] << 16));
    lo = make_uint2(lb[0] | (lb[1] << 16), lb[2] | (lb[3] << 16));
}

// Stage prefetch slot u (rows (tid >> 4) + 16 u, dims 4 (tid & 15) .. + 3 of the current half) of K and Q as FP16 (hi, lo).
__device__ __forceinline__ void w15_stage(PrepLdsW15& sh, uint32_t tid, uint32_t u, const float4& kv, const float4& qv,
                                          float ik, bool kok, bool knf, float iq, bool qok, bool qnf) {
    const uint32_t i    = (tid >> 4) + 16u * u;
    const uint32_t d4   = tid & 15u;
    const uint32_t c    = d4 >> 1;                                       // 16 B chunk (8 halves) of the 128 B row
    const uint32_t eoff = i * 64u + ((c ^ (i & 7u)) * 8u) + (d4 & 1u) * 4u;  // halves
    uint2          kh, kl, qh, ql;
    w15_split4(kv, ik, kok, knf, kh, kl);
    w15_split4(qv, iq, qok, qnf, qh, ql);
    *reinterpret_cast<uint2*>(&sh.h.kh[eoff]) = kh;
    *reinterpret_cast<uint2*>(&sh.h.kl[eoff]) = kl;
    *reinterpret_cast<uint2*>(&sh.h.qh[eoff]) = qh;
    *reinterpret_cast<uint2*>(&sh.h.ql[eoff]) = ql;
}

// WMMA operand fragment (row R, k-step ks of the current half, lane half hh): 8 halves = one 16 B swizzled chunk.
__device__ __forceinline__ v8f16 w15_frag(const uint16_t* tile, uint32_t R, uint32_t ks, uint32_t hh) {
    const uint32_t c = 2u * ks + hh;
    return __builtin_bit_cast(v8f16, *reinterpret_cast<const uint4*>(&tile[R * 64u + ((c ^ (R & 7u)) * 8u)]));
}

// c += a * b on the (hi, lo) split: hi hi + hi lo + lo hi (FP32 accumulation; lo lo ~2^-22 relative dropped).
__device__ __forceinline__ v8f32 w15_wmma3(v8f32 c, v8f16 ah, v8f16 al, v8f16 bh, v8f16 bl) {
    c = wmma_f16(ah, bh, c);
    c = wmma_f16(ah, bl, c);
    return wmma_f16(al, bh, c);
}

__global__ __launch_bounds__(256) void k_gdn_chunk_prep_w15(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ beta, const float* __restrict__ g, const int32_t* __restrict__ cu_seqlens,
    uint32_t num_seqs, uint32_t nv, float* __restrict__ Wbase, float* __restrict__ Ubase, float* __restrict__ Pbase,
    uint32_t tok_begin, uint32_t tok_end, uint32_t gx_real) {
    __shared__ __attribute__((aligned(16))) PrepLdsW15 sh;
    if (blockIdx.x >= gx_real) return;
    uint32_t tc = 0u, n = 0u, ws_base = 0u;
    if (tok_end == kNoSubChunk) {
        if (!locate_chunk(cu_seqlens, num_seqs, blockIdx.x, tc, n)) return;
    } else if (!locate_chunk_sub(cu_seqlens, blockIdx.x, tok_begin, tok_end, tc, n, ws_base)) {
        return;
    }
    float* __restrict__ Wout = Wbase - uint64_t(ws_base) * nv * kD;
    float* __restrict__ Uout = Ubase - uint64_t(ws_base) * nv * kD;
    float* __restrict__ Pout = Pbase - uint64_t(ws_base) * nv * kC;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t w    = tid >> 5;
    const uint32_t h    = blockIdx.y;
    const uint32_t r16  = lane & 15u;
    const uint32_t hh   = lane >> 4;

    // ---- prefetch: BOTH 64-dim halves of K / Q (rows (tid >> 4) + 16 u, rows >= n zero), wave-0 gate scan, beta ----
    float4 k0[4], q0[4], k1[4], q1[4];
#pragma unroll
    for (uint32_t u = 0u; u < 4u; ++u) {
        k0[u] = load_kq_w10(k, tid, u, 0u, tc, n, nv, h);
        q0[u] = load_kq_w10(q, tid, u, 0u, tc, n, nv, h);
    }
#pragma unroll
    for (uint32_t u = 0u; u < 4u; ++u) {
        k1[u] = load_kq_w10(k, tid, u, 1u, tc, n, nv, h);
        q1[u] = load_kq_w10(q, tid, u, 1u, tc, n, nv, h);
    }
    float gs0 = 0.0f, gs1 = 0.0f;
    if (w == 0u) {
        const float x0 = lane < n ? g[ri(tc, lane, nv, h)] : 0.0f;
        const float x1 = lane + 32u < n ? g[ri(tc, lane + 32u, nv, h)] : 0.0f;
        prep_gscan_w10(x0, x1, lane, n, gs0, gs1);
    }
    float bs_reg = 0.0f;
    if (tid >= 32u && tid < 32u + kC) {
        const uint32_t i = tid - 32u;
        bs_reg           = i < n ? beta[ri(tc, i, nv, h)] : 0.0f;
    }

    // ---- per-row pow2 scales over all 128 dims: the 16 lanes (tid & 15) of a row group hold its 32 float4 ----
    float ik[4], iq[4], skr[4], sqr[4];
    bool  kok[4], knf[4], qok[4], qnf[4];
#pragma unroll
    for (uint32_t u = 0u; u < 4u; ++u) {
        float ak = fmaxf(w15_amax4(k0[u]), w15_amax4(k1[u]));
        float aq = fmaxf(w15_amax4(q0[u]), w15_amax4(q1[u]));
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            ak = fmaxf(ak, __shfl_xor(ak, off, 32));
            aq = fmaxf(aq, __shfl_xor(aq, off, 32));
        }
        w15_row_scale(ak, ik[u], skr[u], kok[u], knf[u]);
        w15_row_scale(aq, iq[u], sqr[u], qok[u], qnf[u]);
    }

    // ---- Step 1: L_raw / P_raw on FP16 (hi, lo) WMMA, scaled accumulators ----
    const uint32_t ti   = w < 2u ? 3u : (w < 5u ? 2u : (w < 7u ? 1u : 0u));
    const uint32_t tj0  = w < 2u ? 2u * w : (w < 5u ? w - 2u : (w < 7u ? w - 5u : 0u));
    const bool     two  = w < 2u;              // wave-uniform: column tiles tj0, tj0 + 1
    const bool     act  = ti * 16u < n;        // wave-uniform: the row tile has real rows
    const uint32_t ra   = ti * 16u + r16;      // A row (K for L, Q for P)
    const uint32_t rb0  = tj0 * 16u + r16;     // B row (K) of column tile tj0
    const uint32_t rb1  = rb0 + 16u;           // B row of column tile tj0 + 1 (two only)
    v8f32 aL0 = zero8(), aP0 = zero8(), aL1 = zero8(), aP1 = zero8();
#pragma unroll
    for (uint32_t dh = 0u; dh < 2u; ++dh) {
#pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            w15_stage(sh, tid, u, dh == 0u ? k0[u] : k1[u], dh == 0u ? q0[u] : q1[u], ik[u], kok[u], knf[u], iq[u],
                      qok[u], qnf[u]);
        }
        q4_lds_barrier();  // half dh staged
        if (act) {
#pragma unroll 2  // bounds the hoisted fragment registers to 2 k-steps (<= 64 VGPRs next to 32 acc + 32 half-1 regs)
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const v8f16 akh = w15_frag(sh.h.kh, ra, ks, hh);
                const v8f16 akl = w15_frag(sh.h.kl, ra, ks, hh);
                const v8f16 aqh = w15_frag(sh.h.qh, ra, ks, hh);
                const v8f16 aql = w15_frag(sh.h.ql, ra, ks, hh);
                const v8f16 b0h = w15_frag(sh.h.kh, rb0, ks, hh);
                const v8f16 b0l = w15_frag(sh.h.kl, rb0, ks, hh);
                aL0             = w15_wmma3(aL0, akh, akl, b0h, b0l);
                aP0             = w15_wmma3(aP0, aqh, aql, b0h, b0l);
                if (two) {
                    const v8f16 b1h = w15_frag(sh.h.kh, rb1, ks, hh);
                    const v8f16 b1l = w15_frag(sh.h.kl, rb1, ks, hh);
                    aL1             = w15_wmma3(aL1, akh, akl, b1h, b1l);
                    aP1             = w15_wmma3(aP1, aqh, aql, b1h, b1l);
                }
            }
        }
        q4_lds_barrier();  // every wave is done reading half dh (dh = 1: sh.h is dead)
    }

    // sh.h is dead: Gs / Bs / zeroed Am + this thread's row scales (lane (tid & 15) == 0 of each row group).
    prep_gb_init_w10(sh.w10, tid, w, lane, gs0, gs1, bs_reg);
    if ((tid & 15u) == 0u) {
#pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            sh.sc.sk[(tid >> 4) + 16u * u] = skr[u];
            sh.sc.sq[(tid >> 4) + 16u * u] = sqr[u];
        }
    }
    q4_lds_barrier();

    // Cs, the lower-triangular L (into Am), the scaled P rows (to Pout) and the unit diagonal: prep_step1_f16_hl's store
    // pattern with w10's formulas: Am[i][j] = -(Bs[i] L_raw) e^{G_i - G_j} (j < i), P[i][j] = P_raw e^{G_i - G_j} (j <= i).
    {
        const float* Gs = sh.w10.s234.Gs;
        const float* Bs = sh.w10.s234.Bs;
        float*       Am = sh.w10.s234.Am;
        if (tid < kC) sh.w10.s234.Cs[tid] = tid < n ? Bs[tid] * expf(Gs[tid]) : 0.0f;
        auto store_tile = [&](const v8f32& accL, const v8f32& accP, uint32_t tj) {
            const uint32_t j   = tj * 16u + r16;
            const float    sbj = sh.sc.sk[j];
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t i = ti * 16u + hh * 8u + e;
                if (i < n) {
                    const float ex   = expf((j <= i) ? Gs[i] - Gs[j] : 0.0f);  // argument kept finite
                    const float lraw = (accL[e] * sh.sc.sk[i]) * sbj;          // exact pow2 rescale
                    const float praw = (accP[e] * sh.sc.sq[i]) * sbj;
                    if (j < i) Am[i * kAS + j] = -(Bs[i] * lraw) * ex;
                    Pout[ri(tc, i, nv, h) * kC + j] = (j <= i) ? praw * ex : 0.0f;
                }
            }
        };
        if (act) {  // wave-uniform
            store_tile(aL0, aP0, tj0);
            if (two) store_tile(aL1, aP1, tj0 + 1u);
        }
        // Tiles strictly above the diagonal: zeros (float4 column cb covers cols 4 cb .. 4 cb + 3).
        for (uint32_t idx = tid; idx < kC * 16u; idx += 256u) {
            const uint32_t i  = idx >> 4;
            const uint32_t cb = idx & 15u;
            if (i < n && cb * 4u >= ((i >> 4) + 1u) * 16u) {
                *reinterpret_cast<float4*>(Pout + ri(tc, i, nv, h) * kC + cb * 4u) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        if (tid < n) Am[tid * kAS + tid] = 1.0f;
    }

    // Wave w's coalesced 16 columns of K (flies during Step 2).
    const Col8W10 k_w = load_col8_w10(k, tc, n, nv, h, w, lane);
    q4_lds_barrier();  // L complete in Am, diag 1.0, Cs visible

    // ---- Step 2: A = (I - L)^-1 (w10) ----
    prep_inv_w10(sh.w10, n, tid, w, lane);

    // ---- Steps 3 & 4: wave-private tile_w staging, no workgroup barriers (w10) ----
    const float* Am = sh.w10.s234.Am;
    apply_A_w10(Am, sh.w10.s234.Cs, sh.w10.s234.u.tile_w[w], k_w, Wout, tc, n, nv, h, w, lane);
    const Col8W10 v_w = load_col8_w10(v, tc, n, nv, h, w, lane);  // after k_w's last use: live ranges do not overlap
    apply_A_w10(Am, sh.w10.s234.Bs, sh.w10.s234.u.tile_w[w], v_w, Uout, tc, n, nv, h, w, lane);
}

// ---- [P16-W16] MAGNETO_Q4_GDN_W16 prep stage (modes 1 / 2): k_gdn_chunk_prep_w16 ---------------------------------------------
// k_gdn_chunk_prep_w10 with ONLY the output-only P_raw = Q K^T (the [64 x 128] @ [128 x 64] product that never feeds A / W / U / S)
// moved from exact-FP32 SIMT onto single-pass pow2-scaled FP16 WMMA (v_wmma_f32_16x16x16_f16, FP32 accumulation; one pow2 scale
// per (row, tensor) over all 128 dims, applied exactly in the epilogue as (acc * sq[i]) * sk[j]). W15 lesson: an FP16 L_raw
// = K K^T is amplified by A = (I - L)^-1, so L_raw stays EXACT FP32 SIMT here (w10's 4x4 / 2x4 register micro-tiles, the same
// fma4 chains, the same wave-0 diagonal-neighbour d_a), hence A, W and U (and every S) are bit-identical to k_gdn_chunk_prep_w10;
// only P (and with it o) changes, by the FP16 operand rounding (~2^-11 relative per operand, FP32 accumulate).
//   * LDS (static, 32 KiB, aliasing the W10 Step-2..4 tables like PrepLdsW10 / PrepLdsW15): per 64-dim half the F32 K tile (16 KiB,
//     the SIMT operand, w10's swizzle) + FP16 K and Q tiles (8 + 8 KiB, w15's 16 B chunk swizzle). The row scales are written
//     AFTER the last Step-1 barrier into the alias region past the Step-2..4 tables (never touched by them), as in W15.
//   * both halves of K / Q are loaded up front (the row scale needs the whole row); half 1's registers stay live across half 0's
//     SIMT loop (w15 / w10 pattern); same 4 Step-1 barriers as w10's two dh passes.
//   * P tiles: the W15 lower-triangular mapping (waves 0, 1 take row tile 3 x column tile pairs, waves 2..7 one tile each).
//   * Zero / non-finite safety: a row with |max| < 2^-112 (zero rows, rows >= n, padding) gets scale 0 and hi = 0 (P = 0 exactly,
//     no 0 * inf); a non-finite row keeps scale 1 and propagates through its FP16 bits (w15_row_scale).
// Written P: P[i][j] = (j <= i) ? P_raw e^{G_i - G_j} : 0 for every i < n, j in 0..63 (the w10 workspace contract: the scan loads
// whole 16 x 16 diagonal tiles); the strictly-upper 16 x 16 tiles are zero-filled by the same lane groups as W15.
union alignas(16) PrepLdsW16 {
    PrepLdsW10 w10;  // Steps 2..4 (s234: Am / Gs / Bs / Cs / Ls / Ts / tile_w), handed to the W10 helpers as-is
    struct H {
        float    kf[kC * 64u];  // F32 K half [row][64], 16 B chunk d4 at d4 ^ ((row >> 2) & 7) (= PrepLdsW10::S1::Kh)
        uint16_t kh[kC * 64u];  // FP16 pow2-scaled K half, 16 B chunk c at c ^ (row & 7)
        uint16_t qh[kC * 64u];  // FP16 pow2-scaled Q half
    } h;  // Step 1 (32,768 B)
    struct Sc {
        float pad[(sizeof(PrepLdsW10::S234) + 15u) / 16u * 4u];  // everything Steps 2..4 touch
        float sk[kC];  // K row scales (pow2) of the chunk rows
        float sq[kC];  // Q row scales
    } sc;
};
static_assert(sizeof(PrepLdsW16) <= 32768u, "PrepLdsW16 must fit 32 KiB");
static_assert(sizeof(PrepLdsW16::H) == 32768u, "PrepLdsW16 Step-1 tiles = 16 + 8 + 8 KiB");

struct FragW16 {
    float4 ak0, ak1, bk0, bk1, bk2, bk3;  // w10's FragW10 without the Q rows (L only)
};

// 4 F32 -> 4 FP16 (x * inv, one rounding) packed 2 per u32; `keep` false (zero row) -> 0.
__device__ __forceinline__ uint2 w16_pack4(const float4& x, float inv, bool keep) {
    const uint32_t b0 = keep ? uint32_t(f16_bits(x.x * inv)) : 0u;
    const uint32_t b1 = keep ? uint32_t(f16_bits(x.y * inv)) : 0u;
    const uint32_t b2 = keep ? uint32_t(f16_bits(x.z * inv)) : 0u;
    const uint32_t b3 = keep ? uint32_t(f16_bits(x.w * inv)) : 0u;
    return make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
}

// Stage prefetch slot u (rows (tid >> 4) + 16 u, dims 4 (tid & 15) .. + 3 of the current half): F32 K (SIMT L), FP16 K and Q (WMMA P).
__device__ __forceinline__ void w16_stage(PrepLdsW16& sh, uint32_t tid, uint32_t u, const float4& kv, const float4& qv,
                                          float ik, bool kkeep, float iq, bool qkeep) {
    const uint32_t i    = (tid >> 4) + 16u * u;
    const uint32_t d4   = tid & 15u;
    const uint32_t c    = d4 >> 1;
    const uint32_t eoff = i * 64u + ((c ^ (i & 7u)) * 8u) + (d4 & 1u) * 4u;  // halves
    *reinterpret_cast<float4*>(sh.h.kf + i * 64u + (d4 ^ ((i >> 2) & 7u)) * 4u) = kv;
    *reinterpret_cast<uint2*>(&sh.h.kh[eoff]) = w16_pack4(kv, ik, kkeep);
    *reinterpret_cast<uint2*>(&sh.h.qh[eoff]) = w16_pack4(qv, iq, qkeep);
}

__global__ __launch_bounds__(256) void k_gdn_chunk_prep_w16(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ beta, const float* __restrict__ g, const int32_t* __restrict__ cu_seqlens,
    uint32_t num_seqs, uint32_t nv, float* __restrict__ Wbase, float* __restrict__ Ubase, float* __restrict__ Pbase,
    uint32_t tok_begin, uint32_t tok_end, uint32_t gx_real) {
    __shared__ __attribute__((aligned(16))) PrepLdsW16 sh;
    if (blockIdx.x >= gx_real) return;
    uint32_t tc = 0u, n = 0u, ws_base = 0u;
    if (tok_end == kNoSubChunk) {
        if (!locate_chunk(cu_seqlens, num_seqs, blockIdx.x, tc, n)) return;
    } else if (!locate_chunk_sub(cu_seqlens, blockIdx.x, tok_begin, tok_end, tc, n, ws_base)) {
        return;
    }
    float* __restrict__ Wout = Wbase - uint64_t(ws_base) * nv * kD;
    float* __restrict__ Uout = Ubase - uint64_t(ws_base) * nv * kD;
    float* __restrict__ Pout = Pbase - uint64_t(ws_base) * nv * kC;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t w    = tid >> 5;
    const uint32_t h    = blockIdx.y;
    const uint32_t r16  = lane & 15u;
    const uint32_t hh   = lane >> 4;

    // ---- prefetch: BOTH 64-dim halves of K / Q (rows (tid >> 4) + 16 u, rows >= n zero), wave-0 gate scan, beta ----
    float4 k0[4], q0[4], k1[4], q1[4];
#pragma unroll
    for (uint32_t u = 0u; u < 4u; ++u) {
        k0[u] = load_kq_w10(k, tid, u, 0u, tc, n, nv, h);
        q0[u] = load_kq_w10(q, tid, u, 0u, tc, n, nv, h);
    }
#pragma unroll
    for (uint32_t u = 0u; u < 4u; ++u) {
        k1[u] = load_kq_w10(k, tid, u, 1u, tc, n, nv, h);
        q1[u] = load_kq_w10(q, tid, u, 1u, tc, n, nv, h);
    }
    float gs0 = 0.0f, gs1 = 0.0f;
    if (w == 0u) {
        const float x0 = lane < n ? g[ri(tc, lane, nv, h)] : 0.0f;
        const float x1 = lane + 32u < n ? g[ri(tc, lane + 32u, nv, h)] : 0.0f;
        prep_gscan_w10(x0, x1, lane, n, gs0, gs1);
    }
    float bs_reg = 0.0f;
    if (tid >= 32u && tid < 32u + kC) {
        const uint32_t i = tid - 32u;
        bs_reg           = i < n ? beta[ri(tc, i, nv, h)] : 0.0f;
    }

    // ---- per-row pow2 scales over all 128 dims: the 16 lanes (tid & 15) of a row group hold its 32 float4 ----
    float ik[4], iq[4], skr[4], sqr[4];
    bool  kok[4], knf[4], qok[4], qnf[4];
#pragma unroll
    for (uint32_t u = 0u; u < 4u; ++u) {
        float ak = fmaxf(w15_amax4(k0[u]), w15_amax4(k1[u]));
        float aq = fmaxf(w15_amax4(q0[u]), w15_amax4(q1[u]));
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            ak = fmaxf(ak, __shfl_xor(ak, off, 32));
            aq = fmaxf(aq, __shfl_xor(aq, off, 32));
        }
        w15_row_scale(ak, ik[u], skr[u], kok[u], knf[u]);
        w15_row_scale(aq, iq[u], sqr[u], qok[u], qnf[u]);
    }

    // ---- Step 1: exact FP32 L_raw (w10's SIMT tiles) + FP16 WMMA P_raw ----
    uint32_t by = static_cast<uint32_t>(sqrtf(static_cast<float>(tid) + 0.5f));
    if (by * by > tid) --by;
    if ((by + 1u) * (by + 1u) <= tid) ++by;
    const uint32_t rem = tid - by * by;
    const uint32_t bx  = rem >> 1;
    const uint32_t sub = (bx == by) ? 1u : (rem & 1u);
    const uint32_t i0  = by * 4u + sub * 2u;
    const uint32_t j0  = bx * 4u;

    float aL00 = 0.0f, aL01 = 0.0f, aL02 = 0.0f, aL03 = 0.0f, aL10 = 0.0f, aL11 = 0.0f, aL12 = 0.0f, aL13 = 0.0f;
    float d_a = 0.0f;

    const uint32_t ti  = w < 2u ? 3u : (w < 5u ? 2u : (w < 7u ? 1u : 0u));
    const uint32_t tj0 = w < 2u ? 2u * w : (w < 5u ? w - 2u : (w < 7u ? w - 5u : 0u));
    const bool     two = w < 2u;          // wave-uniform: column tiles tj0, tj0 + 1
    const bool     act = ti * 16u < n;    // wave-uniform: the row tile has real rows
    const uint32_t ra  = ti * 16u + r16;  // A row (Q)
    const uint32_t rb0 = tj0 * 16u + r16;  // B row (K) of column tile tj0
    const uint32_t rb1 = rb0 + 16u;        // B row of column tile tj0 + 1 (two only)
    v8f32 aP0 = zero8(), aP1 = zero8();

#pragma unroll
    for (uint32_t dh = 0u; dh < 2u; ++dh) {
#pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            w16_stage(sh, tid, u, dh == 0u ? k0[u] : k1[u], dh == 0u ? q0[u] : q1[u], ik[u], kok[u] || knf[u], iq[u],
                      qok[u] || qnf[u]);
        }
        q4_lds_barrier();  // half dh staged

        if (i0 < n) {  // exact FP32 L_raw micro-tile (w10, minus the P rows)
            const uint32_t sw_i0 = (i0 >> 2) & 7u;
            const uint32_t sw_j0 = (j0 >> 2) & 7u;
            auto           load_frag = [&](uint32_t d4) -> FragW16 {
                const uint32_t dk = d4 ^ sw_i0;
                const uint32_t db = d4 ^ sw_j0;
                FragW16        f;
                f.ak0 = *reinterpret_cast<const float4*>(sh.h.kf + (i0 + 0u) * 64u + dk * 4u);
                f.ak1 = *reinterpret_cast<const float4*>(sh.h.kf + (i0 + 1u) * 64u + dk * 4u);
                f.bk0 = *reinterpret_cast<const float4*>(sh.h.kf + (j0 + 0u) * 64u + db * 4u);
                f.bk1 = *reinterpret_cast<const float4*>(sh.h.kf + (j0 + 1u) * 64u + db * 4u);
                f.bk2 = *reinterpret_cast<const float4*>(sh.h.kf + (j0 + 2u) * 64u + db * 4u);
                f.bk3 = *reinterpret_cast<const float4*>(sh.h.kf + (j0 + 3u) * 64u + db * 4u);
                return f;
            };
            FragW16 cur = load_frag(0u);
#pragma unroll
            for (uint32_t d4 = 0u; d4 < 16u; ++d4) {
                FragW16 nxt = cur;
                if (d4 + 1u < 16u) nxt = load_frag(d4 + 1u);
                aL00 = fma4(aL00, cur.ak0, cur.bk0);
                aL01 = fma4(aL01, cur.ak0, cur.bk1);
                aL02 = fma4(aL02, cur.ak0, cur.bk2);
                aL03 = fma4(aL03, cur.ak0, cur.bk3);
                aL10 = fma4(aL10, cur.ak1, cur.bk0);
                aL11 = fma4(aL11, cur.ak1, cur.bk1);
                aL12 = fma4(aL12, cur.ak1, cur.bk2);
                aL13 = fma4(aL13, cur.ak1, cur.bk3);
                cur = nxt;
            }
        }
        if (w == 0u) {  // d_a = L_raw[r_base + 1][r_base] (lanes < 16 use it; w10's xa = k1, ya = k0 chain, same order)
            const uint32_t k_blk  = lane & 15u;
            const uint32_t r_base = k_blk * 4u;
            if (r_base < n) {
                const uint32_t sw = k_blk & 7u;
#pragma unroll
                for (uint32_t d4 = 0u; d4 < 16u; ++d4) {
                    const uint32_t dd = d4 ^ sw;
                    const float4   k0f = *reinterpret_cast<const float4*>(sh.h.kf + (r_base + 0u) * 64u + dd * 4u);
                    const float4   k1f = *reinterpret_cast<const float4*>(sh.h.kf + (r_base + 1u) * 64u + dd * 4u);
                    d_a                = fma4(d_a, k1f, k0f);
                }
            }
        }
        if (act) {  // wave-uniform: P_raw tiles on FP16 WMMA (single pass per k-step)
#pragma unroll 2
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const v8f16 aq  = w15_frag(sh.h.qh, ra, ks, hh);
                const v8f16 b0k = w15_frag(sh.h.kh, rb0, ks, hh);
                aP0             = wmma_f16(aq, b0k, aP0);
                if (two) {
                    const v8f16 b1k = w15_frag(sh.h.kh, rb1, ks, hh);
                    aP1             = wmma_f16(aq, b1k, aP1);
                }
            }
        }
        q4_lds_barrier();  // every wave is done reading half dh (dh = 1: sh.h is dead)
    }

    // sh.h is dead: Gs / Bs / zeroed Am + this thread's row scales (lane (tid & 15) == 0 of each row group).
    prep_gb_init_w10(sh.w10, tid, w, lane, gs0, gs1, bs_reg);
    if ((tid & 15u) == 0u) {
#pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            sh.sc.sk[(tid >> 4) + 16u * u] = skr[u];
            sh.sc.sq[(tid >> 4) + 16u * u] = sqr[u];
        }
    }
    q4_lds_barrier();

    // Cs, the lower-triangular L (into Am; exact FP32, w10's formulas), the scaled P rows (to Pout) and the unit diagonal.
    {
        const float* Gs = sh.w10.s234.Gs;
        const float* Bs = sh.w10.s234.Bs;
        float*       Am = sh.w10.s234.Am;
        if (tid < kC) sh.w10.s234.Cs[tid] = tid < n ? Bs[tid] * expf(Gs[tid]) : 0.0f;
        auto l_elem = [&](uint32_t i, uint32_t j, float accl) {
            if (j < i) {
                const float ex  = expf(Gs[i] - Gs[j]);
                float       ea  = (-accl) * ex;
                asm volatile("" : "+v"(ea));  // match k_gdn_chunk_prep_w10's (-accl * ex) * Bs[i] order under -ffast-math
                Am[i * kAS + j] = ea * Bs[i];
            }
        };
        if (i0 < n) {
            l_elem(i0, j0 + 0u, aL00);
            l_elem(i0, j0 + 1u, aL01);
            l_elem(i0, j0 + 2u, aL02);
            l_elem(i0, j0 + 3u, aL03);
            if (i0 + 1u < n) {
                l_elem(i0 + 1u, j0 + 0u, aL10);
                l_elem(i0 + 1u, j0 + 1u, aL11);
                l_elem(i0 + 1u, j0 + 2u, aL12);
                l_elem(i0 + 1u, j0 + 3u, aL13);
            }
        }
        if (w == 0u && lane < 16u) {
            const uint32_t r_base = lane * 4u;
            const uint32_t i      = r_base + 1u;
            if (i < n) {
                const float ex          = expf(Gs[i] - Gs[r_base]);
                Am[i * kAS + r_base]    = -(Bs[i] * d_a) * ex;
            }
        }
        auto store_tile = [&](const v8f32& accP, uint32_t tj) {
            const uint32_t j   = tj * 16u + r16;
            const float    sbj = sh.sc.sk[j];
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t i = ti * 16u + hh * 8u + e;
                if (i < n) {
                    const float ex   = expf((j <= i) ? Gs[i] - Gs[j] : 0.0f);  // argument kept finite
                    const float praw = (accP[e] * sh.sc.sq[i]) * sbj;          // exact pow2 rescale
                    Pout[ri(tc, i, nv, h) * kC + j] = (j <= i) ? praw * ex : 0.0f;
                }
            }
        };
        if (act) {  // wave-uniform
            store_tile(aP0, tj0);
            if (two) store_tile(aP1, tj0 + 1u);
        }
        // Tiles strictly above the diagonal: zeros (float4 column cb covers cols 4 cb .. 4 cb + 3).
        for (uint32_t idx = tid; idx < kC * 16u; idx += 256u) {
            const uint32_t i  = idx >> 4;
            const uint32_t cb = idx & 15u;
            if (i < n && cb * 4u >= ((i >> 4) + 1u) * 16u) {
                *reinterpret_cast<float4*>(Pout + ri(tc, i, nv, h) * kC + cb * 4u) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        if (tid < n) Am[tid * kAS + tid] = 1.0f;
    }

    // Wave w's coalesced 16 columns of K (flies during Step 2).
    const Col8W10 k_w = load_col8_w10(k, tc, n, nv, h, w, lane);
    q4_lds_barrier();  // L complete in Am, diag 1.0, Cs visible

    // ---- Step 2: A = (I - L)^-1 (w10) ----
    prep_inv_w10(sh.w10, n, tid, w, lane);

    // ---- Steps 3 & 4: wave-private tile_w staging, no workgroup barriers (w10) ----
    const float* Am = sh.w10.s234.Am;
    apply_A_w10(Am, sh.w10.s234.Cs, sh.w10.s234.u.tile_w[w], k_w, Wout, tc, n, nv, h, w, lane);
    const Col8W10 v_w = load_col8_w10(v, tc, n, nv, h, w, lane);  // after k_w's last use: live ranges do not overlap
    apply_A_w10(Am, sh.w10.s234.Bs, sh.w10.s234.u.tile_w[w], v_w, Uout, tc, n, nv, h, w, lane);
}

// ==== [P20-W3] MAGNETO_Q4_GDN_PREP_WMMA_P20: k_gdn_chunk_prep_p20<kWmmaL> (replaces k_gdn_chunk_prep_w10<true>) ============
// Step 1 of k_gdn_chunk_prep_w10 computes L_raw = K K^T AND P_raw = Q K^T as exact-FP32 SIMT 2 x 4 micro-tiles (2048 FMAs and
// 256 ds_load_b128 per thread). History that fixes the design:
//   * prep_w15 moved BOTH L_raw and P_raw onto 3-term (hi, lo) FP16 WMMA: unit tolerances (W / U / P rel_l2 < 5e-5) passed, but
//     v3 KL21 drifted 0.019566 -> 0.026987 (STATE, P16 Wave 15): L feeds A = (I - L)^-1 (forward substitution amplifies any L
//     perturbation) and through W / U every S of the recurrence. Its split also had no lo pre-scale (lo = f16(rem) goes FP16-
//     subnormal for small elements) and folded hi.lo + lo.hi into the same accumulator as hi.hi.
//   * prep_w16 kept L exact but put P on SINGLE-pass FP16 (~2^-11 operand error): failed qwen4-check / v3 KL21 (P reaches o).
// Mode 1 (DEFAULT): L_raw stays W10's exact FP32 SIMT (W16's L-only micro-tiles: the same fma4 chains, the same wave-0 d_a
// term, the same fast-math-pinned L element formula), so A, W, U and every S are bit-identical to k_gdn_chunk_prep_w10; ONLY
// P_raw (output-only: it reaches o once, never S) moves to an exact 3-term (hi, lo) FP16 WMMA (v_wmma_f32_16x16x16_f16, FP32
// accumulation): per Step-1 SIMT thread the FMAs and LDS loads halve (L only: 1024 FMAs, 192 ds_load_b128).
// Mode 2 (opt-in, MAGNETO_Q4_GDN_PREP_WMMA_P20=2): L_raw on the same 3-term WMMA too (no SIMT Step 1 at all; W15's risk class --
// gate with qwen4-check + KL21 before ever defaulting it).
// The (hi, lo) split (p20_split8): per (row, 64-dim half) pow2 scale inv = 2^(141 - e) (w15_row_scale: |max| -> [2^14, 2^15),
// exact, never overflows FP16), hi = f16(x inv), lo' = f16((x inv - hi) * 2^11) (pre-scaled: always FP16-normal for any element
// >= 2^-17 of the row max; |lo'| <= 2^14), products hi.hi -> accH, hi.lo' + lo'.hi -> accX (separate accumulators: the small
// cross terms are not rounded against the large hi.hi sum), result = (accH + accX * 2^-11) * s_row * s_col (exact pow2 scales),
// halves summed in FP32. Error per product ~2^-22 relative (lo.lo dropped, lo' rounding), i.e. FP32-SIMT class for a 64-term dot.
// Operands: K half staged in F32 (W10's swizzled Kh tile) + one |max| per K row (16-lane shuffle at staging); B fragments (and
// mode 2's K A fragments) are split on the fly from it; Q A fragments come straight from global memory into registers (no Q LDS
// tile), one half at a time, the half-1 loads issued right after half 0's WMMAs (they fly across the SIMT L loop). Tile map =
// W15 / W16 (waves 0, 1: row tile 3 x column tiles {0, 1} / {2, 3}; waves 2..7: (2,0) (2,1) (2,2) (1,0) (1,1) (0,0)).
// [P17-W17] items kept: diag-only Am zeroing on full chunks (every strictly-lower element is rewritten in both modes) and the V
// column tile requested between the last W k-step and the W stores. Steps 2..4 = W10's helpers unchanged.
// Static LDS: union of PrepLdsW10 (Steps 2..4, <= 32 KiB) and the Step-1 tiles (16,384 B F32 K half + 256 B row |max|).
// VGPR: Step-1 segments are separated by a compiler fence (WMMA P segment: Q 32 + accumulators 32 (+32 mode 2) + results 16
// (+16) + split transients; SIMT L segment: W16's L-only set) -- no dynamic register-array indexing (every index is a
// compile-time constant after full unrolling); confirm PRIV = VSP = SSP = 0 in the ISA dump.
union alignas(16) PrepLdsP20 {
    PrepLdsW10 w10;  // Steps 2..4 (s234: Am / Gs / Bs / Cs / Ls / Ts / tile_w), handed to the W10 helpers as-is
    struct H {
        float kf[kC * 64u];  // F32 K half [row][64], float4 d4 at d4 ^ ((row >> 2) & 7) (= PrepLdsW10::S1::Kh)
        float kam[kC];       // |max| of each K row over the current 64-dim half (pow2 split scale source)
    } h;  // Step 1 only (dead after the last Step-1 barrier; aliases s234)
};
static_assert(sizeof(PrepLdsP20) <= 32768u, "PrepLdsP20 must fit 32 KiB");
static_assert(sizeof(PrepLdsP20::H) == kC * 64u * 4u + kC * 4u, "PrepLdsP20 Step-1 tiles = 16 KiB K half + 256 B");

struct KPfP20 {
    float4 k0, k1, k2, k3;  // one 64-dim half of K, rows (tid >> 4) + 16 u (W10's issue() without the Q rows)
};

// Stage prefetch slot u of the K half (W10's swizzled F32 layout) and its row |max| (the 16 lanes (tid & 15) of a row).
// Must be called by all 32 lanes of the wave (shuffles).
__device__ __forceinline__ void p20_stage_k(PrepLdsP20& sh, uint32_t tid, uint32_t u, const float4& kv) {
    const uint32_t idx = tid + u * 256u;
    const uint32_t i   = idx >> 4;
    const uint32_t d4  = idx & 15u;
    *reinterpret_cast<float4*>(sh.h.kf + i * 64u + (d4 ^ ((i >> 2) & 7u)) * 4u) = kv;
    float am = w15_amax4(kv);
    am       = fmaxf(am, __shfl_xor(am, 1, 32));
    am       = fmaxf(am, __shfl_xor(am, 2, 32));
    am       = fmaxf(am, __shfl_xor(am, 4, 32));
    am       = fmaxf(am, __shfl_xor(am, 8, 32));
    if (d4 == 0u) sh.h.kam[i] = am;
}

// WMMA fragment (A or B layout: row `row`, k-step ks of the half, lane half hh) of the swizzled F32 K half: 8 F32.
__device__ __forceinline__ v8f32 p20_kf_frag(const float* kf, uint32_t row, uint32_t ks, uint32_t hh) {
    const uint32_t sw  = (row >> 2) & 7u;
    const uint32_t d4a = ks * 4u + hh * 2u;
    const float*   p   = kf + row * 64u;
    const float4   a   = *reinterpret_cast<const float4*>(p + ((d4a ^ sw) * 4u));
    const float4   b   = *reinterpret_cast<const float4*>(p + (((d4a + 1u) ^ sw) * 4u));
    v8f32          x;
    x[0] = a.x;
    x[1] = a.y;
    x[2] = a.z;
    x[3] = a.w;
    x[4] = b.x;
    x[5] = b.y;
    x[6] = b.z;
    x[7] = b.w;
    return x;
}

// 8 F32 -> FP16 hi = f16(x inv) and pre-scaled lo' = f16((x inv - hi) 2^11) (zero row: 0 / 0; non-finite row: hi = f16(x), lo 0).
__device__ __forceinline__ void p20_split8(const v8f32& x, float inv, bool ok, bool nonf, v8f16& hi, v8f16& lo) {
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const float scaled = x[e] * inv;
        uint32_t    hbits  = uint32_t(f16_bits(scaled));
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+v"(hbits));  // prevent -ffast-math from folding scaled - float(f16(scaled)) to 0
#endif
        const float    rem   = scaled - h2f(hbits);  // exact (Sterbenz)
        const uint32_t lbits = uint32_t(f16_bits(rem * 2048.0f));
        hi[e]                = __builtin_bit_cast(_Float16, static_cast<uint16_t>((ok || nonf) ? hbits : 0u));
        lo[e]                = __builtin_bit_cast(_Float16, static_cast<uint16_t>(ok ? lbits : 0u));
    }
}

// acc_h += a_hi b_hi, acc_x += a_hi b_lo' + a_lo' b_hi (FP32 accumulation; lo' lo' ~2^-22 relative dropped).
__device__ __forceinline__ void p20_wmma3(v8f32& acc_h, v8f32& acc_x, const v8f16& ah, const v8f16& al, const v8f16& bh,
                                          const v8f16& bl) {
    acc_h = wmma_f16(ah, bh, acc_h);
    acc_x = wmma_f16(ah, bl, acc_x);
    acc_x = wmma_f16(al, bh, acc_x);
}

template <bool kWmmaL>
__global__ __launch_bounds__(256) void k_gdn_chunk_prep_p20(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ beta, const float* __restrict__ g, const int32_t* __restrict__ cu_seqlens,
    uint32_t num_seqs, uint32_t nv, float* __restrict__ Wbase, float* __restrict__ Ubase, float* __restrict__ Pbase,
    uint32_t tok_begin, uint32_t tok_end, uint32_t gx_real) {
    __shared__ __attribute__((aligned(16))) PrepLdsP20 sh;
    if (blockIdx.x >= gx_real) return;
    uint32_t tc = 0u, n = 0u, ws_base = 0u;
    if (tok_end == kNoSubChunk) {
        if (!locate_chunk(cu_seqlens, num_seqs, blockIdx.x, tc, n)) return;
    } else if (!locate_chunk_sub(cu_seqlens, blockIdx.x, tok_begin, tok_end, tc, n, ws_base)) {
        return;
    }
    float* __restrict__ Wout = Wbase - uint64_t(ws_base) * nv * kD;
    float* __restrict__ Uout = Ubase - uint64_t(ws_base) * nv * kD;
    float* __restrict__ Pout = Pbase - uint64_t(ws_base) * nv * kC;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t w    = tid >> 5;
    const uint32_t h    = blockIdx.y;
    const uint32_t r16  = lane & 15u;
    const uint32_t hh   = lane >> 4;

    // WMMA tile map (W15 / W16): row tile ti x column tiles tj0 (and tj0 + 1 on waves 0, 1).
    const uint32_t ti   = w < 2u ? 3u : (w < 5u ? 2u : (w < 7u ? 1u : 0u));
    const uint32_t tj0  = w < 2u ? 2u * w : (w < 5u ? w - 2u : (w < 7u ? w - 5u : 0u));
    const bool     two  = w < 2u;              // wave-uniform: column tiles tj0, tj0 + 1
    const bool     act  = ti * 16u < n;        // wave-uniform: the row tile has real rows
    const uint32_t ra   = ti * 16u + r16;      // A row (Q for P, K for mode 2's L)
    const uint32_t rb0  = tj0 * 16u + r16;     // B row (K) of column tile tj0
    const uint32_t rb1  = rb0 + 16u;           // B row of column tile tj0 + 1 (two only)
    const bool     q_ok = ra < n;
    const float*   qrow = q + rb(tc, q_ok ? ra : 0u, nv, h) + hh * 8u;  // clamped: rows >= n may lie past T

    // ---- prefetch: K half 0 (rows (tid >> 4) + 16 u), this wave's Q A fragments of half 0, wave-0 gate scan, beta ----
    auto issue_k = [&](uint32_t dh) -> KPfP20 {
        KPfP20 pf;
        pf.k0 = load_kq_w10(k, tid, 0u, dh, tc, n, nv, h);
        pf.k1 = load_kq_w10(k, tid, 1u, dh, tc, n, nv, h);
        pf.k2 = load_kq_w10(k, tid, 2u, dh, tc, n, nv, h);
        pf.k3 = load_kq_w10(k, tid, 3u, dh, tc, n, nv, h);
        return pf;
    };
    KPfP20 kpf = issue_k(0u);
    v8f32  qf[4];
#pragma unroll
    for (uint32_t ks = 0u; ks < 4u; ++ks) qf[ks] = zero8();
    if (act) {  // wave-uniform
#pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            qf[ks] = load8(qrow + ks * 16u);
            if (!q_ok) qf[ks] = zero8();  // select, never multiply-by-zero
        }
    }
    float gs0 = 0.0f, gs1 = 0.0f;
    if (w == 0u) {
        const float x0 = lane < n ? g[ri(tc, lane, nv, h)] : 0.0f;
        const float x1 = lane + 32u < n ? g[ri(tc, lane + 32u, nv, h)] : 0.0f;
        prep_gscan_w10(x0, x1, lane, n, gs0, gs1);
    }
    float bs_reg = 0.0f;
    if (tid >= 32u && tid < 32u + kC) {
        const uint32_t i = tid - 32u;
        bs_reg           = i < n ? beta[ri(tc, i, nv, h)] : 0.0f;
    }

    // ---- Step-1 SIMT L micro-tile map (mode 1; w10 / w16) ----
    uint32_t by = static_cast<uint32_t>(sqrtf(static_cast<float>(tid) + 0.5f));
    if (by * by > tid) --by;
    if ((by + 1u) * (by + 1u) <= tid) ++by;
    const uint32_t rem = tid - by * by;
    const uint32_t bx  = rem >> 1;
    const uint32_t sub = (bx == by) ? 1u : (rem & 1u);
    [[maybe_unused]] const uint32_t i0 = by * 4u + sub * 2u;
    [[maybe_unused]] const uint32_t j0 = bx * 4u;
    [[maybe_unused]] float aL00 = 0.0f, aL01 = 0.0f, aL02 = 0.0f, aL03 = 0.0f;
    [[maybe_unused]] float aL10 = 0.0f, aL11 = 0.0f, aL12 = 0.0f, aL13 = 0.0f;
    [[maybe_unused]] float d_a  = 0.0f;

    // Fully scaled F32 Step-1 results (summed over the two halves): P tiles tj0 / tj0 + 1 (+ L tiles in mode 2).
    v8f32 pres0 = zero8(), pres1 = zero8();
    [[maybe_unused]] v8f32 lres0 = zero8(), lres1 = zero8();

#pragma unroll
    for (uint32_t dh = 0u; dh < 2u; ++dh) {
        p20_stage_k(sh, tid, 0u, kpf.k0);
        p20_stage_k(sh, tid, 1u, kpf.k1);
        p20_stage_k(sh, tid, 2u, kpf.k2);
        p20_stage_k(sh, tid, 3u, kpf.k3);
        if (dh == 0u) kpf = issue_k(1u);  // half-1 K loads fly across half 0's Step-1 work
        q4_lds_barrier();                 // half dh staged (K tile + row |max|)

        if (act) {  // wave-uniform: 3-term (hi, lo) FP16 WMMA tiles of this half
            // A = Q row ra: per-(row, half) pow2 scale from this lane pair's 64 elements (lane ^ 16 holds the other 32).
            float qam = 0.0f;
#pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) qam = fmaxf(qam, fabsf(qf[ks][e]));
            }
            qam = fmaxf(qam, __shfl_xor(qam, 16, 32));
            float qinv, qsc, b0inv, b0sc, b1inv = 1.0f, b1sc = 0.0f;
            bool  qokr, qnf, b0ok, b0nf, b1ok = false, b1nf = false;
            w15_row_scale(qam, qinv, qsc, qokr, qnf);
            w15_row_scale(sh.h.kam[rb0], b0inv, b0sc, b0ok, b0nf);
            if (two) w15_row_scale(sh.h.kam[rb1], b1inv, b1sc, b1ok, b1nf);
            [[maybe_unused]] float kainv = 1.0f, kasc = 0.0f;
            [[maybe_unused]] bool  kaok = false, kanf = false;
            if constexpr (kWmmaL) w15_row_scale(sh.h.kam[ra], kainv, kasc, kaok, kanf);
            v8f32 pH0 = zero8(), pX0 = zero8(), pH1 = zero8(), pX1 = zero8();
            [[maybe_unused]] v8f32 lH0 = zero8(), lX0 = zero8(), lH1 = zero8(), lX1 = zero8();
#pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                v8f16 qh, ql, b0h, b0l;
                p20_split8(qf[ks], qinv, qokr, qnf, qh, ql);
                p20_split8(p20_kf_frag(sh.h.kf, rb0, ks, hh), b0inv, b0ok, b0nf, b0h, b0l);
                p20_wmma3(pH0, pX0, qh, ql, b0h, b0l);
                [[maybe_unused]] v8f16 kh, kl;
                if constexpr (kWmmaL) {
                    p20_split8(p20_kf_frag(sh.h.kf, ra, ks, hh), kainv, kaok, kanf, kh, kl);
                    p20_wmma3(lH0, lX0, kh, kl, b0h, b0l);
                }
                if (two) {  // wave-uniform
                    v8f16 b1h, b1l;
                    p20_split8(p20_kf_frag(sh.h.kf, rb1, ks, hh), b1inv, b1ok, b1nf, b1h, b1l);
                    p20_wmma3(pH1, pX1, qh, ql, b1h, b1l);
                    if constexpr (kWmmaL) p20_wmma3(lH1, lX1, kh, kl, b1h, b1l);
                }
                // The loop is fully unrolled (qf[ks] needs compile-time indices): keep the next k-step's LDS fragment loads
                // from being hoisted above this one's split / WMMAs (bounds the transient F32 + (hi, lo) fragments to 1 step).
                gdn_compiler_fence();
            }
            // Fold this half: acc row 8 hh + e of the tile <- A row scale of lane (hh * 8 + e); column scale is lane-local.
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const float sa = __shfl(qsc, static_cast<int>(hh * 8u + e), 32);
                pres0[e]       = fmaf(fmaf(pX0[e], 1.0f / 2048.0f, pH0[e]) * sa, b0sc, pres0[e]);
                if (two) pres1[e] = fmaf(fmaf(pX1[e], 1.0f / 2048.0f, pH1[e]) * sa, b1sc, pres1[e]);
                if constexpr (kWmmaL) {
                    const float sk = __shfl(kasc, static_cast<int>(hh * 8u + e), 32);
                    lres0[e]       = fmaf(fmaf(lX0[e], 1.0f / 2048.0f, lH0[e]) * sk, b0sc, lres0[e]);
                    if (two) lres1[e] = fmaf(fmaf(lX1[e], 1.0f / 2048.0f, lH1[e]) * sk, b1sc, lres1[e]);
                }
            }
            if (dh == 0u) {  // half-1 Q A fragments: issued after half 0's last use, fly across the SIMT L loop below
#pragma unroll
                for (uint32_t ks = 0u; ks < 4u; ++ks) {
                    qf[ks] = load8(qrow + 64u + ks * 16u);
                    if (!q_ok) qf[ks] = zero8();
                }
            }
        }
        gdn_compiler_fence();  // keep the WMMA segment's transients and the SIMT segment's fragments apart (VGPR peak)

        if constexpr (!kWmmaL) {
            if (i0 < n) {  // exact FP32 L_raw micro-tile (w16 / w10, minus the P rows)
                const uint32_t sw_i0 = (i0 >> 2) & 7u;
                const uint32_t sw_j0 = (j0 >> 2) & 7u;
                auto           load_frag = [&](uint32_t d4) -> FragW16 {
                    const uint32_t dk = d4 ^ sw_i0;
                    const uint32_t db = d4 ^ sw_j0;
                    FragW16        f;
                    f.ak0 = *reinterpret_cast<const float4*>(sh.h.kf + (i0 + 0u) * 64u + dk * 4u);
                    f.ak1 = *reinterpret_cast<const float4*>(sh.h.kf + (i0 + 1u) * 64u + dk * 4u);
                    f.bk0 = *reinterpret_cast<const float4*>(sh.h.kf + (j0 + 0u) * 64u + db * 4u);
                    f.bk1 = *reinterpret_cast<const float4*>(sh.h.kf + (j0 + 1u) * 64u + db * 4u);
                    f.bk2 = *reinterpret_cast<const float4*>(sh.h.kf + (j0 + 2u) * 64u + db * 4u);
                    f.bk3 = *reinterpret_cast<const float4*>(sh.h.kf + (j0 + 3u) * 64u + db * 4u);
                    return f;
                };
                FragW16 cur = load_frag(0u);
#pragma unroll
                for (uint32_t d4 = 0u; d4 < 16u; ++d4) {
                    FragW16 nxt = cur;
                    if (d4 + 1u < 16u) nxt = load_frag(d4 + 1u);
                    aL00 = fma4(aL00, cur.ak0, cur.bk0);
                    aL01 = fma4(aL01, cur.ak0, cur.bk1);
                    aL02 = fma4(aL02, cur.ak0, cur.bk2);
                    aL03 = fma4(aL03, cur.ak0, cur.bk3);
                    aL10 = fma4(aL10, cur.ak1, cur.bk0);
                    aL11 = fma4(aL11, cur.ak1, cur.bk1);
                    aL12 = fma4(aL12, cur.ak1, cur.bk2);
                    aL13 = fma4(aL13, cur.ak1, cur.bk3);
                    cur = nxt;
                }
            }
            if (w == 0u) {  // d_a = L_raw[r_base + 1][r_base] (lanes < 16 use it; w10's k1 . k0 chain, same order)
                const uint32_t k_blk  = lane & 15u;
                const uint32_t r_base = k_blk * 4u;
                if (r_base < n) {
                    const uint32_t sw = k_blk & 7u;
#pragma unroll
                    for (uint32_t d4 = 0u; d4 < 16u; ++d4) {
                        const uint32_t dd  = d4 ^ sw;
                        const float4   k0f = *reinterpret_cast<const float4*>(sh.h.kf + (r_base + 0u) * 64u + dd * 4u);
                        const float4   k1f = *reinterpret_cast<const float4*>(sh.h.kf + (r_base + 1u) * 64u + dd * 4u);
                        d_a                = fma4(d_a, k1f, k0f);
                    }
                }
            }
        }
        q4_lds_barrier();  // every wave is done reading half dh (dh = 1: sh.h is dead)
    }

    // sh.h is dead: Gs / Bs / zeroed Am (full chunks: only the 4 diagonal blocks, W17 -- every strictly-lower element of Am is
    // rewritten below in both modes, the diagonal is set to 1.0, and only the zero upper triangles of the diagonal blocks are
    // ever read besides those).
    prep_gb_init_w10(sh.w10, tid, w, lane, gs0, gs1, bs_reg, n == kC);
    q4_lds_barrier();

    // Cs, the lower-triangular L (into Am), the scaled P rows (to Pout) and the unit diagonal.
    {
        const float* Gs = sh.w10.s234.Gs;
        const float* Bs = sh.w10.s234.Bs;
        float*       Am = sh.w10.s234.Am;
        if (tid < kC) sh.w10.s234.Cs[tid] = tid < n ? Bs[tid] * expf(Gs[tid]) : 0.0f;
        if constexpr (!kWmmaL) {  // exact FP32 L: k_gdn_chunk_prep_w16's element formulas (bit-identical to w10)
            auto l_elem = [&](uint32_t i, uint32_t j, float accl) {
                if (j < i) {
                    const float ex = expf(Gs[i] - Gs[j]);
                    float       ea = (-accl) * ex;
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("" : "+v"(ea));  // match k_gdn_chunk_prep_w10's (-accl * ex) * Bs[i] order under -ffast-math
#endif
                    Am[i * kAS + j] = ea * Bs[i];
                }
            };
            if (i0 < n) {
                l_elem(i0, j0 + 0u, aL00);
                l_elem(i0, j0 + 1u, aL01);
                l_elem(i0, j0 + 2u, aL02);
                l_elem(i0, j0 + 3u, aL03);
                if (i0 + 1u < n) {
                    l_elem(i0 + 1u, j0 + 0u, aL10);
                    l_elem(i0 + 1u, j0 + 1u, aL11);
                    l_elem(i0 + 1u, j0 + 2u, aL12);
                    l_elem(i0 + 1u, j0 + 3u, aL13);
                }
            }
            if (w == 0u && lane < 16u) {
                const uint32_t r_base = lane * 4u;
                const uint32_t i      = r_base + 1u;
                if (i < n) {
                    const float ex       = expf(Gs[i] - Gs[r_base]);
                    Am[i * kAS + r_base] = -(Bs[i] * d_a) * ex;
                }
            }
        }
        auto store_tile = [&](const v8f32& pr, [[maybe_unused]] const v8f32& lr, uint32_t tj) {
            const uint32_t j = tj * 16u + r16;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t i = ti * 16u + hh * 8u + e;
                if (i < n) {
                    const float ex = expf((j <= i) ? Gs[i] - Gs[j] : 0.0f);  // argument kept finite
                    if constexpr (kWmmaL) {
                        if (j < i) Am[i * kAS + j] = -(Bs[i] * lr[e]) * ex;
                    }
                    Pout[ri(tc, i, nv, h) * kC + j] = (j <= i) ? pr[e] * ex : 0.0f;
                }
            }
        };
        if (act) {  // wave-uniform
            store_tile(pres0, lres0, tj0);
            if (two) store_tile(pres1, lres1, tj0 + 1u);
        }
        // Tiles strictly above the diagonal: zeros (float4 column cb covers cols 4 cb .. 4 cb + 3).
        for (uint32_t idx = tid; idx < kC * 16u; idx += 256u) {
            const uint32_t i  = idx >> 4;
            const uint32_t cb = idx & 15u;
            if (i < n && cb * 4u >= ((i >> 4) + 1u) * 16u) {
                *reinterpret_cast<float4*>(Pout + ri(tc, i, nv, h) * kC + cb * 4u) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        if (tid < n) Am[tid * kAS + tid] = 1.0f;
    }

    // Wave w's coalesced 16 columns of K (flies during Step 2).
    const Col8W10 k_w = load_col8_w10(k, tc, n, nv, h, w, lane);
    q4_lds_barrier();  // L complete in Am, diag 1.0, Cs visible

    // ---- Step 2: A = (I - L)^-1 (w10) ----
    prep_inv_w10(sh.w10, n, tid, w, lane);

    // ---- Steps 3 & 4 (k_gdn_chunk_prep_w10<true>): W, then the V column tile issued before the W stores, then U ----
    const float* Am = sh.w10.s234.Am;
    v8f32 acc0 = zero8(), acc1 = zero8(), acc2 = zero8(), acc3 = zero8();
    float (*tw)[16] = sh.w10.s234.u.tile_w[w];
    apply_A_w10_step(Am, sh.w10.s234.Cs, tw, k_w.r0, k_w.r1, 0u, n, lane, acc0, acc1, acc2, acc3);
    apply_A_w10_step(Am, sh.w10.s234.Cs, tw, k_w.r2, k_w.r3, 1u, n, lane, acc0, acc1, acc2, acc3);
    apply_A_w10_step(Am, sh.w10.s234.Cs, tw, k_w.r4, k_w.r5, 2u, n, lane, acc0, acc1, acc2, acc3);
    apply_A_w10_step(Am, sh.w10.s234.Cs, tw, k_w.r6, k_w.r7, 3u, n, lane, acc0, acc1, acc2, acc3);
    gdn_compiler_fence();  // k_w is dead: v_w does not overlap it
    const Col8W10 v_w = load_col8_w10(v, tc, n, nv, h, w, lane);
    apply_A_w10_store(tw, Wout, acc0, 0u, tc, n, nv, h, w, lane);
    apply_A_w10_store(tw, Wout, acc1, 1u, tc, n, nv, h, w, lane);
    apply_A_w10_store(tw, Wout, acc2, 2u, tc, n, nv, h, w, lane);
    apply_A_w10_store(tw, Wout, acc3, 3u, tc, n, nv, h, w, lane);
    apply_A_w10(Am, sh.w10.s234.Bs, tw, v_w, Uout, tc, n, nv, h, w, lane);
}
// ==== [P20-W3] end of k_gdn_chunk_prep_p20 ===============================================================================

// (hi, lo) BF16 fragment pair <-> 2 x 16 B of LDS (both 16 B aligned).
__device__ __forceinline__ HL lds_load_hl(const uint16_t* hi, const uint16_t* lo) {
    HL r;
    r.hi = __builtin_bit_cast(v8bf16, *reinterpret_cast<const uint4*>(hi));
    r.lo = __builtin_bit_cast(v8bf16, *reinterpret_cast<const uint4*>(lo));
    return r;
}
__device__ __forceinline__ void lds_store_hl(uint16_t* hi, uint16_t* lo, const HL& x) {
    *reinterpret_cast<uint4*>(hi) = __builtin_bit_cast(uint4, x.hi);
    *reinterpret_cast<uint4*>(lo) = __builtin_bit_cast(uint4, x.lo);
}

constexpr uint32_t kShS = kD + 8u;  // padded BF16 row stride of the transposed S^T hi / lo tiles (272 B = 17 x 16 B)
constexpr uint32_t kUpS = kC + 8u;  // padded BF16 row stride of the transposed v'^T hi / lo tiles (144 B = 9 x 16 B)

// grid (nv * 8 [+ 1 padding block], seq slots), block 256 (8 waves). LDS 16,128 B (<= 16 KB: 8 blocks per WGP).
//   * S[:, 16 cols] is REGISTER-resident: wave w owns rows 16 w .. 16 w + 15 (its (c) accumulator, layout lane l ->
//     column l & 15, rows 8 (l >> 4) + e). Each chunk the owner publishes the (hi, lo) BF16 split of its rows as S^T
//     in LDS, so (a) loads ready-split B fragments with two 16 B reads (no per-wave F32 S reads + re-splits).
//   * (a) waves 0..3 = W S (-> v' = U - W S, published split as v'^T), waves 4..7 = Q S, row tile mt = w & 3, full K
//     in two accumulators (K halves 0..63 / 64..127, summed in the same order as the former split-K + LDS reduction:
//     bit-identical, no reduction buffer / barrier).
//   * (b) P v' k-tiles ks <= mt are split: wave 4 + mt ("holder", owns e^G (Q S) and o) takes [max(mt - 1, 0), mt],
//     wave mt ("helper") takes [0, mt - 1) (<= 2 tiles per wave; was 4 on wave 3 with waves 4..7 idle). Helper
//     partials go through Ob and the holder adds them after the NEXT barrier (chunk_gates of the next chunk / the
//     post-loop barrier), so the split adds no barrier. Only the FP32 sum order of the BF16 output o changes; S, v'
//     and every value feeding S are bit-identical to the unsplit kernel.
//   * Cross-chunk software pipeline: every global operand of chunk c + 1 (gates, the (a) X = W | Q fragments, U, the
//     (b) P fragments, the (c) k columns) is issued into the SAME loop-carried registers right after chunk c consumed
//     them (xv[kk] right after its split in (a), U after v', pv after (b), kr[ks] right after its use in (c), the
//     gates right after the wave-0 scan), in consumption order, so the in-order load counter never makes an early
//     consumer wait on a later prefetch. The loads fly across both barriers and the WMMAs of the rest of the chunk;
//     nothing is loaded on the critical path except the very first chunk (prologue, issued right after the state).
//     Prefetch rows >= n read an in-range row (the current chunk start / t0) and are zeroed by SELECT: straight-line
//     code, never an address past the sequence. Every value and every FP32 / WMMA op order is unchanged (bit-identical
//     S and o given the same Gs); (a) no longer skips row tiles mt * 16 >= n (zero X rows -> exact zero products, and
//     v' rows >= n are selected to 0 anyway).
//   * 2 barriers per chunk (chunk_gates' single barrier + "v' complete"), was 3. Hazards (writer -> reader, barrier):
//       Gs:      gates_scan_wave(c+1) write vs  Es / EGs / g_last read (c)        -> "v' complete"(c)
//       Es/EGs:  write after chunk_gates(c) -> (b)/(c) read (c)                   -> "v' complete"(c)
//                write (c+1)              vs  (b)/(c) read (c)                    -> chunk_gates(c+1)
//       Ob:      helper (b) write (c)     ->  holder flush read (c+1 / post-loop) -> chunk_gates(c+1) / post-loop
//                holder flush read (c+1)  vs  helper (b) write (c+1)             -> "v' complete"(c+1)
//       S^T:     (c) write (c) / init     ->  (a) read (c+1)                      -> chunk_gates(c+1)
//                (a) read (c)             vs  (c) write (c)                       -> "v' complete"(c)
//       v'^T:    (a) write (c)            ->  (b)/(c) read (c)                    -> "v' complete"(c)
//                (b)/(c) read (c)         vs  (a) write (c+1)                     -> chunk_gates(c+1)
//     Every barrier is outside any wave- or lane-dependent branch (executed by all 8 waves each chunk).
//   * Registers: loop-carried S (8) + o (8) + X (64) + U (8) + P (16) + k (32) + gates (2) = 138 VGPRs plus <= ~40
//     transient in (a) / (c); every array index is a compile-time constant after full unrolling (PRIV = 0).
// kScanMode: 0 = BF16 wmma3, 1 = tensor-tile FP16, 2 = per-row/per-col scaled FP16 (zero dynamic-range clip),
//            3 = MAGNETO_Q4_GDN_FAST_PREFILL=1: compact per-row-scaled FP16 W/U/P operands (Win/Uin/Pin = _Float16
//                arrays, Wsc/Usc/Psc = F32 row scales), dequantized EXACTLY (pow2 scales) and fed to the SAME wmma3
//                math as mode 0 (the only added error is the FP16 storage of W/U/P),
//            4 = MAGNETO_Q4_GDN_FAST_PREFILL=2: compact operands + single-pass pow2-scaled FP16 WMMA for Q S, W S, P v'
//                and (k e^{..})^T v'. The stored W / P halves are the WMMA A operands as-is; the A-row scale is
//                constant over K and factored out of the K loop (one __shfl per output row instead of per slice).
//            5 = MAGNETO_Q4_GDN_FAST_PREFILL=3: scan<4>'s register-lean loop with wmma3 (hi, lo) W S and K^T v' (exact
//                dequant of the compact W; (hi, lo) v'^T tiles) and FP16 only for Q S / P v' (Sf / Uf tiles + scales).
//            6 = MAGNETO_Q4_GDN_FAST_PREFILL=4 / 5: exact F32 W / U / P workspace, wmma3 W S / P v' / K^T v', FP16 Q S only.
//            7 = MAGNETO_Q4_GDN_FAST_PREFILL=6 (default): scan<6> with P v' also on single-pass pow2-scaled FP16 WMMA
//                (Uf copy of v'^T + U_sc_rc); W S and the state update (k e^{..})^T v' stay exact wmma3.
//            Modes 3 / 4 apply the "rows >= n" SELECT at consumption instead of right after the prefetch load (no
//            early s_wait_loadcnt on the prefetch); every value consumed for rows >= n is a finite in-range row
//            multiplied by an exact 0 (Es / scale) or SELECTed. S stays FP32 in registers in every mode (mode 4
//            publishes an FP16 copy with per-(d slice, v column) scales; S itself is never rounded).
// [P16-W9] kW7 / kW8 also exist for kScanMode == 7 (FAST_PREFILL=7): every item below is an operand-load / LDS-read reorder
// (no new LDS, the same barriers; scan<7>'s Uf / U_sc_rc copy and its FP16 P v' (b) are untouched), so S is bit-identical to
// scan<7, false, false> AND to scan<6, kW7, kW8>; only item (d)'s P v' wmma3 pairing is scan<6> only (scan<7> keeps its FP16 (b)).
// kW7 (only with kScanMode == 6 / 7; MAGNETO_Q4_GDN_W7_OPT, default 1, FAST_PREFILL=4 / 7): [P16-W7] register-pressure / latency
// reshuffle of the scan<6> loop, bit-identical to kW7 == false (same values, same FMA / WMMA accumulation order, same
// barriers, no new LDS):
//   (a) holder waves (w >= 4) load the P fragments AFTER (a) (xq[8] = 64 VGPRs is dead by then), not before it.
//   (b) W S (waves 0..3): the W row fragment of d-slice kk + 1 is issued before the wmma3 of slice kk.
//   (c) waves 0..3 store v'^T (Uh / Ul) before the k fragments are issued, so the LDS stores never queue behind them.
//   (d) P v': the second k-tile's v'^T fragment and P split are read before the first tile's wmma3; the state update
//       (k e^{..})^T v' reads / splits the operands of k-tile ks + 1 before the wmma3 of ks.
// kW8 (only with kW7, i.e. scan<6, true, true>; MAGNETO_Q4_GDN_W8_OPT, default 1, FAST_PREFILL=4): [P16-W8] register-pressure
// reduction of the scan<6, true> loop, again bit-identical to kW8 == false (same values, same FMA / WMMA accumulation order, same
// barriers, no new LDS). Why scan<6, true> needs 218 VGPRs (estimate; the ISA dump on tatooine decides): __launch_bounds__(256)
// only asks for 2 waves / SIMD, so the scheduler is free to hoist every independent global / LDS load of an unrolled region to its top,
// and the holder (Q S) branch of (a) is the worst case: xq[8] (64 VGPRs, the row has to be complete before its |max| scale is known)
// + the 8 S^T fragments (32) + the 8 FP16 conversions (32) + the 8 WMMA products (64) next to the loop-carried S / o / gates (18),
// U (8) and P (16) tiles that every wave carries across (a) although only waves 0..3 ever use U / P before the barrier.
//   (a-i)  holder: the Q row is read twice in 2 groups of 4 d-slices (pass 1 = |max| only, pass 2 = convert + WMMA; the second read
//          hits L0 / L2, the row was just fetched) with a compiler fence between the groups: <= 32 VGPRs of Q instead of 64, and
//          the hoisting window of the conversions / WMMAs is one group (the same values and the same ascending-kk accumulation).
//   (a-ii) waves 0..3 issue their U column tile and P fragments at the top of their own (a) branch (right after the first W
//          fragment) instead of before (a): the holder waves no longer carry 24 dead-until-(b) VGPRs through the branch.
// [P17-W17] kW17 (MAGNETO_Q4_GDN_W17 modes 1 / 3; scan<6, true, true, true> only): full-chunk fast path of the per-element global
// addressing. For a chunk with n == kC (every chunk but a sequence tail, i.e. 100% of a pf8k prefill) rows are tc + i with no
// "row >= n -> SELECT / safe row" ternary, so the 32 k loads (ld_kr), 8 U loads (ld_u) and 8 o stores (flush_o) per lane per
// chunk become one base pointer + a constant row stride (nv * kD floats) instead of 48 compare / cndmask / 64-bit index
// computations. The addresses and values are identical (i < n holds for every i), so S and o are 0-bit-identical to
// scan<6, true, true>; no new LDS, no new loop-carried VGPRs, the branch is wave-uniform (n is uniform).
// [P20-W3] kP20 (MAGNETO_Q4_GDN_SCAN_OPT_P20, default 1; scan<6, true, true, true, true> only): next-chunk L2 warm-up prefetch.
// Why not W15's register prefetch: scan<6>'s register-lean loop already hides every operand latency but ONE per chunk -- the (a)
// X row (holder: Q row, pass 1 of the |max| scan; helper: the first W slice): U / P (helpers, behind W S), the holder P fragments
// (behind the barrier) and the k columns (behind (b)) are all issued ahead of their use. scan_w15 kept the next chunk's whole X
// row in 64 loop-carried VGPRs (and inherited scan_w12's k-on-the-critical-path schedule) and lost 207 tok/s at 1x 8K;
// scan_w12's __launch_bounds__(256, 2) cut VGPRs to <= 192 without buying a 4th resident block (its ~21 KB of LDS already caps
// a WGP at 3 blocks), so it only constrained the scheduler. kP20 therefore adds NO operand registers: right after the
// "v' complete" barrier (every load this chunk consumes is already issued, so nothing consumed in this chunk queues behind it)
// each lane issues 5 / 6 plain 4-byte loads that touch every 128 B line the NEXT chunk will read on this wave -- its X row
// (4 lines, lane pair), its P tile(s), the U column tile (helpers) and its 64 k column segments -- into 6 loop-carried VGPRs
// that are consumed by an empty asm at the next chunk's gate barrier (by then (b) + (c) have covered their latency). The next
// chunk's real loads then hit L2 instead of MALL / DRAM. No value, operand, FP32 / WMMA op or accumulation order changes:
// S and o are 0-bit-identical to scan<6, true, true, true>. Same LDS (21,258 B <= 32 KiB), same 2 barriers per chunk, touches
// only rows inside [t0, t1) of this launch (rows >= nN of the next chunk read its first row), none when no next chunk exists.
// [P22-W4] kP22 (MAGNETO_Q4_GDN_SCAN_P22 modes 1 / 3 / 5 / >= 64; scan<6, true, true, true, false, true> only): the Q S holder
// waves (w >= 4) read their Q row ONCE per chunk -- 8 load8 fragments (64 VGPRs) feed both the |max| pow2 scale and the 8 FP16
// WMMAs -- instead of W8 (a-i)'s two passes (16 global_load_b128 per lane per chunk -> 8; the second pass was an L0/L2 re-read).
// It is exactly the pre-W8 holder code (the `else` branch below, used by scan<6, true>; ~218 VGPRs per the W8 header's
// ESTIMATE -- the tatooine ISA dump of this instantiation decides) plus ONE
// compiler fence between WMMA slices 3 and 4, so the scheduler cannot hoist the second group's S^T LDS reads (+ conversions /
// products) next to the first group's: <= 4 slices of transients in flight, as in W8. Values and order are unchanged -- am =
// fmaxf over kk 0..7 x e 0..7 in the same order, the same f16_pow2_scale, acc = fmaf over kk ascending -- so o and S are
// bit-identical to scan<6, true, true, true>. W8 (a-ii) (helper U / P issue points), W17 addressing, LDS (21,258 B), and the 2
// barriers per chunk are untouched. Occupancy: LDS already caps a WGP at 3 blocks (see kP20 above), which the VGPR file allows up
// to 256 VGPRs, so the larger holder working set costs no residency as long as the kernel stays spill-free (ISA gate).
// [P30W2] kP30 (MAGNETO_Q4_PF_GDN_BF16_P30W2, default 1; scan<6, true, true, true, false, false, true> only): the one product of
// scan<6> that was NOT native BF16 -- the holder's output-only Q S on single-pass pow2-scaled FP16 WMMA (Q row |max| pass + pow2
// scale + per-row __shfl rescale + an FP16 copy of S (Sf, S_sc_rc: row_amax8 shuffles + f16_pow2_scale + a third 16 B LDS store
// per lane per chunk in publish_S) -- moves onto BF16 wmma3 against the (hi, lo) S^T tiles Sh / Sl that W S already reads:
//   * every scan matmul is now v_wmma_f32_16x16x16_bf16 with FP32 accumulation (W S, Q S, P v', (k e^{..})^T v'); BF16 has FP32's
//     exponent range, so no amax / pow2 scaling and no FP16 overflow / underflow path is left in the scan;
//   * holder and helper waves run the SAME 8-slice wmma3 loop (24 WMMAs, K halves xa0 / xa1 in scan<0>'s order, 2-stage operand
//     pipeline as W S) -- the holders no longer finish early and idle at the "v' complete" barrier behind a scalar-heavy FP16
//     path, and the Q row is read once (no W8 two-pass re-read);
//   * publish_S stores only the (hi, lo) split (no Sf / S_sc_rc: -4,352 B static LDS, no row_amax8 / pow2 work per chunk);
//   * Q S precision improves from ~2^-12 (FP16) to ~2^-16 (3-term BF16); S, gates, Es / EGs, U - W S, the state update and
//     every accumulation order of W S / P v' / (c) are scan<6, true, true, true>'s -> S is bit-identical to scan<6, t, t, t>
//     (Q S only reaches o), o differs only through the more accurate Q S.
// Same 2 barriers per chunk, same hazard table, LDS-only barriers. VGPRs: the holder's (a) working set becomes the helper's
// (2 x v8f32 Q stage + 1 HL pair + xa0 / xa1), below the FP16 holder's xq[8] (64) peak.
// [P31W2] kP31W2 (MAGNETO_Q4_GDN_SCAN6_OPT_P31W2; scan<6, true, true, true> only): v-tile-major block order. The 8 v-tile blocks of
// one head read the SAME W / Q / k / P / g rows every chunk (only their 16 S columns differ), i.e. ~8x redundant operand traffic
// per head. The legacy order (blockIdx.x = 8 h + vt) gives those 8 blocks consecutive ids, which the dispatcher spreads over the
// shader engines; kP31W2 uses blockIdx.x = vt * nv + h, so with nv % (#SE) == 0 and a per-workgroup round-robin SE assignment every
// v tile of head h lands on the same SE and the 7 repeat reads of each operand line can hit that SE's GL1 instead of L2. Only the
// (h, v0) derivation changes: every block computes exactly the same (head, column tile) work with the same code, so S and o are
// BIT-identical to scan<6, true, true, true> by construction (no value / order / barrier / LDS / VGPR change). Same grid size and
// padding rule (ids >= nv * kScanTile exit at the top). Whether the SE assignment really is per-workgroup round-robin on gfx1201 is
// an ASSUMPTION -- the rocprofv3 A/B on tatooine decides (with the opposite policy this is neutral, never slower in principle).
template <uint32_t kScanMode, bool kW7 = false, bool kW8 = false, bool kW17 = false, bool kP20 = false, bool kP22 = false,
          bool kP30 = false, bool kP31W2 = false>
__global__ __launch_bounds__(256) void k_gdn_chunk_scan(const float* __restrict__ q, const float* __restrict__ k,
                                                        const float* __restrict__ g, const float* __restrict__ Win,
                                                        const float* __restrict__ Uin, const float* __restrict__ Pin,
                                                        float* state, uint64_t rec_f32,
                                                        const int32_t* __restrict__ cu_seqlens,
                                                        const int32_t* __restrict__ seq_in,
                                                        const int32_t* __restrict__ tok_out, uint16_t* __restrict__ o,
                                                        uint32_t num_seqs, uint32_t nv, float* carry_state = nullptr,
                                                        uint32_t tok_begin = 0u, uint32_t tok_end = kNoSubChunk,
                                                        [[maybe_unused]] const float* __restrict__ Wsc = nullptr,
                                                        [[maybe_unused]] const float* __restrict__ Usc = nullptr,
                                                        [[maybe_unused]] const float* __restrict__ Psc = nullptr) {
    static_assert(kScanMode <= 7u, "k_gdn_chunk_scan: unknown mode");
    static_assert(!kW7 || kScanMode == 6u || kScanMode == 7u,
                  "k_gdn_chunk_scan: the W7 reshuffle exists for scan<6> / <7> only");
    static_assert(!kW8 || kW7, "k_gdn_chunk_scan: the W8 reshuffle builds on the W7 one");
    // [P31] scan<7, true, true, true> (MAGNETO_Q4_PF_GDN_P31): the W17 full-chunk addressing (ld_u / ld_kr / flush_o, mode-agnostic
    // address arithmetic only) on the scan<7, true, true> loop.
    static_assert(!kW17 || (kW8 && (kScanMode == 6u || kScanMode == 7u)),
                  "k_gdn_chunk_scan: the W17 fast path builds on scan<6 | 7, true, true>");
    static_assert(!kP20 || kW17, "k_gdn_chunk_scan: the P20 L2 warm-up builds on scan<6, true, true, true>");
    static_assert(!kP22 || (kW17 && !kP20), "k_gdn_chunk_scan: the P22 holder builds on scan<6, true, true, true> (no P20)");
    static_assert(!kP30 || (kScanMode == 6u && kW17 && !kP20 && !kP22),
                  "k_gdn_chunk_scan: the P30W2 BF16 holder builds on scan<6, true, true, true, false, false>");
    static_assert(!kP31W2 || (kScanMode == 6u && kW17 && !kP20 && !kP22 && !kP30),
                  "k_gdn_chunk_scan: the P31W2 block order builds on scan<6, true, true, true>");
    constexpr bool kXW = kW7 && (kScanMode == 6u || kScanMode == 7u);  // scan<6> / <7> + Wave 7
    constexpr bool kXW8 = kW8 && kXW;                                  // scan<6> / <7> + Wave 7 + Wave 8
    constexpr bool kFp16    = (kScanMode == 1u || kScanMode == 2u);  // legacy FP16 modes (unchanged)
    constexpr bool kRc      = (kScanMode == 2u);
    constexpr bool kCompact = (kScanMode >= 3u && kScanMode <= 5u);  // compact scaled-FP16 W / U / P (+ scales)
    constexpr bool kF16x    = (kScanMode == 4u);
    constexpr bool kHyb     = (kScanMode == 5u);  // scan<5>: wmma3 W S / K^T v', FP16 Q S / P v' (BOTH tile sets in LDS)
    // scan<6> (MAGNETO_Q4_GDN_FAST_PREFILL=4 / 5): EXACT F32 W / U / P operands (no scales), wmma3 W S / K^T v' / P v', only
    // Q S on single-pass pow2-scaled FP16 (Sf + S_sc_rc; no FP16 v' tile, U_sc_rc unused).
    constexpr bool kX6      = (kScanMode == 6u);
    // scan<7> (MAGNETO_Q4_GDN_FAST_PREFILL=6) = scan<6> with the output-only P v' product on single-pass pow2-scaled FP16
    // WMMA as well (per-row pow2 P scale x the Uf copy of v'^T with per-(i slice, v column) scales U_sc_rc); v' itself is
    // still published as (hi, lo) in Uh / Ul for the exact state update (c). W S and (c) stay wmma3 (cancellation-sensitive
    // / fed back into S); same exact F32 W / U / P workspace as scan<6>.
    constexpr bool kX7      = (kScanMode == 7u);
    constexpr bool kX67     = kX6 || kX7;
    constexpr bool kHalfLds = kFp16 || kF16x;  // S^T / v'^T published as one FP16 tile (no lo tile)
    constexpr bool kRcSc    = kRc || kF16x || kHyb || (kX67 && !kP30);  // per-(K slice, column) scales in LDS
    __shared__ __attribute__((aligned(16))) uint16_t Sh[kScanV * kShS];  // S^T hi / f16: [v][d]
    [[maybe_unused]] __shared__ __attribute__((aligned(16))) uint16_t Sl[kHalfLds ? 1u : (kScanV * kShS)];
    __shared__ __attribute__((aligned(16))) uint16_t Uh[kScanV * kUpS];  // v'^T hi / f16: [v][i]
    [[maybe_unused]] __shared__ __attribute__((aligned(16))) uint16_t Ul[kHalfLds ? 1u : (kScanV * kUpS)];
    // scan<5> (+ the S copy of scan<6> / <7>): the FP16 copies (pow2 scales in S_sc_rc / U_sc_rc) feeding the output-only
    // Q S (and, scan<5> / <7>, P v') products.
    [[maybe_unused]] __shared__ __attribute__((aligned(16))) uint16_t Sf[(kHyb || (kX67 && !kP30)) ? (kScanV * kShS) : 1u];
    [[maybe_unused]] __shared__ __attribute__((aligned(16))) uint16_t Uf[(kHyb || kX7) ? (kScanV * kUpS) : 1u];
    // FP16-tile views of the scan<4> / scan<5> / scan<6> / scan<7> loops: scan<4> keeps S^T / v'^T FP16 in Sh / Uh, scan<5>
    // in Sf / Uf, scan<6> keeps only S^T in Sf (v' stays (hi, lo) in Uh / Ul), scan<7> keeps S^T in Sf and v'^T in Uf.
    [[maybe_unused]] const uint16_t* const Sq = (kHyb || kX67) ? &Sf[0] : &Sh[0];
    [[maybe_unused]] const uint16_t* const Uq = (kHyb || kX7) ? &Uf[0] : &Uh[0];
    [[maybe_unused]] __shared__ float                 S_sc[(kScanMode == 1u) ? 8u : 1u];
    [[maybe_unused]] __shared__ float                 U_sc[(kScanMode == 1u) ? 4u : 1u];
    [[maybe_unused]] __shared__ float                 S_sc_rc[kRcSc ? 8u : 1u][kRcSc ? 16u : 1u];
    [[maybe_unused]] __shared__ float                 U_sc_rc[kRcSc ? 4u : 1u][kRcSc ? 16u : 1u];
    __shared__ __attribute__((aligned(16))) float    Ob[2u * 8u * 32u];  // helper P v' partials of row tiles 2, 3
    __shared__ float    Gs[kC];
    __shared__ float    Es[kC];   // exp(G_last - G_i), 0 for i >= n
    __shared__ float    EGs[kC];  // exp(G_i), 0 for i >= n
    static_assert(sizeof(Sh) + sizeof(Sl) + sizeof(Uh) + sizeof(Ul) + sizeof(Sf) + sizeof(Uf) + sizeof(S_sc) +
                          sizeof(U_sc) + sizeof(S_sc_rc) + sizeof(U_sc_rc) + sizeof(Ob) + sizeof(Gs) + sizeof(Es) +
                          sizeof(EGs) <=
                      65536u,
                  "k_gdn_chunk_scan LDS must stay <= 64 KiB");

    // [P31W2] kP31W2: blockIdx.x = vt * nv + h (padding ids >= nv * kScanTile -> h = nv); legacy: blockIdx.x = 8 h + vt.
    const uint32_t h = kP31W2 ? (blockIdx.x < nv * kScanTile ? blockIdx.x % nv : nv) : (blockIdx.x >> 3);  // kScanTile == 8
    if (h >= nv) return;  // block-uniform: padding block added by the launcher to dodge the 2048-wave stall
    const uint32_t s = blockIdx.y;
    if (s >= num_seqs) return;  // uniform
    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t w      = tid >> 5;
    const uint32_t r16    = lane & 15u;
    const uint32_t hh     = lane >> 4;
    const uint32_t mt     = w & 3u;    // row tile of the (W S | Q S) and P v' products
    const bool     holder = w >= 4u;   // waves 4..7: Q S and o; waves 0..3: W S and v'
    const uint32_t v0     = (kP31W2 ? (blockIdx.x / nv) : (blockIdx.x % kScanTile)) * kScanV;
    const int32_t  seq_t0 = cu_seqlens[s];
    const int32_t  seq_t1 = cu_seqlens[s + 1u];
    // Sub-chunk mode (tok_end != kNoSubChunk): this launch covers tokens [seq_t0 + tok_begin, seq_t0 + tok_end) of the
    // sequence; W/U/P hold only those tokens (workspace-local row = token - t0), q/k/g/o stay indexed by global token.
    const bool    sub_mode = (tok_end != kNoSubChunk);
    const int32_t t0       = sub_mode ? seq_t0 + static_cast<int32_t>(tok_begin) : seq_t0;
    const int32_t t1 =
        sub_mode ? (seq_t0 + static_cast<int32_t>(tok_end) < seq_t1 ? seq_t0 + static_cast<int32_t>(tok_end) : seq_t1)
                 : seq_t1;
    const bool     read_carry  = (carry_state != nullptr) && (tok_begin > 0u);
    const bool     write_carry = (carry_state != nullptr) && (t1 < seq_t1);
    const uint64_t ws_off      = sub_mode ? static_cast<uint64_t>(static_cast<uint32_t>(t0)) : 0ull;
    // Workspace operands rebased so that Wloc[tok * nv * kD] addresses sub-chunk-local row (tok - t0); only ever
    // dereferenced for tok in [t0, t1) (all loads are gated on t1 > t0).
    [[maybe_unused]] const float* Wloc = Win - ws_off * nv * kD;
    [[maybe_unused]] const float* Uloc = Uin - ws_off * nv * kD;
    [[maybe_unused]] const float* Ploc = Pin - ws_off * nv * kC;
    // Compact (modes 3 / 4) operands, rebased exactly like Wloc / Uloc / Ploc.
    [[maybe_unused]] const uint16_t* Wql = nullptr;
    [[maybe_unused]] const uint16_t* Uql = nullptr;
    [[maybe_unused]] const uint16_t* Pql = nullptr;
    [[maybe_unused]] const float*    Wsl = nullptr;
    [[maybe_unused]] const float*    Usl = nullptr;
    [[maybe_unused]] const float*    Psl = nullptr;
    if constexpr (kCompact) {
        Wql = reinterpret_cast<const uint16_t*>(Win) - ws_off * nv * kD;
        Uql = reinterpret_cast<const uint16_t*>(Uin) - ws_off * nv * kD;
        Pql = reinterpret_cast<const uint16_t*>(Pin) - ws_off * nv * kC;
        Wsl = Wsc - ws_off * nv;
        Usl = Usc - ws_off * nv;
        Psl = Psc - ws_off * nv;
    }
    const int32_t  rin = seq_in[s];
    const uint64_t hoff   = uint64_t(h) * kD * kD;
    // (b) k-tile share of this wave (wave-uniform): tiles [bk0, bk0 + bcnt).
    const uint32_t bsplit = mt >= 2u ? mt - 1u : 0u;
    const uint32_t bk0    = holder ? bsplit : 0u;
    const uint32_t bcnt   = holder ? (mt + 1u - bsplit) : bsplit;
    // Lane-owned slices of the transposed hi / lo tiles: S^T row v = r16, d = 16 w + 8 hh .. + 8.
    const uint32_t sh_own = r16 * kShS + w * 16u + hh * 8u;

    v8f32 sacc = zero8();  // S[16 w + 8 hh + e][v0 + r16]
    if (t1 > t0 && (read_carry || rin >= 0)) {  // issued before the prologue prefetch (never waits for a prefetch)
        const float* sp = read_carry ? carry_state + hoff + v0 + r16 : state + uint64_t(rin) * rec_f32 + hoff + v0 + r16;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) sacc[e] = sp[uint64_t(w * 16u + hh * 8u + e) * kD];
    }

    // ---- Cross-chunk operand prefetch (see the kernel header). (tcx, nx): chunk start token / valid rows of the
    // chunk being fetched; `safe`: a token in [t0, t1) read (and SELECTed away) for rows >= nx.
    [[maybe_unused]] const float* X = holder ? q : Wloc;
    const uint32_t ix = mt * 16u + r16;  // chunk row of this lane's (a) X and (b) P A-fragments
    auto clen = [&](int32_t c) -> uint32_t {
        const int32_t rem = t1 - c;
        return rem <= 0 ? 0u : (rem < static_cast<int32_t>(kC) ? static_cast<uint32_t>(rem) : kC);
    };
    auto tok = [](uint32_t tcx, uint32_t i, uint32_t nx, uint32_t safe) -> uint64_t {
        return uint64_t(i < nx ? tcx + i : safe);
    };
    auto ld_g = [&](uint32_t tcx, uint32_t nx, uint32_t safe, uint32_t i) -> float {
        const float x = g[tok(tcx, i, nx, safe) * nv + h];
        return i < nx ? x : 0.0f;
    };
    [[maybe_unused]] auto ld_x = [&](uint32_t tcx, uint32_t nx, uint32_t safe, uint32_t kk) -> v8f32 {
        v8f32 r = load8(X + (tok(tcx, ix, nx, safe) * nv + h) * kD + kk * 16u + hh * 8u);
        if (ix >= nx) r = zero8();
        return r;
    };
    [[maybe_unused]] auto ld_u = [&](uint32_t tcx, uint32_t nx, uint32_t safe) -> v8f32 {
        v8f32 r = zero8();
        if (!holder) {  // wave-uniform: U only feeds v' (waves 0..3)
            if constexpr (kW17) {
                if (nx == kC) {  // [P17-W17] full chunk: rows tc + i, constant row stride
                    const uint64_t stride = uint64_t(nv) * kD;
                    const float*   up = Uloc + ((uint64_t(tcx) + mt * 16u + hh * 8u) * nv + h) * kD + v0 + r16;
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) r[e] = up[uint64_t(e) * stride];
                    return r;
                }
            }
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t i = mt * 16u + hh * 8u + e;
                const float    x = Uloc[(tok(tcx, i, nx, safe) * nv + h) * kD + v0 + r16];
                r[e]             = i < nx ? x : 0.0f;
            }
        }
        return r;
    };
    [[maybe_unused]] auto ld_p = [&](uint32_t tcx, uint32_t nx, uint32_t safe, uint32_t p) -> v8f32 {
        v8f32 r = zero8();
        if (p < bcnt) {  // wave-uniform
            r = load8(Ploc + (tok(tcx, ix, nx, safe) * nv + h) * kC + (bk0 + p) * 16u + hh * 8u);
            if (ix >= nx) r = zero8();
        }
        return r;
    };
    [[maybe_unused]] auto ld_k = [&](uint32_t tcx, uint32_t nx, uint32_t safe, uint32_t ks) -> v8f32 {  // k[i][16w+r16]
        v8f32 r;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t i = ks * 16u + hh * 8u + e;
            const float    x = k[(tok(tcx, i, nx, safe) * nv + h) * kD + w * 16u + r16];
            r[e]             = i < nx ? x : 0.0f;
        }
        return r;
    };
    // ---- Compact (modes 3 / 4) raw prefetch loads: no SELECT here (applied at consumption, see kernel header).
    [[maybe_unused]] auto ld_xr = [&](uint32_t tcx, uint32_t nx, uint32_t safe, uint32_t kk) -> XRaw {
        const uint64_t row = tok(tcx, ix, nx, safe) * nv + h;
        XRaw           r;
        if (holder) {  // wave-uniform: Q row (F32 bits)
            const uint4* p = reinterpret_cast<const uint4*>(q + row * kD + kk * 16u + hh * 8u);
            r.a            = p[0];
            r.b            = p[1];
        } else {  // W row: 8 halves (16 B aligned: row * 256 + kk * 32 + hh * 16 B)
            r.a = *reinterpret_cast<const uint4*>(Wql + row * kD + kk * 16u + hh * 8u);
            r.b = make_uint4(0u, 0u, 0u, 0u);
        }
        return r;
    };
    [[maybe_unused]] auto ld_xsc = [&](uint32_t tcx, uint32_t nx, uint32_t safe) -> float {  // W row scale of row ix
        return holder ? 0.0f : Wsl[tok(tcx, ix, nx, safe) * nv + h];
    };
    [[maybe_unused]] auto ld_ur = [&](uint32_t tcx, uint32_t nx, uint32_t safe) -> v8u32 {  // U halves, column v0+r16
        v8u32 r = v8u32{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        if (!holder) {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t i = mt * 16u + hh * 8u + e;
                r[e]             = Uql[(tok(tcx, i, nx, safe) * nv + h) * kD + v0 + r16];
            }
        }
        return r;
    };
    // U row scale of row 16 mt + 8 hh + (lane & 7): lane hh * 16 + e holds the scale of accumulator row e.
    [[maybe_unused]] auto ld_usc = [&](uint32_t tcx, uint32_t nx, uint32_t safe) -> float {
        return holder ? 0.0f : Usl[tok(tcx, mt * 16u + hh * 8u + (lane & 7u), nx, safe) * nv + h];
    };
    [[maybe_unused]] auto ld_pr = [&](uint32_t tcx, uint32_t nx, uint32_t safe, uint32_t p) -> uint4 {
        uint4 r = make_uint4(0u, 0u, 0u, 0u);
        if (p < bcnt) {  // wave-uniform; 16 B aligned: row * 128 + (bk0 + p) * 32 + hh * 16 B
            r = *reinterpret_cast<const uint4*>(Pql + (tok(tcx, ix, nx, safe) * nv + h) * kC + (bk0 + p) * 16u + hh * 8u);
        }
        return r;
    };
    [[maybe_unused]] auto ld_psc = [&](uint32_t tcx, uint32_t nx, uint32_t safe) -> float {  // P row scale of row ix
        return bcnt != 0u ? Psl[tok(tcx, ix, nx, safe) * nv + h] : 0.0f;
    };
    [[maybe_unused]] auto ld_kr = [&](uint32_t tcx, uint32_t nx, uint32_t safe, uint32_t ks) -> v8f32 {
        v8f32 r;  // rows >= nx: a finite in-range row; multiplied by Es = 0 at consumption
        if constexpr (kW17) {
            if (nx == kC) {  // [P17-W17] full chunk: rows tc + i, constant row stride
                const uint64_t stride = uint64_t(nv) * kD;
                const float*   kp = k + ((uint64_t(tcx) + ks * 16u + hh * 8u) * nv + h) * kD + w * 16u + r16;
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) r[e] = kp[uint64_t(e) * stride];
                return r;
            }
        }
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            r[e] = k[(tok(tcx, ks * 16u + hh * 8u + e, nx, safe) * nv + h) * kD + w * 16u + r16];
        }
        return r;
    };

    float gx0 = 0.0f, gx1 = 0.0f;  // wave 0: gates of rows lane / 32 + lane
    [[maybe_unused]] v8f32 xv[8];  // (a) X A-fragments, d = 16 kk + 8 hh .. + 8 of row ix (modes 0..2)
    [[maybe_unused]] v8f32 uv = zero8();  // U[i = 16 mt + 8 hh + e][v0 + r16] (waves 0..3; modes 0..2)
    [[maybe_unused]] v8f32 pv[2];         // (b) P A-fragments of k-tiles bk0 + p (modes 0..2)
    [[maybe_unused]] v8f32 kr[4];  // raw k[i = 16 ks + 8 hh + e][16 w + r16] (loaded in-place when kFp16)
    // Compact (modes 3 / 4) loop-carried prefetch registers: 64 (X) + 1 + 8 + 1 + 8 + 1 VGPRs (modes 0..2: 64 + 8 + 16).
    [[maybe_unused]] XRaw  xr[8];
    [[maybe_unused]] float xsc = 0.0f;
    [[maybe_unused]] v8u32 ur  = v8u32{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    [[maybe_unused]] float usr = 0.0f;
    [[maybe_unused]] uint4 pr[2];
    [[maybe_unused]] float psr = 0.0f;
    if constexpr (kCompact) {
#pragma unroll
        for (uint32_t kk = 0u; kk < 8u; ++kk) {
            xr[kk].a = make_uint4(0u, 0u, 0u, 0u);
            xr[kk].b = make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) pr[p] = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) kr[ks] = zero8();
    } else {
#pragma unroll
        for (uint32_t kk = 0u; kk < 8u; ++kk) xv[kk] = zero8();
#pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) pv[p] = zero8();
        if constexpr (!kFp16) {
#pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) kr[ks] = zero8();
        }
    }
    if (t1 > t0) {  // block-uniform (an empty trailing sequence may have t0 == T: nothing may be loaded)
        const uint32_t tcx = static_cast<uint32_t>(t0);
        const uint32_t nx  = clen(t0);
        if (w == 0u) {
            gx0 = ld_g(tcx, nx, tcx, lane);
            gx1 = ld_g(tcx, nx, tcx, lane + 32u);
        }
        if constexpr (kF16x || kHyb || kX67) {
            // scan<4> / <5> / <6> / <7>: no operand prefetch (register-lean loop below loads every operand inside its own chunk).
        } else if constexpr (kCompact) {
#pragma unroll
            for (uint32_t kk = 0u; kk < 8u; ++kk) xr[kk] = ld_xr(tcx, nx, tcx, kk);
            xsc = ld_xsc(tcx, nx, tcx);
            ur  = ld_ur(tcx, nx, tcx);
            usr = ld_usc(tcx, nx, tcx);
#pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) pr[p] = ld_pr(tcx, nx, tcx, p);
            psr = ld_psc(tcx, nx, tcx);
#pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) kr[ks] = ld_kr(tcx, nx, tcx, ks);
        } else {
#pragma unroll
            for (uint32_t kk = 0u; kk < 8u; ++kk) xv[kk] = ld_x(tcx, nx, tcx, kk);
            uv = ld_u(tcx, nx, tcx);
#pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) pv[p] = ld_p(tcx, nx, tcx, p);
            if constexpr (!kFp16) {
#pragma unroll
                for (uint32_t ks = 0u; ks < 4u; ++ks) kr[ks] = ld_k(tcx, nx, tcx, ks);
            }
        }
    }

    auto publish_S = [&]() {
        if constexpr (kP30) {  // [P30W2] (hi, lo) BF16 only: W S and Q S both read Sh / Sl
            lds_store_hl(Sh + sh_own, Sl + sh_own, split_hl(sacc));
        } else if constexpr (kHyb || kX67) {  // (hi, lo) BF16 for the exact W S + FP16 copy (pow2 scale per (d slice w, v col r16)) for Q S
            lds_store_hl(Sh + sh_own, Sl + sh_own, split_hl(sacc));
            float isw, ssw;
            f16_pow2_scale(row_amax8(sacc), isw, ssw);
            if (hh == 0u) S_sc_rc[w][r16] = ssw;
            *reinterpret_cast<uint4*>(Sf + sh_own) = __builtin_bit_cast(uint4, f32_to_f16_pow2(sacc, isw));
        } else if constexpr (kF16x) {  // FP16 copy of S (S itself stays FP32): pow2 scale per (d slice w, v column r16)
            float isw, ssw;
            f16_pow2_scale(row_amax8(sacc), isw, ssw);
            if (hh == 0u) S_sc_rc[w][r16] = ssw;
            *reinterpret_cast<uint4*>(Sh + sh_own) = __builtin_bit_cast(uint4, f32_to_f16_pow2(sacc, isw));
        } else if constexpr (kRc) {
            float isw, ssw;
            f16_tile_scale(row_amax8(sacc), isw, ssw);
            if (hh == 0u) S_sc_rc[w][r16] = ssw;
            *reinterpret_cast<uint4*>(Sh + sh_own) = __builtin_bit_cast(uint4, f32_to_f16_scale(sacc, isw));
        } else if constexpr (kFp16) {
            const float ms = wave32_amax8(sacc);
            float       isw, ssw;
            f16_tile_scale(ms, isw, ssw);
            if (lane == 0u) S_sc[w] = ssw;
            *reinterpret_cast<uint4*>(Sh + sh_own) = __builtin_bit_cast(uint4, f32_to_f16_scale(sacc, isw));
        } else {
            lds_store_hl(Sh + sh_own, Sl + sh_own, split_hl(sacc));
        }
    };
    publish_S();

    // Pending o tile of the holder (chunk ptc, pn rows; pn == 0: none), completed after the next barrier.
    v8f32    opend = zero8();
    uint32_t ptc = 0u, pn = 0u;
    auto flush_o = [&]() {
        if (holder && mt * 16u < pn) {  // wave-uniform
            if constexpr (kW17) {
                if (pn == kC) {  // [P17-W17] full chunk: rows ptc + i, constant row stride, no per-row bound
                    const uint64_t stride = uint64_t(nv) * kD;
                    uint16_t*      op     = o + rb(ptc, mt * 16u + hh * 8u, nv, h) + v0 + r16;
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        float x = opend[e];
                        if (mt >= 2u) x += Ob[((mt - 2u) * 8u + e) * 32u + lane];
                        op[uint64_t(e) * stride] = f2bf_rne(x);
                    }
                    return;
                }
            }
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                float x = opend[e];
                if (mt >= 2u) x += Ob[((mt - 2u) * 8u + e) * 32u + lane];
                const uint32_t i = mt * 16u + hh * 8u + e;
                if (i < pn) o[rb(ptc, i, nv, h) + v0 + r16] = f2bf_rne(x);
            }
        }
    };

    if constexpr (kF16x || kHyb || kX67) {
    // scan<7> (MAGNETO_Q4_GDN_FAST_PREFILL=6) = scan<6> except (b) P v': the F32 P fragments get a per-row pow2 scale (|max|
    // over this wave's <= 2 k-tiles; wave-uniform bcnt), are converted to FP16 and multiplied by the Uf copy of v'^T
    // (published next to the exact (hi, lo) Uh / Ul in (a), pow2 scale per (i slice, v column) in U_sc_rc) on single-pass
    // FP16 WMMA with FP32 accumulation; the per-column scale is applied per k-tile and the per-row scale once at the end.
    // P v' only reaches the output o (never fed back into S), so it is the safe place for the FP16 product.
    // scan<6> (MAGNETO_Q4_GDN_FAST_PREFILL=4) = scan<5>'s loop on the exact F32 W / U / P workspace of prep_opt<0>: every
    // product but Q S is wmma3 on (hi, lo) operands: (a) W S (F32 W row split on the fly), (b) P v' (F32 P fragments
    // split on the fly, against the (hi, lo) v'^T tiles), (c) (k e^{..})^T v'; v' = U - W S uses the F32 U directly (no
    // FP16 v' copy, no U scales). Q S (output only) is single-pass pow2-scaled FP16 against the Sf copy of S. The wmma3
    // operand order (K halves xa0 / xa1, row SELECTs, Es-zeroed stale k rows) is scan<0>'s, so S matches mode 0 up to
    // the sign of zero and o differs from mode 0 only through the FP16 Q S.
    // scan<5> (MAGNETO_Q4_GDN_FAST_PREFILL=3) = this loop with the cancellation-sensitive products moved back to the
    // accurate (hi, lo) BF16 wmma3 on EXACTLY dequantized operands: (a) W S (v' = U - W S subtracts two nearly equal
    // quantities: an FP16 S / W product error is amplified by the cancellation) and (c) the state update
    // (k e^{..})^T v' (the error of v' enters S and is then carried over every following chunk). The output-only
    // products stay single-pass pow2-scaled FP16: (a) Q S (holder waves) and (b) P v' (their error reaches o once and
    // is never fed back). S stays FP32 in registers; LDS holds BOTH tile sets (Sh/Sl + Sf, Uh/Ul + Uf) and each is
    // published at the same point (hazard table above) as the scan<0>/<4> tiles.
    // scan<4> (MAGNETO_Q4_GDN_FAST_PREFILL=2), REGISTER-LEAN: the only loop-carried registers are S (8), the pending
    // o tile (8) and wave 0's next-chunk gates (2); every operand is loaded inside its own chunk and dies there (no
    // xr / ur / pr / kr cross-chunk prefetch, no scheduling fences). Same 2 barriers / hazard table as the legacy
    // loop. In-chunk issue order (each load's latency hidden by the work before its first use):
    //   U + its row scales (waves 0..3) and P + its row scale -> [before (a)], k (all waves) -> [after (a)].
    // Peak live operands: (a) holder = Q row (64) + acc (8) + 1 slice (4 A + 4 B + 8 product) + U/P (18);
    // (b) = k (32) + P (9) + acc (8) + ob (8) + xs (8); (c) = k (32) + es (32) + acc (8) + 1 slice (24).
    // Every local array (xq[8], pcur[2], kcur[4]) is indexed by compile-time constants only (fully unrolled loops;
    // the (a) holder / W branches are separate basic blocks, so the post-(a) k loads cannot be hoisted into (a)).
    // Numerics are exactly those of the former prefetched scan<4>: rows >= n read the in-range row tc instead of
    // another in-range row and are zeroed by the same SELECTs / exact-0 scales / Es = 0.
    // [P20-W3] kP20: the 6 L2 warm-up registers of the next chunk (see the kernel header); never read as values.
    [[maybe_unused]] float p20_tp0 = 0.0f, p20_tp1 = 0.0f, p20_tp2 = 0.0f, p20_tp3 = 0.0f, p20_tp4 = 0.0f, p20_tp5 = 0.0f;
    for (int32_t c0 = t0; c0 < t1; c0 += static_cast<int32_t>(kC)) {
        const uint32_t n   = clen(c0);  // 1..64
        const uint32_t tc  = static_cast<uint32_t>(c0);
        const uint32_t tcN = tc + kC;
        const uint32_t nN  = clen(c0 + static_cast<int32_t>(kC));
        if (w == 0u) {
            gates_scan_wave(gx0, gx1, Gs, n, lane);
            gx0 = ld_g(tcN, nN, tc, lane);
            gx1 = ld_g(tcN, nN, tc, lane + 32u);
        }
        if constexpr (kP20) {
#if defined(__HIP_DEVICE_COMPILE__)
            // Consume the previous chunk's warm-up loads (keeps them alive; their latency was covered by its (b) + (c)).
            asm volatile("" ::"v"(p20_tp0), "v"(p20_tp1), "v"(p20_tp2), "v"(p20_tp3), "v"(p20_tp4), "v"(p20_tp5));
#endif
        }
        q4_lds_barrier();  // Gs visible (chunk_gates barrier)
        const float g_last = Gs[n - 1u];
        if (tid < kC) {
            Es[tid]  = tid < n ? expf(g_last - Gs[tid]) : 0.0f;
            EGs[tid] = tid < n ? expf(Gs[tid]) : 0.0f;
        }
        flush_o();

        const bool     row_ok = ix < n;  // this lane's (a) X / (b) P A-row is a real chunk row
        const uint64_t xrow   = tok(tc, ix, n, tc) * nv + h;
        // In-chunk loads consumed after (a): U halves + row scales (waves 0..3), P halves + row scale. scan<6> has no
        // compact operands (Uql / Usl / Pql / Psl are null there): it loads the F32 U column tile and P fragments instead.
        [[maybe_unused]] const v8u32 ucur  = kX67 ? v8u32{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u} : ld_ur(tc, n, tc);
        [[maybe_unused]] const float uscur = kX67 ? 0.0f : ld_usc(tc, n, tc);
        [[maybe_unused]] uint4       pcur[2];
#pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) pcur[p] = kX67 ? make_uint4(0u, 0u, 0u, 0u) : ld_pr(tc, n, tc, p);
        [[maybe_unused]] const float pscur = kX67 ? 0.0f : ld_psc(tc, n, tc);
        [[maybe_unused]] v8f32       ucur6 = zero8();
        [[maybe_unused]] v8f32       pcur6[2];
        pcur6[0] = zero8();
        pcur6[1] = zero8();
        if constexpr (kXW8) {
            // [P16-W8] U / P of waves 0..3 are issued inside their (a) branch below (holder waves never carry them through (a)).
        } else if constexpr (kX67) {
            ucur6 = ld_u(tc, n, tc);  // waves 0..3 only (rows >= n SELECTed to 0)
            // kXW: the holder waves (w >= 4) keep xq[8] (64 VGPRs) live in (a), so their P fragments are loaded after (a).
            if (!kXW || !holder) {
#pragma unroll
                for (uint32_t p = 0u; p < 2u; ++p) pcur6[p] = ld_p(tc, n, tc, p);  // p < bcnt only (rows >= n zero)
            }
        }

        // (a) X S on single-pass FP16 WMMA; the A-row pow2 scale (constant over K) is factored out of the K loop.
        v8f32 xs;
        {
            float ar  = 0.0f;
            v8f32 acc = zero8();
            if (holder) {  // wave-uniform: Q row ix (F32) -> |max| over all 128 d -> pow2 scale -> FP16 per slice
                const float* qrow = q + xrow * kD + hh * 8u;
                if constexpr (kP30) {
                    // [P30W2] Q row ix: exact F32 -> wmma3 against the (hi, lo) S^T tiles (the helper's W S loop: K halves
                    // xa0 / xa1, 2-stage operand pipeline, row SELECT before the split). No scale: ar = 1 (exact).
                    v8f32 xa0 = zero8(), xa1 = zero8();
                    v8f32 q_cur = load8(qrow);
#pragma unroll
                    for (uint32_t kk = 0u; kk < 8u; ++kk) {
                        const uint32_t d0    = kk * 16u + hh * 8u;
                        v8f32          q_nxt = zero8();
                        if (kk + 1u < 8u) q_nxt = load8(qrow + (kk + 1u) * 16u);
                        v8f32 x = q_cur;
                        q_cur   = q_nxt;
                        const HL sb = lds_load_hl(Sh + r16 * kShS + d0, Sl + r16 * kShS + d0);
                        if (!row_ok) x = zero8();  // select (never multiply-by-zero on a stale row)
                        const HL xh = split_hl(x);
                        if (kk < 4u) xa0 = wmma3(xa0, xh, sb);
                        else         xa1 = wmma3(xa1, xh, sb);
                    }
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) acc[e] = xa0[e] + xa1[e];
                    ar = 1.0f;
                } else if constexpr (kXW8 && !kP22) {
                    // [P16-W8] two passes over the Q row in 2 groups of 4 d-slices: (1) |max| only, (2) convert + WMMA.
                    float am = 0.0f;
#pragma unroll
                    for (uint32_t grp = 0u; grp < 2u; ++grp) {
                        v8f32 xg[4];
#pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) xg[j] = load8(qrow + (grp * 4u + j) * 16u);
#pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) {
#pragma unroll
                            for (uint32_t e = 0u; e < 8u; ++e) am = fmaxf(am, fabsf(xg[j][e]));
                        }
                        gdn_compiler_fence();
                    }
                    am = fmaxf(am, __shfl_xor(am, 16, 32));
                    float iq;
                    f16_pow2_scale(am, iq, ar);
#pragma unroll
                    for (uint32_t grp = 0u; grp < 2u; ++grp) {
                        v8f32 xg[4];
#pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) xg[j] = load8(qrow + (grp * 4u + j) * 16u);
#pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            const uint32_t kk = grp * 4u + j;
                            v8f16          a  = f32_to_f16_pow2(xg[j], iq);
                            if (!row_ok) a = __builtin_bit_cast(v8f16, make_uint4(0u, 0u, 0u, 0u));  // select
                            const v8f16 sb = __builtin_bit_cast(
                                v8f16, *reinterpret_cast<const uint4*>(Sq + r16 * kShS + kk * 16u + hh * 8u));
                            const v8f32 p  = wmma_f16(a, sb, zero8());
                            const float bs = S_sc_rc[kk][r16];
#pragma unroll
                            for (uint32_t e = 0u; e < 8u; ++e) acc[e] = fmaf(p[e], bs, acc[e]);
                        }
                        gdn_compiler_fence();
                    }
                } else {
                    v8f32 xq[8];
                    float am = 0.0f;
#pragma unroll
                    for (uint32_t kk = 0u; kk < 8u; ++kk) {
                        xq[kk] = load8(qrow + kk * 16u);
#pragma unroll
                        for (uint32_t e = 0u; e < 8u; ++e) am = fmaxf(am, fabsf(xq[kk][e]));
                    }
                    am = fmaxf(am, __shfl_xor(am, 16, 32));
                    float iq;
                    f16_pow2_scale(am, iq, ar);
#pragma unroll
                    for (uint32_t kk = 0u; kk < 8u; ++kk) {
                        v8f16 a = f32_to_f16_pow2(xq[kk], iq);
                        if (!row_ok) a = __builtin_bit_cast(v8f16, make_uint4(0u, 0u, 0u, 0u));  // select
                        const v8f16 sb = __builtin_bit_cast(
                            v8f16, *reinterpret_cast<const uint4*>(Sq + r16 * kShS + kk * 16u + hh * 8u));
                        const v8f32 p  = wmma_f16(a, sb, zero8());
                        const float bs = S_sc_rc[kk][r16];
#pragma unroll
                        for (uint32_t e = 0u; e < 8u; ++e) acc[e] = fmaf(p[e], bs, acc[e]);
                        if constexpr (kP22) {
                            if (kk == 3u) gdn_compiler_fence();  // [P22-W4] bound the S^T LDS-read hoisting to 4 slices
                        }
                    }
                }
            } else if constexpr (kX67) {  // W row ix: exact F32 -> wmma3 against the (hi, lo) S^T tiles (scan<0>'s order)
                const float* wrow = Wloc + xrow * kD + hh * 8u;
                v8f32        xa0 = zero8(), xa1 = zero8();  // K halves d < 64, d >= 64
                // kXW: 2-stage pipeline -- the W fragment of slice kk + 1 is in flight while slice kk is split / multiplied.
                [[maybe_unused]] v8f32 w_cur = zero8();
                if constexpr (kXW) w_cur = load8(wrow);
                if constexpr (kXW8) {  // [P16-W8] U column tile + this wave's P fragments (queued behind the first W fragment)
                    ucur6 = ld_u(tc, n, tc);
#pragma unroll
                    for (uint32_t p = 0u; p < 2u; ++p) pcur6[p] = ld_p(tc, n, tc, p);  // p < bcnt only (rows >= n zero)
                }
#pragma unroll
                for (uint32_t kk = 0u; kk < 8u; ++kk) {
                    const uint32_t d0 = kk * 16u + hh * 8u;
                    v8f32          x;
                    if constexpr (kXW) {
                        v8f32 w_nxt = zero8();
                        if (kk + 1u < 8u) w_nxt = load8(wrow + (kk + 1u) * 16u);
                        x     = w_cur;
                        w_cur = w_nxt;
                    } else {
                        x = load8(wrow + kk * 16u);
                    }
                    const HL sb = lds_load_hl(Sh + r16 * kShS + d0, Sl + r16 * kShS + d0);
                    if (!row_ok) x = zero8();  // select (never multiply-by-zero on a stale row)
                    const HL xh = split_hl(x);
                    if (kk < 4u) xa0 = wmma3(xa0, xh, sb);
                    else         xa1 = wmma3(xa1, xh, sb);
                }
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) acc[e] = xa0[e] + xa1[e];
                ar = 1.0f;  // exact (acc * 1.0); !row_ok rows are zeroed below
            } else if constexpr (kHyb) {  // W row ix: EXACT dequant (pow2 row scale) -> wmma3 against the (hi, lo) S^T tiles
                const uint16_t* wrow = Wql + xrow * kD + hh * 8u;
                const float     wsc  = Wsl[xrow];
                v8f32           xa0 = zero8(), xa1 = zero8();  // K halves d < 64, d >= 64 (the scan<0> / <3> sum order)
#pragma unroll
                for (uint32_t kk = 0u; kk < 8u; ++kk) {
                    const uint32_t d0 = kk * 16u + hh * 8u;
                    const HL       sb = lds_load_hl(Sh + r16 * kShS + d0, Sl + r16 * kShS + d0);
                    v8f32          x  = h8_to_f32(*reinterpret_cast<const uint4*>(wrow + kk * 16u), wsc);
                    if (!row_ok) x = zero8();  // select (never multiply-by-zero on a stale row)
                    const HL xh = split_hl(x);
                    if (kk < 4u) xa0 = wmma3(xa0, xh, sb);
                    else         xa1 = wmma3(xa1, xh, sb);
                }
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) acc[e] = xa0[e] + xa1[e];
                ar = 1.0f;  // scale already applied by the dequant (exact); !row_ok rows are zeroed below
            } else {  // W row ix: stored halves are the A operand as-is, stored row scale
                const uint16_t* wrow = Wql + xrow * kD + hh * 8u;
                ar                   = Wsl[xrow];
#pragma unroll
                for (uint32_t kk = 0u; kk < 8u; ++kk) {
                    v8f16 a = __builtin_bit_cast(v8f16, *reinterpret_cast<const uint4*>(wrow + kk * 16u));
                    if (!row_ok) a = __builtin_bit_cast(v8f16, make_uint4(0u, 0u, 0u, 0u));  // select
                    const v8f16 sb =
                        __builtin_bit_cast(v8f16, *reinterpret_cast<const uint4*>(Sq + r16 * kShS + kk * 16u + hh * 8u));
                    const v8f32 p  = wmma_f16(a, sb, zero8());
                    const float bs = S_sc_rc[kk][r16];
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) acc[e] = fmaf(p[e], bs, acc[e]);
                }
            }
            if (!row_ok) ar = 0.0f;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) xs[e] = acc[e] * __shfl(ar, static_cast<int>(hh * 8u + e), 32);
        }
        // This chunk's raw k rows for (c) (rows >= n read row tc; multiplied by Es = 0 in (c)).
        v8f32 kcur[4];
        if constexpr (kXW) {
            // xq[8] is dead: the holder waves' P fragments (consumed in (b)) go out now, hidden behind the helper waves'
            // W S + v' and the barrier below. Waves 0..3 already loaded theirs (together with U) before (a).
            if (holder) {
#pragma unroll
                for (uint32_t p = 0u; p < 2u; ++p) pcur6[p] = ld_p(tc, n, tc, p);
            }
        } else {
#pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) kcur[ks] = ld_kr(tc, n, tc, ks);
        }

        if (!holder) {  // v' = U - W S (FP32), published as pow2-scaled FP16 v'^T (per (i slice mt, v column))
            v8f32          up;
            const uint32_t uo = r16 * kUpS + mt * 16u + hh * 8u;
            if constexpr (kX67) {  // exact F32 U: v' = U - W S, published as (hi, lo) v'^T (scan<0>'s order)
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const uint32_t i = mt * 16u + hh * 8u + e;
                    up[e]            = i < n ? ucur6[e] - xs[e] : 0.0f;
                }
                lds_store_hl(Uh + uo, Ul + uo, split_hl(up));
                if constexpr (kX7) {  // + the pow2-scaled FP16 copy of v'^T (scale per (i slice mt, v column)) for P v'
                    float iuw, suw;
                    f16_pow2_scale(row_amax8(up), iuw, suw);
                    if (hh == 0u) U_sc_rc[mt][r16] = suw;
                    *reinterpret_cast<uint4*>(Uf + uo) = __builtin_bit_cast(uint4, f32_to_f16_pow2(up, iuw));
                }
            } else {
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const uint32_t i  = mt * 16u + hh * 8u + e;
                    const float    su = __shfl(uscur, static_cast<int>(hh * 16u + e), 32);
                    const float    u  = h2f(ucur[e]) * su;  // exact
                    up[e]             = i < n ? u - xs[e] : 0.0f;
                }
                float iuw, suw;
                f16_pow2_scale(row_amax8(up), iuw, suw);
                if (hh == 0u) U_sc_rc[mt][r16] = suw;
                if constexpr (kHyb) {  // exact (hi, lo) tiles for K^T v' (c) + FP16 tile (pow2 scales) for P v' (b)
                    lds_store_hl(Uh + uo, Ul + uo, split_hl(up));
                    *reinterpret_cast<uint4*>(Uf + uo) = __builtin_bit_cast(uint4, f32_to_f16_pow2(up, iuw));
                } else {
                    *reinterpret_cast<uint4*>(Uh + uo) = __builtin_bit_cast(uint4, f32_to_f16_pow2(up, iuw));
                }
            }
        }
        if constexpr (kXW) {  // k fragments for (c): issued after the v'^T stores, they fly across the barrier and (b)
#pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) kcur[ks] = ld_kr(tc, n, tc, ks);
        }
        q4_lds_barrier();  // v'^T complete, Es / EGs visible, every wave is done reading S^T
        if constexpr (kP20) {
            // [P20-W3] next-chunk L2 warm-up: every line this wave reads in the next chunk's (a) / (b) / (c), one 4 B load each.
            if (nN != 0u) {  // block-uniform: a next chunk exists inside [t0, t1) (all touched rows are in range)
                gdn_compiler_fence();  // issue point: after every load this chunk consumes (in-order load counter)
                const uint64_t xr = tok(tcN, ix, nN, tcN) * nv + h;  // next chunk's (a) X / (b) P row of this lane
                const float*   xp = X + xr * kD + hh * 64u;          // lane pair (hh = 0 / 1): the row's 4 x 128 B lines
                p20_tp0 = xp[0];
                p20_tp1 = xp[32];
                // P tile(s) bk0 (.. bk0 + 1) of row ix (bcnt is wave-uniform; the address is in range either way).
                p20_tp2 = bcnt != 0u ? Ploc[xr * kC + (bk0 + (hh < bcnt ? hh : 0u)) * 16u] : 0.0f;
                // U column tile (helpers): rows 16 mt + r16, columns v0 .. v0 + 15 (one 64 B segment per row).
                p20_tp3 = holder ? 0.0f : Uloc[(tok(tcN, mt * 16u + r16, nN, tcN) * nv + h) * kD + v0];
                // k columns 16 w .. 16 w + 15 of all 64 rows (one 64 B segment per row).
                p20_tp4 = k[(tok(tcN, lane, nN, tcN) * nv + h) * kD + w * 16u];
                p20_tp5 = k[(tok(tcN, 32u + lane, nN, tcN) * nv + h) * kD + w * 16u];
                gdn_compiler_fence();
            }
        }

        // (b) o = e^G (Q S) + P v'
        if (mt * 16u < n) {  // wave-uniform
            v8f32 ob = zero8();
            if (holder) {
                const v8f32 eg = load8(EGs + mt * 16u + hh * 8u);
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) ob[e] = xs[e] * eg[e];
            }
            if constexpr (kXW && kX6) {  // same products / order (tile bk0, then bk0 + 1); tile 2's LDS reads + split precede wmma3 #1
                if (bcnt != 0u) {  // wave-uniform
                    const uint32_t uo0 = r16 * kUpS + bk0 * 16u + hh * 8u;
                    const HL       uh0 = lds_load_hl(Uh + uo0, Ul + uo0);
                    const HL       ph0 = split_hl(pcur6[0]);
                    if (bcnt == 2u) {  // wave-uniform
                        const uint32_t uo1 = r16 * kUpS + (bk0 + 1u) * 16u + hh * 8u;
                        const HL       uh1 = lds_load_hl(Uh + uo1, Ul + uo1);
                        const HL       ph1 = split_hl(pcur6[1]);
                        ob                 = wmma3(ob, ph0, uh0);
                        ob                 = wmma3(ob, ph1, uh1);
                    } else {
                        ob = wmma3(ob, ph0, uh0);
                    }
                }
            } else if constexpr (kX6) {  // exact P v': wmma3 on the F32 P fragments (rows >= n zero) x the (hi, lo) v'^T tiles
#pragma unroll
                for (uint32_t p = 0u; p < 2u; ++p) {
                    if (p < bcnt) {  // wave-uniform
                        const uint32_t uo = r16 * kUpS + (bk0 + p) * 16u + hh * 8u;
                        ob                = wmma3(ob, split_hl(pcur6[p]), lds_load_hl(Uh + uo, Ul + uo));
                    }
                }
            } else if constexpr (kX7) {  // single-pass pow2-scaled FP16 P v' (output only): per-row P scale, per-(k-tile, column) v' scale
                if (bcnt != 0u) {  // wave-uniform
                    float am = 0.0f;  // |max| of P row ix over this wave's k-tiles (rows >= n are zero)
#pragma unroll
                    for (uint32_t p = 0u; p < 2u; ++p) {
                        if (p < bcnt) {  // wave-uniform
#pragma unroll
                            for (uint32_t e = 0u; e < 8u; ++e) am = fmaxf(am, fabsf(pcur6[p][e]));
                        }
                    }
                    am = fmaxf(am, __shfl_xor(am, 16, 32));
                    float ip, sp;
                    f16_pow2_scale(am, ip, sp);
                    if (!row_ok) sp = 0.0f;
                    v8f32 acc = zero8();
#pragma unroll
                    for (uint32_t p = 0u; p < 2u; ++p) {
                        if (p < bcnt) {  // wave-uniform
                            v8f16 a = f32_to_f16_pow2(pcur6[p], ip);
                            if (!row_ok) a = __builtin_bit_cast(v8f16, make_uint4(0u, 0u, 0u, 0u));
                            const uint32_t uo = r16 * kUpS + (bk0 + p) * 16u + hh * 8u;
                            const v8f16    ub = __builtin_bit_cast(v8f16, *reinterpret_cast<const uint4*>(Uq + uo));
                            const v8f32    pp = wmma_f16(a, ub, zero8());
                            const float    bs = U_sc_rc[bk0 + p][r16];
#pragma unroll
                            for (uint32_t e = 0u; e < 8u; ++e) acc[e] = fmaf(pp[e], bs, acc[e]);
                        }
                    }
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        ob[e] = fmaf(acc[e], __shfl(sp, static_cast<int>(hh * 8u + e), 32), ob[e]);
                    }
                }
            } else if (bcnt != 0u) {  // wave-uniform
                v8f32 acc = zero8();
#pragma unroll
                for (uint32_t p = 0u; p < 2u; ++p) {
                    if (p < bcnt) {  // wave-uniform
                        v8f16 a = __builtin_bit_cast(v8f16, pcur[p]);
                        if (!row_ok) a = __builtin_bit_cast(v8f16, make_uint4(0u, 0u, 0u, 0u));
                        const uint32_t uo = r16 * kUpS + (bk0 + p) * 16u + hh * 8u;
                        const v8f16    ub = __builtin_bit_cast(v8f16, *reinterpret_cast<const uint4*>(Uq + uo));
                        const v8f32    pp = wmma_f16(a, ub, zero8());
                        const float    bs = U_sc_rc[bk0 + p][r16];
#pragma unroll
                        for (uint32_t e = 0u; e < 8u; ++e) acc[e] = fmaf(pp[e], bs, acc[e]);
                    }
                }
                const float ps = row_ok ? pscur : 0.0f;
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    ob[e] = fmaf(acc[e], __shfl(ps, static_cast<int>(hh * 8u + e), 32), ob[e]);
                }
            }
            if (holder) {
                opend = ob;
            } else if (bcnt != 0u) {
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) Ob[((mt - 2u) * 8u + e) * 32u + lane] = ob[e];
            }
        }
        ptc = tc;
        pn  = n;

        // (c) S = S e^{G_last} + (k e^{G_last - G})^T v'  (S: FP32 registers; Es = 0 for i >= n zeroes stale k rows).
        {
            const float e_last = expf(g_last);
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) sacc[e] = sacc[e] * e_last;
            if constexpr (kXW) {
                // Same ascending-ks wmma3 chain into sacc; the Es load, k e^{..} product, split and v'^T LDS read of tile
                // ks + 1 are issued before the wmma3 of tile ks (n > 16 ks is wave-uniform and monotone in ks). Tile 0
                // always runs (n >= 1). Transient: 1 v8f32 + 1 HL pair next to the live kcur[4] / sacc.
                v8f32 kv_cur = zero8();
                HL    uh_cur;
                {
                    const v8f32 es = load8(Es + hh * 8u);
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) kv_cur[e] = kcur[0][e] * es[e];
                    const uint32_t uo = r16 * kUpS + hh * 8u;
                    uh_cur            = lds_load_hl(Uh + uo, Ul + uo);
                }
#pragma unroll
                for (uint32_t ks = 0u; ks < 4u; ++ks) {
                    if (ks * 16u < n) {  // wave-uniform
                        v8f32 kv_nxt = kv_cur;
                        HL    uh_nxt = uh_cur;
                        if (ks + 1u < 4u && (ks + 1u) * 16u < n) {  // wave-uniform
                            const v8f32 es = load8(Es + (ks + 1u) * 16u + hh * 8u);
#pragma unroll
                            for (uint32_t e = 0u; e < 8u; ++e) kv_nxt[e] = kcur[(ks + 1u) & 3u][e] * es[e];
                            const uint32_t uo = r16 * kUpS + (ks + 1u) * 16u + hh * 8u;
                            uh_nxt            = lds_load_hl(Uh + uo, Ul + uo);
                        }
                        sacc   = wmma3(sacc, split_hl(kv_cur), uh_cur);
                        kv_cur = kv_nxt;
                        uh_cur = uh_nxt;
                    }
                }
            } else if constexpr (kHyb || kX67) {  // exact: wmma3 on k e^{G_last - G} (split) x the (hi, lo) v'^T tiles, FP32 accumulate into S
#pragma unroll
                for (uint32_t ks = 0u; ks < 4u; ++ks) {
                    if (ks * 16u < n) {  // wave-uniform
                        const v8f32 es = load8(Es + ks * 16u + hh * 8u);  // 0 for i >= n (stale k rows are exact-0 products)
                        v8f32       kv;
#pragma unroll
                        for (uint32_t e = 0u; e < 8u; ++e) kv[e] = kcur[ks][e] * es[e];
                        const uint32_t uo = r16 * kUpS + ks * 16u + hh * 8u;
                        sacc              = wmma3(sacc, split_hl(kv), lds_load_hl(Uh + uo, Ul + uo));
                    }
                }
            } else {
            float am = 0.0f;  // A row d = 16 w + r16: |max| over all i < n of k e^{G_last - G_i}
#pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                if (ks * 16u < n) {  // wave-uniform
                    const v8f32 es = load8(Es + ks * 16u + hh * 8u);
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) am = fmaxf(am, fabsf(kcur[ks][e]) * es[e]);  // == |k * es|
                }
            }
            am = fmaxf(am, __shfl_xor(am, 16, 32));
            float ik, sk;
            f16_pow2_scale(am, ik, sk);
            v8f32 acc = zero8();
#pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                if (ks * 16u < n) {  // wave-uniform
                    const v8f32 es = load8(Es + ks * 16u + hh * 8u);
                    v8f32       kv;
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) kv[e] = kcur[ks][e] * es[e];
                    const uint32_t uo = r16 * kUpS + ks * 16u + hh * 8u;
                    const v8f16    ub = __builtin_bit_cast(v8f16, *reinterpret_cast<const uint4*>(Uh + uo));
                    const v8f32    p  = wmma_f16(f32_to_f16_pow2(kv, ik), ub, zero8());
                    const float    bs = U_sc_rc[ks][r16];
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) acc[e] = fmaf(p[e], bs, acc[e]);
                }
            }
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                sacc[e] = fmaf(acc[e], __shfl(sk, static_cast<int>(hh * 8u + e), 32), sacc[e]);
            }
            }  // scan<4> FP16 (c)
            publish_S();
        }
    }
    } else if constexpr (kCompact) {
    // scan<3>: same 2-barrier schedule, hazard table and software pipeline as the legacy loop below.
    for (int32_t c0 = t0; c0 < t1; c0 += static_cast<int32_t>(kC)) {
        const uint32_t n   = clen(c0);  // 1..64
        const uint32_t tc  = static_cast<uint32_t>(c0);
        const uint32_t tcN = tc + kC;
        const uint32_t nN  = clen(c0 + static_cast<int32_t>(kC));
        if (w == 0u) {
            gates_scan_wave(gx0, gx1, Gs, n, lane);
            gx0 = ld_g(tcN, nN, tc, lane);
            gx1 = ld_g(tcN, nN, tc, lane + 32u);
        }
        q4_lds_barrier();  // Gs visible (chunk_gates barrier)
        const float g_last = Gs[n - 1u];
        if (tid < kC) {
            Es[tid]  = tid < n ? expf(g_last - Gs[tid]) : 0.0f;
            EGs[tid] = tid < n ? expf(Gs[tid]) : 0.0f;
        }
        flush_o();

        const bool row_ok = ix < n;  // this lane's (a) X / (b) P A-row is a real chunk row
        // (a) X S (X = W on waves 0..3, Q on waves 4..7).
        v8f32 xs;
        {
            v8f32 xa0 = zero8(), xa1 = zero8();
#pragma unroll
            for (uint32_t kk = 0u; kk < 8u; ++kk) {
                const uint32_t d0 = kk * 16u + hh * 8u;
                const HL       sb = lds_load_hl(Sh + r16 * kShS + d0, Sl + r16 * kShS + d0);
                v8f32          x  = holder ? xraw_f32(xr[kk]) : h8_to_f32(xr[kk].a, xsc);  // exact dequant
                if (!row_ok) x = zero8();
                const HL xh = split_hl(x);
                xr[kk]      = ld_xr(tcN, nN, tc, kk);
                if (kk < 4u) xa0 = wmma3(xa0, xh, sb);
                else         xa1 = wmma3(xa1, xh, sb);
            }
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) xs[e] = xa0[e] + xa1[e];
        }
        xsc = ld_xsc(tcN, nN, tc);

        if (!holder) {  // v' = U - W S (FP32), published as v'^T ((hi, lo) BF16 / pow2-scaled FP16)
            v8f32 up;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t i  = mt * 16u + hh * 8u + e;
                const float    su = __shfl(usr, static_cast<int>(hh * 16u + e), 32);
                const float    u  = h2f(ur[e]) * su;  // exact
                up[e]             = i < n ? u - xs[e] : 0.0f;
            }
            const uint32_t uo = r16 * kUpS + mt * 16u + hh * 8u;
            lds_store_hl(Uh + uo, Ul + uo, split_hl(up));
        }
        ur  = ld_ur(tcN, nN, tc);
        usr = ld_usc(tcN, nN, tc);
        q4_lds_barrier();  // v'^T complete, Es / EGs visible, every wave is done reading S^T

        // (b) o = e^G (Q S) + P v'
        if (mt * 16u < n) {  // wave-uniform
            v8f32 ob = zero8();
            if (holder) {
                const v8f32 eg = load8(EGs + mt * 16u + hh * 8u);
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) ob[e] = xs[e] * eg[e];
            }
            {
#pragma unroll
                for (uint32_t p = 0u; p < 2u; ++p) {
                    if (p < bcnt) {  // wave-uniform
                        const uint32_t uo = r16 * kUpS + (bk0 + p) * 16u + hh * 8u;
                        v8f32          x  = h8_to_f32(pr[p], psr);  // exact dequant
                        if (!row_ok) x = zero8();
                        ob = wmma3(ob, split_hl(x), lds_load_hl(Uh + uo, Ul + uo));
                    }
                }
            }
            if (holder) {
                opend = ob;
            } else if (bcnt != 0u) {
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) Ob[((mt - 2u) * 8u + e) * 32u + lane] = ob[e];
            }
        }
#pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) pr[p] = ld_pr(tcN, nN, tc, p);
        psr = ld_psc(tcN, nN, tc);
        ptc = tc;
        pn  = n;

        // (c) S = S e^{G_last} + (k e^{G_last - G})^T v'  (S: FP32 registers; Es = 0 for i >= n zeroes stale k rows).
        {
            const float e_last = expf(g_last);
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) sacc[e] = sacc[e] * e_last;
            {
#pragma unroll
                for (uint32_t ks = 0u; ks < 4u; ++ks) {
                    if (ks * 16u < n) {  // wave-uniform
                        const v8f32 es = load8(Es + ks * 16u + hh * 8u);
                        v8f32       kv;
#pragma unroll
                        for (uint32_t e = 0u; e < 8u; ++e) kv[e] = kr[ks][e] * es[e];
                        const uint32_t uo = r16 * kUpS + ks * 16u + hh * 8u;
                        sacc              = wmma3(sacc, split_hl(kv), lds_load_hl(Uh + uo, Ul + uo));
                    }
                    kr[ks] = ld_kr(tcN, nN, tc, ks);
                }
            }
            publish_S();
        }
    }
    } else {
    for (int32_t c0 = t0; c0 < t1; c0 += static_cast<int32_t>(kC)) {
        const uint32_t n   = clen(c0);  // 1..64
        const uint32_t tc  = static_cast<uint32_t>(c0);
        const uint32_t tcN = tc + kC;                                  // next chunk (prefetch target)
        const uint32_t nN  = clen(c0 + static_cast<int32_t>(kC));      // 0 past the sequence: nothing is fetched
        // Prefetch rows >= nN read row tc (in [t0, t1)) and are SELECTed to zero.

        // No leading barrier: chunk_gates' single barrier separates this chunk's LDS writes from the previous chunk's
        // reads (hazard table above); the wave-0 scan only writes Gs, whose last read (c - 1) precedes "v' complete".
        if (w == 0u) {
            gates_scan_wave(gx0, gx1, Gs, n, lane);
            gx0 = ld_g(tcN, nN, tc, lane);
            gx1 = ld_g(tcN, nN, tc, lane + 32u);
        }
        q4_lds_barrier();  // Gs visible (chunk_gates barrier)
        const float g_last = Gs[n - 1u];
        if (tid < kC) {
            Es[tid]  = tid < n ? expf(g_last - Gs[tid]) : 0.0f;
            EGs[tid] = tid < n ? expf(Gs[tid]) : 0.0f;
        }
        flush_o();  // o of the previous chunk (its helper partials in Ob are visible)

        // (a) X S for row tile mt over the full K (X = W on waves 0..3, Q on waves 4..7); S^T fragments come pre-split,
        //     X fragments were prefetched one chunk ahead; each xv[kk] is refilled for chunk c + 1 right after its split.
        v8f32 xa0 = zero8(), xa1 = zero8();  // K halves: d < 64, d >= 64 (kFp16 accumulates all into xa0)
#pragma unroll
        for (uint32_t kk = 0u; kk < 8u; ++kk) {
            const uint32_t d0 = kk * 16u + hh * 8u;
            if constexpr (kRc) {
                const v8f16 sb = __builtin_bit_cast(v8f16, *reinterpret_cast<const uint4*>(Sh + r16 * kShS + d0));
                xa0            = wmma_f16_rc(xv[kk], sb, S_sc_rc[kk][r16], hh, xa0);
                xv[kk]         = ld_x(tcN, nN, tc, kk);
            } else if constexpr (kFp16) {
                const v8f16 sb = __builtin_bit_cast(v8f16, *reinterpret_cast<const uint4*>(Sh + r16 * kShS + d0));
                const float ss = S_sc[kk];
                xa0            = wmma_f16_a_scaled_b_tile(xv[kk], sb, ss, xa0);
                xv[kk]         = ld_x(tcN, nN, tc, kk);
            } else {
                const HL sb = lds_load_hl(Sh + r16 * kShS + d0, Sl + r16 * kShS + d0);
                const HL xh = split_hl(xv[kk]);  // rows >= n are zero
                xv[kk]      = ld_x(tcN, nN, tc, kk);
                if (kk < 4u) xa0 = wmma3(xa0, xh, sb);
                else         xa1 = wmma3(xa1, xh, sb);
            }
        }
        v8f32 xs;  // W S (waves 0..3) or Q S (waves 4..7); same sum order as the former kh0 + kh1 reduction
        if constexpr (kFp16) {
            xs = xa0;
        } else {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) xs[e] = xa0[e] + xa1[e];
        }
        if (!holder) {  // v' = U - W S for rows mt * 16 + 8 hh + e, published as v'^T (hi, lo / f16)
            v8f32 up;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t i = mt * 16u + hh * 8u + e;
                up[e]            = i < n ? uv[e] - xs[e] : 0.0f;
            }
            const uint32_t uo = r16 * kUpS + mt * 16u + hh * 8u;
            if constexpr (kRc) {
                float iuw, suw;
                f16_tile_scale(row_amax8(up), iuw, suw);
                if (hh == 0u) U_sc_rc[mt][r16] = suw;
                *reinterpret_cast<uint4*>(Uh + uo) = __builtin_bit_cast(uint4, f32_to_f16_scale(up, iuw));
            } else if constexpr (kFp16) {
                const float mu = wave32_amax8(up);
                float       iuw, suw;
                f16_tile_scale(mu, iuw, suw);
                if (lane == 0u) U_sc[mt] = suw;
                *reinterpret_cast<uint4*>(Uh + uo) = __builtin_bit_cast(uint4, f32_to_f16_scale(up, iuw));
            } else {
                lds_store_hl(Uh + uo, Ul + uo, split_hl(up));
            }
        }
        uv = ld_u(tcN, nN, tc);
        q4_lds_barrier();  // v'^T complete, Es / EGs visible, every wave is done reading S^T

        // (b) o = e^G (Q S) + P v'   (P is lower triangular: k-tiles ks <= mt, shared by holder and helper)
        if (mt * 16u < n) {  // wave-uniform
            v8f32 ob = zero8();
            if (holder) {
                const v8f32 eg = load8(EGs + mt * 16u + hh * 8u);
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) ob[e] = xs[e] * eg[e];
            }
#pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                if (p < bcnt) {  // wave-uniform
                    const uint32_t uo = r16 * kUpS + (bk0 + p) * 16u + hh * 8u;
                    if constexpr (kRc) {
                        const v8f16 ub = __builtin_bit_cast(v8f16, *reinterpret_cast<const uint4*>(Uh + uo));
                        ob             = wmma_f16_rc(pv[p], ub, U_sc_rc[bk0 + p][r16], hh, ob);
                    } else if constexpr (kFp16) {
                        const v8f16 ub = __builtin_bit_cast(v8f16, *reinterpret_cast<const uint4*>(Uh + uo));
                        ob             = wmma_f16_a_scaled_b_tile(pv[p], ub, U_sc[bk0 + p], ob);
                    } else {
                        ob = wmma3(ob, split_hl(pv[p]), lds_load_hl(Uh + uo, Ul + uo));
                    }
                }
            }
            if (holder) {
                opend = ob;
            } else if (bcnt != 0u) {  // helper of row tile 2 or 3
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) Ob[((mt - 2u) * 8u + e) * 32u + lane] = ob[e];
            }
        }
#pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) pv[p] = ld_p(tcN, nN, tc, p);
        ptc = tc;
        pn  = n;

        // (c) S[16 w + .., :] = S e^{G_last} + sum_i (k_i e^{G_last - G_i}) (x) v'_i   (wave w owns d-tile w in
        // registers), then publish the new S^T split (every (a) read of S^T is behind the barrier above). kr[ks] is
        // consumed into kv and immediately refilled for chunk c + 1, overlapping the remaining wmma3/f16 of (c).
        {
            const float e_last = expf(g_last);
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) sacc[e] = sacc[e] * e_last;
#pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                if (ks * 16u < n) {  // wave-uniform
                    const v8f32 es   = load8(Es + ks * 16u + hh * 8u);  // 0 for i >= n (kr is 0 there too)
                    const v8f32 kcur = kFp16 ? ld_k(tc, n, tc, ks) : kr[ks];
                    v8f32       kv;
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) kv[e] = kcur[e] * es[e];
                    const uint32_t uo = r16 * kUpS + ks * 16u + hh * 8u;
                    if constexpr (kRc) {
                        const v8f16 ub = __builtin_bit_cast(v8f16, *reinterpret_cast<const uint4*>(Uh + uo));
                        sacc           = wmma_f16_rc(kv, ub, U_sc_rc[ks][r16], hh, sacc);
                    } else if constexpr (kFp16) {
                        const v8f16 ub = __builtin_bit_cast(v8f16, *reinterpret_cast<const uint4*>(Uh + uo));
                        sacc           = wmma_f16_a_scaled_b_tile(kv, ub, U_sc[ks], sacc);
                    } else {
                        sacc = wmma3(sacc, split_hl(kv), lds_load_hl(Uh + uo, Ul + uo));
                    }
                }
                if constexpr (!kFp16) kr[ks] = ld_k(tcN, nN, tc, ks);
            }
            publish_S();
        }
    }
    }  // legacy loop (modes 0..2)

    q4_lds_barrier();  // helper partials of the last chunk
    flush_o();
    if (t1 > t0 && write_carry) {
        float* sp = carry_state + hoff + v0 + r16;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) sp[uint64_t(w * 16u + hh * 8u + e) * kD] = sacc[e];
    } else if (t1 > t0) {
        const int32_t ro = tok_out[t1 - 1];
        if (ro >= 0) {
            float* sp = state + uint64_t(ro) * rec_f32 + hoff + v0 + r16;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) sp[uint64_t(w * 16u + hh * 8u + e) * kD] = sacc[e];
        }
    }
}

// [P16-W12] MAGNETO_Q4_GDN_SCAN_W12 (default 1): k_gdn_chunk_scan<6u, true, true> (the FAST_PREFILL=4 scan) re-scheduled for
// 2 blocks / CU (__launch_bounds__(256, 2)). Every FP32 / BF16 / FP16 operation and every accumulation order is copied verbatim
// from scan<6, true, true>: pow2-scaled FP16 Q S (Sf + S_sc_rc), exact wmma3 (hi, lo) W S (K halves xa0 / xa1), P v' (tile bk0,
// then bk0 + 1) and (k e^{G_last - G})^T v' (ascending ks), the same LDS tiles (minus scan<4> / <5> / <7>'s unused Uf / S_sc /
// U_sc / U_sc_rc), the same 2 barriers and hazard table -> S and o are 0-bit-diff vs scan<6, true, true>. Only the issue points
// of the global operand loads and two live ranges move (all local arrays compile-time indexed after full unrolling):
//   (a) holder: the Q row is read in 4 groups of 2 d-slices per pass (<= 16 VGPRs of Q instead of 32), fenced per group.
//   (a) helper: no U / P live across the W S loop: the U column tile takes the free d-slice-7 slot of the W pipeline, the P
//       fragments go out after the v'^T store (holder: right after its Q S), all before the "v' complete" barrier.
//   (c) k: no kcur[4] across (b) / (c): tiles 0 / 1 are issued after (b) (fenced), tile ks + 2 right after tile ks is consumed
//       (2-register ping-pong, 16 VGPRs).
//   opend: (b) always writes it (zero when mt * 16 >= n, where flush_o never reads it), so it is dead from flush_o to (b).
// LDS 20,992 B (2 blocks / CU fit in 64 KiB).
__global__ __launch_bounds__(256, 2) void k_gdn_chunk_scan_w12(const float* __restrict__ q, const float* __restrict__ k,
                                                               const float* __restrict__ g, const float* __restrict__ Win,
                                                               const float* __restrict__ Uin,
                                                               const float* __restrict__ Pin, float* state,
                                                               uint64_t rec_f32, const int32_t* __restrict__ cu_seqlens,
                                                               const int32_t* __restrict__ seq_in,
                                                               const int32_t* __restrict__ tok_out,
                                                               uint16_t* __restrict__ o, uint32_t num_seqs, uint32_t nv,
                                                               float* carry_state, uint32_t tok_begin, uint32_t tok_end) {
    __shared__ __attribute__((aligned(16))) uint16_t Sh[kScanV * kShS];  // S^T hi: [v][d]
    __shared__ __attribute__((aligned(16))) uint16_t Sl[kScanV * kShS];  // S^T lo
    __shared__ __attribute__((aligned(16))) uint16_t Sf[kScanV * kShS];  // S^T pow2-scaled FP16 (Q S)
    __shared__ __attribute__((aligned(16))) uint16_t Uh[kScanV * kUpS];  // v'^T hi: [v][i]
    __shared__ __attribute__((aligned(16))) uint16_t Ul[kScanV * kUpS];  // v'^T lo
    __shared__ float                                 S_sc_rc[8u][16u];
    __shared__ __attribute__((aligned(16))) float    Ob[2u * 8u * 32u];  // helper P v' partials of row tiles 2, 3
    __shared__ float                                 Gs[kC];
    __shared__ float                                 Es[kC];   // exp(G_last - G_i), 0 for i >= n
    __shared__ float                                 EGs[kC];  // exp(G_i), 0 for i >= n
    static_assert(sizeof(Sh) + sizeof(Sl) + sizeof(Sf) + sizeof(Uh) + sizeof(Ul) + sizeof(S_sc_rc) + sizeof(Ob) +
                          sizeof(Gs) + sizeof(Es) + sizeof(EGs) <=
                      32768u,
                  "k_gdn_chunk_scan_w12 LDS must stay <= 32 KiB (2 blocks / CU)");

    const uint32_t h = blockIdx.x >> 3;  // kScanTile == 8
    if (h >= nv) return;  // block-uniform: padding block added by the launcher to dodge the 2048-wave stall
    const uint32_t s = blockIdx.y;
    if (s >= num_seqs) return;  // uniform
    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t w      = tid >> 5;
    const uint32_t r16    = lane & 15u;
    const uint32_t hh     = lane >> 4;
    const uint32_t mt     = w & 3u;
    const bool     holder = w >= 4u;
    const uint32_t v0     = (blockIdx.x % kScanTile) * kScanV;
    const int32_t  seq_t0 = cu_seqlens[s];
    const int32_t  seq_t1 = cu_seqlens[s + 1u];
    const bool     sub_mode = (tok_end != kNoSubChunk);
    const int32_t  t0       = sub_mode ? seq_t0 + static_cast<int32_t>(tok_begin) : seq_t0;
    const int32_t  t1 =
        sub_mode ? (seq_t0 + static_cast<int32_t>(tok_end) < seq_t1 ? seq_t0 + static_cast<int32_t>(tok_end) : seq_t1)
                 : seq_t1;
    const bool     read_carry  = (carry_state != nullptr) && (tok_begin > 0u);
    const bool     write_carry = (carry_state != nullptr) && (t1 < seq_t1);
    const uint64_t ws_off      = sub_mode ? static_cast<uint64_t>(static_cast<uint32_t>(t0)) : 0ull;
    const float*   Wloc        = Win - ws_off * nv * kD;
    const float*   Uloc        = Uin - ws_off * nv * kD;
    const float*   Ploc        = Pin - ws_off * nv * kC;
    const int32_t  rin         = seq_in[s];
    const uint64_t hoff        = uint64_t(h) * kD * kD;
    const uint32_t bsplit      = mt >= 2u ? mt - 1u : 0u;
    const uint32_t bk0         = holder ? bsplit : 0u;
    const uint32_t bcnt        = holder ? (mt + 1u - bsplit) : bsplit;
    const uint32_t sh_own      = r16 * kShS + w * 16u + hh * 8u;

    v8f32 sacc = zero8();  // S[16 w + 8 hh + e][v0 + r16]
    if (t1 > t0 && (read_carry || rin >= 0)) {
        const float* sp = read_carry ? carry_state + hoff + v0 + r16 : state + uint64_t(rin) * rec_f32 + hoff + v0 + r16;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) sacc[e] = sp[uint64_t(w * 16u + hh * 8u + e) * kD];
    }

    const uint32_t ix = mt * 16u + r16;  // chunk row of this lane's (a) X and (b) P A-fragments
    auto clen = [&](int32_t c) -> uint32_t {
        const int32_t rem = t1 - c;
        return rem <= 0 ? 0u : (rem < static_cast<int32_t>(kC) ? static_cast<uint32_t>(rem) : kC);
    };
    auto tok = [](uint32_t tcx, uint32_t i, uint32_t nx, uint32_t safe) -> uint64_t {
        return uint64_t(i < nx ? tcx + i : safe);
    };
    auto ld_g = [&](uint32_t tcx, uint32_t nx, uint32_t safe, uint32_t i) -> float {
        const float x = g[tok(tcx, i, nx, safe) * nv + h];
        return i < nx ? x : 0.0f;
    };
    auto ld_u = [&](uint32_t tcx, uint32_t nx, uint32_t safe) -> v8f32 {  // waves 0..3 only (called in their branch)
        v8f32 r;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t i = mt * 16u + hh * 8u + e;
            const float    x = Uloc[(tok(tcx, i, nx, safe) * nv + h) * kD + v0 + r16];
            r[e]             = i < nx ? x : 0.0f;
        }
        return r;
    };
    auto ld_p = [&](uint32_t tcx, uint32_t nx, uint32_t safe, uint32_t p) -> v8f32 {
        v8f32 r = zero8();
        if (p < bcnt) {  // wave-uniform
            r = load8(Ploc + (tok(tcx, ix, nx, safe) * nv + h) * kC + (bk0 + p) * 16u + hh * 8u);
            if (ix >= nx) r = zero8();
        }
        return r;
    };
    auto ld_kr = [&](uint32_t tcx, uint32_t nx, uint32_t safe, uint32_t ks) -> v8f32 {
        v8f32 r;  // rows >= nx: a finite in-range row; multiplied by Es = 0 at consumption
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            r[e] = k[(tok(tcx, ks * 16u + hh * 8u + e, nx, safe) * nv + h) * kD + w * 16u + r16];
        }
        return r;
    };

    float gx0 = 0.0f, gx1 = 0.0f;  // wave 0: gates of rows lane / 32 + lane
    if (t1 > t0 && w == 0u) {
        const uint32_t tcx = static_cast<uint32_t>(t0);
        const uint32_t nx  = clen(t0);
        gx0                = ld_g(tcx, nx, tcx, lane);
        gx1                = ld_g(tcx, nx, tcx, lane + 32u);
    }

    auto publish_S = [&]() {  // (hi, lo) BF16 for W S / the state update + pow2-scaled FP16 copy for Q S
        lds_store_hl(Sh + sh_own, Sl + sh_own, split_hl(sacc));
        float isw, ssw;
        f16_pow2_scale(row_amax8(sacc), isw, ssw);
        if (hh == 0u) S_sc_rc[w][r16] = ssw;
        *reinterpret_cast<uint4*>(Sf + sh_own) = __builtin_bit_cast(uint4, f32_to_f16_pow2(sacc, isw));
    };
    publish_S();

    v8f32    opend = zero8();
    uint32_t ptc = 0u, pn = 0u;
    auto flush_o = [&]() {
        if (holder && mt * 16u < pn) {  // wave-uniform
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                float x = opend[e];
                if (mt >= 2u) x += Ob[((mt - 2u) * 8u + e) * 32u + lane];
                const uint32_t i = mt * 16u + hh * 8u + e;
                if (i < pn) o[rb(ptc, i, nv, h) + v0 + r16] = f2bf_rne(x);
            }
        }
    };

    for (int32_t c0 = t0; c0 < t1; c0 += static_cast<int32_t>(kC)) {
        const uint32_t n   = clen(c0);  // 1..64
        const uint32_t tc  = static_cast<uint32_t>(c0);
        const uint32_t tcN = tc + kC;
        const uint32_t nN  = clen(c0 + static_cast<int32_t>(kC));
        if (w == 0u) {
            gates_scan_wave(gx0, gx1, Gs, n, lane);
            gx0 = ld_g(tcN, nN, tc, lane);
            gx1 = ld_g(tcN, nN, tc, lane + 32u);
        }
        q4_lds_barrier();  // Gs visible (chunk_gates barrier)
        const float g_last = Gs[n - 1u];
        if (tid < kC) {
            Es[tid]  = tid < n ? expf(g_last - Gs[tid]) : 0.0f;
            EGs[tid] = tid < n ? expf(Gs[tid]) : 0.0f;
        }
        flush_o();

        const bool     row_ok = ix < n;
        const uint64_t xrow   = tok(tc, ix, n, tc) * nv + h;
        v8f32          xs;  // holder: Q S (consumed in (b)); helper: W S (consumed by v')
        v8f32          pcur6[2];
        // ---- (a) X S. Holder: Q S on single-pass pow2-scaled FP16 (row scale factored out of K). Helper: W S on wmma3.
        if (holder) {  // wave-uniform
            const float* qrow = q + xrow * kD + hh * 8u;
            float        ar   = 0.0f;
            v8f32        acc  = zero8();
            float        am   = 0.0f;
#pragma unroll
            for (uint32_t grp = 0u; grp < 4u; ++grp) {  // pass 1: |max| of the row (ascending kk, e)
                v8f32 xg[2];
#pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) xg[j] = load8(qrow + (grp * 2u + j) * 16u);
#pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) {
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) am = fmaxf(am, fabsf(xg[j][e]));
                }
                gdn_compiler_fence();
            }
            am = fmaxf(am, __shfl_xor(am, 16, 32));
            float iq;
            f16_pow2_scale(am, iq, ar);
#pragma unroll
            for (uint32_t grp = 0u; grp < 4u; ++grp) {  // pass 2: convert + WMMA (ascending kk)
                v8f32 xg[2];
#pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) xg[j] = load8(qrow + (grp * 2u + j) * 16u);
#pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) {
                    const uint32_t kk = grp * 2u + j;
                    v8f16          a  = f32_to_f16_pow2(xg[j], iq);
                    if (!row_ok) a = __builtin_bit_cast(v8f16, make_uint4(0u, 0u, 0u, 0u));  // select
                    const v8f16 sb = __builtin_bit_cast(
                        v8f16, *reinterpret_cast<const uint4*>(Sf + r16 * kShS + kk * 16u + hh * 8u));
                    const v8f32 p  = wmma_f16(a, sb, zero8());
                    const float bs = S_sc_rc[kk][r16];
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) acc[e] = fmaf(p[e], bs, acc[e]);
                }
                gdn_compiler_fence();
            }
            if (!row_ok) ar = 0.0f;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) xs[e] = acc[e] * __shfl(ar, static_cast<int>(hh * 8u + e), 32);
            gdn_compiler_fence();
            // P fragments for (b): issued after (a), they fly across the helpers' W S + v' and the barrier.
#pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) pcur6[p] = ld_p(tc, n, tc, p);
        } else {
            // W row ix: exact F32 -> wmma3 against the (hi, lo) S^T tiles; 2-stage W pipeline (slice kk + 1 in flight).
            const float* wrow = Wloc + xrow * kD + hh * 8u;
            v8f32        xa0 = zero8(), xa1 = zero8();  // K halves d < 64, d >= 64
            v8f32        ucur6 = zero8();
            v8f32        w_cur = load8(wrow);
#pragma unroll
            for (uint32_t kk = 0u; kk < 8u; ++kk) {
                const uint32_t d0    = kk * 16u + hh * 8u;
                v8f32          w_nxt = zero8();
                if (kk + 1u < 8u) {
                    w_nxt = load8(wrow + (kk + 1u) * 16u);
                } else {
                    gdn_compiler_fence();
                    ucur6 = ld_u(tc, n, tc);  // U column tile (rows >= n SELECTed to 0) in the free last-slice slot
                }
                v8f32 x = w_cur;
                w_cur   = w_nxt;
                const HL sb = lds_load_hl(Sh + r16 * kShS + d0, Sl + r16 * kShS + d0);
                if (!row_ok) x = zero8();  // select (never multiply-by-zero on a stale row)
                const HL xh = split_hl(x);
                if (kk < 4u) xa0 = wmma3(xa0, xh, sb);
                else         xa1 = wmma3(xa1, xh, sb);
            }
            v8f32 acc;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) acc[e] = xa0[e] + xa1[e];
            float ar = 1.0f;  // exact (acc * 1.0)
            if (!row_ok) ar = 0.0f;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) xs[e] = acc[e] * __shfl(ar, static_cast<int>(hh * 8u + e), 32);
            // v' = U - W S (FP32), published as (hi, lo) v'^T.
            v8f32          up;
            const uint32_t uo = r16 * kUpS + mt * 16u + hh * 8u;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t i = mt * 16u + hh * 8u + e;
                up[e]            = i < n ? ucur6[e] - xs[e] : 0.0f;
            }
            lds_store_hl(Uh + uo, Ul + uo, split_hl(up));
            gdn_compiler_fence();
            // P fragments for (b) (p < bcnt only): issued after the v'^T store, they fly across the barrier.
#pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) pcur6[p] = ld_p(tc, n, tc, p);
        }
        q4_lds_barrier();  // v'^T complete, Es / EGs visible, every wave is done reading S^T

        // ---- (b) o = e^G (Q S) + P v' (same products / order as scan<6, true, true>).
        {
            v8f32 ob = zero8();
            if (mt * 16u < n) {  // wave-uniform
                if (holder) {
                    const v8f32 eg = load8(EGs + mt * 16u + hh * 8u);
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) ob[e] = xs[e] * eg[e];
                }
                if (bcnt != 0u) {  // wave-uniform
                    const uint32_t uo0 = r16 * kUpS + bk0 * 16u + hh * 8u;
                    const HL       uh0 = lds_load_hl(Uh + uo0, Ul + uo0);
                    const HL       ph0 = split_hl(pcur6[0]);
                    if (bcnt == 2u) {  // wave-uniform
                        const uint32_t uo1 = r16 * kUpS + (bk0 + 1u) * 16u + hh * 8u;
                        const HL       uh1 = lds_load_hl(Uh + uo1, Ul + uo1);
                        const HL       ph1 = split_hl(pcur6[1]);
                        ob                 = wmma3(ob, ph0, uh0);
                        ob                 = wmma3(ob, ph1, uh1);
                    } else {
                        ob = wmma3(ob, ph0, uh0);
                    }
                    if (!holder) {
#pragma unroll
                        for (uint32_t e = 0u; e < 8u; ++e) Ob[((mt - 2u) * 8u + e) * 32u + lane] = ob[e];
                    }
                }
            }
            opend = ob;  // read by flush_o only for holder waves with mt * 16 < pn (= n): exactly the computed tiles
        }
        ptc = tc;
        pn  = n;
        gdn_compiler_fence();

        // ---- (c) S = S e^{G_last} + (k e^{G_last - G})^T v'  (Es = 0 for i >= n zeroes stale k rows).
        {
            v8f32 kraw[2];  // ping-pong raw k tiles: tile t lives in kraw[t & 1]
            kraw[0] = ld_kr(tc, n, tc, 0u);
            kraw[1] = ld_kr(tc, n, tc, 1u);
            const float e_last = expf(g_last);
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) sacc[e] = sacc[e] * e_last;
            v8f32 kv_cur = zero8();
            HL    uh_cur;
            {
                const v8f32 es = load8(Es + hh * 8u);
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) kv_cur[e] = kraw[0][e] * es[e];
                const uint32_t uo = r16 * kUpS + hh * 8u;
                uh_cur            = lds_load_hl(Uh + uo, Ul + uo);
            }
            kraw[0] = ld_kr(tc, n, tc, 2u);  // tile 0 consumed
#pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                if (ks * 16u < n) {  // wave-uniform
                    v8f32 kv_nxt = kv_cur;
                    HL    uh_nxt = uh_cur;
                    if (ks + 1u < 4u && (ks + 1u) * 16u < n) {  // wave-uniform
                        const v8f32 es = load8(Es + (ks + 1u) * 16u + hh * 8u);
#pragma unroll
                        for (uint32_t e = 0u; e < 8u; ++e) kv_nxt[e] = kraw[(ks + 1u) & 1u][e] * es[e];
                        const uint32_t uo = r16 * kUpS + (ks + 1u) * 16u + hh * 8u;
                        uh_nxt            = lds_load_hl(Uh + uo, Ul + uo);
                    }
                    if (ks == 0u) kraw[1] = ld_kr(tc, n, tc, 3u);  // tile 1 consumed
                    sacc   = wmma3(sacc, split_hl(kv_cur), uh_cur);
                    kv_cur = kv_nxt;
                    uh_cur = uh_nxt;
                }
            }
            publish_S();
        }
    }

    q4_lds_barrier();  // helper partials of the last chunk
    flush_o();
    if (t1 > t0 && write_carry) {
        float* sp = carry_state + hoff + v0 + r16;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) sp[uint64_t(w * 16u + hh * 8u + e) * kD] = sacc[e];
    } else if (t1 > t0) {
        const int32_t ro = tok_out[t1 - 1];
        if (ro >= 0) {
            float* sp = state + uint64_t(ro) * rec_f32 + hoff + v0 + r16;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) sp[uint64_t(w * 16u + hh * 8u + e) * kD] = sacc[e];
        }
    }
}

// [P16-W15] MAGNETO_Q4_GDN_W15 scan stage (modes 1 / 3): k_gdn_chunk_scan_w15 = k_gdn_chunk_scan_w12's body (itself 0-bit-diff vs
// k_gdn_chunk_scan<6u, true, true>) on the plain __launch_bounds__(256) of scan<6> (the (256, 2) occupancy variant regressed) with
// a CROSS-CHUNK prefetch of the (a) X row. Why: scan<6>'s "no operand prefetch" register-lean loop loads every operand inside its
// own chunk, so (a) starts on the critical path of global latency: the holder (Q S) reads the Q row in fenced groups (pass 1 |max|,
// pass 2 convert: one HBM latency per group) and the helper (W S) runs a 2-stage W pipeline (one slice of work per W-row latency).
// Here every wave keeps its whole X row of the NEXT chunk (8 d-slices, xpf[8] = 64 VGPRs: Q row on waves 4..7, W row on 0..3) in
// registers: the loads are issued in (c) right after the last k tile load (in-order load counter: nothing consumed in this chunk
// waits on them), fly across the remaining (c) WMMAs, publish_S, the next chunk's gate scan + barrier and flush_o, and (a) then runs
// with no X loads at all (holder: |max| and convert from registers; helper: 8 wmma3 slices back to back, U issued at the branch
// top). The next-chunk g prefetch of wave 0 is unchanged. Rows >= nN read the current chunk's first row tc (in [t0, t1), also in
// sub-chunk mode) and are SELECTed exactly where scan_w12 SELECTs its own stale rows, so S and o are 0-bit-diff vs
// scan<6, true, true>: every FP32 / WMMA operation, operand value and accumulation order is unchanged. No prefetch is issued for a
// non-existent next chunk (block-uniform). LDS = scan_w12's 20,992 B.
__global__ __launch_bounds__(256) void k_gdn_chunk_scan_w15(const float* __restrict__ q, const float* __restrict__ k,
                                                            const float* __restrict__ g, const float* __restrict__ Win,
                                                            const float* __restrict__ Uin, const float* __restrict__ Pin,
                                                            float* state, uint64_t rec_f32,
                                                            const int32_t* __restrict__ cu_seqlens,
                                                            const int32_t* __restrict__ seq_in,
                                                            const int32_t* __restrict__ tok_out, uint16_t* __restrict__ o,
                                                            uint32_t num_seqs, uint32_t nv, float* carry_state,
                                                            uint32_t tok_begin, uint32_t tok_end) {
    __shared__ __attribute__((aligned(16))) uint16_t Sh[kScanV * kShS];  // S^T hi: [v][d]
    __shared__ __attribute__((aligned(16))) uint16_t Sl[kScanV * kShS];  // S^T lo
    __shared__ __attribute__((aligned(16))) uint16_t Sf[kScanV * kShS];  // S^T pow2-scaled FP16 (Q S)
    __shared__ __attribute__((aligned(16))) uint16_t Uh[kScanV * kUpS];  // v'^T hi: [v][i]
    __shared__ __attribute__((aligned(16))) uint16_t Ul[kScanV * kUpS];  // v'^T lo
    __shared__ float                                 S_sc_rc[8u][16u];
    __shared__ __attribute__((aligned(16))) float    Ob[2u * 8u * 32u];  // helper P v' partials of row tiles 2, 3
    __shared__ float                                 Gs[kC];
    __shared__ float                                 Es[kC];   // exp(G_last - G_i), 0 for i >= n
    __shared__ float                                 EGs[kC];  // exp(G_i), 0 for i >= n
    static_assert(sizeof(Sh) + sizeof(Sl) + sizeof(Sf) + sizeof(Uh) + sizeof(Ul) + sizeof(S_sc_rc) + sizeof(Ob) +
                          sizeof(Gs) + sizeof(Es) + sizeof(EGs) <=
                      32768u,
                  "k_gdn_chunk_scan_w15 LDS must stay <= 32 KiB");

    const uint32_t h = blockIdx.x >> 3;  // kScanTile == 8
    if (h >= nv) return;  // block-uniform: padding block added by the launcher to dodge the 2048-wave stall
    const uint32_t s = blockIdx.y;
    if (s >= num_seqs) return;  // uniform
    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t w      = tid >> 5;
    const uint32_t r16    = lane & 15u;
    const uint32_t hh     = lane >> 4;
    const uint32_t mt     = w & 3u;
    const bool     holder = w >= 4u;
    const uint32_t v0     = (blockIdx.x % kScanTile) * kScanV;
    const int32_t  seq_t0 = cu_seqlens[s];
    const int32_t  seq_t1 = cu_seqlens[s + 1u];
    const bool     sub_mode = (tok_end != kNoSubChunk);
    const int32_t  t0       = sub_mode ? seq_t0 + static_cast<int32_t>(tok_begin) : seq_t0;
    const int32_t  t1 =
        sub_mode ? (seq_t0 + static_cast<int32_t>(tok_end) < seq_t1 ? seq_t0 + static_cast<int32_t>(tok_end) : seq_t1)
                 : seq_t1;
    const bool     read_carry  = (carry_state != nullptr) && (tok_begin > 0u);
    const bool     write_carry = (carry_state != nullptr) && (t1 < seq_t1);
    const uint64_t ws_off      = sub_mode ? static_cast<uint64_t>(static_cast<uint32_t>(t0)) : 0ull;
    const float*   Wloc        = Win - ws_off * nv * kD;
    const float*   Uloc        = Uin - ws_off * nv * kD;
    const float*   Ploc        = Pin - ws_off * nv * kC;
    const int32_t  rin         = seq_in[s];
    const uint64_t hoff        = uint64_t(h) * kD * kD;
    const uint32_t bsplit      = mt >= 2u ? mt - 1u : 0u;
    const uint32_t bk0         = holder ? bsplit : 0u;
    const uint32_t bcnt        = holder ? (mt + 1u - bsplit) : bsplit;
    const uint32_t sh_own      = r16 * kShS + w * 16u + hh * 8u;
    // (a) X operand of this wave: the Q row (holder) or the workspace W row (helper), wave-uniform.
    const float* const X = holder ? q : Wloc;

    v8f32 sacc = zero8();  // S[16 w + 8 hh + e][v0 + r16]
    if (t1 > t0 && (read_carry || rin >= 0)) {
        const float* sp = read_carry ? carry_state + hoff + v0 + r16 : state + uint64_t(rin) * rec_f32 + hoff + v0 + r16;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) sacc[e] = sp[uint64_t(w * 16u + hh * 8u + e) * kD];
    }

    const uint32_t ix = mt * 16u + r16;  // chunk row of this lane's (a) X and (b) P A-fragments
    auto clen = [&](int32_t c) -> uint32_t {
        const int32_t rem = t1 - c;
        return rem <= 0 ? 0u : (rem < static_cast<int32_t>(kC) ? static_cast<uint32_t>(rem) : kC);
    };
    auto tok = [](uint32_t tcx, uint32_t i, uint32_t nx, uint32_t safe) -> uint64_t {
        return uint64_t(i < nx ? tcx + i : safe);
    };
    auto ld_g = [&](uint32_t tcx, uint32_t nx, uint32_t safe, uint32_t i) -> float {
        const float x = g[tok(tcx, i, nx, safe) * nv + h];
        return i < nx ? x : 0.0f;
    };
    auto ld_u = [&](uint32_t tcx, uint32_t nx, uint32_t safe) -> v8f32 {  // waves 0..3 only (called in their branch)
        v8f32 r;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t i = mt * 16u + hh * 8u + e;
            const float    x = Uloc[(tok(tcx, i, nx, safe) * nv + h) * kD + v0 + r16];
            r[e]             = i < nx ? x : 0.0f;
        }
        return r;
    };
    auto ld_p = [&](uint32_t tcx, uint32_t nx, uint32_t safe, uint32_t p) -> v8f32 {
        v8f32 r = zero8();
        if (p < bcnt) {  // wave-uniform
            r = load8(Ploc + (tok(tcx, ix, nx, safe) * nv + h) * kC + (bk0 + p) * 16u + hh * 8u);
            if (ix >= nx) r = zero8();
        }
        return r;
    };
    auto ld_kr = [&](uint32_t tcx, uint32_t nx, uint32_t safe, uint32_t ks) -> v8f32 {
        v8f32 r;  // rows >= nx: a finite in-range row; multiplied by Es = 0 at consumption
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            r[e] = k[(tok(tcx, ks * 16u + hh * 8u + e, nx, safe) * nv + h) * kD + w * 16u + r16];
        }
        return r;
    };
    // The low half (kk = 0..3) of the (a) X row ix of chunk (tcx, nx): 4 d-slices prefetched across chunks (32 VGPRs ->
    // PRIV=0, VSP=0), while kk = 4..7 is issued at the top of (a) behind kk = 0..3's math.
    v8f32 xpf[4];
    auto  ld_xrow_lo = [&](uint32_t tcx, uint32_t nx, uint32_t safe) {
        const float* xr = X + tok(tcx, ix, nx, safe) * nv * kD + uint64_t(h) * kD + hh * 8u;
#pragma unroll
        for (uint32_t kk = 0u; kk < 4u; ++kk) xpf[kk] = load8(xr + kk * 16u);
    };
#pragma unroll
    for (uint32_t kk = 0u; kk < 4u; ++kk) xpf[kk] = zero8();

    float gx0 = 0.0f, gx1 = 0.0f;  // wave 0: gates of rows lane / 32 + lane
    if (t1 > t0) {  // block-uniform prologue: chunk 0's gates (wave 0) and X low-half row (every wave)
        const uint32_t tcx = static_cast<uint32_t>(t0);
        const uint32_t nx  = clen(t0);
        if (w == 0u) {
            gx0 = ld_g(tcx, nx, tcx, lane);
            gx1 = ld_g(tcx, nx, tcx, lane + 32u);
        }
        ld_xrow_lo(tcx, nx, tcx);
    }

    auto publish_S = [&]() {  // (hi, lo) BF16 for W S / the state update + pow2-scaled FP16 copy for Q S
        lds_store_hl(Sh + sh_own, Sl + sh_own, split_hl(sacc));
        float isw, ssw;
        f16_pow2_scale(row_amax8(sacc), isw, ssw);
        if (hh == 0u) S_sc_rc[w][r16] = ssw;
        *reinterpret_cast<uint4*>(Sf + sh_own) = __builtin_bit_cast(uint4, f32_to_f16_pow2(sacc, isw));
    };
    publish_S();

    v8f32    opend = zero8();
    uint32_t ptc = 0u, pn = 0u;
    auto flush_o = [&]() {
        if (holder && mt * 16u < pn) {  // wave-uniform
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                float x = opend[e];
                if (mt >= 2u) x += Ob[((mt - 2u) * 8u + e) * 32u + lane];
                const uint32_t i = mt * 16u + hh * 8u + e;
                if (i < pn) o[rb(ptc, i, nv, h) + v0 + r16] = f2bf_rne(x);
            }
        }
    };

    for (int32_t c0 = t0; c0 < t1; c0 += static_cast<int32_t>(kC)) {
        const uint32_t n   = clen(c0);  // 1..64
        const uint32_t tc  = static_cast<uint32_t>(c0);
        const uint32_t tcN = tc + kC;
        const uint32_t nN  = clen(c0 + static_cast<int32_t>(kC));
        if (w == 0u) {
            gates_scan_wave(gx0, gx1, Gs, n, lane);
            gx0 = ld_g(tcN, nN, tc, lane);
            gx1 = ld_g(tcN, nN, tc, lane + 32u);
        }
        q4_lds_barrier();  // Gs visible (chunk_gates barrier)
        const float g_last = Gs[n - 1u];
        if (tid < kC) {
            Es[tid]  = tid < n ? expf(g_last - Gs[tid]) : 0.0f;
            EGs[tid] = tid < n ? expf(Gs[tid]) : 0.0f;
        }
        flush_o();

        const bool row_ok = ix < n;
        v8f32      xs;  // holder: Q S (consumed in (b)); helper: W S (consumed by v')
        v8f32      pcur6[2];
        const float* const x_hi_ptr = X + tok(tc, ix, n, tc) * nv * kD + uint64_t(h) * kD + hh * 8u;
        v8f32 xhi[4];
#pragma unroll
        for (uint32_t kk = 0u; kk < 4u; ++kk) xhi[kk] = load8(x_hi_ptr + (4u + kk) * 16u);
        // ---- (a) X S: low half (kk=0..3) from xpf[4] prefetched across chunks; high half (kk=4..7) from xhi[4] in flight.
        if (holder) {  // wave-uniform
            float ar  = 0.0f;
            v8f32 acc = zero8();
            float am  = 0.0f;
#pragma unroll
            for (uint32_t kk = 0u; kk < 4u; ++kk) {
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) am = fmaxf(am, fabsf(xpf[kk][e]));
            }
#pragma unroll
            for (uint32_t kk = 0u; kk < 4u; ++kk) {
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) am = fmaxf(am, fabsf(xhi[kk][e]));
            }
            am = fmaxf(am, __shfl_xor(am, 16, 32));
            float iq;
            f16_pow2_scale(am, iq, ar);
#pragma unroll
            for (uint32_t kk = 0u; kk < 8u; ++kk) {
                v8f16 a = f32_to_f16_pow2(kk < 4u ? xpf[kk] : xhi[kk - 4u], iq);
                if (!row_ok) a = __builtin_bit_cast(v8f16, make_uint4(0u, 0u, 0u, 0u));  // select
                const v8f16 sb =
                    __builtin_bit_cast(v8f16, *reinterpret_cast<const uint4*>(Sf + r16 * kShS + kk * 16u + hh * 8u));
                const v8f32 p  = wmma_f16(a, sb, zero8());
                const float bs = S_sc_rc[kk][r16];
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) acc[e] = fmaf(p[e], bs, acc[e]);
                if ((kk & 1u) != 0u) gdn_compiler_fence();  // bound the S^T-read hoisting window to 2 slices (VGPRs)
            }
            if (!row_ok) ar = 0.0f;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) xs[e] = acc[e] * __shfl(ar, static_cast<int>(hh * 8u + e), 32);
            gdn_compiler_fence();
            // P fragments for (b): issued after (a), they fly across the helpers' W S + v' and the barrier.
#pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) pcur6[p] = ld_p(tc, n, tc, p);
        } else {
            // U column tile first (consumed after the W S slices; the W low half is already in registers).
            const v8f32 ucur6 = ld_u(tc, n, tc);  // rows >= n SELECTed to 0
            v8f32       xa0 = zero8(), xa1 = zero8();  // K halves d < 64, d >= 64
#pragma unroll
            for (uint32_t kk = 0u; kk < 8u; ++kk) {
                const uint32_t d0 = kk * 16u + hh * 8u;
                v8f32          x  = (kk < 4u) ? xpf[kk] : xhi[kk - 4u];
                const HL       sb = lds_load_hl(Sh + r16 * kShS + d0, Sl + r16 * kShS + d0);
                if (!row_ok) x = zero8();  // select (never multiply-by-zero on a stale row)
                const HL xh = split_hl(x);
                if (kk < 4u) xa0 = wmma3(xa0, xh, sb);
                else         xa1 = wmma3(xa1, xh, sb);
            }
            v8f32 acc;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) acc[e] = xa0[e] + xa1[e];
            float ar = 1.0f;  // exact (acc * 1.0)
            if (!row_ok) ar = 0.0f;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) xs[e] = acc[e] * __shfl(ar, static_cast<int>(hh * 8u + e), 32);
            // v' = U - W S (FP32), published as (hi, lo) v'^T.
            v8f32          up;
            const uint32_t uo = r16 * kUpS + mt * 16u + hh * 8u;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t i = mt * 16u + hh * 8u + e;
                up[e]            = i < n ? ucur6[e] - xs[e] : 0.0f;
            }
            lds_store_hl(Uh + uo, Ul + uo, split_hl(up));
            gdn_compiler_fence();
            // P fragments for (b) (p < bcnt only): issued after the v'^T store, they fly across the barrier.
#pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) pcur6[p] = ld_p(tc, n, tc, p);
        }
        q4_lds_barrier();  // v'^T complete, Es / EGs visible, every wave is done reading S^T

        // ---- (b) o = e^G (Q S) + P v' (same products / order as scan<6, true, true>).
        {
            v8f32 ob = zero8();
            if (mt * 16u < n) {  // wave-uniform
                if (holder) {
                    const v8f32 eg = load8(EGs + mt * 16u + hh * 8u);
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) ob[e] = xs[e] * eg[e];
                }
                if (bcnt != 0u) {  // wave-uniform
                    const uint32_t uo0 = r16 * kUpS + bk0 * 16u + hh * 8u;
                    const HL       uh0 = lds_load_hl(Uh + uo0, Ul + uo0);
                    const HL       ph0 = split_hl(pcur6[0]);
                    if (bcnt == 2u) {  // wave-uniform
                        const uint32_t uo1 = r16 * kUpS + (bk0 + 1u) * 16u + hh * 8u;
                        const HL       uh1 = lds_load_hl(Uh + uo1, Ul + uo1);
                        const HL       ph1 = split_hl(pcur6[1]);
                        ob                 = wmma3(ob, ph0, uh0);
                        ob                 = wmma3(ob, ph1, uh1);
                    } else {
                        ob = wmma3(ob, ph0, uh0);
                    }
                    if (!holder) {
#pragma unroll
                        for (uint32_t e = 0u; e < 8u; ++e) Ob[((mt - 2u) * 8u + e) * 32u + lane] = ob[e];
                    }
                }
            }
            opend = ob;  // read by flush_o only for holder waves with mt * 16 < pn (= n): exactly the computed tiles
        }
        ptc = tc;
        pn  = n;
        gdn_compiler_fence();

        // ---- (c) S = S e^{G_last} + (k e^{G_last - G})^T v'  (Es = 0 for i >= n zeroes stale k rows).
        {
            v8f32 kraw[2];  // ping-pong raw k tiles: tile t lives in kraw[t & 1]
            kraw[0] = ld_kr(tc, n, tc, 0u);
            kraw[1] = ld_kr(tc, n, tc, 1u);
            const float e_last = expf(g_last);
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) sacc[e] = sacc[e] * e_last;
            v8f32 kv_cur = zero8();
            HL    uh_cur;
            {
                const v8f32 es = load8(Es + hh * 8u);
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) kv_cur[e] = kraw[0][e] * es[e];
                const uint32_t uo = r16 * kUpS + hh * 8u;
                uh_cur            = lds_load_hl(Uh + uo, Ul + uo);
            }
            kraw[0] = ld_kr(tc, n, tc, 2u);  // tile 0 consumed
#pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                if (ks * 16u < n) {  // wave-uniform
                    v8f32 kv_nxt = kv_cur;
                    HL    uh_nxt = uh_cur;
                    if (ks + 1u < 4u && (ks + 1u) * 16u < n) {  // wave-uniform
                        const v8f32 es = load8(Es + (ks + 1u) * 16u + hh * 8u);
#pragma unroll
                        for (uint32_t e = 0u; e < 8u; ++e) kv_nxt[e] = kraw[(ks + 1u) & 1u][e] * es[e];
                        const uint32_t uo = r16 * kUpS + (ks + 1u) * 16u + hh * 8u;
                        uh_nxt            = lds_load_hl(Uh + uo, Ul + uo);
                    }
                    if (ks == 0u) {
                        kraw[1] = ld_kr(tc, n, tc, 3u);  // tile 1 consumed
                        // [P16-W15] next chunk's X low half, queued behind every load this chunk still consumes.
                        gdn_compiler_fence();
                        if (nN != 0u) ld_xrow_lo(tcN, nN, tc);  // block-uniform
                    }
                    sacc   = wmma3(sacc, split_hl(kv_cur), uh_cur);
                    kv_cur = kv_nxt;
                    uh_cur = uh_nxt;
                }
            }
            publish_S();
        }
    }

    q4_lds_barrier();  // helper partials of the last chunk
    flush_o();
    if (t1 > t0 && write_carry) {
        float* sp = carry_state + hoff + v0 + r16;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) sp[uint64_t(w * 16u + hh * 8u + e) * kD] = sacc[e];
    } else if (t1 > t0) {
        const int32_t ro = tok_out[t1 - 1];
        if (ro >= 0) {
            float* sp = state + uint64_t(ro) * rec_f32 + hoff + v0 + r16;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) sp[uint64_t(w * 16u + hh * 8u + e) * kD] = sacc[e];
        }
    }
}

Status hip_err(hipError_t err, const char* op) {
    if (err == hipSuccess) return Status::Ok();
    const char* name = hipGetErrorName(err);
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::BackendError,
                       std::string(op) + " failed: " + (name ? name : "unknown"));
}

bool gdn_prep_opt_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_PREP_OPT");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

// MAGNETO_Q4_GDN_PREP_WMMA3_P (default 0): exact FP32 L_raw/P_raw (k_gdn_chunk_prep_opt<0>) is both faster and passes
// G1-Q qwen4-check; set to "1" to opt into wmma3 ((hi, lo) BF16 3-term) P_raw (k_gdn_chunk_prep_opt<3>).
// Lower precedence than MAGNETO_Q4_GDN_PREP_WMMA_LP=1 and MAGNETO_Q4_GDN_PREP_WMMA_P=1. Read once (first call) and
// cached: the launch is HipGraph-invariant.
bool gdn_prep_wmma3_p_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_PREP_WMMA3_P");
        return e != nullptr && std::string_view(e) == "1";
    }();
    return enabled;
}

// MAGNETO_Q4_GDN_PREP_WMMA_P (default 0): set to "1" to opt into single-rounding BF16 WMMA P_raw = Q K^T
// (k_gdn_chunk_prep_opt<2>, ~3.1e-3 o_rel_l2). Read once and cached.
bool gdn_prep_wmma_p_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_PREP_WMMA_P");
        return e != nullptr && std::string_view(e) == "1";
    }();
    return enabled;
}

// MAGNETO_Q4_GDN_PREP_WMMA_LP (default 0): exact FP32 SIMT L/P passes G1-Q tiny parity + peak prefill speed;
// set to "1" to opt into experimental wmma3 (hi + lo BF16) L / P in k_gdn_chunk_prep_opt.
// Read once (first call) and cached: the launch is HipGraph-invariant.
bool gdn_prep_wmma_lp_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_PREP_WMMA_LP");
        return e != nullptr && std::string_view(e) == "1";
    }();
    return enabled;
}

std::atomic<int> g_gdn_fp16_override{-1};
std::atomic<int> g_gdn_fp16_rc_override{-1};
std::atomic<int> g_gdn_subchunk_override{-1};
std::atomic<int> g_gdn_fast_prefill_override{-1};
std::atomic<int> g_gdn_w7_opt_override{-1};

// [P16-W7] MAGNETO_Q4_GDN_W7_OPT (default 1; "0" = the pre-Wave-7 kernels): selects the Wave 7 variant of the
// FAST_PREFILL=4 prep stage (k_gdn_chunk_prep_opt<0u, true>: V-tile register prefetch ahead of the inversion). Outputs are
// bit-identical in both settings (same arithmetic, stores and barriers). FAST_PREFILL=0 (the exact legacy reference
// prep<0> + scan<0>) and every other mode never use it. Read once per process (HipGraph-invariant); the test override
// (-1 env / default, 0 off, 1 on) is host-side only and must not flip while a graph of the prefill is alive.
bool gdn_w7_opt_enabled() noexcept {
    const int ov = g_gdn_w7_opt_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_W7_OPT");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

// [P16-W8] MAGNETO_Q4_GDN_W8_OPT (default 2 = scan-only; "0" = the Wave 7 kernels as they were). Layered on W7_OPT (W7_OPT = 0 disables it:
// the pre-Wave-7 kernels never change) and, like W7, only on FAST_PREFILL=4 (prep<0, true> + scan<6, true>):
//   scan stage: k_gdn_chunk_scan<6u, true, true> (bit-identical to scan<6, true>, lower holder-branch register pressure, VGPR 218 -> 196).
//   prep<10u, true> (modes 1 / 3, opt-in only): experimental WMMA-P prep (kept opt-in since VGPR=254 and P_raw ~1e-3 rel).
// The test override takes a mode so each stage can be checked alone: -1 env / default (2), 0 off, 1 prep + scan, 2 scan only
// (prep<0, true>: 0-bit-diff o / S vs W7), 3 prep only. Read once per process (HipGraph-invariant); the override is host-side only
// and must not flip while a graph of the prefill is alive.
std::atomic<int> g_gdn_w8_opt_override{-1};

int gdn_w8_opt_mode() noexcept {
    const int ov = g_gdn_w8_opt_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov;
    static const int mode = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_W8_OPT");
        if (e == nullptr || *e == '\0') return 2;
        const std::string_view s(e);
        if (s == "0") return 0;
        if (s == "1") return 1;
        if (s == "2") return 2;
        if (s == "3") return 3;
        return 2;
    }();
    return mode;
}
bool gdn_w8_prep_enabled() noexcept {
    const int m = gdn_w8_opt_mode();
    return gdn_w7_opt_enabled() && (m == 1 || m == 3);
}
bool gdn_w8_scan_enabled() noexcept {
    const int m = gdn_w8_opt_mode();
    return gdn_w7_opt_enabled() && (m == 1 || m == 2);
}

// [P16-W9] MAGNETO_Q4_GDN_W9_PREP (default 0; "1" opt in): FAST_PREFILL=4 / 7 prep stage k_gdn_chunk_prep_opt<11u, true>
// (prep_step1_w3p: exact FP32 L_raw, wmma3 P_raw, no split_hl_f16 / Q LDS staging, + the W7 V-tile prefetch; <11u, false> when
// W7_OPT=0). Takes precedence over W8_OPT's prep<10> choice; W8_OPT's scan choice (scan<6 / 7, true, true>) is left intact. Read
// once per process (HipGraph-invariant); the test override (-1 env / default, 0 off, any other value on) is host-side only and
// must not flip while a graph of the prefill is alive.
std::atomic<int> g_gdn_w9_prep_override{-1};

// [P16-W10] MAGNETO_Q4_GDN_W10_PREP (default 1; "0" disables): FAST_PREFILL=4 / 7 + W7 prep stage k_gdn_chunk_prep_w10
// (exact FP32, 0-bit-diff vs k_gdn_chunk_prep_opt<0u, true>, 32 KiB static LDS). Test override: -1 env / default, 0 off, else on.
std::atomic<int> g_gdn_w10_prep_override{-1};

// [P16-W12] MAGNETO_Q4_GDN_SCAN_W12 (default 1; "0" disables): FAST_PREFILL=4 + W8 scan stage k_gdn_chunk_scan_w12 (0-bit-diff
// vs k_gdn_chunk_scan<6u, true, true>, __launch_bounds__(256, 2)). Test override: -1 env / default, 0 off, else on.
std::atomic<int> g_gdn_scan_w12_override{-1};

// [P16-W13] MAGNETO_Q4_GDN_PREP_W13 (default 1; "0" disables): W10 prep stage on the KV-head pair kernel k_gdn_chunk_prep_w13_pair
// (needs GdnDims::qk_repeated_by_ratio and nv == 2 * nk; 0-bit-diff W / U / P vs k_gdn_chunk_prep_w10). Test override: -1 env /
// default, 0 off, else on.
std::atomic<int> g_gdn_prep_w13_override{-1};

// [P16-W15] MAGNETO_Q4_GDN_W15 (default 0, opt-in): 0 = off, 1 = prep + scan, 2 = prep only, 3 = scan only (unset / empty / unknown -> 0).
//   prep: k_gdn_chunk_prep_w15 in the W10 prep slot (FAST_PREFILL=4 / 7 + W7 + W10_PREP; an explicit PREP_W13 opt-in still wins).
//   scan: k_gdn_chunk_scan_w15 in the scan<6, true, true> slot (FAST_PREFILL=4 + W8 scan; an explicit SCAN_W12 opt-in still wins).
// Env read once (HipGraph-invariant). Test override: -1 = env / default, 0..3 forces the mode. The env / default mode only engages
// on the unpinned production dispatch: any GDN stage test override (FAST_PREFILL / W7 / W8 / W9 / W10_PREP / PREP_W13 /
// SCAN_W12) at >= 0 keeps the legacy kernels, so existing 0-bit stage comparisons stay on the kernels they were written for.
std::atomic<int>      g_gdn_w15_override{-1};
std::atomic<uint64_t> g_gdn_w15_prep_launches{0};
std::atomic<uint64_t> g_gdn_w15_scan_launches{0};

int gdn_w15_env_mode() noexcept {
    static const int mode = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_W15");
        if (e == nullptr || *e == '\0') return 0;
        const std::string_view s(e);
        if (s == "0") return 0;
        if (s == "1") return 1;
        if (s == "2") return 2;
        if (s == "3") return 3;
        return 0;
    }();
    return mode;
}

// Mode in effect for this launch (see above). `pinned`: a legacy GDN stage test override is set.
int gdn_w15_mode(bool pinned) noexcept {
    const int ov = g_gdn_w15_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov;
    return pinned ? 0 : gdn_w15_env_mode();
}

// [P16-W16] MAGNETO_Q4_GDN_W16 (opt-in default 0; flipped from 1 after qwen4-check / KL21 drift in P16 Slot C14): 1 = prep + scan, 2 = prep only, 3 = scan only.
//   prep: k_gdn_chunk_prep_w16 in the W10 prep slot (exact FP32 L_raw / A / W / U: 0-bit-diff vs k_gdn_chunk_prep_w10; only the
//         output-only P_raw = Q K^T on single-pass pow2-scaled FP16 WMMA).
//   scan: k_gdn_chunk_scan<7u, true, true> in the scan<6, true, true> slot (S bit-identical; Q S and P v' on single-pass pow2-scaled
//         FP16 WMMA).
// Env read once (HipGraph-invariant). Test override: -1 = env / default, 0..3 forces the mode (also on a pinned stage dispatch). The
// env / default mode only engages on the unpinned production dispatch: any GDN stage test override (FAST_PREFILL / W7 / W8 / W9 /
// W10_PREP / PREP_W13 / SCAN_W12), the W15 override (>= 0) or an explicit W15 env mode keeps the pre-W16 kernels.
std::atomic<int>      g_gdn_w16_override{-1};
std::atomic<uint64_t> g_gdn_w16_prep_launches{0};
std::atomic<uint64_t> g_gdn_w16_scan_launches{0};

int gdn_w16_env_mode() noexcept {
    static const int mode = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_W16");
        if (e == nullptr || *e == '\0') return 0;
        const std::string_view s(e);
        if (s == "1") return 1;
        if (s == "2") return 2;
        if (s == "3") return 3;
        return 0;
    }();
    return mode;
}

// Mode in effect for this launch (see above). `pinned`: a legacy GDN stage / W15 selection is active.
int gdn_w16_mode(bool pinned) noexcept {
    const int ov = g_gdn_w16_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov;
    return pinned ? 0 : gdn_w16_env_mode();
}

bool gdn_w10_prep_enabled() noexcept {
    const int ov = g_gdn_w10_prep_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_W10_PREP");
        return e == nullptr || std::string_view(e) != "0";
    }();
    return enabled;
}

bool gdn_w9_prep_enabled() noexcept {
    const int ov = g_gdn_w9_prep_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_W9_PREP");
        return e != nullptr && std::string_view(e) == "1";
    }();
    return enabled;
}

// MAGNETO_Q4_GDN_FAST_PREFILL (default 4): 0 = exact legacy path (k_gdn_chunk_prep_opt<0> + k_gdn_chunk_scan<0>,
// F32 W/U/P), 1 = k_gdn_chunk_prep_opt<8> (exact FP32 L and A, pow2-scaled FP16 WMMA P / W / U, compact FP16
// W/U/P) + k_gdn_chunk_scan<3> (wmma3 math on the compact operands), 2 = prep<8> + k_gdn_chunk_scan<4> (FP16 scan matmuls),
// 3 = prep<8> + k_gdn_chunk_scan<5> (wmma3 W S / K^T v', FP16 Q S / P v'; opt-in),
// 4 = prep_opt<0> (exact FP32 L / P / A / W / U, F32 workspace) + k_gdn_chunk_scan<6> (exact F32 W / U / P operands,
// wmma3 W S / K^T v' / P v', pow2-scaled FP16 Q S only; DEFAULT),
// 5 = prep_opt<9> (L_raw / P_raw on pow2-scaled (hi, lo) FP16 3-term WMMA; exact FP32 A; exact wmma3 W / U on the F32
// workspace) + k_gdn_chunk_scan<6>,
// 6 = prep_opt<9> + k_gdn_chunk_scan<7> (scan<6> with the output-only P v' on single-pass pow2-scaled FP16 WMMA),
// 7 = prep_opt<0> + k_gdn_chunk_scan<7> ([P16-W9] with W7_OPT / W8_OPT / W9_PREP the same prep<0 / 10 / 11, true> choice as 4 and
//     scan<7, true[, true]>; S bit-identical to FAST_PREFILL=4's for matching prep).
// Unset / empty -> 4; any other unknown value -> 0 (the exact path). Read once and cached (HipGraph-invariant); the test
// override (>= 0) takes precedence (values > 7 clamp to 7). Modes 0, 4, 5, 6 and 7 use the full F32 W / U / P workspace
// (gdn_chunk64_workspace_bytes); only modes 1..3 use the compact layout.
int gdn_fast_prefill_mode() noexcept {
    const int ov = g_gdn_fast_prefill_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov > 7 ? 7 : ov;
    static const int mode = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_FAST_PREFILL");
        if (e == nullptr || *e == '\0') return 4;
        const std::string_view s(e);
        if (s == "1") return 1;
        if (s == "2") return 2;
        if (s == "3") return 3;
        if (s == "4") return 4;
        if (s == "5") return 5;
        if (s == "6") return 6;
        if (s == "7") return 7;
        return 0;
    }();
    return mode;
}

// MAGNETO_Q4_GDN_PREFILL_SUBCHUNK (default 512): sub-chunk token count for long single-sequence prefills; 0 disables.
// Clamped to [64, 4096] and rounded down to a multiple of 64. The test override (>= 0) takes precedence (same rules).
// [P19-W2] MAGNETO_Q4_GDN_SUBCHUNK_P19 (default 1; "0" restores the 512-token default): when neither MAGNETO_Q4_GDN_PREFILL_SUBCHUNK nor
// the test override picks a size, long single-sequence prefills use 1024-token slices (half the prep + scan launches: 16 -> 8 pairs
// per layer at T = 8192; ~42 KB/token of F32 W/U/P keeps a 1024-token slice (~43 MB) inside the 64 MiB Infinity Cache, where 2048 would
// not). If the workspace cannot hold a 1024-token slice + the carry buffer the launcher falls back to 512 (see launch_gdn_chunk64_prefill).
// Slice boundaries never change numerics (chunks are independent in prep; the scan carries the exact F32 S between slices), so
// outputs and the final S stay 0-bit-diff vs every other sub-chunk size. Read once and cached; the test override (-1 = env / default) wins.
std::atomic<int> g_gdn_subchunk_p19_override{-1};
constexpr uint32_t kGdnSubchunkDisabled = 0xFFFFFFFFu;  // sentinel of the cached env parse: an explicit "0" (no sub-chunking)

bool gdn_subchunk_p19_enabled() noexcept {
    const int ov = g_gdn_subchunk_p19_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_SUBCHUNK_P19");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return on;
}

// true iff no explicit size is set (neither the override nor MAGNETO_Q4_GDN_PREFILL_SUBCHUNK): only then the P19 default applies.
bool gdn_subchunk_is_auto() noexcept {
    if (g_gdn_subchunk_override.load(std::memory_order_relaxed) >= 0) return false;
    static const bool env_unset = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_PREFILL_SUBCHUNK");
        if (e == nullptr || *e == '\0') return true;
        char* end = nullptr;
        (void)std::strtol(e, &end, 10);
        return end == e;
    }();
    return env_unset;
}

std::atomic<int>      g_q4_w10_gdn_override{-1};
std::atomic<uint64_t> g_q4_w10_gdn_engaged{0u};

bool q4_w10_gdn_opt_enabled() noexcept {
    const int ov = g_q4_w10_gdn_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on = []() {
        const char* off = std::getenv("MAGNETO_NO_Q4_W10_GDN_OPT");
        if (off != nullptr && std::string_view(off) == "1") return false;
        const char* e = std::getenv("MAGNETO_Q4_W10_GDN_OPT");
        return e != nullptr && std::string_view(e) == "1";
    }();
    return on;
}

uint32_t gdn_prefill_subchunk_tokens() noexcept {
    auto norm = [](long v) -> uint32_t {
        if (v <= 0) return 0u;
        if (v < 64) v = 64;
        if (v > 4096) v = 4096;
        return static_cast<uint32_t>(v) & ~63u;
    };
    const int ov = g_gdn_subchunk_override.load(std::memory_order_relaxed);
    if (ov >= 0) return norm(ov);
    static const uint32_t def = [norm]() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_PREFILL_SUBCHUNK");
        if (e == nullptr || *e == '\0') return 0u;  // 0 = unset: the default is resolved below (P19-aware)
        char* end = nullptr;
        const long v = std::strtol(e, &end, 10);
        if (end == e) return 0u;
        return norm(v) == 0u ? kGdnSubchunkDisabled : norm(v);
    }();
    if (def == kGdnSubchunkDisabled) return 0u;
    if (def != 0u) return def;
    return gdn_subchunk_p19_enabled() ? 1024u : 512u;
}

int gdn_fp16_wmma_mode() noexcept {
    const int ov = g_gdn_fp16_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov;
    static const int mode = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_FP16_WMMA");
        if (e == nullptr) return 0;
        if (std::string_view(e) == "1") return 1;
        if (std::string_view(e) == "2") return 2;
        if (std::string_view(e) == "3") return 3;
        if (std::string_view(e) == "4") return 4;
        return 0;
    }();
    return mode;
}

int gdn_fp16_rc_mode() noexcept {
    const int ov = g_gdn_fp16_rc_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov;
    static const int mode = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_FP16_RC");
        if (e == nullptr) return 0;
        if (std::string_view(e) == "1") return 1;
        if (std::string_view(e) == "2") return 2;
        if (std::string_view(e) == "3") return 3;
        return 0;
    }();
    return mode;
}

} // namespace

// [P16-W12] MAGNETO_Q4_GDN_SCAN_W12 (default 0; "1" enables; read once and cached; the test override wins). Host-side only:
// must not flip while a graph of the prefill is alive.
bool q4_gdn_scan_w12_enabled() noexcept {
    const int ov = g_gdn_scan_w12_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_SCAN_W12");
        return e != nullptr && e[0] != '\0' && std::string_view(e) != "0";
    }();
    return enabled;
}

void gdn_set_scan_w12_override_for_test(int mode) {
    g_gdn_scan_w12_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

// [P16-W13] MAGNETO_Q4_GDN_PREP_W13 (default 0, opt-in "1"; read once and cached; the test override wins). Host-side only:
// must not flip while a graph of the prefill is alive.
bool q4_gdn_prep_w13_enabled() noexcept {
    const int ov = g_gdn_prep_w13_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_PREP_W13");
        return e != nullptr && std::string_view(e) == "1";
    }();
    return enabled;
}

void gdn_set_prep_w13_override_for_test(int mode) {
    g_gdn_prep_w13_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

// [P17-W17] MAGNETO_Q4_GDN_W17 (default 1): 0 off, 1 prep + scan, 2 prep only, 3 scan only (unset / empty / unknown -> 1).
//   prep: k_gdn_chunk_prep_w10<true>  -- W / U / P bit-identical to k_gdn_chunk_prep_w10 (diag-only Am zeroing on full chunks,
//         V tile requested before the W epilogue).
//   scan: k_gdn_chunk_scan<6, true, true, true> -- S / o bit-identical to scan<6, true, true> (constant-stride k / U / o
//         addressing on full chunks).
// Active only on the unpinned production dispatch (no stage test override, no W15 / W16 override or env selection), like
// W15 / W16; an explicit W17 test override always wins. Re-read on every host launch (uncached getenv + atomic override) so
// in-process setenv A/B works; the choice is baked into the captured kernel nodes (HipGraph-safe).
std::atomic<int>      g_gdn_w17_override{-1};
std::atomic<uint64_t> g_gdn_w17_prep_launches{0};
std::atomic<uint64_t> g_gdn_w17_scan_launches{0};

int gdn_w17_env_mode() noexcept {
    const char* e = std::getenv("MAGNETO_Q4_GDN_W17");
    if (e == nullptr || *e == '\0') return 1;
    const std::string_view s(e);
    if (s == "0") return 0;
    if (s == "2") return 2;
    if (s == "3") return 3;
    return 1;
}

int gdn_w17_mode(bool pinned) noexcept {
    const int ov = g_gdn_w17_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov;
    return pinned ? 0 : gdn_w17_env_mode();
}

void gdn_set_w17_override_for_test(int mode);
int qwen4_gdn_w17_mode_for_test() noexcept;
uint64_t qwen4_gdn_w17_prep_launches_for_test();
uint64_t qwen4_gdn_w17_scan_launches_for_test();
void qwen4_gdn_reset_w17_launches_for_test();

void gdn_set_w17_override_for_test(int mode) {
    g_gdn_w17_override.store(mode < 0 ? -1 : (mode > 3 ? 1 : mode), std::memory_order_relaxed);
}

int qwen4_gdn_w17_mode_for_test() noexcept { return gdn_w17_mode(false); }

uint64_t qwen4_gdn_w17_prep_launches_for_test() { return g_gdn_w17_prep_launches.load(std::memory_order_relaxed); }

uint64_t qwen4_gdn_w17_scan_launches_for_test() { return g_gdn_w17_scan_launches.load(std::memory_order_relaxed); }

void qwen4_gdn_reset_w17_launches_for_test() {
    g_gdn_w17_prep_launches.store(0u, std::memory_order_relaxed);
    g_gdn_w17_scan_launches.store(0u, std::memory_order_relaxed);
}

// ==== [P20-W3] MAGNETO_Q4_GDN_PREP_WMMA_P20 / MAGNETO_Q4_GDN_SCAN_OPT_P20 ==================================================
//   prep: k_gdn_chunk_prep_p20<false> (mode 1, default) / <true> (mode 2, opt-in) in the k_gdn_chunk_prep_w10<true> slot (FAST_PREFILL
//         = 4 / 7 + W7 + W10_PREP; explicit PREP_W13 / W16 / W15 selections still win). "0" = the W10 / W17 kernels, untouched.
//   scan: k_gdn_chunk_scan<6, true, true, true, true> in the scan<6, true, true, true> slot (FAST_PREFILL=4 + W8 scan; explicit
//         SCAN_W12 / W16 / W15 selections still win). "0" = scan<6, true, true[, true]>, untouched.
// Env read once and cached (HipGraph-invariant). The env / default engages only on the unpinned production dispatch (no GDN stage
// test override, no W15 / W16 override or env selection, no W17 test override); a P20 test override > 0 forces the stage wherever
// its slot is reached (also on a pinned stage dispatch), 0 forces it off.
namespace {
std::atomic<int>      g_gdn_p20_prep_override{-1};
std::atomic<int>      g_gdn_p20_scan_override{-1};
std::atomic<uint64_t> g_gdn_p20_prep_launches{0};
std::atomic<uint64_t> g_gdn_p20_scan_launches{0};

// [P20 pruned] opt-in only ("1" = P_raw WMMA, "2" = L_raw + P_raw WMMA; default 0 = W17 legacy).
int gdn_p20_prep_env_mode() noexcept {
    static const int mode = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_PREP_WMMA_P20");
        if (e == nullptr || *e == '\0') return 0;
        const std::string_view s(e);
        if (s == "1") return 1;
        if (s == "2") return 2;
        return 0;
    }();
    return mode;
}

bool gdn_p20_scan_env_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_SCAN_OPT_P20");
        return e != nullptr && std::string_view(e) == "1";  // [P20 pruned] opt-in only ("1" enables)
    }();
    return enabled;
}

int gdn_p20_prep_mode(bool pinned) noexcept {
    const int ov = g_gdn_p20_prep_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov;
    return pinned ? 0 : gdn_p20_prep_env_mode();
}

bool gdn_p20_scan_on(bool pinned) noexcept {
    const int ov = g_gdn_p20_scan_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return !pinned && gdn_p20_scan_env_enabled();
}
}  // namespace

// Test hooks (declared in test_p20_w3_gqa_gdn.inc): prep -1 = env / default (mode 1 on the unpinned dispatch), 0 = off, 1 = P_raw
// WMMA, 2 = L_raw + P_raw WMMA (values > 2 -> 1); scan -1 = env / default (on), 0 = off, non-zero = on. Host-side only: must not
// flip while a graph of the prefill is alive. Counters: k_gdn_chunk_prep_p20 / scan<.., true> enqueues / captures (one per
// sub-chunk slice; replays are not counted).
void     qwen4_gdn_set_prep_wmma_p20_override_for_test(int mode);
void     qwen4_gdn_set_scan_opt_p20_override_for_test(int mode);
int      qwen4_gdn_p20_prep_mode_for_test() noexcept;
bool     qwen4_gdn_p20_scan_enabled_for_test() noexcept;
uint64_t qwen4_gdn_p20_prep_launches_for_test();
uint64_t qwen4_gdn_p20_scan_launches_for_test();
void     qwen4_gdn_reset_p20_launches_for_test();

void qwen4_gdn_set_prep_wmma_p20_override_for_test(int mode) {
    g_gdn_p20_prep_override.store(mode < 0 ? -1 : (mode > 2 ? 1 : mode), std::memory_order_relaxed);
}

void qwen4_gdn_set_scan_opt_p20_override_for_test(int mode) {
    g_gdn_p20_scan_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

int qwen4_gdn_p20_prep_mode_for_test() noexcept { return gdn_p20_prep_mode(false); }

bool qwen4_gdn_p20_scan_enabled_for_test() noexcept { return gdn_p20_scan_on(false); }

uint64_t qwen4_gdn_p20_prep_launches_for_test() { return g_gdn_p20_prep_launches.load(std::memory_order_relaxed); }

uint64_t qwen4_gdn_p20_scan_launches_for_test() { return g_gdn_p20_scan_launches.load(std::memory_order_relaxed); }

void qwen4_gdn_reset_p20_launches_for_test() {
    g_gdn_p20_prep_launches.store(0u, std::memory_order_relaxed);
    g_gdn_p20_scan_launches.store(0u, std::memory_order_relaxed);
}
// ==== [P20-W3] end of GDN prefill knobs ===================================================================================

// [P16-W15] Test hooks (MAGNETO_Q4_GDN_W15), declared in test_p16_w15_gqa_gdn.inc (the project header is not touched):
// gdn_set_w15_override_for_test: -1 restores the env / default (1, unpinned dispatch only), 0 off, 1 prep + scan, 2 prep only,
// 3 scan only (values > 3 force 1). Host-side only: must not flip while a graph of the prefill is alive. The launch counters count
// k_gdn_chunk_prep_w15 / k_gdn_chunk_scan_w15 launches at enqueue / capture time (not on replay; one per sub-chunk slice).
void     gdn_set_w15_override_for_test(int mode);
int      qwen4_gdn_w15_mode_for_test() noexcept;
uint64_t qwen4_gdn_w15_prep_launches_for_test();
uint64_t qwen4_gdn_w15_scan_launches_for_test();
void     qwen4_gdn_reset_w15_launches_for_test();

void gdn_set_w15_override_for_test(int mode) {
    g_gdn_w15_override.store(mode < 0 ? -1 : (mode > 3 ? 1 : mode), std::memory_order_relaxed);
}

int qwen4_gdn_w15_mode_for_test() noexcept { return gdn_w15_mode(false); }

uint64_t qwen4_gdn_w15_prep_launches_for_test() { return g_gdn_w15_prep_launches.load(std::memory_order_relaxed); }

uint64_t qwen4_gdn_w15_scan_launches_for_test() { return g_gdn_w15_scan_launches.load(std::memory_order_relaxed); }

// [P16-W16] Test hooks (MAGNETO_Q4_GDN_W16), declared in test_p16_w16_gqa_gdn.inc (the project header not touched):
// gdn_set_w16_override_for_test: -1 restores env / default (1, unpinned dispatch only), 0 off, 1 prep + scan, 2 prep only, 3 scan
// only. qwen4_gdn_w16_mode_for_test: mode in effect on the unpinned dispatch. Launch counters: k_gdn_chunk_prep_w16 /
// k_gdn_chunk_scan<7u, true, true> (W16 slot) launches at enqueue / capture time (not on replay; one per sub-chunk slice).
void gdn_set_w16_override_for_test(int mode);
int qwen4_gdn_w16_mode_for_test() noexcept;
uint64_t qwen4_gdn_w16_prep_launches_for_test();
uint64_t qwen4_gdn_w16_scan_launches_for_test();
void qwen4_gdn_reset_w16_launches_for_test();

void gdn_set_w16_override_for_test(int mode) {
    g_gdn_w16_override.store(mode < 0 ? -1 : (mode > 3 ? 1 : mode), std::memory_order_relaxed);
}

int qwen4_gdn_w16_mode_for_test() noexcept { return gdn_w16_mode(false); }

uint64_t qwen4_gdn_w16_prep_launches_for_test() { return g_gdn_w16_prep_launches.load(std::memory_order_relaxed); }

uint64_t qwen4_gdn_w16_scan_launches_for_test() { return g_gdn_w16_scan_launches.load(std::memory_order_relaxed); }

void qwen4_gdn_reset_w16_launches_for_test() {
    g_gdn_w16_prep_launches.store(0u, std::memory_order_relaxed);
    g_gdn_w16_scan_launches.store(0u, std::memory_order_relaxed);
}

void qwen4_gdn_reset_w15_launches_for_test() {
    g_gdn_w15_prep_launches.store(0u, std::memory_order_relaxed);
    g_gdn_w15_scan_launches.store(0u, std::memory_order_relaxed);
}

void gdn_wmma_set_fp16_override_for_test(int mode) {
    g_gdn_fp16_override.store(mode, std::memory_order_relaxed);
}

void gdn_wmma_set_subchunk_override_for_test(int tokens) {
    g_gdn_subchunk_override.store(tokens, std::memory_order_relaxed);
}

// [P19-W2] Test hooks (MAGNETO_Q4_GDN_SUBCHUNK_P19), declared in qwen4_kernels.hpp:
// -1 restores the env / default (on), 0 forces off (512 default), any other value forces on (1024 default).
void qwen4_gdn_set_subchunk_p19_override_for_test(int mode) {
    g_gdn_subchunk_p19_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

uint32_t qwen4_gdn_prefill_subchunk_for_test() noexcept { return gdn_prefill_subchunk_tokens(); }

void gdn_wmma_set_fp16_rc_override_for_test(int mode) {
    g_gdn_fp16_rc_override.store(mode, std::memory_order_relaxed);
}

// Test hook (MAGNETO_Q4_GDN_FAST_PREFILL): accepts 0..7 (values > 7 clamp to 7), -1 restores the env / default (4).
void gdn_wmma_set_fast_prefill_override_for_test(int mode) {
    g_gdn_fast_prefill_override.store(mode, std::memory_order_relaxed);
}

// [P16-W8] Test hooks (MAGNETO_Q4_GDN_W8_OPT), declared in test_p15_w3.inc (the project header is not touched by this wave).
// qwen4_gdn_set_w8_opt_override_for_test: -1 restores the env / default (2), 0 off, 1 prep + scan, 2 scan only, 3 prep only
// (any other value forces 2). qwen4_gdn_w8_opt_mode_for_test returns the mode in effect (env / default / override).
void qwen4_gdn_set_w8_opt_override_for_test(int mode);
int  qwen4_gdn_w8_opt_mode_for_test() noexcept;

void qwen4_gdn_set_w8_opt_override_for_test(int mode) {
    g_gdn_w8_opt_override.store(mode < 0 ? -1 : (mode > 3 ? 2 : mode), std::memory_order_relaxed);
}

int qwen4_gdn_w8_opt_mode_for_test() noexcept { return gdn_w8_opt_mode(); }

// [P16-W10] Test hook (MAGNETO_Q4_GDN_W10_PREP): -1 restores the env / default (on), 0 forces off, any other value forces on.
void qwen4_gdn_set_w10_prep_override_for_test(int mode);

void qwen4_gdn_set_w10_prep_override_for_test(int mode) {
    g_gdn_w10_prep_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

// [P16-W9] Test hook (MAGNETO_Q4_GDN_W9_PREP), declared in test_p15_w3.inc: -1 restores the env / default (0), 0 forces off,
// any other value forces on (the W7 convention).
void qwen4_gdn_set_w9_prep_override_for_test(int mode);

void qwen4_gdn_set_w9_prep_override_for_test(int mode) {
    g_gdn_w9_prep_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

// [P16-W7] Test hook (MAGNETO_Q4_GDN_W7_OPT): -1 restores the env / default (1), 0 forces off, any other value forces on.
void gdn_wmma_set_w7_opt_override_for_test(int mode) {
    g_gdn_w7_opt_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

// ==== [P22-W4] MAGNETO_Q4_GDN_SCAN_P22 (default 1; "0" disables): slice span (Lever a) + P22 prep / scan kernels (Lever b) ====
// See qwen4_gdn.hpp for the policy and the mode table. The slice plan is host-side only; the P22 kernels (k_gdn_chunk_prep_p22_pair,
// k_gdn_chunk_scan<6, true, true, true, false, true>) are 0-bit-diff variants of the W17 slot kernels. Slices start on multiples
// of 64 tokens, hence o and the final S are bit-identical to P22 = 0. The env is read once and cached (HipGraph-invariant: the
// plan / kernel choice is fixed by host shapes and baked into a captured graph); the test override wins. Counters are host atomics
// bumped once per enqueue (a capture counts once, graph replays never touch them; no device counter -> no state across replays).
namespace {
static_assert((2u * kD + kC) * 4u == kQ4GdnP22BytesPerTokenHead, "P22: per-(token, v-head) F32 W / U / P bytes");

std::atomic<int>      g_gdn_p22_override{-1};
std::atomic<uint64_t> g_gdn_p22_prep_launches{0};
std::atomic<uint64_t> g_gdn_p22_scan_launches{0};
std::atomic<uint64_t> g_gdn_p22_prep_kernel_launches{0};
std::atomic<uint64_t> g_gdn_p22_scan_kernel_launches{0};
std::atomic<uint64_t> g_gdn_p22_engaged{0};
std::atomic<uint32_t> g_gdn_p22_last_slice{0};

int gdn_p22_env_mode() noexcept {
    static const int mode = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_SCAN_P22");
        if (e == nullptr || *e == '\0') return kQ4GdnP22ModeOff;
        char*           end = nullptr;
        const long long v   = std::strtoll(e, &end, 10);
        if (end == e) return kQ4GdnP22ModeOff;  // non-numeric: default
        return gdn_p22_norm_mode(v);
    }();
    return mode;
}

int gdn_p22_mode() noexcept {
    const int ov = g_gdn_p22_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov;  // stored normalized
    return gdn_p22_env_mode();
}

// Max slice span for nv v-heads; 0 = no P22 slice policy.
uint32_t gdn_p22_span(uint32_t nv) noexcept { return gdn_p22_mode_span(gdn_p22_mode(), nv); }
}  // namespace

// ==== [P23] MAGNETO_Q4_PF_GDN_P23 (opt-in `=1`, pruned default `0` after -104..-272 tok/s prefill A/B regression) ====================
namespace {
std::atomic<int>      g_gdn_pf_p23_override{-1};
std::atomic<uint64_t> g_gdn_pf_p23_prep_launches{0};

bool gdn_pf_p23_env_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_PF_GDN_P23");
        return e != nullptr && e[0] != '\0' && std::string_view(e) != "0";
    }();
    return enabled;
}
}  // namespace

void qwen4_gdn_set_pf_p23_override_for_test(int mode) {
    g_gdn_pf_p23_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}
int      qwen4_gdn_get_pf_p23_override_for_test() noexcept { return g_gdn_pf_p23_override.load(std::memory_order_relaxed); }
bool     qwen4_gdn_pf_p23_env_enabled_for_test() noexcept { return gdn_pf_p23_env_enabled(); }
uint64_t qwen4_gdn_pf_p23_prep_launches_for_test() noexcept {
    return g_gdn_pf_p23_prep_launches.load(std::memory_order_relaxed);
}
void qwen4_gdn_reset_pf_p23_launches_for_test() noexcept { g_gdn_pf_p23_prep_launches.store(0u, std::memory_order_relaxed); }

// ==== [P27] MAGNETO_Q4_PF_GDN_P27 (default 1; exactly "0" disables): k_gdn_chunk_prep_p27 in the w10<true> (W17) prep slot ==========
// See the kernel header (21,504 B LDS => 3 blocks / WGP instead of 2; W / U / P 0-bit vs w10<true>). Env read once and cached
// (HipGraph-invariant); the test override wins. Env / default only on the unpinned production dispatch (P23's conditions: no stage /
// W15 / W16 / W17 / P20 test override, no P22 override) and with no P23 override; an explicit P27 override (> 0) decides wherever the
// w10<true> launch is reached (an explicitly enabled P22 / P23 pair prep keeps precedence: P27 replaces only k_gdn_chunk_prep_w10<true>).
namespace {
std::atomic<int>      g_gdn_pf_p27_override{-1};
std::atomic<uint64_t> g_gdn_pf_p27_prep_launches{0};

// ==== [P27] MAGNETO_Q4_PF_GDN_P27 (opt-in default 0; pruned Gate 1A; non-empty != "0" enables) ============================
bool gdn_pf_p27_env_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_PF_GDN_P27");
        return e != nullptr && e[0] != '\0' && std::string_view(e) != "0";
    }();
    return enabled;
}
}  // namespace

void qwen4_gdn_set_pf_p27_override_for_test(int mode) {
    g_gdn_pf_p27_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}
int      qwen4_gdn_get_pf_p27_override_for_test() noexcept { return g_gdn_pf_p27_override.load(std::memory_order_relaxed); }
bool     qwen4_gdn_pf_p27_env_enabled_for_test() noexcept { return gdn_pf_p27_env_enabled(); }
uint64_t qwen4_gdn_pf_p27_prep_launches_for_test() noexcept {
    return g_gdn_pf_p27_prep_launches.load(std::memory_order_relaxed);
}
void qwen4_gdn_reset_pf_p27_launches_for_test() noexcept { g_gdn_pf_p27_prep_launches.store(0u, std::memory_order_relaxed); }

// ==== [P30W2] MAGNETO_Q4_PF_GDN_BF16_P30W2 (default 1; exactly "0" disables): BF16 WMMA prep Step 1 + all-BF16 scan ==============
// k_gdn_chunk_prep_p30w2 replaces k_gdn_chunk_prep_w10<true> (P27 when explicitly forced keeps precedence) and
// k_gdn_chunk_scan<6, t, t, t, f, f, true> replaces scan<6, t, t, t> in the W17 slots (FAST_PREFILL = 4, the default). Env read once
// and cached (HipGraph-invariant); the test override wins. Env / default only where P27's env default could apply (unpinned
// production dispatch: no stage / W15 / W16 / W17 / P20 / P22 override, no P23 / P27 override). Override: -1 = env / default,
// 0 = off, 1 = prep + scan, 2 = prep only, 3 = scan only (other values > 0 -> 1). Counters: host atomics bumped once per enqueue
// (captures count once, replays never), one for each kernel.
namespace {
std::atomic<int>      g_gdn_pf_bf16_p30w2_override{-1};
std::atomic<uint64_t> g_gdn_pf_bf16_p30w2_prep_launches{0};
std::atomic<uint64_t> g_gdn_pf_bf16_p30w2_scan_launches{0};

bool gdn_pf_bf16_p30w2_env_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_PF_GDN_BF16_P30W2");
        return e != nullptr && e[0] != '\0' && e[0] != '0';  // [P30W2] pruned to opt-in default 0 (PF regression)
    }();
    return enabled;
}
}  // namespace

void qwen4_gdn_set_pf_bf16_p30w2_override_for_test(int mode) {
    const int norm = mode < 0 ? -1 : (mode == 0 ? 0 : ((mode == 2 || mode == 3) ? mode : 1));
    g_gdn_pf_bf16_p30w2_override.store(norm, std::memory_order_relaxed);
}
int qwen4_gdn_get_pf_bf16_p30w2_override_for_test() noexcept {
    return g_gdn_pf_bf16_p30w2_override.load(std::memory_order_relaxed);
}
bool qwen4_gdn_pf_bf16_p30w2_env_enabled_for_test() noexcept { return gdn_pf_bf16_p30w2_env_enabled(); }
uint64_t qwen4_gdn_pf_bf16_p30w2_prep_launches_for_test() noexcept {
    return g_gdn_pf_bf16_p30w2_prep_launches.load(std::memory_order_relaxed);
}
uint64_t qwen4_gdn_pf_bf16_p30w2_scan_launches_for_test() noexcept {
    return g_gdn_pf_bf16_p30w2_scan_launches.load(std::memory_order_relaxed);
}
void qwen4_gdn_reset_pf_bf16_p30w2_launches_for_test() noexcept {
    g_gdn_pf_bf16_p30w2_prep_launches.store(0u, std::memory_order_relaxed);
    g_gdn_pf_bf16_p30w2_scan_launches.store(0u, std::memory_order_relaxed);
}

// ==== [P31] MAGNETO_Q4_PF_GDN_P31 (default 1; exactly "0" disables): see qwen4_gdn_wmma.hpp ======================================
// W17 prep slot : k_gdn_chunk_prep_p20<false> (exact FP32 L_raw / A / W / U SIMT -- bit-identical to w10<true> -- with the output-only
//                 P_raw = Q K^T on the 3-term (hi, lo') FP16 WMMA: half of Step 1's SIMT FMAs / LDS loads per thread);
// W17 scan slot : k_gdn_chunk_scan<7, true, true, true> (scan<7, t, t> + the W17 full-chunk addressing): W S, v' = U - W S and the
//                 state update (k e^{..})^T v' stay wmma3 / exact F32 -> S bit-identical to scan<6, t, t, t>; the two OUTPUT-only
//                 products Q S and P v' run single-pass pow2-scaled FP16 WMMA (1 v_wmma per tile instead of wmma3's 3 for P v').
// Modes: 1 = prep + scan<7> (default), 2 = prep only (scan<6, t, t, t>: o differs from w10 only through P_raw), 3 = scan<7> only.
namespace {
std::atomic<int>      g_gdn_pf_p31_override{-1};
std::atomic<uint64_t> g_gdn_pf_p31_prep_launches{0};
std::atomic<uint64_t> g_gdn_pf_p31_scan_launches{0};

// unset / empty / "1" -> 1, "0" -> 0, "2" / "3" -> that mode, anything else -> 1. Read once.
int gdn_pf_p31_env_mode() noexcept {
    static const int mode = []() {
        // [P31 pruned] opt-in only (tatooine W1: modes 1 / 3 FP16 P v' KL21 0.0233 -> 0.0290); "1" / "2" / "3" select, else 0.
        const char* e = std::getenv("MAGNETO_Q4_PF_GDN_P31");
        if (e == nullptr || *e == '\0') return 0;
        const std::string_view s(e);
        if (s == "1") return 1;
        if (s == "2") return 2;
        if (s == "3") return 3;
        return 0;
    }();
    return mode;
}
}  // namespace

void qwen4_gdn_set_pf_p31_override_for_test(int mode) {
    const int norm = mode < 0 ? -1 : (mode == 0 ? 0 : ((mode == 2 || mode == 3) ? mode : 1));
    g_gdn_pf_p31_override.store(norm, std::memory_order_relaxed);
}
int qwen4_gdn_get_pf_p31_override_for_test() noexcept { return g_gdn_pf_p31_override.load(std::memory_order_relaxed); }
int qwen4_gdn_pf_p31_env_mode_for_test() noexcept { return gdn_pf_p31_env_mode(); }
uint64_t qwen4_gdn_pf_p31_prep_launches_for_test() noexcept { return g_gdn_pf_p31_prep_launches.load(std::memory_order_relaxed); }
uint64_t qwen4_gdn_pf_p31_scan_launches_for_test() noexcept { return g_gdn_pf_p31_scan_launches.load(std::memory_order_relaxed); }
void qwen4_gdn_reset_pf_p31_launches_for_test() noexcept {
    g_gdn_pf_p31_prep_launches.store(0u, std::memory_order_relaxed);
    g_gdn_pf_p31_scan_launches.store(0u, std::memory_order_relaxed);
}

// ==== [P31W2] MAGNETO_Q4_GDN_SCAN6_OPT_P31W2 / MAGNETO_Q4_GDN_PREP_P31W2 (both default 1; exactly "0" disables): see the header ====
namespace {
std::atomic<int>      g_gdn_scan6_opt_p31w2_override{-1};
std::atomic<uint64_t> g_gdn_scan6_opt_p31w2_launches{0};
std::atomic<int>      g_gdn_prep_p31w2_override{-1};
std::atomic<uint64_t> g_gdn_prep_p31w2_launches{0};

bool gdn_env_default_on(const char* name) noexcept {
    const char* e = std::getenv(name);
    return !(e != nullptr && std::string_view(e) == "0");
}
bool gdn_scan6_opt_p31w2_env_enabled() noexcept {
    static const bool on = gdn_env_default_on("MAGNETO_Q4_GDN_SCAN6_OPT_P31W2");
    return on;
}
bool gdn_scan6_opt_p31w2_env_forced() noexcept {
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_SCAN6_OPT_P31W2");
        return e != nullptr && std::string_view(e) == "1";
    }();
    return on;
}
bool gdn_prep_p31w2_env_enabled() noexcept {
    // [P31W2 pruned] opt-in default 0: +18 ms b16/1024 TTFT, -15 tok/s b16/128, prep_p20 212.2 vs w10 205.4 us on tatooine.
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_PREP_P31W2");
        return e != nullptr && std::string_view(e) == "1";
    }();
    return on;
}
}  // namespace

void qwen4_gdn_set_scan6_opt_p31w2_override_for_test(int mode) {
    g_gdn_scan6_opt_p31w2_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}
int  qwen4_gdn_get_scan6_opt_p31w2_override_for_test() noexcept {
    return g_gdn_scan6_opt_p31w2_override.load(std::memory_order_relaxed);
}
bool     qwen4_gdn_scan6_opt_p31w2_env_enabled_for_test() noexcept { return gdn_scan6_opt_p31w2_env_enabled(); }
uint64_t qwen4_gdn_scan6_opt_p31w2_launches_for_test() noexcept {
    return g_gdn_scan6_opt_p31w2_launches.load(std::memory_order_relaxed);
}
void qwen4_gdn_reset_scan6_opt_p31w2_launches_for_test() noexcept {
    g_gdn_scan6_opt_p31w2_launches.store(0u, std::memory_order_relaxed);
}
void qwen4_gdn_set_prep_p31w2_override_for_test(int mode) {
    g_gdn_prep_p31w2_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}
int      qwen4_gdn_get_prep_p31w2_override_for_test() noexcept { return g_gdn_prep_p31w2_override.load(std::memory_order_relaxed); }
bool     qwen4_gdn_prep_p31w2_env_enabled_for_test() noexcept { return gdn_prep_p31w2_env_enabled(); }
uint64_t qwen4_gdn_prep_p31w2_launches_for_test() noexcept { return g_gdn_prep_p31w2_launches.load(std::memory_order_relaxed); }
void     qwen4_gdn_reset_prep_p31w2_launches_for_test() noexcept { g_gdn_prep_p31w2_launches.store(0u, std::memory_order_relaxed); }

// Test hooks (declared in qwen4_gdn.hpp).
void qwen4_gdn_set_w10_opt_override_for_test(int mode) {
    g_q4_w10_gdn_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}
uint64_t qwen4_gdn_w10_engaged_for_test() noexcept { return g_q4_w10_gdn_engaged.load(std::memory_order_relaxed); }

void qwen4_gdn_set_scan_p22_override_for_test(int mode) {
    g_gdn_p22_override.store(mode < 0 ? -1 : gdn_p22_norm_mode(mode), std::memory_order_relaxed);
}

uint64_t qwen4_gdn_p22_prep_kernel_launches_for_test() noexcept {
    return g_gdn_p22_prep_kernel_launches.load(std::memory_order_relaxed);
}

uint64_t qwen4_gdn_p22_scan_kernel_launches_for_test() noexcept {
    return g_gdn_p22_scan_kernel_launches.load(std::memory_order_relaxed);
}

int qwen4_gdn_scan_p22_mode_for_test() noexcept { return gdn_p22_mode(); }

uint32_t qwen4_gdn_p22_span_for_test(uint32_t nv) noexcept { return gdn_p22_span(nv); }

uint64_t qwen4_gdn_p22_prep_launches_for_test() noexcept { return g_gdn_p22_prep_launches.load(std::memory_order_relaxed); }

uint64_t qwen4_gdn_p22_scan_launches_for_test() noexcept { return g_gdn_p22_scan_launches.load(std::memory_order_relaxed); }

uint64_t qwen4_gdn_p22_engaged_for_test() noexcept { return g_gdn_p22_engaged.load(std::memory_order_relaxed); }

uint32_t qwen4_gdn_p22_last_slice_tokens_for_test() noexcept { return g_gdn_p22_last_slice.load(std::memory_order_relaxed); }

void qwen4_gdn_reset_p22_launches_for_test() noexcept {
    g_gdn_p22_prep_launches.store(0u, std::memory_order_relaxed);
    g_gdn_p22_scan_launches.store(0u, std::memory_order_relaxed);
    g_gdn_p22_prep_kernel_launches.store(0u, std::memory_order_relaxed);
    g_gdn_p22_scan_kernel_launches.store(0u, std::memory_order_relaxed);
    g_gdn_p22_engaged.store(0u, std::memory_order_relaxed);
    g_gdn_p22_last_slice.store(0u, std::memory_order_relaxed);
}

Status launch_gdn_chunk64_prefill(HipStream& stream, const Q4Batch& batch, const GdnDims& dims,
                                  const DeviceView& q, const DeviceView& k, const DeviceView& v,
                                  const DeviceView& beta, const DeviceView& g,
                                  const SlotStateView& state, const DeviceView& o_out,
                                  const DeviceView& workspace) {
    namespace gd = detail::gdn;
    if (batch.num_tokens == 0u) return Status::Ok();
    Status s = gd::check_dims(dims);
    if (!s.ok()) return s;
    s = gd::check_batch(batch);
    if (!s.ok()) return s;
    s = gd::check_qkvbg(batch, dims, q, k, v, beta, g);
    if (!s.ok()) return s;
    const uint32_t nv = dims.num_v_heads;
    s = gd::check_state(state, uint64_t(nv) * kD * kD * 4u);
    if (!s.ok()) return s;
    if (!gd::fits(o_out, uint64_t(batch.num_tokens) * dims.v_dim() * 2u)) return gd::bad("o_out too small");
    if (!gd::fits(workspace, gdn_chunk64_workspace_bytes(batch.num_tokens, dims)) || !gd::aligned16(workspace)) {
        return gd::bad("chunk64 workspace too small / unaligned");
    }
    const auto  st = static_cast<hipStream_t>(stream.native_handle());
    const auto* cu = static_cast<const int32_t*>(batch.cu_seqlens.dev_ptr);
    const auto* qp = static_cast<const float*>(q.dev_ptr);
    const auto* kp = static_cast<const float*>(k.dev_ptr);
    const auto* vp = static_cast<const float*>(v.dev_ptr);
    const auto* bp = static_cast<const float*>(beta.dev_ptr);
    const auto* gp = static_cast<const float*>(g.dev_ptr);
    const int   fp16_mode = gdn_fp16_wmma_mode();
    const int   fp16_rc   = gdn_fp16_rc_mode();
    // Any explicit legacy selection (FP16 / FP16_RC / PREP_OPT=0 / PREP_WMMA*_P=1, env or test override) keeps its
    // exact legacy kernels; MAGNETO_Q4_GDN_FAST_PREFILL only chooses when none is set.
    const bool legacy_sel = fp16_rc != 0 || fp16_mode != 0 || !gdn_prep_opt_enabled() || gdn_prep_wmma_lp_enabled() ||
                            gdn_prep_wmma_p_enabled() || gdn_prep_wmma3_p_enabled();
    const int fast = legacy_sel ? 0 : gdn_fast_prefill_mode();
    // [P16-W15] MAGNETO_Q4_GDN_W15 mode of this launch (env / default only on the unpinned dispatch, see gdn_w15_mode).
    const bool w15_pinned = g_gdn_fast_prefill_override.load(std::memory_order_relaxed) >= 0 ||
                            g_gdn_w7_opt_override.load(std::memory_order_relaxed) >= 0 ||
                            g_gdn_w8_opt_override.load(std::memory_order_relaxed) >= 0 ||
                            g_gdn_w9_prep_override.load(std::memory_order_relaxed) >= 0 ||
                            g_gdn_w10_prep_override.load(std::memory_order_relaxed) >= 0 ||
                            g_gdn_prep_w13_override.load(std::memory_order_relaxed) >= 0 ||
                            g_gdn_scan_w12_override.load(std::memory_order_relaxed) >= 0;
    const int  w15_mode   = gdn_w15_mode(w15_pinned);
    const bool w15_prep   = w15_mode == 1 || w15_mode == 2;
    const bool w15_scan   = w15_mode == 1 || w15_mode == 3;
    // [P16-W16] MAGNETO_Q4_GDN_W16 mode of this launch: env / default only on the unpinned production dispatch (no stage test
    // override, no W15 override / env selection); an explicit W16 test override always wins (see gdn_w16_mode).
    const bool w16_pinned = w15_pinned || g_gdn_w15_override.load(std::memory_order_relaxed) >= 0 ||
                            gdn_w15_env_mode() != 0;
    const int  w16_mode   = gdn_w16_mode(w16_pinned);
    const bool w16_prep   = w16_mode == 1 || w16_mode == 2;
    const bool w16_scan   = w16_mode == 1 || w16_mode == 3;
    // [P17-W17] MAGNETO_Q4_GDN_W17 mode of this launch: env / default only on the unpinned production dispatch (no stage test
    // override, no W15 / W16 override or env selection); an explicit W17 test override always wins (see gdn_w17_mode).
    const bool w17_pinned = w16_pinned || g_gdn_w16_override.load(std::memory_order_relaxed) >= 0 ||
                            gdn_w16_env_mode() != 0;
    const int  w17_mode   = gdn_w17_mode(w17_pinned);
    const bool w17_prep   = w17_mode == 1 || w17_mode == 2;
    const bool w17_scan   = w17_mode == 1 || w17_mode == 3;
    // [P20-W3] MAGNETO_Q4_GDN_PREP_WMMA_P20 / SCAN_OPT_P20 of this launch: env / default only on the unpinned production dispatch
    // (W17's conditions + no W17 test override); a P20 test override always wins.
    const bool p20_pinned = w17_pinned || g_gdn_w17_override.load(std::memory_order_relaxed) >= 0;
    const int  p20_prep   = gdn_p20_prep_mode(p20_pinned);
    const bool p20_scan   = gdn_p20_scan_on(p20_pinned);
    // [P22-W4] MAGNETO_Q4_GDN_SCAN_P22 kernels (W17 slot): env / default only on the unpinned production dispatch (P20's conditions
    // + no P20 test override); an explicit P22 test override decides wherever the W17 slot is reached.
    const int  p22_mode = gdn_p22_mode();
    const bool p22_kern = g_gdn_p22_override.load(std::memory_order_relaxed) >= 0 ||
                          !(p20_pinned || g_gdn_p20_prep_override.load(std::memory_order_relaxed) >= 0 ||
                            g_gdn_p20_scan_override.load(std::memory_order_relaxed) >= 0);
    const bool p22_prep = p22_kern && gdn_p22_mode_has_prep(p22_mode);
    const bool p22_scan = p22_kern && gdn_p22_mode_has_scan(p22_mode);
    // [P23] MAGNETO_Q4_PF_GDN_P23 (qwen4_gdn.hpp): the P22 pair prep alone in the W17 prep slot. Env / default only on the unpinned
    // production dispatch (P20's conditions, no P20 test override) AND with no explicit P22 test override (the P22 suites pin their
    // reference kernels through it); an explicit P23 test override decides wherever the W17 prep slot is reached.
    const int  p23_ov       = g_gdn_pf_p23_override.load(std::memory_order_relaxed);
    const bool p23_unpinned = !(p20_pinned || g_gdn_p20_prep_override.load(std::memory_order_relaxed) >= 0 ||
                                g_gdn_p20_scan_override.load(std::memory_order_relaxed) >= 0) &&
                              g_gdn_p22_override.load(std::memory_order_relaxed) < 0;
    const bool p23_prep = p23_ov >= 0 ? (p23_ov != 0) : (p23_unpinned && gdn_pf_p23_env_enabled());
    // [P27] MAGNETO_Q4_PF_GDN_P27: k_gdn_chunk_prep_p27 (21 KiB LDS twin of w10<true>, 0-bit) in the w10<true> launch. Env / default only
    // where P23's env default could apply (unpinned dispatch, no P22 override) AND no P23 override; an explicit override decides.
    const int  p27_ov       = g_gdn_pf_p27_override.load(std::memory_order_relaxed);
    const bool p27_unpinned = p23_unpinned && p23_ov < 0;
    const bool p27_prep     = p27_ov >= 0 ? (p27_ov != 0) : (p27_unpinned && gdn_pf_p27_env_enabled());
    // [P30W2] MAGNETO_Q4_PF_GDN_BF16_P30W2: BF16 WMMA prep (w10<true> slot) + all-BF16 scan (scan<6, t, t, t> slot). Env / default only
    // where P27's env default could apply AND no P27 override; an explicit override decides (1 both, 2 prep only, 3 scan only).
    const int  p30_ov   = g_gdn_pf_bf16_p30w2_override.load(std::memory_order_relaxed);
    const bool p30_dflt = p27_unpinned && p27_ov < 0 && gdn_pf_bf16_p30w2_env_enabled();
    const bool p30_prep = p30_ov >= 0 ? (p30_ov == 1 || p30_ov == 2) : p30_dflt;
    const bool p30_scan = p30_ov >= 0 ? (p30_ov == 1 || p30_ov == 3) : p30_dflt;
    // [P31] MAGNETO_Q4_PF_GDN_P31: prep_p20<false> (W17 prep slot) + scan<7, t, t, t> (W17 scan slot). Env / default only where P30W2's
    // env default could apply AND P30W2 is neither overridden nor env-selected; an explicit override decides (1 both, 2 prep, 3 scan).
    // P30W2 (when selected) keeps precedence in both slots.
    const int  p31_ov   = g_gdn_pf_p31_override.load(std::memory_order_relaxed);
    const int  p31_mode = p31_ov >= 0 ? p31_ov
                                      : ((p27_unpinned && p27_ov < 0 && p30_ov < 0 && !gdn_pf_bf16_p30w2_env_enabled())
                                             ? gdn_pf_p31_env_mode()
                                             : 0);
    const bool p31_prep = p31_mode == 1 || p31_mode == 2;
    const bool p31_scan = p31_mode == 1 || p31_mode == 3;
    // [P31W2] MAGNETO_Q4_GDN_PREP_P31W2 (prep_p20<false> in the W17 prep slot) / MAGNETO_Q4_GDN_SCAN6_OPT_P31W2 (scan<6, t, t, t> with
    // the v-tile-major block order in the W17 scan slot). Env / default only where P31's env default could apply (unpinned
    // dispatch: no stage / W15 / W16 / W17 / P20 / P22 / P23 / P27 test override, no P30W2 override or env selection) AND no P31
    // override; an explicit P31W2 override decides wherever its slot is reached. P30W2 / P31 (when selected) keep precedence.
    const bool p31w2_unpinned = p27_unpinned && p27_ov < 0 && p30_ov < 0 && !gdn_pf_bf16_p30w2_env_enabled() && p31_ov < 0;
    const int  p31w2_prep_ov  = g_gdn_prep_p31w2_override.load(std::memory_order_relaxed);
    const int  p31w2_scan_ov  = g_gdn_scan6_opt_p31w2_override.load(std::memory_order_relaxed);
    const bool p31w2_prep     = p31w2_prep_ov >= 0 ? (p31w2_prep_ov != 0) : (p31w2_unpinned && gdn_prep_p31w2_env_enabled());
    // [P31W3] v-tile-major block order helps TP=2 (nv=16: -7.5 us) but regressed 1x (nv=32: +50..+54 tok/s slower).
    const bool p31w2_scan = p31w2_scan_ov >= 0
                                ? (p31w2_scan_ov != 0)
                                : (p31w2_unpinned && gdn_scan6_opt_p31w2_env_enabled() &&
                                   (nv <= 16u || gdn_scan6_opt_p31w2_env_forced()));
    // fast 1..3 use the compact scaled-FP16 W/U/P workspace; fast 0, 4, 5, 6 and 7 use the full F32 layout
    // (gdn_chunk64_workspace_bytes) (prep_opt<0> for 0 / 4 / 7, prep_opt<9> for 5 / 6).
    const bool compact = fast >= 1 && fast <= 3;

    // Compact (fast 1..3) pointers of a slice holding `tokens` tokens at `base` (layout: gd::gdn_compact_layout).
    struct CompactPtrs {
        float *W, *U, *P, *Ws, *Us, *Ps;
    };
    auto compact_ptrs = [&](uint8_t* base, uint64_t tokens) {
        const gd::GdnCompactLayout l = gd::gdn_compact_layout(tokens * nv);
        return CompactPtrs{reinterpret_cast<float*>(base + l.w_h), reinterpret_cast<float*>(base + l.u_h),
                           reinterpret_cast<float*>(base + l.p_h), reinterpret_cast<float*>(base + l.w_s),
                           reinterpret_cast<float*>(base + l.u_s), reinterpret_cast<float*>(base + l.p_s)};
    };

    // One prep launch over `gx` chunk slots; W/U/P are sized for the launch's token range (tok_end == kNoSubChunk:
    // the whole batch, workspace row == global token). compact: W/U/P are the compact FP16 arrays + Ws/Us/Ps.
    // 2048-wave stall dodge (ROCm/TheRock#8634): the grid is (gx, nv) blocks of 8 waves; when gx * nv * 8 lands within
    // 64 waves of a multiple of 2048 the grid is padded by whole chunk slots (bounded: every step moves it by nv * 8
    // waves) and the padding blocks (blockIdx.x >= gx_real) exit at the top of k_gdn_chunk_prep_opt.
    // Pads `gx` chunk slots so a (gx, gy) grid of 8-wave blocks stays outside the stall windows (gy = grid.y rows).
    auto stall_pad_gx = [](uint32_t gx, uint32_t gy) {
        for (uint32_t it = 0u; it < 64u; ++it) {
            const uint64_t waves = uint64_t(gx) * gy * 8u;
            if (waves < 1984u) break;
            const uint64_t r     = waves % 2048u;
            if (r > 64u && r < 1984u) break;
            ++gx;
        }
        return gx;
    };
    auto launch_prep = [&](uint32_t gx, float* Wp, float* Up, float* Pp, float* Ws, float* Us, float* Ps, uint32_t tb,
                           uint32_t te) {
        g_gdn_p22_prep_launches.fetch_add(1u, std::memory_order_relaxed);  // [P22-W4] exactly one prep enqueue per call
        const uint32_t gx_real = gx;
        gx = stall_pad_gx(gx, nv);
        const dim3 grid(gx, nv);
        if (compact) {
            hipLaunchKernelGGL((k_gdn_chunk_prep_opt<8u>), grid, dim3(256), 0, st, qp, kp, vp, bp, gp, cu,
                               batch.num_seqs, nv, Wp, Up, Pp, tb, te, Ws, Us, Ps, gx_real);
            return;
        }
#define MAGNETO_Q4_PREP_OPT(MODE)                                                                                    \
    hipLaunchKernelGGL((k_gdn_chunk_prep_opt<MODE>), grid, dim3(256), 0, st, qp, kp, vp, bp, gp, cu, batch.num_seqs, nv, \
                       Wp, Up, Pp, tb, te, static_cast<float*>(nullptr), static_cast<float*>(nullptr),                \
                       static_cast<float*>(nullptr), gx_real)
        if (fast == 5 || fast == 6) {  // legacy_sel already forced fast = 0 when any legacy override / env is active
            MAGNETO_Q4_PREP_OPT(9u);
            return;
        }
        if (fp16_rc == 1) {
            MAGNETO_Q4_PREP_OPT(6u);
        } else if (fp16_rc == 2) {
            MAGNETO_Q4_PREP_OPT(7u);
        } else if (fp16_mode == 1 || fp16_mode == 4) {
            MAGNETO_Q4_PREP_OPT(4u);
        } else if (fp16_mode == 2) {
            MAGNETO_Q4_PREP_OPT(5u);
        } else if (gdn_prep_opt_enabled()) {
            if (gdn_prep_wmma_lp_enabled()) {
                MAGNETO_Q4_PREP_OPT(1u);
            } else if (gdn_prep_wmma_p_enabled()) {
                MAGNETO_Q4_PREP_OPT(2u);
            } else if (gdn_prep_wmma3_p_enabled()) {
                MAGNETO_Q4_PREP_OPT(3u);
            } else if ((fast == 4 || fast == 7) && gdn_w9_prep_enabled()) {  // [P16-W9] prep_step1_w3p (+ W7 V prefetch)
                if (gdn_w7_opt_enabled()) {
                    hipLaunchKernelGGL((k_gdn_chunk_prep_opt<11u, true>), grid, dim3(256), 0, st, qp, kp, vp, bp, gp, cu,
                                       batch.num_seqs, nv, Wp, Up, Pp, tb, te, static_cast<float*>(nullptr),
                                       static_cast<float*>(nullptr), static_cast<float*>(nullptr), gx_real);
                } else {
                    hipLaunchKernelGGL((k_gdn_chunk_prep_opt<11u, false>), grid, dim3(256), 0, st, qp, kp, vp, bp, gp, cu,
                                       batch.num_seqs, nv, Wp, Up, Pp, tb, te, static_cast<float*>(nullptr),
                                       static_cast<float*>(nullptr), static_cast<float*>(nullptr), gx_real);
                }
            } else if ((fast == 4 || fast == 7) && gdn_w8_prep_enabled()) {  // [P16-W8] exact FP32 L / A / W / U, (hi, lo) FP16 WMMA P (implies W7)
                hipLaunchKernelGGL((k_gdn_chunk_prep_opt<10u, true>), grid, dim3(256), 0, st, qp, kp, vp, bp, gp, cu,
                                   batch.num_seqs, nv, Wp, Up, Pp, tb, te, static_cast<float*>(nullptr),
                                   static_cast<float*>(nullptr), static_cast<float*>(nullptr), gx_real);
            } else if ((fast == 4 || fast == 7) && gdn_w7_opt_enabled()) {  // [P16-W7] FAST_PREFILL=4 / 7 prep (prep<0> + scan<6 / 7>)
                if (gdn_w10_prep_enabled()) {  // [P16-W10] exact-FP32, 32 KiB LDS, 0-bit-diff vs prep<0, true>
                    const uint32_t nk = dims.num_k_heads;
                    if (q4_gdn_prep_w13_enabled() && dims.qk_repeated_by_ratio && nk > 0u && nv == 2u * nk) {
                        // [P16-W13] one block per KV-head pair (grid.y = nk): stall padding recomputed for nk rows.
                        const dim3 pair_grid(stall_pad_gx(gx_real, nk), nk);
                        hipLaunchKernelGGL((k_gdn_chunk_prep_pair_w10<false>), pair_grid, dim3(256), 0, st, qp, kp, vp,
                                           bp, gp, cu, batch.num_seqs, nv, Wp, Up, Pp, tb, te, gx_real);
                    } else if (w16_prep) {  // [P16-W16] exact FP32 L / A / W / U (0-bit vs w10), FP16 WMMA P_raw; same grid / args / LDS as w10
                        hipLaunchKernelGGL(k_gdn_chunk_prep_w16, grid, dim3(256), 0, st, qp, kp, vp, bp, gp, cu,
                                           batch.num_seqs, nv, Wp, Up, Pp, tb, te, gx_real);
                        g_gdn_w16_prep_launches.fetch_add(1u, std::memory_order_relaxed);
                    } else if (w15_prep) {  // [P16-W15] FP16 (hi, lo) WMMA Step 1, same grid / args / LDS budget as w10
                        hipLaunchKernelGGL(k_gdn_chunk_prep_w15, grid, dim3(256), 0, st, qp, kp, vp, bp, gp, cu,
                                           batch.num_seqs, nv, Wp, Up, Pp, tb, te, gx_real);
                        g_gdn_w15_prep_launches.fetch_add(1u, std::memory_order_relaxed);
                    } else if (p20_prep != 0) {  // [P20-W3] 3-term FP16 WMMA P_raw (mode 2: + L_raw); same grid / args / LDS as w10
                        if (p20_prep == 2) {
                            hipLaunchKernelGGL(k_gdn_chunk_prep_p20<true>, grid, dim3(256), 0, st, qp, kp, vp, bp, gp, cu,
                                               batch.num_seqs, nv, Wp, Up, Pp, tb, te, gx_real);
                        } else {
                            hipLaunchKernelGGL(k_gdn_chunk_prep_p20<false>, grid, dim3(256), 0, st, qp, kp, vp, bp, gp, cu,
                                               batch.num_seqs, nv, Wp, Up, Pp, tb, te, gx_real);
                        }
                        g_gdn_p20_prep_launches.fetch_add(1u, std::memory_order_relaxed);
                    } else if (w17_prep) {  // [P17-W17] 0-bit-identical W / U / P (diag-only Am zeroing, early V tile)
                        // [P22-W4] KV-head pair variant (0-bit vs w10<true>) when q / k are pair-repeated and the launch has
                        // >= kQ4GdnP22PairMinBlocks pair blocks (real chunk slots of this launch x nk).
                        const uint32_t real_chunks =
                            te == kNoSubChunk ? (batch.num_tokens + kC - 1u) / kC
                                              : (std::min<uint32_t>(te, batch.num_tokens) - tb + kC - 1u) / kC;
                        // [P23] MAGNETO_Q4_PF_GDN_P23 engages the same 0-bit pair prep WITHOUT the P22 span / scan levers.
                        const bool pair_ok = dims.qk_repeated_by_ratio && nk > 0u && nv == 2u * nk &&
                                             gdn_p22_pair_fills_gpu(real_chunks, nk);
                        if (pair_ok && (p22_prep || p23_prep)) {
                            const dim3 pair_grid(stall_pad_gx(gx_real, nk), nk);
                            hipLaunchKernelGGL((k_gdn_chunk_prep_pair_w10<true>), pair_grid, dim3(256), 0, st, qp, kp,
                                               vp, bp, gp, cu, batch.num_seqs, nv, Wp, Up, Pp, tb, te, gx_real);
                            if (p22_prep) {
                                g_gdn_p22_prep_kernel_launches.fetch_add(1u, std::memory_order_relaxed);
                            } else {
                                g_gdn_pf_p23_prep_launches.fetch_add(1u, std::memory_order_relaxed);
                            }
                        } else if (p30_prep) {  // [P30W2] same grid / args / workspace as w10<true>; BF16 WMMA Step 1, 21,504 B LDS
                            hipLaunchKernelGGL(k_gdn_chunk_prep_p30w2, grid, dim3(256), 0, st, qp, kp, vp, bp, gp, cu,
                                               batch.num_seqs, nv, Wp, Up, Pp, tb, te, gx_real);
                            g_gdn_pf_bf16_p30w2_prep_launches.fetch_add(1u, std::memory_order_relaxed);
                        } else if (p31_prep) {  // [P31] same grid / args / F32 workspace as w10<true>; A / W / U bit-identical
                            hipLaunchKernelGGL(k_gdn_chunk_prep_p20<false>, grid, dim3(256), 0, st, qp, kp, vp, bp, gp, cu,
                                               batch.num_seqs, nv, Wp, Up, Pp, tb, te, gx_real);
                            g_gdn_pf_p31_prep_launches.fetch_add(1u, std::memory_order_relaxed);
                        } else if (p31w2_prep) {  // [P31W2] the same kernel as P31 mode 2 behind its own gate (A / W / U 0-bit vs w10)
                            hipLaunchKernelGGL(k_gdn_chunk_prep_p20<false>, grid, dim3(256), 0, st, qp, kp, vp, bp, gp, cu,
                                               batch.num_seqs, nv, Wp, Up, Pp, tb, te, gx_real);
                            g_gdn_prep_p31w2_launches.fetch_add(1u, std::memory_order_relaxed);
                        } else if (p27_prep) {  // [P27] same grid / args as w10<true>, 21,504 B LDS (3 blocks / WGP)
                            hipLaunchKernelGGL(k_gdn_chunk_prep_p27, grid, dim3(256), 0, st, qp, kp, vp, bp, gp, cu,
                                               batch.num_seqs, nv, Wp, Up, Pp, tb, te, gx_real);
                            g_gdn_pf_p27_prep_launches.fetch_add(1u, std::memory_order_relaxed);
                        } else {
                            hipLaunchKernelGGL(k_gdn_chunk_prep_w10<true>, grid, dim3(256), 0, st, qp, kp, vp, bp, gp, cu,
                                               batch.num_seqs, nv, Wp, Up, Pp, tb, te, gx_real);
                        }
                        g_gdn_w17_prep_launches.fetch_add(1u, std::memory_order_relaxed);
                    } else {
                        hipLaunchKernelGGL(k_gdn_chunk_prep_w10<false>, grid, dim3(256), 0, st, qp, kp, vp, bp, gp, cu,
                                           batch.num_seqs, nv, Wp, Up, Pp, tb, te, gx_real);
                    }
                } else {
                    hipLaunchKernelGGL((k_gdn_chunk_prep_opt<0u, true>), grid, dim3(256), 0, st, qp, kp, vp, bp, gp, cu,
                                       batch.num_seqs, nv, Wp, Up, Pp, tb, te, static_cast<float*>(nullptr),
                                       static_cast<float*>(nullptr), static_cast<float*>(nullptr), gx_real);
                }
            } else {
                MAGNETO_Q4_PREP_OPT(0u);
            }
        } else {
            hipLaunchKernelGGL(k_gdn_chunk_prep, grid, dim3(256), 0, st, qp, kp, vp, bp, gp, cu, batch.num_seqs, nv,
                               Wp, Up, Pp, tb, te);
        }
#undef MAGNETO_Q4_PREP_OPT
    };

    // Waves per grid.y row must not be a multiple of 2048 (TP=1: 32*8 blocks * 8 waves = 2048): add one padding
    // block (h == nv) that exits at the top of the kernel.
    uint32_t gx2 = nv * kScanTile;
    if (((uint64_t(gx2) * 8u) & 2047u) == 0u) ++gx2;
    const uint32_t gy = detail::moe_grid_avoid_stall(gx2, batch.num_seqs, 8u);
    auto launch_scan = [&](const float* Wp, const float* Up, const float* Pp, const float* Ws, const float* Us,
                           const float* Ps, float* carry, uint32_t tb, uint32_t te) {
        g_gdn_p22_scan_launches.fetch_add(1u, std::memory_order_relaxed);  // [P22-W4] exactly one scan enqueue per call
        const dim3 grid(gx2, gy);
        float*     sbase   = static_cast<float*>(state.base.dev_ptr);
        const auto sstride = state.stride_bytes / 4u;
        const auto* sinp   = static_cast<const int32_t*>(batch.seq_state_in.dev_ptr);
        const auto* tout   = static_cast<const int32_t*>(batch.tok_state_out.dev_ptr);
        auto*       op     = static_cast<uint16_t*>(o_out.dev_ptr);
        if (fast == 4 || fast == 5) {  // exact F32 W / U / P operands (no scales); sub-chunk carry as in scan<0>
            if (fast == 4 && gdn_w8_scan_enabled() && q4_gdn_scan_w12_enabled()) {  // [P16-W12] 0-bit-diff, 2 blocks / CU
                hipLaunchKernelGGL(k_gdn_chunk_scan_w12, grid, dim3(256), 0, st, qp, kp, gp, Wp, Up, Pp, sbase, sstride,
                                   cu, sinp, tout, op, batch.num_seqs, nv, carry, tb, te);
            } else if (fast == 4 && w16_scan) {  // [P16-W16] scan<7, true, true>: S bit-identical to scan<6, true, true>, FP16 Q S / P v'
                hipLaunchKernelGGL((k_gdn_chunk_scan<7u, true, true>), grid, dim3(256), 0, st, qp, kp, gp, Wp, Up, Pp, sbase,
                                   sstride, cu, sinp, tout, op, batch.num_seqs, nv, carry, tb, te,
                                   static_cast<const float*>(nullptr), static_cast<const float*>(nullptr),
                                   static_cast<const float*>(nullptr));
                g_gdn_w16_scan_launches.fetch_add(1u, std::memory_order_relaxed);
            } else if (fast == 4 && gdn_w8_scan_enabled() && w15_scan) {  // [P16-W15] cross-chunk X prefetch, 0-bit-diff
                hipLaunchKernelGGL(k_gdn_chunk_scan_w15, grid, dim3(256), 0, st, qp, kp, gp, Wp, Up, Pp, sbase, sstride,
                                   cu, sinp, tout, op, batch.num_seqs, nv, carry, tb, te);
                g_gdn_w15_scan_launches.fetch_add(1u, std::memory_order_relaxed);
            } else if (fast == 4 && gdn_w8_scan_enabled() && p20_scan) {  // [P20-W3] scan<6, t, t, t> + next-chunk L2 warm-up (0-bit)
                hipLaunchKernelGGL((k_gdn_chunk_scan<6u, true, true, true, true>), grid, dim3(256), 0, st, qp, kp, gp, Wp, Up,
                                   Pp, sbase, sstride, cu, sinp, tout, op, batch.num_seqs, nv, carry, tb, te,
                                   static_cast<const float*>(nullptr), static_cast<const float*>(nullptr),
                                   static_cast<const float*>(nullptr));
                g_gdn_p20_scan_launches.fetch_add(1u, std::memory_order_relaxed);
            } else if (fast == 4 && gdn_w8_scan_enabled() && w17_scan) {  // [P17-W17] scan<6, true, true> + full-chunk addressing
                if (p22_scan) {  // [P22-W4] single-read Q holder: o / S 0-bit vs scan<6, true, true, true>
                    hipLaunchKernelGGL((k_gdn_chunk_scan<6u, true, true, true, false, true>), grid, dim3(256), 0, st, qp, kp, gp,
                                       Wp, Up, Pp, sbase, sstride, cu, sinp, tout, op, batch.num_seqs, nv, carry, tb, te,
                                       static_cast<const float*>(nullptr), static_cast<const float*>(nullptr),
                                       static_cast<const float*>(nullptr));
                    g_gdn_p22_scan_kernel_launches.fetch_add(1u, std::memory_order_relaxed);
                } else if (p30_scan) {  // [P30W2] all-BF16 scan: Q S on wmma3 (S bit-identical to scan<6, t, t, t>)
                    hipLaunchKernelGGL((k_gdn_chunk_scan<6u, true, true, true, false, false, true>), grid, dim3(256), 0, st, qp,
                                       kp, gp, Wp, Up, Pp, sbase, sstride, cu, sinp, tout, op, batch.num_seqs, nv, carry, tb, te,
                                       static_cast<const float*>(nullptr), static_cast<const float*>(nullptr),
                                       static_cast<const float*>(nullptr));
                    g_gdn_pf_bf16_p30w2_scan_launches.fetch_add(1u, std::memory_order_relaxed);
                } else if (p31_scan) {  // [P31] scan<7, t, t, t>: S bit-identical to scan<6, t, t, t>, FP16 single-pass Q S / P v'
                    hipLaunchKernelGGL((k_gdn_chunk_scan<7u, true, true, true>), grid, dim3(256), 0, st, qp, kp, gp, Wp, Up,
                                       Pp, sbase, sstride, cu, sinp, tout, op, batch.num_seqs, nv, carry, tb, te,
                                       static_cast<const float*>(nullptr), static_cast<const float*>(nullptr),
                                       static_cast<const float*>(nullptr));
                    g_gdn_pf_p31_scan_launches.fetch_add(1u, std::memory_order_relaxed);
                } else if (p31w2_scan) {  // [P31W2] scan<6, t, t, t> with the v-tile-major block order (S / o 0-bit, same grid)
                    hipLaunchKernelGGL((k_gdn_chunk_scan<6u, true, true, true, false, false, false, true>), grid, dim3(256), 0, st,
                                       qp, kp, gp, Wp, Up, Pp, sbase, sstride, cu, sinp, tout, op, batch.num_seqs, nv, carry, tb,
                                       te, static_cast<const float*>(nullptr), static_cast<const float*>(nullptr),
                                       static_cast<const float*>(nullptr));
                    g_gdn_scan6_opt_p31w2_launches.fetch_add(1u, std::memory_order_relaxed);
                } else {
                    hipLaunchKernelGGL((k_gdn_chunk_scan<6u, true, true, true>), grid, dim3(256), 0, st, qp, kp, gp, Wp, Up,
                                       Pp, sbase, sstride, cu, sinp, tout, op, batch.num_seqs, nv, carry, tb, te,
                                       static_cast<const float*>(nullptr), static_cast<const float*>(nullptr),
                                       static_cast<const float*>(nullptr));
                }
                g_gdn_w17_scan_launches.fetch_add(1u, std::memory_order_relaxed);
            } else if (fast == 4 && gdn_w8_scan_enabled()) {  // [P16-W8] scan<6, true> with the lower-pressure holder (a) branch
                hipLaunchKernelGGL((k_gdn_chunk_scan<6u, true, true>), grid, dim3(256), 0, st, qp, kp, gp, Wp, Up, Pp, sbase,
                                   sstride, cu, sinp, tout, op, batch.num_seqs, nv, carry, tb, te,
                                   static_cast<const float*>(nullptr), static_cast<const float*>(nullptr),
                                   static_cast<const float*>(nullptr));
            } else if (fast == 4 && gdn_w7_opt_enabled()) {  // [P16-W7] bit-identical register / latency reshuffle (FAST_PREFILL=4 only)
                hipLaunchKernelGGL((k_gdn_chunk_scan<6u, true>), grid, dim3(256), 0, st, qp, kp, gp, Wp, Up, Pp, sbase,
                                   sstride, cu, sinp, tout, op, batch.num_seqs, nv, carry, tb, te,
                                   static_cast<const float*>(nullptr), static_cast<const float*>(nullptr),
                                   static_cast<const float*>(nullptr));
            } else {
                hipLaunchKernelGGL((k_gdn_chunk_scan<6u, false>), grid, dim3(256), 0, st, qp, kp, gp, Wp, Up, Pp, sbase,
                                   sstride, cu, sinp, tout, op, batch.num_seqs, nv, carry, tb, te,
                                   static_cast<const float*>(nullptr), static_cast<const float*>(nullptr),
                                   static_cast<const float*>(nullptr));
            }
            return;
        }
        if (fast == 7 && gdn_w8_scan_enabled()) {  // [P16-W9] scan<7, true, true> (S bit-identical to scan<6, true, true>)
            hipLaunchKernelGGL((k_gdn_chunk_scan<7u, true, true>), grid, dim3(256), 0, st, qp, kp, gp, Wp, Up, Pp, sbase,
                               sstride, cu, sinp, tout, op, batch.num_seqs, nv, carry, tb, te,
                               static_cast<const float*>(nullptr), static_cast<const float*>(nullptr),
                               static_cast<const float*>(nullptr));
            return;
        }
        if (fast == 7 && gdn_w7_opt_enabled()) {  // [P16-W9] scan<7, true>
            hipLaunchKernelGGL((k_gdn_chunk_scan<7u, true>), grid, dim3(256), 0, st, qp, kp, gp, Wp, Up, Pp, sbase, sstride,
                               cu, sinp, tout, op, batch.num_seqs, nv, carry, tb, te, static_cast<const float*>(nullptr),
                               static_cast<const float*>(nullptr), static_cast<const float*>(nullptr));
            return;
        }
        if (fast == 6 || fast == 7) {  // scan<6> + single-pass pow2-scaled FP16 P v' (same F32 workspace and sub-chunk carry)
            hipLaunchKernelGGL((k_gdn_chunk_scan<7u>), grid, dim3(256), 0, st, qp, kp, gp, Wp, Up, Pp, sbase, sstride, cu,
                               sinp, tout, op, batch.num_seqs, nv, carry, tb, te, static_cast<const float*>(nullptr),
                               static_cast<const float*>(nullptr), static_cast<const float*>(nullptr));
            return;
        }
        if (compact) {
#define MAGNETO_Q4_SCAN_FAST(MODE)                                                                                     \
    hipLaunchKernelGGL((k_gdn_chunk_scan<MODE>), grid, dim3(256), 0, st, qp, kp, gp, Wp, Up, Pp, sbase, sstride, cu, sinp, \
                       tout, op, batch.num_seqs, nv, carry, tb, te, Ws, Us, Ps)
            if (fast == 3) {
                MAGNETO_Q4_SCAN_FAST(5u);
            } else if (fast == 2) {
                MAGNETO_Q4_SCAN_FAST(4u);
            } else {
                MAGNETO_Q4_SCAN_FAST(3u);
            }
#undef MAGNETO_Q4_SCAN_FAST
            return;
        }
#define MAGNETO_Q4_SCAN(MODE)                                                                                          \
    hipLaunchKernelGGL((k_gdn_chunk_scan<MODE>), grid, dim3(256), 0, st, qp, kp, gp, Wp, Up, Pp, sbase, sstride, cu, sinp, \
                       tout, op, batch.num_seqs, nv, carry, tb, te)
        if (fp16_rc >= 1 && fp16_rc <= 3) {
            MAGNETO_Q4_SCAN(2u);
        } else if (fp16_mode == 1 || fp16_mode == 2 || fp16_mode == 3) {
            MAGNETO_Q4_SCAN(1u);
        } else {
            MAGNETO_Q4_SCAN(0u);
        }
#undef MAGNETO_Q4_SCAN
    };

    // Phase 10A-4: L2-hot sub-chunking. W + U + P is ~42 KB/token; at T >= ~1.6K it overflows the 64 MiB Infinity
    // Cache and prep -> scan round-trips DRAM. Process one sequence in sequential `sub`-token slices (prep, scan) so
    // the slice's W/U/P stay cache-resident; the scan carries S between slices in a [nv, 128, 128] FP32 buffer placed
    // right after the slice workspace (the check below proves it fits inside `workspace`). Normally not captured (T > sub
    // implies a long prefill); capture is still safe: the slice plan depends on host shapes only and every replay rewrites
    // the carry before reading it (2- and 4-slice capture / replay is covered by the [P22-W4] test).
    // fast 1..3: the slice uses the compact layout (<= rows * 652 + 45 B instead of rows * 1280 B); the carry starts
    // at the next 256 B boundary after the slice and `slice + carry <= workspace.size` is checked before any launch.
    auto* const    ws_base     = static_cast<uint8_t*>(workspace.dev_ptr);
    const uint64_t carry_bytes = uint64_t(nv) * kD * kD * sizeof(float);
    // Bytes of one slice of `tokens` tokens (the carry starts right after it).
    auto slice_ws_bytes = [&](uint32_t tokens) -> uint64_t {
        return compact ? q4_align256(gd::gdn_compact_layout(uint64_t(tokens) * nv).bytes)
                       : gdn_chunk64_workspace_bytes(tokens, dims);
    };
    uint32_t sub = gdn_prefill_subchunk_tokens();
    // [P22-W4] MAGNETO_Q4_GDN_SCAN_P22: where the P19 AUTO default (1024) would apply to a single sequence, use the byte-budgeted
    // balanced span instead (qwen4_gdn.hpp): T <= span -> one prep + one scan (un-sliced path, no carry); else ceil(T / span)
    // 64-aligned slices. The workspace check above already guarantees the un-sliced layout; a balanced slice + carry always fits
    // it as well for T > span >= 1024 (re-checked here; on a miss the P19 rule below decides as before). Explicit sizes win.
    bool p22_engaged = false;
    if (sub == 1024u && gdn_subchunk_is_auto() && batch.num_seqs == 1u) {
        const uint32_t span = gdn_p22_span(nv);
        if (span != 0u) {
            if (batch.num_tokens <= span) {
                sub         = 0u;
                p22_engaged = true;
            } else {
                const uint32_t sl = gdn_p22_slice_tokens(batch.num_tokens, span);
                if (workspace.size >= slice_ws_bytes(sl) + carry_bytes) {
                    sub         = sl;
                    p22_engaged = true;
                }
            }
        }
    }
    if (p22_engaged) g_gdn_p22_engaged.fetch_add(1u, std::memory_order_relaxed);
    // [P19-W2] the P19 default (1024) only applies while no explicit size is set; when the workspace cannot hold that slice + the
    // carry buffer, fall back to the pre-P19 512 default (never to the un-sliced path while 512 would still fit).
    if (!p22_engaged && sub == 1024u && gdn_subchunk_is_auto()) {
        if (workspace.size < slice_ws_bytes(sub) + carry_bytes) sub = 512u;
    }
    // [Q4-W10] TP = 2 (nv <= 16, ~20 KiB of F32 W / U / P per token): a 2048-token slice (~42 MiB) still fits the 64 MiB Infinity
    // Cache and halves the prep + scan launches. Slice boundaries never change numerics. Yields to an explicit P19 test override.
    if (!p22_engaged && sub == 1024u && gdn_subchunk_is_auto() && batch.num_seqs == 1u && q4_w10_gdn_opt_enabled() &&
        g_gdn_subchunk_p19_override.load(std::memory_order_relaxed) < 0 && nv <= kQ4W10GdnMaxVHeads && batch.num_tokens > 1024u &&
        (batch.num_tokens <= kQ4W10GdnSubchunk ||  // un-sliced: no carry buffer (full layout already checked above)
         workspace.size >= slice_ws_bytes(kQ4W10GdnSubchunk) + carry_bytes)) {
        sub = kQ4W10GdnSubchunk;
        g_q4_w10_gdn_engaged.fetch_add(1u, std::memory_order_relaxed);
    }
    if (sub >= 64u && batch.num_seqs == 1u && batch.num_tokens > sub) {
        const uint64_t sub_ws_bytes = slice_ws_bytes(sub);
        if (workspace.size >= sub_ws_bytes + carry_bytes) {
            g_gdn_p22_last_slice.store(sub, std::memory_order_relaxed);
            auto* W     = static_cast<float*>(workspace.dev_ptr);
            auto* carry = reinterpret_cast<float*>(ws_base + sub_ws_bytes);
            for (uint32_t tok_begin = 0u; tok_begin < batch.num_tokens; tok_begin += sub) {
                const uint32_t tok_end    = std::min<uint32_t>(batch.num_tokens, tok_begin + sub);
                const uint32_t sub_tokens = tok_end - tok_begin;
                // +1: cu[1] may be < num_tokens only on device, never more chunks than ceil(sub_tokens / kC) + 1.
                const uint32_t sub_chunks = (sub_tokens + kC - 1u) / kC + 1u;
                const uint32_t gxs        = detail::moe_grid_avoid_stall(nv, sub_chunks, 8u);
                if (compact) {  // sub_tokens <= sub: the slice layout fits in sub_ws_bytes
                    const CompactPtrs c = compact_ptrs(ws_base, sub_tokens);
                    launch_prep(gxs, c.W, c.U, c.P, c.Ws, c.Us, c.Ps, tok_begin, tok_end);
                    s = hip_err(hipGetLastError(), "launch_gdn_chunk64_prefill(prep subchunk)");
                    if (!s.ok()) return s;
                    launch_scan(c.W, c.U, c.P, c.Ws, c.Us, c.Ps, carry, tok_begin, tok_end);
                    s = hip_err(hipGetLastError(), "launch_gdn_chunk64_prefill(scan subchunk)");
                    if (!s.ok()) return s;
                    continue;
                }
                float*         U          = W + uint64_t(sub_tokens) * nv * kD;
                float*         P          = U + uint64_t(sub_tokens) * nv * kD;
                launch_prep(gxs, W, U, P, nullptr, nullptr, nullptr, tok_begin, tok_end);
                s = hip_err(hipGetLastError(), "launch_gdn_chunk64_prefill(prep subchunk)");
                if (!s.ok()) return s;
                launch_scan(W, U, P, nullptr, nullptr, nullptr, carry, tok_begin, tok_end);
                s = hip_err(hipGetLastError(), "launch_gdn_chunk64_prefill(scan subchunk)");
                if (!s.ok()) return s;
            }
            return Status::Ok();
        }
    }

    g_gdn_p22_last_slice.store(0u, std::memory_order_relaxed);  // [P22-W4] un-sliced: one prep + one scan
    const uint64_t T = batch.num_tokens;
    auto*          W = static_cast<float*>(workspace.dev_ptr);
    float*         U = W + T * nv * kD;
    float*         P = U + T * nv * kD;
    // Upper bound on the chunk count of ANY partition of T tokens into num_seqs sequences; extra blocks exit on device.
    const uint32_t max_chunks = (batch.num_tokens + kC - 1u) / kC + batch.num_seqs;
    if (compact) {
        // Always true when the gdn_chunk64_workspace_bytes check above passed (compact <= F32 layout); kept as a
        // hard guard so a future layout change can never overrun `workspace`.
        if (gd::gdn_compact_layout(T * nv).bytes > workspace.size) return gd::bad("compact chunk64 workspace too small");
        const CompactPtrs c = compact_ptrs(ws_base, T);
        launch_prep(detail::moe_grid_avoid_stall(nv, max_chunks, 8u), c.W, c.U, c.P, c.Ws, c.Us, c.Ps, 0u, kNoSubChunk);
        s = hip_err(hipGetLastError(), "launch_gdn_chunk64_prefill(prep)");
        if (!s.ok()) return s;
        launch_scan(c.W, c.U, c.P, c.Ws, c.Us, c.Ps, nullptr, 0u, kNoSubChunk);
        return hip_err(hipGetLastError(), "launch_gdn_chunk64_prefill(scan)");
    }
    launch_prep(detail::moe_grid_avoid_stall(nv, max_chunks, 8u), W, U, P, nullptr, nullptr, nullptr, 0u, kNoSubChunk);
    s = hip_err(hipGetLastError(), "launch_gdn_chunk64_prefill(prep)");
    if (!s.ok()) return s;
    launch_scan(W, U, P, nullptr, nullptr, nullptr, nullptr, 0u, kNoSubChunk);
    return hip_err(hipGetLastError(), "launch_gdn_chunk64_prefill(scan)");
}

} // namespace magneto::qwen4
