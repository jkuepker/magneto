#pragma once

// kernels/common.cuh — Shared gfx1201 (RDNA 4, wave32) IEEE-strict math helpers,
// zero-LUT bit-exact quantizers (P12_Lossless, NVFP4_G16, MXFP8_G32, FP8_PerRow),
// SiTU epilogue, UnionTable ABI, and host-callable kernel launcher declarations.
//
// Safe to include from both `.hip` device TUs (`__HIPCC__`) and pure C++20 host TUs
// (`src/kernels/moe_dispatch.cpp`) with ZERO `<hip/hip_runtime.h>` leakage into host `.cpp`.

#include "magneto/format.hpp"
#include "magneto/hip_ctx.hpp"
#include "magneto/kernels.hpp"
#include "magneto/types.hpp"

#include <cstdint>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <math.h>
#endif

namespace magneto {
namespace kernels {

// ============================================================================
// 1. Shared ABI Constants & POD Parameter Structs (Host + Device)
// ============================================================================
inline constexpr uint32_t kWaveSize         = 32u;
inline constexpr float    kInvSqrt5         = 0.44721359549995793928f; // exact IEEE FP32 5^-0.5
inline constexpr float    kScWiden          = 9.5367431640625e-7f;     // 2^-20
inline constexpr float    kScHnMargin       = 1.00048828125f;          // 1 + 2^-11
inline constexpr float    kScHnFloor        = 8.881784197001252e-16f;  // 2^-50
inline constexpr float    kScTAbs           = 1.262177448353619e-29f;  // 2^-96
inline constexpr float    kScMMax           = 1.2379400392853803e27f;  // 2^90
inline constexpr int32_t  kScNonFinite      = 0x7FFFFFFF;              // INT32_MAX
inline constexpr uint32_t kScGridTgs        = 64u;

// Inkling-default constants used by the dense GEMV / SiTU kernels (private to `core/kernels/`).
inline constexpr float    kNvfp4OuterDenom  = kDefaultNvfp4OuterDenom; // 2688.0f = 6 * 448
inline constexpr float    kMlpGateSoftcap   = 4.0f;
inline constexpr float    kMlpUpSoftcap     = 25.0f;
inline constexpr uint32_t kInProjMainRows   = 8192u; // q(3072) | gate(3072) | k(1024) | v(1024)

// Cross-lane MoE unique active expert union table ABI (shared with Router / WoPostNormRoute).
struct UnionTableHeader {
    uint32_t u_count;
    uint32_t num_rows;
    uint32_t pad[2];
};
static_assert(sizeof(UnionTableHeader) == 16, "UnionTableHeader must be 16 B");

struct UnionEntry {
    uint32_t expert_id;
    uint32_t row_mask;
    uint8_t  slot_for_row[16];
};
static_assert(sizeof(UnionEntry) == 24, "UnionEntry must be 24 B");

// Dense GEMV launch parameters (passed by value to HIP kernels).
struct DenseGemvParams {
    uint32_t num_rows;      // M
    uint32_t out_rows;      // N
    uint32_t in_cols;       // K
    uint32_t flags;         // bit0: fuse_gate, bit1: x_a16, bit2: w_a16, bit3: g_a16,
                            // bit4: amax_per_row, bit5: scale_per_row
    uint32_t cand_cap;      // >0 for HeadScreen candidate gather
    float    outer_denom;   // 2688.0f for NVFP4
};

// Stacked / Split InProj launch parameters.
struct InProjParams {
    uint32_t num_rows;       // R
    uint32_t in_cols;        // 2304
    uint32_t total_out_rows; // 8600 (local), 8664 (full), or 8192 (split main)
    uint32_t flags;          // bit0: is_full_layer, bit1: xq_a16, bit2: xk_a16, bit3: xv_a16,
                             // bit4: w_a16, bit5..6: amax_mode (0=scalar, 1=subtensor4, 2=per_row),
                             // bit7: scale_per_row
    float    outer_denom;    // 2688.0f
};

// MoE SIMT (decode/verify) parameters.
struct MoeSimtParams {
    uint32_t num_rows;       // R (1..16)
    uint32_t num_experts;    // 128
    uint32_t topk;           // 8
    uint32_t hidden_size;    // 2304
    uint32_t inter_size;     // 1152
    uint32_t pos0;           // Base position for TAIL=1 (overridden by StepParams if non-null)
    uint32_t ring_rows;      // Conv ring capacity (19 standard)
    uint32_t num_blocks;     // Current AttnRes block count
    uint32_t flags;          // bit0: fuse_tail, bit1: is_block_first, bit2: x_a16,
                             // bit3: w_a16, bit4: amax_pair, bit5: has_tree_conv,
                             // bit6: union_has_header
    float    outer_denom;    // 2688.0f
    float    gate_cap;       // 4.0f
    float    up_cap;         // 25.0f
    uint32_t tree_parent[4]; // 16 x int8_t packed parent indices for tree conv
};

// Avoid gfx1201 2048-wave dispatch stall (`ROCm/TheRock#8634`): keep total waves outside `2048*k +- 64`.
// Safe ONLY for kernels where excess `blockIdx.x` blocks early-exit cleanly (no fixed-grid atomics).
inline uint32_t avoid_2048_wave_stall(uint32_t grid_x, uint32_t grid_y, uint32_t block_threads) noexcept {
    if (grid_x == 0u || grid_y == 0u || block_threads == 0u) return grid_x;
    const uint32_t waves_per_blk = (block_threads + kWaveSize - 1u) / kWaveSize;
    const uint64_t stride_waves  = uint64_t(grid_y) * uint64_t(waves_per_blk);
    if (stride_waves == 0ULL) return grid_x;
    uint32_t gx = grid_x;
    for (uint32_t attempt = 0u; attempt < 16u; ++attempt) {
        const uint64_t total_waves = uint64_t(gx) * stride_waves;
        if (total_waves < 1984ULL) return gx;
        const uint64_t rem = total_waves & 2047ULL; // total_waves % 2048
        if (rem <= 64ULL || rem >= 1984ULL) {
            const uint64_t needed = (rem <= 64ULL) ? (65ULL - rem) : (2048ULL - rem + 65ULL);
            const uint64_t bump   = (needed + stride_waves - 1ULL) / stride_waves;
            gx += static_cast<uint32_t>(bump);
        } else {
            return gx;
        }
    }
    return gx;
}

// ============================================================================
// 2. HIP Device Bit-Exact Primitives (Compiled ONLY in `.hip` TUs)
// ============================================================================
#if defined(__HIPCC__)

__device__ __forceinline__ bool ink_isfinite(float x) {
    return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
}

__device__ __forceinline__ bool ink_isnan(float x) {
    return (__float_as_uint(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

__device__ __forceinline__ float bf2f(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

// Exact IEEE-754 round-to-nearest-even FP32 -> BF16 (handles +-0, ties-to-even, Inf, quiet NaN).
__device__ __forceinline__ uint16_t f2bf_rne(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float rA_f32(float v) {
    return bf2f(f2bf_rne(v));
}

__device__ __forceinline__ float bf_lo(uint32_t u) {
    return __uint_as_float(u << 16);
}

__device__ __forceinline__ float bf_hi(uint32_t u) {
    return __uint_as_float(u & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t bf_pack2(float lo, float hi) {
    return static_cast<uint32_t>(f2bf_rne(lo)) | (static_cast<uint32_t>(f2bf_rne(hi)) << 16);
}

// Safe 8-BF16 load supporting arbitrary 2-byte alignment cleanly.
__device__ __forceinline__ uint4 bf_load8(const uint16_t* ptr, bool aligned16) {
    if (aligned16) {
        return *reinterpret_cast<const uint4*>(ptr);
    }
    return make_uint4(
        static_cast<uint32_t>(ptr[0]) | (static_cast<uint32_t>(ptr[1]) << 16),
        static_cast<uint32_t>(ptr[2]) | (static_cast<uint32_t>(ptr[3]) << 16),
        static_cast<uint32_t>(ptr[4]) | (static_cast<uint32_t>(ptr[5]) << 16),
        static_cast<uint32_t>(ptr[6]) | (static_cast<uint32_t>(ptr[7]) << 16));
}

// Safe 8-byte & 16-byte raw byte loads.
__device__ __forceinline__ uint2 load_u2_bytes(const uint8_t* p, bool aligned8) {
    if (aligned8) {
        return *reinterpret_cast<const uint2*>(p);
    }
    const uint32_t w0 = static_cast<uint32_t>(p[0])
                      | (static_cast<uint32_t>(p[1]) << 8)
                      | (static_cast<uint32_t>(p[2]) << 16)
                      | (static_cast<uint32_t>(p[3]) << 24);
    const uint32_t w1 = static_cast<uint32_t>(p[4])
                      | (static_cast<uint32_t>(p[5]) << 8)
                      | (static_cast<uint32_t>(p[6]) << 16)
                      | (static_cast<uint32_t>(p[7]) << 24);
    return make_uint2(w0, w1);
}

__device__ __forceinline__ uint4 load_u4_bytes(const uint8_t* p, bool aligned16) {
    if (aligned16) {
        return *reinterpret_cast<const uint4*>(p);
    }
    const uint2 a = load_u2_bytes(p, false);
    const uint2 b = load_u2_bytes(p + 8, false);
    return make_uint4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ uint16_t load_u16_bytes(const uint8_t* p, bool aligned2) {
    if (aligned2) {
        return *reinterpret_cast<const uint16_t*>(p);
    }
    return static_cast<uint16_t>(static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8));
}

// ============================================================================
// 2b. Deterministic Wave32 Reductions (Strict rows_exact Tree)
// ============================================================================
__device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_xor(v, 1, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 16, 32);
    return v;
}

__device__ __forceinline__ float group16_sum(float v) {
    v += __shfl_xor(v, 1, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 8, 32);
    return v;
}

__device__ __forceinline__ float group8_sum(float v) {
    v += __shfl_xor(v, 1, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 4, 32);
    return v;
}

__device__ __forceinline__ float group4_sum(float v) {
    v += __shfl_xor(v, 1, 32);
    v += __shfl_xor(v, 2, 32);
    return v;
}

__device__ __forceinline__ uint32_t wave32_max_u32(uint32_t v) {
    uint32_t o = __shfl_xor(v, 1, 32);  if (o > v) v = o;
    o = __shfl_xor(v, 2, 32);           if (o > v) v = o;
    o = __shfl_xor(v, 4, 32);           if (o > v) v = o;
    o = __shfl_xor(v, 8, 32);           if (o > v) v = o;
    o = __shfl_xor(v, 16, 32);          if (o > v) v = o;
    return v;
}

__device__ __forceinline__ uint32_t wave32_or_u32(uint32_t v) {
    v |= __shfl_xor(v, 1, 32);
    v |= __shfl_xor(v, 2, 32);
    v |= __shfl_xor(v, 4, 32);
    v |= __shfl_xor(v, 8, 32);
    v |= __shfl_xor(v, 16, 32);
    return v;
}

__device__ __forceinline__ uint32_t wave32_sum_u32(uint32_t v) {
    v += __shfl_xor(v, 1, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 16, 32);
    return v;
}

__device__ __forceinline__ uint32_t wave32_excl_scan_u32(uint32_t v, uint32_t lane) {
    // Inclusive Hillis-Steele prefix scan via __shfl_up, then shift right by 1.
    uint32_t x = v;
    uint32_t n;
    n = __shfl_up(x, 1, 32);  if (lane >= 1u)  x += n;
    n = __shfl_up(x, 2, 32);  if (lane >= 2u)  x += n;
    n = __shfl_up(x, 4, 32);  if (lane >= 4u)  x += n;
    n = __shfl_up(x, 8, 32);  if (lane >= 8u)  x += n;
    n = __shfl_up(x, 16, 32); if (lane >= 16u) x += n;
    return x - v;
}

// ============================================================================
// 2c. Exact 8-Element BF16 FMA Chain (Shared by BF16 & P12 Twins -> 0-Bit Diff)
// ============================================================================
__device__ __forceinline__ float bf_dot8(uint4 w, uint4 x) {
    float a = bf_lo(w.x) * bf_lo(x.x);
    a = fmaf(bf_hi(w.x), bf_hi(x.x), a);
    a = fmaf(bf_lo(w.y), bf_lo(x.y), a);
    a = fmaf(bf_hi(w.y), bf_hi(x.y), a);
    a = fmaf(bf_lo(w.z), bf_lo(x.z), a);
    a = fmaf(bf_hi(w.z), bf_hi(x.z), a);
    a = fmaf(bf_lo(w.w), bf_lo(x.w), a);
    a = fmaf(bf_hi(w.w), bf_hi(x.w), a);
    return a;
}

__device__ __forceinline__ float bf_dot8_f4(float4 w0, float4 w1, float4 x0, float4 x1) {
    float a = w0.x * x0.x;
    a = fmaf(w0.y, x0.y, a);
    a = fmaf(w0.z, x0.z, a);
    a = fmaf(w0.w, x0.w, a);
    a = fmaf(w1.x, x1.x, a);
    a = fmaf(w1.y, x1.y, a);
    a = fmaf(w1.z, x1.z, a);
    a = fmaf(w1.w, x1.w, a);
    return a;
}

__device__ __forceinline__ float bf_dot8_decoded(float4 w0, float4 w1, uint4 x) {
    float a = w0.x * bf_lo(x.x);
    a = fmaf(w0.y, bf_hi(x.x), a);
    a = fmaf(w0.z, bf_lo(x.y), a);
    a = fmaf(w0.w, bf_hi(x.y), a);
    a = fmaf(w1.x, bf_lo(x.z), a);
    a = fmaf(w1.y, bf_hi(x.z), a);
    a = fmaf(w1.z, bf_lo(x.w), a);
    a = fmaf(w1.w, bf_hi(x.w), a);
    return a;
}

// ============================================================================
// 2d. Zero-LUT FTZ-Immune Bit-Exact Quantizers (NVFP4, E4M3FN, UE8M0)
// ============================================================================

// Exact converter ULP order: ((amax * 2688.0f) / denom) / 2688.0f (compiled IEEE-strict).
__device__ __forceinline__ float nv_global_scale(float amax, float denom = kNvfp4OuterDenom) {
    const float num = (amax * 2688.0f) / denom;
    return num / 2688.0f;
}

// Exact single E2M1 nibble (bits [0..3]) -> exact FP32 value (ALL 16 codes, zero subnormals, zero LUT!).
//   u=0 -> +-0.0f, u=1 -> +-0.5f (0x3F000000), u=2..7 -> 0x3F000000 + (u << 22) = +-1.0..+-6.0f.
__device__ __forceinline__ float nv_e2m1_to_f32(uint32_t nib) {
    const uint32_t s   = (nib & 8u) << 28;
    const uint32_t u   = nib & 7u;
    const uint32_t mag = (u == 0u) ? 0u : (0x3F000000u + ((u > 1u) ? (u << 22) : 0u));
    return __uint_as_float(s | mag);
}

// Unpack 8 E2M1 nibbles packed in one uint32_t (low nibble = even col, high = odd col) into 2 x float4.
__device__ __forceinline__ void nv_unpack8_f4(uint32_t v, float4& w0, float4& w1) {
    w0 = make_float4(nv_e2m1_to_f32(v & 0xFu),
                     nv_e2m1_to_f32((v >> 4) & 0xFu),
                     nv_e2m1_to_f32((v >> 8) & 0xFu),
                     nv_e2m1_to_f32((v >> 12) & 0xFu));
    w1 = make_float4(nv_e2m1_to_f32((v >> 16) & 0xFu),
                     nv_e2m1_to_f32((v >> 20) & 0xFu),
                     nv_e2m1_to_f32((v >> 24) & 0xFu),
                     nv_e2m1_to_f32((v >> 28) & 0xFu));
}

// Detect whether any of the 4 bytes in a 32-bit word is E4M3FN NaN (0x7F or 0xFF).
// Carry-free SWAR identity: for u = b & 0x7F in [0..127], bit 7 of (u + 1) is 1 iff u == 0x7F.
__device__ __forceinline__ uint32_t fp8_word_nan_mask(uint32_t w) {
    return (w & 0x7F7F7F7Fu) + 0x01010101u;
}

__device__ __forceinline__ bool fp8_word_has_nan(uint32_t w) {
    return (fp8_word_nan_mask(w) & 0x80808080u) != 0u;
}

// Exact single E4M3FN byte -> exact FP32 value (ALL 256 bytes, zero subnormals, zero LUT!).
//   0x7F / 0xFF -> quiet NaN (0x7FC00000u).
//   u in 0..7   -> exact (1 + u/8)*2^-6 - 2^-6 = u * 2^-9 (preserves -0.0f for 0x80).
//   u in 8..126 -> exact ((u << 20) + 0x3C000000u).
__device__ __forceinline__ float fp8_e4m3_to_f32(uint32_t b) {
    const uint32_t u = b & 0x7Fu;
    if (u == 0x7Fu) return __uint_as_float(0x7FC00000u);
    const uint32_t s = (b & 0x80u) << 24;
    if (u < 8u) {
        const float mag = __uint_as_float(0x3C800000u | (u << 20))
                        - __uint_as_float(0x3C800000u);
        return __uint_as_float(s | __float_as_uint(mag));
    }
    return __uint_as_float(s | ((u << 20) + 0x3C000000u));
}

// Exact E4M3FN byte -> value * 2^-8 for finite codes (used with fp8_word_nan_mask + anti-FTZ UE8M0).
// Every nonzero code maps to a normal FP32 in [2^-17, 1.75] (never flushed to zero!).
__device__ __forceinline__ float fp8_e4m3_div256_finite(uint32_t b) {
    const uint32_t u = b & 0x7Fu;
    const uint32_t s = (b & 0x80u) << 24;
    if (u < 8u) {
        const float mag = __uint_as_float(0x38800000u | (u << 20))
                        - __uint_as_float(0x38800000u);
        return __uint_as_float(s | __float_as_uint(mag));
    }
    return __uint_as_float(s | ((u << 20) + 0x38000000u));
}

__device__ __forceinline__ float4 fp8_unpack4_div256_finite(uint32_t w) {
    return make_float4(fp8_e4m3_div256_finite(w & 0xFFu),
                       fp8_e4m3_div256_finite((w >> 8) & 0xFFu),
                       fp8_e4m3_div256_finite((w >> 16) & 0xFFu),
                       fp8_e4m3_div256_finite((w >> 24) & 0xFFu));
}

// Exact UE8M0 scale byte -> 2^(s - 127) (s == 0 -> 2^-127, s == 255 -> quiet NaN).
__device__ __forceinline__ float mx_ue8m0_scale(uint32_t s) {
    if (s == 0u)   return __uint_as_float(0x00400000u);
    if (s == 255u) return __uint_as_float(0x7FC00000u);
    return __uint_as_float(s << 23);
}

// Anti-FTZ MXFP8 accumulator step: `dot_div256 = sum(e4m3 * 2^-8 * x)`.
// For s <= 246 (INCLUDING s == 0!), `(s + 8) << 23` is normal FP32 `2^(s - 119)` (zero FTZ!).
// For s in 247..254, `(dot_div256 * 256.0f) * 2^(s - 127)` prevents 2^128 scale overflow.
// For s == 255 or any 0x7F/0xFF E4M3 byte, propagates quiet NaN `0x7FC00000u`.
__device__ __forceinline__ float mx_apply_ue8m0_fma(float dot_div256, uint32_t s, bool has_nan, float acc) {
    if (has_nan || s == 255u) return __uint_as_float(0x7FC00000u);
    if (s <= 246u) {
        return fmaf(dot_div256, __uint_as_float((s + 8u) << 23), acc);
    }
    return fmaf(dot_div256 * 256.0f, __uint_as_float(s << 23), acc);
}

// Exact 16-element NVFP4 dot product: `acc + sc * sum_{j=0..15} e2m1(w_j) * x_j` (strictly deterministic tree).
__device__ __forceinline__ float nv_dot16_decoded(float4 w0, float4 w1, float4 w2, float4 w3, float sc,
                                                  float4 xa0, float4 xa1, float4 xb0, float4 xb1, float acc) {
    float p0 = w0.x * xa0.x;
    float p1 = w0.y * xa0.y;
    float p2 = w0.z * xa0.z;
    float p3 = w0.w * xa0.w;
    p0 = fmaf(w1.x, xa1.x, p0);
    p1 = fmaf(w1.y, xa1.y, p1);
    p2 = fmaf(w1.z, xa1.z, p2);
    p3 = fmaf(w1.w, xa1.w, p3);
    p0 = fmaf(w2.x, xb0.x, p0);
    p1 = fmaf(w2.y, xb0.y, p1);
    p2 = fmaf(w2.z, xb0.z, p2);
    p3 = fmaf(w2.w, xb0.w, p3);
    p0 = fmaf(w3.x, xb1.x, p0);
    p1 = fmaf(w3.y, xb1.y, p1);
    p2 = fmaf(w3.z, xb1.z, p2);
    p3 = fmaf(w3.w, xb1.w, p3);
    return fmaf((p0 + p1) + (p2 + p3), sc, acc);
}

__device__ __forceinline__ void bf_unpack8_f4(uint4 xq, float4& a0, float4& a1) {
    a0 = make_float4(bf_lo(xq.x), bf_hi(xq.x), bf_lo(xq.y), bf_hi(xq.y));
    a1 = make_float4(bf_lo(xq.z), bf_hi(xq.z), bf_lo(xq.w), bf_hi(xq.w));
}

__device__ __forceinline__ float nv_dot16_u2(uint2 wv, float sc, uint4 x0, uint4 x1, float acc) {
    float4 w0, w1, w2, w3, xa0, xa1, xb0, xb1;
    nv_unpack8_f4(wv.x, w0, w1);
    nv_unpack8_f4(wv.y, w2, w3);
    bf_unpack8_f4(x0, xa0, xa1);
    bf_unpack8_f4(x1, xb0, xb1);
    return nv_dot16_decoded(w0, w1, w2, w3, sc, xa0, xa1, xb0, xb1, acc);
}

// ============================================================================
// 2e. Bit-Exact P12 Lossless BF16 Codec (12.016 bpw, 0-Bit Diff vs Raw BF16)
// ============================================================================
struct P12Row {
    const uint8_t*  planeA_bytes; // row start (K bytes = k8 * 8 B)
    const uint32_t* planeB;       // base + 8 * k8 (k8 * 4 B, always 4B aligned)
    uint32_t        bb;           // b_n * 0x00800080u
    const uint32_t* side;         // escape entries (col << 16 | bf16_bits), ascending col
    uint32_t        ns;           // escape count for this row
    bool            planeA_a8;    // true when planeA_bytes is 8-byte aligned
};

__device__ __forceinline__ P12Row p12_row(const uint8_t* codes, const uint32_t* aux,
                                          uint32_t nrows, uint32_t r, uint32_t k8) {
    P12Row w;
    const uint8_t* base = codes + static_cast<uint64_t>(r) * (12ULL * static_cast<uint64_t>(k8));
    w.planeA_bytes = base;
    w.planeB       = reinterpret_cast<const uint32_t*>(base + 8ULL * static_cast<uint64_t>(k8));
    w.planeA_a8    = (reinterpret_cast<uintptr_t>(base) & 7ULL) == 0ULL;
    const uint32_t m0 = aux[r];
    const uint32_t m1 = aux[r + 1u];
    w.bb   = (m0 & 0xFFu) * 0x00800080u;
    w.side = aux + static_cast<uint64_t>(nrows) + 1ULL + static_cast<uint64_t>(m0 >> 8);
    w.ns   = (m1 >> 8) - (m0 >> 8);
    return w;
}

__device__ __forceinline__ uint4 p12_chunk(const P12Row& w, uint32_t c) {
    uint2 a;
    if (w.planeA_a8) {
        a = reinterpret_cast<const uint2*>(w.planeA_bytes)[c];
    } else {
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(w.planeA_bytes);
        a = make_uint2(p32[2u * c], p32[2u * c + 1u]);
    }
    const uint32_t b  = w.planeB[c];
    const uint32_t q3 = ((a.x >> 11) & 0x000F000Fu)
                      | ((a.y >>  7) & 0x00F000F0u)
                      | ((b   >>  3) & 0x07000700u)
                      | ((b   <<  1) & 0x80008000u);
    return make_uint4((a.x & 0x87FF87FFu) + w.bb,
                      (a.y & 0x87FF87FFu) + w.bb,
                      (b   & 0x87FF87FFu) + w.bb,
                      q3 + w.bb);
}

__device__ __forceinline__ void p12_patch_word(uint4& v, uint32_t col, uint32_t bf16_bits) {
    const uint32_t j  = (col >> 1) & 3u;
    const uint32_t sh = (col & 1u) * 16u;
    const uint32_t m  = ~(0xFFFFu << sh);
    const uint32_t ins = (bf16_bits & 0xFFFFu) << sh;
    if (j == 0u)      v.x = (v.x & m) | ins;
    else if (j == 1u) v.y = (v.y & m) | ins;
    else if (j == 2u) v.z = (v.z & m) | ins;
    else              v.w = (v.w & m) | ins;
}

__device__ __forceinline__ void p12_patch(const P12Row& w, uint32_t c, uint4& v) {
    if (w.ns <= 16u) {
        for (uint32_t e = 0u; e < w.ns; ++e) {
            const uint32_t ent = w.side[e];
            const uint32_t col = ent >> 16;
            if ((col >> 3) == c) {
                p12_patch_word(v, col, ent);
            }
        }
    } else {
        uint32_t lo = 0u, hi = w.ns;
        while (lo < hi) {
            const uint32_t mid = (lo + hi) >> 1;
            if ((w.side[mid] >> 19) < c) lo = mid + 1u;
            else hi = mid;
        }
        for (uint32_t e = lo; e < w.ns; ++e) {
            const uint32_t ent = w.side[e];
            const uint32_t col = ent >> 16;
            if ((col >> 3) != c) break;
            p12_patch_word(v, col, ent);
        }
    }
}

__device__ __forceinline__ uint4 p12_load_chunk(const P12Row& w, uint32_t c) {
    uint4 v = p12_chunk(w, c);
    if (w.ns != 0u) p12_patch(w, c, v);
    return v;
}

__device__ __forceinline__ uint4 p12_load_chunk_mono(const P12Row& w, uint32_t c, uint32_t& esc_pos) {
    uint4 v = p12_chunk(w, c);
    if (esc_pos < w.ns) {
        uint32_t ep = esc_pos;
        while (ep < w.ns) {
            const uint32_t ent = w.side[ep];
            const uint32_t col = ent >> 16;
            const uint32_t ch  = col >> 3;
            if (ch < c) { ++ep; continue; }
            if (ch > c) break;
            p12_patch_word(v, col, ent);
            ++ep;
        }
        esc_pos = ep;
    }
    return v;
}

// ============================================================================
// 2f. Exact SiTU Epilogue & IEEE-754 Order Key (Argmax / HeadScreen)
// ============================================================================
__device__ __forceinline__ uint16_t ink_situ_bf16(float g_scaled, float u_scaled, float weight_gamma,
                                                  float gate_cap = kMlpGateSoftcap,
                                                  float up_cap   = kMlpUpSoftcap) {
    const float g     = rA_f32(g_scaled);
    const float u     = rA_f32(u_scaled);
    const float sig_g = 1.0f / (1.0f + expf(-g));        // sigmoid of UNCAPPED g!
    const float g_arg = (gate_cap == 4.0f)  ? (g * 0.25f) : (g / gate_cap);
    const float u_arg = (up_cap   == 25.0f) ? (u * 0.04f) : (u / up_cap);
    const float g_cap = gate_cap * tanhf(g_arg);
    const float u_cap = up_cap   * tanhf(u_arg);
    return f2bf_rne(g_cap * sig_g * u_cap * weight_gamma);
}

// Total IEEE-754 order key on non-NaN floats (canonicalizes -0.0f == +0.0f).
__device__ __forceinline__ uint32_t ink_ieee_order_key(float x) {
    const uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) == 0u) return 0x80000000u;
    return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
}

// Exact argmax comparator: NaN never wins; ties strictly prefer lower index.
__device__ __forceinline__ bool ink_argmax_better(float x, uint32_t ix, float bv, uint32_t bi) {
    if (ix == 0xFFFFFFFFu || ink_isnan(x)) return false;
    if (bi == 0xFFFFFFFFu || ink_isnan(bv)) return true;
    const uint32_t kx = ink_ieee_order_key(x);
    const uint32_t kb = ink_ieee_order_key(bv);
    return (kx > kb) || (kx == kb && ix < bi);
}

#endif // __HIPCC__

// ============================================================================
// 3. Host-Callable HIP Kernel Launchers (Pure C++20 ABI, Zero HIP Header Leak)
// ============================================================================

// --- Dense GEMV (`kernels/dense_gemv.hip`) ---
void launch_dense_gemv_bf16(void* stream, const void* w_bf16, const void* x, const void* gate,
                            void* y, bool f32_out, const DenseGemvParams& p);
void launch_dense_gemv_p12(void* stream, const void* w_codes, const void* p12_aux,
                           const void* x, const void* gate, void* y, bool f32_out,
                           const DenseGemvParams& p);
void launch_dense_gemv_fp8(void* stream, const void* w_fp8, const void* scales,
                           const void* x, const void* gate, void* y, bool f32_out,
                           const DenseGemvParams& p);
void launch_dense_gemv_nvfp4(void* stream, const void* w_nv, const void* s_e4m3, const void* amax,
                             const void* x, const void* gate, void* y, bool f32_out,
                             const DenseGemvParams& p);

// --- InProj Unified / Main / KV Taps (`kernels/dense_gemv.hip`) ---
void launch_inproj_unified_simt(void* stream, QuantKind qk,
                                const void* w_data, const void* w_scales, const void* w_amax,
                                const void* x_q, const void* x_k, const void* x_v,
                                void* out_q, void* out_r, void* out_gate, void* out_sink,
                                void* out_k, void* out_v, void* out_kt, void* out_vt,
                                const InProjParams& p);
void launch_inproj_main_simt(void* stream, QuantKind qk,
                             const void* w_data, const void* w_scales, const void* w_amax,
                             const void* x_q, const void* x_k, const void* x_v,
                             void* out_q, void* out_gate, void* out_k, void* out_v,
                             const InProjParams& p);
void launch_kv_taps_simt(void* stream, QuantKind qk,
                         const void* w_data, const void* w_scales, const void* w_amax,
                         const void* x_k, const void* x_v, void* out_kt, void* out_vt,
                         const InProjParams& p);

// --- LM Head & Exact FP8 HeadScreen (`kernels/dense_gemv.hip`) ---
void launch_lm_head_simt(void* stream, QuantKind qk,
                         const void* w_data, const void* w_scales, const void* w_amax,
                         const void* x, void* out_logits, const DenseGemvParams& p);

void launch_head_screen_pipeline(void* stream,
                                 const void* hidden,
                                 const void* screen_fp8,
                                 const void* screen_scale, bool screen_scale_per_row,
                                 const void* screen_err_l2,
                                 QuantKind exact_qk,
                                 const void* exact_data, const void* exact_scales, const void* exact_amax,
                                 bool exact_scale_per_row, bool exact_amax_per_row, float exact_outer_denom,
                                 void* scratch_logits, void* scratch_ws,
                                 void* scratch_cand, void* scratch_cnt,
                                 void* out_token_id, void* out_max_logit,
                                 uint32_t vocab_size, uint32_t hidden_size, uint32_t cand_cap);

// --- Dequantization & Prefill Helpers (`kernels/dense_gemv.hip`) ---
void launch_apply_gate_bf16(void* stream, const void* x, const void* gate, void* y,
                            uint32_t num_rows, uint32_t cols);
void launch_dequant_p12_to_bf16(void* stream, const void* codes, const void* aux,
                                uint32_t total_nrows, uint32_t row_start, uint32_t nrows, uint32_t cols,
                                void* out_bf16);
void launch_dequant_fp8_to_bf16(void* stream, const void* w_fp8, const void* scales,
                                bool scale_per_row, bool apply_scale,
                                uint32_t row_start, uint32_t nrows, uint32_t cols,
                                void* out_bf16);
void launch_dequant_nvfp4_to_bf16(void* stream, const void* w_nv, const void* s_e4m3, const void* amax,
                                  uint32_t amax_mode, bool apply_global_scale, float outer_denom,
                                  uint32_t row_start, uint32_t nrows, uint32_t cols,
                                  void* out_bf16);
void launch_dequant_mxfp8_to_bf16(void* stream, const void* w_fp8, const void* s_ue8m0,
                                  uint32_t row_start, uint32_t nrows, uint32_t cols,
                                  void* out_bf16);
void launch_scale_f32_to_bf16(void* stream, const void* in_f32, const void* scales,
                              uint32_t scale_mode, float outer_denom,
                              uint32_t num_rows, uint32_t slab_cols, uint32_t full_cols,
                              uint32_t col_offset, uint32_t scale_row_offset,
                              void* out_bf16);
void launch_copy_scale_slab_f32(void* stream, const void* slab_f32, const void* scales,
                                uint32_t scale_mode, float outer_denom,
                                uint32_t num_rows, uint32_t slab_cols, uint32_t full_cols,
                                uint32_t col_offset, void* out_full_f32);

// --- MoE NVFP4 & Shared Union/Grouping/Tail (`kernels/moe_nvfp4.hip`) ---
void launch_moe_build_union(void* stream, const void* expert_ids, void* union_buf, void* d_u_count,
                            uint32_t num_rows, uint32_t num_experts, uint32_t topk);
void launch_moe_group_pairs(void* stream, const void* expert_ids,
                            void* pairs_out, void* inv_perm_out, void* off_out,
                            uint32_t num_rows, uint32_t num_experts, uint32_t topk);
void launch_moe_gather_x_wts(void* stream, const void* mlp_in, const void* expert_wts,
                             const void* pairs, void* x_sorted, void* wts_sorted,
                             uint32_t total_pairs, uint32_t hidden_size, uint32_t topk);
void launch_moe_gather_tail(void* stream, const void* y_pair, const void* expert_ids,
                            void* out_moe, const void* sconv_w, void* conv_ring,
                            const void* attn_out, void* blocks, void* partial,
                            const void* step_params, const MoeSimtParams& p);
void launch_moe_combine_prefill(void* stream, const void* y_pair, const void* expert_ids,
                                void* out_moe, uint32_t num_rows, uint32_t hidden_size,
                                uint32_t num_experts, uint32_t topk);

void launch_nv_moe_w13_r1(void* stream, const void* x, const void* expert_ids, const void* expert_wts,
                          const void* w13, const void* s13, const void* amax13,
                          void* mid_out, const MoeSimtParams& p);
void launch_nv_moe_w2_r1(void* stream, const void* mid_in, const void* expert_ids,
                         const void* w2, const void* s2, const void* amax2,
                         void* y_pair, const MoeSimtParams& p);
void launch_nv_moe_w13_union(void* stream, const void* x, const void* expert_wts,
                             const void* union_buf, const void* d_u_count,
                             const void* w13, const void* s13, const void* amax13,
                             void* mid_out, uint32_t u_max, const MoeSimtParams& p);
void launch_nv_moe_w2_union(void* stream, const void* mid_in,
                            const void* union_buf, const void* d_u_count,
                            const void* w2, const void* s2, const void* amax2,
                            void* y_pair, uint32_t u_max, const MoeSimtParams& p);

void launch_nv_moe_dequant_expert_unscaled(void* stream, const void* w_nv, const void* s_e4m3,
                                           uint32_t expert_id, uint32_t nrows_per_expert, uint32_t cols,
                                           void* out_bf16);
void launch_nv_moe_prefill_situ(void* stream, const void* gu_f32, const void* wts_sorted,
                                const void* amax13, bool amax_pair, float outer_denom,
                                uint32_t expert_id, uint32_t cnt, uint32_t inter_size,
                                float gate_cap, float up_cap, void* mid_out);
void launch_nv_moe_prefill_scatter_y(void* stream, const void* y_f32, const void* pairs,
                                     const void* amax2, float outer_denom,
                                     uint32_t expert_id, uint32_t cnt, uint32_t hidden_size,
                                     void* y_pair);

// --- MoE MXFP8 (`kernels/moe_mxfp8.hip`) ---
void launch_mx_moe_w13_r1(void* stream, const void* x, const void* expert_ids, const void* expert_wts,
                          const void* w13, const void* s13,
                          void* mid_out, const MoeSimtParams& p);
void launch_mx_moe_w2_r1(void* stream, const void* mid_in, const void* expert_ids,
                         const void* w2, const void* s2,
                         void* y_pair, const MoeSimtParams& p);
void launch_mx_moe_w13_union(void* stream, const void* x, const void* expert_wts,
                             const void* union_buf, const void* d_u_count,
                             const void* w13, const void* s13,
                             void* mid_out, uint32_t u_max, const MoeSimtParams& p);
void launch_mx_moe_w2_union(void* stream, const void* mid_in,
                            const void* union_buf, const void* d_u_count,
                            const void* w2, const void* s2,
                            void* y_pair, uint32_t u_max, const MoeSimtParams& p);

void launch_mx_moe_dequant_expert(void* stream, const void* w_fp8, const void* s_ue8m0,
                                  uint32_t expert_id, uint32_t nrows_per_expert, uint32_t cols,
                                  void* out_bf16);
void launch_mx_moe_prefill_situ(void* stream, const void* gu_f32, const void* wts_sorted,
                                uint32_t cnt, uint32_t inter_size,
                                float gate_cap, float up_cap, void* mid_out);
void launch_mx_moe_prefill_scatter_y(void* stream, const void* y_f32, const void* pairs,
                                     uint32_t cnt, uint32_t hidden_size, void* y_pair);

// --- G0 Exhaustive Quantizer Self-Test Kernel (`kernels/dense_gemv.hip`) ---
void launch_quant_lut_verify(void* stream, void* out_e2m1_f32_16,
                             void* out_e4m3_f32_256, void* out_ue8m0_f32_256);

} // namespace kernels
} // namespace magneto
