#pragma once

// kernels/attn_common.cuh — Shared Wave32 gfx1201 Device Math, BF16/FP8/NVFP4/P12 Helpers,
// WHT-128 Orthogonal Butterfly, Block-Quantized KV Codecs & Union Table Structs
// for Module 2b (`attn_decode`, `attn_prefill`, `loop_ops`, `kv_ops`, `sampler`).
//
// Self-contained inside `namespace magneto::k_attn` — ZERO symbol overlap with `kernels/common.cuh`.
// Target: AMD Radeon AI PRO R9700 (gfx1201, RDNA 4, wave32, ROCm 10.2.0 / clang 24).

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

#include "magneto/format.hpp"
#include "magneto/hip_ctx.hpp"
#include "magneto/kv_cache.hpp"
#include "magneto/kernels.hpp"
#include "magneto/types.hpp"

// Inkling-default geometry constants (kHeadDim, kKVDim, kSConvHistory, ...) live in `magneto::k_attn`.
#include "attn_launchers.hpp"
#include "hd_math.hpp"

namespace magneto::k_attn {

// ============================================================================
// 1. Hardware & Exact Numerical Constants
// ============================================================================
inline constexpr uint32_t kWaveSize        = 32u;
inline constexpr uint32_t kConvRingRows    = kSConvHistory + kRingMargin; // 19
inline constexpr float    kInvSqrt5        = 0.44721359549995793f;        // 5^-0.5
inline constexpr float    kInvSqrt9        = 1.0f / 3.0f;                 // 9^-0.5
inline constexpr float    kInvSqrt128      = 0.08838834764831845f;        // 128^-0.5
inline constexpr float    kLog2E           = 1.4426950408889634f;
inline constexpr uint32_t kSplitKExact     = 256u;

// Shared Union Table ABI (locked with Module 2a `kernels-dense-moe` in #14/#15):
// `out_union_table` = UnionTableHeader (16 B) + UnionEntry[128] (24 B each) = 3088 B.
struct alignas(16) UnionTableHeader {
    uint32_t u_count;
    uint32_t num_rows;
    uint32_t pad[2];
};
static_assert(sizeof(UnionTableHeader) == 16, "UnionTableHeader must be 16 B");

struct alignas(4) UnionEntry {
    uint32_t expert_id;
    uint32_t row_mask;
    uint8_t  slot_for_row[16];
};
static_assert(sizeof(UnionEntry) == 24, "UnionEntry must be 24 B");

// Compact device-side descriptor for any QuantWeightView (trivially copyable by value).
struct QuantWeightDev {
    const uint8_t* data        = nullptr;
    const uint8_t* scales      = nullptr;
    const float*   amax        = nullptr;
    uint32_t       quant_kind  = 0u; // QuantKind
    uint32_t       rows        = 0u;
    uint32_t       cols        = 0u;
    float          outer_denom = kNvfp4OuterDenom;
    uint32_t       amax_count  = 0u; // 1=per-tensor, 4=in_proj_main Q/Gate/K/V slices, >=rows=per-row
};

// ============================================================================
// 2. Fast-Math-Immune IEEE-754 Bit Helpers & Exact BF16 Conversions
// ============================================================================
__device__ __forceinline__ bool is_finite_f32(float x) {
    return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
}

__device__ __forceinline__ bool is_nan_f32(float x) {
    return (__float_as_uint(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

__device__ __forceinline__ float qnan_f32() {
    return __uint_as_float(0x7FC00000u);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

// Exact IEEE-754 round-to-nearest-even FP32 -> BF16 (immune to -ffast-math).
__device__ __forceinline__ uint16_t f32_to_bf16(float x) {
    uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        if ((bits & 0x007FFFFFu) != 0u) {
            return static_cast<uint16_t>((bits >> 16) | 0x0040u);
        }
        return static_cast<uint16_t>(bits >> 16);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x00007FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

__device__ __forceinline__ float rA_f32(float x) {
    return bf16_to_f32(f32_to_bf16(x));
}

__device__ __forceinline__ float4 rA4_f32(float4 v) {
    return make_float4(rA_f32(v.x), rA_f32(v.y), rA_f32(v.z), rA_f32(v.w));
}

__device__ __forceinline__ float bf_lo(uint32_t u) {
    return __uint_as_float(u << 16);
}

__device__ __forceinline__ float bf_hi(uint32_t u) {
    return __uint_as_float(u & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    return static_cast<uint32_t>(f32_to_bf16(lo)) |
           (static_cast<uint32_t>(f32_to_bf16(hi)) << 16);
}

__device__ __forceinline__ float4 ld_bf4(const uint16_t* ptr) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
        const uint2 p = *reinterpret_cast<const uint2*>(ptr);
        return make_float4(bf_lo(p.x), bf_hi(p.x), bf_lo(p.y), bf_hi(p.y));
    }
    return make_float4(bf16_to_f32(ptr[0]), bf16_to_f32(ptr[1]),
                       bf16_to_f32(ptr[2]), bf16_to_f32(ptr[3]));
}

__device__ __forceinline__ void st_bf4(uint16_t* ptr, float4 v) {
    const uint32_t p0 = pack_bf16x2(v.x, v.y);
    const uint32_t p1 = pack_bf16x2(v.z, v.w);
    if ((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
        *reinterpret_cast<uint2*>(ptr) = make_uint2(p0, p1);
    } else {
        ptr[0] = static_cast<uint16_t>(p0 & 0xFFFFu);
        ptr[1] = static_cast<uint16_t>(p0 >> 16);
        ptr[2] = static_cast<uint16_t>(p1 & 0xFFFFu);
        ptr[3] = static_cast<uint16_t>(p1 >> 16);
    }
}

__device__ __forceinline__ uint4 ld_bf8_u4(const uint16_t* ptr) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
        return *reinterpret_cast<const uint4*>(ptr);
    }
    return make_uint4(
        static_cast<uint32_t>(ptr[0]) | (static_cast<uint32_t>(ptr[1]) << 16),
        static_cast<uint32_t>(ptr[2]) | (static_cast<uint32_t>(ptr[3]) << 16),
        static_cast<uint32_t>(ptr[4]) | (static_cast<uint32_t>(ptr[5]) << 16),
        static_cast<uint32_t>(ptr[6]) | (static_cast<uint32_t>(ptr[7]) << 16));
}

__device__ __forceinline__ float dot4_f32(float4 a, float4 b) {
    float s = a.x * b.x;
    s = fmaf(a.y, b.y, s);
    s = fmaf(a.z, b.z, s);
    s = fmaf(a.w, b.w, s);
    return s;
}

__device__ __forceinline__ float dot8_bf16(uint4 w, uint4 x) {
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

// ============================================================================
// 3. Wave32 (gfx1201) Deterministic Butterfly Reductions & Scans
// ============================================================================
__device__ __forceinline__ float wave_sum_f32(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v,  8, 32);
    v += __shfl_xor(v,  4, 32);
    v += __shfl_xor(v,  2, 32);
    v += __shfl_xor(v,  1, 32);
    return v;
}

__device__ __forceinline__ float wave_max_f32(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v,  8, 32));
    v = fmaxf(v, __shfl_xor(v,  4, 32));
    v = fmaxf(v, __shfl_xor(v,  2, 32));
    v = fmaxf(v, __shfl_xor(v,  1, 32));
    return v;
}

__device__ __forceinline__ float wave_min_f32(float v) {
    v = fminf(v, __shfl_xor(v, 16, 32));
    v = fminf(v, __shfl_xor(v,  8, 32));
    v = fminf(v, __shfl_xor(v,  4, 32));
    v = fminf(v, __shfl_xor(v,  2, 32));
    v = fminf(v, __shfl_xor(v,  1, 32));
    return v;
}

__device__ __forceinline__ uint32_t wave_sum_u32(uint32_t v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v,  8, 32);
    v += __shfl_xor(v,  4, 32);
    v += __shfl_xor(v,  2, 32);
    v += __shfl_xor(v,  1, 32);
    return v;
}

__device__ __forceinline__ uint32_t wave_prefix_inclusive_sum_u32(uint32_t v, uint32_t lane) {
    #pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1u) {
        const uint32_t n = __shfl_up(v, off, 32);
        if (lane >= off) v += n;
    }
    return v;
}

__device__ __forceinline__ bool wave_any(bool pred) {
    return __ballot(pred) != 0ULL;
}

// Pure workgroup LDS-only barrier on gfx1201 (`s_wait_dscnt 0` + `s_barrier_signal/wait`),
// avoiding `__syncthreads()`'s `global_inv scope:SCOPE_SE` CU L0/L1 cache flushes!
// ONLY use when synchronizing `__shared__` (LDS) memory within a workgroup (NOT global memory).
__device__ __forceinline__ void lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// ============================================================================
// 4. Exact Elementary Math (IEEE-Strict Paths)
// ============================================================================
__device__ __forceinline__ float sigmoid_f32(float z) {
    return 1.0f / (1.0f + expf(-z));
}

__device__ __forceinline__ float logsigmoid_f32(float z) {
    if (z >= 0.0f) {
        return -log1pf(expf(-z));
    }
    return z - log1pf(expf(z));
}

__device__ __forceinline__ float softcap_f32(float x, float cap) {
    if (cap <= 0.0f) return x;
    return cap * tanhf(x / cap);
}

// ============================================================================
// 5. Bit-Exact P12, FP8_PerRow, and NVFP4 Decoders (Zero Subnormal FTZ Bugs)
// ============================================================================
struct P12Row {
    const uint2*    a;
    const uint32_t* b;
    uint32_t        bb;
    const uint32_t* side;
    uint32_t        ns;
};

__device__ __forceinline__ P12Row p12_row(const uint8_t* codes, const uint32_t* aux,
                                          uint32_t nrows, uint32_t r, uint32_t k8) {
    P12Row w;
    const uint8_t* base = codes + static_cast<uint64_t>(r) * (12ULL * k8);
    w.a    = reinterpret_cast<const uint2*>(base);
    w.b    = reinterpret_cast<const uint32_t*>(base + 8ULL * k8);
    const uint32_t m0 = aux[r];
    const uint32_t m1 = aux[r + 1u];
    w.bb   = (m0 & 0xFFu) * 0x00800080u;
    w.side = aux + nrows + 1u + (m0 >> 8);
    w.ns   = (m1 >> 8) - (m0 >> 8);
    return w;
}

__device__ __forceinline__ uint4 p12_load_chunk(const P12Row& w, uint32_t c) {
    const uint2 a    = w.a[c];
    const uint32_t b = w.b[c];
    const uint32_t q3 = ((a.x >> 11) & 0x000F000Fu)
                      | ((a.y >>  7) & 0x00F000F0u)
                      | ((b   >>  3) & 0x07000700u)
                      | ((b   <<  1) & 0x80008000u);
    uint32_t v0 = (a.x & 0x87FF87FFu) + w.bb;
    uint32_t v1 = (a.y & 0x87FF87FFu) + w.bb;
    uint32_t v2 = (b   & 0x87FF87FFu) + w.bb;
    uint32_t v3 = q3 + w.bb;
    if (w.ns != 0u) {
        auto patch = [&](uint32_t ent) {
            const uint32_t col = ent >> 16;
            const uint32_t j   = (col >> 1) & 3u;
            const uint32_t sh  = (col & 1u) * 16u;
            const uint32_t msk = ~(0xFFFFu << sh);
            const uint32_t val = (ent & 0xFFFFu) << sh;
            if (j == 0u)      v0 = (v0 & msk) | val;
            else if (j == 1u) v1 = (v1 & msk) | val;
            else if (j == 2u) v2 = (v2 & msk) | val;
            else              v3 = (v3 & msk) | val;
        };
        if (w.ns <= 16u) {
            for (uint32_t e = 0u; e < w.ns; ++e) {
                const uint32_t ent = w.side[e];
                if ((ent >> 19) == c) patch(ent);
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
                if ((ent >> 19) != c) break;
                patch(ent);
            }
        }
    }
    return make_uint4(v0, v1, v2, v3);
}

// Exact FP8 E4M3FN byte -> FP32 (all 256 codes exact, 0x7F/0xFF -> qNaN, zero FTZ dependence).
__device__ __forceinline__ float fp8_e4m3_to_f32(uint32_t b) {
    const uint32_t sign = (b & 0x80u) << 24;
    const uint32_t exp  = (b >> 3) & 0xFu;
    const uint32_t mant = b & 0x7u;
    if (exp == 0xFu && mant == 0x7u) return qnan_f32();
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        const float v = static_cast<float>(mant) * (1.0f / 512.0f);
        return (sign != 0u) ? -v : v;
    }
    return __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
}

__device__ __forceinline__ float fp8_dot8(uint2 w, uint4 x) {
    float a = fp8_e4m3_to_f32(w.x & 0xFFu) * bf_lo(x.x);
    a = fmaf(fp8_e4m3_to_f32((w.x >>  8) & 0xFFu), bf_hi(x.x), a);
    a = fmaf(fp8_e4m3_to_f32((w.x >> 16) & 0xFFu), bf_lo(x.y), a);
    a = fmaf(fp8_e4m3_to_f32((w.x >> 24) & 0xFFu), bf_hi(x.y), a);
    a = fmaf(fp8_e4m3_to_f32(w.y & 0xFFu),         bf_lo(x.z), a);
    a = fmaf(fp8_e4m3_to_f32((w.y >>  8) & 0xFFu), bf_hi(x.z), a);
    a = fmaf(fp8_e4m3_to_f32((w.y >> 16) & 0xFFu), bf_lo(x.w), a);
    a = fmaf(fp8_e4m3_to_f32((w.y >> 24) & 0xFFu), bf_hi(x.w), a);
    return a;
}

// Exact FP4 E2M1 nibble -> FP32 (all 16 codes exact).
__device__ __forceinline__ float e2m1_to_f32(uint32_t nib) {
    constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kLut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

// Exact NVFP4 global scale ULP order: ((amax * 2688.0f) / denom) / 2688.0f.
__device__ __forceinline__ float nv_global_scale(float amax, float denom) {
    return ((amax * 2688.0f) / denom) / 2688.0f;
}

// Safely resolve per-tensor (1), 4-slice `in_proj_main` (Q/Gate/K/V = [3072,3072,1024,1024]),
// or per-row (`>= rows`) NVFP4 `amax` without ever reading past `w.amax_count`.
__device__ __forceinline__ float nv_row_amax(const QuantWeightDev& w, uint32_t row) {
    if (w.amax == nullptr || w.amax_count == 0u) return 1.0f;
    if (w.rows > 0u && w.amax_count >= w.rows) return w.amax[row];
    if (w.amax_count == 4u && w.rows == kInProjMainRows) {
        if (row < 3072u) return w.amax[0];
        if (row < 6144u) return w.amax[1];
        if (row < 7168u) return w.amax[2];
        return w.amax[3];
    }
    return w.amax[0];
}

__device__ __forceinline__ float nv_dot8(uint32_t w4_u32, float scale_e4m3, uint4 x) {
    float a = e2m1_to_f32(w4_u32 & 0xFu) * bf_lo(x.x);
    a = fmaf(e2m1_to_f32((w4_u32 >>  4) & 0xFu), bf_hi(x.x), a);
    a = fmaf(e2m1_to_f32((w4_u32 >>  8) & 0xFu), bf_lo(x.y), a);
    a = fmaf(e2m1_to_f32((w4_u32 >> 12) & 0xFu), bf_hi(x.y), a);
    a = fmaf(e2m1_to_f32((w4_u32 >> 16) & 0xFu), bf_lo(x.z), a);
    a = fmaf(e2m1_to_f32((w4_u32 >> 20) & 0xFu), bf_hi(x.z), a);
    a = fmaf(e2m1_to_f32((w4_u32 >> 24) & 0xFu), bf_lo(x.w), a);
    a = fmaf(e2m1_to_f32((w4_u32 >> 28) & 0xFu), bf_hi(x.w), a);
    return a * scale_e4m3;
}

// Single-wave (32-lane) exact dot product of weight row `row` (any QuantKind) with BF16 vector `x_row`.
// Deterministic chunk order: i = lane, lane+32, ... -> wave_sum_f32 (0-bit-diff rows-exact!).
__device__ __forceinline__ float wave_dot_quant_row(const QuantWeightDev& w,
                                                    uint32_t row,
                                                    const uint16_t* x_row,
                                                    uint32_t K,
                                                    uint32_t lane) {
    const uint32_t k8 = K >> 3;
    float acc = 0.0f;
    if (w.quant_kind == static_cast<uint32_t>(QuantKind::None)) {
        const uint16_t* wr = reinterpret_cast<const uint16_t*>(w.data) + static_cast<uint64_t>(row) * K;
        for (uint32_t i = lane; i < k8; i += 32u) {
            acc += dot8_bf16(ld_bf8_u4(wr + i * 8u), ld_bf8_u4(x_row + i * 8u));
        }
        return wave_sum_f32(acc);
    }
    if (w.quant_kind == static_cast<uint32_t>(QuantKind::P12_Lossless)) {
        const P12Row pr = p12_row(w.data, reinterpret_cast<const uint32_t*>(w.scales), w.rows, row, k8);
        for (uint32_t i = lane; i < k8; i += 32u) {
            acc += dot8_bf16(p12_load_chunk(pr, i), ld_bf8_u4(x_row + i * 8u));
        }
        return wave_sum_f32(acc);
    }
    if (w.quant_kind == static_cast<uint32_t>(QuantKind::FP8_PerRow)) {
        const uint8_t* wr = w.data + static_cast<uint64_t>(row) * K;
        for (uint32_t i = lane; i < k8; i += 32u) {
            const uint8_t* wp = wr + i * 8u;
            uint2 wv;
            if ((reinterpret_cast<uintptr_t>(wp) & 7u) == 0u) {
                wv = *reinterpret_cast<const uint2*>(wp);
            } else {
                const uint32_t w0 = static_cast<uint32_t>(wp[0]) | (static_cast<uint32_t>(wp[1]) << 8) |
                                    (static_cast<uint32_t>(wp[2]) << 16) | (static_cast<uint32_t>(wp[3]) << 24);
                const uint32_t w1 = static_cast<uint32_t>(wp[4]) | (static_cast<uint32_t>(wp[5]) << 8) |
                                    (static_cast<uint32_t>(wp[6]) << 16) | (static_cast<uint32_t>(wp[7]) << 24);
                wv = make_uint2(w0, w1);
            }
            acc += fp8_dot8(wv, ld_bf8_u4(x_row + i * 8u));
        }
        const float rscale = reinterpret_cast<const float*>(w.scales)[row];
        return wave_sum_f32(acc) * rscale;
    }
    // NVFP4_G16 or NVFP4_AWQ_GPTQ
    const uint32_t k16 = K >> 4;
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(w.data) + static_cast<uint64_t>(row) * k8;
    const uint8_t* sr  = w.scales + static_cast<uint64_t>(row) * k16;
    for (uint32_t i = lane; i < k8; i += 32u) {
        const float sc = fp8_e4m3_to_f32(static_cast<uint32_t>(sr[i >> 1]));
        acc += nv_dot8(wr[i], sc, ld_bf8_u4(x_row + i * 8u));
    }
    const float amax_v = nv_row_amax(w, row);
    return wave_sum_f32(acc) * nv_global_scale(amax_v, w.outer_denom);
}

// Scalar per-thread dot product over small K=64 (8 chunks of 8) for LoopBlend gain/forget.
__device__ __forceinline__ float thread_dot64_quant_row(const QuantWeightDev& w,
                                                        uint32_t row,
                                                        const uint16_t* x_lds_64) {
    constexpr uint32_t kK  = 64u;
    constexpr uint32_t kK8 = 8u;
    float acc = 0.0f;
    if (w.quant_kind == static_cast<uint32_t>(QuantKind::None)) {
        const uint16_t* wr = reinterpret_cast<const uint16_t*>(w.data) + static_cast<uint64_t>(row) * kK;
        #pragma unroll
        for (uint32_t i = 0u; i < kK8; ++i) {
            acc += dot8_bf16(ld_bf8_u4(wr + i * 8u), ld_bf8_u4(x_lds_64 + i * 8u));
        }
        return acc;
    }
    if (w.quant_kind == static_cast<uint32_t>(QuantKind::P12_Lossless)) {
        const P12Row pr = p12_row(w.data, reinterpret_cast<const uint32_t*>(w.scales), w.rows, row, kK8);
        #pragma unroll
        for (uint32_t i = 0u; i < kK8; ++i) {
            acc += dot8_bf16(p12_load_chunk(pr, i), ld_bf8_u4(x_lds_64 + i * 8u));
        }
        return acc;
    }
    if (w.quant_kind == static_cast<uint32_t>(QuantKind::FP8_PerRow)) {
        const uint8_t* wr = w.data + static_cast<uint64_t>(row) * kK;
        #pragma unroll
        for (uint32_t i = 0u; i < kK8; ++i) {
            const uint2 wv = *reinterpret_cast<const uint2*>(wr + i * 8u);
            acc += fp8_dot8(wv, ld_bf8_u4(x_lds_64 + i * 8u));
        }
        return acc * reinterpret_cast<const float*>(w.scales)[row];
    }
    // NVFP4
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(w.data) + static_cast<uint64_t>(row) * kK8;
    const uint8_t* sr  = w.scales + static_cast<uint64_t>(row) * (kK >> 4);
    #pragma unroll
    for (uint32_t i = 0u; i < kK8; ++i) {
        const float sc = fp8_e4m3_to_f32(static_cast<uint32_t>(sr[i >> 1]));
        acc += nv_dot8(wr[i], sc, ld_bf8_u4(x_lds_64 + i * 8u));
    }
    const float amax_v = nv_row_amax(w, row);
    return acc * nv_global_scale(amax_v, w.outer_denom);
}

// ============================================================================
// 6. Wave32 In-Register Normalized Orthogonal WHT-128 (`H_128 / sqrt(128)`)
// ============================================================================
// 1 wave32 (32 lanes) owns 128 elements: lane l owns d = l*4 + {0, 1, 2, 3}.
// Self-inverse orthogonal: wht128_wave32(wht128_wave32(v)) == v (< 1e-6).
__device__ __forceinline__ float4 wht128_wave32(float4 v, uint32_t lane) {
    // Stages 1-2: local 4-point WHT
    const float a0 = v.x + v.y;
    const float a1 = v.x - v.y;
    const float a2 = v.z + v.w;
    const float a3 = v.z - v.w;
    v.x = a0 + a2;
    v.y = a1 + a3;
    v.z = a0 - a2;
    v.w = a1 - a3;
    // Stages 3-7: 5 wave32 xor-butterfly stages
    #pragma unroll
    for (uint32_t off = 1u; off <= 16u; off <<= 1u) {
        const float p0 = __shfl_xor(v.x, static_cast<int>(off), 32);
        const float p1 = __shfl_xor(v.y, static_cast<int>(off), 32);
        const float p2 = __shfl_xor(v.z, static_cast<int>(off), 32);
        const float p3 = __shfl_xor(v.w, static_cast<int>(off), 32);
        if ((lane & off) != 0u) {
            v.x = p0 - v.x;
            v.y = p1 - v.y;
            v.z = p2 - v.z;
            v.w = p3 - v.w;
        } else {
            v.x = v.x + p0;
            v.y = v.y + p1;
            v.z = v.z + p2;
            v.w = v.w + p3;
        }
    }
    return make_float4(v.x * kInvSqrt128, v.y * kInvSqrt128,
                       v.z * kInvSqrt128, v.w * kInvSqrt128);
}

// ============================================================================
// 7. KV Cache Indexing & Block-Quantized Q8/Q4 + Hot-BF16 Codecs
// ============================================================================
__device__ __forceinline__ bool kv_uses_wht(uint32_t kv_dtype) {
    return kv_dtype == static_cast<uint32_t>(KVDtype::WHT_KQ8B16_VQ8B32) ||
           kv_dtype == static_cast<uint32_t>(KVDtype::WHT_KQ8B16_VQ4B32);
}

__device__ __forceinline__ uint64_t kv_row_index(uint32_t pos,
                                                 uint32_t kvh,
                                                 bool is_full,
                                                 uint32_t Hk,
                                                 uint32_t ring_cap,
                                                 uint32_t page_tokens,
                                                 const int32_t* page_table) {
    if (is_full) {
        const uint32_t pg_i = (page_tokens == 256u) ? (pos >> 8u) : (pos / page_tokens);
        const uint32_t tok  = (page_tokens == 256u) ? (pos & 255u) : (pos % page_tokens);
        const uint32_t pg   = static_cast<uint32_t>(page_table[pg_i]);
        return (static_cast<uint64_t>(pg) * Hk + kvh) * page_tokens + tok;
    }
    return static_cast<uint64_t>(kvh) * ring_cap + (pos % ring_cap);
}

__device__ __forceinline__ uint64_t hot_row_offset(uint32_t slot,
                                                   uint32_t is_v,
                                                   uint32_t kvh,
                                                   uint32_t Hk,
                                                   uint32_t Dh) {
    return ((static_cast<uint64_t>(slot) * 2ULL + is_v) * Hk + kvh) * Dh;
}

__device__ __forceinline__ bool key_is_in_hot_slab(uint32_t key_pos,
                                                   uint32_t ref_pos,
                                                   bool has_hot,
                                                   uint32_t kv_dtype) {
    if (kv_dtype == 0u || !has_hot) return false;
    // Reserve 16 open slots in [ref_pos .. ref_pos+15] for rollback-safe open_verify.
    return (key_pos < 4u) || (key_pos + 48u >= ref_pos);
}

__device__ __forceinline__ void quant_store_q8(float4 v,
                                               uint32_t block_sz,
                                               uint64_t row_idx,
                                               uint32_t Dh,
                                               uint32_t lane,
                                               int8_t* q_out,
                                               __half* s_out) {
    v = make_float4(hd::kv_sanitize_lane(v.x), hd::kv_sanitize_lane(v.y),
                    hd::kv_sanitize_lane(v.z), hd::kv_sanitize_lane(v.w));
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    if (block_sz == 32u) {
        amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    }
    const __half hs = __float2half_rn(hd::kv_block_scale(amax, 127.0f));
    const float fs  = __half2float(hs);
    const float inv = (fs > 0.0f) ? (1.0f / fs) : 0.0f;
    char4 q4;
    q4.x = static_cast<signed char>(fminf(fmaxf(rintf(v.x * inv), -127.0f), 127.0f));
    q4.y = static_cast<signed char>(fminf(fmaxf(rintf(v.y * inv), -127.0f), 127.0f));
    q4.z = static_cast<signed char>(fminf(fmaxf(rintf(v.z * inv), -127.0f), 127.0f));
    q4.w = static_cast<signed char>(fminf(fmaxf(rintf(v.w * inv), -127.0f), 127.0f));
    *reinterpret_cast<char4*>(q_out + row_idx * Dh + lane * 4u) = q4;
    if (Dh == 128u && block_sz == 16u) {
        union { __half h; uint16_t u; } hu;
        hu.h = hs;
        const uint32_t hv = static_cast<uint32_t>(hu.u);
        const uint32_t s0 = __shfl(hv,  0, 32) | (__shfl(hv,  4, 32) << 16u);
        const uint32_t s1 = __shfl(hv,  8, 32) | (__shfl(hv, 12, 32) << 16u);
        const uint32_t s2 = __shfl(hv, 16, 32) | (__shfl(hv, 20, 32) << 16u);
        const uint32_t s3 = __shfl(hv, 24, 32) | (__shfl(hv, 28, 32) << 16u);
        if (lane == 0u) {
            __half* sp = s_out + row_idx * 8ULL;
            if ((reinterpret_cast<uintptr_t>(sp) & 15ULL) == 0ULL) {
                *reinterpret_cast<uint4*>(sp) = make_uint4(s0, s1, s2, s3);
            } else {
                *reinterpret_cast<uint2*>(sp)      = make_uint2(s0, s1);
                *reinterpret_cast<uint2*>(sp + 4u) = make_uint2(s2, s3);
            }
        }
    } else if (Dh == 128u && block_sz == 32u) {
        union { __half h; uint16_t u; } hu;
        hu.h = hs;
        const uint32_t hv = static_cast<uint32_t>(hu.u);
        const uint32_t s0 = __shfl(hv,  0, 32) | (__shfl(hv,  8, 32) << 16u);
        const uint32_t s1 = __shfl(hv, 16, 32) | (__shfl(hv, 24, 32) << 16u);
        if (lane == 0u) {
            __half* sp = s_out + row_idx * 4ULL;
            if ((reinterpret_cast<uintptr_t>(sp) & 7ULL) == 0ULL) {
                *reinterpret_cast<uint2*>(sp) = make_uint2(s0, s1);
            } else {
                *reinterpret_cast<uint32_t*>(sp)      = s0;
                *reinterpret_cast<uint32_t*>(sp + 2u) = s1;
            }
        }
    } else {
        const uint32_t lpb = block_sz >> 2u;
        if ((lane & (lpb - 1u)) == 0u) {
            const uint32_t b  = (lane * 4u) / block_sz;
            const uint32_t nb = Dh / block_sz;
            s_out[row_idx * nb + b] = hs;
        }
    }
}

__device__ __forceinline__ void quant_store_v_q4(float4 v,
                                                 uint64_t row_idx,
                                                 uint32_t Dh,
                                                 uint32_t lane,
                                                 uint8_t* q_out,
                                                 __half* s_out) {
    v = make_float4(hd::kv_sanitize_lane(v.x), hd::kv_sanitize_lane(v.y),
                    hd::kv_sanitize_lane(v.z), hd::kv_sanitize_lane(v.w));
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    const __half hs = __float2half_rn(hd::kv_block_scale(amax, 7.0f));
    const float fs  = __half2float(hs);
    const float inv = (fs > 0.0f) ? (1.0f / fs) : 0.0f;
    const int n0 = static_cast<int>(fminf(fmaxf(rintf(v.x * inv), -8.0f), 7.0f)) + 8;
    const int n1 = static_cast<int>(fminf(fmaxf(rintf(v.y * inv), -8.0f), 7.0f)) + 8;
    const int n2 = static_cast<int>(fminf(fmaxf(rintf(v.z * inv), -8.0f), 7.0f)) + 8;
    const int n3 = static_cast<int>(fminf(fmaxf(rintf(v.w * inv), -8.0f), 7.0f)) + 8;
    uchar2 packed;
    packed.x = static_cast<unsigned char>((n0 & 15) | ((n1 & 15) << 4));
    packed.y = static_cast<unsigned char>((n2 & 15) | ((n3 & 15) << 4));
    *reinterpret_cast<uchar2*>(q_out + row_idx * (Dh >> 1u) + lane * 2u) = packed;
    if (Dh == 128u) {
        union { __half h; uint16_t u; } hu;
        hu.h = hs;
        const uint32_t hv = static_cast<uint32_t>(hu.u);
        const uint32_t s0 = __shfl(hv,  0, 32) | (__shfl(hv,  8, 32) << 16u);
        const uint32_t s1 = __shfl(hv, 16, 32) | (__shfl(hv, 24, 32) << 16u);
        if (lane == 0u) {
            __half* sp = s_out + row_idx * 4ULL;
            if ((reinterpret_cast<uintptr_t>(sp) & 7ULL) == 0ULL) {
                *reinterpret_cast<uint2*>(sp) = make_uint2(s0, s1);
            } else {
                *reinterpret_cast<uint32_t*>(sp)      = s0;
                *reinterpret_cast<uint32_t*>(sp + 2u) = s1;
            }
        }
    } else if ((lane & 7u) == 0u) {
        s_out[row_idx * (Dh >> 5u) + (lane >> 3u)] = hs;
    }
}

__device__ __forceinline__ void load_committed_kv(uint32_t pos,
                                                  uint32_t kvh,
                                                  uint32_t lane,
                                                  uint32_t ref_pos,
                                                  bool is_full,
                                                  bool has_hot,
                                                  uint32_t kv_dtype,
                                                  uint32_t Hk,
                                                  uint32_t Dh,
                                                  uint32_t ring_cap,
                                                  uint32_t page_tokens,
                                                  const uint16_t* kv_cache_k,
                                                  const uint16_t* kv_cache_v,
                                                  const __half*   kv_scales_k,
                                                  const __half*   kv_scales_v,
                                                  const uint16_t* kv_hot_bf16,
                                                  const int32_t*  page_table,
                                                  float4& out_k,
                                                  float4& out_v,
                                                  bool& out_is_wht) {
    const uint32_t d4 = lane * 4u;
    if (kv_dtype == 0u) {
        const uint64_t row = kv_row_index(pos, kvh, is_full, Hk, ring_cap, page_tokens, page_table);
        out_k = ld_bf4(kv_cache_k + row * Dh + d4);
        out_v = ld_bf4(kv_cache_v + row * Dh + d4);
        out_is_wht = false;
        return;
    }
    if (key_is_in_hot_slab(pos, ref_pos, has_hot, kv_dtype) && kv_hot_bf16 != nullptr) {
        const uint32_t slot = (pos < 4u) ? pos : (4u + (pos & 63u));
        out_k = ld_bf4(kv_hot_bf16 + hot_row_offset(slot, 0u, kvh, Hk, Dh) + d4);
        out_v = ld_bf4(kv_hot_bf16 + hot_row_offset(slot, 1u, kvh, Hk, Dh) + d4);
        out_is_wht = false;
        return;
    }
    const uint64_t row  = kv_row_index(pos, kvh, is_full, Hk, ring_cap, page_tokens, page_table);
    const uint32_t kbsz = (kv_dtype == 1u) ? 32u : 16u;
    const uint32_t knb  = Dh / kbsz;
    const float sk      = __half2float(kv_scales_k[row * knb + d4 / kbsz]);
    const char4 kq      = *reinterpret_cast<const char4*>(reinterpret_cast<const int8_t*>(kv_cache_k) + row * Dh + d4);
    out_k = make_float4(static_cast<float>(kq.x) * sk, static_cast<float>(kq.y) * sk,
                        static_cast<float>(kq.z) * sk, static_cast<float>(kq.w) * sk);
    out_is_wht = kv_uses_wht(kv_dtype);

    const uint32_t vnb = Dh >> 5u;
    const float sv     = __half2float(kv_scales_v[row * vnb + (d4 >> 5u)]);
    if (kv_dtype == 3u) {
        const uchar2 vp = *reinterpret_cast<const uchar2*>(
            reinterpret_cast<const uint8_t*>(kv_cache_v) + row * (Dh >> 1u) + lane * 2u);
        out_v = make_float4(static_cast<float>(static_cast<int>(vp.x & 15u) - 8) * sv,
                            static_cast<float>(static_cast<int>(vp.x >> 4u) - 8) * sv,
                            static_cast<float>(static_cast<int>(vp.y & 15u) - 8) * sv,
                            static_cast<float>(static_cast<int>(vp.y >> 4u) - 8) * sv);
    } else {
        const char4 vq = *reinterpret_cast<const char4*>(
            reinterpret_cast<const int8_t*>(kv_cache_v) + row * Dh + d4);
        out_v = make_float4(static_cast<float>(vq.x) * sv, static_cast<float>(vq.y) * sv,
                            static_cast<float>(vq.z) * sv, static_cast<float>(vq.w) * sv);
    }
}

} // namespace magneto::k_attn
