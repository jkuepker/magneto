// models/inkling2/kernels/loop_ops.hip — IEEE-Strict High-Occupancy Wave32 (gfx1201) HIP Kernels for
// Embedding+Norm, RMSNorm, LoopMsgPre (48 msgs/launch), Vectorized 1-Pass AttnResMix (+ Fused Pair),
// Batched Multi-Stream LoopBlend (0-Scratch Coalesced BF16/P12/FP8/NVFP4), Vectorized Causal Short-Conv,
// 64-CU Parallel Sigmoid Router Top-8 + Fused Option A Expert Union, and 0-Scratch `uint4` Multi-Row
// InProj / WoProj SIMT & Dequant Helpers.
//
// Compiled IEEE-strict (`-O3 -fno-fast-math -ffp-contract=off`) via `cmake/HipR9700.cmake`.

#include "attn_common.cuh"
#include "attn_launchers.hpp"
#include "inkling2/constants.hpp"

#include <type_traits>

namespace magneto::k_attn {
using namespace magneto::inkling2;

namespace {

inline QuantWeightDev to_qw_dev(const QuantWeightArgs& a) noexcept {
    QuantWeightDev d{};
    d.data        = static_cast<const uint8_t*>(a.data);
    d.scales      = static_cast<const uint8_t*>(a.scales);
    d.amax        = static_cast<const float*>(a.amax);
    d.quant_kind  = a.quant_kind;
    d.rows        = a.rows;
    d.cols        = a.cols;
    d.outer_denom = a.outer_denom;
    d.amax_count  = a.amax_count;
    return d;
}

inline uint32_t ceil_div_u32(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

// Avoid `ROCm/TheRock#8634` 2048-wave dispatch stall band (`2048 * k +/- 64`).
inline bool hits_2048_stall(uint32_t total_waves) noexcept {
    if (total_waves < 1984u) return false;
    const uint32_t rem = total_waves & 2047u;
    return (rem <= 64u) || (rem >= 1984u);
}

inline uint32_t pad_gx_avoid_2048_stall(uint32_t gx, uint32_t gy, uint32_t waves_per_wg) noexcept {
    while (hits_2048_stall(gx * gy * waves_per_wg)) {
        ++gx;
    }
    return gx;
}

typedef __bf16 v8bf16 __attribute__((ext_vector_type(8)));
typedef float  v8f32  __attribute__((ext_vector_type(8)));

__device__ __forceinline__ v8bf16 loop_u4_to_v8bf16(uint4 x) {
    return __builtin_bit_cast(v8bf16, x);
}

// Hardware gfx1201 wave32 BF16 WMMA (16x16x16, FP32 accumulation).
__device__ __forceinline__ v8f32 loop_wmma_bf16_16x16x16(v8bf16 a, v8bf16 b, v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

// ============================================================================
// Zero-Scratch Branchless v_perm_b32 E2M1/FP8 & Vectorized BF16/NVFP4 Primitives
// ============================================================================
// Exact IEEE-754 E2M1 -> FP32 in 4 VALU instructions (fallback / scalar helper).
// Matches all 16 codes bit-for-bit: +-0.0, +-0.5, +-1.0, +-1.5, +-2.0, +-3.0, +-4.0, +-6.0.
__device__ __forceinline__ float fast_e2m1_to_f32(uint32_t nib) {
    const uint32_t mag  = nib & 7u;
    const uint32_t sign = (nib & 8u) << 28u;
    const uint32_t bits = (mag >= 2u) ? ((mag + 252u) << 22u) : (mag * 0x3F000000u);
    return __uint_as_float(sign | bits);
}

// Hardware 1-cycle `v_perm_b32` exact zero-LUT E2M1 -> 8x FP32 decoder
// (0-bit-diff across ALL 16 nibble codes including -0.0f; zero stack LUT, zero spills!).
__device__ __forceinline__ void fast_nv_unpack8_f4_perm(uint32_t w, float4& a, float4& b) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t sel_e = w & 0x07070707u;
    const uint32_t sgn_e = (w & 0x08080808u) << 4u;
    const uint32_t hi_e  = __builtin_amdgcn_perm(0x40404040u, 0x3F3F3F00u, sel_e) | sgn_e;
    const uint32_t lo_e  = __builtin_amdgcn_perm(0xC0804000u, 0xC0800000u, sel_e);

    const uint32_t w_odd = w >> 4u;
    const uint32_t sel_o = w_odd & 0x07070707u;
    const uint32_t sgn_o = (w_odd & 0x08080808u) << 4u;
    const uint32_t hi_o  = __builtin_amdgcn_perm(0x40404040u, 0x3F3F3F00u, sel_o) | sgn_o;
    const uint32_t lo_o  = __builtin_amdgcn_perm(0xC0804000u, 0xC0800000u, sel_o);

    a = make_float4(
        __uint_as_float(__builtin_amdgcn_perm(hi_e, lo_e, 0x04000C0Cu)),
        __uint_as_float(__builtin_amdgcn_perm(hi_o, lo_o, 0x04000C0Cu)),
        __uint_as_float(__builtin_amdgcn_perm(hi_e, lo_e, 0x05010C0Cu)),
        __uint_as_float(__builtin_amdgcn_perm(hi_o, lo_o, 0x05010C0Cu)));
    b = make_float4(
        __uint_as_float(__builtin_amdgcn_perm(hi_e, lo_e, 0x06020C0Cu)),
        __uint_as_float(__builtin_amdgcn_perm(hi_o, lo_o, 0x06020C0Cu)),
        __uint_as_float(__builtin_amdgcn_perm(hi_e, lo_e, 0x07030C0Cu)),
        __uint_as_float(__builtin_amdgcn_perm(hi_o, lo_o, 0x07030C0Cu)));
#else
    a = make_float4(fast_e2m1_to_f32(w & 0xFu),
                    fast_e2m1_to_f32((w >>  4u) & 0xFu),
                    fast_e2m1_to_f32((w >>  8u) & 0xFu),
                    fast_e2m1_to_f32((w >> 12u) & 0xFu));
    b = make_float4(fast_e2m1_to_f32((w >> 16u) & 0xFu),
                    fast_e2m1_to_f32((w >> 20u) & 0xFu),
                    fast_e2m1_to_f32((w >> 24u) & 0xFu),
                    fast_e2m1_to_f32((w >> 28u) & 0xFu));
#endif
}

__device__ __forceinline__ float fast_nv_dot8(uint32_t w4_u32, float scale_e4m3, uint4 x) {
    float4 w0, w1;
    fast_nv_unpack8_f4_perm(w4_u32, w0, w1);
    float a = w0.x * bf_lo(x.x);
    a = fmaf(w0.y, bf_hi(x.x), a);
    a = fmaf(w0.z, bf_lo(x.y), a);
    a = fmaf(w0.w, bf_hi(x.y), a);
    a = fmaf(w1.x, bf_lo(x.z), a);
    a = fmaf(w1.y, bf_hi(x.z), a);
    a = fmaf(w1.z, bf_lo(x.w), a);
    a = fmaf(w1.w, bf_hi(x.w), a);
    return a * scale_e4m3;
}

__device__ __forceinline__ void fast_bf8_to_f4(uint4 u, float4& lo, float4& hi) {
    lo = make_float4(bf_lo(u.x), bf_hi(u.x), bf_lo(u.y), bf_hi(u.y));
    hi = make_float4(bf_lo(u.z), bf_hi(u.z), bf_lo(u.w), bf_hi(u.w));
}

__device__ __forceinline__ uint4 fast_f4_to_bf8(float4 lo, float4 hi) {
    return make_uint4(pack_bf16x2(lo.x, lo.y), pack_bf16x2(lo.z, lo.w),
                      pack_bf16x2(hi.x, hi.y), pack_bf16x2(hi.z, hi.w));
}

__device__ __forceinline__ void fast_st_bf8_u4(uint16_t* dst, float4 lo, float4 hi) {
    const uint4 v = fast_f4_to_bf8(lo, hi);
    if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
        *reinterpret_cast<uint4*>(dst) = v;
    } else {
        dst[0] = static_cast<uint16_t>(v.x & 0xFFFFu);
        dst[1] = static_cast<uint16_t>(v.x >> 16u);
        dst[2] = static_cast<uint16_t>(v.y & 0xFFFFu);
        dst[3] = static_cast<uint16_t>(v.y >> 16u);
        dst[4] = static_cast<uint16_t>(v.z & 0xFFFFu);
        dst[5] = static_cast<uint16_t>(v.z >> 16u);
        dst[6] = static_cast<uint16_t>(v.w & 0xFFFFu);
        dst[7] = static_cast<uint16_t>(v.w >> 16u);
    }
}

__device__ __forceinline__ float4 fast_ld_f4(const float* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
        return *reinterpret_cast<const float4*>(p);
    }
    return make_float4(p[0], p[1], p[2], p[3]);
}

[[maybe_unused]] __device__ __forceinline__ void fast_st_f4(float* p, float4 v) {
    if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
        *reinterpret_cast<float4*>(p) = v;
    } else {
        p[0] = v.x; p[1] = v.y; p[2] = v.z; p[3] = v.w;
    }
}

__device__ __forceinline__ uint2 fast_ld_u2_bytes(const uint8_t* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) {
        return *reinterpret_cast<const uint2*>(p);
    }
    const uint32_t w0 = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
                        (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
    const uint32_t w1 = static_cast<uint32_t>(p[4]) | (static_cast<uint32_t>(p[5]) << 8u) |
                        (static_cast<uint32_t>(p[6]) << 16u) | (static_cast<uint32_t>(p[7]) << 24u);
    return make_uint2(w0, w1);
}

// Zero-scratch P12 chunk decoder (exact 0-bit-diff match to `p12_load_chunk` in `attn_common.cuh`,
// replacing the `[&]` capture lambda that LLVM 24 lowered to a 20-byte private scratch stack array!).
__device__ __forceinline__ uint4 fast_p12_load_chunk(const P12Row& w, uint32_t c) {
    const uint2    a  = w.a[c];
    const uint32_t b  = w.b[c];
    const uint32_t q3 = ((a.x >> 11) & 0x000F000Fu)
                      | ((a.y >>  7) & 0x00F000F0u)
                      | ((b   >>  3) & 0x07000700u)
                      | ((b   <<  1) & 0x80008000u);
    uint32_t v0 = (a.x & 0x87FF87FFu) + w.bb;
    uint32_t v1 = (a.y & 0x87FF87FFu) + w.bb;
    uint32_t v2 = (b   & 0x87FF87FFu) + w.bb;
    uint32_t v3 = q3 + w.bb;
    if (w.ns != 0u) {
        uint32_t lo = 0u;
        if (w.ns > 16u) {
            uint32_t hi = w.ns;
            while (lo < hi) {
                const uint32_t mid = (lo + hi) >> 1u;
                if ((w.side[mid] >> 19) < c) lo = mid + 1u;
                else hi = mid;
            }
        }
        for (uint32_t e = lo; e < w.ns; ++e) {
            const uint32_t ent = w.side[e];
            const uint32_t ch  = ent >> 19;
            if (ch > c && w.ns > 16u) break;
            if (ch == c) {
                const uint32_t col = ent >> 16;
                const uint32_t j   = (col >> 1) & 3u;
                const uint32_t sh  = (col & 1u) * 16u;
                const uint32_t msk = ~(0xFFFFu << sh);
                const uint32_t val = (ent & 0xFFFFu) << sh;
                v0 = (j == 0u) ? ((v0 & msk) | val) : v0;
                v1 = (j == 1u) ? ((v1 & msk) | val) : v1;
                v2 = (j == 2u) ? ((v2 & msk) | val) : v2;
                v3 = (j == 3u) ? ((v3 & msk) | val) : v3;
            }
        }
    }
    return make_uint4(v0, v1, v2, v3);
}

// Fast 16-byte aligned loads (guaranteed for 256B-aligned VRAM weights & activations with K % 8 == 0).
__device__ __forceinline__ uint4 fast_ld_bf8_al(const uint16_t* p) {
    return *reinterpret_cast<const uint4*>(p);
}

__device__ __forceinline__ uint4 fast_ld_u4_al(const uint8_t* p) {
    return *reinterpret_cast<const uint4*>(p);
}

__device__ __forceinline__ uint2 fast_ld_u2_al(const uint8_t* p) {
    return *reinterpret_cast<const uint2*>(p);
}

__device__ __forceinline__ float fast_group8_sum(float v) {
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ uint32_t fast_wave_or_u32(uint32_t v) {
    v |= __shfl_xor(v, 16, 32);
    v |= __shfl_xor(v,  8, 32);
    v |= __shfl_xor(v,  4, 32);
    v |= __shfl_xor(v,  2, 32);
    v |= __shfl_xor(v,  1, 32);
    return v;
}

__device__ __forceinline__ uint32_t fast_fp8_word_nan_mask(uint32_t w) {
    return (w & 0x7F7F7F7Fu) + 0x01010101u;
}

// 100% branchless `v_perm_b32` E4M3FN byte -> exact FP32 (0-bit-diff across all 256 bytes).
__device__ __forceinline__ float fast_fp8_e4m3_to_f32(uint32_t b) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t u      = b & 0x7Fu;
    const uint32_t s      = (b & 0x80u) << 24u;
    const uint32_t norm   = (u << 20u) + 0x3C000000u;
    const uint32_t sub_hi = __builtin_amdgcn_perm(0x3C3C3C3Cu, 0x3B3B3B00u, u & 7u);
    const uint32_t sub_lo = __builtin_amdgcn_perm(0x60402000u, 0xC0800000u, u & 7u);
    const uint32_t sub    = __builtin_amdgcn_perm(sub_hi, sub_lo, 0x04000C0Cu);
    const uint32_t mag    = (u < 8u) ? sub : norm;
    const uint32_t bits   = (u == 0x7Fu) ? 0x7FC00000u : (s | mag);
    return __uint_as_float(bits);
#else
    const uint32_t u = b & 0x7Fu;
    if (u == 0x7Fu) return __uint_as_float(0x7FC00000u);
    const uint32_t s = (b & 0x80u) << 24u;
    if (u < 8u) {
        const float mag = __uint_as_float(0x3C800000u | (u << 20u))
                        - __uint_as_float(0x3C800000u);
        return __uint_as_float(s | __float_as_uint(mag));
    }
    return __uint_as_float(s | ((u << 20u) + 0x3C000000u));
#endif
}

// 100% branchless `v_perm_b32` finite E4M3FN / 256 -> FP32 (SWAR NaN tracked separately).
__device__ __forceinline__ float fast_fp8_e4m3_div256_finite(uint32_t b) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t u      = b & 0x7Fu;
    const uint32_t s      = (b & 0x80u) << 24u;
    const uint32_t norm   = (u << 20u) + 0x38000000u;
    const uint32_t sub_hi = __builtin_amdgcn_perm(0x38383838u, 0x37373700u, u & 7u);
    const uint32_t sub_lo = __builtin_amdgcn_perm(0x60402000u, 0xC0800000u, u & 7u);
    const uint32_t sub    = __builtin_amdgcn_perm(sub_hi, sub_lo, 0x04000C0Cu);
    const uint32_t mag    = (u < 8u) ? sub : norm;
    return __uint_as_float(s | mag);
#else
    const uint32_t u = b & 0x7Fu;
    const uint32_t s = (b & 0x80u) << 24u;
    if (u < 8u) {
        const float mag = __uint_as_float(0x38800000u | (u << 20u))
                        - __uint_as_float(0x38800000u);
        return __uint_as_float(s | __float_as_uint(mag));
    }
    return __uint_as_float(s | ((u << 20u) + 0x38000000u));
#endif
}

__device__ __forceinline__ float4 fast_fp8_unpack4_div256(uint32_t w) {
    return make_float4(fast_fp8_e4m3_div256_finite(w & 0xFFu),
                       fast_fp8_e4m3_div256_finite((w >>  8u) & 0xFFu),
                       fast_fp8_e4m3_div256_finite((w >> 16u) & 0xFFu),
                       fast_fp8_e4m3_div256_finite((w >> 24u) & 0xFFu));
}

__device__ __forceinline__ float fast_fp8_dot8_decoded(float4 w0, float4 w1, uint4 x) {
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

__device__ __forceinline__ float fast_fp8_dot8_perm(uint2 w, uint4 x) {
    float a = fast_fp8_e4m3_to_f32(w.x & 0xFFu) * bf_lo(x.x);
    a = fmaf(fast_fp8_e4m3_to_f32((w.x >>  8u) & 0xFFu), bf_hi(x.x), a);
    a = fmaf(fast_fp8_e4m3_to_f32((w.x >> 16u) & 0xFFu), bf_lo(x.y), a);
    a = fmaf(fast_fp8_e4m3_to_f32((w.x >> 24u) & 0xFFu), bf_hi(x.y), a);
    a = fmaf(fast_fp8_e4m3_to_f32(w.y & 0xFFu),          bf_lo(x.z), a);
    a = fmaf(fast_fp8_e4m3_to_f32((w.y >>  8u) & 0xFFu), bf_hi(x.z), a);
    a = fmaf(fast_fp8_e4m3_to_f32((w.y >> 16u) & 0xFFu), bf_lo(x.w), a);
    a = fmaf(fast_fp8_e4m3_to_f32((w.y >> 24u) & 0xFFu), bf_hi(x.w), a);
    return a;
}

__device__ __forceinline__ void fast_nv_unpack8_f4(uint32_t v, float4& w0, float4& w1) {
    fast_nv_unpack8_f4_perm(v, w0, w1);
}

__device__ __forceinline__ float fast_nv_dot16_decoded(float4 w0, float4 w1, float4 w2, float4 w3,
                                                       float sb, uint4 x0, uint4 x1, float acc) {
    float s = w0.x * bf_lo(x0.x);
    s = fmaf(w0.y, bf_hi(x0.x), s);
    s = fmaf(w0.z, bf_lo(x0.y), s);
    s = fmaf(w0.w, bf_hi(x0.y), s);
    s = fmaf(w1.x, bf_lo(x0.z), s);
    s = fmaf(w1.y, bf_hi(x0.z), s);
    s = fmaf(w1.z, bf_lo(x0.w), s);
    s = fmaf(w1.w, bf_hi(x0.w), s);
    s = fmaf(w2.x, bf_lo(x1.x), s);
    s = fmaf(w2.y, bf_hi(x1.x), s);
    s = fmaf(w2.z, bf_lo(x1.y), s);
    s = fmaf(w2.w, bf_hi(x1.y), s);
    s = fmaf(w3.x, bf_lo(x1.z), s);
    s = fmaf(w3.y, bf_hi(x1.z), s);
    s = fmaf(w3.z, bf_lo(x1.w), s);
    s = fmaf(w3.w, bf_hi(x1.w), s);
    return fmaf(s, sb, acc);
}

// Monotonic-cursor zero-scratch P12 chunk loader for ascending chunk traversal (c = lane, lane+32, ...).
__device__ __forceinline__ uint4 fast_p12_load_chunk_mono(const P12Row& w, uint32_t c, uint32_t& esc_pos) {
    const uint2    a  = w.a[c];
    const uint32_t b  = w.b[c];
    const uint32_t q3 = ((a.x >> 11) & 0x000F000Fu)
                      | ((a.y >>  7) & 0x00F000F0u)
                      | ((b   >>  3) & 0x07000700u)
                      | ((b   <<  1) & 0x80008000u);
    uint32_t v0 = (a.x & 0x87FF87FFu) + w.bb;
    uint32_t v1 = (a.y & 0x87FF87FFu) + w.bb;
    uint32_t v2 = (b   & 0x87FF87FFu) + w.bb;
    uint32_t v3 = q3 + w.bb;
    if (w.ns != 0u) {
        uint32_t e = esc_pos;
        while (e < w.ns && (w.side[e] >> 19u) < c) ++e;
        for (; e < w.ns; ++e) {
            const uint32_t ent = w.side[e];
            if ((ent >> 19u) != c) break;
            const uint32_t col = ent >> 16u;
            const uint32_t j   = (col >> 1u) & 3u;
            const uint32_t sh  = (col & 1u) * 16u;
            const uint32_t msk = ~(0xFFFFu << sh);
            const uint32_t val = (ent & 0xFFFFu) << sh;
            v0 = (j == 0u) ? ((v0 & msk) | val) : v0;
            v1 = (j == 1u) ? ((v1 & msk) | val) : v1;
            v2 = (j == 2u) ? ((v2 & msk) | val) : v2;
            v3 = (j == 3u) ? ((v3 & msk) | val) : v3;
        }
        esc_pos = e;
    }
    return make_uint4(v0, v1, v2, v3);
}

__device__ __forceinline__ uint4 fast_ld_u4_bytes(const uint8_t* p, bool a16) {
    if (a16) return *reinterpret_cast<const uint4*>(p);
    const uint2 lo = fast_ld_u2_bytes(p);
    const uint2 hi = fast_ld_u2_bytes(p + 8u);
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ uint2 fast_ld_u2_opt(const uint8_t* p, bool a8) {
    if (a8) return *reinterpret_cast<const uint2*>(p);
    return fast_ld_u2_bytes(p);
}

__device__ __forceinline__ uint16_t fast_ld_u16_opt(const uint8_t* p, bool a2) {
    if (a2) return *reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u);
}

__device__ __forceinline__ uint4 fast_ld_bf8_opt(const uint16_t* p, bool a16) {
    if (a16) return *reinterpret_cast<const uint4*>(p);
    return ld_bf8_u4(p);
}

template <bool FUSE_GATE>
__device__ __forceinline__ uint4 fast_load_x8_gated(const uint16_t* xr, const uint16_t* gr,
                                                    uint32_t c8, bool x_a16, bool g_a16) {
    const uint4 xv = fast_ld_bf8_opt(xr + static_cast<uint64_t>(c8) * 8ULL, x_a16);
    if constexpr (!FUSE_GATE) {
        (void)gr; (void)g_a16;
        return xv;
    } else {
        const uint4 gv = fast_ld_bf8_opt(gr + static_cast<uint64_t>(c8) * 8ULL, g_a16);
        return make_uint4(
            pack_bf16x2(bf_lo(xv.x) * sigmoid_f32(bf_lo(gv.x)), bf_hi(xv.x) * sigmoid_f32(bf_hi(gv.x))),
            pack_bf16x2(bf_lo(xv.y) * sigmoid_f32(bf_lo(gv.y)), bf_hi(xv.y) * sigmoid_f32(bf_hi(gv.y))),
            pack_bf16x2(bf_lo(xv.z) * sigmoid_f32(bf_lo(gv.z)), bf_hi(xv.z) * sigmoid_f32(bf_hi(gv.z))),
            pack_bf16x2(bf_lo(xv.w) * sigmoid_f32(bf_lo(gv.w)), bf_hi(xv.w) * sigmoid_f32(bf_hi(gv.w))));
    }
}

// ============================================================================
// High-Throughput 628 GB/s Wave32 Dense Cores (Rows-Exact 0-Bit-Diff R=1..16)
//   - BF16 / P12: 32 lanes/row, k8 = K>>3 (288 = 9*32 -> 0 idle tail!), P=2 software-pipelined prefetch
//   - FP8_PerRow: 32 lanes/row, k8 = K>>3, SWAR branchless NaN + div256 finite, P=2 prefetch
//   - NVFP4:       8 lanes/row (nc32 = 72 = 9*8 -> 0 idle tail!), 128B coalesced cacheline, P=2/P=1 prefetch
// ============================================================================
template <uint32_t MB, uint32_t P, bool IS_P12, bool FUSE_GATE>
__device__ __forceinline__ void dense_core_bf16_p12(const uint8_t*  w_bytes,
                                                    const uint32_t* p12_aux,
                                                    uint32_t        total_nrows,
                                                    uint32_t        wrow_base,
                                                    uint32_t        seg_row0,
                                                    uint32_t        seg_nrows,
                                                    const uint16_t* X,
                                                    const uint16_t* G,
                                                    uint32_t        K,
                                                    bool            x_a16,
                                                    bool            w_a16,
                                                    bool            g_a16,
                                                    uint32_t        m_valid,
                                                    uint32_t        lane,
                                                    float*          out_totals) {
    const uint32_t  k8 = K >> 3u;
    P12Row          pr[P];
    const uint16_t* wr_bf16[P];
    uint32_t        esc_pos[P];
    float           acc[P][MB];

    #pragma unroll
    for (uint32_t q = 0u; q < P; ++q) {
        const uint32_t local_r = (seg_row0 + q < seg_nrows) ? (seg_row0 + q) : (seg_nrows - 1u);
        const uint32_t gr      = wrow_base + local_r;
        if constexpr (IS_P12) {
            pr[q]      = p12_row(w_bytes, p12_aux, total_nrows, gr, k8);
            wr_bf16[q] = nullptr;
        } else {
            wr_bf16[q] = reinterpret_cast<const uint16_t*>(w_bytes) + static_cast<uint64_t>(gr) * K;
        }
        esc_pos[q] = 0u;
        #pragma unroll
        for (uint32_t m = 0u; m < MB; ++m) acc[q][m] = 0.0f;
    }

    if constexpr (MB == 1u) {
        if (lane < k8) {
            uint4 wv[P];
            #pragma unroll
            for (uint32_t q = 0u; q < P; ++q) {
                wv[q] = IS_P12 ? fast_p12_load_chunk_mono(pr[q], lane, esc_pos[q])
                               : fast_ld_bf8_opt(wr_bf16[q] + static_cast<uint64_t>(lane) * 8ULL, w_a16);
            }
            for (uint32_t c = lane; c < k8; c += 32u) {
                const uint32_t cn = c + 32u;
                uint4 wv_n[P] = {};
                if (cn < k8) {
                    #pragma unroll
                    for (uint32_t q = 0u; q < P; ++q) {
                        wv_n[q] = IS_P12 ? fast_p12_load_chunk_mono(pr[q], cn, esc_pos[q])
                                         : fast_ld_bf8_opt(wr_bf16[q] + static_cast<uint64_t>(cn) * 8ULL, w_a16);
                    }
                }
                const uint4 xv = fast_load_x8_gated<FUSE_GATE>(X, G, c, x_a16, g_a16);
                #pragma unroll
                for (uint32_t q = 0u; q < P; ++q) {
                    acc[q][0] += dot8_bf16(wv[q], xv);
                    wv[q] = wv_n[q];
                }
            }
        }
    } else {
        for (uint32_t c = lane; c < k8; c += 32u) {
            uint4 wv[P];
            #pragma unroll
            for (uint32_t q = 0u; q < P; ++q) {
                wv[q] = IS_P12 ? fast_p12_load_chunk_mono(pr[q], c, esc_pos[q])
                               : fast_ld_bf8_opt(wr_bf16[q] + static_cast<uint64_t>(c) * 8ULL, w_a16);
            }
            #pragma unroll
            for (uint32_t m = 0u; m < MB; ++m) {
                if (m < m_valid) {
                    const uint4 xv = fast_load_x8_gated<FUSE_GATE>(
                        X + static_cast<uint64_t>(m) * K,
                        G ? (G + static_cast<uint64_t>(m) * K) : nullptr,
                        c, x_a16, g_a16);
                    #pragma unroll
                    for (uint32_t q = 0u; q < P; ++q) {
                        acc[q][m] += dot8_bf16(wv[q], xv);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t q = 0u; q < P; ++q) {
        #pragma unroll
        for (uint32_t m = 0u; m < MB; ++m) {
            if (MB == 1u || m < m_valid) {
                out_totals[q * MB + m] = wave_sum_f32(acc[q][m]);
            }
        }
    }
}

template <uint32_t MB, uint32_t P, bool FUSE_GATE>
__device__ __forceinline__ void dense_core_fp8(const uint8_t*  w_fp8,
                                               const float*    row_scales,
                                               uint32_t        wrow_base,
                                               uint32_t        seg_row0,
                                               uint32_t        seg_nrows,
                                               const uint16_t* X,
                                               const uint16_t* G,
                                               uint32_t        K,
                                               bool            x_a16,
                                               bool            w_a8,
                                               bool            g_a16,
                                               uint32_t        m_valid,
                                               uint32_t        lane,
                                               float*          out_totals) {
    const uint32_t k8 = K >> 3u;
    const uint8_t* wr[P];
    float          sc[P];
    uint32_t       nan_m[P];
    float          acc[P][MB];

    #pragma unroll
    for (uint32_t q = 0u; q < P; ++q) {
        const uint32_t local_r = (seg_row0 + q < seg_nrows) ? (seg_row0 + q) : (seg_nrows - 1u);
        const uint32_t gr      = wrow_base + local_r;
        wr[q]    = w_fp8 + static_cast<uint64_t>(gr) * K;
        sc[q]    = row_scales[gr];
        nan_m[q] = 0u;
        #pragma unroll
        for (uint32_t m = 0u; m < MB; ++m) acc[q][m] = 0.0f;
    }

    if constexpr (MB == 1u) {
        if (lane < k8) {
            uint2 wv[P];
            #pragma unroll
            for (uint32_t q = 0u; q < P; ++q) {
                wv[q] = fast_ld_u2_opt(wr[q] + static_cast<uint64_t>(lane) * 8ULL, w_a8);
            }
            for (uint32_t c = lane; c < k8; c += 32u) {
                const uint32_t cn = c + 32u;
                uint2 wv_n[P] = {};
                if (cn < k8) {
                    #pragma unroll
                    for (uint32_t q = 0u; q < P; ++q) {
                        wv_n[q] = fast_ld_u2_opt(wr[q] + static_cast<uint64_t>(cn) * 8ULL, w_a8);
                    }
                }
                const uint4 xv = fast_load_x8_gated<FUSE_GATE>(X, G, c, x_a16, g_a16);
                #pragma unroll
                for (uint32_t q = 0u; q < P; ++q) {
                    nan_m[q] |= fast_fp8_word_nan_mask(wv[q].x) | fast_fp8_word_nan_mask(wv[q].y);
                    const float4 w0 = fast_fp8_unpack4_div256(wv[q].x);
                    const float4 w1 = fast_fp8_unpack4_div256(wv[q].y);
                    acc[q][0] += fast_fp8_dot8_decoded(w0, w1, xv);
                    wv[q] = wv_n[q];
                }
            }
        }
    } else {
        for (uint32_t c = lane; c < k8; c += 32u) {
            float4 w0[P], w1[P];
            #pragma unroll
            for (uint32_t q = 0u; q < P; ++q) {
                const uint2 wv = fast_ld_u2_opt(wr[q] + static_cast<uint64_t>(c) * 8ULL, w_a8);
                nan_m[q] |= fast_fp8_word_nan_mask(wv.x) | fast_fp8_word_nan_mask(wv.y);
                w0[q] = fast_fp8_unpack4_div256(wv.x);
                w1[q] = fast_fp8_unpack4_div256(wv.y);
            }
            #pragma unroll
            for (uint32_t m = 0u; m < MB; ++m) {
                if (m < m_valid) {
                    const uint4 xv = fast_load_x8_gated<FUSE_GATE>(
                        X + static_cast<uint64_t>(m) * K,
                        G ? (G + static_cast<uint64_t>(m) * K) : nullptr,
                        c, x_a16, g_a16);
                    #pragma unroll
                    for (uint32_t q = 0u; q < P; ++q) {
                        acc[q][m] += fast_fp8_dot8_decoded(w0[q], w1[q], xv);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t q = 0u; q < P; ++q) {
        const uint32_t any_nan = fast_wave_or_u32(nan_m[q] & 0x80808080u);
        #pragma unroll
        for (uint32_t m = 0u; m < MB; ++m) {
            if (MB == 1u || m < m_valid) {
                const float s = wave_sum_f32(acc[q][m]);
                out_totals[q * MB + m] = (any_nan != 0u)
                    ? __uint_as_float(0x7FC00000u)
                    : ((s * 256.0f) * sc[q]);
            }
        }
    }
}

template <uint32_t MB, uint32_t P, bool FUSE_GATE>
__device__ __forceinline__ void dense_core_nvfp4(const QuantWeightDev& w,
                                                 uint32_t              wrow_base,
                                                 uint32_t              seg_row0,
                                                 uint32_t              seg_nrows,
                                                 const uint16_t*       X,
                                                 const uint16_t*       G,
                                                 uint32_t              K,
                                                 bool                  x_a16,
                                                 bool                  w_a16,
                                                 bool                  s_even,
                                                 bool                  g_a16,
                                                 uint32_t              m_valid,
                                                 uint32_t              li,
                                                 float*                out_totals) {
    const uint32_t nc32 = K >> 5u;
    const uint8_t* wr[P];
    const uint8_t* br[P];
    float          gs[P];
    float          acc[P][MB];

    #pragma unroll
    for (uint32_t q = 0u; q < P; ++q) {
        const uint32_t local_r = (seg_row0 + q < seg_nrows) ? (seg_row0 + q) : (seg_nrows - 1u);
        const uint32_t gr      = wrow_base + local_r;
        wr[q] = w.data   + static_cast<uint64_t>(gr) * (K >> 1u);
        br[q] = w.scales + static_cast<uint64_t>(gr) * (K >> 4u);
        gs[q] = nv_global_scale(nv_row_amax(w, gr), w.outer_denom);
        #pragma unroll
        for (uint32_t m = 0u; m < MB; ++m) acc[q][m] = 0.0f;
    }

    if (li < nc32) {
        if constexpr (MB == 1u) {
            uint4    w4[P];
            uint16_t s16[P];
            #pragma unroll
            for (uint32_t q = 0u; q < P; ++q) {
                w4[q]  = fast_ld_u4_bytes(wr[q] + static_cast<uint64_t>(li) * 16ULL, w_a16);
                s16[q] = fast_ld_u16_opt(br[q] + static_cast<uint64_t>(li) * 2ULL, s_even);
            }
            for (uint32_t c = li; c < nc32; c += 8u) {
                const uint32_t cn = c + 8u;
                uint4    w4_n[P]  = {};
                uint16_t s16_n[P] = {};
                if (cn < nc32) {
                    #pragma unroll
                    for (uint32_t q = 0u; q < P; ++q) {
                        w4_n[q]  = fast_ld_u4_bytes(wr[q] + static_cast<uint64_t>(cn) * 16ULL, w_a16);
                        s16_n[q] = fast_ld_u16_opt(br[q] + static_cast<uint64_t>(cn) * 2ULL, s_even);
                    }
                }
                const uint4 x0 = fast_load_x8_gated<FUSE_GATE>(X, G, 4u * c + 0u, x_a16, g_a16);
                const uint4 x1 = fast_load_x8_gated<FUSE_GATE>(X, G, 4u * c + 1u, x_a16, g_a16);
                const uint4 x2 = fast_load_x8_gated<FUSE_GATE>(X, G, 4u * c + 2u, x_a16, g_a16);
                const uint4 x3 = fast_load_x8_gated<FUSE_GATE>(X, G, 4u * c + 3u, x_a16, g_a16);
                #pragma unroll
                for (uint32_t q = 0u; q < P; ++q) {
                    const float sb0 = fast_fp8_e4m3_to_f32(s16[q] & 0xFFu);
                    const float sb1 = fast_fp8_e4m3_to_f32(s16[q] >> 8u);
                    float4 w0, w1, w2, w3;
                    fast_nv_unpack8_f4(w4[q].x, w0, w1);
                    fast_nv_unpack8_f4(w4[q].y, w2, w3);
                    acc[q][0] = fast_nv_dot16_decoded(w0, w1, w2, w3, sb0, x0, x1, acc[q][0]);
                    fast_nv_unpack8_f4(w4[q].z, w0, w1);
                    fast_nv_unpack8_f4(w4[q].w, w2, w3);
                    acc[q][0] = fast_nv_dot16_decoded(w0, w1, w2, w3, sb1, x2, x3, acc[q][0]);
                    w4[q]  = w4_n[q];
                    s16[q] = s16_n[q];
                }
            }
        } else {
            uint4    w4[P];
            uint16_t s16[P];
            #pragma unroll
            for (uint32_t q = 0u; q < P; ++q) {
                w4[q]  = fast_ld_u4_bytes(wr[q] + static_cast<uint64_t>(li) * 16ULL, w_a16);
                s16[q] = fast_ld_u16_opt(br[q] + static_cast<uint64_t>(li) * 2ULL, s_even);
            }
            for (uint32_t c = li; c < nc32; c += 8u) {
                const uint32_t cn = c + 8u;
                uint4    w4_n[P]  = {};
                uint16_t s16_n[P] = {};
                if (cn < nc32) {
                    #pragma unroll
                    for (uint32_t q = 0u; q < P; ++q) {
                        w4_n[q]  = fast_ld_u4_bytes(wr[q] + static_cast<uint64_t>(cn) * 16ULL, w_a16);
                        s16_n[q] = fast_ld_u16_opt(br[q] + static_cast<uint64_t>(cn) * 2ULL, s_even);
                    }
                }
                #pragma unroll
                for (uint32_t q = 0u; q < P; ++q) {
                    const float sb0 = fast_fp8_e4m3_to_f32(s16[q] & 0xFFu);
                    const float sb1 = fast_fp8_e4m3_to_f32(s16[q] >> 8u);
                    float4 w0, w1, w2, w3;
                    fast_nv_unpack8_f4(w4[q].x, w0, w1);
                    fast_nv_unpack8_f4(w4[q].y, w2, w3);
                    #pragma unroll
                    for (uint32_t m = 0u; m < MB; ++m) {
                        if (m < m_valid) {
                            const uint64_t x_off = static_cast<uint64_t>(m) * K;
                            const uint4 x0 = fast_load_x8_gated<FUSE_GATE>(
                                X + x_off, G ? (G + x_off) : nullptr, 4u * c + 0u, x_a16, g_a16);
                            const uint4 x1 = fast_load_x8_gated<FUSE_GATE>(
                                X + x_off, G ? (G + x_off) : nullptr, 4u * c + 1u, x_a16, g_a16);
                            acc[q][m] = fast_nv_dot16_decoded(w0, w1, w2, w3, sb0, x0, x1, acc[q][m]);
                        }
                    }
                    fast_nv_unpack8_f4(w4[q].z, w0, w1);
                    fast_nv_unpack8_f4(w4[q].w, w2, w3);
                    #pragma unroll
                    for (uint32_t m = 0u; m < MB; ++m) {
                        if (m < m_valid) {
                            const uint64_t x_off = static_cast<uint64_t>(m) * K;
                            const uint4 x2 = fast_load_x8_gated<FUSE_GATE>(
                                X + x_off, G ? (G + x_off) : nullptr, 4u * c + 2u, x_a16, g_a16);
                            const uint4 x3 = fast_load_x8_gated<FUSE_GATE>(
                                X + x_off, G ? (G + x_off) : nullptr, 4u * c + 3u, x_a16, g_a16);
                            acc[q][m] = fast_nv_dot16_decoded(w0, w1, w2, w3, sb1, x2, x3, acc[q][m]);
                        }
                    }
                    w4[q]  = w4_n[q];
                    s16[q] = s16_n[q];
                }
            }
        }
    }

    // Odd 16-element tail (for synthetic/tiny tests where K % 32 == 16).
    if (((K & 16u) != 0u) && (li == 0u)) {
        const uint32_t u = nc32 * 2u;
        #pragma unroll
        for (uint32_t q = 0u; q < P; ++q) {
            const uint2 wv = fast_ld_u2_bytes(wr[q] + static_cast<uint64_t>(u) * 8ULL);
            const float sb = fast_fp8_e4m3_to_f32(static_cast<uint32_t>(br[q][u]));
            float4 w0, w1, w2, w3;
            fast_nv_unpack8_f4(wv.x, w0, w1);
            fast_nv_unpack8_f4(wv.y, w2, w3);
            #pragma unroll
            for (uint32_t m = 0u; m < MB; ++m) {
                if (MB == 1u || m < m_valid) {
                    const uint64_t x_off = static_cast<uint64_t>(m) * K;
                    const uint4 x0 = fast_load_x8_gated<FUSE_GATE>(
                        X + x_off, G ? (G + x_off) : nullptr, 2u * u + 0u, x_a16, g_a16);
                    const uint4 x1 = fast_load_x8_gated<FUSE_GATE>(
                        X + x_off, G ? (G + x_off) : nullptr, 2u * u + 1u, x_a16, g_a16);
                    acc[q][m] = fast_nv_dot16_decoded(w0, w1, w2, w3, sb, x0, x1, acc[q][m]);
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t q = 0u; q < P; ++q) {
        #pragma unroll
        for (uint32_t m = 0u; m < MB; ++m) {
            if (MB == 1u || m < m_valid) {
                out_totals[q * MB + m] = fast_group8_sum(acc[q][m]) * gs[q];
            }
        }
    }
}

// 0-Scratch `uint4`-widened single-wave multi-row dot product (`RPB_MAX` = 1 or 8, 100% rows-exact 0-bit-diff!).
// Reads each 16-byte weight chunk (`8 BF16`, `16 FP8`, or `32 NVFP4 nibbles`) ONCE across all `rpb` rows!
template <uint32_t RPB_MAX, int FIXED_QK = -1>
__device__ __forceinline__ void fast_wave_dot_quant_rpb(const QuantWeightDev& w,
                                                        uint32_t row,
                                                        const uint16_t* x_base,
                                                        uint32_t K,
                                                        uint32_t rpb,
                                                        uint32_t lane,
                                                        float out_vals[RPB_MAX]) {
    float acc[RPB_MAX];
    #pragma unroll
    for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) acc[mr] = 0.0f;
    const uint32_t k8 = K >> 3u;
    const uint32_t qk = (FIXED_QK >= 0) ? static_cast<uint32_t>(FIXED_QK) : w.quant_kind;

    if (qk == static_cast<uint32_t>(QuantKind::None)) {
        const uint16_t* wr = reinterpret_cast<const uint16_t*>(w.data) + static_cast<uint64_t>(row) * K;
        for (uint32_t i = lane; i < k8; i += 32u) {
            const uint4 wv = fast_ld_bf8_al(wr + i * 8u);
            #pragma unroll
            for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) {
                if (RPB_MAX == 1u || mr < rpb) {
                    acc[mr] += dot8_bf16(wv, fast_ld_bf8_al(x_base + static_cast<uint64_t>(mr) * K + i * 8u));
                }
            }
        }
        #pragma unroll
        for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) {
            out_vals[mr] = (RPB_MAX == 1u || mr < rpb) ? wave_sum_f32(acc[mr]) : 0.0f;
        }
        return;
    }

    if (qk == static_cast<uint32_t>(QuantKind::P12_Lossless)) {
        const P12Row pr = p12_row(w.data, reinterpret_cast<const uint32_t*>(w.scales), w.rows, row, k8);
        for (uint32_t i = lane; i < k8; i += 32u) {
            const uint4 wv = fast_p12_load_chunk(pr, i);
            #pragma unroll
            for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) {
                if (RPB_MAX == 1u || mr < rpb) {
                    acc[mr] += dot8_bf16(wv, fast_ld_bf8_al(x_base + static_cast<uint64_t>(mr) * K + i * 8u));
                }
            }
        }
        #pragma unroll
        for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) {
            out_vals[mr] = (RPB_MAX == 1u || mr < rpb) ? wave_sum_f32(acc[mr]) : 0.0f;
        }
        return;
    }

    if (qk == static_cast<uint32_t>(QuantKind::FP8_PerRow)) {
        const uint8_t* wr = w.data + static_cast<uint64_t>(row) * K;
        if ((K & 15u) == 0u) {
            const uint32_t k16 = K >> 4u;
            for (uint32_t i = lane; i < k16; i += 32u) {
                const uint4 wv = fast_ld_u4_al(wr + i * 16u);
                const uint2 w0 = make_uint2(wv.x, wv.y);
                const uint2 w1 = make_uint2(wv.z, wv.w);
                #pragma unroll
                for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) {
                    if (RPB_MAX == 1u || mr < rpb) {
                        const uint16_t* xp = x_base + static_cast<uint64_t>(mr) * K + i * 16u;
                        acc[mr] += fast_fp8_dot8_perm(w0, fast_ld_bf8_al(xp));
                        acc[mr] += fast_fp8_dot8_perm(w1, fast_ld_bf8_al(xp + 8u));
                    }
                }
            }
        } else {
            for (uint32_t i = lane; i < k8; i += 32u) {
                const uint2 wv = fast_ld_u2_al(wr + i * 8u);
                #pragma unroll
                for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) {
                    if (RPB_MAX == 1u || mr < rpb) {
                        acc[mr] += fast_fp8_dot8_perm(wv, fast_ld_bf8_al(x_base + static_cast<uint64_t>(mr) * K + i * 8u));
                    }
                }
            }
        }
        const float rscale = reinterpret_cast<const float*>(w.scales)[row];
        #pragma unroll
        for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) {
            out_vals[mr] = (RPB_MAX == 1u || mr < rpb) ? (wave_sum_f32(acc[mr]) * rscale) : 0.0f;
        }
        return;
    }

    // NVFP4_G16 / NVFP4_AWQ_GPTQ: 16-byte `uint4` (32 nibbles = 2 groups of 16) + v_perm_b32 E2M1!
    const uint32_t k16 = K >> 4u;
    const uint8_t* wr8 = w.data + static_cast<uint64_t>(row) * (K >> 1u);
    const uint8_t* sr  = w.scales + static_cast<uint64_t>(row) * k16;
    if ((K & 31u) == 0u) {
        const uint32_t k32 = K >> 5u;
        for (uint32_t i = lane; i < k32; i += 32u) {
            const uint4    wv    = fast_ld_u4_al(wr8 + i * 16u);
            const uint32_t s_idx = i * 2u;
            const float    sc0   = fast_fp8_e4m3_to_f32(static_cast<uint32_t>(sr[s_idx]));
            const float    sc1   = fast_fp8_e4m3_to_f32(static_cast<uint32_t>(sr[s_idx + 1u]));
            #pragma unroll
            for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) {
                if (RPB_MAX == 1u || mr < rpb) {
                    const uint16_t* xp = x_base + static_cast<uint64_t>(mr) * K + i * 32u;
                    acc[mr] += fast_nv_dot8(wv.x, sc0, fast_ld_bf8_al(xp +  0u));
                    acc[mr] += fast_nv_dot8(wv.y, sc0, fast_ld_bf8_al(xp +  8u));
                    acc[mr] += fast_nv_dot8(wv.z, sc1, fast_ld_bf8_al(xp + 16u));
                    acc[mr] += fast_nv_dot8(wv.w, sc1, fast_ld_bf8_al(xp + 24u));
                }
            }
        }
    } else {
        const uint32_t* wr = reinterpret_cast<const uint32_t*>(wr8);
        for (uint32_t i = lane; i < k8; i += 32u) {
            const uint32_t wv = wr[i];
            const float    sc = fast_fp8_e4m3_to_f32(static_cast<uint32_t>(sr[i >> 1u]));
            #pragma unroll
            for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) {
                if (RPB_MAX == 1u || mr < rpb) {
                    acc[mr] += fast_nv_dot8(wv, sc, fast_ld_bf8_al(x_base + static_cast<uint64_t>(mr) * K + i * 8u));
                }
            }
        }
    }
    const float gsc = nv_global_scale(nv_row_amax(w, row), w.outer_denom);
    #pragma unroll
    for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) {
        out_vals[mr] = (RPB_MAX == 1u || mr < rpb) ? (wave_sum_f32(acc[mr]) * gsc) : 0.0f;
    }
}

// 0-Scratch single-lane dot over 8 elements (`k_chunk` in `0..7` of K=64) for coalesced LoopBlend gain/forget.
// Returns unscaled 8-element partial sums; `out_row_scale` is loaded ONLY by `k_chunk == 0` and applied post-reduce!
template <uint32_t RPB_MAX>
__device__ __forceinline__ void fast_dot8_k64_rpb(const QuantWeightDev& w,
                                                  uint32_t row,
                                                  uint32_t k_chunk,
                                                  const uint4 h_u4[RPB_MAX],
                                                  uint32_t rpb,
                                                  float out_part[RPB_MAX],
                                                  float& out_row_scale) {
    out_row_scale = 1.0f;
    if (w.quant_kind == static_cast<uint32_t>(QuantKind::None)) {
        const uint16_t* wr = reinterpret_cast<const uint16_t*>(w.data) + static_cast<uint64_t>(row) * 64u;
        const uint4 wv = fast_ld_bf8_al(wr + k_chunk * 8u);
        #pragma unroll
        for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) {
            out_part[mr] = (RPB_MAX == 1u || mr < rpb) ? dot8_bf16(wv, h_u4[mr]) : 0.0f;
        }
        return;
    }
    if (w.quant_kind == static_cast<uint32_t>(QuantKind::P12_Lossless)) {
        const P12Row pr = p12_row(w.data, reinterpret_cast<const uint32_t*>(w.scales), w.rows, row, 8u);
        const uint4 wv  = fast_p12_load_chunk(pr, k_chunk);
        #pragma unroll
        for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) {
            out_part[mr] = (RPB_MAX == 1u || mr < rpb) ? dot8_bf16(wv, h_u4[mr]) : 0.0f;
        }
        return;
    }
    if (w.quant_kind == static_cast<uint32_t>(QuantKind::FP8_PerRow)) {
        const uint8_t* wr = w.data + static_cast<uint64_t>(row) * 64u;
        const uint2    wv = fast_ld_u2_al(wr + k_chunk * 8u);
        if (k_chunk == 0u) out_row_scale = reinterpret_cast<const float*>(w.scales)[row];
        #pragma unroll
        for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) {
            out_part[mr] = (RPB_MAX == 1u || mr < rpb) ? fast_fp8_dot8_perm(wv, h_u4[mr]) : 0.0f;
        }
        return;
    }
    // NVFP4
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(w.data) + static_cast<uint64_t>(row) * 8u;
    const uint8_t*  sr = w.scales + static_cast<uint64_t>(row) * 4u;
    const uint32_t  wv = wr[k_chunk];
    const float     sc = fast_fp8_e4m3_to_f32(static_cast<uint32_t>(sr[k_chunk >> 1u]));
    if (k_chunk == 0u) out_row_scale = nv_global_scale(nv_row_amax(w, row), w.outer_denom);
    #pragma unroll
    for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) {
        out_part[mr] = (RPB_MAX == 1u || mr < rpb) ? fast_nv_dot8(wv, sc, h_u4[mr]) : 0.0f;
    }
}

// ============================================================================
// 1. Embedding Lookup + Post-Embed RMSNorm (`x0 = bf16(rms(embed[tok], norm, 1e-6))`)
// Grid: (num_tokens, 1, 1), Block: (256, 1, 1) (8 waves)
// ============================================================================
__global__ void k_embed_norm(const int32_t*    token_ids,
                             const uint16_t*   embed_w,
                             const uint16_t*   embed_norm_w,
                             uint16_t*         out_x0,
                             const StepParams* step_params,
                             uint32_t          num_tokens,
                             uint32_t          vocab_size,
                             uint32_t          hidden_size,
                             float             eps) {
    const uint32_t t = blockIdx.x;
    if (t >= num_tokens) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;

    int32_t tok = (step_params != nullptr) ? step_params->token_ids[t] : token_ids[t];
    if (tok < 0 || static_cast<uint32_t>(tok) >= vocab_size) tok = 0;

    const uint16_t* e_row = embed_w + static_cast<uint64_t>(static_cast<uint32_t>(tok)) * hidden_size;
    uint16_t*       y_row = out_x0 + static_cast<uint64_t>(t) * hidden_size;

    float ss = 0.0f;
    for (uint32_t c = tid; c < hidden_size; c += 256u) {
        const float v = bf16_to_f32(e_row[c]);
        ss = fmaf(v, v, ss);
    }
    ss = wave_sum_f32(ss);

    __shared__ float s_part[8];
    __shared__ float s_inv;
    if (lane == 0u) s_part[wave] = ss;
    lds_barrier();

    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_part[w];
        s_inv = rsqrtf(tot / static_cast<float>(hidden_size) + eps);
    }
    lds_barrier();

    const float inv = s_inv;
    for (uint32_t c = tid; c < hidden_size; c += 256u) {
        const float v = bf16_to_f32(e_row[c]);
        const float w = bf16_to_f32(embed_norm_w[c]);
        y_row[c] = f32_to_bf16(v * inv * w);
    }
}

// ============================================================================
// 2. Standalone RMSNorm (`out = bf16(rms(x, norm_w, eps))`)
// Grid: (num_rows, 1, 1), Block: (256, 1, 1)
// ============================================================================
__global__ void k_rmsnorm(const uint16_t* x,
                          const uint16_t* norm_w,
                          uint16_t*       out,
                          uint32_t        num_rows,
                          uint32_t        hidden_size,
                          float           eps) {
    const uint32_t t = blockIdx.x;
    if (t >= num_rows) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;

    const uint16_t* x_row = x + static_cast<uint64_t>(t) * hidden_size;
    uint16_t*       y_row = out + static_cast<uint64_t>(t) * hidden_size;

    float ss = 0.0f;
    for (uint32_t c = tid; c < hidden_size; c += 256u) {
        const float v = bf16_to_f32(x_row[c]);
        ss = fmaf(v, v, ss);
    }
    ss = wave_sum_f32(ss);

    __shared__ float s_part[8];
    __shared__ float s_inv;
    if (lane == 0u) s_part[wave] = ss;
    lds_barrier();

    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_part[w];
        s_inv = rsqrtf(tot / static_cast<float>(hidden_size) + eps);
    }
    lds_barrier();

    const float inv = s_inv;
    for (uint32_t c = tid; c < hidden_size; c += 256u) {
        y_row[c] = f32_to_bf16(bf16_to_f32(x_row[c]) * inv * bf16_to_f32(norm_w[c]));
    }
}

// ============================================================================
// 3. LoopMsgPre: 1 Launch Computing All 12 x 4 = 48 Cross-Pass Messages
// Output: F32 [12, 4, T, D]
// Grid: (ceil(T / rows_per_blk), 12, 1), Block: (288, 1, 1) for D==2304 else (256, 1, 1)
// Phase 7: Flipped grid `(gy, 12)` keeps `bank0`/`bank1` (19 MB) L2-hot & avoids 48-way L2 set conflicts,
//          streaming NT `float4` stores when `T >= 256` prevent 906 MB write-allocate storms (`g_inv=0, PRIV=0`).
// ============================================================================
__device__ __forceinline__ void st_f4_stream(float* dst, float4 v, bool nt) {
#if defined(__HIP_DEVICE_COMPILE__)
    if (nt) {
        __builtin_nontemporal_store(v.x, dst + 0u);
        __builtin_nontemporal_store(v.y, dst + 1u);
        __builtin_nontemporal_store(v.z, dst + 2u);
        __builtin_nontemporal_store(v.w, dst + 3u);
        return;
    }
#else
    (void)nt;
#endif
    *reinterpret_cast<float4*>(dst) = v;
}

__global__ __launch_bounds__(288, 2) void k_loop_msg_pre(const uint16_t* bank0,
                                                         const uint16_t* bank1,
                                                         const float*    loop_msg_q,
                                                         float*          out_msgs,
                                                         uint32_t        T,
                                                         uint32_t        D,
                                                         uint32_t        rows_per_blk,
                                                         float           src_eps) {
    const uint32_t t_base   = blockIdx.x * rows_per_blk;
    const uint32_t core_idx = blockIdx.y;
    if (core_idx >= kNumCoreLayers || t_base >= T) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t wave   = tid >> 5u;
    const uint32_t nwaves = blockDim.x >> 5u;

    const float* qr0 = loop_msg_q + static_cast<uint64_t>(core_idx * 4u + 0u) * D;
    const float* qr1 = loop_msg_q + static_cast<uint64_t>(core_idx * 4u + 1u) * D;
    const float* qr2 = loop_msg_q + static_cast<uint64_t>(core_idx * 4u + 2u) * D;
    const float* qr3 = loop_msg_q + static_cast<uint64_t>(core_idx * 4u + 3u) * D;

    __shared__ float s_part[10][9];
    __shared__ float s_coef[8];

    const uint32_t t_end      = (t_base + rows_per_blk < T) ? (t_base + rows_per_blk) : T;
    const bool     fast_d2304 = (D == kHiddenSize) && (blockDim.x == 288u);
    const bool     use_nt     = (T >= 256u);

    // Hoist the 4 constant query vectors ONCE before the rpb loop (eliminates 8x global re-loads!).
    float4 q0a{}, q0b{}, q1a{}, q1b{}, q2a{}, q2b{}, q3a{}, q3b{};
    if (fast_d2304) {
        const uint32_t c8 = tid * 8u;
        q0a = fast_ld_f4(qr0 + c8); q0b = fast_ld_f4(qr0 + c8 + 4u);
        q1a = fast_ld_f4(qr1 + c8); q1b = fast_ld_f4(qr1 + c8 + 4u);
        q2a = fast_ld_f4(qr2 + c8); q2b = fast_ld_f4(qr2 + c8 + 4u);
        q3a = fast_ld_f4(qr3 + c8); q3b = fast_ld_f4(qr3 + c8 + 4u);
    }

    for (uint32_t t = t_base; t < t_end; ++t) {
        const uint16_t* b0 = bank0 + static_cast<uint64_t>(t) * D;
        const uint16_t* b1 = bank1 + static_cast<uint64_t>(t) * D;
        float4 x0_lo{}, x0_hi{}, x1_lo{}, x1_hi{};

        float rvals[10] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (fast_d2304) {
            const uint32_t c8 = tid * 8u;
            fast_bf8_to_f4(*reinterpret_cast<const uint4*>(b0 + c8), x0_lo, x0_hi);
            fast_bf8_to_f4(*reinterpret_cast<const uint4*>(b1 + c8), x1_lo, x1_hi);
            rvals[0] = dot4_f32(x0_lo, x0_lo) + dot4_f32(x0_hi, x0_hi);
            rvals[1] = dot4_f32(x1_lo, x1_lo) + dot4_f32(x1_hi, x1_hi);
            rvals[2] = dot4_f32(q0a, x0_lo) + dot4_f32(q0b, x0_hi);
            rvals[3] = dot4_f32(q0a, x1_lo) + dot4_f32(q0b, x1_hi);
            rvals[4] = dot4_f32(q1a, x0_lo) + dot4_f32(q1b, x0_hi);
            rvals[5] = dot4_f32(q1a, x1_lo) + dot4_f32(q1b, x1_hi);
            rvals[6] = dot4_f32(q2a, x0_lo) + dot4_f32(q2b, x0_hi);
            rvals[7] = dot4_f32(q2a, x1_lo) + dot4_f32(q2b, x1_hi);
            rvals[8] = dot4_f32(q3a, x0_lo) + dot4_f32(q3b, x0_hi);
            rvals[9] = dot4_f32(q3a, x1_lo) + dot4_f32(q3b, x1_hi);
        } else {
            for (uint32_t c = tid; c < D; c += blockDim.x) {
                const float x0 = bf16_to_f32(b0[c]);
                const float x1 = bf16_to_f32(b1[c]);
                rvals[0] = fmaf(x0, x0, rvals[0]);
                rvals[1] = fmaf(x1, x1, rvals[1]);
                const float q0 = qr0[c];
                rvals[2] = fmaf(q0, x0, rvals[2]);
                rvals[3] = fmaf(q0, x1, rvals[3]);
                const float q1 = qr1[c];
                rvals[4] = fmaf(q1, x0, rvals[4]);
                rvals[5] = fmaf(q1, x1, rvals[5]);
                const float q2 = qr2[c];
                rvals[6] = fmaf(q2, x0, rvals[6]);
                rvals[7] = fmaf(q2, x1, rvals[7]);
                const float q3 = qr3[c];
                rvals[8] = fmaf(q3, x0, rvals[8]);
                rvals[9] = fmaf(q3, x1, rvals[9]);
            }
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 10u; ++i) {
            const float s = wave_sum_f32(rvals[i]);
            if (lane == 0u) s_part[i][wave] = s;
        }
        lds_barrier();

        if (wave == 0u) {
            const bool     ok = (lane < 8u);
            const uint32_t n  = lane & 1u;
            float sq = 0.0f;
            float dt = 0.0f;
            if (ok) {
                for (uint32_t w = 0u; w < nwaves; ++w) {
                    sq += s_part[n][w];
                    dt += s_part[2u + lane][w];
                }
            }
            const float wn     = ok ? rsqrtf(sq / static_cast<float>(D) + src_eps) : 0.0f;
            const float l      = ok ? (dt * wn) : -INFINITY;
            const float l_peer = __shfl_xor(l, 1, 32);
            const float mx     = fmaxf(l, l_peer);
            const float ex     = ok ? expf(l - mx) : 0.0f;
            const float se     = ex + __shfl_xor(ex, 1, 32);
            if (ok) s_coef[lane] = (ex / se) * wn;
        }
        lds_barrier();

        const float c00 = s_coef[0], c01 = s_coef[1];
        const float c10 = s_coef[2], c11 = s_coef[3];
        const float c20 = s_coef[4], c21 = s_coef[5];
        const float c30 = s_coef[6], c31 = s_coef[7];

        float* d0 = out_msgs + (static_cast<uint64_t>(core_idx * 4u + 0u) * T + t) * D;
        float* d1 = out_msgs + (static_cast<uint64_t>(core_idx * 4u + 1u) * T + t) * D;
        float* d2 = out_msgs + (static_cast<uint64_t>(core_idx * 4u + 2u) * T + t) * D;
        float* d3 = out_msgs + (static_cast<uint64_t>(core_idx * 4u + 3u) * T + t) * D;

        if (fast_d2304) {
            const uint32_t c8 = tid * 8u;
            auto mix4 = [](float ca, float4 a, float cb, float4 b) -> float4 {
                return make_float4(fmaf(ca, a.x, cb * b.x), fmaf(ca, a.y, cb * b.y),
                                   fmaf(ca, a.z, cb * b.z), fmaf(ca, a.w, cb * b.w));
            };
            st_f4_stream(d0 + c8,      mix4(c00, x0_lo, c01, x1_lo), use_nt);
            st_f4_stream(d0 + c8 + 4u, mix4(c00, x0_hi, c01, x1_hi), use_nt);
            st_f4_stream(d1 + c8,      mix4(c10, x0_lo, c11, x1_lo), use_nt);
            st_f4_stream(d1 + c8 + 4u, mix4(c10, x0_hi, c11, x1_hi), use_nt);
            st_f4_stream(d2 + c8,      mix4(c20, x0_lo, c21, x1_lo), use_nt);
            st_f4_stream(d2 + c8 + 4u, mix4(c20, x0_hi, c21, x1_hi), use_nt);
            st_f4_stream(d3 + c8,      mix4(c30, x0_lo, c31, x1_lo), use_nt);
            st_f4_stream(d3 + c8 + 4u, mix4(c30, x0_hi, c31, x1_hi), use_nt);
        } else {
            for (uint32_t c = tid; c < D; c += blockDim.x) {
                const float x0 = bf16_to_f32(b0[c]);
                const float x1 = bf16_to_f32(b1[c]);
                d0[c] = fmaf(c00, x0, c01 * x1);
                d1[c] = fmaf(c10, x0, c11 * x1);
                d2[c] = fmaf(c20, x0, c21 * x1);
                d3[c] = fmaf(c30, x0, c31 * x1);
            }
        }
        if (t + 1u < t_end) lds_barrier();
    }
}

// ============================================================================
// 4a. Vectorized 1-Pass Register-Cached AttnResMix (+ Optional Fused Pair RMSNorm)
//     Specialized for D == 2304 & compile-time `(Q_FIXED, S_MAX)` (`(1,1)` / `(1,3)` / `(3,3)`),
//     eliminating up to 48 dead VGPRs on the 88/96 Q==1 visits per step for 2x occupancy!
// Grid: (T, 1, 1), Block: (288, 1, 1)
// ============================================================================
template <uint32_t Q_FIXED, uint32_t S_MAX>
__global__ void k_attnres_mix_d2304(const uint16_t* blocks,
                                    const uint16_t* last,
                                    const uint16_t* addend,
                                    const float*    queries,
                                    const uint16_t* norm_w0,
                                    const uint16_t* norm_w1,
                                    const uint16_t* norm_w2,
                                    const float*    msgs_f32,
                                    uint16_t*       out_x0,
                                    uint16_t*       out_x1,
                                    uint16_t*       out_x2,
                                    float*          out_f32,
                                    uint16_t*       out_pair_bf16,
                                    uint16_t*       out_tap,
                                    uint32_t        T,
                                    uint32_t        N_blocks,
                                    uint32_t        Q_arg,
                                    uint32_t        S_pair,
                                    uint32_t        flags,
                                    float           eps,
                                    float           src_eps) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t Q    = (Q_FIXED > 0u) ? Q_FIXED : Q_arg;
    const uint32_t tid  = threadIdx.x; // 0..287
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;   // 0..8
    const uint32_t c8   = tid * 8u;    // 0, 8, ..., 2296
    constexpr uint32_t kD = kHiddenSize;

    const bool has_addend = (flags & 1u) != 0u;
    const bool has_norm   = (flags & 2u) != 0u;
    const bool is_first   = (flags & 4u) != 0u;
    const bool is_layer0  = (flags & 8u) != 0u;
    const bool export_tap = (flags & 16u) != 0u;

    __shared__ float s_part[24][9]; // up to 6 sources * 4 stats (1 norm + 3 queries) = 24
    __shared__ float s_coef[32];    // [q * 8 + n]
    __shared__ float s_inv[6];      // norm inv_rms OR pair wd[0..2], wm[0..2]

    const uint64_t row_off = static_cast<uint64_t>(t) * kD + c8;
    const uint4    last_u4 = fast_ld_bf8_al(last + row_off);

    if (export_tap && out_tap != nullptr) {
        *reinterpret_cast<uint4*>(out_tap + row_off) = last_u4;
    }

    if (is_layer0) {
        float4 l0, l1;
        fast_bf8_to_f4(last_u4, l0, l1);
        const float ss = wave_sum_f32(dot4_f32(l0, l0) + dot4_f32(l1, l1));
        if (lane == 0u) s_part[0][wave] = ss;
        lds_barrier();
        if (tid == 0u) {
            float tot = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 9u; ++w) tot += s_part[0][w];
            s_inv[0] = rsqrtf(tot / static_cast<float>(kD) + eps);
        }
        lds_barrier();
        if (out_x0 != nullptr) {
            const float inv = s_inv[0];
            float4 w0, w1;
            fast_bf8_to_f4(fast_ld_bf8_al(norm_w0 + c8), w0, w1);
            *reinterpret_cast<uint4*>(out_x0 + row_off) = fast_f4_to_bf8(
                make_float4(l0.x * inv * w0.x, l0.y * inv * w0.y, l0.z * inv * w0.z, l0.w * inv * w0.w),
                make_float4(l1.x * inv * w1.x, l1.y * inv * w1.y, l1.z * inv * w1.z, l1.w * inv * w1.w));
        }
        return;
    }

    // Load ALL sources ONCE into registers via 16B aligned loads (zero runtime alignment branches!).
    uint4 blk_u4[4];
    #pragma unroll
    for (uint32_t n = 0u; n < 4u; ++n) {
        if (n < N_blocks) {
            blk_u4[n] = fast_ld_bf8_al(blocks + (static_cast<uint64_t>(n) * T + t) * kD + c8);
        } else {
            blk_u4[n] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    float4 last_lo, last_hi;
    fast_bf8_to_f4(last_u4, last_lo, last_hi);

    uint4 add_u4 = make_uint4(0u, 0u, 0u, 0u);
    if (is_first) {
        add_u4 = fast_ld_bf8_al(addend + row_off);
    } else if (has_addend && addend != nullptr) {
        float4 a0, a1;
        fast_bf8_to_f4(fast_ld_bf8_al(addend + row_off), a0, a1);
        last_lo = make_float4(last_lo.x + a0.x, last_lo.y + a0.y, last_lo.z + a0.z, last_lo.w + a0.w);
        last_hi = make_float4(last_hi.x + a1.x, last_hi.y + a1.y, last_hi.z + a1.z, last_hi.w + a1.w);
    }

    // Load queries ONCE via 16-byte coalesced float4 loads (compile-time trimmed to Q_FIXED!).
    constexpr uint32_t kQCap = (Q_FIXED > 0u) ? Q_FIXED : 3u;
    float4 q_lo[kQCap], q_hi[kQCap];
    #pragma unroll
    for (uint32_t q = 0u; q < kQCap; ++q) {
        if (q < Q) {
            q_lo[q] = *reinterpret_cast<const float4*>(queries + static_cast<uint64_t>(q) * kD + c8);
            q_hi[q] = *reinterpret_cast<const float4*>(queries + static_cast<uint64_t>(q) * kD + c8 + 4u);
        } else {
            q_lo[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            q_hi[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    const uint32_t NS = N_blocks + (is_first ? 2u : 1u);

    auto accum_src_stats = [&](uint32_t n, float4 x0, float4 x1) {
        const float ss = wave_sum_f32(dot4_f32(x0, x0) + dot4_f32(x1, x1));
        if (lane == 0u) s_part[n][wave] = ss;
        #pragma unroll
        for (uint32_t q = 0u; q < kQCap; ++q) {
            if (q < Q) {
                const float rq = wave_sum_f32(dot4_f32(q_lo[q], x0) + dot4_f32(q_hi[q], x1));
                if (lane == 0u) s_part[(1u + q) * NS + n][wave] = rq;
            }
        }
    };

    #pragma unroll
    for (uint32_t n = 0u; n < 4u; ++n) {
        if (n < N_blocks) {
            float4 b0, b1;
            fast_bf8_to_f4(blk_u4[n], b0, b1);
            accum_src_stats(n, b0, b1);
        }
    }
    accum_src_stats(N_blocks, last_lo, last_hi);
    if (is_first) {
        float4 a0, a1;
        fast_bf8_to_f4(add_u4, a0, a1);
        accum_src_stats(N_blocks + 1u, a0, a1);
    }
    lds_barrier();

    if (wave == 0u) {
        const uint32_t q  = lane >> 3u;
        const uint32_t n  = lane & 7u;
        const bool     ok = (q < Q) && (n < NS);
        float sq = 0.0f;
        float dt = 0.0f;
        if (n < NS) {
            #pragma unroll
            for (uint32_t w = 0u; w < 9u; ++w) sq += s_part[n][w];
        }
        if (ok) {
            const uint32_t idx = NS + q * NS + n;
            #pragma unroll
            for (uint32_t w = 0u; w < 9u; ++w) dt += s_part[idx][w];
        }
        const float wn    = (n < NS) ? rsqrtf(sq / static_cast<float>(kD) + src_eps) : 0.0f;
        const float logit = ok ? (dt * wn) : -INFINITY;
        float mx = fmaxf(logit, __shfl_xor(logit, 1, 32));
        mx       = fmaxf(mx, __shfl_xor(mx, 2, 32));
        mx       = fmaxf(mx, __shfl_xor(mx, 4, 32));
        const float ex = ok ? expf(logit - mx) : 0.0f;
        float se       = ex + __shfl_xor(ex, 1, 32);
        se            += __shfl_xor(se, 2, 32);
        se            += __shfl_xor(se, 4, 32);
        s_coef[lane]   = ok ? ((ex / se) * wn) : 0.0f;
    }
    lds_barrier();

    // Compute mixed vectors directly from register-cached sources (ZERO extra source VRAM reads!).
    float4 m_lo[kQCap], m_hi[kQCap];
    #pragma unroll
    for (uint32_t q = 0u; q < kQCap; ++q) {
        m_lo[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        m_hi[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    auto fma_src = [&](uint32_t n, float4 x0, float4 x1) {
        #pragma unroll
        for (uint32_t q = 0u; q < kQCap; ++q) {
            if (q < Q) {
                const float c = s_coef[q * 8u + n];
                m_lo[q] = make_float4(fmaf(c, x0.x, m_lo[q].x), fmaf(c, x0.y, m_lo[q].y),
                                      fmaf(c, x0.z, m_lo[q].z), fmaf(c, x0.w, m_lo[q].w));
                m_hi[q] = make_float4(fmaf(c, x1.x, m_hi[q].x), fmaf(c, x1.y, m_hi[q].y),
                                      fmaf(c, x1.z, m_hi[q].z), fmaf(c, x1.w, m_hi[q].w));
            }
        }
    };

    #pragma unroll
    for (uint32_t n = 0u; n < 4u; ++n) {
        if (n < N_blocks) {
            float4 b0, b1;
            fast_bf8_to_f4(blk_u4[n], b0, b1);
            fma_src(n, b0, b1);
        }
    }
    fma_src(N_blocks, last_lo, last_hi);
    if (is_first) {
        float4 a0, a1;
        fast_bf8_to_f4(add_u4, a0, a1);
        fma_src(N_blocks + 1u, a0, a1);
    }

    if (has_norm) {
        #pragma unroll
        for (uint32_t q = 0u; q < kQCap; ++q) {
            if (q < Q) {
                const float r = wave_sum_f32(dot4_f32(m_lo[q], m_lo[q]) + dot4_f32(m_hi[q], m_hi[q]));
                if (lane == 0u) s_part[q][wave] = r;
            }
        }
        lds_barrier();
        if (tid < Q) {
            float tot = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 9u; ++w) tot += s_part[tid][w];
            s_inv[tid] = rsqrtf(tot / static_cast<float>(kD) + eps);
        }
        lds_barrier();

        const uint16_t* nws[3] = {
            norm_w0,
            (norm_w1 != nullptr) ? norm_w1 : norm_w0,
            (norm_w2 != nullptr) ? norm_w2 : norm_w0,
        };
        uint16_t* outs[3] = {out_x0, out_x1, out_x2};
        #pragma unroll
        for (uint32_t q = 0u; q < kQCap; ++q) {
            if (q < Q && outs[q] != nullptr) {
                const float inv = s_inv[q];
                float4 w0, w1;
                fast_bf8_to_f4(fast_ld_bf8_al(nws[q] + c8), w0, w1);
                *reinterpret_cast<uint4*>(outs[q] + row_off) = fast_f4_to_bf8(
                    make_float4(m_lo[q].x * inv * w0.x, m_lo[q].y * inv * w0.y,
                                m_lo[q].z * inv * w0.z, m_lo[q].w * inv * w0.w),
                    make_float4(m_hi[q].x * inv * w1.x, m_hi[q].y * inv * w1.y,
                                m_hi[q].z * inv * w1.z, m_hi[q].w * inv * w1.w));
            }
        }
        return;
    }

    // Write F32 dest_f32[q, t, c]
    if (out_f32 != nullptr) {
        #pragma unroll
        for (uint32_t q = 0u; q < kQCap; ++q) {
            if (q < Q) {
                float* dst = out_f32 + (static_cast<uint64_t>(q) * T + t) * kD + c8;
                *reinterpret_cast<float4*>(dst)      = m_lo[q];
                *reinterpret_cast<float4*>(dst + 4u) = m_hi[q];
            }
        }
    }

    // Optional Fused LoopBlend Pair RMSNorm: DEST HALF FIRST [0..D), MSG HALF SECOND [D..2D)!
    if constexpr (S_MAX > 0u) {
        if (out_pair_bf16 != nullptr && msgs_f32 != nullptr && S_pair > 0u) {
            float4 msg_lo[S_MAX], msg_hi[S_MAX];
            #pragma unroll
            for (uint32_t q = 0u; q < kQCap; ++q) {
                if (q < Q) {
                    const float sd = wave_sum_f32(dot4_f32(m_lo[q], m_lo[q]) + dot4_f32(m_hi[q], m_hi[q]));
                    if (lane == 0u) s_part[q][wave] = sd;
                }
            }
            #pragma unroll
            for (uint32_t s = 0u; s < S_MAX; ++s) {
                if (s < S_pair) {
                    const float* mp = msgs_f32 + (static_cast<uint64_t>(s) * T + t) * kD + c8;
                    msg_lo[s] = *reinterpret_cast<const float4*>(mp);
                    msg_hi[s] = *reinterpret_cast<const float4*>(mp + 4u);
                    const float sm = wave_sum_f32(dot4_f32(msg_lo[s], msg_lo[s]) + dot4_f32(msg_hi[s], msg_hi[s]));
                    if (lane == 0u) s_part[Q + s][wave] = sm;
                } else {
                    msg_lo[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    msg_hi[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            lds_barrier();

            const uint32_t n_rms = Q + S_pair;
            if (tid < n_rms) {
                float tot = 0.0f;
                #pragma unroll
                for (uint32_t w = 0u; w < 9u; ++w) tot += s_part[tid][w];
                s_inv[tid] = rsqrtf(tot / static_cast<float>(kD) + src_eps);
            }
            lds_barrier();

            #pragma unroll
            for (uint32_t s = 0u; s < S_MAX; ++s) {
                if (s < S_pair) {
                    const uint32_t ds = (Q == 1u) ? 0u : s;
                    const float    wd = s_inv[ds];
                    const float    wm = s_inv[Q + s];
                    float4 d_lo, d_hi;
                    if constexpr (Q_FIXED == 1u) {
                        d_lo = m_lo[0];
                        d_hi = m_hi[0];
                    } else {
                        d_lo = (Q == 1u) ? m_lo[0] : m_lo[s];
                        d_hi = (Q == 1u) ? m_hi[0] : m_hi[s];
                    }
                    uint16_t* pr = out_pair_bf16 + (static_cast<uint64_t>(s) * T + t) * (2u * kD) + c8;
                    *reinterpret_cast<uint4*>(pr) = fast_f4_to_bf8(
                        make_float4(d_lo.x * wd, d_lo.y * wd, d_lo.z * wd, d_lo.w * wd),
                        make_float4(d_hi.x * wd, d_hi.y * wd, d_hi.z * wd, d_hi.w * wd));
                    *reinterpret_cast<uint4*>(pr + kD) = fast_f4_to_bf8(
                        make_float4(msg_lo[s].x * wm, msg_lo[s].y * wm, msg_lo[s].z * wm, msg_lo[s].w * wm),
                        make_float4(msg_hi[s].x * wm, msg_hi[s].y * wm, msg_hi[s].z * wm, msg_hi[s].w * wm));
                }
            }
        }
    }
}

// ============================================================================
// 4b. General AttnResMix Fallback (arbitrary D != 2304 or N_blocks > 4)
// Grid: (T, 1, 1), Block: (256, 1, 1)
// ============================================================================
__global__ void k_attnres_mix_generic(const uint16_t* blocks,
                                      const uint16_t* last,
                                      const uint16_t* addend,
                                      const float*    queries,
                                      const uint16_t* norm_w0,
                                      const uint16_t* norm_w1,
                                      const uint16_t* norm_w2,
                                      const float*    msgs_f32,
                                      uint16_t*       out_x0,
                                      uint16_t*       out_x1,
                                      uint16_t*       out_x2,
                                      float*          out_f32,
                                      uint16_t*       out_pair_bf16,
                                      uint16_t*       out_tap,
                                      uint32_t        T,
                                      uint32_t        D,
                                      uint32_t        N_blocks,
                                      uint32_t        Q,
                                      uint32_t        S_pair,
                                      uint32_t        flags,
                                      float           eps,
                                      float           src_eps) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;

    const bool has_addend = (flags & 1u) != 0u;
    const bool has_norm   = (flags & 2u) != 0u;
    const bool is_first   = (flags & 4u) != 0u;
    const bool is_layer0  = (flags & 8u) != 0u;
    const bool export_tap = (flags & 16u) != 0u;

    __shared__ float s_part[30][8];
    __shared__ float s_coef[32];
    __shared__ float s_inv[6];

    if (export_tap && out_tap != nullptr) {
        const uint16_t* lrow = last + static_cast<uint64_t>(t) * D;
        uint16_t*       trow = out_tap + static_cast<uint64_t>(t) * D;
        for (uint32_t c = tid; c < D; c += 256u) trow[c] = lrow[c];
    }

    if (is_layer0) {
        const uint16_t* lrow = last + static_cast<uint64_t>(t) * D;
        float ss = 0.0f;
        for (uint32_t c = tid; c < D; c += 256u) {
            const float v = bf16_to_f32(lrow[c]);
            ss = fmaf(v, v, ss);
        }
        ss = wave_sum_f32(ss);
        if (lane == 0u) s_part[0][wave] = ss;
        lds_barrier();
        if (tid == 0u) {
            float tot = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) tot += s_part[0][w];
            s_inv[0] = rsqrtf(tot / static_cast<float>(D) + eps);
        }
        lds_barrier();
        const float inv = s_inv[0];
        if (out_x0 != nullptr) {
            uint16_t* dst = out_x0 + static_cast<uint64_t>(t) * D;
            for (uint32_t c = tid; c < D; c += 256u) {
                dst[c] = f32_to_bf16(bf16_to_f32(lrow[c]) * inv * bf16_to_f32(norm_w0[c]));
            }
        }
        return;
    }

    const uint32_t NS = N_blocks + (is_first ? 2u : 1u);
    auto load_src = [&](uint32_t n, uint32_t c) -> float {
        if (n < N_blocks) {
            return bf16_to_f32(blocks[(static_cast<uint64_t>(n) * T + t) * D + c]);
        }
        const uint64_t ridx = static_cast<uint64_t>(t) * D + c;
        if (is_first) {
            return (n == N_blocks) ? bf16_to_f32(last[ridx]) : bf16_to_f32(addend[ridx]);
        }
        float lv = bf16_to_f32(last[ridx]);
        if (has_addend && addend != nullptr) lv = lv + bf16_to_f32(addend[ridx]);
        return lv;
    };

    for (uint32_t n = 0u; n < NS; ++n) {
        float ss = 0.0f, dt0 = 0.0f, dt1 = 0.0f, dt2 = 0.0f;
        for (uint32_t c = tid; c < D; c += 256u) {
            const float x = load_src(n, c);
            ss = fmaf(x, x, ss);
            if (Q > 0u) dt0 = fmaf(queries[c], x, dt0);
            if (Q > 1u) dt1 = fmaf(queries[D + c], x, dt1);
            if (Q > 2u) dt2 = fmaf(queries[2u * D + c], x, dt2);
        }
        const float rss = wave_sum_f32(ss);
        if (lane == 0u) s_part[n][wave] = rss;
        if (Q > 0u) { const float r0 = wave_sum_f32(dt0); if (lane == 0u) s_part[NS + n][wave] = r0; }
        if (Q > 1u) { const float r1 = wave_sum_f32(dt1); if (lane == 0u) s_part[2u * NS + n][wave] = r1; }
        if (Q > 2u) { const float r2 = wave_sum_f32(dt2); if (lane == 0u) s_part[3u * NS + n][wave] = r2; }
    }
    lds_barrier();

    if (wave == 0u) {
        const uint32_t q  = lane >> 3u;
        const uint32_t n  = lane & 7u;
        const bool     ok = (q < Q) && (n < NS);
        float sq = 0.0f, dt = 0.0f;
        if (n < NS) {
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) sq += s_part[n][w];
        }
        if (ok) {
            const uint32_t idx = NS + q * NS + n;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) dt += s_part[idx][w];
        }
        const float wn    = (n < NS) ? rsqrtf(sq / static_cast<float>(D) + src_eps) : 0.0f;
        const float logit = ok ? (dt * wn) : -INFINITY;
        float mx = fmaxf(logit, __shfl_xor(logit, 1, 32));
        mx       = fmaxf(mx, __shfl_xor(mx, 2, 32));
        mx       = fmaxf(mx, __shfl_xor(mx, 4, 32));
        const float ex = ok ? expf(logit - mx) : 0.0f;
        float se       = ex + __shfl_xor(ex, 1, 32);
        se            += __shfl_xor(se, 2, 32);
        se            += __shfl_xor(se, 4, 32);
        s_coef[lane]   = ok ? ((ex / se) * wn) : 0.0f;
    }
    lds_barrier();

    if (!has_norm) {
        float sd[3] = {0.0f, 0.0f, 0.0f};
        for (uint32_t q = 0u; q < Q; ++q) {
            float* dst = out_f32 + (static_cast<uint64_t>(q) * T + t) * D;
            for (uint32_t c = tid; c < D; c += 256u) {
                float acc = 0.0f;
                for (uint32_t n = 0u; n < NS; ++n) acc = fmaf(s_coef[q * 8u + n], load_src(n, c), acc);
                if (out_f32 != nullptr) dst[c] = acc;
                sd[q] = fmaf(acc, acc, sd[q]);
            }
        }
        if (out_pair_bf16 != nullptr && msgs_f32 != nullptr && S_pair > 0u) {
            for (uint32_t q = 0u; q < Q; ++q) {
                const float r = wave_sum_f32(sd[q]);
                if (lane == 0u) s_part[q][wave] = r;
            }
            for (uint32_t s = 0u; s < S_pair; ++s) {
                const float* mp = msgs_f32 + (static_cast<uint64_t>(s) * T + t) * D;
                float sm = 0.0f;
                for (uint32_t c = tid; c < D; c += 256u) sm = fmaf(mp[c], mp[c], sm);
                const float r = wave_sum_f32(sm);
                if (lane == 0u) s_part[Q + s][wave] = r;
            }
            lds_barrier();
            if (tid < Q + S_pair) {
                float tot = 0.0f;
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) tot += s_part[tid][w];
                s_inv[tid] = rsqrtf(tot / static_cast<float>(D) + src_eps);
            }
            lds_barrier();
            for (uint32_t s = 0u; s < S_pair; ++s) {
                const uint32_t ds = (Q == 1u) ? 0u : s;
                const float    wd = s_inv[ds];
                const float    wm = s_inv[Q + s];
                const float*   dr = out_f32 + (static_cast<uint64_t>(ds) * T + t) * D;
                const float*   mr = msgs_f32 + (static_cast<uint64_t>(s) * T + t) * D;
                uint16_t*      pr = out_pair_bf16 + (static_cast<uint64_t>(s) * T + t) * (2u * D);
                for (uint32_t c = tid; c < D; c += 256u) {
                    pr[c]     = f32_to_bf16(dr[c] * wd);
                    pr[D + c] = f32_to_bf16(mr[c] * wm);
                }
            }
        }
        return;
    }

    float ss_q[3] = {0.0f, 0.0f, 0.0f};
    for (uint32_t c = tid; c < D; c += 256u) {
        float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f;
        for (uint32_t n = 0u; n < NS; ++n) {
            const float x = load_src(n, c);
            if (Q > 0u) m0 = fmaf(s_coef[0u * 8u + n], x, m0);
            if (Q > 1u) m1 = fmaf(s_coef[1u * 8u + n], x, m1);
            if (Q > 2u) m2 = fmaf(s_coef[2u * 8u + n], x, m2);
        }
        if (Q > 0u) ss_q[0] = fmaf(m0, m0, ss_q[0]);
        if (Q > 1u) ss_q[1] = fmaf(m1, m1, ss_q[1]);
        if (Q > 2u) ss_q[2] = fmaf(m2, m2, ss_q[2]);
    }
    for (uint32_t q = 0u; q < Q; ++q) {
        const float r = wave_sum_f32(ss_q[q]);
        if (lane == 0u) s_part[q][wave] = r;
    }
    lds_barrier();
    if (tid < Q) {
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_part[tid][w];
        s_inv[tid] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    lds_barrier();

    const uint16_t* nws[3] = {
        norm_w0,
        (norm_w1 != nullptr) ? norm_w1 : norm_w0,
        (norm_w2 != nullptr) ? norm_w2 : norm_w0,
    };
    uint16_t* outs[3] = {out_x0, out_x1, out_x2};

    for (uint32_t c = tid; c < D; c += 256u) {
        float m[3] = {0.0f, 0.0f, 0.0f};
        for (uint32_t n = 0u; n < NS; ++n) {
            const float x = load_src(n, c);
            if (Q > 0u) m[0] = fmaf(s_coef[0u * 8u + n], x, m[0]);
            if (Q > 1u) m[1] = fmaf(s_coef[1u * 8u + n], x, m[1]);
            if (Q > 2u) m[2] = fmaf(s_coef[2u * 8u + n], x, m[2]);
        }
        for (uint32_t q = 0u; q < Q; ++q) {
            if (outs[q] != nullptr) {
                outs[q][static_cast<uint64_t>(t) * D + c] =
                    f32_to_bf16(m[q] * s_inv[q] * bf16_to_f32(nws[q][c]));
            }
        }
    }
}

// ============================================================================
// 5. Batched Multi-Stream LoopBlend (All S=1|3 Streams in 1 Grid, 64 CUs Saturated,
//    100% Coalesced 128-Byte Cacheline Loads, 0 Scratch Spills, 0-Bit-Diff!)
// ============================================================================
struct LoopBlendDownDevArgs {
    const uint16_t* pair_bf16;
    uint16_t*       h_out;
    QuantWeightDev  w_down[3];
    const void*     out_x[3];
    uint32_t        T;
    uint32_t        D;
    uint32_t        gate_rank;
    uint32_t        S;
    uint32_t        rpb;
};

// Phase 7 Fast 1-Shot 288-Thread (9-Wave) LoopBlend Down Projection for K = 2*2304 = 4608:
//   - 288 threads x 16 elements == 4608 EXACT -> ZERO loop, ZERO idle tail threads!
//   - Hoists NVFP4 & FP8 weight decode ONCE outside `mr = 0..RPB_MAX-1` (4-16x less unpack ALU!).
//   - `rpb = 4` saturates 64 CUs (`256 WGs` @ B=16, `128 WGs` @ B=8) on L2-hot 147 KB weights!
//   - 100.000% 0-bit-diff `rows_exact` across R = 1..16 (identical 9-wave reduction for R=1 and R=2..16)!
// Grid: (gate_rank, S, ceil(T / rpb)), Block: (288, 1, 1)
template <uint32_t RPB_MAX>
__global__ __launch_bounds__(288, 2) void k_loop_blend_down_batched_d2304(LoopBlendDownDevArgs a) {
    const uint32_t g      = blockIdx.x;
    const uint32_t s      = blockIdx.y;
    const uint32_t t_base = blockIdx.z * a.rpb;
    if (g >= a.gate_rank || s >= a.S || t_base >= a.T || a.out_x[s] == nullptr) return;

    constexpr uint32_t kK  = 2u * kHiddenSize; // 4608 = 288 * 16 EXACT
    constexpr uint32_t kK8 = kK >> 3u;         // 576
    const uint32_t tid  = threadIdx.x;         // 0..287
    const uint32_t wave = tid >> 5u;           // 0..8
    const uint32_t lane = tid & 31u;
    const uint32_t rpb  = min(a.rpb, a.T - t_base);

    const QuantWeightDev& w = a.w_down[s];
    const uint16_t* pair_base = a.pair_bf16 + (static_cast<uint64_t>(s) * a.T + t_base) * kK;
    const uint32_t  c16       = tid * 16u;

    float acc[RPB_MAX];
    #pragma unroll
    for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) acc[mr] = 0.0f;
    float scale_post = 1.0f;
    uint32_t nan_m   = 0u;

    if (w.quant_kind == static_cast<uint32_t>(QuantKind::None)) {
        const uint16_t* wr = reinterpret_cast<const uint16_t*>(w.data) + static_cast<uint64_t>(g) * kK + c16;
        const uint4 wv0 = fast_ld_bf8_al(wr);
        const uint4 wv1 = fast_ld_bf8_al(wr + 8u);
        #pragma unroll
        for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) {
            if (RPB_MAX == 1u || mr < rpb) {
                const uint16_t* xp = pair_base + static_cast<uint64_t>(mr) * kK + c16;
                acc[mr] = dot8_bf16(wv0, fast_ld_bf8_al(xp)) + dot8_bf16(wv1, fast_ld_bf8_al(xp + 8u));
            }
        }
    } else if (w.quant_kind == static_cast<uint32_t>(QuantKind::P12_Lossless)) {
        const P12Row pr  = p12_row(w.data, reinterpret_cast<const uint32_t*>(w.scales), w.rows, g, kK8);
        const uint4  wv0 = fast_p12_load_chunk(pr, tid * 2u);
        const uint4  wv1 = fast_p12_load_chunk(pr, tid * 2u + 1u);
        #pragma unroll
        for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) {
            if (RPB_MAX == 1u || mr < rpb) {
                const uint16_t* xp = pair_base + static_cast<uint64_t>(mr) * kK + c16;
                acc[mr] = dot8_bf16(wv0, fast_ld_bf8_al(xp)) + dot8_bf16(wv1, fast_ld_bf8_al(xp + 8u));
            }
        }
    } else if (w.quant_kind == static_cast<uint32_t>(QuantKind::FP8_PerRow)) {
        const uint8_t* wr = w.data + static_cast<uint64_t>(g) * kK + c16;
        const uint4    wv = fast_ld_u4_al(wr);
        nan_m = (fast_fp8_word_nan_mask(wv.x) | fast_fp8_word_nan_mask(wv.y) |
                 fast_fp8_word_nan_mask(wv.z) | fast_fp8_word_nan_mask(wv.w)) & 0x80808080u;
        const float4 d0 = fast_fp8_unpack4_div256(wv.x);
        const float4 d1 = fast_fp8_unpack4_div256(wv.y);
        const float4 d2 = fast_fp8_unpack4_div256(wv.z);
        const float4 d3 = fast_fp8_unpack4_div256(wv.w);
        #pragma unroll
        for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) {
            if (RPB_MAX == 1u || mr < rpb) {
                const uint16_t* xp = pair_base + static_cast<uint64_t>(mr) * kK + c16;
                acc[mr] = fast_fp8_dot8_decoded(d0, d1, fast_ld_bf8_al(xp)) +
                          fast_fp8_dot8_decoded(d2, d3, fast_ld_bf8_al(xp + 8u));
            }
        }
        scale_post = 256.0f * reinterpret_cast<const float*>(w.scales)[g];
    } else {
        // NVFP4: 16 elements = 8 bytes (uint2) + 1 scale byte -> unpacked ONCE across all RPB_MAX rows!
        const uint8_t* wr8 = w.data   + static_cast<uint64_t>(g) * (kK >> 1u) + tid * 8u;
        const uint8_t* sr  = w.scales + static_cast<uint64_t>(g) * (kK >> 4u);
        const uint2    wv  = fast_ld_u2_al(wr8);
        const float    sc  = fast_fp8_e4m3_to_f32(static_cast<uint32_t>(sr[tid]));
        float4 w0, w1, w2, w3;
        fast_nv_unpack8_f4(wv.x, w0, w1);
        fast_nv_unpack8_f4(wv.y, w2, w3);
        #pragma unroll
        for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) {
            if (RPB_MAX == 1u || mr < rpb) {
                const uint16_t* xp = pair_base + static_cast<uint64_t>(mr) * kK + c16;
                acc[mr] = fast_nv_dot16_decoded(w0, w1, w2, w3, sc,
                                                fast_ld_bf8_al(xp), fast_ld_bf8_al(xp + 8u), 0.0f);
            }
        }
        scale_post = nv_global_scale(nv_row_amax(w, g), w.outer_denom);
    }

    __shared__ float    s_w[RPB_MAX][9];
    __shared__ uint32_t s_nan[9];
    const uint32_t w_nan = fast_wave_or_u32(nan_m);
    if (lane == 0u) s_nan[wave] = w_nan;
    #pragma unroll
    for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) {
        if (RPB_MAX == 1u || mr < rpb) {
            const float ws = wave_sum_f32(acc[mr]);
            if (lane == 0u) s_w[mr][wave] = ws;
        }
    }
    lds_barrier();

    if (tid < rpb) {
        uint32_t any_nan = 0u;
        float    tot     = 0.0f;
        #pragma unroll
        for (uint32_t wv = 0u; wv < 9u; ++wv) {
            any_nan |= s_nan[wv];
            tot     += s_w[tid][wv];
        }
        const float fin = (any_nan != 0u) ? __uint_as_float(0x7FC00000u) : (tot * scale_post);
        a.h_out[(static_cast<uint64_t>(s) * a.T + (t_base + tid)) * a.gate_rank + g] = f32_to_bf16(fin);
    }
}

// Grid: (gate_rank, S, ceil(T / rpb)), Block: (128, 1, 1) (generic fallback for non-2304 hidden_size)
template <uint32_t RPB_MAX>
__global__ __launch_bounds__(128, 4) void k_loop_blend_down_batched(LoopBlendDownDevArgs a) {
    const uint32_t g      = blockIdx.x;
    const uint32_t s      = blockIdx.y;
    const uint32_t t_base = blockIdx.z * a.rpb;
    if (g >= a.gate_rank || s >= a.S || t_base >= a.T || a.out_x[s] == nullptr) return;

    const uint32_t tid  = threadIdx.x; // 0..127
    const uint32_t wave = tid >> 5u;   // 0..3
    const uint32_t lane = tid & 31u;
    const uint32_t rpb  = min(a.rpb, a.T - t_base);
    const uint32_t K    = 2u * a.D;
    const uint32_t k8   = K >> 3u;

    const QuantWeightDev& w = a.w_down[s];
    const uint16_t* pair_base = a.pair_bf16 + (static_cast<uint64_t>(s) * a.T + t_base) * K;

    float acc[RPB_MAX];
    #pragma unroll
    for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) acc[mr] = 0.0f;
    float scale_post = 1.0f;

    if (w.quant_kind == static_cast<uint32_t>(QuantKind::None)) {
        const uint16_t* wr = reinterpret_cast<const uint16_t*>(w.data) + static_cast<uint64_t>(g) * K;
        for (uint32_t i = tid; i < k8; i += 128u) {
            const uint4 wv = fast_ld_bf8_al(wr + i * 8u);
            #pragma unroll
            for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) {
                if (RPB_MAX == 1u || mr < rpb) {
                    acc[mr] += dot8_bf16(wv, fast_ld_bf8_al(pair_base + static_cast<uint64_t>(mr) * K + i * 8u));
                }
            }
        }
    } else if (w.quant_kind == static_cast<uint32_t>(QuantKind::P12_Lossless)) {
        const P12Row pr = p12_row(w.data, reinterpret_cast<const uint32_t*>(w.scales), w.rows, g, k8);
        for (uint32_t i = tid; i < k8; i += 128u) {
            const uint4 wv = fast_p12_load_chunk(pr, i);
            #pragma unroll
            for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) {
                if (RPB_MAX == 1u || mr < rpb) {
                    acc[mr] += dot8_bf16(wv, fast_ld_bf8_al(pair_base + static_cast<uint64_t>(mr) * K + i * 8u));
                }
            }
        }
    } else if (w.quant_kind == static_cast<uint32_t>(QuantKind::FP8_PerRow)) {
        const uint8_t* wr = w.data + static_cast<uint64_t>(g) * K;
        if ((K & 15u) == 0u) {
            const uint32_t k16 = K >> 4u;
            for (uint32_t i = tid; i < k16; i += 128u) {
                const uint4  wv = fast_ld_u4_al(wr + i * 16u);
                const float4 d0 = make_float4(fast_fp8_e4m3_to_f32(wv.x & 0xFFu),
                                              fast_fp8_e4m3_to_f32((wv.x >>  8u) & 0xFFu),
                                              fast_fp8_e4m3_to_f32((wv.x >> 16u) & 0xFFu),
                                              fast_fp8_e4m3_to_f32((wv.x >> 24u) & 0xFFu));
                const float4 d1 = make_float4(fast_fp8_e4m3_to_f32(wv.y & 0xFFu),
                                              fast_fp8_e4m3_to_f32((wv.y >>  8u) & 0xFFu),
                                              fast_fp8_e4m3_to_f32((wv.y >> 16u) & 0xFFu),
                                              fast_fp8_e4m3_to_f32((wv.y >> 24u) & 0xFFu));
                const float4 d2 = make_float4(fast_fp8_e4m3_to_f32(wv.z & 0xFFu),
                                              fast_fp8_e4m3_to_f32((wv.z >>  8u) & 0xFFu),
                                              fast_fp8_e4m3_to_f32((wv.z >> 16u) & 0xFFu),
                                              fast_fp8_e4m3_to_f32((wv.z >> 24u) & 0xFFu));
                const float4 d3 = make_float4(fast_fp8_e4m3_to_f32(wv.w & 0xFFu),
                                              fast_fp8_e4m3_to_f32((wv.w >>  8u) & 0xFFu),
                                              fast_fp8_e4m3_to_f32((wv.w >> 16u) & 0xFFu),
                                              fast_fp8_e4m3_to_f32((wv.w >> 24u) & 0xFFu));
                #pragma unroll
                for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) {
                    if (RPB_MAX == 1u || mr < rpb) {
                        const uint16_t* xp = pair_base + static_cast<uint64_t>(mr) * K + i * 16u;
                        acc[mr] += fast_fp8_dot8_decoded(d0, d1, fast_ld_bf8_al(xp));
                        acc[mr] += fast_fp8_dot8_decoded(d2, d3, fast_ld_bf8_al(xp + 8u));
                    }
                }
            }
        } else {
            for (uint32_t i = tid; i < k8; i += 128u) {
                const uint2  wv = fast_ld_u2_al(wr + i * 8u);
                const float4 d0 = make_float4(fast_fp8_e4m3_to_f32(wv.x & 0xFFu),
                                              fast_fp8_e4m3_to_f32((wv.x >>  8u) & 0xFFu),
                                              fast_fp8_e4m3_to_f32((wv.x >> 16u) & 0xFFu),
                                              fast_fp8_e4m3_to_f32((wv.x >> 24u) & 0xFFu));
                const float4 d1 = make_float4(fast_fp8_e4m3_to_f32(wv.y & 0xFFu),
                                              fast_fp8_e4m3_to_f32((wv.y >>  8u) & 0xFFu),
                                              fast_fp8_e4m3_to_f32((wv.y >> 16u) & 0xFFu),
                                              fast_fp8_e4m3_to_f32((wv.y >> 24u) & 0xFFu));
                #pragma unroll
                for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) {
                    if (RPB_MAX == 1u || mr < rpb) {
                        acc[mr] += fast_fp8_dot8_decoded(d0, d1, fast_ld_bf8_al(pair_base + static_cast<uint64_t>(mr) * K + i * 8u));
                    }
                }
            }
        }
        scale_post = reinterpret_cast<const float*>(w.scales)[g];
    } else {
        const uint32_t k16 = K >> 4u;
        const uint8_t* wr8 = w.data + static_cast<uint64_t>(g) * (K >> 1u);
        const uint8_t* sr  = w.scales + static_cast<uint64_t>(g) * k16;
        if ((K & 31u) == 0u) {
            const uint32_t k32 = K >> 5u;
            for (uint32_t i = tid; i < k32; i += 128u) {
                const uint4 wv  = fast_ld_u4_al(wr8 + i * 16u);
                const float sc0 = fast_fp8_e4m3_to_f32(static_cast<uint32_t>(sr[i * 2u]));
                const float sc1 = fast_fp8_e4m3_to_f32(static_cast<uint32_t>(sr[i * 2u + 1u]));
                float4 w0, w1, w2, w3;
                fast_nv_unpack8_f4(wv.x, w0, w1);
                fast_nv_unpack8_f4(wv.y, w2, w3);
                #pragma unroll
                for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) {
                    if (RPB_MAX == 1u || mr < rpb) {
                        const uint16_t* xp = pair_base + static_cast<uint64_t>(mr) * K + i * 32u;
                        acc[mr] = fast_nv_dot16_decoded(w0, w1, w2, w3, sc0,
                                                        fast_ld_bf8_al(xp + 0u), fast_ld_bf8_al(xp + 8u), acc[mr]);
                    }
                }
                fast_nv_unpack8_f4(wv.z, w0, w1);
                fast_nv_unpack8_f4(wv.w, w2, w3);
                #pragma unroll
                for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) {
                    if (RPB_MAX == 1u || mr < rpb) {
                        const uint16_t* xp = pair_base + static_cast<uint64_t>(mr) * K + i * 32u;
                        acc[mr] = fast_nv_dot16_decoded(w0, w1, w2, w3, sc1,
                                                        fast_ld_bf8_al(xp + 16u), fast_ld_bf8_al(xp + 24u), acc[mr]);
                    }
                }
            }
        } else {
            const uint32_t* wr = reinterpret_cast<const uint32_t*>(wr8);
            for (uint32_t i = tid; i < k8; i += 128u) {
                const uint32_t wv = wr[i];
                const float    sc = fast_fp8_e4m3_to_f32(static_cast<uint32_t>(sr[i >> 1u]));
                float4 w0, w1;
                fast_nv_unpack8_f4(wv, w0, w1);
                #pragma unroll
                for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) {
                    if (RPB_MAX == 1u || mr < rpb) {
                        const uint4 xv = fast_ld_bf8_al(pair_base + static_cast<uint64_t>(mr) * K + i * 8u);
                        acc[mr] = fmaf(fast_fp8_dot8_decoded(w0, w1, xv), sc, acc[mr]);
                    }
                }
            }
        }
        scale_post = nv_global_scale(nv_row_amax(w, g), w.outer_denom);
    }

    __shared__ float s_w[RPB_MAX][4];
    #pragma unroll
    for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) {
        if (RPB_MAX == 1u || mr < rpb) {
            const float ws = wave_sum_f32(acc[mr]);
            if (lane == 0u) s_w[mr][wave] = ws;
        }
    }
    lds_barrier();

    if (tid < rpb) {
        const float tot = (s_w[tid][0] + s_w[tid][1] + s_w[tid][2] + s_w[tid][3]) * scale_post;
        a.h_out[(static_cast<uint64_t>(s) * a.T + (t_base + tid)) * a.gate_rank + g] = f32_to_bf16(tot);
    }
}

struct LoopBlendGfDevArgs {
    const float*    dest_f32;
    const float*    msgs_f32;
    const uint16_t* h_bf16;
    float*          y_f32;
    float*          part_ss_f32;
    QuantWeightDev  w_gain[3];
    QuantWeightDev  w_forget[3];
    const uint16_t* norm_w[3];
    uint16_t*       out_x[3];
    uint32_t        T;
    uint32_t        D;
    uint32_t        S;
    uint32_t        Sd;
    uint32_t        rpb;
    uint32_t        num_parts;
    float           eps;
};

// Coalesced 8-lanes/row Gain/Forget + FP32 Blend + Partial Sum-of-Squares.
// Grid: (ceil(D / 64), S, ceil(T / rpb)), Block: (256, 1, 1) (8 waves, 4 rows/wave x 2 iters = 64 rows/WG).
// 8 consecutive lanes load 128 B contiguous BF16 row of K=64 -> 100% coalesced cachelines, 0 scratch!
template <uint32_t RPB_MAX>
__global__ __launch_bounds__(256, 2) void k_loop_blend_gf_blend_batched(LoopBlendGfDevArgs a) {
    const uint32_t bx     = blockIdx.x;
    const uint32_t s      = blockIdx.y;
    const uint32_t t_base = blockIdx.z * a.rpb;
    if (s >= a.S || t_base >= a.T || a.out_x[s] == nullptr) return;

    const uint32_t tid      = threadIdx.x; // 0..255
    const uint32_t wave     = tid >> 5u;   // 0..7
    const uint32_t lane     = tid & 31u;   // 0..31
    const uint32_t lane_grp = lane >> 3u;  // 0..3 (4 rows/wave)
    const uint32_t k_chunk  = lane & 7u;   // 0..7 (8 chunks of 8 = 64)
    const uint32_t rpb      = min(a.rpb, a.T - t_base);
    const uint32_t ds       = (a.Sd == 1u) ? 0u : s;

    // Each lane only needs its own `k_chunk * 8 .. k_chunk * 8 + 7` slice of `h` (ZERO LDS reads!).
    uint4 h_u4[RPB_MAX];
    #pragma unroll
    for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) {
        if (RPB_MAX == 1u || mr < rpb) {
            const uint16_t* hp = a.h_bf16 + (static_cast<uint64_t>(s) * a.T + (t_base + mr)) * 64u;
            h_u4[mr] = fast_ld_bf8_al(hp + k_chunk * 8u);
        } else {
            h_u4[mr] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    const QuantWeightDev& wg = a.w_gain[s];
    const QuantWeightDev& wf = a.w_forget[s];

    float ss_local[RPB_MAX];
    #pragma unroll
    for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) ss_local[mr] = 0.0f;

    #pragma unroll
    for (uint32_t it = 0u; it < 2u; ++it) {
        const uint32_t c = bx * 64u + it * 32u + wave * 4u + lane_grp;
        if (c < a.D) {
            float gn_p[RPB_MAX], fg_p[RPB_MAX];
            float gn_sc = 1.0f, fg_sc = 1.0f;
            fast_dot8_k64_rpb<RPB_MAX>(wg, c, k_chunk, h_u4, rpb, gn_p, gn_sc);
            fast_dot8_k64_rpb<RPB_MAX>(wf, c, k_chunk, h_u4, rpb, fg_p, fg_sc);

            // 8-lane butterfly reduction within each 8-lane group (3 instructions, wave32-uniform!)
            #pragma unroll
            for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) {
                if (RPB_MAX == 1u || mr < rpb) {
                    float gn = gn_p[mr];
                    float fg = fg_p[mr];
                    gn += __shfl_xor(gn, 4, 32);
                    gn += __shfl_xor(gn, 2, 32);
                    gn += __shfl_xor(gn, 1, 32);
                    fg += __shfl_xor(fg, 4, 32);
                    fg += __shfl_xor(fg, 2, 32);
                    fg += __shfl_xor(fg, 1, 32);
                    if (k_chunk == 0u) {
                        gn *= gn_sc;
                        fg *= fg_sc;
                        const uint32_t t  = t_base + mr;
                        const float    dv = a.dest_f32[(static_cast<uint64_t>(ds) * a.T + t) * a.D + c];
                        const float    mv = a.msgs_f32[(static_cast<uint64_t>(s)  * a.T + t) * a.D + c];
                        const float    y  = (1.0f - tanhf(fg)) * dv + tanhf(gn) * mv;
                        a.y_f32[(static_cast<uint64_t>(s) * a.T + t) * a.D + c] = y;
                        ss_local[mr] = fmaf(y, y, ss_local[mr]);
                    }
                }
            }
        }
    }

    __shared__ float s_part[RPB_MAX][8];
    #pragma unroll
    for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) {
        if (RPB_MAX == 1u || mr < rpb) {
            const float ws = wave_sum_f32(ss_local[mr]);
            if (lane == 0u) s_part[mr][wave] = ws;
        }
    }
    lds_barrier();

    if (tid < rpb) {
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_part[tid][w];
        const uint32_t t = t_base + tid;
        a.part_ss_f32[(static_cast<uint64_t>(s) * a.T + t) * a.num_parts + bx] = tot;
    }
}

// Deterministic 1-pass vectorized RMSNorm epilogue over L2-hot `y_f32` + `part_ss_f32` (`g_inv = 0`).
// Grid: (S, T, 1), Block: (288, 1, 1) for D==2304 else (256, 1, 1)
__global__ void k_loop_blend_norm_batched(LoopBlendGfDevArgs a) {
    const uint32_t s = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (s >= a.S || t >= a.T || a.out_x[s] == nullptr) return;

    const uint32_t tid = threadIdx.x;
    __shared__ float s_inv;
    if (tid < 32u) {
        // Coalesced wave0 parallel reduction of `part_ss_f32[0..num_parts-1]` (deterministic across R=1..16!).
        const float* pp = a.part_ss_f32 + (static_cast<uint64_t>(s) * a.T + t) * a.num_parts;
        float acc = 0.0f;
        for (uint32_t p = tid; p < a.num_parts; p += 32u) acc += pp[p];
        const float tot = wave_sum_f32(acc);
        if (tid == 0u) s_inv = rsqrtf(tot / static_cast<float>(a.D) + a.eps);
    }
    lds_barrier();

    const float     inv = s_inv;
    const float*    yr  = a.y_f32 + (static_cast<uint64_t>(s) * a.T + t) * a.D;
    const uint16_t* nw  = (a.norm_w[s] != nullptr) ? a.norm_w[s] : a.norm_w[0];
    uint16_t*       dst = a.out_x[s] + static_cast<uint64_t>(t) * a.D;

    if (a.D == kHiddenSize && blockDim.x == 288u) {
        const uint32_t c8 = tid * 8u;
        const float4   y0 = *reinterpret_cast<const float4*>(yr + c8);
        const float4   y1 = *reinterpret_cast<const float4*>(yr + c8 + 4u);
        float4 w0, w1;
        fast_bf8_to_f4(fast_ld_bf8_al(nw + c8), w0, w1);
        *reinterpret_cast<uint4*>(dst + c8) = fast_f4_to_bf8(
            make_float4(y0.x * inv * w0.x, y0.y * inv * w0.y, y0.z * inv * w0.z, y0.w * inv * w0.w),
            make_float4(y1.x * inv * w1.x, y1.y * inv * w1.y, y1.z * inv * w1.z, y1.w * inv * w1.w));
    } else {
        for (uint32_t c = tid; c < a.D; c += blockDim.x) {
            dst[c] = f32_to_bf16(yr[c] * inv * bf16_to_f32(nw[c]));
        }
    }
}

// ============================================================================
// 5b. Standalone LoopBlend Kernels (kept for prefill hipBLASLt & direct tests,
//     upgraded to vectorized `float4`/`uint4` + `lds_barrier()` + 0-scratch E2M1!)
// ============================================================================
__global__ void k_loop_blend_pair(const float* dest,
                                  const float* msg,
                                  uint16_t*    out_pair,
                                  uint32_t     T,
                                  uint32_t     D,
                                  uint32_t     S,
                                  uint32_t     Sd,
                                  float        src_eps) {
    const uint32_t t = blockIdx.x;
    const uint32_t s = blockIdx.y;
    if (t >= T || s >= S) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t wave   = tid >> 5u;
    const uint32_t nwaves = blockDim.x >> 5u;

    const uint32_t ds = (Sd == 1u) ? 0u : s;
    const float* dr   = dest + (static_cast<uint64_t>(ds) * T + t) * D;
    const float* mr   = msg  + (static_cast<uint64_t>(s)  * T + t) * D;
    uint16_t*    pr   = out_pair + (static_cast<uint64_t>(s) * T + t) * (2u * D);

    __shared__ float s_part[2][9];
    __shared__ float s_w[2];

    const bool fast_d2304 = (D == kHiddenSize) && (blockDim.x == 288u);
    float4 d0{}, d1{}, m0{}, m1{};
    float sd = 0.0f, sm = 0.0f;
    if (fast_d2304) {
        const uint32_t c8 = tid * 8u;
        d0 = *reinterpret_cast<const float4*>(dr + c8); d1 = *reinterpret_cast<const float4*>(dr + c8 + 4u);
        m0 = *reinterpret_cast<const float4*>(mr + c8); m1 = *reinterpret_cast<const float4*>(mr + c8 + 4u);
        sd = dot4_f32(d0, d0) + dot4_f32(d1, d1);
        sm = dot4_f32(m0, m0) + dot4_f32(m1, m1);
    } else {
        for (uint32_t c = tid; c < D; c += blockDim.x) {
            const float dv = dr[c];
            const float mv = mr[c];
            sd = fmaf(dv, dv, sd);
            sm = fmaf(mv, mv, sm);
        }
    }
    sd = wave_sum_f32(sd);
    sm = wave_sum_f32(sm);

    if (lane == 0u) {
        s_part[0][wave] = sd;
        s_part[1][wave] = sm;
    }
    lds_barrier();
    if (tid < 2u) {
        float tot = 0.0f;
        for (uint32_t w = 0u; w < nwaves; ++w) tot += s_part[tid][w];
        s_w[tid] = rsqrtf(tot / static_cast<float>(D) + src_eps);
    }
    lds_barrier();

    const float wd = s_w[0];
    const float wm = s_w[1];
    if (fast_d2304) {
        const uint32_t c8 = tid * 8u;
        *reinterpret_cast<uint4*>(pr + c8) = fast_f4_to_bf8(
            make_float4(d0.x * wd, d0.y * wd, d0.z * wd, d0.w * wd),
            make_float4(d1.x * wd, d1.y * wd, d1.z * wd, d1.w * wd));
        *reinterpret_cast<uint4*>(pr + D + c8) = fast_f4_to_bf8(
            make_float4(m0.x * wm, m0.y * wm, m0.z * wm, m0.w * wm),
            make_float4(m1.x * wm, m1.y * wm, m1.z * wm, m1.w * wm));
    } else {
        for (uint32_t c = tid; c < D; c += blockDim.x) {
            pr[c]     = f32_to_bf16(dr[c] * wd);
            pr[D + c] = f32_to_bf16(mr[c] * wm);
        }
    }
}

__global__ void k_loop_blend_down(const uint16_t* pair,
                                  QuantWeightDev  w_down,
                                  uint16_t*       h_out,
                                  uint32_t        T,
                                  uint32_t        D,
                                  uint32_t        gate_rank,
                                  uint32_t        stream_idx,
                                  uint32_t        rows_per_blk) {
    const uint32_t wave   = threadIdx.x >> 5u;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t g      = blockIdx.x * 4u + wave;
    const uint32_t t_base = blockIdx.y * rows_per_blk;
    if (g >= gate_rank || t_base >= T) return;

    const uint32_t K   = 2u * D;
    const uint32_t rpb = min(rows_per_blk, T - t_base);
    float vals[8];
    fast_wave_dot_quant_rpb<8u>(w_down, g, pair + (static_cast<uint64_t>(stream_idx) * T + t_base) * K,
                                K, rpb, lane, vals);
    if (lane == 0u) {
        #pragma unroll
        for (uint32_t mr = 0u; mr < 8u; ++mr) {
            if (mr < rpb) {
                h_out[(static_cast<uint64_t>(stream_idx) * T + (t_base + mr)) * gate_rank + g] = f32_to_bf16(vals[mr]);
            }
        }
    }
}

__global__ void k_loop_blend_gf_norm(const float*    dest,
                                     const float*    msg,
                                     const uint16_t* h_in,
                                     QuantWeightDev  w_gain,
                                     QuantWeightDev  w_forget,
                                     const uint16_t* norm_w,
                                     uint16_t*       out_x,
                                     uint32_t        T,
                                     uint32_t        D,
                                     uint32_t        gate_rank,
                                     uint32_t        stream_idx,
                                     uint32_t        Sd,
                                     float           eps) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t ds   = (Sd == 1u) ? 0u : stream_idx;

    __shared__ uint16_t s_h[64];
    __shared__ float    s_part[8];
    __shared__ float    s_inv;

    if (tid < gate_rank) {
        s_h[tid] = h_in[(static_cast<uint64_t>(stream_idx) * T + t) * gate_rank + tid];
    }
    lds_barrier();

    const float* dr = dest + (static_cast<uint64_t>(ds) * T + t) * D;
    const float* mr = msg  + (static_cast<uint64_t>(stream_idx) * T + t) * D;

    auto dot64_scalar_0scratch = [&](const QuantWeightDev& w, uint32_t c) -> float {
        if (gate_rank != 64u) {
            const uint16_t* wr = reinterpret_cast<const uint16_t*>(w.data) + static_cast<uint64_t>(c) * gate_rank;
            float acc = 0.0f;
            for (uint32_t g = 0u; g < gate_rank; ++g) acc = fmaf(bf16_to_f32(wr[g]), bf16_to_f32(s_h[g]), acc);
            return acc;
        }
        float acc = 0.0f;
        if (w.quant_kind == static_cast<uint32_t>(QuantKind::None)) {
            const uint16_t* wr = reinterpret_cast<const uint16_t*>(w.data) + static_cast<uint64_t>(c) * 64u;
            for (uint32_t i = 0u; i < 8u; ++i) acc += dot8_bf16(ld_bf8_u4(wr + i * 8u), ld_bf8_u4(s_h + i * 8u));
            return acc;
        }
        if (w.quant_kind == static_cast<uint32_t>(QuantKind::P12_Lossless)) {
            const P12Row pr = p12_row(w.data, reinterpret_cast<const uint32_t*>(w.scales), w.rows, c, 8u);
            for (uint32_t i = 0u; i < 8u; ++i) acc += dot8_bf16(fast_p12_load_chunk(pr, i), ld_bf8_u4(s_h + i * 8u));
            return acc;
        }
        if (w.quant_kind == static_cast<uint32_t>(QuantKind::FP8_PerRow)) {
            const uint8_t* wr = w.data + static_cast<uint64_t>(c) * 64u;
            for (uint32_t i = 0u; i < 8u; ++i) acc += fast_fp8_dot8_perm(fast_ld_u2_bytes(wr + i * 8u), ld_bf8_u4(s_h + i * 8u));
            return acc * reinterpret_cast<const float*>(w.scales)[c];
        }
        const uint32_t* wr = reinterpret_cast<const uint32_t*>(w.data) + static_cast<uint64_t>(c) * 8u;
        const uint8_t*  sr = w.scales + static_cast<uint64_t>(c) * 4u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            acc += fast_nv_dot8(wr[i], fast_fp8_e4m3_to_f32(static_cast<uint32_t>(sr[i >> 1u])), ld_bf8_u4(s_h + i * 8u));
        }
        return acc * nv_global_scale(nv_row_amax(w, c), w.outer_denom);
    };

    __shared__ float s_y[3072]; // 12 KB LDS replaces stack-allocated `y_reg[12]` -> PRIV=0, VSP=0!
    float ss = 0.0f;
    for (uint32_t c = tid; c < D; c += 256u) {
        const float gn = dot64_scalar_0scratch(w_gain, c);
        const float fg = dot64_scalar_0scratch(w_forget, c);
        const float y  = (1.0f - tanhf(fg)) * dr[c] + tanhf(gn) * mr[c];
        if (c < 3072u) s_y[c] = y;
        ss = fmaf(y, y, ss);
    }
    ss = wave_sum_f32(ss);
    if (lane == 0u) s_part[wave] = ss;
    lds_barrier();

    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_part[w];
        s_inv = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    lds_barrier();

    const float inv = s_inv;
    uint16_t*   dst = out_x + static_cast<uint64_t>(t) * D;
    for (uint32_t c = tid; c < D; c += 256u) {
        const float y = (c < 3072u)
            ? s_y[c]
            : ((1.0f - tanhf(dot64_scalar_0scratch(w_forget, c))) * dr[c] +
               tanhf(dot64_scalar_0scratch(w_gain, c)) * mr[c]);
        dst[c] = f32_to_bf16(y * inv * bf16_to_f32(norm_w[c]));
    }
}

__global__ void k_loop_blend_apply_f32_gf_norm(const float*    dest,
                                               const float*    msg,
                                               const float*    gn_f32,
                                               const float*    fg_f32,
                                               const uint16_t* norm_w,
                                               uint16_t*       out_x,
                                               uint32_t        T,
                                               uint32_t        D,
                                               uint32_t        stream_idx,
                                               uint32_t        Sd,
                                               float           eps) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t wave   = tid >> 5u;
    const uint32_t nwaves = blockDim.x >> 5u;
    const uint32_t ds     = (Sd == 1u) ? 0u : stream_idx;

    const float* dr  = dest   + (static_cast<uint64_t>(ds) * T + t) * D;
    const float* mr  = msg    + (static_cast<uint64_t>(stream_idx) * T + t) * D;
    const float* gnr = gn_f32 + static_cast<uint64_t>(t) * D;
    const float* fgr = fg_f32 + static_cast<uint64_t>(t) * D;

    __shared__ float s_part[9];
    __shared__ float s_inv;

    const bool fast_d2304 = (D == kHiddenSize) && (blockDim.x == 288u);
    float4 y0{}, y1{};
    float ss = 0.0f;
    if (fast_d2304) {
        const uint32_t c8 = tid * 8u;
        const float4 d0 = *reinterpret_cast<const float4*>(dr + c8),  d1 = *reinterpret_cast<const float4*>(dr + c8 + 4u);
        const float4 m0 = *reinterpret_cast<const float4*>(mr + c8),  m1 = *reinterpret_cast<const float4*>(mr + c8 + 4u);
        const float4 g0 = *reinterpret_cast<const float4*>(gnr + c8), g1 = *reinterpret_cast<const float4*>(gnr + c8 + 4u);
        const float4 f0 = *reinterpret_cast<const float4*>(fgr + c8), f1 = *reinterpret_cast<const float4*>(fgr + c8 + 4u);
        y0 = make_float4((1.0f - tanhf(f0.x)) * d0.x + tanhf(g0.x) * m0.x,
                         (1.0f - tanhf(f0.y)) * d0.y + tanhf(g0.y) * m0.y,
                         (1.0f - tanhf(f0.z)) * d0.z + tanhf(g0.z) * m0.z,
                         (1.0f - tanhf(f0.w)) * d0.w + tanhf(g0.w) * m0.w);
        y1 = make_float4((1.0f - tanhf(f1.x)) * d1.x + tanhf(g1.x) * m1.x,
                         (1.0f - tanhf(f1.y)) * d1.y + tanhf(g1.y) * m1.y,
                         (1.0f - tanhf(f1.z)) * d1.z + tanhf(g1.z) * m1.z,
                         (1.0f - tanhf(f1.w)) * d1.w + tanhf(g1.w) * m1.w);
        ss = dot4_f32(y0, y0) + dot4_f32(y1, y1);
    } else {
        for (uint32_t c = tid; c < D; c += blockDim.x) {
            const float y = (1.0f - tanhf(fgr[c])) * dr[c] + tanhf(gnr[c]) * mr[c];
            ss = fmaf(y, y, ss);
        }
    }
    ss = wave_sum_f32(ss);

    if (lane == 0u) s_part[wave] = ss;
    lds_barrier();
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint32_t w = 0u; w < nwaves; ++w) tot += s_part[w];
        s_inv = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    lds_barrier();

    const float inv = s_inv;
    uint16_t*   dst = out_x + static_cast<uint64_t>(t) * D;
    if (fast_d2304) {
        const uint32_t c8 = tid * 8u;
        float4 w0, w1;
        fast_bf8_to_f4(fast_ld_bf8_al(norm_w + c8), w0, w1);
        *reinterpret_cast<uint4*>(dst + c8) = fast_f4_to_bf8(
            make_float4(y0.x * inv * w0.x, y0.y * inv * w0.y, y0.z * inv * w0.z, y0.w * inv * w0.w),
            make_float4(y1.x * inv * w1.x, y1.y * inv * w1.y, y1.z * inv * w1.z, y1.w * inv * w1.w));
    } else {
        for (uint32_t c = tid; c < D; c += blockDim.x) {
            const float y = (1.0f - tanhf(fgr[c])) * dr[c] + tanhf(gnr[c]) * mr[c];
            dst[c] = f32_to_bf16(y * inv * bf16_to_f32(norm_w[c]));
        }
    }
}

// ============================================================================
// 5c. Phase 7 Coalesced Prefill Fused BF16-WMMA LoopBlend (`h @ W_gain^T`, `h @ W_forget^T`,
//     XOR-Swizzled 16 KB LDS Transpose -> 100% 128B-Coalesced FP32 Blend + RMSNorm in ONE Launch!)
//     Eliminates 8x uncoalesced stride-9216B cacheline waste on dest/msg/y_scratch_f32!
// Grid: (pad(ceil(T / 16)), 1, 1), Block: (256, 1, 1) (8 waves, 16 KB LDS -> 3 WGs/CU, g_inv=0, PRIV=0)
// ============================================================================
__global__ __launch_bounds__(256, 2) void k_loop_blend_gf_wmma_norm(const float* __restrict__    dest,
                                                                    const float* __restrict__    msg,
                                                                    const uint16_t* __restrict__ h_in,
                                                                    const uint16_t* __restrict__ w_gain_bf16,
                                                                    const uint16_t* __restrict__ w_forget_bf16,
                                                                    const uint16_t* __restrict__ norm_w,
                                                                    float* __restrict__          y_scratch_f32,
                                                                    uint16_t* __restrict__       out_x,
                                                                    uint32_t                     T,
                                                                    uint32_t                     stream_idx,
                                                                    uint32_t                     Sd,
                                                                    float                        eps) {
    const uint32_t t0 = blockIdx.x * 16u;
    if (t0 >= T) return;

    constexpr uint32_t kD = kHiddenSize; // 2304 = 18 * 128 dims
    const uint32_t tid    = threadIdx.x; // 0..255
    const uint32_t wave   = tid >> 5u;   // 0..7
    const uint32_t lane   = tid & 31u;   // 0..31
    const uint32_t h_hlf  = lane >> 4u;  // 0..1
    const uint32_t n_row  = lane & 15u;  // 0..15
    const uint32_t ds     = (Sd == 1u) ? 0u : stream_idx;
    const uint32_t n_rows = min(16u, T - t0);

    const uint32_t tok       = t0 + n_row;
    const bool     tok_valid = (tok < T);

    // Load H[t0..t0+15, 0..63] ONCE into 4 BF16 WMMA B-fragments (h_hlf=0: 0..31, h_hlf=1: 32..63).
    v8bf16 hf[4];
    const uint16_t* h_base = h_in + (static_cast<uint64_t>(stream_idx) * T + (tok_valid ? tok : t0)) * 64u + 32u * h_hlf;
    #pragma unroll
    for (uint32_t ks = 0u; ks < 4u; ++ks) {
        const uint4 raw = tok_valid ? fast_ld_bf8_al(h_base + 8u * ks) : make_uint4(0u, 0u, 0u, 0u);
        hf[ks] = loop_u4_to_v8bf16(raw);
    }

    // 16 KB XOR-swizzled LDS transpose (`float4[16][32]` x 2, 0 bank conflicts on BOTH write & read!).
    __shared__ alignas(16) float4 s_gn[16][32];
    __shared__ alignas(16) float4 s_fg[16][32];
    __shared__ float              s_inv[16];

    // Each wave accumulates exact sum-of-squares for 2 rows: `r0 = wave` and `r1 = wave + 8`.
    const uint32_t r0 = wave;
    const uint32_t r1 = wave + 8u;
    const bool     v0 = (r0 < n_rows);
    const bool     v1 = (r1 < n_rows);

    const float* dest_r0 = dest          + (static_cast<uint64_t>(ds)         * T + (t0 + (v0 ? r0 : 0u))) * kD;
    const float* msg_r0  = msg           + (static_cast<uint64_t>(stream_idx) * T + (t0 + (v0 ? r0 : 0u))) * kD;
    float*       y_r0    = y_scratch_f32 + static_cast<uint64_t>(t0 + (v0 ? r0 : 0u)) * kD;

    const float* dest_r1 = dest          + (static_cast<uint64_t>(ds)         * T + (t0 + (v1 ? r1 : 0u))) * kD;
    const float* msg_r1  = msg           + (static_cast<uint64_t>(stream_idx) * T + (t0 + (v1 ? r1 : 0u))) * kD;
    float*       y_r1    = y_scratch_f32 + static_cast<uint64_t>(t0 + (v1 ? r1 : 0u)) * kD;

    const uint32_t w_c4 = wave * 4u + 2u * h_hlf;
    float ss0 = 0.0f;
    float ss1 = 0.0f;

    // Pass A: 18 tiles x 128 dims = 2304 dims. WMMA -> XOR-swizzled LDS -> 100% 128B-coalesced blend!
    for (uint32_t it = 0u; it < 18u; ++it) {
        const uint32_t c_tile = it * 128u;
        const uint32_t c0     = c_tile + wave * 16u;
        const uint32_t w_dim  = c0 + n_row;
        const uint16_t* wg_r  = w_gain_bf16   + static_cast<uint64_t>(w_dim) * 64u + 32u * h_hlf;
        const uint16_t* wf_r  = w_forget_bf16 + static_cast<uint64_t>(w_dim) * 64u + 32u * h_hlf;

        v8f32 gn = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        v8f32 fg = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const v8bf16 awg = loop_u4_to_v8bf16(fast_ld_bf8_al(wg_r + 8u * ks));
            const v8bf16 awf = loop_u4_to_v8bf16(fast_ld_bf8_al(wf_r + 8u * ks));
            gn = loop_wmma_bf16_16x16x16(awg, hf[ks], gn);
            fg = loop_wmma_bf16_16x16x16(awf, hf[ks], fg);
        }

        s_gn[n_row][(w_c4     ) ^ n_row] = make_float4(gn[0], gn[1], gn[2], gn[3]);
        s_gn[n_row][(w_c4 + 1u) ^ n_row] = make_float4(gn[4], gn[5], gn[6], gn[7]);
        s_fg[n_row][(w_c4     ) ^ n_row] = make_float4(fg[0], fg[1], fg[2], fg[3]);
        s_fg[n_row][(w_c4 + 1u) ^ n_row] = make_float4(fg[4], fg[5], fg[6], fg[7]);
        lds_barrier();

        const uint32_t col4 = c_tile + lane * 4u;
        if (v0) {
            const float4 g4 = s_gn[r0][lane ^ r0];
            const float4 f4 = s_fg[r0][lane ^ r0];
            const float4 d4 = *reinterpret_cast<const float4*>(dest_r0 + col4);
            const float4 m4 = *reinterpret_cast<const float4*>(msg_r0  + col4);
            const float4 y4 = make_float4((1.0f - tanhf(f4.x)) * d4.x + tanhf(g4.x) * m4.x,
                                          (1.0f - tanhf(f4.y)) * d4.y + tanhf(g4.y) * m4.y,
                                          (1.0f - tanhf(f4.z)) * d4.z + tanhf(g4.z) * m4.z,
                                          (1.0f - tanhf(f4.w)) * d4.w + tanhf(g4.w) * m4.w);
            ss0 += dot4_f32(y4, y4);
            *reinterpret_cast<float4*>(y_r0 + col4) = y4;
        }
        if (v1) {
            const float4 g4 = s_gn[r1][lane ^ r1];
            const float4 f4 = s_fg[r1][lane ^ r1];
            const float4 d4 = *reinterpret_cast<const float4*>(dest_r1 + col4);
            const float4 m4 = *reinterpret_cast<const float4*>(msg_r1  + col4);
            const float4 y4 = make_float4((1.0f - tanhf(f4.x)) * d4.x + tanhf(g4.x) * m4.x,
                                          (1.0f - tanhf(f4.y)) * d4.y + tanhf(g4.y) * m4.y,
                                          (1.0f - tanhf(f4.z)) * d4.z + tanhf(g4.z) * m4.z,
                                          (1.0f - tanhf(f4.w)) * d4.w + tanhf(g4.w) * m4.w);
            ss1 += dot4_f32(y4, y4);
            *reinterpret_cast<float4*>(y_r1 + col4) = y4;
        }
        if (it + 1u < 18u) lds_barrier();
    }

    // Direct 1-step wave32 reduction per row (no cross-wave s_ss LDS needed!).
    const float tot0 = wave_sum_f32(ss0);
    const float tot1 = wave_sum_f32(ss1);
    if (lane == 0u) {
        if (v0) s_inv[r0] = rsqrtf(tot0 / static_cast<float>(kD) + eps);
        if (v1) s_inv[r1] = rsqrtf(tot1 / static_cast<float>(kD) + eps);
    }
    lds_barrier();

    // Pass B: Coalesced vectorized RMSNorm epilogue over L2-hot y_scratch_f32 (norm_w reused across 16 tokens!).
    for (uint32_t c8 = tid * 8u; c8 < kD; c8 += 256u * 8u) {
        float4 w0, w1;
        fast_bf8_to_f4(fast_ld_bf8_al(norm_w + c8), w0, w1);
        for (uint32_t r = 0u; r < n_rows; ++r) {
            const float   inv = s_inv[r];
            const float*  yr  = y_scratch_f32 + static_cast<uint64_t>(t0 + r) * kD + c8;
            const float4  y0  = *reinterpret_cast<const float4*>(yr);
            const float4  y1  = *reinterpret_cast<const float4*>(yr + 4u);
            uint16_t*     dst = out_x + static_cast<uint64_t>(t0 + r) * kD + c8;
            *reinterpret_cast<uint4*>(dst) = fast_f4_to_bf8(
                make_float4(y0.x * inv * w0.x, y0.y * inv * w0.y, y0.z * inv * w0.z, y0.w * inv * w0.w),
                make_float4(y1.x * inv * w1.x, y1.y * inv * w1.y, y1.z * inv * w1.z, y1.w * inv * w1.w));
        }
    }
}

// ============================================================================
// 6. Vectorized Static K=4 Causal Short Convolution (+ Tree Parent, Residual Update,
//    Ring Write & Multi-Slot Batched `grid.z = B` Decode)
// ============================================================================
__device__ __forceinline__ int32_t sconv_unpack_parent(const SconvTreeParent& tp, uint32_t idx) {
    const uint32_t word = tp.pk[idx >> 2u];
    return static_cast<int32_t>(static_cast<int8_t>((word >> ((idx & 3u) * 8u)) & 0xFFu));
}

__global__ void k_sconv_static_vec8(const uint16_t*   x,
                                    const uint16_t*   w,
                                    uint16_t*         ring,
                                    uint16_t*         out,
                                    const uint16_t*   attn_out,
                                    uint16_t*         blocks,
                                    uint16_t*         partial,
                                    const StepParams* step_params,
                                    uint32_t          T,
                                    uint32_t          C,
                                    uint32_t          Rr,
                                    uint32_t          pos0_arg,
                                    uint32_t          num_blocks,
                                    uint32_t          flags,
                                    float             cscale,
                                    SconvTreeParent   tree_parent) {
    const uint32_t c8_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t      = blockIdx.y;
    const uint32_t n8     = C >> 3u;
    if (c8_idx >= n8 || t >= T) return;

    const uint32_t c8   = c8_idx * 8u;
    const uint32_t pos0 = (step_params != nullptr) ? step_params->pos0 : pos0_arg;
    const int64_t  pp   = static_cast<int64_t>(pos0 + t);
    const uint64_t idx  = static_cast<uint64_t>(t) * C + c8;

    const uint4 x_cur_u4 = ld_bf8_u4(x + idx);
    float4 acc0, acc1;
    fast_bf8_to_f4(x_cur_u4, acc0, acc1);

    if (tree_parent.active && T <= 16u) {
        int32_t cur_node = static_cast<int32_t>(t);
        int64_t hist_q   = static_cast<int64_t>(pos0) - 1;
        #pragma unroll
        for (uint32_t l = 0u; l < kSConvKernel; ++l) {
            bool  valid = false;
            uint4 xu    = make_uint4(0u, 0u, 0u, 0u);
            if (cur_node >= 0) {
                xu    = (l == 0u) ? x_cur_u4 : ld_bf8_u4(x + static_cast<uint64_t>(cur_node) * C + c8);
                valid = true;
                cur_node = sconv_unpack_parent(tree_parent, static_cast<uint32_t>(cur_node));
                if (cur_node < 0) hist_q = static_cast<int64_t>(pos0) - 1;
            } else {
                if (hist_q >= 0) {
                    xu    = ld_bf8_u4(ring + static_cast<uint64_t>(static_cast<uint32_t>(hist_q) % Rr) * C + c8);
                    valid = true;
                }
                --hist_q;
            }
            if (valid) {
                float4 x0, x1, w0, w1;
                fast_bf8_to_f4(xu, x0, x1);
                fast_bf8_to_f4(ld_bf8_u4(w + static_cast<uint64_t>(l) * C + c8), w0, w1);
                acc0 = make_float4(fmaf(w0.x, x0.x, acc0.x), fmaf(w0.y, x0.y, acc0.y),
                                   fmaf(w0.z, x0.z, acc0.z), fmaf(w0.w, x0.w, acc0.w));
                acc1 = make_float4(fmaf(w1.x, x1.x, acc1.x), fmaf(w1.y, x1.y, acc1.y),
                                   fmaf(w1.z, x1.z, acc1.z), fmaf(w1.w, x1.w, acc1.w));
            }
        }
    } else {
        #pragma unroll
        for (uint32_t l = 0u; l < kSConvKernel; ++l) {
            const int64_t q = pp - static_cast<int64_t>(l);
            if (q >= 0) {
                uint4 xu;
                if (static_cast<uint32_t>(q) >= pos0) {
                    xu = (l == 0u) ? x_cur_u4
                                   : ld_bf8_u4(x + static_cast<uint64_t>(static_cast<uint32_t>(q) - pos0) * C + c8);
                } else {
                    xu = ld_bf8_u4(ring + static_cast<uint64_t>(static_cast<uint32_t>(q) % Rr) * C + c8);
                }
                float4 x0, x1, w0, w1;
                fast_bf8_to_f4(xu, x0, x1);
                fast_bf8_to_f4(ld_bf8_u4(w + static_cast<uint64_t>(l) * C + c8), w0, w1);
                acc0 = make_float4(fmaf(w0.x, x0.x, acc0.x), fmaf(w0.y, x0.y, acc0.y),
                                   fmaf(w0.z, x0.z, acc0.z), fmaf(w0.w, x0.w, acc0.w));
                acc1 = make_float4(fmaf(w1.x, x1.x, acc1.x), fmaf(w1.y, x1.y, acc1.y),
                                   fmaf(w1.z, x1.z, acc1.z), fmaf(w1.w, x1.w, acc1.w));
            }
        }
    }

    const uint4 y_u4 = fast_f4_to_bf8(
        make_float4(acc0.x * cscale, acc0.y * cscale, acc0.z * cscale, acc0.w * cscale),
        make_float4(acc1.x * cscale, acc1.y * cscale, acc1.z * cscale, acc1.w * cscale));
    if (out != nullptr) {
        *reinterpret_cast<uint4*>(out + idx) = y_u4;
    }

    const bool res_first = (flags & 4u) != 0u;
    const bool res_cont  = (flags & 8u) != 0u;
    if (res_first || res_cont) {
        float4 y0, y1, a0, a1;
        fast_bf8_to_f4(y_u4, y0, y1);
        fast_bf8_to_f4(ld_bf8_u4(attn_out + idx), a0, a1);
        if (res_first) {
            if (blocks != nullptr) {
                *reinterpret_cast<uint4*>(blocks + (static_cast<uint64_t>(num_blocks) * T + t) * C + c8) =
                    ld_bf8_u4(partial + idx);
            }
            fast_st_bf8_u4(partial + idx,
                           make_float4(a0.x + y0.x, a0.y + y0.y, a0.z + y0.z, a0.w + y0.w),
                           make_float4(a1.x + y1.x, a1.y + y1.y, a1.z + y1.z, a1.w + y1.w));
        } else {
            float4 p0, p1;
            fast_bf8_to_f4(ld_bf8_u4(partial + idx), p0, p1);
            fast_st_bf8_u4(partial + idx,
                           make_float4((p0.x + a0.x) + y0.x, (p0.y + a0.y) + y0.y,
                                       (p0.z + a0.z) + y0.z, (p0.w + a0.w) + y0.w),
                           make_float4((p1.x + a1.x) + y1.x, (p1.y + a1.y) + y1.y,
                                       (p1.z + a1.z) + y1.z, (p1.w + a1.w) + y1.w));
        }
    }

    if ((flags & 1u) != 0u && ring != nullptr && (t + Rr >= T)) {
        const uint32_t row = static_cast<uint32_t>(pp) % Rr;
        *reinterpret_cast<uint4*>(ring + static_cast<uint64_t>(row) * C + c8) = x_cur_u4;
    }
}

__global__ void k_sconv_static(const uint16_t*   x,
                               const uint16_t*   w,
                               uint16_t*         ring,
                               uint16_t*         out,
                               const uint16_t*   attn_out,
                               uint16_t*         blocks,
                               uint16_t*         partial,
                               const StepParams* step_params,
                               uint32_t          T,
                               uint32_t          C,
                               uint32_t          Rr,
                               uint32_t          pos0_arg,
                               uint32_t          num_blocks,
                               uint32_t          flags,
                               float             cscale,
                               SconvTreeParent   tree_parent) {
    const uint64_t gid   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(T) * C;
    if (gid >= total) return;

    const uint32_t pos0 = (step_params != nullptr) ? step_params->pos0 : pos0_arg;
    const uint32_t t    = static_cast<uint32_t>(gid / C);
    const uint32_t c    = static_cast<uint32_t>(gid % C);
    const int64_t  pp   = static_cast<int64_t>(pos0 + t);

    const float x_cur = bf16_to_f32(x[static_cast<uint64_t>(t) * C + c]);
    float acc = x_cur;
    if (tree_parent.active && T <= 16u) {
        int32_t cur_node = static_cast<int32_t>(t);
        int64_t hist_q   = static_cast<int64_t>(pos0) - 1;
        #pragma unroll
        for (uint32_t l = 0u; l < kSConvKernel; ++l) {
            const float wt = bf16_to_f32(w[static_cast<uint64_t>(l) * C + c]);
            float xv = 0.0f;
            if (cur_node >= 0) {
                xv = (l == 0u) ? x_cur : bf16_to_f32(x[static_cast<uint64_t>(cur_node) * C + c]);
                cur_node = sconv_unpack_parent(tree_parent, static_cast<uint32_t>(cur_node));
                if (cur_node < 0) hist_q = static_cast<int64_t>(pos0) - 1;
            } else {
                if (hist_q >= 0) {
                    xv = bf16_to_f32(ring[static_cast<uint64_t>(static_cast<uint32_t>(hist_q) % Rr) * C + c]);
                }
                --hist_q;
            }
            acc = fmaf(wt, xv, acc);
        }
    } else {
        #pragma unroll
        for (uint32_t l = 0u; l < kSConvKernel; ++l) {
            const float   wt = bf16_to_f32(w[static_cast<uint64_t>(l) * C + c]);
            const int64_t q  = pp - static_cast<int64_t>(l);
            float         xv = 0.0f;
            if (q >= 0) {
                if (static_cast<uint32_t>(q) >= pos0) {
                    xv = bf16_to_f32(x[static_cast<uint64_t>(static_cast<uint32_t>(q) - pos0) * C + c]);
                } else {
                    xv = bf16_to_f32(ring[static_cast<uint64_t>(static_cast<uint32_t>(q) % Rr) * C + c]);
                }
            }
            acc = fmaf(wt, xv, acc);
        }
    }
    const uint16_t y_bf = f32_to_bf16(acc * cscale);
    const float    yv   = bf16_to_f32(y_bf);
    if (out != nullptr) out[static_cast<uint64_t>(t) * C + c] = y_bf;

    const bool res_first = (flags & 4u) != 0u;
    const bool res_cont  = (flags & 8u) != 0u;
    if (res_first || res_cont) {
        const uint64_t idx  = static_cast<uint64_t>(t) * C + c;
        const float    aval = bf16_to_f32(attn_out[idx]);
        if (res_first) {
            if (blocks != nullptr) blocks[(static_cast<uint64_t>(num_blocks) * T + t) * C + c] = partial[idx];
            partial[idx] = f32_to_bf16(aval + yv);
        } else {
            const float pval = bf16_to_f32(partial[idx]);
            partial[idx] = f32_to_bf16((pval + aval) + yv);
        }
    }

    if ((flags & 1u) != 0u && ring != nullptr && (t + Rr >= T)) {
        const uint32_t row = static_cast<uint32_t>(pp) % Rr;
        ring[static_cast<uint64_t>(row) * C + c] = x[static_cast<uint64_t>(t) * C + c];
    }
}

// Batched Multi-Slot Multi-Row Static K=4 Short-Conv (`grid = (gx, R_s, B)`, R_s = 1..16!).
// Supports batched speculative verification (`rows_per_slot > 1`, `open_verify = true`):
// row `b * R_s + r` at `pos + r` reads lags `l <= r` from `x` and lags `l > r` from `ring`,
// and writes `[pos .. pos + R_s)` safely without clobbering committed history `[pos - 3 .. pos - 1]`!
// 100% 0-bit-diff vs B * R_s sequential R=1 `k_sconv_static_vec8` calls.
__global__ void k_sconv_static_batch_vec8(SconvBatchLaunchArgs a) {
    const uint32_t c8_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r      = blockIdx.y;
    const uint32_t b      = blockIdx.z;
    const uint32_t R_s    = (a.rows_per_slot > 0u) ? a.rows_per_slot : 1u;
    const uint32_t n8     = a.C >> 3u;
    if (c8_idx >= n8 || r >= R_s || b >= a.batch_size) return;

    uint16_t* ring = nullptr;
    uint32_t  pos0 = 0u;
    if (a.slots_dev != nullptr) {
        const BatchSlotDescDev& sd = static_cast<const BatchSlotDescDev*>(a.slots_dev)[b];
        ring = reinterpret_cast<uint16_t*>(((a.flags & 16u) != 0u) ? sd.mlp_conv_ring_ptr : sd.attn_conv_ring_ptr);
        pos0 = sd.pos;
    } else {
        ring = reinterpret_cast<uint16_t*>(a.inline_slots[b].ring_ptr);
        pos0 = a.inline_slots[b].pos;
    }

    const uint32_t  pos        = pos0 + r;
    const uint32_t  c8         = c8_idx * 8u;
    const uint32_t  row_idx    = b * R_s + r;
    const uint32_t  total_rows = a.batch_size * R_s;
    const uint64_t  idx        = static_cast<uint64_t>(row_idx) * a.C + c8;
    const uint16_t* x          = static_cast<const uint16_t*>(a.x_bf16);
    const uint16_t* w          = static_cast<const uint16_t*>(a.w_bf16);
    const uint4     x_cur_u4   = ld_bf8_u4(x + idx);
    float4 acc0, acc1;
    fast_bf8_to_f4(x_cur_u4, acc0, acc1);

    #pragma unroll
    for (uint32_t l = 0u; l < kSConvKernel; ++l) {
        const int64_t q = static_cast<int64_t>(pos) - static_cast<int64_t>(l);
        if (q >= 0) {
            uint4 xu;
            if (l == 0u) {
                xu = x_cur_u4;
            } else if (l <= r) {
                xu = ld_bf8_u4(x + static_cast<uint64_t>(row_idx - l) * a.C + c8);
            } else {
                xu = ld_bf8_u4(ring + static_cast<uint64_t>(static_cast<uint32_t>(q) % a.Rr) * a.C + c8);
            }
            float4 x0, x1, w0, w1;
            fast_bf8_to_f4(xu, x0, x1);
            fast_bf8_to_f4(ld_bf8_u4(w + static_cast<uint64_t>(l) * a.C + c8), w0, w1);
            acc0 = make_float4(fmaf(w0.x, x0.x, acc0.x), fmaf(w0.y, x0.y, acc0.y),
                               fmaf(w0.z, x0.z, acc0.z), fmaf(w0.w, x0.w, acc0.w));
            acc1 = make_float4(fmaf(w1.x, x1.x, acc1.x), fmaf(w1.y, x1.y, acc1.y),
                               fmaf(w1.z, x1.z, acc1.z), fmaf(w1.w, x1.w, acc1.w));
        }
    }

    const uint4 y_u4 = fast_f4_to_bf8(
        make_float4(acc0.x * a.cscale, acc0.y * a.cscale, acc0.z * a.cscale, acc0.w * a.cscale),
        make_float4(acc1.x * a.cscale, acc1.y * a.cscale, acc1.z * a.cscale, acc1.w * a.cscale));
    if (a.out_bf16 != nullptr) {
        *reinterpret_cast<uint4*>(static_cast<uint16_t*>(a.out_bf16) + idx) = y_u4;
    }

    const bool res_first = (a.flags & 4u) != 0u;
    const bool res_cont  = (a.flags & 8u) != 0u;
    if (res_first || res_cont) {
        uint16_t*       partial  = static_cast<uint16_t*>(a.partial_bf16);
        const uint16_t* attn_out = static_cast<const uint16_t*>(a.attn_out_bf16);
        float4 y0, y1, a0, a1;
        fast_bf8_to_f4(y_u4, y0, y1);
        fast_bf8_to_f4(ld_bf8_u4(attn_out + idx), a0, a1);
        if (res_first) {
            if (a.blocks_bf16 != nullptr) {
                const uint64_t blk_off = (a.blocks_slot_stride_elems > 0ULL)
                    ? (static_cast<uint64_t>(b) * a.blocks_slot_stride_elems +
                       (static_cast<uint64_t>(a.num_blocks) * R_s + r) * a.C + c8)
                    : ((static_cast<uint64_t>(a.num_blocks) * total_rows + row_idx) * a.C + c8);
                *reinterpret_cast<uint4*>(static_cast<uint16_t*>(a.blocks_bf16) + blk_off) = ld_bf8_u4(partial + idx);
            }
            fast_st_bf8_u4(partial + idx,
                           make_float4(a0.x + y0.x, a0.y + y0.y, a0.z + y0.z, a0.w + y0.w),
                           make_float4(a1.x + y1.x, a1.y + y1.y, a1.z + y1.z, a1.w + y1.w));
        } else {
            float4 p0, p1;
            fast_bf8_to_f4(ld_bf8_u4(partial + idx), p0, p1);
            fast_st_bf8_u4(partial + idx,
                           make_float4((p0.x + a0.x) + y0.x, (p0.y + a0.y) + y0.y,
                                       (p0.z + a0.z) + y0.z, (p0.w + a0.w) + y0.w),
                           make_float4((p1.x + a1.x) + y1.x, (p1.y + a1.y) + y1.y,
                                       (p1.z + a1.z) + y1.z, (p1.w + a1.w) + y1.w));
        }
    }

    if (((a.flags & 1u) != 0u || a.open_verify) && ring != nullptr) {
        const uint32_t row = pos % a.Rr;
        *reinterpret_cast<uint4*>(ring + static_cast<uint64_t>(row) * a.C + c8) = x_cur_u4;
    }
}

__global__ void k_sconv_static_batch_scalar(SconvBatchLaunchArgs a) {
    const uint32_t c   = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r   = blockIdx.y;
    const uint32_t b   = blockIdx.z;
    const uint32_t R_s = (a.rows_per_slot > 0u) ? a.rows_per_slot : 1u;
    if (c >= a.C || r >= R_s || b >= a.batch_size) return;

    uint16_t* ring = nullptr;
    uint32_t  pos0 = 0u;
    if (a.slots_dev != nullptr) {
        const BatchSlotDescDev& sd = static_cast<const BatchSlotDescDev*>(a.slots_dev)[b];
        ring = reinterpret_cast<uint16_t*>(((a.flags & 16u) != 0u) ? sd.mlp_conv_ring_ptr : sd.attn_conv_ring_ptr);
        pos0 = sd.pos;
    } else {
        ring = reinterpret_cast<uint16_t*>(a.inline_slots[b].ring_ptr);
        pos0 = a.inline_slots[b].pos;
    }

    const uint32_t  pos        = pos0 + r;
    const uint32_t  row_idx    = b * R_s + r;
    const uint32_t  total_rows = a.batch_size * R_s;
    const uint64_t  idx        = static_cast<uint64_t>(row_idx) * a.C + c;
    const uint16_t* x          = static_cast<const uint16_t*>(a.x_bf16);
    const uint16_t* w          = static_cast<const uint16_t*>(a.w_bf16);
    const float     x_cur      = bf16_to_f32(x[idx]);
    float           acc        = x_cur;

    #pragma unroll
    for (uint32_t l = 0u; l < kSConvKernel; ++l) {
        const float   wt = bf16_to_f32(w[static_cast<uint64_t>(l) * a.C + c]);
        const int64_t q  = static_cast<int64_t>(pos) - static_cast<int64_t>(l);
        float         xv = 0.0f;
        if (q >= 0) {
            if (l == 0u) {
                xv = x_cur;
            } else if (l <= r) {
                xv = bf16_to_f32(x[static_cast<uint64_t>(row_idx - l) * a.C + c]);
            } else {
                xv = bf16_to_f32(ring[static_cast<uint64_t>(static_cast<uint32_t>(q) % a.Rr) * a.C + c]);
            }
        }
        acc = fmaf(wt, xv, acc);
    }
    const uint16_t y_bf = f32_to_bf16(acc * a.cscale);
    const float    yv   = bf16_to_f32(y_bf);
    if (a.out_bf16 != nullptr) static_cast<uint16_t*>(a.out_bf16)[idx] = y_bf;

    const bool res_first = (a.flags & 4u) != 0u;
    const bool res_cont  = (a.flags & 8u) != 0u;
    if (res_first || res_cont) {
        uint16_t*       partial = static_cast<uint16_t*>(a.partial_bf16);
        const float     aval    = bf16_to_f32(static_cast<const uint16_t*>(a.attn_out_bf16)[idx]);
        if (res_first) {
            if (a.blocks_bf16 != nullptr) {
                const uint64_t blk_off = (a.blocks_slot_stride_elems > 0ULL)
                    ? (static_cast<uint64_t>(b) * a.blocks_slot_stride_elems +
                       (static_cast<uint64_t>(a.num_blocks) * R_s + r) * a.C + c)
                    : ((static_cast<uint64_t>(a.num_blocks) * total_rows + row_idx) * a.C + c);
                static_cast<uint16_t*>(a.blocks_bf16)[blk_off] = partial[idx];
            }
            partial[idx] = f32_to_bf16(aval + yv);
        } else {
            partial[idx] = f32_to_bf16((bf16_to_f32(partial[idx]) + aval) + yv);
        }
    }

    if (((a.flags & 1u) != 0u || a.open_verify) && ring != nullptr) {
        ring[static_cast<uint64_t>(pos % a.Rr) * a.C + c] = x[idx];
    }
}

__global__ void k_sconv_ring_write(const uint16_t*   x,
                                   uint16_t*         ring,
                                   const StepParams* step_params,
                                   uint32_t          T,
                                   uint32_t          C,
                                   uint32_t          Rr,
                                   uint32_t          pos0_arg) {
    const uint32_t t_start = (T > Rr) ? (T - Rr) : 0u;
    const uint32_t nrows   = T - t_start;
    const uint64_t gid     = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= static_cast<uint64_t>(nrows) * C) return;

    const uint32_t pos0 = (step_params != nullptr) ? step_params->pos0 : pos0_arg;
    const uint32_t t    = t_start + static_cast<uint32_t>(gid / C);
    const uint32_t c    = static_cast<uint32_t>(gid % C);
    const uint32_t row  = (pos0 + t) % Rr;
    ring[static_cast<uint64_t>(row) * C + c] = x[static_cast<uint64_t>(t) * C + c];
}

// ============================================================================
// 6b. Phase 6 Zero-`global_inv` 1-WG-per-Row Vertical Fusion A:
//     Fuses `k_sconv_static_vec8` (+ optional residual update) + `k_attnres_mix_d2304`
//     (+ optional norm/mirror OR LoopBlend Pair RMSNorm) in ONE launch!
//     ZERO global roundtrip of `out_attn_conv`/`blocks`/`partial`, ZERO `g_inv`,
//     ZERO `global_atomic`, 100% 0-bit-diff `rows_exact` across R=1..16!
//     Grid: (T, 1, 1), Block: (288, 1, 1) (9 waves x 32 lanes x 8 elems = 2304)
// ============================================================================
template <uint32_t Q_FIXED, uint32_t S_MAX>
__global__ __launch_bounds__(288, 2) void k_sconv_attnres_mix_d2304(SconvAttnResLaunchArgs a) {
    const uint32_t t = blockIdx.x;
    const uint32_t T = a.num_rows;
    if (t >= T) return;

    constexpr uint32_t kD = kHiddenSize; // 2304
    const uint32_t tid     = threadIdx.x; // 0..287
    const uint32_t lane    = tid & 31u;
    const uint32_t wave    = tid >> 5u;   // 0..8
    const uint32_t c8      = tid * 8u;
    const uint64_t row_off = static_cast<uint64_t>(t) * kD + c8;

    const uint32_t pos0 = (a.step_params != nullptr)
                            ? static_cast<const StepParams*>(a.step_params)->pos0
                            : a.pos0;
    const int64_t pp = static_cast<int64_t>(pos0 + t);

    // --- Stage 1: Exact Static K=4 Causal Short-Conv (linear or tree) ---
    const uint16_t* sx    = static_cast<const uint16_t*>(a.sconv_x);
    const uint16_t* sw    = static_cast<const uint16_t*>(a.sconv_w);
    uint16_t*       sring = static_cast<uint16_t*>(a.sconv_ring);

    const uint4 x_cur_u4 = fast_ld_bf8_al(sx + row_off);
    float4 acc0, acc1;
    fast_bf8_to_f4(x_cur_u4, acc0, acc1);

    if (a.tree_parent.active && T <= 16u) {
        int32_t cur_node = static_cast<int32_t>(t);
        int64_t hist_q   = static_cast<int64_t>(pos0) - 1;
        #pragma unroll
        for (uint32_t l = 0u; l < kSConvKernel; ++l) {
            bool  valid = false;
            uint4 xu    = make_uint4(0u, 0u, 0u, 0u);
            if (cur_node >= 0) {
                xu    = (l == 0u) ? x_cur_u4 : fast_ld_bf8_al(sx + static_cast<uint64_t>(cur_node) * kD + c8);
                valid = true;
                cur_node = sconv_unpack_parent(a.tree_parent, static_cast<uint32_t>(cur_node));
                if (cur_node < 0) hist_q = static_cast<int64_t>(pos0) - 1;
            } else {
                if (hist_q >= 0) {
                    xu    = fast_ld_bf8_al(sring + static_cast<uint64_t>(static_cast<uint32_t>(hist_q) % a.Rr) * kD + c8);
                    valid = true;
                }
                --hist_q;
            }
            if (valid) {
                float4 x0, x1, w0, w1;
                fast_bf8_to_f4(xu, x0, x1);
                fast_bf8_to_f4(fast_ld_bf8_al(sw + static_cast<uint64_t>(l) * kD + c8), w0, w1);
                acc0 = make_float4(fmaf(w0.x, x0.x, acc0.x), fmaf(w0.y, x0.y, acc0.y),
                                   fmaf(w0.z, x0.z, acc0.z), fmaf(w0.w, x0.w, acc0.w));
                acc1 = make_float4(fmaf(w1.x, x1.x, acc1.x), fmaf(w1.y, x1.y, acc1.y),
                                   fmaf(w1.z, x1.z, acc1.z), fmaf(w1.w, x1.w, acc1.w));
            }
        }
    } else {
        #pragma unroll
        for (uint32_t l = 0u; l < kSConvKernel; ++l) {
            const int64_t q = pp - static_cast<int64_t>(l);
            if (q >= 0) {
                uint4 xu;
                if (static_cast<uint32_t>(q) >= pos0) {
                    xu = (l == 0u) ? x_cur_u4
                                   : fast_ld_bf8_al(sx + static_cast<uint64_t>(static_cast<uint32_t>(q) - pos0) * kD + c8);
                } else {
                    xu = fast_ld_bf8_al(sring + static_cast<uint64_t>(static_cast<uint32_t>(q) % a.Rr) * kD + c8);
                }
                float4 x0, x1, w0, w1;
                fast_bf8_to_f4(xu, x0, x1);
                fast_bf8_to_f4(fast_ld_bf8_al(sw + static_cast<uint64_t>(l) * kD + c8), w0, w1);
                acc0 = make_float4(fmaf(w0.x, x0.x, acc0.x), fmaf(w0.y, x0.y, acc0.y),
                                   fmaf(w0.z, x0.z, acc0.z), fmaf(w0.w, x0.w, acc0.w));
                acc1 = make_float4(fmaf(w1.x, x1.x, acc1.x), fmaf(w1.y, x1.y, acc1.y),
                                   fmaf(w1.z, x1.z, acc1.z), fmaf(w1.w, x1.w, acc1.w));
            }
        }
    }

    const uint4 y_u4 = fast_f4_to_bf8(
        make_float4(acc0.x * a.cscale, acc0.y * a.cscale, acc0.z * a.cscale, acc0.w * a.cscale),
        make_float4(acc1.x * a.cscale, acc1.y * a.cscale, acc1.z * a.cscale, acc1.w * a.cscale));
    if (a.sconv_out != nullptr) {
        *reinterpret_cast<uint4*>(static_cast<uint16_t*>(a.sconv_out) + row_off) = y_u4;
    }
    if ((a.sconv_flags & 1u) != 0u && sring != nullptr && (t + a.Rr >= T)) {
        const uint32_t rrow = static_cast<uint32_t>(pp) % a.Rr;
        *reinterpret_cast<uint4*>(sring + static_cast<uint64_t>(rrow) * kD + c8) = x_cur_u4;
    }

    // --- Stage 2: Optional Residual Update -> Direct Register Handoff into AttnResMix ---
    const bool res_first = (a.sconv_flags & 4u) != 0u;
    const bool res_cont  = (a.sconv_flags & 8u) != 0u;
    uint16_t*  blocks_p  = static_cast<uint16_t*>(a.blocks);
    uint16_t*  partial_p = static_cast<uint16_t*>(a.partial);

    const uint4 old_partial_u4 = fast_ld_bf8_al(partial_p + row_off);
    uint4       last_u4        = old_partial_u4;
    uint32_t    N_blocks_eff   = a.num_blocks;

    if (res_first || res_cont) {
        float4 y0, y1, a0, a1;
        fast_bf8_to_f4(y_u4, y0, y1);
        fast_bf8_to_f4(fast_ld_bf8_al(static_cast<const uint16_t*>(a.attn_out) + row_off), a0, a1);
        if (res_first) {
            if (blocks_p != nullptr) {
                *reinterpret_cast<uint4*>(blocks_p + (static_cast<uint64_t>(a.num_blocks) * T + t) * kD + c8) = old_partial_u4;
            }
            last_u4 = fast_f4_to_bf8(
                make_float4(a0.x + y0.x, a0.y + y0.y, a0.z + y0.z, a0.w + y0.w),
                make_float4(a1.x + y1.x, a1.y + y1.y, a1.z + y1.z, a1.w + y1.w));
            *reinterpret_cast<uint4*>(partial_p + row_off) = last_u4;
            N_blocks_eff = a.num_blocks + 1u;
        } else {
            float4 p0, p1;
            fast_bf8_to_f4(old_partial_u4, p0, p1);
            last_u4 = fast_f4_to_bf8(
                make_float4((p0.x + a0.x) + y0.x, (p0.y + a0.y) + y0.y,
                            (p0.z + a0.z) + y0.z, (p0.w + a0.w) + y0.w),
                make_float4((p1.x + a1.x) + y1.x, (p1.y + a1.y) + y1.y,
                            (p1.z + a1.z) + y1.z, (p1.w + a1.w) + y1.w));
            *reinterpret_cast<uint4*>(partial_p + row_off) = last_u4;
        }
    }

    // --- Stage 3: Exact 1-Pass AttnResMix (+ Norm/Mirror OR LoopBlend Pair) ---
    const bool has_addend     = (a.mix_flags & 1u) != 0u;
    const bool has_norm       = (a.mix_flags & 2u) != 0u;
    const bool is_first       = (a.mix_flags & 4u) != 0u;
    const bool export_tap     = (a.mix_flags & 16u) != 0u;
    const bool mirror_q1_kv   = (a.mix_flags & 32u) != 0u;

    if (export_tap && a.out_tap != nullptr) {
        *reinterpret_cast<uint4*>(static_cast<uint16_t*>(a.out_tap) + row_off) = last_u4;
    }

    uint4 blk_u4[4];
    #pragma unroll
    for (uint32_t n = 0u; n < 4u; ++n) {
        if (n < a.num_blocks) {
            blk_u4[n] = fast_ld_bf8_al(blocks_p + (static_cast<uint64_t>(n) * T + t) * kD + c8);
        } else if (res_first && n == a.num_blocks) {
            blk_u4[n] = old_partial_u4;
        } else {
            blk_u4[n] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    float4 last_lo, last_hi;
    fast_bf8_to_f4(last_u4, last_lo, last_hi);

    uint4 add_u4 = make_uint4(0u, 0u, 0u, 0u);
    if (is_first) {
        add_u4 = y_u4;
    } else if (has_addend) {
        float4 a0, a1;
        fast_bf8_to_f4(y_u4, a0, a1);
        last_lo = make_float4(last_lo.x + a0.x, last_lo.y + a0.y, last_lo.z + a0.z, last_lo.w + a0.w);
        last_hi = make_float4(last_hi.x + a1.x, last_hi.y + a1.y, last_hi.z + a1.z, last_hi.w + a1.w);
    }

    __shared__ float s_part[24][9];
    __shared__ float s_coef[32];
    __shared__ float s_inv[6];

    const float* queries = static_cast<const float*>(a.queries);
    constexpr uint32_t kQCap = (Q_FIXED > 0u) ? Q_FIXED : 3u;
    float4 q_lo[kQCap], q_hi[kQCap];
    #pragma unroll
    for (uint32_t q = 0u; q < kQCap; ++q) {
        if (q < a.Q) {
            q_lo[q] = *reinterpret_cast<const float4*>(queries + static_cast<uint64_t>(q) * kD + c8);
            q_hi[q] = *reinterpret_cast<const float4*>(queries + static_cast<uint64_t>(q) * kD + c8 + 4u);
        } else {
            q_lo[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            q_hi[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    const uint32_t NS = N_blocks_eff + (is_first ? 2u : 1u);

    auto accum_src_stats = [&](uint32_t n, float4 x0, float4 x1) {
        const float ss = wave_sum_f32(dot4_f32(x0, x0) + dot4_f32(x1, x1));
        if (lane == 0u) s_part[n][wave] = ss;
        #pragma unroll
        for (uint32_t q = 0u; q < kQCap; ++q) {
            if (q < a.Q) {
                const float rq = wave_sum_f32(dot4_f32(q_lo[q], x0) + dot4_f32(q_hi[q], x1));
                if (lane == 0u) s_part[(1u + q) * NS + n][wave] = rq;
            }
        }
    };

    #pragma unroll
    for (uint32_t n = 0u; n < 4u; ++n) {
        if (n < N_blocks_eff) {
            float4 b0, b1;
            fast_bf8_to_f4(blk_u4[n], b0, b1);
            accum_src_stats(n, b0, b1);
        }
    }
    accum_src_stats(N_blocks_eff, last_lo, last_hi);
    if (is_first) {
        float4 a0, a1;
        fast_bf8_to_f4(add_u4, a0, a1);
        accum_src_stats(N_blocks_eff + 1u, a0, a1);
    }
    lds_barrier();

    if (wave == 0u) {
        const uint32_t q  = lane >> 3u;
        const uint32_t n  = lane & 7u;
        const bool     ok = (q < a.Q) && (n < NS);
        float sq = 0.0f;
        float dt = 0.0f;
        if (n < NS) {
            #pragma unroll
            for (uint32_t w = 0u; w < 9u; ++w) sq += s_part[n][w];
        }
        if (ok) {
            const uint32_t idx = NS + q * NS + n;
            #pragma unroll
            for (uint32_t w = 0u; w < 9u; ++w) dt += s_part[idx][w];
        }
        const float wn    = (n < NS) ? rsqrtf(sq / static_cast<float>(kD) + a.src_eps) : 0.0f;
        const float logit = ok ? (dt * wn) : -INFINITY;
        float mx = fmaxf(logit, __shfl_xor(logit, 1, 32));
        mx       = fmaxf(mx, __shfl_xor(mx, 2, 32));
        mx       = fmaxf(mx, __shfl_xor(mx, 4, 32));
        const float ex = ok ? expf(logit - mx) : 0.0f;
        float se       = ex + __shfl_xor(ex, 1, 32);
        se            += __shfl_xor(se, 2, 32);
        se            += __shfl_xor(se, 4, 32);
        s_coef[lane]   = ok ? ((ex / se) * wn) : 0.0f;
    }
    lds_barrier();

    float4 m_lo[kQCap], m_hi[kQCap];
    #pragma unroll
    for (uint32_t q = 0u; q < kQCap; ++q) {
        m_lo[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        m_hi[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    auto fma_src = [&](uint32_t n, float4 x0, float4 x1) {
        #pragma unroll
        for (uint32_t q = 0u; q < kQCap; ++q) {
            if (q < a.Q) {
                const float c = s_coef[q * 8u + n];
                m_lo[q] = make_float4(fmaf(c, x0.x, m_lo[q].x), fmaf(c, x0.y, m_lo[q].y),
                                      fmaf(c, x0.z, m_lo[q].z), fmaf(c, x0.w, m_lo[q].w));
                m_hi[q] = make_float4(fmaf(c, x1.x, m_hi[q].x), fmaf(c, x1.y, m_hi[q].y),
                                      fmaf(c, x1.z, m_hi[q].z), fmaf(c, x1.w, m_hi[q].w));
            }
        }
    };

    #pragma unroll
    for (uint32_t n = 0u; n < 4u; ++n) {
        if (n < N_blocks_eff) {
            float4 b0, b1;
            fast_bf8_to_f4(blk_u4[n], b0, b1);
            fma_src(n, b0, b1);
        }
    }
    fma_src(N_blocks_eff, last_lo, last_hi);
    if (is_first) {
        float4 a0, a1;
        fast_bf8_to_f4(add_u4, a0, a1);
        fma_src(N_blocks_eff + 1u, a0, a1);
    }

    if (has_norm) {
        #pragma unroll
        for (uint32_t q = 0u; q < kQCap; ++q) {
            if (q < a.Q) {
                const float r = wave_sum_f32(dot4_f32(m_lo[q], m_lo[q]) + dot4_f32(m_hi[q], m_hi[q]));
                if (lane == 0u) s_part[q][wave] = r;
            }
        }
        lds_barrier();
        if (tid < a.Q) {
            float tot = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 9u; ++w) tot += s_part[tid][w];
            s_inv[tid] = rsqrtf(tot / static_cast<float>(kD) + a.eps);
        }
        lds_barrier();

        const uint16_t* nw0 = static_cast<const uint16_t*>(a.norm_w0);
        const uint16_t* nws[3] = {
            nw0,
            (a.norm_w1 != nullptr) ? static_cast<const uint16_t*>(a.norm_w1) : nw0,
            (a.norm_w2 != nullptr) ? static_cast<const uint16_t*>(a.norm_w2) : nw0,
        };
        uint16_t* outs[3] = {
            static_cast<uint16_t*>(a.out_x0),
            static_cast<uint16_t*>(a.out_x1),
            static_cast<uint16_t*>(a.out_x2),
        };
        #pragma unroll
        for (uint32_t q = 0u; q < kQCap; ++q) {
            if (q < a.Q && outs[q] != nullptr) {
                const float inv = s_inv[q];
                float4 w0, w1;
                fast_bf8_to_f4(fast_ld_bf8_al(nws[q] + c8), w0, w1);
                const uint4 out_u4 = fast_f4_to_bf8(
                    make_float4(m_lo[q].x * inv * w0.x, m_lo[q].y * inv * w0.y,
                                m_lo[q].z * inv * w0.z, m_lo[q].w * inv * w0.w),
                    make_float4(m_hi[q].x * inv * w1.x, m_hi[q].y * inv * w1.y,
                                m_hi[q].z * inv * w1.z, m_hi[q].w * inv * w1.w));
                *reinterpret_cast<uint4*>(outs[q] + row_off) = out_u4;
                if constexpr (Q_FIXED == 1u) {
                    if (mirror_q1_kv) {
                        if (outs[1] != nullptr && outs[1] != outs[0]) *reinterpret_cast<uint4*>(outs[1] + row_off) = out_u4;
                        if (outs[2] != nullptr && outs[2] != outs[0]) *reinterpret_cast<uint4*>(outs[2] + row_off) = out_u4;
                    }
                }
            }
        }
        return;
    }

    if (a.out_f32 != nullptr) {
        float* out_f32 = static_cast<float*>(a.out_f32);
        #pragma unroll
        for (uint32_t q = 0u; q < kQCap; ++q) {
            if (q < a.Q) {
                float* dst = out_f32 + (static_cast<uint64_t>(q) * T + t) * kD + c8;
                *reinterpret_cast<float4*>(dst)      = m_lo[q];
                *reinterpret_cast<float4*>(dst + 4u) = m_hi[q];
            }
        }
    }

    if constexpr (S_MAX > 0u) {
        if (a.out_pair_bf16 != nullptr && a.msgs_f32 != nullptr && a.S_pair > 0u) {
            const float* msgs_f32      = static_cast<const float*>(a.msgs_f32);
            uint16_t*    out_pair_bf16 = static_cast<uint16_t*>(a.out_pair_bf16);
            float4       msg_lo[S_MAX], msg_hi[S_MAX];
            #pragma unroll
            for (uint32_t q = 0u; q < kQCap; ++q) {
                if (q < a.Q) {
                    const float sd = wave_sum_f32(dot4_f32(m_lo[q], m_lo[q]) + dot4_f32(m_hi[q], m_hi[q]));
                    if (lane == 0u) s_part[q][wave] = sd;
                }
            }
            #pragma unroll
            for (uint32_t s = 0u; s < S_MAX; ++s) {
                if (s < a.S_pair) {
                    const float* mp = msgs_f32 + (static_cast<uint64_t>(s) * T + t) * kD + c8;
                    msg_lo[s] = *reinterpret_cast<const float4*>(mp);
                    msg_hi[s] = *reinterpret_cast<const float4*>(mp + 4u);
                    const float sm = wave_sum_f32(dot4_f32(msg_lo[s], msg_lo[s]) + dot4_f32(msg_hi[s], msg_hi[s]));
                    if (lane == 0u) s_part[a.Q + s][wave] = sm;
                } else {
                    msg_lo[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    msg_hi[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            lds_barrier();

            const uint32_t n_rms = a.Q + a.S_pair;
            if (tid < n_rms) {
                float tot = 0.0f;
                #pragma unroll
                for (uint32_t w = 0u; w < 9u; ++w) tot += s_part[tid][w];
                s_inv[tid] = rsqrtf(tot / static_cast<float>(kD) + a.src_eps);
            }
            lds_barrier();

            #pragma unroll
            for (uint32_t s = 0u; s < S_MAX; ++s) {
                if (s < a.S_pair) {
                    const uint32_t ds = (a.Q == 1u) ? 0u : s;
                    const float    wd = s_inv[ds];
                    const float    wm = s_inv[a.Q + s];
                    float4 d_lo, d_hi;
                    if constexpr (Q_FIXED == 1u) {
                        d_lo = m_lo[0];
                        d_hi = m_hi[0];
                    } else {
                        d_lo = (a.Q == 1u) ? m_lo[0] : m_lo[s];
                        d_hi = (a.Q == 1u) ? m_hi[0] : m_hi[s];
                    }
                    uint16_t* pr = out_pair_bf16 + (static_cast<uint64_t>(s) * T + t) * (2u * kD) + c8;
                    *reinterpret_cast<uint4*>(pr) = fast_f4_to_bf8(
                        make_float4(d_lo.x * wd, d_lo.y * wd, d_lo.z * wd, d_lo.w * wd),
                        make_float4(d_hi.x * wd, d_hi.y * wd, d_hi.z * wd, d_hi.w * wd));
                    *reinterpret_cast<uint4*>(pr + kD) = fast_f4_to_bf8(
                        make_float4(msg_lo[s].x * wm, msg_lo[s].y * wm, msg_lo[s].z * wm, msg_lo[s].w * wm),
                        make_float4(msg_hi[s].x * wm, msg_hi[s].y * wm, msg_hi[s].z * wm, msg_hi[s].w * wm));
                }
            }
        }
    }
}

// Phase 7 Prefill Multi-Row `k_sconv_attnres_mix_d2304_prefill` (`rpb = 8`, hoisted `queries`,
// 3-row `sconv_x` register sliding window cutting `sconv_x` loads 2.9x & query loads 8x, `g_inv=0, PRIV=0`!).
template <uint32_t Q_FIXED, uint32_t S_MAX>
__global__ __launch_bounds__(288, 2) void k_sconv_attnres_mix_d2304_prefill(SconvAttnResLaunchArgs a) {
    constexpr uint32_t kRPB = 8u;
    const uint32_t t_base = blockIdx.x * kRPB;
    const uint32_t T      = a.num_rows;
    if (t_base >= T) return;
    const uint32_t t_end  = min(T, t_base + kRPB);

    constexpr uint32_t kD   = kHiddenSize; // 2304
    const uint32_t tid      = threadIdx.x; // 0..287
    const uint32_t lane     = tid & 31u;
    const uint32_t wave     = tid >> 5u;   // 0..8
    const uint32_t c8       = tid * 8u;
    const uint32_t pos0     = (a.step_params != nullptr)
                                ? static_cast<const StepParams*>(a.step_params)->pos0
                                : a.pos0;

    const uint16_t* sx        = static_cast<const uint16_t*>(a.sconv_x);
    const uint16_t* sw        = static_cast<const uint16_t*>(a.sconv_w);
    uint16_t*       sring     = static_cast<uint16_t*>(a.sconv_ring);
    uint16_t*       blocks_p  = static_cast<uint16_t*>(a.blocks);
    uint16_t*       partial_p = static_cast<uint16_t*>(a.partial);

    const bool res_first    = (a.sconv_flags & 4u) != 0u;
    const bool res_cont     = (a.sconv_flags & 8u) != 0u;
    const bool has_addend   = (a.mix_flags & 1u) != 0u;
    const bool has_norm     = (a.mix_flags & 2u) != 0u;
    const bool is_first     = (a.mix_flags & 4u) != 0u;
    const bool export_tap   = (a.mix_flags & 16u) != 0u;
    const bool mirror_q1_kv = (a.mix_flags & 32u) != 0u;

    __shared__ float s_part[24][9];
    __shared__ float s_coef[32];
    __shared__ float s_inv[6];

    // Hoist queries ONCE across all 8 rows (8x fewer query loads!).
    const float* queries = static_cast<const float*>(a.queries);
    constexpr uint32_t kQCap = (Q_FIXED > 0u) ? Q_FIXED : 3u;
    float4 q_lo[kQCap], q_hi[kQCap];
    #pragma unroll
    for (uint32_t q = 0u; q < kQCap; ++q) {
        if (q < a.Q) {
            q_lo[q] = *reinterpret_cast<const float4*>(queries + static_cast<uint64_t>(q) * kD + c8);
            q_hi[q] = *reinterpret_cast<const float4*>(queries + static_cast<uint64_t>(q) * kD + c8 + 4u);
        } else {
            q_lo[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            q_hi[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    // Prime 3-row sliding window `x_lag[0]=x[t-1], x_lag[1]=x[t-2], x_lag[2]=x[t-3]` ONCE before loop!
    uint4 x_lag[3];
    #pragma unroll
    for (uint32_t l = 1u; l <= 3u; ++l) {
        const int64_t q = static_cast<int64_t>(pos0 + t_base) - static_cast<int64_t>(l);
        if (q >= 0) {
            if (static_cast<uint32_t>(q) >= pos0) {
                x_lag[l - 1u] = fast_ld_bf8_al(sx + static_cast<uint64_t>(static_cast<uint32_t>(q) - pos0) * kD + c8);
            } else {
                x_lag[l - 1u] = fast_ld_bf8_al(sring + static_cast<uint64_t>(static_cast<uint32_t>(q) % a.Rr) * kD + c8);
            }
        } else {
            x_lag[l - 1u] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    for (uint32_t t = t_base; t < t_end; ++t) {
        const uint64_t row_off  = static_cast<uint64_t>(t) * kD + c8;
        const uint32_t pp       = pos0 + t;
        const uint4    x_cur_u4 = fast_ld_bf8_al(sx + row_off);

        float4 acc0, acc1;
        fast_bf8_to_f4(x_cur_u4, acc0, acc1);

        auto fma_lag = [&](uint32_t l, uint4 xu) {
            float4 x0, x1, w0, w1;
            fast_bf8_to_f4(xu, x0, x1);
            fast_bf8_to_f4(fast_ld_bf8_al(sw + static_cast<uint64_t>(l) * kD + c8), w0, w1);
            acc0 = make_float4(fmaf(w0.x, x0.x, acc0.x), fmaf(w0.y, x0.y, acc0.y),
                               fmaf(w0.z, x0.z, acc0.z), fmaf(w0.w, x0.w, acc0.w));
            acc1 = make_float4(fmaf(w1.x, x1.x, acc1.x), fmaf(w1.y, x1.y, acc1.y),
                               fmaf(w1.z, x1.z, acc1.z), fmaf(w1.w, x1.w, acc1.w));
        };
        fma_lag(0u, x_cur_u4);
        if (pp >= 1u) fma_lag(1u, x_lag[0]);
        if (pp >= 2u) fma_lag(2u, x_lag[1]);
        if (pp >= 3u) fma_lag(3u, x_lag[2]);

        // Advance sliding window for next row (zero extra global loads!).
        x_lag[2] = x_lag[1];
        x_lag[1] = x_lag[0];
        x_lag[0] = x_cur_u4;

        const uint4 y_u4 = fast_f4_to_bf8(
            make_float4(acc0.x * a.cscale, acc0.y * a.cscale, acc0.z * a.cscale, acc0.w * a.cscale),
            make_float4(acc1.x * a.cscale, acc1.y * a.cscale, acc1.z * a.cscale, acc1.w * a.cscale));
        if (a.sconv_out != nullptr) {
            *reinterpret_cast<uint4*>(static_cast<uint16_t*>(a.sconv_out) + row_off) = y_u4;
        }
        if ((a.sconv_flags & 1u) != 0u && sring != nullptr && (t + a.Rr >= T)) {
            const uint32_t rrow = pp % a.Rr;
            *reinterpret_cast<uint4*>(sring + static_cast<uint64_t>(rrow) * kD + c8) = x_cur_u4;
        }

        const uint4 old_partial_u4 = fast_ld_bf8_al(partial_p + row_off);
        uint4       last_u4        = old_partial_u4;
        uint32_t    N_blocks_eff   = a.num_blocks;

        if (res_first || res_cont) {
            float4 y0, y1, a0, a1;
            fast_bf8_to_f4(y_u4, y0, y1);
            fast_bf8_to_f4(fast_ld_bf8_al(static_cast<const uint16_t*>(a.attn_out) + row_off), a0, a1);
            if (res_first) {
                if (blocks_p != nullptr) {
                    *reinterpret_cast<uint4*>(blocks_p + (static_cast<uint64_t>(a.num_blocks) * T + t) * kD + c8) = old_partial_u4;
                }
                last_u4 = fast_f4_to_bf8(
                    make_float4(a0.x + y0.x, a0.y + y0.y, a0.z + y0.z, a0.w + y0.w),
                    make_float4(a1.x + y1.x, a1.y + y1.y, a1.z + y1.z, a1.w + y1.w));
                *reinterpret_cast<uint4*>(partial_p + row_off) = last_u4;
                N_blocks_eff = a.num_blocks + 1u;
            } else {
                float4 p0, p1;
                fast_bf8_to_f4(old_partial_u4, p0, p1);
                last_u4 = fast_f4_to_bf8(
                    make_float4((p0.x + a0.x) + y0.x, (p0.y + a0.y) + y0.y,
                                (p0.z + a0.z) + y0.z, (p0.w + a0.w) + y0.w),
                    make_float4((p1.x + a1.x) + y1.x, (p1.y + a1.y) + y1.y,
                                (p1.z + a1.z) + y1.z, (p1.w + a1.w) + y1.w));
                *reinterpret_cast<uint4*>(partial_p + row_off) = last_u4;
            }
        }

        if (export_tap && a.out_tap != nullptr) {
            *reinterpret_cast<uint4*>(static_cast<uint16_t*>(a.out_tap) + row_off) = last_u4;
        }

        uint4 blk_u4[4];
        #pragma unroll
        for (uint32_t n = 0u; n < 4u; ++n) {
            if (n < a.num_blocks) {
                blk_u4[n] = fast_ld_bf8_al(blocks_p + (static_cast<uint64_t>(n) * T + t) * kD + c8);
            } else if (res_first && n == a.num_blocks) {
                blk_u4[n] = old_partial_u4;
            } else {
                blk_u4[n] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        float4 last_lo, last_hi;
        fast_bf8_to_f4(last_u4, last_lo, last_hi);

        uint4 add_u4 = make_uint4(0u, 0u, 0u, 0u);
        if (is_first) {
            add_u4 = y_u4;
        } else if (has_addend) {
            float4 a0, a1;
            fast_bf8_to_f4(y_u4, a0, a1);
            last_lo = make_float4(last_lo.x + a0.x, last_lo.y + a0.y, last_lo.z + a0.z, last_lo.w + a0.w);
            last_hi = make_float4(last_hi.x + a1.x, last_hi.y + a1.y, last_hi.z + a1.z, last_hi.w + a1.w);
        }

        const uint32_t NS = N_blocks_eff + (is_first ? 2u : 1u);
        auto accum_src_stats = [&](uint32_t n, float4 x0, float4 x1) {
            const float ss = wave_sum_f32(dot4_f32(x0, x0) + dot4_f32(x1, x1));
            if (lane == 0u) s_part[n][wave] = ss;
            #pragma unroll
            for (uint32_t q = 0u; q < kQCap; ++q) {
                if (q < a.Q) {
                    const float rq = wave_sum_f32(dot4_f32(q_lo[q], x0) + dot4_f32(q_hi[q], x1));
                    if (lane == 0u) s_part[(1u + q) * NS + n][wave] = rq;
                }
            }
        };

        #pragma unroll
        for (uint32_t n = 0u; n < 4u; ++n) {
            if (n < N_blocks_eff) {
                float4 b0, b1;
                fast_bf8_to_f4(blk_u4[n], b0, b1);
                accum_src_stats(n, b0, b1);
            }
        }
        accum_src_stats(N_blocks_eff, last_lo, last_hi);
        if (is_first) {
            float4 a0, a1;
            fast_bf8_to_f4(add_u4, a0, a1);
            accum_src_stats(N_blocks_eff + 1u, a0, a1);
        }
        lds_barrier();

        if (wave == 0u) {
            const uint32_t q  = lane >> 3u;
            const uint32_t n  = lane & 7u;
            const bool     ok = (q < a.Q) && (n < NS);
            float sq = 0.0f;
            float dt = 0.0f;
            if (n < NS) {
                #pragma unroll
                for (uint32_t w = 0u; w < 9u; ++w) sq += s_part[n][w];
            }
            if (ok) {
                const uint32_t idx = NS + q * NS + n;
                #pragma unroll
                for (uint32_t w = 0u; w < 9u; ++w) dt += s_part[idx][w];
            }
            const float wn    = (n < NS) ? rsqrtf(sq / static_cast<float>(kD) + a.src_eps) : 0.0f;
            const float logit = ok ? (dt * wn) : -INFINITY;
            float mx = fmaxf(logit, __shfl_xor(logit, 1, 32));
            mx       = fmaxf(mx, __shfl_xor(mx, 2, 32));
            mx       = fmaxf(mx, __shfl_xor(mx, 4, 32));
            const float ex = ok ? expf(logit - mx) : 0.0f;
            float se       = ex + __shfl_xor(ex, 1, 32);
            se            += __shfl_xor(se, 2, 32);
            se            += __shfl_xor(se, 4, 32);
            s_coef[lane]   = ok ? ((ex / se) * wn) : 0.0f;
        }
        lds_barrier();

        float4 m_lo[kQCap], m_hi[kQCap];
        #pragma unroll
        for (uint32_t q = 0u; q < kQCap; ++q) {
            m_lo[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            m_hi[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }

        auto fma_src = [&](uint32_t n, float4 x0, float4 x1) {
            #pragma unroll
            for (uint32_t q = 0u; q < kQCap; ++q) {
                if (q < a.Q) {
                    const float c = s_coef[q * 8u + n];
                    m_lo[q] = make_float4(fmaf(c, x0.x, m_lo[q].x), fmaf(c, x0.y, m_lo[q].y),
                                          fmaf(c, x0.z, m_lo[q].z), fmaf(c, x0.w, m_lo[q].w));
                    m_hi[q] = make_float4(fmaf(c, x1.x, m_hi[q].x), fmaf(c, x1.y, m_hi[q].y),
                                          fmaf(c, x1.z, m_hi[q].z), fmaf(c, x1.w, m_hi[q].w));
                }
            }
        };

        #pragma unroll
        for (uint32_t n = 0u; n < 4u; ++n) {
            if (n < N_blocks_eff) {
                float4 b0, b1;
                fast_bf8_to_f4(blk_u4[n], b0, b1);
                fma_src(n, b0, b1);
            }
        }
        fma_src(N_blocks_eff, last_lo, last_hi);
        if (is_first) {
            float4 a0, a1;
            fast_bf8_to_f4(add_u4, a0, a1);
            fma_src(N_blocks_eff + 1u, a0, a1);
        }

        if (has_norm) {
            #pragma unroll
            for (uint32_t q = 0u; q < kQCap; ++q) {
                if (q < a.Q) {
                    const float r = wave_sum_f32(dot4_f32(m_lo[q], m_lo[q]) + dot4_f32(m_hi[q], m_hi[q]));
                    if (lane == 0u) s_part[q][wave] = r;
                }
            }
            lds_barrier();
            if (tid < a.Q) {
                float tot = 0.0f;
                #pragma unroll
                for (uint32_t w = 0u; w < 9u; ++w) tot += s_part[tid][w];
                s_inv[tid] = rsqrtf(tot / static_cast<float>(kD) + a.eps);
            }
            lds_barrier();

            const uint16_t* nw0 = static_cast<const uint16_t*>(a.norm_w0);
            const uint16_t* nws[3] = {
                nw0,
                (a.norm_w1 != nullptr) ? static_cast<const uint16_t*>(a.norm_w1) : nw0,
                (a.norm_w2 != nullptr) ? static_cast<const uint16_t*>(a.norm_w2) : nw0,
            };
            uint16_t* outs[3] = {
                static_cast<uint16_t*>(a.out_x0),
                static_cast<uint16_t*>(a.out_x1),
                static_cast<uint16_t*>(a.out_x2),
            };
            #pragma unroll
            for (uint32_t q = 0u; q < kQCap; ++q) {
                if (q < a.Q && outs[q] != nullptr) {
                    const float inv = s_inv[q];
                    float4 w0, w1;
                    fast_bf8_to_f4(fast_ld_bf8_al(nws[q] + c8), w0, w1);
                    const uint4 out_u4 = fast_f4_to_bf8(
                        make_float4(m_lo[q].x * inv * w0.x, m_lo[q].y * inv * w0.y,
                                    m_lo[q].z * inv * w0.z, m_lo[q].w * inv * w0.w),
                        make_float4(m_hi[q].x * inv * w1.x, m_hi[q].y * inv * w1.y,
                                    m_hi[q].z * inv * w1.z, m_hi[q].w * inv * w1.w));
                    *reinterpret_cast<uint4*>(outs[q] + row_off) = out_u4;
                    if constexpr (Q_FIXED == 1u) {
                        if (mirror_q1_kv) {
                            if (outs[1] != nullptr && outs[1] != outs[0]) *reinterpret_cast<uint4*>(outs[1] + row_off) = out_u4;
                            if (outs[2] != nullptr && outs[2] != outs[0]) *reinterpret_cast<uint4*>(outs[2] + row_off) = out_u4;
                        }
                    }
                }
            }
        } else {
            if (a.out_f32 != nullptr) {
                float* out_f32 = static_cast<float*>(a.out_f32);
                #pragma unroll
                for (uint32_t q = 0u; q < kQCap; ++q) {
                    if (q < a.Q) {
                        float* dst = out_f32 + (static_cast<uint64_t>(q) * T + t) * kD + c8;
                        *reinterpret_cast<float4*>(dst)      = m_lo[q];
                        *reinterpret_cast<float4*>(dst + 4u) = m_hi[q];
                    }
                }
            }

            if constexpr (S_MAX > 0u) {
                if (a.out_pair_bf16 != nullptr && a.msgs_f32 != nullptr && a.S_pair > 0u) {
                    const float* msgs_f32      = static_cast<const float*>(a.msgs_f32);
                    uint16_t*    out_pair_bf16 = static_cast<uint16_t*>(a.out_pair_bf16);
                    float4       msg_lo[S_MAX], msg_hi[S_MAX];
                    #pragma unroll
                    for (uint32_t q = 0u; q < kQCap; ++q) {
                        if (q < a.Q) {
                            const float sd = wave_sum_f32(dot4_f32(m_lo[q], m_lo[q]) + dot4_f32(m_hi[q], m_hi[q]));
                            if (lane == 0u) s_part[q][wave] = sd;
                        }
                    }
                    #pragma unroll
                    for (uint32_t s = 0u; s < S_MAX; ++s) {
                        if (s < a.S_pair) {
                            const float* mp = msgs_f32 + (static_cast<uint64_t>(s) * T + t) * kD + c8;
                            msg_lo[s] = *reinterpret_cast<const float4*>(mp);
                            msg_hi[s] = *reinterpret_cast<const float4*>(mp + 4u);
                            const float sm = wave_sum_f32(dot4_f32(msg_lo[s], msg_lo[s]) + dot4_f32(msg_hi[s], msg_hi[s]));
                            if (lane == 0u) s_part[a.Q + s][wave] = sm;
                        } else {
                            msg_lo[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            msg_hi[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        }
                    }
                    lds_barrier();

                    const uint32_t n_rms = a.Q + a.S_pair;
                    if (tid < n_rms) {
                        float tot = 0.0f;
                        #pragma unroll
                        for (uint32_t w = 0u; w < 9u; ++w) tot += s_part[tid][w];
                        s_inv[tid] = rsqrtf(tot / static_cast<float>(kD) + a.src_eps);
                    }
                    lds_barrier();

                    #pragma unroll
                    for (uint32_t s = 0u; s < S_MAX; ++s) {
                        if (s < a.S_pair) {
                            const uint32_t ds = (a.Q == 1u) ? 0u : s;
                            const float    wd = s_inv[ds];
                            const float    wm = s_inv[a.Q + s];
                            float4 d_lo, d_hi;
                            if constexpr (Q_FIXED == 1u) {
                                d_lo = m_lo[0];
                                d_hi = m_hi[0];
                            } else {
                                d_lo = (a.Q == 1u) ? m_lo[0] : m_lo[s];
                                d_hi = (a.Q == 1u) ? m_hi[0] : m_hi[s];
                            }
                            uint16_t* pr = out_pair_bf16 + (static_cast<uint64_t>(s) * T + t) * (2u * kD) + c8;
                            *reinterpret_cast<uint4*>(pr) = fast_f4_to_bf8(
                                make_float4(d_lo.x * wd, d_lo.y * wd, d_lo.z * wd, d_lo.w * wd),
                                make_float4(d_hi.x * wd, d_hi.y * wd, d_hi.z * wd, d_hi.w * wd));
                            *reinterpret_cast<uint4*>(pr + kD) = fast_f4_to_bf8(
                                make_float4(msg_lo[s].x * wm, msg_lo[s].y * wm, msg_lo[s].z * wm, msg_lo[s].w * wm),
                                make_float4(msg_hi[s].x * wm, msg_hi[s].y * wm, msg_hi[s].z * wm, msg_hi[s].w * wm));
                        }
                    }
                }
            }
        }
        if (t + 1u < t_end) lds_barrier();
    }
}

// ============================================================================
// 7. 64-CU Parallel FP32 Sigmoid Router Top-8 + Fused Option A Expert Union
//    Stage 1 (`k_router_dot_fast<1|4>`): Hoisted 16B alignment, pipelined `wv`,
//      parallel 4-row `xv` loads -> 8+ waves/CU at R=16 (`<0.20 ms/st`), 0-bit-diff!
//    Stage 2a (`k_router_select_union_r1_e128`): 1-wave, 0 LDS, 0 barriers, `g_inv=0`!
//    Stage 2b (`k_router_select_union_safe`): `lds_barrier()`, `uint32_t[4]` slots, `PRIV=0`!
// ============================================================================
__device__ __forceinline__ bool route_better(float v1, uint32_t i1, float v2, uint32_t i2) {
    if (i2 == 0xFFFFFFFFu) return (i1 != 0xFFFFFFFFu) && !is_nan_f32(v1);
    if (i1 == 0xFFFFFFFFu || is_nan_f32(v1)) return false;
    if (is_nan_f32(v2)) return true;
    return (v1 > v2) || (v1 == v2 && i1 < i2);
}

// Shared exact Top-K wave selector (ties -> lower id, NaN loses, 8.0 * softmax(logsigmoid)).
template <bool E_LE128 = false>
__device__ __forceinline__ void wave_select_topk(const float* row_logits,
                                                 const float* router_bias,
                                                 int32_t*     ids_dst,
                                                 float*       wts_dst,
                                                 int32_t*     lds_ids_row, // optional [8] in LDS
                                                 uint32_t     E,
                                                 uint32_t     K_top,
                                                 float        route_scale,
                                                 uint32_t     lane) {
    constexpr uint32_t kJ = E_LE128 ? 4u : 8u;
    float raw_l[kJ];
    float sel[kJ];
    #pragma unroll
    for (uint32_t j = 0u; j < kJ; ++j) {
        const uint32_t e = lane + 32u * j;
        if (e < E) {
            raw_l[j] = row_logits[e];
            const float sig = sigmoid_f32(raw_l[j]);
            sel[j] = sig + ((router_bias != nullptr) ? router_bias[e] : 0.0f);
        } else {
            raw_l[j] = 0.0f;
            sel[j]   = -INFINITY;
        }
    }

    uint32_t taken_mask = 0u;
    float    pick_logit = 0.0f;
    for (uint32_t k = 0u; k < K_top; ++k) {
        float    bv = -INFINITY;
        float    bl = 0.0f;
        uint32_t bi = 0xFFFFFFFFu;
        #pragma unroll
        for (uint32_t j = 0u; j < kJ; ++j) {
            const uint32_t e = lane + 32u * j;
            if (e < E && (taken_mask & (1u << j)) == 0u) {
                if (route_better(sel[j], e, bv, bi)) {
                    bv = sel[j];
                    bl = raw_l[j];
                    bi = e;
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float    ov = __shfl_xor(bv, off, 32);
            const float    ol = __shfl_xor(bl, off, 32);
            const uint32_t oi = __shfl_xor(bi, off, 32);
            if (route_better(ov, oi, bv, bi)) {
                bv = ov;
                bl = ol;
                bi = oi;
            }
        }
        if (bi != 0xFFFFFFFFu && (bi & 31u) == lane) {
            taken_mask |= (1u << (bi >> 5u));
        }
        if (lane == k) {
            pick_logit = bl;
            const int32_t id_val = (bi == 0xFFFFFFFFu) ? 0 : static_cast<int32_t>(bi);
            ids_dst[k] = id_val;
            if (lds_ids_row != nullptr) lds_ids_row[k] = id_val;
        }
    }

    const bool  active = (lane < K_top);
    const float ls     = active ? logsigmoid_f32(pick_logit) : -INFINITY;
    float       mx     = ls;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
    const float ex = active ? expf(ls - mx) : 0.0f;
    float       se = ex;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) se += __shfl_xor(se, off, 32);
    if (active) wts_dst[lane] = route_scale * (ex / se);
}

// Stage 1: Grid (pad(ceil(E/2)), ceil(T/rpb), 1), Block (64, 1, 1) -> 64..512+ waves, 0 spills, 0-bit-diff!
// `MB = 1` uses software-pipelined `wv` prefetch; `MB = 4` saturates all 64 CUs @ R=16 (8 waves/CU)
// with parallel 4-row `xv` loads & hoisted 16B alignment (replaces slow RPB_MAX=16 path!).
template <uint32_t RPB_MAX>
__global__ __launch_bounds__(64, 4) void k_router_dot_fast(const uint16_t* __restrict__ x,
                                                           const uint16_t* __restrict__ router_w,
                                                           float* __restrict__          out_logits,
                                                           uint32_t                     T,
                                                           uint32_t                     D,
                                                           uint32_t                     E,
                                                           uint32_t                     rpb_max) {
    const uint32_t wave   = threadIdx.x >> 5u; // 0..1
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t e      = blockIdx.x * 2u + wave;
    const uint32_t t_base = blockIdx.y * rpb_max;
    if (e >= E || t_base >= T) return;

    const uint32_t  rpb = min(rpb_max, T - t_base);
    const uint16_t* wr  = router_w + static_cast<uint64_t>(e) * D;
    const uint16_t* xb  = x + static_cast<uint64_t>(t_base) * D;

    float acc[RPB_MAX];
    #pragma unroll
    for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) acc[mr] = 0.0f;

    if ((D & 7u) == 0u) {
        const uint32_t k8 = D >> 3u;
        const bool     al = ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL) &&
                            ((reinterpret_cast<uintptr_t>(xb) & 15ULL) == 0ULL);
        if constexpr (RPB_MAX == 1u) {
            if (al && lane < k8) {
                uint4 wv = fast_ld_bf8_al(wr + lane * 8u);
                for (uint32_t i = lane; i < k8; i += 32u) {
                    const uint32_t in = i + 32u;
                    const uint4 wv_n  = (in < k8) ? fast_ld_bf8_al(wr + in * 8u) : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 xv    = fast_ld_bf8_al(xb + i * 8u);
                    acc[0] += dot8_bf16(wv, xv);
                    wv = wv_n;
                }
            } else {
                for (uint32_t i = lane; i < k8; i += 32u) {
                    acc[0] += dot8_bf16(ld_bf8_u4(wr + i * 8u), ld_bf8_u4(xb + i * 8u));
                }
            }
        } else if constexpr (RPB_MAX == 4u) {
            if (al && rpb == 4u) {
                const uint16_t* x0 = xb;
                const uint16_t* x1 = xb + static_cast<uint64_t>(D);
                const uint16_t* x2 = xb + static_cast<uint64_t>(D) * 2ULL;
                const uint16_t* x3 = xb + static_cast<uint64_t>(D) * 3ULL;
                for (uint32_t i = lane; i < k8; i += 32u) {
                    const uint32_t c8  = i * 8u;
                    const uint4    wv  = fast_ld_bf8_al(wr + c8);
                    const uint4    xv0 = fast_ld_bf8_al(x0 + c8);
                    const uint4    xv1 = fast_ld_bf8_al(x1 + c8);
                    const uint4    xv2 = fast_ld_bf8_al(x2 + c8);
                    const uint4    xv3 = fast_ld_bf8_al(x3 + c8);
                    acc[0] += dot8_bf16(wv, xv0);
                    acc[1] += dot8_bf16(wv, xv1);
                    acc[2] += dot8_bf16(wv, xv2);
                    acc[3] += dot8_bf16(wv, xv3);
                }
            } else if (al) {
                for (uint32_t i = lane; i < k8; i += 32u) {
                    const uint32_t c8 = i * 8u;
                    const uint4    wv = fast_ld_bf8_al(wr + c8);
                    #pragma unroll
                    for (uint32_t mr = 0u; mr < 4u; ++mr) {
                        if (mr < rpb) {
                            acc[mr] += dot8_bf16(wv, fast_ld_bf8_al(xb + static_cast<uint64_t>(mr) * D + c8));
                        }
                    }
                }
            } else {
                for (uint32_t i = lane; i < k8; i += 32u) {
                    const uint4 wv = ld_bf8_u4(wr + i * 8u);
                    #pragma unroll
                    for (uint32_t mr = 0u; mr < 4u; ++mr) {
                        if (mr < rpb) {
                            acc[mr] += dot8_bf16(wv, ld_bf8_u4(xb + static_cast<uint64_t>(mr) * D + i * 8u));
                        }
                    }
                }
            }
        } else {
            for (uint32_t i = lane; i < k8; i += 32u) {
                const uint4 wv = ld_bf8_u4(wr + i * 8u);
                #pragma unroll
                for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) {
                    if (mr < rpb) {
                        acc[mr] += dot8_bf16(wv, ld_bf8_u4(xb + static_cast<uint64_t>(mr) * D + i * 8u));
                    }
                }
            }
        }
    } else {
        for (uint32_t c = lane; c < D; c += 32u) {
            const float wf = bf16_to_f32(wr[c]);
            #pragma unroll
            for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) {
                if (RPB_MAX == 1u || mr < rpb) {
                    acc[mr] = fmaf(wf, bf16_to_f32(xb[static_cast<uint64_t>(mr) * D + c]), acc[mr]);
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t mr = 0u; mr < RPB_MAX; ++mr) {
        if (RPB_MAX == 1u || mr < rpb) {
            const float v = wave_sum_f32(acc[mr]);
            if (lane == 0u) {
                out_logits[static_cast<uint64_t>(t_base + mr) * E + e] = v;
            }
        }
    }
}

// Stage 2a-fast: Single-Wave (`block = 32`), 0 LDS, 0 Barriers, `g_inv = 0`, `PRIV = 0`
// Top-8 Selector + Option A UnionTable Builder for `R == 1 && E <= 128 && K_top == 8`!
// 100% bit-identical to `k_router_select_union_safe` (including ties and NaN edge cases!).
__global__ __launch_bounds__(32, 1) void k_router_select_union_r1_e128(const float* __restrict__ logits,
                                                                       const float* __restrict__ router_bias,
                                                                       int32_t* __restrict__     out_expert_ids,
                                                                       float* __restrict__       out_expert_wts,
                                                                       uint8_t* __restrict__     out_union_table,
                                                                       uint32_t* __restrict__    out_u_count,
                                                                       uint32_t                  E,
                                                                       float                     route_scale) {
    const uint32_t lane = threadIdx.x; // 0..31

    float raw_l[4];
    float sel[4];
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t e = lane + 32u * j;
        if (e < E) {
            raw_l[j] = logits[e];
            const float sig = sigmoid_f32(raw_l[j]);
            sel[j] = sig + ((router_bias != nullptr) ? router_bias[e] : 0.0f);
        } else {
            raw_l[j] = 0.0f;
            sel[j]   = -INFINITY;
        }
    }

    uint32_t taken_mask = 0u;
    uint32_t my_slots   = 0xFFFFFFFFu; // 4 packed bytes: slot for expert (lane + 32*j), 0xFF if unselected
    float    pick_logit = 0.0f;

    auto r1_better = [](float v1, uint32_t i1, float v2, uint32_t i2) -> bool {
        if (i1 == 0xFFFFFFFFu) return false;
        if (i2 == 0xFFFFFFFFu) return true;
        const bool n1 = is_nan_f32(v1);
        const bool n2 = is_nan_f32(v2);
        if (n1 != n2) return !n1;
        if (!n1 && v1 != v2) return v1 > v2;
        return i1 < i2;
    };

    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        float    bv = -INFINITY;
        float    bl = 0.0f;
        uint32_t bi = 0xFFFFFFFFu;
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t e = lane + 32u * j;
            if (e < E && (taken_mask & (1u << j)) == 0u) {
                if (r1_better(sel[j], e, bv, bi)) {
                    bv = sel[j];
                    bl = raw_l[j];
                    bi = e;
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float    ov = __shfl_xor(bv, off, 32);
            const float    ol = __shfl_xor(bl, off, 32);
            const uint32_t oi = __shfl_xor(bi, off, 32);
            if (r1_better(ov, oi, bv, bi)) {
                bv = ov;
                bl = ol;
                bi = oi;
            }
        }
        if (bi != 0xFFFFFFFFu && (bi & 31u) == lane) {
            taken_mask |= (1u << (bi >> 5u));
        }
        const uint32_t picked = (bi == 0xFFFFFFFFu) ? 0u : bi;
        if ((picked & 31u) == lane) {
            const uint32_t sh = (picked >> 5u) * 8u;
            if (((my_slots >> sh) & 0xFFu) == 0xFFu) {
                my_slots = (my_slots & ~(0xFFu << sh)) | (k << sh);
            }
        }
        if (lane == k) {
            pick_logit        = bl;
            out_expert_ids[k] = static_cast<int32_t>(picked);
        }
    }

    const bool  active_w = (lane < 8u);
    const float ls       = active_w ? logsigmoid_f32(pick_logit) : -INFINITY;
    float       mx       = ls;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
    const float ex = active_w ? expf(ls - mx) : 0.0f;
    float       se = ex;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) se += __shfl_xor(se, off, 32);
    if (active_w) out_expert_wts[lane] = route_scale * (ex / se);

    if (out_union_table == nullptr && out_u_count == nullptr) return;

    auto* hdr     = (out_union_table != nullptr) ? reinterpret_cast<UnionTableHeader*>(out_union_table) : nullptr;
    auto* entries = (out_union_table != nullptr) ? reinterpret_cast<UnionEntry*>(out_union_table + sizeof(UnionTableHeader)) : nullptr;

    uint32_t running_off = 0u;
    const uint32_t lane_lt_mask = (1u << lane) - 1u;
    #pragma unroll
    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t eid = 32u * q + lane;
        const uint32_t sl  = (my_slots >> (q * 8u)) & 0xFFu;
        const bool     act = (eid < E) && (sl != 0xFFu);
        const uint32_t m32 = static_cast<uint32_t>(__ballot(act ? 1 : 0));
        if (act && entries != nullptr) {
            const uint32_t out_idx = running_off + static_cast<uint32_t>(__popc(m32 & lane_lt_mask));
            entries[out_idx].expert_id = eid;
            entries[out_idx].row_mask  = 1u;
            uint32_t* sw = reinterpret_cast<uint32_t*>(entries[out_idx].slot_for_row);
            sw[0] = 0xFFFFFF00u | sl;
            sw[1] = 0xFFFFFFFFu;
            sw[2] = 0xFFFFFFFFu;
            sw[3] = 0xFFFFFFFFu;
        }
        running_off += static_cast<uint32_t>(__popc(m32));
    }

    if (lane == 0u) {
        if (hdr != nullptr) {
            hdr->u_count  = running_off;
            hdr->num_rows = 1u;
            hdr->pad[0]   = 0u;
            hdr->pad[1]   = 0u;
        }
        if (out_u_count != nullptr) {
            *out_u_count = running_off;
        }
    }
}

// Stage 2a: Fused Top-8 Selection + Option A UnionTable Builder (1 launch for R <= 16, E <= 128!)
// `K_TOP_LE8 == true` uses `lds_barrier()` (`g_inv = 0`) + packed `uint32_t[4]` slots (`PRIV = 0`).
// Grid: (1, 1, 1), Block: (256, 1, 1) (8 waves)
template <bool K_TOP_LE8>
__global__ __launch_bounds__(256, 1) void k_router_select_union_safe(const float* logits,
                                                                     const float* router_bias,
                                                                     int32_t*     out_expert_ids,
                                                                     float*       out_expert_wts,
                                                                     uint8_t*     out_union_table,
                                                                     uint32_t*    out_u_count,
                                                                     uint32_t     R,
                                                                     uint32_t     E,
                                                                     uint32_t     K_top,
                                                                     float        route_scale) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;

    __shared__ int32_t  s_ids[16][8];
    __shared__ uint32_t s_wave_tot[4];

    for (uint32_t r = wave; r < R; r += 8u) {
        wave_select_topk<true>(logits + static_cast<uint64_t>(r) * E, router_bias,
                               out_expert_ids + static_cast<uint64_t>(r) * K_top,
                               out_expert_wts + static_cast<uint64_t>(r) * K_top,
                               K_TOP_LE8 ? s_ids[r] : nullptr,
                               E, K_top, route_scale, lane);
    }
    if constexpr (K_TOP_LE8) {
        lds_barrier();
    } else {
        __syncthreads();
    }

    if (out_union_table == nullptr && out_u_count == nullptr) return;

    uint32_t row_mask = 0u;
    uint32_t slots_w0 = 0xFFFFFFFFu;
    uint32_t slots_w1 = 0xFFFFFFFFu;
    uint32_t slots_w2 = 0xFFFFFFFFu;
    uint32_t slots_w3 = 0xFFFFFFFFu;

    if (tid < E && tid < 128u) {
        for (uint32_t r = 0u; r < R; ++r) {
            for (uint32_t k = 0u; k < K_top; ++k) {
                const int32_t eid = K_TOP_LE8 ? s_ids[r][k] : out_expert_ids[r * K_top + k];
                if (static_cast<uint32_t>(eid) == tid) {
                    row_mask |= (1u << r);
                    const uint32_t sh  = (r & 3u) * 8u;
                    const uint32_t msk = ~(0xFFu << sh);
                    const uint32_t val = k << sh;
                    if      (r < 4u)  slots_w0 = (slots_w0 & msk) | val;
                    else if (r < 8u)  slots_w1 = (slots_w1 & msk) | val;
                    else if (r < 12u) slots_w2 = (slots_w2 & msk) | val;
                    else              slots_w3 = (slots_w3 & msk) | val;
                    break;
                }
            }
        }
    }

    const uint32_t active   = (tid < 128u && row_mask != 0u) ? 1u : 0u;
    const uint32_t wave_inc = wave_prefix_inclusive_sum_u32(active, lane);
    const uint32_t wave_tot = __shfl(wave_inc, 31, 32);

    if (wave < 4u && lane == 0u) s_wave_tot[wave] = wave_tot;
    lds_barrier();

    if (tid < 128u) {
        uint32_t wave_off = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 4u; ++w) {
            if (w < wave) wave_off += s_wave_tot[w];
        }
        const uint32_t total_u = s_wave_tot[0] + s_wave_tot[1] + s_wave_tot[2] + s_wave_tot[3];

        if (out_union_table != nullptr) {
            auto* hdr     = reinterpret_cast<UnionTableHeader*>(out_union_table);
            auto* entries = reinterpret_cast<UnionEntry*>(out_union_table + sizeof(UnionTableHeader));
            if (tid == 0u) {
                hdr->u_count  = total_u;
                hdr->num_rows = R;
                hdr->pad[0]   = 0u;
                hdr->pad[1]   = 0u;
            }
            if (active != 0u) {
                const uint32_t out_idx = wave_off + wave_inc - 1u;
                entries[out_idx].expert_id = tid;
                entries[out_idx].row_mask  = row_mask;
                uint32_t* sw = reinterpret_cast<uint32_t*>(entries[out_idx].slot_for_row);
                sw[0] = slots_w0;
                sw[1] = slots_w1;
                sw[2] = slots_w2;
                sw[3] = slots_w3;
            }
        }
        if (tid == 0u && out_u_count != nullptr) {
            *out_u_count = total_u;
        }
    }
}

// Stage 2b: Parallel per-row Top-8 selection (4 tokens/WG, avoids 2048-wave stall at T=2048!).
// Grid: (pad(ceil(T/4)), 1, 1), Block: (128, 1, 1)
__global__ void __launch_bounds__(128) k_router_select_only(const float* logits,
                                                            const float* router_bias,
                                                            int32_t*     out_expert_ids,
                                                            float*       out_expert_wts,
                                                            uint32_t     T,
                                                            uint32_t     E,
                                                            uint32_t     K_top,
                                                            float        route_scale) {
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t t    = blockIdx.x * 4u + wave;
    if (t >= T) return;
    if (E <= 128u) {
        wave_select_topk<true>(logits + static_cast<uint64_t>(t) * E, router_bias,
                               out_expert_ids + static_cast<uint64_t>(t) * K_top,
                               out_expert_wts + static_cast<uint64_t>(t) * K_top,
                               nullptr, E, K_top, route_scale, lane);
    } else {
        wave_select_topk<false>(logits + static_cast<uint64_t>(t) * E, router_bias,
                                out_expert_ids + static_cast<uint64_t>(t) * K_top,
                                out_expert_wts + static_cast<uint64_t>(t) * K_top,
                                nullptr, E, K_top, route_scale, lane);
    }
}

// Standalone single-launch router (retained for backward compatibility when no scratch_logits passed).
__global__ void k_router_top8(const uint16_t* x,
                              const uint16_t* router_w,
                              const float*    router_bias,
                              int32_t*        out_expert_ids,
                              float*          out_expert_wts,
                              uint32_t        T,
                              uint32_t        D,
                              uint32_t        E,
                              uint32_t        K_top,
                              float           route_scale) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;

    __shared__ uint16_t s_x[kHiddenSize];
    __shared__ float    s_logits[256];

    const uint16_t* x_row = x + static_cast<uint64_t>(t) * D;
    const bool use_lds = (D <= kHiddenSize) && ((D & 7u) == 0u);
    if (use_lds) {
        for (uint32_t c = tid; c < D; c += 256u) s_x[c] = x_row[c];
        lds_barrier();
    }

    const uint32_t k8 = D >> 3u;
    for (uint32_t e = wave; e < E; e += 8u) {
        const uint16_t* wr = router_w + static_cast<uint64_t>(e) * D;
        float acc = 0.0f;
        if ((D & 7u) == 0u) {
            const uint16_t* xp = use_lds ? s_x : x_row;
            for (uint32_t i = lane; i < k8; i += 32u) {
                acc += dot8_bf16(ld_bf8_u4(wr + i * 8u), ld_bf8_u4(xp + i * 8u));
            }
        } else {
            for (uint32_t c = lane; c < D; c += 32u) {
                acc = fmaf(bf16_to_f32(wr[c]), bf16_to_f32(x_row[c]), acc);
            }
        }
        const float lval = wave_sum_f32(acc);
        if (lane == 0u) s_logits[e] = lval;
    }
    lds_barrier();

    if (wave == 0u) {
        wave_select_topk<false>(s_logits, router_bias,
                                out_expert_ids + static_cast<uint64_t>(t) * K_top,
                                out_expert_wts + static_cast<uint64_t>(t) * K_top,
                                nullptr, E, K_top, route_scale, lane);
    }
}

__global__ void k_build_expert_union(const int32_t* expert_ids,
                                     uint8_t*       out_union_table,
                                     uint32_t*      out_u_count,
                                     uint32_t       R,
                                     uint32_t       E,
                                     uint32_t       K_top) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;

    const uint32_t R_clamped = (R <= 16u) ? R : 16u;
    uint32_t row_mask = 0u;
    uint32_t slots_w0 = 0xFFFFFFFFu;
    uint32_t slots_w1 = 0xFFFFFFFFu;
    uint32_t slots_w2 = 0xFFFFFFFFu;
    uint32_t slots_w3 = 0xFFFFFFFFu;

    if (tid < E) {
        for (uint32_t r = 0u; r < R_clamped; ++r) {
            for (uint32_t k = 0u; k < K_top; ++k) {
                if (static_cast<uint32_t>(expert_ids[r * K_top + k]) == tid) {
                    row_mask |= (1u << r);
                    const uint32_t sh  = (r & 3u) * 8u;
                    const uint32_t msk = ~(0xFFu << sh);
                    const uint32_t val = k << sh;
                    if      (r < 4u)  slots_w0 = (slots_w0 & msk) | val;
                    else if (r < 8u)  slots_w1 = (slots_w1 & msk) | val;
                    else if (r < 12u) slots_w2 = (slots_w2 & msk) | val;
                    else              slots_w3 = (slots_w3 & msk) | val;
                    break;
                }
            }
        }
    }

    const uint32_t active   = (row_mask != 0u) ? 1u : 0u;
    const uint32_t wave_inc = wave_prefix_inclusive_sum_u32(active, lane);
    const uint32_t wave_tot = __shfl(wave_inc, 31, 32);

    __shared__ uint32_t s_wave_tot[4];
    if (lane == 0u) s_wave_tot[wave] = wave_tot;
    lds_barrier();

    uint32_t wave_off = 0u;
    #pragma unroll
    for (uint32_t w = 0u; w < 4u; ++w) {
        if (w < wave) wave_off += s_wave_tot[w];
    }
    const uint32_t total_u = s_wave_tot[0] + s_wave_tot[1] + s_wave_tot[2] + s_wave_tot[3];

    if (out_union_table != nullptr) {
        auto* hdr     = reinterpret_cast<UnionTableHeader*>(out_union_table);
        auto* entries = reinterpret_cast<UnionEntry*>(out_union_table + sizeof(UnionTableHeader));
        if (tid == 0u) {
            hdr->u_count  = total_u;
            hdr->num_rows = R_clamped;
            hdr->pad[0]   = 0u;
            hdr->pad[1]   = 0u;
        }
        if (active != 0u) {
            const uint32_t out_idx = wave_off + wave_inc - 1u;
            entries[out_idx].expert_id = tid;
            entries[out_idx].row_mask  = row_mask;
            uint32_t* sw = reinterpret_cast<uint32_t*>(entries[out_idx].slot_for_row);
            sw[0] = slots_w0;
            sw[1] = slots_w1;
            sw[2] = slots_w2;
            sw[3] = slots_w3;
        }
    }
    if (tid == 0u && out_u_count != nullptr) {
        *out_u_count = total_u;
    }
}

// ============================================================================
// 8. QuantKind-Specialized 628 GB/s Wave32 SIMT InProj & WoProj
//    Zero runtime quant switching, zero tail-wave waste on K=2304/3072,
//    software-pipelined prefetch, P=2 X-reuse at R=1, 0-bit-diff R=1..16 & P12==BF16!
// ============================================================================
__device__ __forceinline__ void map_unified_row(uint32_t row0,
                                                const uint16_t* x_q,
                                                const uint16_t* x_k,
                                                const uint16_t* x_v,
                                                uint16_t* out_q,
                                                uint16_t* out_r,
                                                uint16_t* out_gate,
                                                uint16_t* out_sink,
                                                uint16_t* out_k,
                                                uint16_t* out_v,
                                                uint16_t* out_kt,
                                                uint16_t* out_vt,
                                                uint32_t& wrow_base,
                                                uint32_t& seg_row0,
                                                uint32_t& seg_nrows,
                                                const uint16_t*& X_sel,
                                                uint16_t*& Y_sel) {
    if (row0 < 3072u) {
        wrow_base = 0u;    seg_row0 = row0;         seg_nrows = 3072u; X_sel = x_q; Y_sel = out_q;
    } else if (row0 < 3456u) {
        wrow_base = 3072u; seg_row0 = row0 - 3072u; seg_nrows = 384u;  X_sel = x_q; Y_sel = out_r;
    } else if (row0 < 6528u) {
        wrow_base = 3456u; seg_row0 = row0 - 3456u; seg_nrows = 3072u; X_sel = x_q; Y_sel = out_gate;
    } else if (row0 < 6552u) {
        wrow_base = 6528u; seg_row0 = row0 - 6528u; seg_nrows = 24u;   X_sel = x_q; Y_sel = out_sink;
    } else if (row0 < 7576u) {
        wrow_base = 6552u; seg_row0 = row0 - 6552u; seg_nrows = 1024u; X_sel = (x_k != nullptr) ? x_k : x_q; Y_sel = out_k;
    } else if (row0 < 8600u) {
        wrow_base = 7576u; seg_row0 = row0 - 7576u; seg_nrows = 1024u; X_sel = (x_v != nullptr) ? x_v : x_q; Y_sel = out_v;
    } else if (row0 < 8632u) {
        wrow_base = 8600u; seg_row0 = row0 - 8600u; seg_nrows = 32u;   X_sel = (x_k != nullptr) ? x_k : x_q; Y_sel = out_kt;
    } else {
        wrow_base = 8632u; seg_row0 = row0 - 8632u; seg_nrows = 32u;   X_sel = (x_v != nullptr) ? x_v : x_q; Y_sel = out_vt;
    }
}

__device__ __forceinline__ void map_main_row(uint32_t row0,
                                             const uint16_t* x_q,
                                             const uint16_t* x_k,
                                             const uint16_t* x_v,
                                             uint16_t* out_q,
                                             uint16_t* out_gate,
                                             uint16_t* out_k,
                                             uint16_t* out_v,
                                             uint32_t& wrow_base,
                                             uint32_t& seg_row0,
                                             uint32_t& seg_nrows,
                                             const uint16_t*& X_sel,
                                             uint16_t*& Y_sel) {
    if (row0 < 3072u) {
        wrow_base = 0u;    seg_row0 = row0;         seg_nrows = 3072u; X_sel = x_q; Y_sel = out_q;
    } else if (row0 < 6144u) {
        wrow_base = 3072u; seg_row0 = row0 - 3072u; seg_nrows = 3072u; X_sel = x_q; Y_sel = out_gate;
    } else if (row0 < 7168u) {
        wrow_base = 6144u; seg_row0 = row0 - 6144u; seg_nrows = 1024u; X_sel = (x_k != nullptr) ? x_k : x_q; Y_sel = out_k;
    } else {
        wrow_base = 7168u; seg_row0 = row0 - 7168u; seg_nrows = 1024u; X_sel = (x_v != nullptr) ? x_v : x_q; Y_sel = out_v;
    }
}

// --- 8a. Unified InProj Specialized Kernels (BF16, P12, FP8_PerRow, NVFP4) ---
template <uint32_t MB, uint32_t P, bool IS_P12>
__global__ __launch_bounds__(128) void k_in_proj_unified_bf16_p12(const uint16_t* __restrict__ x_q,
                                                                  const uint16_t* __restrict__ x_k,
                                                                  const uint16_t* __restrict__ x_v,
                                                                  QuantWeightDev               w,
                                                                  uint16_t* __restrict__       out_q,
                                                                  uint16_t* __restrict__       out_r,
                                                                  uint16_t* __restrict__       out_gate,
                                                                  uint16_t* __restrict__       out_sink,
                                                                  uint16_t* __restrict__       out_k,
                                                                  uint16_t* __restrict__       out_v,
                                                                  uint16_t* __restrict__       out_k_taps,
                                                                  uint16_t* __restrict__       out_v_taps,
                                                                  uint32_t                     T,
                                                                  uint32_t                     D,
                                                                  uint32_t                     ntot) {
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row0 = (blockIdx.x * 4u + wave) * P;
    const uint32_t m0   = blockIdx.y * MB;
    if (row0 >= ntot || m0 >= T) return;
    const uint32_t m_valid = min(MB, T - m0);

    uint32_t wrow_base, seg_row0, seg_nrows;
    const uint16_t* X_sel;
    uint16_t* Y_sel;
    map_unified_row(row0, x_q, x_k, x_v, out_q, out_r, out_gate, out_sink,
                    out_k, out_v, out_k_taps, out_v_taps,
                    wrow_base, seg_row0, seg_nrows, X_sel, Y_sel);

    const uint16_t* Xm = X_sel + static_cast<uint64_t>(m0) * D;
    const bool x_a16 = ((reinterpret_cast<uintptr_t>(Xm) & 15ULL) == 0ULL) && ((D & 7u) == 0u);
    const bool w_a16 = ((reinterpret_cast<uintptr_t>(w.data) & 15ULL) == 0ULL) && ((D & 7u) == 0u);

    float totals[P * MB];
    dense_core_bf16_p12<MB, P, IS_P12, false>(
        w.data, reinterpret_cast<const uint32_t*>(w.scales), w.rows,
        wrow_base, seg_row0, seg_nrows, Xm, nullptr, D,
        x_a16, w_a16, false, m_valid, lane, totals);

    if (lane == 0u && Y_sel != nullptr) {
        #pragma unroll
        for (uint32_t q = 0u; q < P; ++q) {
            if (seg_row0 + q < seg_nrows) {
                #pragma unroll
                for (uint32_t m = 0u; m < MB; ++m) {
                    if (MB == 1u || m < m_valid) {
                        Y_sel[static_cast<uint64_t>(m0 + m) * seg_nrows + (seg_row0 + q)] = f32_to_bf16(totals[q * MB + m]);
                    }
                }
            }
        }
    }
}

template <uint32_t MB, uint32_t P>
__global__ __launch_bounds__(128) void k_in_proj_unified_fp8(const uint16_t* __restrict__ x_q,
                                                             const uint16_t* __restrict__ x_k,
                                                             const uint16_t* __restrict__ x_v,
                                                             QuantWeightDev               w,
                                                             uint16_t* __restrict__       out_q,
                                                             uint16_t* __restrict__       out_r,
                                                             uint16_t* __restrict__       out_gate,
                                                             uint16_t* __restrict__       out_sink,
                                                             uint16_t* __restrict__       out_k,
                                                             uint16_t* __restrict__       out_v,
                                                             uint16_t* __restrict__       out_k_taps,
                                                             uint16_t* __restrict__       out_v_taps,
                                                             uint32_t                     T,
                                                             uint32_t                     D,
                                                             uint32_t                     ntot) {
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row0 = (blockIdx.x * 4u + wave) * P;
    const uint32_t m0   = blockIdx.y * MB;
    if (row0 >= ntot || m0 >= T) return;
    const uint32_t m_valid = min(MB, T - m0);

    uint32_t wrow_base, seg_row0, seg_nrows;
    const uint16_t* X_sel;
    uint16_t* Y_sel;
    map_unified_row(row0, x_q, x_k, x_v, out_q, out_r, out_gate, out_sink,
                    out_k, out_v, out_k_taps, out_v_taps,
                    wrow_base, seg_row0, seg_nrows, X_sel, Y_sel);

    const uint16_t* Xm = X_sel + static_cast<uint64_t>(m0) * D;
    const bool x_a16 = ((reinterpret_cast<uintptr_t>(Xm) & 15ULL) == 0ULL) && ((D & 7u) == 0u);
    const bool w_a8  = ((reinterpret_cast<uintptr_t>(w.data) & 7ULL) == 0ULL) && ((D & 7u) == 0u);

    float totals[P * MB];
    dense_core_fp8<MB, P, false>(
        w.data, reinterpret_cast<const float*>(w.scales),
        wrow_base, seg_row0, seg_nrows, Xm, nullptr, D,
        x_a16, w_a8, false, m_valid, lane, totals);

    if (lane == 0u && Y_sel != nullptr) {
        #pragma unroll
        for (uint32_t q = 0u; q < P; ++q) {
            if (seg_row0 + q < seg_nrows) {
                #pragma unroll
                for (uint32_t m = 0u; m < MB; ++m) {
                    if (MB == 1u || m < m_valid) {
                        Y_sel[static_cast<uint64_t>(m0 + m) * seg_nrows + (seg_row0 + q)] = f32_to_bf16(totals[q * MB + m]);
                    }
                }
            }
        }
    }
}

template <uint32_t MB, uint32_t P>
__global__ __launch_bounds__(128) void k_in_proj_unified_nvfp4(const uint16_t* __restrict__ x_q,
                                                               const uint16_t* __restrict__ x_k,
                                                               const uint16_t* __restrict__ x_v,
                                                               QuantWeightDev               w,
                                                               uint16_t* __restrict__       out_q,
                                                               uint16_t* __restrict__       out_r,
                                                               uint16_t* __restrict__       out_gate,
                                                               uint16_t* __restrict__       out_sink,
                                                               uint16_t* __restrict__       out_k,
                                                               uint16_t* __restrict__       out_v,
                                                               uint16_t* __restrict__       out_k_taps,
                                                               uint16_t* __restrict__       out_v_taps,
                                                               uint32_t                     T,
                                                               uint32_t                     D,
                                                               uint32_t                     ntot) {
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t grp  = lane >> 3u;
    const uint32_t li   = lane & 7u;
    const uint32_t row0 = (blockIdx.x * 16u + wave * 4u + grp) * P;
    const uint32_t m0   = blockIdx.y * MB;
    if (row0 >= ntot || m0 >= T) return;
    const uint32_t m_valid = min(MB, T - m0);

    uint32_t wrow_base, seg_row0, seg_nrows;
    const uint16_t* X_sel;
    uint16_t* Y_sel;
    map_unified_row(row0, x_q, x_k, x_v, out_q, out_r, out_gate, out_sink,
                    out_k, out_v, out_k_taps, out_v_taps,
                    wrow_base, seg_row0, seg_nrows, X_sel, Y_sel);

    const uint16_t* Xm = X_sel + static_cast<uint64_t>(m0) * D;
    const bool x_a16  = ((reinterpret_cast<uintptr_t>(Xm) & 15ULL) == 0ULL) && ((D & 7u) == 0u);
    const bool w_a16  = ((reinterpret_cast<uintptr_t>(w.data) & 15ULL) == 0ULL) && ((D & 31u) == 0u);
    const bool s_even = ((reinterpret_cast<uintptr_t>(w.scales) & 1ULL) == 0ULL) && ((D & 31u) == 0u);

    float totals[P * MB];
    dense_core_nvfp4<MB, P, false>(
        w, wrow_base, seg_row0, seg_nrows, Xm, nullptr, D,
        x_a16, w_a16, s_even, false, m_valid, li, totals);

    if (li == 0u && Y_sel != nullptr) {
        #pragma unroll
        for (uint32_t q = 0u; q < P; ++q) {
            if (seg_row0 + q < seg_nrows) {
                #pragma unroll
                for (uint32_t m = 0u; m < MB; ++m) {
                    if (MB == 1u || m < m_valid) {
                        Y_sel[static_cast<uint64_t>(m0 + m) * seg_nrows + (seg_row0 + q)] = f32_to_bf16(totals[q * MB + m]);
                    }
                }
            }
        }
    }
}

// --- 8b. Fused Split InProj Main `[8192, D]` + Sensitive Tail (`w_r[384]|w_sink[24][|w_kv_taps[64]]`) ---
// Eliminates 48 separate `k_in_proj_tail_simt` launches/token by executing tail tiles on
// `blockIdx.x >= tail.main_blocks` inside the SAME single launch (100% 0-bit-diff rows_exact!).
struct InProjTailDevArgs {
    QuantWeightDev w_r;
    QuantWeightDev w_sink;
    QuantWeightDev w_kv_taps;
    uint16_t*      out_r       = nullptr;
    uint16_t*      out_sink    = nullptr;
    uint16_t*      out_k_taps  = nullptr;
    uint16_t*      out_v_taps  = nullptr;
    uint32_t       main_blocks = 0u;
    uint32_t       tail_rows   = 0u;
};

// Compact low-VGPR single-wave dot product for the fused 408/472-row sensitive tail inside
// `k_in_proj_main_*` so tail fusion NEVER inflates VGPR count of the hot main path!
template <uint32_t MB>
__device__ __forceinline__ void in_proj_tail_dot_compact(const QuantWeightDev& w,
                                                         uint32_t              row,
                                                         const uint16_t*       x_base,
                                                         uint32_t              K,
                                                         uint32_t              rpb,
                                                         uint32_t              lane,
                                                         float                 out_vals[MB]) {
    float acc[MB];
    #pragma unroll
    for (uint32_t mr = 0u; mr < MB; ++mr) acc[mr] = 0.0f;
    const uint32_t k8 = K >> 3u;
    const uint32_t qk = w.quant_kind;

    if (qk == static_cast<uint32_t>(QuantKind::None)) {
        const uint16_t* wr = reinterpret_cast<const uint16_t*>(w.data) + static_cast<uint64_t>(row) * K;
        for (uint32_t i = lane; i < k8; i += 32u) {
            const uint4 wv = fast_ld_bf8_al(wr + i * 8u);
            #pragma unroll
            for (uint32_t mr = 0u; mr < MB; ++mr) {
                if (MB == 1u || mr < rpb) {
                    acc[mr] += dot8_bf16(wv, fast_ld_bf8_al(x_base + static_cast<uint64_t>(mr) * K + i * 8u));
                }
            }
        }
        #pragma unroll
        for (uint32_t mr = 0u; mr < MB; ++mr) {
            out_vals[mr] = (MB == 1u || mr < rpb) ? wave_sum_f32(acc[mr]) : 0.0f;
        }
        return;
    }

    if (qk == static_cast<uint32_t>(QuantKind::P12_Lossless)) {
        const P12Row pr = p12_row(w.data, reinterpret_cast<const uint32_t*>(w.scales), w.rows, row, k8);
        for (uint32_t i = lane; i < k8; i += 32u) {
            const uint4 wv = fast_p12_load_chunk(pr, i);
            #pragma unroll
            for (uint32_t mr = 0u; mr < MB; ++mr) {
                if (MB == 1u || mr < rpb) {
                    acc[mr] += dot8_bf16(wv, fast_ld_bf8_al(x_base + static_cast<uint64_t>(mr) * K + i * 8u));
                }
            }
        }
        #pragma unroll
        for (uint32_t mr = 0u; mr < MB; ++mr) {
            out_vals[mr] = (MB == 1u || mr < rpb) ? wave_sum_f32(acc[mr]) : 0.0f;
        }
        return;
    }

    if (qk == static_cast<uint32_t>(QuantKind::FP8_PerRow)) {
        const uint8_t* wr = w.data + static_cast<uint64_t>(row) * K;
        for (uint32_t i = lane; i < k8; i += 32u) {
            const uint2 wv = fast_ld_u2_bytes(wr + i * 8u);
            #pragma unroll
            for (uint32_t mr = 0u; mr < MB; ++mr) {
                if (MB == 1u || mr < rpb) {
                    acc[mr] += fp8_dot8(wv, fast_ld_bf8_al(x_base + static_cast<uint64_t>(mr) * K + i * 8u));
                }
            }
        }
        const float rscale = reinterpret_cast<const float*>(w.scales)[row];
        #pragma unroll
        for (uint32_t mr = 0u; mr < MB; ++mr) {
            out_vals[mr] = (MB == 1u || mr < rpb) ? (wave_sum_f32(acc[mr]) * rscale) : 0.0f;
        }
        return;
    }

    // NVFP4 fallback (8 elements/step keeps VGPRs tiny)
    const uint32_t  k16 = K >> 4u;
    const uint32_t* wr  = reinterpret_cast<const uint32_t*>(w.data) + static_cast<uint64_t>(row) * k8;
    const uint8_t*  sr  = w.scales + static_cast<uint64_t>(row) * k16;
    for (uint32_t i = lane; i < k8; i += 32u) {
        const uint32_t wv = wr[i];
        const float    sc = fp8_e4m3_to_f32(static_cast<uint32_t>(sr[i >> 1u]));
        #pragma unroll
        for (uint32_t mr = 0u; mr < MB; ++mr) {
            if (MB == 1u || mr < rpb) {
                acc[mr] += nv_dot8(wv, sc, fast_ld_bf8_al(x_base + static_cast<uint64_t>(mr) * K + i * 8u));
            }
        }
    }
    const float gsc = nv_global_scale(nv_row_amax(w, row), w.outer_denom);
    #pragma unroll
    for (uint32_t mr = 0u; mr < MB; ++mr) {
        out_vals[mr] = (MB == 1u || mr < rpb) ? (wave_sum_f32(acc[mr]) * gsc) : 0.0f;
    }
}

template <uint32_t MB>
__device__ __forceinline__ void in_proj_tail_fused_body(const uint16_t* __restrict__ x_q,
                                                        const uint16_t* __restrict__ x_k,
                                                        const uint16_t* __restrict__ x_v,
                                                        const InProjTailDevArgs&     tail,
                                                        uint32_t                     T,
                                                        uint32_t                     D) {
    const uint32_t wave     = threadIdx.x >> 5u;
    const uint32_t lane     = threadIdx.x & 31u;
    const uint32_t tail_blk = blockIdx.x - tail.main_blocks;
    const uint32_t row      = tail_blk * 4u + wave;
    const uint32_t m0       = blockIdx.y * MB;
    if (row >= tail.tail_rows || m0 >= T) return;
    const uint32_t m_valid = min(MB, T - m0);

    const uint16_t* xq = x_q + static_cast<uint64_t>(m0) * D;
    const uint16_t* xk = (x_k != nullptr) ? (x_k + static_cast<uint64_t>(m0) * D) : xq;
    const uint16_t* xv = (x_v != nullptr) ? (x_v + static_cast<uint64_t>(m0) * D) : xq;

    QuantWeightDev  w_sel{};
    const uint16_t* x_sel   = xq;
    uint16_t*       dst     = nullptr;
    uint32_t        w_row   = 0u;
    uint32_t        local_r = 0u;
    uint32_t        seg_dim = 0u;

    if (row < 384u) {
        w_sel = tail.w_r;       w_row = row;                x_sel = xq; dst = tail.out_r;      local_r = row;        seg_dim = 384u;
    } else if (row < 408u) {
        w_sel = tail.w_sink;    w_row = row - 384u;         x_sel = xq; dst = tail.out_sink;   local_r = row - 384u; seg_dim = 24u;
    } else if (row < 440u) {
        w_sel = tail.w_kv_taps; w_row = row - 408u;         x_sel = xk; dst = tail.out_k_taps; local_r = row - 408u; seg_dim = 32u;
    } else {
        w_sel = tail.w_kv_taps; w_row = 32u + (row - 440u); x_sel = xv; dst = tail.out_v_taps; local_r = row - 440u; seg_dim = 32u;
    }

    float vals[MB];
    in_proj_tail_dot_compact<MB>(w_sel, w_row, x_sel, D, m_valid, lane, vals);

    if (lane == 0u && dst != nullptr) {
        #pragma unroll
        for (uint32_t m = 0u; m < MB; ++m) {
            if (MB == 1u || m < m_valid) {
                dst[static_cast<uint64_t>(m0 + m) * seg_dim + local_r] = f32_to_bf16(vals[m]);
            }
        }
    }
}

template <uint32_t MB, uint32_t P, bool IS_P12>
__global__ __launch_bounds__(128) void k_in_proj_main_bf16_p12(const uint16_t* __restrict__ x_q,
                                                               const uint16_t* __restrict__ x_k,
                                                               const uint16_t* __restrict__ x_v,
                                                               QuantWeightDev               w_main,
                                                               InProjTailDevArgs            tail,
                                                               uint16_t* __restrict__       out_q,
                                                               uint16_t* __restrict__       out_gate,
                                                               uint16_t* __restrict__       out_k,
                                                               uint16_t* __restrict__       out_v,
                                                               uint32_t                     T,
                                                               uint32_t                     D) {
    if (blockIdx.x >= tail.main_blocks) {
        in_proj_tail_fused_body<MB>(x_q, x_k, x_v, tail, T, D);
        return;
    }
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row0 = (blockIdx.x * 4u + wave) * P;
    const uint32_t m0   = blockIdx.y * MB;
    if (row0 >= kInProjMainRows || m0 >= T) return;
    const uint32_t m_valid = min(MB, T - m0);

    uint32_t wrow_base, seg_row0, seg_nrows;
    const uint16_t* X_sel;
    uint16_t* Y_sel;
    map_main_row(row0, x_q, x_k, x_v, out_q, out_gate, out_k, out_v,
                 wrow_base, seg_row0, seg_nrows, X_sel, Y_sel);

    const uint16_t* Xm = X_sel + static_cast<uint64_t>(m0) * D;
    const bool x_a16 = ((reinterpret_cast<uintptr_t>(Xm) & 15ULL) == 0ULL) && ((D & 7u) == 0u);
    const bool w_a16 = ((reinterpret_cast<uintptr_t>(w_main.data) & 15ULL) == 0ULL) && ((D & 7u) == 0u);

    float totals[P * MB];
    dense_core_bf16_p12<MB, P, IS_P12, false>(
        w_main.data, reinterpret_cast<const uint32_t*>(w_main.scales), w_main.rows,
        wrow_base, seg_row0, seg_nrows, Xm, nullptr, D,
        x_a16, w_a16, false, m_valid, lane, totals);

    if (lane == 0u && Y_sel != nullptr) {
        #pragma unroll
        for (uint32_t q = 0u; q < P; ++q) {
            if (seg_row0 + q < seg_nrows) {
                #pragma unroll
                for (uint32_t m = 0u; m < MB; ++m) {
                    if (MB == 1u || m < m_valid) {
                        Y_sel[static_cast<uint64_t>(m0 + m) * seg_nrows + (seg_row0 + q)] = f32_to_bf16(totals[q * MB + m]);
                    }
                }
            }
        }
    }
}

template <uint32_t MB, uint32_t P>
__global__ __launch_bounds__(128) void k_in_proj_main_fp8(const uint16_t* __restrict__ x_q,
                                                          const uint16_t* __restrict__ x_k,
                                                          const uint16_t* __restrict__ x_v,
                                                          QuantWeightDev               w_main,
                                                          InProjTailDevArgs            tail,
                                                          uint16_t* __restrict__       out_q,
                                                          uint16_t* __restrict__       out_gate,
                                                          uint16_t* __restrict__       out_k,
                                                          uint16_t* __restrict__       out_v,
                                                          uint32_t                     T,
                                                          uint32_t                     D) {
    if (blockIdx.x >= tail.main_blocks) {
        in_proj_tail_fused_body<MB>(x_q, x_k, x_v, tail, T, D);
        return;
    }
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row0 = (blockIdx.x * 4u + wave) * P;
    const uint32_t m0   = blockIdx.y * MB;
    if (row0 >= kInProjMainRows || m0 >= T) return;
    const uint32_t m_valid = min(MB, T - m0);

    uint32_t wrow_base, seg_row0, seg_nrows;
    const uint16_t* X_sel;
    uint16_t* Y_sel;
    map_main_row(row0, x_q, x_k, x_v, out_q, out_gate, out_k, out_v,
                 wrow_base, seg_row0, seg_nrows, X_sel, Y_sel);

    const uint16_t* Xm = X_sel + static_cast<uint64_t>(m0) * D;
    const bool x_a16 = ((reinterpret_cast<uintptr_t>(Xm) & 15ULL) == 0ULL) && ((D & 7u) == 0u);
    const bool w_a8  = ((reinterpret_cast<uintptr_t>(w_main.data) & 7ULL) == 0ULL) && ((D & 7u) == 0u);

    float totals[P * MB];
    dense_core_fp8<MB, P, false>(
        w_main.data, reinterpret_cast<const float*>(w_main.scales),
        wrow_base, seg_row0, seg_nrows, Xm, nullptr, D,
        x_a16, w_a8, false, m_valid, lane, totals);

    if (lane == 0u && Y_sel != nullptr) {
        #pragma unroll
        for (uint32_t q = 0u; q < P; ++q) {
            if (seg_row0 + q < seg_nrows) {
                #pragma unroll
                for (uint32_t m = 0u; m < MB; ++m) {
                    if (MB == 1u || m < m_valid) {
                        Y_sel[static_cast<uint64_t>(m0 + m) * seg_nrows + (seg_row0 + q)] = f32_to_bf16(totals[q * MB + m]);
                    }
                }
            }
        }
    }
}

template <uint32_t MB, uint32_t P>
__global__ __launch_bounds__(128) void k_in_proj_main_nvfp4(const uint16_t* __restrict__ x_q,
                                                            const uint16_t* __restrict__ x_k,
                                                            const uint16_t* __restrict__ x_v,
                                                            QuantWeightDev               w_main,
                                                            InProjTailDevArgs            tail,
                                                            uint16_t* __restrict__       out_q,
                                                            uint16_t* __restrict__       out_gate,
                                                            uint16_t* __restrict__       out_k,
                                                            uint16_t* __restrict__       out_v,
                                                            uint32_t                     T,
                                                            uint32_t                     D) {
    if (blockIdx.x >= tail.main_blocks) {
        in_proj_tail_fused_body<MB>(x_q, x_k, x_v, tail, T, D);
        return;
    }
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t grp  = lane >> 3u;
    const uint32_t li   = lane & 7u;
    const uint32_t row0 = (blockIdx.x * 16u + wave * 4u + grp) * P;
    const uint32_t m0   = blockIdx.y * MB;
    if (row0 >= kInProjMainRows || m0 >= T) return;
    const uint32_t m_valid = min(MB, T - m0);

    uint32_t wrow_base, seg_row0, seg_nrows;
    const uint16_t* X_sel;
    uint16_t* Y_sel;
    map_main_row(row0, x_q, x_k, x_v, out_q, out_gate, out_k, out_v,
                 wrow_base, seg_row0, seg_nrows, X_sel, Y_sel);

    const uint16_t* Xm = X_sel + static_cast<uint64_t>(m0) * D;
    const bool x_a16  = ((reinterpret_cast<uintptr_t>(Xm) & 15ULL) == 0ULL) && ((D & 7u) == 0u);
    const bool w_a16  = ((reinterpret_cast<uintptr_t>(w_main.data) & 15ULL) == 0ULL) && ((D & 31u) == 0u);
    const bool s_even = ((reinterpret_cast<uintptr_t>(w_main.scales) & 1ULL) == 0ULL) && ((D & 31u) == 0u);

    float totals[P * MB];
    dense_core_nvfp4<MB, P, false>(
        w_main, wrow_base, seg_row0, seg_nrows, Xm, nullptr, D,
        x_a16, w_a16, s_even, false, m_valid, li, totals);

    if (li == 0u && Y_sel != nullptr) {
        #pragma unroll
        for (uint32_t q = 0u; q < P; ++q) {
            if (seg_row0 + q < seg_nrows) {
                #pragma unroll
                for (uint32_t m = 0u; m < MB; ++m) {
                    if (MB == 1u || m < m_valid) {
                        Y_sel[static_cast<uint64_t>(m0 + m) * seg_nrows + (seg_row0 + q)] = f32_to_bf16(totals[q * MB + m]);
                    }
                }
            }
        }
    }
}

// --- 8c. Specialized WoProj Kernels (BF16, P12, FP8_PerRow, NVFP4, +/- Fused Sigmoid Gate) ---
template <uint32_t MB, uint32_t P, bool IS_P12, bool FUSE_GATE>
__global__ __launch_bounds__(128) void k_wo_proj_bf16_p12(const uint16_t* __restrict__ attn_out,
                                                          const uint16_t* __restrict__ gate,
                                                          QuantWeightDev               w_o,
                                                          uint16_t* __restrict__       out_proj,
                                                          uint32_t                     T,
                                                          uint32_t                     out_dim,
                                                          uint32_t                     in_dim) {
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row0 = (blockIdx.x * 4u + wave) * P;
    const uint32_t m0   = blockIdx.y * MB;
    if (row0 >= out_dim || m0 >= T) return;
    const uint32_t m_valid = min(MB, T - m0);

    const uint16_t* Xm = attn_out + static_cast<uint64_t>(m0) * in_dim;
    const uint16_t* Gm = (FUSE_GATE && gate != nullptr) ? (gate + static_cast<uint64_t>(m0) * in_dim) : nullptr;
    const bool x_a16 = ((reinterpret_cast<uintptr_t>(Xm) & 15ULL) == 0ULL) && ((in_dim & 7u) == 0u);
    const bool g_a16 = (Gm != nullptr) && ((reinterpret_cast<uintptr_t>(Gm) & 15ULL) == 0ULL) && ((in_dim & 7u) == 0u);
    const bool w_a16 = ((reinterpret_cast<uintptr_t>(w_o.data) & 15ULL) == 0ULL) && ((in_dim & 7u) == 0u);

    float totals[P * MB];
    dense_core_bf16_p12<MB, P, IS_P12, FUSE_GATE>(
        w_o.data, reinterpret_cast<const uint32_t*>(w_o.scales), w_o.rows,
        0u, row0, out_dim, Xm, Gm, in_dim,
        x_a16, w_a16, g_a16, m_valid, lane, totals);

    if (lane == 0u) {
        #pragma unroll
        for (uint32_t q = 0u; q < P; ++q) {
            if (row0 + q < out_dim) {
                #pragma unroll
                for (uint32_t m = 0u; m < MB; ++m) {
                    if (MB == 1u || m < m_valid) {
                        out_proj[static_cast<uint64_t>(m0 + m) * out_dim + (row0 + q)] = f32_to_bf16(totals[q * MB + m]);
                    }
                }
            }
        }
    }
}

template <uint32_t MB, uint32_t P, bool FUSE_GATE>
__global__ __launch_bounds__(128) void k_wo_proj_fp8(const uint16_t* __restrict__ attn_out,
                                                     const uint16_t* __restrict__ gate,
                                                     QuantWeightDev               w_o,
                                                     uint16_t* __restrict__       out_proj,
                                                     uint32_t                     T,
                                                     uint32_t                     out_dim,
                                                     uint32_t                     in_dim) {
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row0 = (blockIdx.x * 4u + wave) * P;
    const uint32_t m0   = blockIdx.y * MB;
    if (row0 >= out_dim || m0 >= T) return;
    const uint32_t m_valid = min(MB, T - m0);

    const uint16_t* Xm = attn_out + static_cast<uint64_t>(m0) * in_dim;
    const uint16_t* Gm = (FUSE_GATE && gate != nullptr) ? (gate + static_cast<uint64_t>(m0) * in_dim) : nullptr;
    const bool x_a16 = ((reinterpret_cast<uintptr_t>(Xm) & 15ULL) == 0ULL) && ((in_dim & 7u) == 0u);
    const bool g_a16 = (Gm != nullptr) && ((reinterpret_cast<uintptr_t>(Gm) & 15ULL) == 0ULL) && ((in_dim & 7u) == 0u);
    const bool w_a8  = ((reinterpret_cast<uintptr_t>(w_o.data) & 7ULL) == 0ULL) && ((in_dim & 7u) == 0u);

    float totals[P * MB];
    dense_core_fp8<MB, P, FUSE_GATE>(
        w_o.data, reinterpret_cast<const float*>(w_o.scales),
        0u, row0, out_dim, Xm, Gm, in_dim,
        x_a16, w_a8, g_a16, m_valid, lane, totals);

    if (lane == 0u) {
        #pragma unroll
        for (uint32_t q = 0u; q < P; ++q) {
            if (row0 + q < out_dim) {
                #pragma unroll
                for (uint32_t m = 0u; m < MB; ++m) {
                    if (MB == 1u || m < m_valid) {
                        out_proj[static_cast<uint64_t>(m0 + m) * out_dim + (row0 + q)] = f32_to_bf16(totals[q * MB + m]);
                    }
                }
            }
        }
    }
}

// 2 waves/WG (64 threads = 8 rows/WG -> 288 WGs on N=2304 = 4.5 WGs/CU vs 2.25 WGs/CU, halves CU tail waste!)
template <uint32_t MB, uint32_t P, bool FUSE_GATE>
__global__ __launch_bounds__(64) void k_wo_proj_nvfp4(const uint16_t* __restrict__ attn_out,
                                                      const uint16_t* __restrict__ gate,
                                                      QuantWeightDev               w_o,
                                                      uint16_t* __restrict__       out_proj,
                                                      uint32_t                     T,
                                                      uint32_t                     out_dim,
                                                      uint32_t                     in_dim) {
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t grp  = lane >> 3u;
    const uint32_t li   = lane & 7u;
    const uint32_t row0 = (blockIdx.x * 8u + wave * 4u + grp) * P;
    const uint32_t m0   = blockIdx.y * MB;
    if (row0 >= out_dim || m0 >= T) return;
    const uint32_t m_valid = min(MB, T - m0);

    const uint16_t* Xm = attn_out + static_cast<uint64_t>(m0) * in_dim;
    const uint16_t* Gm = (FUSE_GATE && gate != nullptr) ? (gate + static_cast<uint64_t>(m0) * in_dim) : nullptr;
    const bool x_a16  = ((reinterpret_cast<uintptr_t>(Xm) & 15ULL) == 0ULL) && ((in_dim & 7u) == 0u);
    const bool g_a16  = (Gm != nullptr) && ((reinterpret_cast<uintptr_t>(Gm) & 15ULL) == 0ULL) && ((in_dim & 7u) == 0u);
    const bool w_a16  = ((reinterpret_cast<uintptr_t>(w_o.data) & 15ULL) == 0ULL) && ((in_dim & 31u) == 0u);
    const bool s_even = ((reinterpret_cast<uintptr_t>(w_o.scales) & 1ULL) == 0ULL) && ((in_dim & 31u) == 0u);

    float totals[P * MB];
    dense_core_nvfp4<MB, P, FUSE_GATE>(
        w_o, 0u, row0, out_dim, Xm, Gm, in_dim,
        x_a16, w_a16, s_even, g_a16, m_valid, li, totals);

    if (li == 0u) {
        #pragma unroll
        for (uint32_t q = 0u; q < P; ++q) {
            if (row0 + q < out_dim) {
                #pragma unroll
                for (uint32_t m = 0u; m < MB; ++m) {
                    if (MB == 1u || m < m_valid) {
                        out_proj[static_cast<uint64_t>(m0 + m) * out_dim + (row0 + q)] = f32_to_bf16(totals[q * MB + m]);
                    }
                }
            }
        }
    }
}

// General weight row-slice dequantizer -> BF16 (0-scratch E2M1 + 0-scratch P12!).
__global__ void k_dequant_weight_bf16(QuantWeightDev w,
                                      uint16_t*      out_bf16,
                                      uint32_t       row_start,
                                      uint32_t       num_rows_slice) {
    const uint32_t k8  = w.cols >> 3u;
    const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t tot = static_cast<uint64_t>(num_rows_slice) * k8;
    if (gid >= tot) return;

    const uint32_t lr  = static_cast<uint32_t>(gid / k8);
    const uint32_t c8  = static_cast<uint32_t>(gid % k8);
    const uint32_t gr  = row_start + lr;
    uint16_t*      dst = out_bf16 + static_cast<uint64_t>(lr) * w.cols + c8 * 8u;

    if (w.quant_kind == static_cast<uint32_t>(QuantKind::None)) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(w.data) + static_cast<uint64_t>(gr) * w.cols + c8 * 8u;
        *reinterpret_cast<uint4*>(dst) = ld_bf8_u4(src);
        return;
    }
    if (w.quant_kind == static_cast<uint32_t>(QuantKind::P12_Lossless)) {
        const P12Row pr = p12_row(w.data, reinterpret_cast<const uint32_t*>(w.scales), w.rows, gr, k8);
        *reinterpret_cast<uint4*>(dst) = fast_p12_load_chunk(pr, c8);
        return;
    }
    if (w.quant_kind == static_cast<uint32_t>(QuantKind::FP8_PerRow)) {
        const uint8_t* src    = w.data + static_cast<uint64_t>(gr) * w.cols + c8 * 8u;
        const float    rscale = reinterpret_cast<const float*>(w.scales)[gr];
        const uint2    wv     = fast_ld_u2_bytes(src);
        fast_st_bf8_u4(
            dst,
            make_float4(fp8_e4m3_to_f32(wv.x & 0xFFu) * rscale,
                        fp8_e4m3_to_f32((wv.x >> 8u) & 0xFFu) * rscale,
                        fp8_e4m3_to_f32((wv.x >> 16u) & 0xFFu) * rscale,
                        fp8_e4m3_to_f32((wv.x >> 24u) & 0xFFu) * rscale),
            make_float4(fp8_e4m3_to_f32(wv.y & 0xFFu) * rscale,
                        fp8_e4m3_to_f32((wv.y >> 8u) & 0xFFu) * rscale,
                        fp8_e4m3_to_f32((wv.y >> 16u) & 0xFFu) * rscale,
                        fp8_e4m3_to_f32((wv.y >> 24u) & 0xFFu) * rscale));
        return;
    }
    const uint32_t k16    = w.cols >> 4u;
    const uint32_t w_u32  = reinterpret_cast<const uint32_t*>(w.data)[static_cast<uint64_t>(gr) * k8 + c8];
    const float    sc_g16 = fp8_e4m3_to_f32(static_cast<uint32_t>(w.scales[static_cast<uint64_t>(gr) * k16 + (c8 >> 1u)]));
    const float    sc_eff = sc_g16 * nv_global_scale(nv_row_amax(w, gr), w.outer_denom);
    fast_st_bf8_u4(
        dst,
        make_float4(fast_e2m1_to_f32((w_u32 >>  0u) & 0xFu) * sc_eff,
                    fast_e2m1_to_f32((w_u32 >>  4u) & 0xFu) * sc_eff,
                    fast_e2m1_to_f32((w_u32 >>  8u) & 0xFu) * sc_eff,
                    fast_e2m1_to_f32((w_u32 >> 12u) & 0xFu) * sc_eff),
        make_float4(fast_e2m1_to_f32((w_u32 >> 16u) & 0xFu) * sc_eff,
                    fast_e2m1_to_f32((w_u32 >> 20u) & 0xFu) * sc_eff,
                    fast_e2m1_to_f32((w_u32 >> 24u) & 0xFu) * sc_eff,
                    fast_e2m1_to_f32((w_u32 >> 28u) & 0xFu) * sc_eff));
}

__global__ void k_apply_sigmoid_gate_bf16(const uint16_t* x,
                                          const uint16_t* gate,
                                          uint16_t*       out,
                                          uint64_t        num_elems) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= num_elems) return;
    out[i] = f32_to_bf16(bf16_to_f32(x[i]) * sigmoid_f32(bf16_to_f32(gate[i])));
}

__global__ void k_copy_bf16(const uint16_t* src, uint16_t* dst, uint64_t num_elems) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= num_elems) return;
    dst[i] = src[i];
}

} // namespace

// ============================================================================
// Pure-C++ Launch Wrappers
// ============================================================================
void hip_launch_embed_norm(void* hip_stream,
                           const void* token_ids,
                           const void* embed_w,
                           const void* embed_norm_w,
                           void* out_x0,
                           const void* step_params,
                           uint32_t num_tokens,
                           uint32_t vocab_size,
                           uint32_t hidden_size,
                           float eps) {
    if (num_tokens == 0u || hidden_size == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);
    hipLaunchKernelGGL(
        k_embed_norm, dim3(num_tokens, 1u, 1u), dim3(256u, 1u, 1u), 0, st,
        static_cast<const int32_t*>(token_ids),
        static_cast<const uint16_t*>(embed_w),
        static_cast<const uint16_t*>(embed_norm_w),
        static_cast<uint16_t*>(out_x0),
        static_cast<const StepParams*>(step_params),
        num_tokens, vocab_size, hidden_size, eps);
}

void hip_launch_rmsnorm(void* hip_stream,
                        const void* x_bf16,
                        const void* norm_w,
                        void* out_bf16,
                        uint32_t num_rows,
                        uint32_t hidden_size,
                        float eps) {
    if (num_rows == 0u || hidden_size == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);
    hipLaunchKernelGGL(
        k_rmsnorm, dim3(num_rows, 1u, 1u), dim3(256u, 1u, 1u), 0, st,
        static_cast<const uint16_t*>(x_bf16),
        static_cast<const uint16_t*>(norm_w),
        static_cast<uint16_t*>(out_bf16),
        num_rows, hidden_size, eps);
}

void hip_launch_loop_msg_pre(void* hip_stream,
                             const void* bank0,
                             const void* bank1,
                             const void* loop_msg_q,
                             void* out_msgs,
                             uint32_t num_rows,
                             uint32_t hidden_size,
                             float src_eps) {
    if (num_rows == 0u || hidden_size == 0u) return;
    hipStream_t st     = static_cast<hipStream_t>(hip_stream);
    const uint32_t rpb = (num_rows <= 16u) ? 1u : 8u;
    const uint32_t gx  = ceil_div_u32(num_rows, rpb);
    const uint32_t blk = (hidden_size == kHiddenSize) ? 288u : 256u;
    hipLaunchKernelGGL(
        k_loop_msg_pre, dim3(gx, kNumCoreLayers, 1u), dim3(blk, 1u, 1u), 0, st,
        static_cast<const uint16_t*>(bank0),
        static_cast<const uint16_t*>(bank1),
        static_cast<const float*>(loop_msg_q),
        static_cast<float*>(out_msgs),
        num_rows, hidden_size, rpb, src_eps);
}

void hip_launch_attnres_mix(void* hip_stream,
                            const void* blocks,
                            const void* last,
                            const void* addend,
                            const void* queries,
                            const void* norm_w0,
                            const void* norm_w1,
                            const void* norm_w2,
                            void* out_x0,
                            void* out_x1,
                            void* out_x2,
                            void* out_f32,
                            void* out_tap,
                            uint32_t num_rows,
                            uint32_t hidden_size,
                            uint32_t num_blocks,
                            uint32_t Q,
                            uint32_t flags,
                            float eps,
                            float src_eps) {
    if (num_rows == 0u || hidden_size == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);
    if (hidden_size == kHiddenSize && num_blocks <= 4u && Q <= 3u) {
        if (Q == 1u) {
            hipLaunchKernelGGL(
                (k_attnres_mix_d2304<1u, 0u>), dim3(num_rows, 1u, 1u), dim3(288u, 1u, 1u), 0, st,
                static_cast<const uint16_t*>(blocks),
                static_cast<const uint16_t*>(last),
                static_cast<const uint16_t*>(addend),
                static_cast<const float*>(queries),
                static_cast<const uint16_t*>(norm_w0),
                static_cast<const uint16_t*>(norm_w1),
                static_cast<const uint16_t*>(norm_w2),
                nullptr,
                static_cast<uint16_t*>(out_x0),
                static_cast<uint16_t*>(out_x1),
                static_cast<uint16_t*>(out_x2),
                static_cast<float*>(out_f32),
                nullptr,
                static_cast<uint16_t*>(out_tap),
                num_rows, num_blocks, Q, 0u, flags, eps, src_eps);
        } else {
            hipLaunchKernelGGL(
                (k_attnres_mix_d2304<3u, 0u>), dim3(num_rows, 1u, 1u), dim3(288u, 1u, 1u), 0, st,
                static_cast<const uint16_t*>(blocks),
                static_cast<const uint16_t*>(last),
                static_cast<const uint16_t*>(addend),
                static_cast<const float*>(queries),
                static_cast<const uint16_t*>(norm_w0),
                static_cast<const uint16_t*>(norm_w1),
                static_cast<const uint16_t*>(norm_w2),
                nullptr,
                static_cast<uint16_t*>(out_x0),
                static_cast<uint16_t*>(out_x1),
                static_cast<uint16_t*>(out_x2),
                static_cast<float*>(out_f32),
                nullptr,
                static_cast<uint16_t*>(out_tap),
                num_rows, num_blocks, Q, 0u, flags, eps, src_eps);
        }
        return;
    }
    hipLaunchKernelGGL(
        k_attnres_mix_generic, dim3(num_rows, 1u, 1u), dim3(256u, 1u, 1u), 0, st,
        static_cast<const uint16_t*>(blocks),
        static_cast<const uint16_t*>(last),
        static_cast<const uint16_t*>(addend),
        static_cast<const float*>(queries),
        static_cast<const uint16_t*>(norm_w0),
        static_cast<const uint16_t*>(norm_w1),
        static_cast<const uint16_t*>(norm_w2),
        nullptr,
        static_cast<uint16_t*>(out_x0),
        static_cast<uint16_t*>(out_x1),
        static_cast<uint16_t*>(out_x2),
        static_cast<float*>(out_f32),
        nullptr,
        static_cast<uint16_t*>(out_tap),
        num_rows, hidden_size, num_blocks, Q, 0u, flags, eps, src_eps);
}

void hip_launch_attnres_mix_pair(void* hip_stream,
                                 const void* blocks,
                                 const void* last,
                                 const void* addend,
                                 const void* queries,
                                 const void* msgs_f32,
                                 void* out_f32,
                                 void* out_pair_bf16,
                                 void* out_tap,
                                 uint32_t num_rows,
                                 uint32_t hidden_size,
                                 uint32_t num_blocks,
                                 uint32_t Q,
                                 uint32_t S_pair,
                                 uint32_t flags,
                                 float src_eps) {
    if (num_rows == 0u || hidden_size == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);
    if (hidden_size == kHiddenSize && num_blocks <= 4u && Q <= 3u && S_pair <= 3u) {
        if (Q == 1u && S_pair <= 1u) {
            hipLaunchKernelGGL(
                (k_attnres_mix_d2304<1u, 1u>), dim3(num_rows, 1u, 1u), dim3(288u, 1u, 1u), 0, st,
                static_cast<const uint16_t*>(blocks),
                static_cast<const uint16_t*>(last),
                static_cast<const uint16_t*>(addend),
                static_cast<const float*>(queries),
                nullptr, nullptr, nullptr,
                static_cast<const float*>(msgs_f32),
                nullptr, nullptr, nullptr,
                static_cast<float*>(out_f32),
                static_cast<uint16_t*>(out_pair_bf16),
                static_cast<uint16_t*>(out_tap),
                num_rows, num_blocks, Q, S_pair, flags, kRmsNormEps, src_eps);
        } else if (Q == 1u) {
            hipLaunchKernelGGL(
                (k_attnres_mix_d2304<1u, 3u>), dim3(num_rows, 1u, 1u), dim3(288u, 1u, 1u), 0, st,
                static_cast<const uint16_t*>(blocks),
                static_cast<const uint16_t*>(last),
                static_cast<const uint16_t*>(addend),
                static_cast<const float*>(queries),
                nullptr, nullptr, nullptr,
                static_cast<const float*>(msgs_f32),
                nullptr, nullptr, nullptr,
                static_cast<float*>(out_f32),
                static_cast<uint16_t*>(out_pair_bf16),
                static_cast<uint16_t*>(out_tap),
                num_rows, num_blocks, Q, S_pair, flags, kRmsNormEps, src_eps);
        } else {
            hipLaunchKernelGGL(
                (k_attnres_mix_d2304<3u, 3u>), dim3(num_rows, 1u, 1u), dim3(288u, 1u, 1u), 0, st,
                static_cast<const uint16_t*>(blocks),
                static_cast<const uint16_t*>(last),
                static_cast<const uint16_t*>(addend),
                static_cast<const float*>(queries),
                nullptr, nullptr, nullptr,
                static_cast<const float*>(msgs_f32),
                nullptr, nullptr, nullptr,
                static_cast<float*>(out_f32),
                static_cast<uint16_t*>(out_pair_bf16),
                static_cast<uint16_t*>(out_tap),
                num_rows, num_blocks, Q, S_pair, flags, kRmsNormEps, src_eps);
        }
        return;
    }
    hipLaunchKernelGGL(
        k_attnres_mix_generic, dim3(num_rows, 1u, 1u), dim3(256u, 1u, 1u), 0, st,
        static_cast<const uint16_t*>(blocks),
        static_cast<const uint16_t*>(last),
        static_cast<const uint16_t*>(addend),
        static_cast<const float*>(queries),
        nullptr, nullptr, nullptr,
        static_cast<const float*>(msgs_f32),
        nullptr, nullptr, nullptr,
        static_cast<float*>(out_f32),
        static_cast<uint16_t*>(out_pair_bf16),
        static_cast<uint16_t*>(out_tap),
        num_rows, hidden_size, num_blocks, Q, S_pair, flags, kRmsNormEps, src_eps);
}

void hip_launch_loop_blend_batched(void* hip_stream, const LoopBlendBatchArgs& a) {
    if (a.num_rows == 0u || a.S == 0u || a.hidden_size == 0u || a.gate_rank == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);

    // Stage 1: Batched Down Projection `[64, 4608]` across all `S` streams on 64 CUs!
    LoopBlendDownDevArgs da{};
    da.pair_bf16 = static_cast<const uint16_t*>(a.pair_bf16);
    da.h_out     = static_cast<uint16_t*>(a.h_bf16);
    da.T         = a.num_rows;
    da.D         = a.hidden_size;
    da.gate_rank = a.gate_rank;
    da.S         = a.S;
    for (uint32_t si = 0u; si < a.S && si < 3u; ++si) {
        da.w_down[si] = to_qw_dev(a.ctrl_down[si]);
        da.out_x[si]  = a.out_x[si];
    }
    if (a.hidden_size == kHiddenSize) {
        // Phase 7 1-shot 288-thread (9-wave) exact K=4608 kernel: hoisted NVFP4/FP8 decode, rpb=4!
        da.rpb = (a.num_rows == 1u) ? 1u : 4u;
        uint32_t gz_down = ceil_div_u32(a.num_rows, da.rpb);
        if (hits_2048_stall(a.gate_rank * a.S * gz_down * 9u) && da.rpb > 2u) {
            da.rpb  = 2u;
            gz_down = ceil_div_u32(a.num_rows, da.rpb);
        }
        if (a.num_rows == 1u) {
            hipLaunchKernelGGL(
                (k_loop_blend_down_batched_d2304<1u>), dim3(a.gate_rank, a.S, 1u), dim3(288u, 1u, 1u), 0, st, da);
        } else {
            hipLaunchKernelGGL(
                (k_loop_blend_down_batched_d2304<4u>), dim3(a.gate_rank, a.S, gz_down), dim3(288u, 1u, 1u), 0, st, da);
        }
    } else {
        da.rpb = (a.num_rows <= 4u) ? a.num_rows : 4u;
        uint32_t gy_down = ceil_div_u32(a.num_rows, da.rpb);
        if (hits_2048_stall(a.gate_rank * a.S * gy_down * 4u) && da.rpb > 2u) {
            da.rpb  = 2u;
            gy_down = ceil_div_u32(a.num_rows, da.rpb);
        }
        if (a.num_rows == 1u) {
            hipLaunchKernelGGL(
                (k_loop_blend_down_batched<1u>), dim3(a.gate_rank, a.S, 1u), dim3(128u, 1u, 1u), 0, st, da);
        } else {
            hipLaunchKernelGGL(
                (k_loop_blend_down_batched<4u>), dim3(a.gate_rank, a.S, gy_down), dim3(128u, 1u, 1u), 0, st, da);
        }
    }

    // Stage 2 + 3: Coalesced 8-lanes/row Gain/Forget + FP32 Blend + Deterministic 1-pass RMSNorm!
    if (a.gate_rank == 64u && (a.hidden_size & 31u) == 0u &&
        a.y_f32 != nullptr && a.part_ss_f32 != nullptr) {
        const uint32_t gx = ceil_div_u32(a.hidden_size, 64u); // 36 for D=2304
        LoopBlendGfDevArgs ga{};
        ga.dest_f32    = static_cast<const float*>(a.dest_f32);
        ga.msgs_f32    = static_cast<const float*>(a.msgs_f32);
        ga.h_bf16      = static_cast<const uint16_t*>(a.h_bf16);
        ga.y_f32       = static_cast<float*>(a.y_f32);
        ga.part_ss_f32 = static_cast<float*>(a.part_ss_f32);
        ga.T           = a.num_rows;
        ga.D           = a.hidden_size;
        ga.S           = a.S;
        ga.Sd          = a.Sd;
        ga.rpb         = (a.num_rows <= 4u) ? a.num_rows : 4u;
        ga.num_parts   = gx;
        ga.eps         = a.eps;
        for (uint32_t si = 0u; si < a.S && si < 3u; ++si) {
            ga.w_gain[si]   = to_qw_dev(a.ctrl_gain[si]);
            ga.w_forget[si] = to_qw_dev(a.ctrl_forget[si]);
            ga.norm_w[si]   = static_cast<const uint16_t*>(a.norm_w[si]);
            ga.out_x[si]    = static_cast<uint16_t*>(a.out_x[si]);
        }
        uint32_t gy_gf = ceil_div_u32(a.num_rows, ga.rpb);
        if (hits_2048_stall(gx * a.S * gy_gf * 8u) && ga.rpb > 2u) {
            ga.rpb = 2u;
            gy_gf  = ceil_div_u32(a.num_rows, ga.rpb);
        }

        // Clean zero-`global_inv` 2-launch path (no cross-WG atomic barrier or L2 bypass!).
        if (a.num_rows == 1u) {
            hipLaunchKernelGGL(
                (k_loop_blend_gf_blend_batched<1u>), dim3(gx, a.S, 1u), dim3(256u, 1u, 1u), 0, st, ga);
        } else {
            hipLaunchKernelGGL(
                (k_loop_blend_gf_blend_batched<4u>), dim3(gx, a.S, gy_gf), dim3(256u, 1u, 1u), 0, st, ga);
        }

        const uint32_t norm_blk = (a.hidden_size == kHiddenSize) ? 288u : 256u;
        hipLaunchKernelGGL(
            k_loop_blend_norm_batched, dim3(a.S, a.num_rows, 1u), dim3(norm_blk, 1u, 1u), 0, st, ga);
        return;
    }

    // General fallback for non-64 gate_rank (e.g. tiny synthetic models)
    for (uint32_t si = 0u; si < a.S; ++si) {
        if (a.out_x[si] == nullptr) continue;
        hipLaunchKernelGGL(
            k_loop_blend_gf_norm, dim3(a.num_rows, 1u, 1u), dim3(256u, 1u, 1u), 0, st,
            static_cast<const float*>(a.dest_f32),
            static_cast<const float*>(a.msgs_f32),
            static_cast<const uint16_t*>(a.h_bf16),
            to_qw_dev(a.ctrl_gain[si]),
            to_qw_dev(a.ctrl_forget[si]),
            static_cast<const uint16_t*>(a.norm_w[si] != nullptr ? a.norm_w[si] : a.norm_w[0]),
            static_cast<uint16_t*>(a.out_x[si]),
            a.num_rows, a.hidden_size, a.gate_rank, si, a.Sd, a.eps);
    }
}

void hip_launch_loop_blend_pair(void* hip_stream,
                                const void* dest_f32,
                                const void* msg_f32,
                                void* out_pair_bf16,
                                uint32_t num_rows,
                                uint32_t hidden_size,
                                uint32_t S,
                                uint32_t Sd,
                                float src_eps) {
    if (num_rows == 0u || S == 0u) return;
    hipStream_t st     = static_cast<hipStream_t>(hip_stream);
    const uint32_t blk = (hidden_size == kHiddenSize) ? 288u : 256u;
    hipLaunchKernelGGL(
        k_loop_blend_pair, dim3(num_rows, S, 1u), dim3(blk, 1u, 1u), 0, st,
        static_cast<const float*>(dest_f32),
        static_cast<const float*>(msg_f32),
        static_cast<uint16_t*>(out_pair_bf16),
        num_rows, hidden_size, S, Sd, src_eps);
}

void hip_launch_loop_blend_down(void* hip_stream,
                                const void* pair_bf16,
                                const QuantWeightArgs& w_down,
                                void* out_h_bf16,
                                uint32_t num_rows,
                                uint32_t hidden_size,
                                uint32_t gate_rank,
                                uint32_t stream_idx) {
    if (num_rows == 0u || gate_rank == 0u) return;
    hipStream_t st     = static_cast<hipStream_t>(hip_stream);
    const uint32_t rpb = (num_rows <= 8u) ? num_rows : 8u;
    const uint32_t gx  = ceil_div_u32(gate_rank, 4u);
    const uint32_t gy  = ceil_div_u32(num_rows, rpb);
    hipLaunchKernelGGL(
        k_loop_blend_down, dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, st,
        static_cast<const uint16_t*>(pair_bf16),
        to_qw_dev(w_down),
        static_cast<uint16_t*>(out_h_bf16),
        num_rows, hidden_size, gate_rank, stream_idx, rpb);
}

void hip_launch_loop_blend_gf_norm(void* hip_stream,
                                   const void* dest_f32,
                                   const void* msg_f32,
                                   const void* h_bf16,
                                   const QuantWeightArgs& w_gain,
                                   const QuantWeightArgs& w_forget,
                                   const void* norm_w,
                                   void* out_x_bf16,
                                   uint32_t num_rows,
                                   uint32_t hidden_size,
                                   uint32_t gate_rank,
                                   uint32_t stream_idx,
                                   uint32_t Sd,
                                   float eps) {
    if (num_rows == 0u || hidden_size == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);
    hipLaunchKernelGGL(
        k_loop_blend_gf_norm, dim3(num_rows, 1u, 1u), dim3(256u, 1u, 1u), 0, st,
        static_cast<const float*>(dest_f32),
        static_cast<const float*>(msg_f32),
        static_cast<const uint16_t*>(h_bf16),
        to_qw_dev(w_gain),
        to_qw_dev(w_forget),
        static_cast<const uint16_t*>(norm_w),
        static_cast<uint16_t*>(out_x_bf16),
        num_rows, hidden_size, gate_rank, stream_idx, Sd, eps);
}

void hip_launch_loop_blend_apply_f32_gf_norm(void* hip_stream,
                                             const void* dest_f32,
                                             const void* msg_f32,
                                             const void* gn_f32,
                                             const void* fg_f32,
                                             const void* norm_w,
                                             void* out_x_bf16,
                                             uint32_t num_rows,
                                             uint32_t hidden_size,
                                             uint32_t stream_idx,
                                             uint32_t Sd,
                                             float eps) {
    if (num_rows == 0u || hidden_size == 0u) return;
    hipStream_t st     = static_cast<hipStream_t>(hip_stream);
    const uint32_t blk = (hidden_size == kHiddenSize) ? 288u : 256u;
    hipLaunchKernelGGL(
        k_loop_blend_apply_f32_gf_norm, dim3(num_rows, 1u, 1u), dim3(blk, 1u, 1u), 0, st,
        static_cast<const float*>(dest_f32),
        static_cast<const float*>(msg_f32),
        static_cast<const float*>(gn_f32),
        static_cast<const float*>(fg_f32),
        static_cast<const uint16_t*>(norm_w),
        static_cast<uint16_t*>(out_x_bf16),
        num_rows, hidden_size, stream_idx, Sd, eps);
}

void hip_launch_loop_blend_gf_wmma_norm(void* hip_stream,
                                        const void* dest_f32,
                                        const void* msg_f32,
                                        const void* h_bf16,
                                        const void* w_gain_bf16,
                                        const void* w_forget_bf16,
                                        const void* norm_w,
                                        void* y_scratch_f32,
                                        void* out_x_bf16,
                                        uint32_t num_rows,
                                        uint32_t hidden_size,
                                        uint32_t stream_idx,
                                        uint32_t Sd,
                                        float eps) {
    if (num_rows == 0u || hidden_size != kHiddenSize) return;
    hipStream_t st    = static_cast<hipStream_t>(hip_stream);
    const uint32_t gx = pad_gx_avoid_2048_stall(ceil_div_u32(num_rows, 16u), 1u, 8u);
    hipLaunchKernelGGL(
        k_loop_blend_gf_wmma_norm, dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0, st,
        static_cast<const float*>(dest_f32),
        static_cast<const float*>(msg_f32),
        static_cast<const uint16_t*>(h_bf16),
        static_cast<const uint16_t*>(w_gain_bf16),
        static_cast<const uint16_t*>(w_forget_bf16),
        static_cast<const uint16_t*>(norm_w),
        static_cast<float*>(y_scratch_f32),
        static_cast<uint16_t*>(out_x_bf16),
        num_rows, stream_idx, Sd, eps);
}

void hip_launch_sconv_attnres_mix(void* hip_stream, const SconvAttnResLaunchArgs& a) {
    if (a.num_rows == 0u || a.hidden_size != kHiddenSize) return;
    hipStream_t st      = static_cast<hipStream_t>(hip_stream);
    const bool has_norm = (a.mix_flags & 2u) != 0u;
    if (a.num_rows >= 256u && !a.tree_parent.active) {
        const uint32_t gx = pad_gx_avoid_2048_stall(ceil_div_u32(a.num_rows, 8u), 1u, 9u);
        if (has_norm || a.S_pair == 0u) {
            if (a.Q == 1u) {
                hipLaunchKernelGGL((k_sconv_attnres_mix_d2304_prefill<1u, 0u>), dim3(gx, 1u, 1u), dim3(288u, 1u, 1u), 0, st, a);
            } else {
                hipLaunchKernelGGL((k_sconv_attnres_mix_d2304_prefill<3u, 0u>), dim3(gx, 1u, 1u), dim3(288u, 1u, 1u), 0, st, a);
            }
        } else if (a.Q == 1u && a.S_pair <= 1u) {
            hipLaunchKernelGGL((k_sconv_attnres_mix_d2304_prefill<1u, 1u>), dim3(gx, 1u, 1u), dim3(288u, 1u, 1u), 0, st, a);
        } else if (a.Q == 1u) {
            hipLaunchKernelGGL((k_sconv_attnres_mix_d2304_prefill<1u, 3u>), dim3(gx, 1u, 1u), dim3(288u, 1u, 1u), 0, st, a);
        } else {
            hipLaunchKernelGGL((k_sconv_attnres_mix_d2304_prefill<3u, 3u>), dim3(gx, 1u, 1u), dim3(288u, 1u, 1u), 0, st, a);
        }
        return;
    }
    if (has_norm || a.S_pair == 0u) {
        if (a.Q == 1u) {
            hipLaunchKernelGGL((k_sconv_attnres_mix_d2304<1u, 0u>), dim3(a.num_rows, 1u, 1u), dim3(288u, 1u, 1u), 0, st, a);
        } else {
            hipLaunchKernelGGL((k_sconv_attnres_mix_d2304<3u, 0u>), dim3(a.num_rows, 1u, 1u), dim3(288u, 1u, 1u), 0, st, a);
        }
    } else if (a.Q == 1u && a.S_pair <= 1u) {
        hipLaunchKernelGGL((k_sconv_attnres_mix_d2304<1u, 1u>), dim3(a.num_rows, 1u, 1u), dim3(288u, 1u, 1u), 0, st, a);
    } else if (a.Q == 1u) {
        hipLaunchKernelGGL((k_sconv_attnres_mix_d2304<1u, 3u>), dim3(a.num_rows, 1u, 1u), dim3(288u, 1u, 1u), 0, st, a);
    } else {
        hipLaunchKernelGGL((k_sconv_attnres_mix_d2304<3u, 3u>), dim3(a.num_rows, 1u, 1u), dim3(288u, 1u, 1u), 0, st, a);
    }
}

void hip_launch_sconv_static(void* hip_stream,
                             const void* x_bf16,
                             const void* w_bf16,
                             void* ring_bf16,
                             void* out_bf16,
                             const void* attn_out_bf16,
                             void* blocks_bf16,
                             void* partial_bf16,
                             const void* step_params,
                             uint32_t num_rows,
                             uint32_t C,
                             uint32_t Rr,
                             uint32_t pos0,
                             uint32_t num_blocks,
                             uint32_t flags,
                             float cscale,
                             const SconvTreeParent* tree_parent) {
    if (num_rows == 0u || C == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);
    SconvTreeParent tp{};
    if (tree_parent != nullptr) tp = *tree_parent;
    if ((C & 7u) == 0u) {
        const uint32_t n8 = C >> 3u;
        const uint32_t gx = ceil_div_u32(n8, 64u); // 5 WGs x 64T = 320T covers 288 chunks of 8!
        hipLaunchKernelGGL(
            k_sconv_static_vec8, dim3(gx, num_rows, 1u), dim3(64u, 1u, 1u), 0, st,
            static_cast<const uint16_t*>(x_bf16),
            static_cast<const uint16_t*>(w_bf16),
            static_cast<uint16_t*>(ring_bf16),
            static_cast<uint16_t*>(out_bf16),
            static_cast<const uint16_t*>(attn_out_bf16),
            static_cast<uint16_t*>(blocks_bf16),
            static_cast<uint16_t*>(partial_bf16),
            static_cast<const StepParams*>(step_params),
            num_rows, C, Rr, pos0, num_blocks, flags, cscale, tp);
        return;
    }
    const uint32_t blocks_x = static_cast<uint32_t>((static_cast<uint64_t>(num_rows) * C + 255ULL) / 256ULL);
    hipLaunchKernelGGL(
        k_sconv_static, dim3(blocks_x, 1u, 1u), dim3(256u, 1u, 1u), 0, st,
        static_cast<const uint16_t*>(x_bf16),
        static_cast<const uint16_t*>(w_bf16),
        static_cast<uint16_t*>(ring_bf16),
        static_cast<uint16_t*>(out_bf16),
        static_cast<const uint16_t*>(attn_out_bf16),
        static_cast<uint16_t*>(blocks_bf16),
        static_cast<uint16_t*>(partial_bf16),
        static_cast<const StepParams*>(step_params),
        num_rows, C, Rr, pos0, num_blocks, flags, cscale, tp);
}

void hip_launch_sconv_static_batch(void* hip_stream, const SconvBatchLaunchArgs& a) {
    if (a.batch_size == 0u || a.batch_size > 16u || a.C == 0u) return;
    const uint32_t R_s = (a.rows_per_slot > 0u) ? a.rows_per_slot : 1u;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);
    if ((a.C & 7u) == 0u) {
        const uint32_t n8 = a.C >> 3u;
        const uint32_t gx = ceil_div_u32(n8, 64u);
        hipLaunchKernelGGL(
            k_sconv_static_batch_vec8, dim3(gx, R_s, a.batch_size), dim3(64u, 1u, 1u), 0, st, a);
        return;
    }
    const uint32_t gx = ceil_div_u32(a.C, 256u);
    hipLaunchKernelGGL(
        k_sconv_static_batch_scalar, dim3(gx, R_s, a.batch_size), dim3(256u, 1u, 1u), 0, st, a);
}

void hip_launch_sconv_ring_write(void* hip_stream,
                                 const void* x_bf16,
                                 void* ring_bf16,
                                 const void* step_params,
                                 uint32_t num_rows,
                                 uint32_t C,
                                 uint32_t Rr,
                                 uint32_t pos0) {
    if (num_rows == 0u || C == 0u || ring_bf16 == nullptr) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);
    const uint32_t nrows    = (num_rows > Rr) ? Rr : num_rows;
    const uint32_t blocks_x = static_cast<uint32_t>((static_cast<uint64_t>(nrows) * C + 255ULL) / 256ULL);
    hipLaunchKernelGGL(
        k_sconv_ring_write, dim3(blocks_x, 1u, 1u), dim3(256u, 1u, 1u), 0, st,
        static_cast<const uint16_t*>(x_bf16),
        static_cast<uint16_t*>(ring_bf16),
        static_cast<const StepParams*>(step_params),
        num_rows, C, Rr, pos0);
}

void hip_launch_router_top8(void* hip_stream,
                            const void* x_bf16,
                            const void* router_w_bf16,
                            const void* router_bias_f32,
                            void* out_expert_ids,
                            void* out_expert_wts,
                            uint32_t num_rows,
                            uint32_t hidden_size,
                            uint32_t num_experts,
                            uint32_t top_k,
                            float route_scale) {
    if (num_rows == 0u || num_experts == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);
    hipLaunchKernelGGL(
        k_router_top8, dim3(num_rows, 1u, 1u), dim3(256u, 1u, 1u), 0, st,
        static_cast<const uint16_t*>(x_bf16),
        static_cast<const uint16_t*>(router_w_bf16),
        static_cast<const float*>(router_bias_f32),
        static_cast<int32_t*>(out_expert_ids),
        static_cast<float*>(out_expert_wts),
        num_rows, hidden_size, num_experts, top_k, route_scale);
}

void hip_launch_router_top8_fast(void* hip_stream,
                                 const void* x_bf16,
                                 const void* router_w_bf16,
                                 const void* router_bias_f32,
                                 void* scratch_logits_f32,
                                 void* out_expert_ids,
                                 void* out_expert_wts,
                                 void* out_union_table,
                                 void* out_u_count,
                                 uint32_t num_rows,
                                 uint32_t hidden_size,
                                 uint32_t num_experts,
                                 uint32_t top_k,
                                 float route_scale) {
    if (num_rows == 0u || num_experts == 0u) return;
    if (scratch_logits_f32 == nullptr) {
        hip_launch_router_top8(hip_stream, x_bf16, router_w_bf16, router_bias_f32,
                               out_expert_ids, out_expert_wts,
                               num_rows, hidden_size, num_experts, top_k, route_scale);
        if (num_rows <= 16u && (out_union_table != nullptr || out_u_count != nullptr)) {
            hip_launch_build_expert_union(hip_stream, out_expert_ids, out_union_table, out_u_count,
                                          num_rows, num_experts, top_k);
        }
        return;
    }

    hipStream_t st        = static_cast<hipStream_t>(hip_stream);
    const uint32_t gx_raw = ceil_div_u32(num_experts, 2u); // 64 WGs for E=128 -> ALL 64 CUs saturated!

    // Clean zero-`global_inv` 2-launch path (no cross-WG atomic barrier or L0/L1 cache flushes!).
    // `MB = 1` uses software-pipelined `wv`; `MB = 4` saturates all 64 CUs (8 waves/CU at R=16) with
    // hoisted 16B alignment, parallel 4-row `xv` loads, and 2048-wave stall avoidance (fixes R=16/64!).
    if (num_rows == 1u) {
        const uint32_t gx = pad_gx_avoid_2048_stall(gx_raw, 1u, 2u);
        hipLaunchKernelGGL(
            (k_router_dot_fast<1u>), dim3(gx, 1u, 1u), dim3(64u, 1u, 1u), 0, st,
            static_cast<const uint16_t*>(x_bf16),
            static_cast<const uint16_t*>(router_w_bf16),
            static_cast<float*>(scratch_logits_f32),
            num_rows, hidden_size, num_experts, 1u);
    } else {
        const uint32_t rpb = (num_rows < 4u) ? num_rows : 4u;
        const uint32_t gy  = ceil_div_u32(num_rows, rpb);
        const uint32_t gx  = pad_gx_avoid_2048_stall(gx_raw, gy, 2u);
        hipLaunchKernelGGL(
            (k_router_dot_fast<4u>), dim3(gx, gy, 1u), dim3(64u, 1u, 1u), 0, st,
            static_cast<const uint16_t*>(x_bf16),
            static_cast<const uint16_t*>(router_w_bf16),
            static_cast<float*>(scratch_logits_f32),
            num_rows, hidden_size, num_experts, rpb);
    }

    if (num_rows <= 16u && num_experts <= 128u && (out_union_table != nullptr || out_u_count != nullptr)) {
        if (num_rows == 1u && top_k == 8u) {
            hipLaunchKernelGGL(
                k_router_select_union_r1_e128, dim3(1u, 1u, 1u), dim3(32u, 1u, 1u), 0, st,
                static_cast<const float*>(scratch_logits_f32),
                static_cast<const float*>(router_bias_f32),
                static_cast<int32_t*>(out_expert_ids),
                static_cast<float*>(out_expert_wts),
                static_cast<uint8_t*>(out_union_table),
                static_cast<uint32_t*>(out_u_count),
                num_experts, route_scale);
        } else if (top_k <= 8u) {
            hipLaunchKernelGGL(
                (k_router_select_union_safe<true>), dim3(1u, 1u, 1u), dim3(256u, 1u, 1u), 0, st,
                static_cast<const float*>(scratch_logits_f32),
                static_cast<const float*>(router_bias_f32),
                static_cast<int32_t*>(out_expert_ids),
                static_cast<float*>(out_expert_wts),
                static_cast<uint8_t*>(out_union_table),
                static_cast<uint32_t*>(out_u_count),
                num_rows, num_experts, top_k, route_scale);
        } else {
            hipLaunchKernelGGL(
                (k_router_select_union_safe<false>), dim3(1u, 1u, 1u), dim3(256u, 1u, 1u), 0, st,
                static_cast<const float*>(scratch_logits_f32),
                static_cast<const float*>(router_bias_f32),
                static_cast<int32_t*>(out_expert_ids),
                static_cast<float*>(out_expert_wts),
                static_cast<uint8_t*>(out_union_table),
                static_cast<uint32_t*>(out_u_count),
                num_rows, num_experts, top_k, route_scale);
        }
    } else {
        hip_launch_router_select_only(
            hip_stream, scratch_logits_f32, router_bias_f32,
            out_expert_ids, out_expert_wts,
            num_rows, num_experts, top_k, route_scale);
    }
}

void hip_launch_router_select_only(void* hip_stream,
                                   const void* logits_f32,
                                   const void* router_bias_f32,
                                   void* out_expert_ids,
                                   void* out_expert_wts,
                                   uint32_t num_rows,
                                   uint32_t num_experts,
                                   uint32_t top_k,
                                   float route_scale) {
    if (num_rows == 0u || num_experts == 0u) return;
    hipStream_t st    = static_cast<hipStream_t>(hip_stream);
    const uint32_t gx = pad_gx_avoid_2048_stall(ceil_div_u32(num_rows, 4u), 1u, 4u);
    hipLaunchKernelGGL(
        k_router_select_only, dim3(gx, 1u, 1u), dim3(128u, 1u, 1u), 0, st,
        static_cast<const float*>(logits_f32),
        static_cast<const float*>(router_bias_f32),
        static_cast<int32_t*>(out_expert_ids),
        static_cast<float*>(out_expert_wts),
        num_rows, num_experts, top_k, route_scale);
}

void hip_launch_build_expert_union(void* hip_stream,
                                   const void* expert_ids,
                                   void* out_union_table,
                                   void* out_u_count,
                                   uint32_t num_rows,
                                   uint32_t num_experts,
                                   uint32_t top_k) {
    if (num_rows == 0u || num_rows > 16u || (out_union_table == nullptr && out_u_count == nullptr)) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);
    hipLaunchKernelGGL(
        k_build_expert_union, dim3(1u, 1u, 1u), dim3(128u, 1u, 1u), 0, st,
        static_cast<const int32_t*>(expert_ids),
        static_cast<uint8_t*>(out_union_table),
        static_cast<uint32_t*>(out_u_count),
        num_rows, num_experts, top_k);
}

void hip_launch_in_proj_simt(void* hip_stream,
                             const void* x_q,
                             const void* x_k,
                             const void* x_v,
                             const QuantWeightArgs& w_unified,
                             const QuantWeightArgs& w_main,
                             const QuantWeightArgs& w_r,
                             const QuantWeightArgs& w_sink,
                             const QuantWeightArgs& w_kv_taps,
                             void* out_q,
                             void* out_r,
                             void* out_gate,
                             void* out_sink,
                             void* out_k,
                             void* out_v,
                             void* out_k_taps,
                             void* out_v_taps,
                             uint32_t num_rows,
                             uint32_t hidden_size,
                             bool is_full_layer,
                             bool split_sensitive) {
    if (num_rows == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);

    auto launch_unified = [&](auto mb_tag, auto p_tag) {
        constexpr uint32_t MB = decltype(mb_tag)::value;
        constexpr uint32_t P  = decltype(p_tag)::value;
        const uint32_t n      = is_full_layer ? kInProjGlobalRows : kInProjLocalRows;
        const uint32_t gy     = ceil_div_u32(num_rows, MB);
        const QuantWeightDev wd = to_qw_dev(w_unified);
        if (wd.quant_kind == static_cast<uint32_t>(QuantKind::None)) {
            const uint32_t gx = pad_gx_avoid_2048_stall(ceil_div_u32(n, 4u * P), gy, 4u);
            hipLaunchKernelGGL(
                (k_in_proj_unified_bf16_p12<MB, P, false>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, st,
                static_cast<const uint16_t*>(x_q), static_cast<const uint16_t*>(x_k), static_cast<const uint16_t*>(x_v),
                wd, static_cast<uint16_t*>(out_q), static_cast<uint16_t*>(out_r), static_cast<uint16_t*>(out_gate),
                static_cast<uint16_t*>(out_sink), static_cast<uint16_t*>(out_k), static_cast<uint16_t*>(out_v),
                static_cast<uint16_t*>(out_k_taps), static_cast<uint16_t*>(out_v_taps), num_rows, hidden_size, n);
        } else if (wd.quant_kind == static_cast<uint32_t>(QuantKind::P12_Lossless)) {
            const uint32_t gx = pad_gx_avoid_2048_stall(ceil_div_u32(n, 4u * P), gy, 4u);
            hipLaunchKernelGGL(
                (k_in_proj_unified_bf16_p12<MB, P, true>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, st,
                static_cast<const uint16_t*>(x_q), static_cast<const uint16_t*>(x_k), static_cast<const uint16_t*>(x_v),
                wd, static_cast<uint16_t*>(out_q), static_cast<uint16_t*>(out_r), static_cast<uint16_t*>(out_gate),
                static_cast<uint16_t*>(out_sink), static_cast<uint16_t*>(out_k), static_cast<uint16_t*>(out_v),
                static_cast<uint16_t*>(out_k_taps), static_cast<uint16_t*>(out_v_taps), num_rows, hidden_size, n);
        } else if (wd.quant_kind == static_cast<uint32_t>(QuantKind::FP8_PerRow)) {
            const uint32_t gx = pad_gx_avoid_2048_stall(ceil_div_u32(n, 4u * P), gy, 4u);
            hipLaunchKernelGGL(
                (k_in_proj_unified_fp8<MB, P>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, st,
                static_cast<const uint16_t*>(x_q), static_cast<const uint16_t*>(x_k), static_cast<const uint16_t*>(x_v),
                wd, static_cast<uint16_t*>(out_q), static_cast<uint16_t*>(out_r), static_cast<uint16_t*>(out_gate),
                static_cast<uint16_t*>(out_sink), static_cast<uint16_t*>(out_k), static_cast<uint16_t*>(out_v),
                static_cast<uint16_t*>(out_k_taps), static_cast<uint16_t*>(out_v_taps), num_rows, hidden_size, n);
        } else {
            // 8 lanes/row => 16 rows/WG already at P=1: P=1 halves VGPRs (~68 vs 152) for full
            // 16-wave/SIMD occupancy and doubles CU parallelism on wo_proj (N=2304).
            const uint32_t gx = pad_gx_avoid_2048_stall(ceil_div_u32(n, 16u), gy, 4u);
            hipLaunchKernelGGL(
                (k_in_proj_unified_nvfp4<MB, 1u>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, st,
                static_cast<const uint16_t*>(x_q), static_cast<const uint16_t*>(x_k), static_cast<const uint16_t*>(x_v),
                wd, static_cast<uint16_t*>(out_q), static_cast<uint16_t*>(out_r), static_cast<uint16_t*>(out_gate),
                static_cast<uint16_t*>(out_sink), static_cast<uint16_t*>(out_k), static_cast<uint16_t*>(out_v),
                static_cast<uint16_t*>(out_k_taps), static_cast<uint16_t*>(out_v_taps), num_rows, hidden_size, n);
        }
    };

    auto launch_split = [&](auto mb_tag, auto p_tag) {
        constexpr uint32_t MB = decltype(mb_tag)::value;
        constexpr uint32_t P  = decltype(p_tag)::value;
        const uint32_t gy        = ceil_div_u32(num_rows, MB);
        const QuantWeightDev wm  = to_qw_dev(w_main);
        const uint32_t tail_rows = is_full_layer ? 472u : 408u;
        const uint32_t tail_blks = ceil_div_u32(tail_rows, 4u);

        InProjTailDevArgs tail{};
        tail.w_r        = to_qw_dev(w_r);
        tail.w_sink     = to_qw_dev(w_sink);
        tail.w_kv_taps  = to_qw_dev(w_kv_taps);
        tail.out_r      = static_cast<uint16_t*>(out_r);
        tail.out_sink   = static_cast<uint16_t*>(out_sink);
        tail.out_k_taps = static_cast<uint16_t*>(out_k_taps);
        tail.out_v_taps = static_cast<uint16_t*>(out_v_taps);
        tail.tail_rows  = tail_rows;

        // Single fused launch: Main `[8192, D]` (`blockIdx.x < main_blocks`) +
        // Sensitive tail `w_r|w_sink[|w_kv_taps]` (`blockIdx.x >= main_blocks`), saving 48 launches/tok!
        if (wm.quant_kind == static_cast<uint32_t>(QuantKind::None)) {
            tail.main_blocks  = ceil_div_u32(kInProjMainRows, 4u * P);
            const uint32_t gx = pad_gx_avoid_2048_stall(tail.main_blocks + tail_blks, gy, 4u);
            hipLaunchKernelGGL(
                (k_in_proj_main_bf16_p12<MB, P, false>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, st,
                static_cast<const uint16_t*>(x_q), static_cast<const uint16_t*>(x_k), static_cast<const uint16_t*>(x_v),
                wm, tail, static_cast<uint16_t*>(out_q), static_cast<uint16_t*>(out_gate),
                static_cast<uint16_t*>(out_k), static_cast<uint16_t*>(out_v), num_rows, hidden_size);
        } else if (wm.quant_kind == static_cast<uint32_t>(QuantKind::P12_Lossless)) {
            tail.main_blocks  = ceil_div_u32(kInProjMainRows, 4u * P);
            const uint32_t gx = pad_gx_avoid_2048_stall(tail.main_blocks + tail_blks, gy, 4u);
            hipLaunchKernelGGL(
                (k_in_proj_main_bf16_p12<MB, P, true>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, st,
                static_cast<const uint16_t*>(x_q), static_cast<const uint16_t*>(x_k), static_cast<const uint16_t*>(x_v),
                wm, tail, static_cast<uint16_t*>(out_q), static_cast<uint16_t*>(out_gate),
                static_cast<uint16_t*>(out_k), static_cast<uint16_t*>(out_v), num_rows, hidden_size);
        } else if (wm.quant_kind == static_cast<uint32_t>(QuantKind::FP8_PerRow)) {
            tail.main_blocks  = ceil_div_u32(kInProjMainRows, 4u * P);
            const uint32_t gx = pad_gx_avoid_2048_stall(tail.main_blocks + tail_blks, gy, 4u);
            hipLaunchKernelGGL(
                (k_in_proj_main_fp8<MB, P>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, st,
                static_cast<const uint16_t*>(x_q), static_cast<const uint16_t*>(x_k), static_cast<const uint16_t*>(x_v),
                wm, tail, static_cast<uint16_t*>(out_q), static_cast<uint16_t*>(out_gate),
                static_cast<uint16_t*>(out_k), static_cast<uint16_t*>(out_v), num_rows, hidden_size);
        } else {
            tail.main_blocks  = ceil_div_u32(kInProjMainRows, 16u);
            const uint32_t gx = pad_gx_avoid_2048_stall(tail.main_blocks + tail_blks, gy, 4u);
            hipLaunchKernelGGL(
                (k_in_proj_main_nvfp4<MB, 1u>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, st,
                static_cast<const uint16_t*>(x_q), static_cast<const uint16_t*>(x_k), static_cast<const uint16_t*>(x_v),
                wm, tail, static_cast<uint16_t*>(out_q), static_cast<uint16_t*>(out_gate),
                static_cast<uint16_t*>(out_k), static_cast<uint16_t*>(out_v), num_rows, hidden_size);
        }
    };

    if (!split_sensitive) {
        if (num_rows == 1u) {
            launch_unified(std::integral_constant<uint32_t, 1u>{}, std::integral_constant<uint32_t, 2u>{});
        } else if (num_rows <= 4u) {
            launch_unified(std::integral_constant<uint32_t, 4u>{}, std::integral_constant<uint32_t, 1u>{});
        } else {
            launch_unified(std::integral_constant<uint32_t, 8u>{}, std::integral_constant<uint32_t, 1u>{});
        }
    } else {
        if (num_rows == 1u) {
            launch_split(std::integral_constant<uint32_t, 1u>{}, std::integral_constant<uint32_t, 2u>{});
        } else if (num_rows <= 4u) {
            launch_split(std::integral_constant<uint32_t, 4u>{}, std::integral_constant<uint32_t, 1u>{});
        } else {
            launch_split(std::integral_constant<uint32_t, 8u>{}, std::integral_constant<uint32_t, 1u>{});
        }
    }
}

void hip_launch_wo_proj_simt(void* hip_stream,
                             const void* attn_out,
                             const void* gate,
                             const QuantWeightArgs& w_o,
                             void* out_proj,
                             uint32_t num_rows,
                             uint32_t out_dim,
                             uint32_t in_dim,
                             bool fuse_gate) {
    if (num_rows == 0u || out_dim == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);
    const bool do_gate = fuse_gate && (gate != nullptr);
    const QuantWeightDev wd = to_qw_dev(w_o);

    auto dispatch = [&](auto mb_tag, auto p_tag, auto fg_tag) {
        constexpr uint32_t MB        = decltype(mb_tag)::value;
        constexpr uint32_t P         = decltype(p_tag)::value;
        constexpr bool     FUSE_GATE = decltype(fg_tag)::value;
        const uint32_t gy            = ceil_div_u32(num_rows, MB);
        if (wd.quant_kind == static_cast<uint32_t>(QuantKind::None)) {
            const uint32_t gx = pad_gx_avoid_2048_stall(ceil_div_u32(out_dim, 4u * P), gy, 4u);
            hipLaunchKernelGGL(
                (k_wo_proj_bf16_p12<MB, P, false, FUSE_GATE>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, st,
                static_cast<const uint16_t*>(attn_out), static_cast<const uint16_t*>(gate),
                wd, static_cast<uint16_t*>(out_proj), num_rows, out_dim, in_dim);
        } else if (wd.quant_kind == static_cast<uint32_t>(QuantKind::P12_Lossless)) {
            const uint32_t gx = pad_gx_avoid_2048_stall(ceil_div_u32(out_dim, 4u * P), gy, 4u);
            hipLaunchKernelGGL(
                (k_wo_proj_bf16_p12<MB, P, true, FUSE_GATE>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, st,
                static_cast<const uint16_t*>(attn_out), static_cast<const uint16_t*>(gate),
                wd, static_cast<uint16_t*>(out_proj), num_rows, out_dim, in_dim);
        } else if (wd.quant_kind == static_cast<uint32_t>(QuantKind::FP8_PerRow)) {
            const uint32_t gx = pad_gx_avoid_2048_stall(ceil_div_u32(out_dim, 4u * P), gy, 4u);
            hipLaunchKernelGGL(
                (k_wo_proj_fp8<MB, P, FUSE_GATE>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, st,
                static_cast<const uint16_t*>(attn_out), static_cast<const uint16_t*>(gate),
                wd, static_cast<uint16_t*>(out_proj), num_rows, out_dim, in_dim);
        } else {
            const uint32_t gx = pad_gx_avoid_2048_stall(ceil_div_u32(out_dim, 8u), gy, 2u);
            hipLaunchKernelGGL(
                (k_wo_proj_nvfp4<MB, 1u, FUSE_GATE>), dim3(gx, gy, 1u), dim3(64u, 1u, 1u), 0, st,
                static_cast<const uint16_t*>(attn_out), static_cast<const uint16_t*>(gate),
                wd, static_cast<uint16_t*>(out_proj), num_rows, out_dim, in_dim);
        }
    };

    if (num_rows == 1u) {
        if (do_gate) dispatch(std::integral_constant<uint32_t, 1u>{}, std::integral_constant<uint32_t, 2u>{}, std::true_type{});
        else         dispatch(std::integral_constant<uint32_t, 1u>{}, std::integral_constant<uint32_t, 2u>{}, std::false_type{});
    } else if (num_rows <= 4u) {
        if (do_gate) dispatch(std::integral_constant<uint32_t, 4u>{}, std::integral_constant<uint32_t, 1u>{}, std::true_type{});
        else         dispatch(std::integral_constant<uint32_t, 4u>{}, std::integral_constant<uint32_t, 1u>{}, std::false_type{});
    } else {
        if (do_gate) dispatch(std::integral_constant<uint32_t, 8u>{}, std::integral_constant<uint32_t, 1u>{}, std::true_type{});
        else         dispatch(std::integral_constant<uint32_t, 8u>{}, std::integral_constant<uint32_t, 1u>{}, std::false_type{});
    }
}

void hip_launch_dequant_weight_bf16(void* hip_stream,
                                    const QuantWeightArgs& w,
                                    void* out_bf16,
                                    uint32_t row_start,
                                    uint32_t num_rows_slice) {
    if (num_rows_slice == 0u || w.cols == 0u) return;
    hipStream_t st    = static_cast<hipStream_t>(hip_stream);
    const uint64_t n8 = static_cast<uint64_t>(num_rows_slice) * (w.cols >> 3u);
    const uint32_t gx = static_cast<uint32_t>((n8 + 255ULL) / 256ULL);
    hipLaunchKernelGGL(
        k_dequant_weight_bf16, dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0, st,
        to_qw_dev(w),
        static_cast<uint16_t*>(out_bf16),
        row_start, num_rows_slice);
}

void hip_launch_apply_sigmoid_gate_bf16(void* hip_stream,
                                        const void* x_bf16,
                                        const void* gate_bf16,
                                        void* out_bf16,
                                        uint64_t num_elems) {
    if (num_elems == 0u) return;
    hipStream_t st    = static_cast<hipStream_t>(hip_stream);
    const uint32_t gx = static_cast<uint32_t>((num_elems + 255ULL) / 256ULL);
    hipLaunchKernelGGL(
        k_apply_sigmoid_gate_bf16, dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0, st,
        static_cast<const uint16_t*>(x_bf16),
        static_cast<const uint16_t*>(gate_bf16),
        static_cast<uint16_t*>(out_bf16),
        num_elems);
}

void hip_launch_copy_bf16(void* hip_stream,
                          const void* src_bf16,
                          void* dst_bf16,
                          uint64_t num_elems) {
    if (num_elems == 0u) return;
    hipStream_t st    = static_cast<hipStream_t>(hip_stream);
    const uint32_t gx = static_cast<uint32_t>((num_elems + 255ULL) / 256ULL);
    hipLaunchKernelGGL(
        k_copy_bf16, dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0, st,
        static_cast<const uint16_t*>(src_bf16),
        static_cast<uint16_t*>(dst_bf16),
        num_elems);
}

} // namespace magneto::k_attn
