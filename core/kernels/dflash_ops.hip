// kernels/dflash_ops.hip — IEEE-Strict Wave32 (gfx1201) QAT DFlash2 Block-Diffusion Drafter Kernels
//
// Compiled IEEE-strict (`-O3 -fno-fast-math -ffp-contract=off`) via `cmake/HipR9700.cmake`.
// 100% discrete VRAM (`DeviceView` only, ZERO host_ptr, ZERO runtime allocations).
//
// Implements the full QAT DFlash2 (`dflash2-nvfp4-qat`) pipeline on RDNA 4 (`gfx1201`, wave32):
//   1. Embed lookup, 4-tap concatenation, fused block-input + Layer-0 RMSNorm, standalone RMSNorm
//   2. Multi-row register-reusing ModelOpt NVFP4_G16 & BF16 linears + fused SwiGLU (reads NVFP4 weights ONCE across M<=8!)
//   3. Grouped dynamic causal convolution (`kernel_size=2`, `group_size=16`) + fused branch-1 residual & RMSNorm
//   4. Per-head QK-RMSNorm + NeoX half-split RoPE (`theta=10000.0`) + ring KV append (`ring_cap=2112`)
//   5. Wave32 GQA-4 Split-K non-causal sliding-window-2048 block attention + ascending split combine
//   6. Zero-copy 32K shortlist (or full 200K) target LM head projection (BF16 / P12 / FP8_PerRow / NVFP4)
//   7. Race-free single-wave32 2-stage deterministic Top-16 extraction + inline shortlist ID remap
//   8. Exact pairwise `CandidateSelector` (`after_correction` softcap-30, greedy & Philox4x32-10 T>0, Mode B probs)
//   9. Adaptive multi-branch `TreeBuild` (`DFlashTreeOutputDev` + per-node Mode B probs) & hazard-free `CompactTaps`

#include "attn_common.cuh"
#include "dflash_launchers.hpp"

namespace magneto::k_dflash {
// `kHiddenSize` (2304, the 288-thread fast-path width) resolves to `k_attn::kHiddenSize`; any other
// hidden size (e.g. Qwen4) takes the generic 256-thread path.
using namespace magneto::k_attn;

namespace {

inline uint32_t ceil_div_u32(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

// Avoid gfx1201 `ROCm/TheRock#8634` 2048-wave dispatch stall (`2048*k +/- 64`).
inline bool df_hits_2048_stall(uint32_t total_waves) noexcept {
    if (total_waves < 1984u) return false;
    const uint32_t rem = total_waves & 2047u;
    return (rem <= 64u) || (rem >= 1984u);
}

inline uint32_t df_pad_gx_avoid_2048_stall(uint32_t gx, uint32_t gy, uint32_t waves_per_wg) noexcept {
    while (df_hits_2048_stall(gx * gy * waves_per_wg)) {
        ++gx;
    }
    return gx;
}

// ============================================================================
// Shared Device Helpers (Branchless v_perm_b32 E2M1/FP8, Zero-Scratch P12,
// Candidate Ordering, Philox Gumbel)
// ============================================================================

// Scheduler fence (0 ISA instructions) preventing LLVM from hoisting all 4 NVFP4 sub-chunk
// unpacks & MB=8 X loads simultaneously, cutting VGPRs from 140-181 -> <=96 (2x CU occupancy!).
__device__ __forceinline__ uint32_t df_tie_after(uint32_t v, float dep) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(v) : "v"(dep));
#else
    (void)dep;
#endif
    return v;
}

// Hardware 1-cycle `v_perm_b32` exact zero-LUT E2M1 -> 8x FP32 decoder
// (0-bit-diff across ALL 16 nibble codes including -0.0f; zero stack LUT, zero spills!).
__device__ __forceinline__ void df_e2m1_unpack8_perm(uint32_t w, float4& a, float4& b) {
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
    auto nib = [](uint32_t n) -> float {
        const uint32_t mag  = n & 7u;
        const uint32_t sign = (n & 8u) << 28u;
        const uint32_t bits = (mag >= 2u) ? ((mag + 252u) << 22u) : (mag * 0x3F000000u);
        return __uint_as_float(sign | bits);
    };
    a = make_float4(nib(w), nib(w >> 4u), nib(w >> 8u), nib(w >> 12u));
    b = make_float4(nib(w >> 16u), nib(w >> 20u), nib(w >> 24u), nib(w >> 28u));
#endif
}

// 100% branchless `v_perm_b32` E4M3FN byte -> exact FP32 (0-bit-diff across all 256 bytes).
__device__ __forceinline__ float df_fp8_e4m3_to_f32_perm(uint32_t b) {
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
    return fp8_e4m3_to_f32(b);
#endif
}

// ModelOpt NVFP4 scale byte decoder (maps E4M3 NaN 0x7F/0xFF -> 0.0f branchlessly).
__device__ __forceinline__ float df_modelopt_scale_f32(uint32_t b) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t u      = b & 0x7Fu;
    const uint32_t s      = (b & 0x80u) << 24u;
    const uint32_t norm   = (u << 20u) + 0x3C000000u;
    const uint32_t sub_hi = __builtin_amdgcn_perm(0x3C3C3C3Cu, 0x3B3B3B00u, u & 7u);
    const uint32_t sub_lo = __builtin_amdgcn_perm(0x60402000u, 0xC0800000u, u & 7u);
    const uint32_t sub    = __builtin_amdgcn_perm(sub_hi, sub_lo, 0x04000C0Cu);
    const uint32_t mag    = (u < 8u) ? sub : norm;
    const uint32_t bits   = (u == 0x7Fu) ? 0u : (s | mag);
    return __uint_as_float(bits);
#else
    return ((b & 0x7Fu) == 0x7Fu) ? 0.0f : fp8_e4m3_to_f32(b);
#endif
}

// Branchless `v_perm_b32` E4M3FN byte -> value * 2^-8 for finite codes (anti-FTZ + SWAR NaN).
__device__ __forceinline__ uint32_t df_fp8_word_nan_mask(uint32_t w) {
    return (w & 0x7F7F7F7Fu) + 0x01010101u;
}

__device__ __forceinline__ float df_fp8_e4m3_div256_perm(uint32_t b) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t u      = b & 0x7Fu;
    const uint32_t s      = (b & 0x80u) << 24u;
    const uint32_t norm   = (u << 20u) + 0x38000000u;
    const uint32_t sub_hi = __builtin_amdgcn_perm(0x38383838u, 0x37373700u, u & 7u);
    const uint32_t sub_lo = __builtin_amdgcn_perm(0x60402000u, 0xC0800000u, u & 7u);
    const uint32_t sub    = __builtin_amdgcn_perm(sub_hi, sub_lo, 0x04000C0Cu);
    return __uint_as_float(s | ((u < 8u) ? sub : norm));
#else
    const uint32_t u = b & 0x7Fu;
    const uint32_t s = (b & 0x80u) << 24u;
    if (u < 8u) {
        const float mag = __uint_as_float(0x38800000u | (u << 20u)) - __uint_as_float(0x38800000u);
        return __uint_as_float(s | __float_as_uint(mag));
    }
    return __uint_as_float(s | ((u << 20u) + 0x38000000u));
#endif
}

__device__ __forceinline__ float4 df_fp8_unpack4_div256(uint32_t w) {
    return make_float4(df_fp8_e4m3_div256_perm(w & 0xFFu),
                       df_fp8_e4m3_div256_perm((w >>  8u) & 0xFFu),
                       df_fp8_e4m3_div256_perm((w >> 16u) & 0xFFu),
                       df_fp8_e4m3_div256_perm((w >> 24u) & 0xFFu));
}

// ============================================================================
// gfx1201 Hardware Wave32 BF16 WMMA Helpers (16x16x16, FP32 Accumulator)
// Every E2M1 * FP8_E4M3 product has <= 6 significant bits (BF16 has 8 -> 0 rounding error!),
// and every finite FP8_E4M3 * 2^-8 has <= 4 significant bits (0 rounding error in BF16!).
// ============================================================================
typedef __bf16 df_v8bf16 __attribute__((ext_vector_type(8)));
typedef float  df_v8f32  __attribute__((ext_vector_type(8)));

__device__ __forceinline__ df_v8bf16 df_u4_to_v8bf16(uint4 x) {
    return __builtin_bit_cast(df_v8bf16, x);
}

// Pure workgroup LDS-only barrier on gfx1201 (`s_wait_dscnt 0` + `s_barrier_signal/wait`),
// avoiding `__syncthreads()`'s `global_inv scope:SCOPE_SE` CU L0/L1 cache flushes inside WMMA K-loops!
__device__ __forceinline__ void df_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ df_v8f32 df_wmma_bf16_16x16x16(df_v8bf16 a, df_v8bf16 b, df_v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ uint4 df_e2m1_scaled_to_u4bf16(uint32_t w, float sf) {
    float4 a0, a1;
    df_e2m1_unpack8_perm(w, a0, a1);
#if defined(__HIP_DEVICE_COMPILE__)
    // Lower 16 bits of (e2m1 * fp8_e4m3) in IEEE FP32 are mathematically zero across all 4096 combos!
    return make_uint4(
        __builtin_amdgcn_perm(__float_as_uint(a0.y * sf), __float_as_uint(a0.x * sf), 0x07060302u),
        __builtin_amdgcn_perm(__float_as_uint(a0.w * sf), __float_as_uint(a0.z * sf), 0x07060302u),
        __builtin_amdgcn_perm(__float_as_uint(a1.y * sf), __float_as_uint(a1.x * sf), 0x07060302u),
        __builtin_amdgcn_perm(__float_as_uint(a1.w * sf), __float_as_uint(a1.z * sf), 0x07060302u));
#else
    return make_uint4(
        pack_bf16x2(a0.x * sf, a0.y * sf),
        pack_bf16x2(a0.z * sf, a0.w * sf),
        pack_bf16x2(a1.x * sf, a1.y * sf),
        pack_bf16x2(a1.z * sf, a1.w * sf));
#endif
}

__device__ __forceinline__ uint4 df_fp8_div256_to_u4bf16(uint32_t w0, uint32_t w1) {
    const float4 a0 = df_fp8_unpack4_div256(w0);
    const float4 a1 = df_fp8_unpack4_div256(w1);
#if defined(__HIP_DEVICE_COMPILE__)
    return make_uint4(
        __builtin_amdgcn_perm(__float_as_uint(a0.y), __float_as_uint(a0.x), 0x07060302u),
        __builtin_amdgcn_perm(__float_as_uint(a0.w), __float_as_uint(a0.z), 0x07060302u),
        __builtin_amdgcn_perm(__float_as_uint(a1.y), __float_as_uint(a1.x), 0x07060302u),
        __builtin_amdgcn_perm(__float_as_uint(a1.w), __float_as_uint(a1.z), 0x07060302u));
#else
    return make_uint4(
        pack_bf16x2(a0.x, a0.y),
        pack_bf16x2(a0.z, a0.w),
        pack_bf16x2(a1.x, a1.y),
        pack_bf16x2(a1.z, a1.w));
#endif
}

__device__ __forceinline__ void df_wmma_store_row8(void* __restrict__ out_raw,
                                                   uint64_t           row_off,
                                                   uint32_t           col0,
                                                   uint32_t           N,
                                                   const float        (&vals)[8],
                                                   bool               out_f32) {
    if (col0 >= N) return;
    if (!out_f32) {
        uint16_t* dst = static_cast<uint16_t*>(out_raw) + row_off + col0;
        if (col0 + 8u <= N && ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL)) {
            *reinterpret_cast<uint4*>(dst) = make_uint4(
                pack_bf16x2(vals[0], vals[1]),
                pack_bf16x2(vals[2], vals[3]),
                pack_bf16x2(vals[4], vals[5]),
                pack_bf16x2(vals[6], vals[7]));
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (col0 + j < N) dst[j] = f32_to_bf16(vals[j]);
            }
        }
    } else {
        float* dst = static_cast<float*>(out_raw) + row_off + col0;
        if (col0 + 8u <= N && ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL)) {
            auto* d4 = reinterpret_cast<float4*>(dst);
            d4[0] = make_float4(vals[0], vals[1], vals[2], vals[3]);
            d4[1] = make_float4(vals[4], vals[5], vals[6], vals[7]);
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (col0 + j < N) dst[j] = vals[j];
            }
        }
    }
}

__device__ __forceinline__ float df_dot8_f4_bf16(float4 w0, float4 w1, uint4 x) {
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

__device__ __forceinline__ float df_group8_sum(float v) {
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float df_group16_sum(float v) {
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ uint32_t df_group16_or(uint32_t v) {
    v |= __shfl_xor(v, 8, 32);
    v |= __shfl_xor(v, 4, 32);
    v |= __shfl_xor(v, 2, 32);
    v |= __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ uint4 df_ld_u4_opt(const uint8_t* p, bool a16) {
    if (a16) return *reinterpret_cast<const uint4*>(p);
    const uint2 lo = *reinterpret_cast<const uint2*>(p);
    const uint2 hi = *reinterpret_cast<const uint2*>(p + 8u);
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ uint16_t df_ld_u16_opt(const uint8_t* p, bool a2) {
    if (a2) return *reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u);
}

__device__ __forceinline__ uint4 df_ld_bf8_opt(const uint16_t* p, bool a16) {
    if (a16) return *reinterpret_cast<const uint4*>(p);
    return ld_bf8_u4(p);
}

// Monotonic-cursor zero-scratch P12 chunk decoder (zero private stack spill!).
__device__ __forceinline__ uint4 df_p12_load_chunk_mono(const P12Row& w, uint32_t c, uint32_t& esc_pos) {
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

// Strict total order: non-NaN > NaN, larger value > smaller value, lower id breaks ties.
__device__ __forceinline__ bool df_cand_better(float va, int32_t ia, float vb, int32_t ib) {
    const bool na = is_nan_f32(va);
    const bool nb = is_nan_f32(vb);
    if (na != nb) return !na;
    if (!na && va != vb) return va > vb;
    return ia < ib;
}

__device__ __forceinline__ uint4 df_philox4x32_10(uint4 ctr, uint2 key) {
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint32_t hi0 = __umulhi(kM0, ctr.x);
        const uint32_t lo0 = kM0 * ctr.x;
        const uint32_t hi1 = __umulhi(kM1, ctr.z);
        const uint32_t lo1 = kM1 * ctr.z;
        ctr = make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += kW0;
        key.y += kW1;
    }
    return ctr;
}

__device__ __forceinline__ float df_philox_gumbel(uint32_t token_id, uint32_t pos,
                                                  uint32_t stream_tag, uint2 key) {
    const uint32_t x = df_philox4x32_10(make_uint4(token_id, pos, stream_tag, 0u), key).x;
    const float    w = fminf((static_cast<float>(x) + 0.5f) * (1.0f / 4294967296.0f),
                             1.0f - 1.0f / 16777216.0f);
    const float    e = (w < 0.0625f)
                         ? w * (1.0f + w * (0.5f + w * (1.0f / 3.0f + w * (0.25f + 0.2f * w))))
                         : -logf(1.0f - w);
    return -logf(e);
}

// ============================================================================
// 1. Embed Lookup, Tap Concatenation, Block Input + L0 RMSNorm & RMSNorm
// ============================================================================
__global__ void k_dflash_lookup_embed(const int32_t*  token_ids,
                                      const uint16_t* embed_table,
                                      uint16_t*       out_embeds,
                                      uint32_t        num_tokens,
                                      uint32_t        H,
                                      uint32_t        vocab_size) {
    const uint32_t vec_col = (blockIdx.x * blockDim.x + threadIdx.x) * 8u;
    const uint32_t r       = blockIdx.y;
    if (r >= num_tokens || vec_col >= H) return;

    const int32_t  raw_id = token_ids[r];
    const uint32_t tid_u  = (raw_id >= 0 && static_cast<uint32_t>(raw_id) < vocab_size)
                              ? static_cast<uint32_t>(raw_id) : 0u;
    const uint4 v = *reinterpret_cast<const uint4*>(embed_table + static_cast<uint64_t>(tid_u) * H + vec_col);
    *reinterpret_cast<uint4*>(out_embeds + static_cast<uint64_t>(r) * H + vec_col) = v;
}

__global__ void k_dflash_concat_taps(const uint16_t* tap0,
                                     const uint16_t* tap1,
                                     const uint16_t* tap2,
                                     const uint16_t* tap3,
                                     uint16_t*       out_cat,
                                     uint32_t        num_rows,
                                     uint32_t        H) {
    const uint32_t vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r       = blockIdx.y;
    const uint32_t n_vec8  = H >> 3u;
    if (r >= num_rows || vec_idx >= n_vec8) return;

    const uint64_t src_off = static_cast<uint64_t>(r) * H + vec_idx * 8u;
    const uint64_t dst_row = static_cast<uint64_t>(r) * (4ULL * H) + vec_idx * 8u;
    *reinterpret_cast<uint4*>(out_cat + dst_row + 0ULL * H) = *reinterpret_cast<const uint4*>(tap0 + src_off);
    *reinterpret_cast<uint4*>(out_cat + dst_row + 1ULL * H) = *reinterpret_cast<const uint4*>(tap1 + src_off);
    *reinterpret_cast<uint4*>(out_cat + dst_row + 2ULL * H) = *reinterpret_cast<const uint4*>(tap2 + src_off);
    *reinterpret_cast<uint4*>(out_cat + dst_row + 3ULL * H) = *reinterpret_cast<const uint4*>(tap3 + src_off);
}

// Grid: (ceil(H/512), max_rows_per_slot, B), Block: (64, 1, 1)
__global__ void k_dflash_concat_taps_batch(const uint16_t*       tap0,
                                           const uint16_t*       tap1,
                                           const uint16_t*       tap2,
                                           const uint16_t*       tap3,
                                           uint16_t*             out_cat,
                                           DFlashBatchLayerSlots slots,
                                           uint32_t              H) {
    const uint32_t vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t local_r = blockIdx.y;
    const uint32_t b       = blockIdx.z;
    const uint32_t n_vec8  = H >> 3u;
    if (b >= slots.batch_size || local_r >= slots.num_rows[b] || vec_idx >= n_vec8) return;

    const uint32_t src_r   = slots.src_row_off[b] + local_r;
    const uint32_t dst_r   = slots.dst_row_off[b] + local_r;
    const uint64_t src_off = static_cast<uint64_t>(src_r) * H + vec_idx * 8u;
    const uint64_t dst_row = static_cast<uint64_t>(dst_r) * (4ULL * H) + vec_idx * 8u;
    *reinterpret_cast<uint4*>(out_cat + dst_row + 0ULL * H) = *reinterpret_cast<const uint4*>(tap0 + src_off);
    *reinterpret_cast<uint4*>(out_cat + dst_row + 1ULL * H) = *reinterpret_cast<const uint4*>(tap1 + src_off);
    *reinterpret_cast<uint4*>(out_cat + dst_row + 2ULL * H) = *reinterpret_cast<const uint4*>(tap2 + src_off);
    *reinterpret_cast<uint4*>(out_cat + dst_row + 3ULL * H) = *reinterpret_cast<const uint4*>(tap3 + src_off);
}

// Grid: (total_rows, 1, 1), Block: (288, 1, 1) for H==2304 else (256, 1, 1)
__global__ void k_dflash_build_block_and_norm(const uint16_t* anchor_embeds,
                                              const uint16_t* mask_embed,
                                              const uint16_t* ln1_w,
                                              uint16_t*       out_x0,
                                              uint16_t*       out_norm,
                                              uint32_t        total_rows,
                                              uint32_t        seq_len,
                                              uint32_t        H,
                                              float           eps) {
    const uint32_t t = blockIdx.x;
    if (t >= total_rows) return;
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t nwaves = blockDim.x >> 5u;

    const uint32_t slen    = (seq_len > 0u) ? seq_len : total_rows;
    const uint32_t b       = t / slen;
    const uint32_t t_local = t - b * slen;
    const uint16_t* src    = (t_local == 0u) ? (anchor_embeds + static_cast<uint64_t>(b) * H) : mask_embed;
    uint16_t*       x_row  = out_x0   + static_cast<uint64_t>(t) * H;
    uint16_t*       n_row  = out_norm + static_cast<uint64_t>(t) * H;

    const bool fast_d2304 = (H == kHiddenSize) && (blockDim.x == 288u);
    float4 x0{}, x1{};
    float  ss = 0.0f;
    if (fast_d2304) {
        const uint32_t c8 = tid * 8u;
        const uint4    xu = *reinterpret_cast<const uint4*>(src + c8);
        *reinterpret_cast<uint4*>(x_row + c8) = xu;
        x0 = make_float4(bf_lo(xu.x), bf_hi(xu.x), bf_lo(xu.y), bf_hi(xu.y));
        x1 = make_float4(bf_lo(xu.z), bf_hi(xu.z), bf_lo(xu.w), bf_hi(xu.w));
        ss = dot4_f32(x0, x0) + dot4_f32(x1, x1);
    } else {
        for (uint32_t i = tid * 4u; i < H; i += blockDim.x * 4u) {
            const float4 xf = ld_bf4(src + i);
            st_bf4(x_row + i, xf);
            ss += dot4_f32(xf, xf);
        }
    }
    ss = wave_sum_f32(ss);

    __shared__ float s_ss[9];
    __shared__ float s_inv;
    if (lane == 0u) s_ss[wave] = ss;
    df_lds_barrier();
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint32_t w = 0u; w < nwaves; ++w) tot += s_ss[w];
        s_inv = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    df_lds_barrier();
    const float inv_rms = s_inv;

    if (fast_d2304) {
        const uint32_t c8 = tid * 8u;
        const uint4    wu = *reinterpret_cast<const uint4*>(ln1_w + c8);
        const float4   w0 = make_float4(bf_lo(wu.x), bf_hi(wu.x), bf_lo(wu.y), bf_hi(wu.y));
        const float4   w1 = make_float4(bf_lo(wu.z), bf_hi(wu.z), bf_lo(wu.w), bf_hi(wu.w));
        *reinterpret_cast<uint4*>(n_row + c8) = make_uint4(
            pack_bf16x2(x0.x * inv_rms * w0.x, x0.y * inv_rms * w0.y),
            pack_bf16x2(x0.z * inv_rms * w0.z, x0.w * inv_rms * w0.w),
            pack_bf16x2(x1.x * inv_rms * w1.x, x1.y * inv_rms * w1.y),
            pack_bf16x2(x1.z * inv_rms * w1.z, x1.w * inv_rms * w1.w));
    } else {
        for (uint32_t i = tid * 4u; i < H; i += blockDim.x * 4u) {
            const float4 xf = ld_bf4(src + i);
            const float4 wf = ld_bf4(ln1_w + i);
            st_bf4(n_row + i, make_float4(xf.x * inv_rms * wf.x, xf.y * inv_rms * wf.y,
                                          xf.z * inv_rms * wf.z, xf.w * inv_rms * wf.w));
        }
    }
}

// Grid: (num_rows, 1, 1), Block: (288, 1, 1) for dim==2304 else (256, 1, 1)
__global__ void k_dflash_rmsnorm(const uint16_t* src,
                                 const uint16_t* w,
                                 uint16_t*       dst,
                                 uint32_t        num_rows,
                                 uint32_t        dim,
                                 uint32_t        src_row_offset,
                                 uint32_t        seq_stride,
                                 uint32_t        pack_k,
                                 float           eps) {
    const uint32_t r = blockIdx.x;
    if (r >= num_rows) return;
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t nwaves = blockDim.x >> 5u;

    uint32_t src_row = src_row_offset + r;
    if (seq_stride > 0u && pack_k > 0u) {
        const uint32_t b = r / pack_k;
        const uint32_t s = r - b * pack_k;
        src_row = b * seq_stride + 1u + s;
    }
    const uint16_t* x_row = src + static_cast<uint64_t>(src_row) * dim;
    uint16_t*       y_row = dst + static_cast<uint64_t>(r) * dim;

    const bool fast_d2304 = (dim == kHiddenSize) && (blockDim.x == 288u);
    float4 x0{}, x1{};
    float  ss = 0.0f;
    if (fast_d2304) {
        const uint32_t c8 = tid * 8u;
        const uint4    xu = *reinterpret_cast<const uint4*>(x_row + c8);
        x0 = make_float4(bf_lo(xu.x), bf_hi(xu.x), bf_lo(xu.y), bf_hi(xu.y));
        x1 = make_float4(bf_lo(xu.z), bf_hi(xu.z), bf_lo(xu.w), bf_hi(xu.w));
        ss = dot4_f32(x0, x0) + dot4_f32(x1, x1);
    } else {
        for (uint32_t i = tid * 4u; i < dim; i += blockDim.x * 4u) {
            const float4 xf = ld_bf4(x_row + i);
            ss += dot4_f32(xf, xf);
        }
    }
    ss = wave_sum_f32(ss);

    __shared__ float s_ss[9];
    __shared__ float s_inv;
    if (lane == 0u) s_ss[wave] = ss;
    df_lds_barrier();
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint32_t w_i = 0u; w_i < nwaves; ++w_i) tot += s_ss[w_i];
        s_inv = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    df_lds_barrier();
    const float inv_rms = s_inv;

    if (fast_d2304) {
        const uint32_t c8 = tid * 8u;
        const uint4    wu = *reinterpret_cast<const uint4*>(w + c8);
        const float4   w0 = make_float4(bf_lo(wu.x), bf_hi(wu.x), bf_lo(wu.y), bf_hi(wu.y));
        const float4   w1 = make_float4(bf_lo(wu.z), bf_hi(wu.z), bf_lo(wu.w), bf_hi(wu.w));
        *reinterpret_cast<uint4*>(y_row + c8) = make_uint4(
            pack_bf16x2(x0.x * inv_rms * w0.x, x0.y * inv_rms * w0.y),
            pack_bf16x2(x0.z * inv_rms * w0.z, x0.w * inv_rms * w0.w),
            pack_bf16x2(x1.x * inv_rms * w1.x, x1.y * inv_rms * w1.y),
            pack_bf16x2(x1.z * inv_rms * w1.z, x1.w * inv_rms * w1.w));
    } else {
        for (uint32_t i = tid * 4u; i < dim; i += blockDim.x * 4u) {
            const float4 xf = ld_bf4(x_row + i);
            const float4 wf = ld_bf4(w + i);
            st_bf4(y_row + i, make_float4(xf.x * inv_rms * wf.x, xf.y * inv_rms * wf.y,
                                          xf.z * inv_rms * wf.z, xf.w * inv_rms * wf.w));
        }
    }
}

// ============================================================================
// 2. High-Throughput `v_perm_b32` + `uint4` 64-CU NVFP4_G16 & BF16 Linears + SwiGLU
//    - NVFP4: 8 lanes/row (128 B coalesced cacheline, 0 tail on K=2304/4096/6912/9216!),
//      software-pipelined prefetch, branchless `v_perm_b32` E2M1 + FP8 scale, `SPILL = 0`!
//    - BF16:  32 lanes/row, `uint4` coalesced loads + software prefetch, `SPILL = 0`!
// ============================================================================
template <uint32_t MB, bool FULL_MB, uint32_t WAVES_PER_WG>
__global__ __launch_bounds__(WAVES_PER_WG * 32u) void k_dflash_linear_nvfp4(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__  w,
    const uint8_t* __restrict__  sc_fp8,
    void* __restrict__           out_raw,
    uint32_t                     M,
    uint32_t                     N,
    uint32_t                     K,
    uint32_t                     row_offset_w,
    uint32_t                     seg0_n,
    uint32_t                     seg1_n,
    float                        sc2_0,
    float                        sc2_1,
    float                        sc2_2,
    bool                         out_f32) {
    const uint32_t wave   = threadIdx.x >> 5u;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t grp    = lane >> 3u;
    const uint32_t li     = lane & 7u;
    const uint32_t n      = (blockIdx.x * WAVES_PER_WG + wave) * 4u + grp;
    const uint32_t m_base = blockIdx.y * MB;
    if (n >= N || m_base >= M) return;

    const uint32_t rpb    = FULL_MB ? MB : min(MB, M - m_base);
    const uint32_t gr     = row_offset_w + n;
    const uint8_t* w_row  = w      + static_cast<uint64_t>(gr) * (K >> 1u);
    const uint8_t* sc_row = sc_fp8 + static_cast<uint64_t>(gr) * (K >> 4u);
    const uint16_t* x_blk = x      + static_cast<uint64_t>(m_base) * K;

    const bool x_a16  = ((reinterpret_cast<uintptr_t>(x_blk) & 15ULL) == 0ULL) && ((K & 7u) == 0u);
    const bool w_a16  = ((reinterpret_cast<uintptr_t>(w_row) & 15ULL) == 0ULL);
    const bool s_even = ((reinterpret_cast<uintptr_t>(sc_row) & 1ULL) == 0ULL);
    const uint32_t nc32 = K >> 5u;

    float acc[MB];
    #pragma unroll
    for (uint32_t mr = 0u; mr < MB; ++mr) acc[mr] = 0.0f;

    if (li < nc32) {
        uint4    w4  = df_ld_u4_opt(w_row + static_cast<uint64_t>(li) * 16ULL, w_a16);
        uint16_t s16 = df_ld_u16_opt(sc_row + static_cast<uint64_t>(li) * 2ULL, s_even);

        for (uint32_t c = li; c < nc32; c += 8u) {
            const uint32_t cn = c + 8u;
            uint4    w4_n  = make_uint4(0u, 0u, 0u, 0u);
            uint16_t s16_n = 0u;
            if (cn < nc32) {
                w4_n  = df_ld_u4_opt(w_row + static_cast<uint64_t>(cn) * 16ULL, w_a16);
                s16_n = df_ld_u16_opt(sc_row + static_cast<uint64_t>(cn) * 2ULL, s_even);
            }

            const float    sf0   = df_modelopt_scale_f32(s16 & 0xFFu);
            const float    sf1   = df_modelopt_scale_f32(s16 >> 8u);
            const uint32_t k_off = c * 32u;
            float4 a0, a1;

            df_e2m1_unpack8_perm(w4.x, a0, a1);
            #pragma unroll
            for (uint32_t mr = 0u; mr < MB; ++mr) {
                if (FULL_MB || mr < rpb) {
                    const uint4 xv = df_ld_bf8_opt(x_blk + static_cast<uint64_t>(mr) * K + k_off, x_a16);
                    acc[mr] = fmaf(df_dot8_f4_bf16(a0, a1, xv), sf0, acc[mr]);
                }
            }
            df_e2m1_unpack8_perm(df_tie_after(w4.y, acc[0]), a0, a1);
            #pragma unroll
            for (uint32_t mr = 0u; mr < MB; ++mr) {
                if (FULL_MB || mr < rpb) {
                    const uint4 xv = df_ld_bf8_opt(x_blk + static_cast<uint64_t>(mr) * K + k_off + 8u, x_a16);
                    acc[mr] = fmaf(df_dot8_f4_bf16(a0, a1, xv), sf0, acc[mr]);
                }
            }
            df_e2m1_unpack8_perm(df_tie_after(w4.z, acc[0]), a0, a1);
            #pragma unroll
            for (uint32_t mr = 0u; mr < MB; ++mr) {
                if (FULL_MB || mr < rpb) {
                    const uint4 xv = df_ld_bf8_opt(x_blk + static_cast<uint64_t>(mr) * K + k_off + 16u, x_a16);
                    acc[mr] = fmaf(df_dot8_f4_bf16(a0, a1, xv), sf1, acc[mr]);
                }
            }
            df_e2m1_unpack8_perm(df_tie_after(w4.w, acc[0]), a0, a1);
            #pragma unroll
            for (uint32_t mr = 0u; mr < MB; ++mr) {
                if (FULL_MB || mr < rpb) {
                    const uint4 xv = df_ld_bf8_opt(x_blk + static_cast<uint64_t>(mr) * K + k_off + 24u, x_a16);
                    acc[mr] = fmaf(df_dot8_f4_bf16(a0, a1, xv), sf1, acc[mr]);
                }
            }

            w4  = w4_n;
            s16 = s16_n;
        }
    }

    // Odd 16-element tail (for synthetic configs where K % 32 == 16).
    if (((K & 16u) != 0u) && (li == 0u)) {
        const uint32_t u     = nc32 * 2u;
        const uint2    raw   = *reinterpret_cast<const uint2*>(w_row + static_cast<uint64_t>(u) * 8ULL);
        const float    sf    = df_modelopt_scale_f32(static_cast<uint32_t>(sc_row[u]));
        const uint32_t k_off = u * 16u;
        float4 a0, a1;
        df_e2m1_unpack8_perm(raw.x, a0, a1);
        #pragma unroll
        for (uint32_t mr = 0u; mr < MB; ++mr) {
            if (FULL_MB || mr < rpb) {
                const uint4 xv = df_ld_bf8_opt(x_blk + static_cast<uint64_t>(mr) * K + k_off, x_a16);
                acc[mr] = fmaf(df_dot8_f4_bf16(a0, a1, xv), sf, acc[mr]);
            }
        }
        df_e2m1_unpack8_perm(raw.y, a0, a1);
        #pragma unroll
        for (uint32_t mr = 0u; mr < MB; ++mr) {
            if (FULL_MB || mr < rpb) {
                const uint4 xv = df_ld_bf8_opt(x_blk + static_cast<uint64_t>(mr) * K + k_off + 8u, x_a16);
                acc[mr] = fmaf(df_dot8_f4_bf16(a0, a1, xv), sf, acc[mr]);
            }
        }
    }

    const float sc2 = (n < seg0_n) ? sc2_0 : ((n < seg1_n) ? sc2_1 : sc2_2);
    #pragma unroll
    for (uint32_t mr = 0u; mr < MB; ++mr) {
        if (FULL_MB || mr < rpb) {
            const float v = df_group8_sum(acc[mr]) * sc2;
            if (li == 0u) {
                const uint64_t oidx = static_cast<uint64_t>(m_base + mr) * N + n;
                if (out_f32) {
                    static_cast<float*>(out_raw)[oidx] = v;
                } else {
                    static_cast<uint16_t*>(out_raw)[oidx] = f32_to_bf16(v);
                }
            }
        }
    }
}

template <uint32_t MB, bool FULL_MB>
__global__ __launch_bounds__(128) void k_dflash_linear_bf16(const uint16_t* __restrict__ x,
                                                            const uint16_t* __restrict__ w,
                                                            void* __restrict__           out_raw,
                                                            uint32_t                     M,
                                                            uint32_t                     N,
                                                            uint32_t                     K,
                                                            uint32_t                     row_offset_w,
                                                            bool                         out_f32) {
    const uint32_t wave   = threadIdx.x >> 5u;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t n      = blockIdx.x * 4u + wave;
    const uint32_t m_base = blockIdx.y * MB;
    if (n >= N || m_base >= M) return;

    const uint32_t  rpb   = FULL_MB ? MB : min(MB, M - m_base);
    const uint16_t* w_row = w + static_cast<uint64_t>(row_offset_w + n) * K;
    const uint16_t* x_blk = x + static_cast<uint64_t>(m_base) * K;
    const bool      x_a16 = ((reinterpret_cast<uintptr_t>(x_blk) & 15ULL) == 0ULL) && ((K & 7u) == 0u);
    const bool      w_a16 = ((reinterpret_cast<uintptr_t>(w_row) & 15ULL) == 0ULL) && ((K & 7u) == 0u);
    const uint32_t  k8    = K >> 3u;

    float acc[MB];
    #pragma unroll
    for (uint32_t mr = 0u; mr < MB; ++mr) acc[mr] = 0.0f;

    if (lane < k8) {
        uint4 wv = df_ld_bf8_opt(w_row + static_cast<uint64_t>(lane) * 8ULL, w_a16);
        for (uint32_t c = lane; c < k8; c += 32u) {
            const uint32_t cn = c + 32u;
            uint4 wv_n = make_uint4(0u, 0u, 0u, 0u);
            if (cn < k8) {
                wv_n = df_ld_bf8_opt(w_row + static_cast<uint64_t>(cn) * 8ULL, w_a16);
            }
            const uint32_t k_off = c * 8u;
            #pragma unroll
            for (uint32_t mr = 0u; mr < MB; ++mr) {
                if (FULL_MB || mr < rpb) {
                    acc[mr] += dot8_bf16(wv, df_ld_bf8_opt(x_blk + static_cast<uint64_t>(mr) * K + k_off, x_a16));
                }
            }
            wv = wv_n;
        }
    }

    #pragma unroll
    for (uint32_t mr = 0u; mr < MB; ++mr) {
        if (FULL_MB || mr < rpb) {
            const float v = wave_sum_f32(acc[mr]);
            if (lane == 0u) {
                const uint64_t oidx = static_cast<uint64_t>(m_base + mr) * N + n;
                if (out_f32) {
                    static_cast<float*>(out_raw)[oidx] = v;
                } else {
                    static_cast<uint16_t*>(out_raw)[oidx] = f32_to_bf16(v);
                }
            }
        }
    }
}

template <uint32_t MB, bool FULL_MB>
__global__ __launch_bounds__(64) void k_dflash_swiglu_nvfp4(const uint16_t* __restrict__ x,
                                                            const uint8_t* __restrict__  w_gu,
                                                            const uint8_t* __restrict__  sc_gu,
                                                            uint16_t* __restrict__       out_mid,
                                                            uint32_t                     M,
                                                            uint32_t                     I,
                                                            uint32_t                     H,
                                                            float                        sc2_gate,
                                                            float                        sc2_up) {
    const uint32_t wave   = threadIdx.x >> 5u; // 0..1
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t grp    = lane >> 3u;        // 0..3
    const uint32_t li     = lane & 7u;         // 0..7
    const uint32_t n      = blockIdx.x * 8u + wave * 4u + grp;
    const uint32_t m_base = blockIdx.y * MB;
    if (n >= I || m_base >= M) return;

    const uint32_t rpb     = FULL_MB ? MB : min(MB, M - m_base);
    const uint8_t* wg_row  = w_gu  + static_cast<uint64_t>(n)     * (H >> 1u);
    const uint8_t* scg_row = sc_gu + static_cast<uint64_t>(n)     * (H >> 4u);
    const uint8_t* wu_row  = w_gu  + static_cast<uint64_t>(I + n) * (H >> 1u);
    const uint8_t* scu_row = sc_gu + static_cast<uint64_t>(I + n) * (H >> 4u);
    const uint16_t* x_blk  = x     + static_cast<uint64_t>(m_base) * H;

    const bool x_a16  = ((reinterpret_cast<uintptr_t>(x_blk) & 15ULL) == 0ULL) && ((H & 7u) == 0u);
    const bool wg_a16 = ((reinterpret_cast<uintptr_t>(wg_row) & 15ULL) == 0ULL);
    const bool wu_a16 = ((reinterpret_cast<uintptr_t>(wu_row) & 15ULL) == 0ULL);
    const bool sg_ev  = ((reinterpret_cast<uintptr_t>(scg_row) & 1ULL) == 0ULL);
    const bool su_ev  = ((reinterpret_cast<uintptr_t>(scu_row) & 1ULL) == 0ULL);
    const uint32_t nc32 = H >> 5u;

    float ag[MB];
    float au[MB];
    #pragma unroll
    for (uint32_t mr = 0u; mr < MB; ++mr) {
        ag[mr] = 0.0f;
        au[mr] = 0.0f;
    }

    if (li < nc32) {
        uint4    wg  = df_ld_u4_opt(wg_row + static_cast<uint64_t>(li) * 16ULL, wg_a16);
        uint4    wu  = df_ld_u4_opt(wu_row + static_cast<uint64_t>(li) * 16ULL, wu_a16);
        uint16_t sg  = df_ld_u16_opt(scg_row + static_cast<uint64_t>(li) * 2ULL, sg_ev);
        uint16_t su  = df_ld_u16_opt(scu_row + static_cast<uint64_t>(li) * 2ULL, su_ev);

        for (uint32_t c = li; c < nc32; c += 8u) {
            const uint32_t cn = c + 8u;
            uint4    wg_n = make_uint4(0u, 0u, 0u, 0u);
            uint4    wu_n = make_uint4(0u, 0u, 0u, 0u);
            uint16_t sg_n = 0u;
            uint16_t su_n = 0u;
            if (cn < nc32) {
                wg_n = df_ld_u4_opt(wg_row + static_cast<uint64_t>(cn) * 16ULL, wg_a16);
                wu_n = df_ld_u4_opt(wu_row + static_cast<uint64_t>(cn) * 16ULL, wu_a16);
                sg_n = df_ld_u16_opt(scg_row + static_cast<uint64_t>(cn) * 2ULL, sg_ev);
                su_n = df_ld_u16_opt(scu_row + static_cast<uint64_t>(cn) * 2ULL, su_ev);
            }

            const float sg0 = df_modelopt_scale_f32(sg & 0xFFu);
            const float sg1 = df_modelopt_scale_f32(sg >> 8u);
            const float su0 = df_modelopt_scale_f32(su & 0xFFu);
            const float su1 = df_modelopt_scale_f32(su >> 8u);
            const uint32_t k_off = c * 32u;

            float4 g0, g1, u0, u1;

            // Sub-chunk 0 (cols 0..7)
            df_e2m1_unpack8_perm(wg.x, g0, g1);
            df_e2m1_unpack8_perm(wu.x, u0, u1);
            #pragma unroll
            for (uint32_t mr = 0u; mr < MB; ++mr) {
                if (FULL_MB || mr < rpb) {
                    const uint4 xv = df_ld_bf8_opt(x_blk + static_cast<uint64_t>(mr) * H + k_off, x_a16);
                    ag[mr] = fmaf(df_dot8_f4_bf16(g0, g1, xv), sg0, ag[mr]);
                    au[mr] = fmaf(df_dot8_f4_bf16(u0, u1, xv), su0, au[mr]);
                }
            }
            // Sub-chunk 1 (cols 8..15)
            df_e2m1_unpack8_perm(df_tie_after(wg.y, ag[0]), g0, g1);
            df_e2m1_unpack8_perm(df_tie_after(wu.y, au[0]), u0, u1);
            #pragma unroll
            for (uint32_t mr = 0u; mr < MB; ++mr) {
                if (FULL_MB || mr < rpb) {
                    const uint4 xv = df_ld_bf8_opt(x_blk + static_cast<uint64_t>(mr) * H + k_off + 8u, x_a16);
                    ag[mr] = fmaf(df_dot8_f4_bf16(g0, g1, xv), sg0, ag[mr]);
                    au[mr] = fmaf(df_dot8_f4_bf16(u0, u1, xv), su0, au[mr]);
                }
            }
            // Sub-chunk 2 (cols 16..23)
            df_e2m1_unpack8_perm(df_tie_after(wg.z, ag[0]), g0, g1);
            df_e2m1_unpack8_perm(df_tie_after(wu.z, au[0]), u0, u1);
            #pragma unroll
            for (uint32_t mr = 0u; mr < MB; ++mr) {
                if (FULL_MB || mr < rpb) {
                    const uint4 xv = df_ld_bf8_opt(x_blk + static_cast<uint64_t>(mr) * H + k_off + 16u, x_a16);
                    ag[mr] = fmaf(df_dot8_f4_bf16(g0, g1, xv), sg1, ag[mr]);
                    au[mr] = fmaf(df_dot8_f4_bf16(u0, u1, xv), su1, au[mr]);
                }
            }
            // Sub-chunk 3 (cols 24..31)
            df_e2m1_unpack8_perm(df_tie_after(wg.w, ag[0]), g0, g1);
            df_e2m1_unpack8_perm(df_tie_after(wu.w, au[0]), u0, u1);
            #pragma unroll
            for (uint32_t mr = 0u; mr < MB; ++mr) {
                if (FULL_MB || mr < rpb) {
                    const uint4 xv = df_ld_bf8_opt(x_blk + static_cast<uint64_t>(mr) * H + k_off + 24u, x_a16);
                    ag[mr] = fmaf(df_dot8_f4_bf16(g0, g1, xv), sg1, ag[mr]);
                    au[mr] = fmaf(df_dot8_f4_bf16(u0, u1, xv), su1, au[mr]);
                }
            }

            wg = wg_n; wu = wu_n;
            sg = sg_n; su = su_n;
        }
    }

    if (((H & 16u) != 0u) && (li == 0u)) {
        const uint32_t u     = nc32 * 2u;
        const uint2    wg2   = *reinterpret_cast<const uint2*>(wg_row + static_cast<uint64_t>(u) * 8ULL);
        const uint2    wu2   = *reinterpret_cast<const uint2*>(wu_row + static_cast<uint64_t>(u) * 8ULL);
        const float    sg_f  = df_modelopt_scale_f32(static_cast<uint32_t>(scg_row[u]));
        const float    su_f  = df_modelopt_scale_f32(static_cast<uint32_t>(scu_row[u]));
        const uint32_t k_off = u * 16u;
        float4 g0, g1, u0, u1;
        df_e2m1_unpack8_perm(wg2.x, g0, g1);
        df_e2m1_unpack8_perm(wu2.x, u0, u1);
        #pragma unroll
        for (uint32_t mr = 0u; mr < MB; ++mr) {
            if (FULL_MB || mr < rpb) {
                const uint4 xv = df_ld_bf8_opt(x_blk + static_cast<uint64_t>(mr) * H + k_off, x_a16);
                ag[mr] = fmaf(df_dot8_f4_bf16(g0, g1, xv), sg_f, ag[mr]);
                au[mr] = fmaf(df_dot8_f4_bf16(u0, u1, xv), su_f, au[mr]);
            }
        }
        df_e2m1_unpack8_perm(wg2.y, g0, g1);
        df_e2m1_unpack8_perm(wu2.y, u0, u1);
        #pragma unroll
        for (uint32_t mr = 0u; mr < MB; ++mr) {
            if (FULL_MB || mr < rpb) {
                const uint4 xv = df_ld_bf8_opt(x_blk + static_cast<uint64_t>(mr) * H + k_off + 8u, x_a16);
                ag[mr] = fmaf(df_dot8_f4_bf16(g0, g1, xv), sg_f, ag[mr]);
                au[mr] = fmaf(df_dot8_f4_bf16(u0, u1, xv), su_f, au[mr]);
            }
        }
    }

    #pragma unroll
    for (uint32_t mr = 0u; mr < MB; ++mr) {
        if (FULL_MB || mr < rpb) {
            const float sg = df_group8_sum(ag[mr]) * sc2_gate;
            const float su = df_group8_sum(au[mr]) * sc2_up;
            if (li == 0u) {
                const float sig = 1.0f / (1.0f + expf(-sg));
                out_mid[static_cast<uint64_t>(m_base + mr) * I + n] = f32_to_bf16((sg * sig) * su);
            }
        }
    }
}

template <uint32_t MB, bool FULL_MB>
__global__ __launch_bounds__(128) void k_dflash_swiglu_bf16(const uint16_t* __restrict__ x,
                                                            const uint16_t* __restrict__ w_gu,
                                                            uint16_t* __restrict__       out_mid,
                                                            uint32_t                     M,
                                                            uint32_t                     I,
                                                            uint32_t                     H) {
    const uint32_t wave   = threadIdx.x >> 5u;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t n      = blockIdx.x * 4u + wave;
    const uint32_t m_base = blockIdx.y * MB;
    if (n >= I || m_base >= M) return;

    const uint32_t  rpb    = FULL_MB ? MB : min(MB, M - m_base);
    const uint16_t* wg_row = w_gu + static_cast<uint64_t>(n)     * H;
    const uint16_t* wu_row = w_gu + static_cast<uint64_t>(I + n) * H;
    const uint16_t* x_blk  = x    + static_cast<uint64_t>(m_base) * H;
    const bool      x_a16  = ((reinterpret_cast<uintptr_t>(x_blk) & 15ULL) == 0ULL) && ((H & 7u) == 0u);
    const bool      wg_a16 = ((reinterpret_cast<uintptr_t>(wg_row) & 15ULL) == 0ULL) && ((H & 7u) == 0u);
    const bool      wu_a16 = ((reinterpret_cast<uintptr_t>(wu_row) & 15ULL) == 0ULL) && ((H & 7u) == 0u);
    const uint32_t  k8     = H >> 3u;

    float ag[MB];
    float au[MB];
    #pragma unroll
    for (uint32_t mr = 0u; mr < MB; ++mr) {
        ag[mr] = 0.0f;
        au[mr] = 0.0f;
    }

    for (uint32_t c = lane; c < k8; c += 32u) {
        const uint4    gv    = df_ld_bf8_opt(wg_row + static_cast<uint64_t>(c) * 8ULL, wg_a16);
        const uint4    uv    = df_ld_bf8_opt(wu_row + static_cast<uint64_t>(c) * 8ULL, wu_a16);
        const uint32_t k_off = c * 8u;
        #pragma unroll
        for (uint32_t mr = 0u; mr < MB; ++mr) {
            if (FULL_MB || mr < rpb) {
                const uint4 xv = df_ld_bf8_opt(x_blk + static_cast<uint64_t>(mr) * H + k_off, x_a16);
                ag[mr] += dot8_bf16(gv, xv);
                au[mr] += dot8_bf16(uv, xv);
            }
        }
    }

    #pragma unroll
    for (uint32_t mr = 0u; mr < MB; ++mr) {
        if (FULL_MB || mr < rpb) {
            const float sg = wave_sum_f32(ag[mr]);
            const float su = wave_sum_f32(au[mr]);
            if (lane == 0u) {
                const float sig = 1.0f / (1.0f + expf(-sg));
                out_mid[static_cast<uint64_t>(m_base + mr) * I + n] = f32_to_bf16((sg * sig) * su);
            }
        }
    }
}

// ============================================================================
// 2b. Coalesced LDS-Staged gfx1201 BF16 WMMA Kernels for DFlash2 Linears & SwiGLU
//     - Zero bank conflicts via XOR swizzle `c8 ^ (row & 7u)`
//     - 64 B / 256 B coalesced global loads (zero 16-way row-stride uncoalescing!)
//     - Exact NVFP4 -> BF16 dequant (0 rounding error!) + FP32 WMMA accumulation
//     - BM=16, BN=32, BK=128 (4 waves, 12 KB LDS -> 5 WGs/CU!) accelerates c=1 (M=7..8)
//     - BM=32/64, BN=64, BK=128 (8 waves, 24/32 KB LDS -> 2 WGs/CU!) slashes ingest
//       (28.4 ms -> ~1.5 ms) and accelerates batched draft_batch (B=2..16, M<=128)!
// ============================================================================
__global__ __launch_bounds__(128, 4) void k_dflash_linear_nvfp4_wmma_bm16(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__  w,
    const uint8_t* __restrict__  sc_fp8,
    void* __restrict__           out_raw,
    uint32_t                     M,
    uint32_t                     N,
    uint32_t                     K,
    uint32_t                     row_offset_w,
    uint32_t                     seg0_n,
    uint32_t                     seg1_n,
    float                        sc2_0,
    float                        sc2_1,
    float                        sc2_2,
    bool                         out_f32) {
    const uint32_t n_base = blockIdx.x * 32u;
    const uint32_t m_base = blockIdx.y * 16u;
    if (n_base >= N || m_base >= M) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t wave    = tid >> 5u; // 0..3
    const uint32_t lane    = tid & 31u;
    const uint32_t h_hlf   = lane >> 4u;
    const uint32_t l_idx   = lane & 15u;
    const uint32_t wn_tile = wave & 1u;  // 0..1 (N-tile)
    const uint32_t wk_half = wave >> 1u; // 0..1 (2-way K-split inside BK=128)

    alignas(16) __shared__ uint4 s_x[16][16]; // 4 KiB
    alignas(16) __shared__ uint4 s_w[32][16]; // 8 KiB (reused for final K-split reduction)

    const uint32_t xm      = tid >> 4u; // 0..7
    const uint32_t xc8     = tid & 15u; // 0..15 (16 lanes x 16 B = 256 B coalesced)
    const uint32_t wn_r    = tid >> 2u; // 0..31
    const uint32_t wc32    = tid & 3u;  // 0..3  (4 lanes x 16 B = 64 B coalesced)
    const bool     wn_live = (n_base + wn_r) < N;
    const uint32_t gr      = row_offset_w + (wn_live ? (n_base + wn_r) : (N - 1u));
    const uint8_t* w_row   = w      + static_cast<uint64_t>(gr) * (K >> 1u);
    const uint8_t* sc_row  = sc_fp8 + static_cast<uint64_t>(gr) * (K >> 4u);

    df_v8f32 acc = df_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t n_row = wn_tile * 16u + l_idx;

    for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
        // Load X[16, 128] (2 x uint4 per thread, 256 B coalesced)
        #pragma unroll
        for (uint32_t it = 0u; it < 2u; ++it) {
            const uint32_t m_loc = xm + it * 8u;
            const uint32_t gm    = m_base + m_loc;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (gm < M) {
                xv = *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(gm) * K + k0 + xc8 * 8u);
            }
            s_x[m_loc][xc8 ^ (m_loc & 7u)] = xv;
        }

        // Load & exact-unpack W[32, 128] (1 x uint4 + 1 x uint16_t per thread, 64 B coalesced)
        if (wn_live) {
            const uint4    w4  = *reinterpret_cast<const uint4*>(w_row + (k0 >> 1u) + wc32 * 16u);
            const uint16_t s16 = *reinterpret_cast<const uint16_t*>(sc_row + (k0 >> 4u) + wc32 * 2u);
            const float    sf0 = df_modelopt_scale_f32(s16 & 0xFFu);
            const float    sf1 = df_modelopt_scale_f32(s16 >> 8u);
            const uint32_t b8  = wc32 * 4u;
            const uint32_t sw  = wn_r & 7u;
            s_w[wn_r][(b8 + 0u) ^ sw] = df_e2m1_scaled_to_u4bf16(w4.x, sf0);
            s_w[wn_r][(b8 + 1u) ^ sw] = df_e2m1_scaled_to_u4bf16(w4.y, sf0);
            s_w[wn_r][(b8 + 2u) ^ sw] = df_e2m1_scaled_to_u4bf16(w4.z, sf1);
            s_w[wn_r][(b8 + 3u) ^ sw] = df_e2m1_scaled_to_u4bf16(w4.w, sf1);
        } else {
            const uint32_t b8 = wc32 * 4u;
            const uint32_t sw = wn_r & 7u;
            s_w[wn_r][(b8 + 0u) ^ sw] = make_uint4(0u, 0u, 0u, 0u);
            s_w[wn_r][(b8 + 1u) ^ sw] = make_uint4(0u, 0u, 0u, 0u);
            s_w[wn_r][(b8 + 2u) ^ sw] = make_uint4(0u, 0u, 0u, 0u);
            s_w[wn_r][(b8 + 3u) ^ sw] = make_uint4(0u, 0u, 0u, 0u);
        }
        df_lds_barrier();

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t c8 = wk_half * 8u + ks * 2u + h_hlf;
            const df_v8bf16 wf = df_u4_to_v8bf16(s_w[n_row][c8 ^ (n_row & 7u)]);
            const df_v8bf16 xf = df_u4_to_v8bf16(s_x[l_idx][c8 ^ (l_idx & 7u)]);
            acc = df_wmma_bf16_16x16x16(wf, xf, acc);
        }
        df_lds_barrier();
    }

    // Single final K-split reduction across wave-halves (reuses s_w as float[2][16][16] = 2 KiB!)
    float* s_red = reinterpret_cast<float*>(&s_w[0][0]);
    const uint32_t red_off = (wn_tile * 16u + l_idx) * 16u + h_hlf * 8u;
    if (wk_half == 1u) {
        auto* d4 = reinterpret_cast<float4*>(s_red + red_off);
        d4[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
        d4[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
    }
    df_lds_barrier();

    if (wk_half == 0u && (m_base + l_idx) < M) {
        const auto* r4 = reinterpret_cast<const float4*>(s_red + red_off);
        const float4 p0 = r4[0];
        const float4 p1 = r4[1];
        const uint32_t col0 = n_base + wn_tile * 16u + h_hlf * 8u;
        float vals[8];
        vals[0] = acc[0] + p0.x; vals[1] = acc[1] + p0.y; vals[2] = acc[2] + p0.z; vals[3] = acc[3] + p0.w;
        vals[4] = acc[4] + p1.x; vals[5] = acc[5] + p1.y; vals[6] = acc[6] + p1.z; vals[7] = acc[7] + p1.w;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t c   = col0 + j;
            const float    sc2 = (c < seg0_n) ? sc2_0 : ((c < seg1_n) ? sc2_1 : sc2_2);
            vals[j] *= sc2;
        }
        df_wmma_store_row8(out_raw, static_cast<uint64_t>(m_base + l_idx) * N, col0, N, vals, out_f32);
    }
}

template <uint32_t BM>
__global__ __launch_bounds__(256, 2) void k_dflash_linear_nvfp4_wmma_big(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__  w,
    const uint8_t* __restrict__  sc_fp8,
    void* __restrict__           out_raw,
    uint32_t                     M,
    uint32_t                     N,
    uint32_t                     K,
    uint32_t                     row_offset_w,
    uint32_t                     seg0_n,
    uint32_t                     seg1_n,
    float                        sc2_0,
    float                        sc2_1,
    float                        sc2_2,
    bool                         out_f32) {
    static_assert(BM == 32u || BM == 64u, "BM must be 32 or 64");
    constexpr uint32_t WM_TILES = BM / 32u; // 1 for BM=32, 2 for BM=64

    const uint32_t n_base = blockIdx.x * 64u;
    const uint32_t m_base = blockIdx.y * BM;
    if (n_base >= N || m_base >= M) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t wave    = tid >> 5u; // 0..7
    const uint32_t lane    = tid & 31u;
    const uint32_t h_hlf   = lane >> 4u;
    const uint32_t l_idx   = lane & 15u;
    const uint32_t wm_base = (wave >> 2u) * WM_TILES;
    const uint32_t wn_tile = wave & 3u;

    alignas(16) __shared__ uint4 s_x[BM][16]; // 8 KiB (BM=32) or 16 KiB (BM=64)
    alignas(16) __shared__ uint4 s_w[64][16]; // 16 KiB -> total <= 32 KiB (2 WGs/CU!)

    const uint32_t xm      = tid >> 4u; // 0..15
    const uint32_t xc8     = tid & 15u; // 0..15 (256 B coalesced)
    const uint32_t wn_r    = tid >> 2u; // 0..63
    const uint32_t wc32    = tid & 3u;  // 0..3  (64 B coalesced)
    const bool     wn_live = (n_base + wn_r) < N;
    const uint32_t gr      = row_offset_w + (wn_live ? (n_base + wn_r) : (N - 1u));
    const uint8_t* w_row   = w      + static_cast<uint64_t>(gr) * (K >> 1u);
    const uint8_t* sc_row  = sc_fp8 + static_cast<uint64_t>(gr) * (K >> 4u);

    df_v8f32 acc[WM_TILES];
    #pragma unroll
    for (uint32_t mt = 0u; mt < WM_TILES; ++mt) {
        acc[mt] = df_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    const uint32_t n_row = wn_tile * 16u + l_idx;

    for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
        #pragma unroll
        for (uint32_t it = 0u; it < (BM / 16u); ++it) {
            const uint32_t m_loc = xm + it * 16u;
            const uint32_t gm    = m_base + m_loc;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (gm < M) {
                xv = *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(gm) * K + k0 + xc8 * 8u);
            }
            s_x[m_loc][xc8 ^ (m_loc & 7u)] = xv;
        }

        if (wn_live) {
            const uint4    w4  = *reinterpret_cast<const uint4*>(w_row + (k0 >> 1u) + wc32 * 16u);
            const uint16_t s16 = *reinterpret_cast<const uint16_t*>(sc_row + (k0 >> 4u) + wc32 * 2u);
            const float    sf0 = df_modelopt_scale_f32(s16 & 0xFFu);
            const float    sf1 = df_modelopt_scale_f32(s16 >> 8u);
            const uint32_t b8  = wc32 * 4u;
            const uint32_t sw  = wn_r & 7u;
            s_w[wn_r][(b8 + 0u) ^ sw] = df_e2m1_scaled_to_u4bf16(w4.x, sf0);
            s_w[wn_r][(b8 + 1u) ^ sw] = df_e2m1_scaled_to_u4bf16(w4.y, sf0);
            s_w[wn_r][(b8 + 2u) ^ sw] = df_e2m1_scaled_to_u4bf16(w4.z, sf1);
            s_w[wn_r][(b8 + 3u) ^ sw] = df_e2m1_scaled_to_u4bf16(w4.w, sf1);
        } else {
            const uint32_t b8 = wc32 * 4u;
            const uint32_t sw = wn_r & 7u;
            s_w[wn_r][(b8 + 0u) ^ sw] = make_uint4(0u, 0u, 0u, 0u);
            s_w[wn_r][(b8 + 1u) ^ sw] = make_uint4(0u, 0u, 0u, 0u);
            s_w[wn_r][(b8 + 2u) ^ sw] = make_uint4(0u, 0u, 0u, 0u);
            s_w[wn_r][(b8 + 3u) ^ sw] = make_uint4(0u, 0u, 0u, 0u);
        }
        df_lds_barrier();

        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint32_t c8 = ks * 2u + h_hlf;
            const df_v8bf16 wf = df_u4_to_v8bf16(s_w[n_row][c8 ^ (n_row & 7u)]);
            #pragma unroll
            for (uint32_t mt = 0u; mt < WM_TILES; ++mt) {
                const uint32_t m_row = (wm_base + mt) * 16u + l_idx;
                const df_v8bf16 xf = df_u4_to_v8bf16(s_x[m_row][c8 ^ (m_row & 7u)]);
                acc[mt] = df_wmma_bf16_16x16x16(wf, xf, acc[mt]);
            }
        }
        df_lds_barrier();
    }

    const uint32_t col0 = n_base + wn_tile * 16u + h_hlf * 8u;
    #pragma unroll
    for (uint32_t mt = 0u; mt < WM_TILES; ++mt) {
        const uint32_t gm = m_base + (wm_base + mt) * 16u + l_idx;
        if (gm < M) {
            float vals[8];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t c   = col0 + j;
                const float    sc2 = (c < seg0_n) ? sc2_0 : ((c < seg1_n) ? sc2_1 : sc2_2);
                vals[j] = acc[mt][j] * sc2;
            }
            df_wmma_store_row8(out_raw, static_cast<uint64_t>(gm) * N, col0, N, vals, out_f32);
        }
    }
}

template <uint32_t BM>
__global__ __launch_bounds__(256, 2) void k_dflash_linear_bf16_wmma(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    void* __restrict__           out_raw,
    uint32_t                     M,
    uint32_t                     N,
    uint32_t                     K,
    uint32_t                     row_offset_w,
    bool                         out_f32) {
    static_assert(BM == 16u || BM == 32u || BM == 64u, "BM must be 16, 32, or 64");
    constexpr uint32_t WM_TILES = (BM == 64u) ? 2u : 1u;
    constexpr bool     K_SPLIT  = (BM == 16u);

    const uint32_t n_base = blockIdx.x * 64u;
    const uint32_t m_base = blockIdx.y * BM;
    if (n_base >= N || m_base >= M) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t wave    = tid >> 5u; // 0..7
    const uint32_t lane    = tid & 31u;
    const uint32_t h_hlf   = lane >> 4u;
    const uint32_t l_idx   = lane & 15u;
    const uint32_t wn_tile = wave & 3u;
    const uint32_t w_grp   = wave >> 2u; // K-half for BM=16, M-half for BM=32/64

    alignas(16) __shared__ uint4 s_x[BM][16];
    alignas(16) __shared__ uint4 s_w[64][16];

    const uint32_t r16 = tid >> 4u; // 0..15
    const uint32_t c8  = tid & 15u; // 0..15 (256 B coalesced)

    df_v8f32 acc[WM_TILES];
    #pragma unroll
    for (uint32_t mt = 0u; mt < WM_TILES; ++mt) {
        acc[mt] = df_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    const uint32_t n_row = wn_tile * 16u + l_idx;

    for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
        #pragma unroll
        for (uint32_t it = 0u; it < (BM / 16u); ++it) {
            const uint32_t m_loc = r16 + it * 16u;
            const uint32_t gm    = m_base + m_loc;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (gm < M) {
                xv = *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(gm) * K + k0 + c8 * 8u);
            }
            s_x[m_loc][c8 ^ (m_loc & 7u)] = xv;
        }
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t n_loc = r16 + it * 16u;
            const uint32_t gn    = n_base + n_loc;
            uint4 wv = make_uint4(0u, 0u, 0u, 0u);
            if (gn < N) {
                wv = *reinterpret_cast<const uint4*>(w + static_cast<uint64_t>(row_offset_w + gn) * K + k0 + c8 * 8u);
            }
            s_w[n_loc][c8 ^ (n_loc & 7u)] = wv;
        }
        df_lds_barrier();

        if constexpr (K_SPLIT) {
            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t kc = w_grp * 8u + ks * 2u + h_hlf;
                const df_v8bf16 wf = df_u4_to_v8bf16(s_w[n_row][kc ^ (n_row & 7u)]);
                const df_v8bf16 xf = df_u4_to_v8bf16(s_x[l_idx][kc ^ (l_idx & 7u)]);
                acc[0] = df_wmma_bf16_16x16x16(wf, xf, acc[0]);
            }
        } else {
            const uint32_t wm_base = w_grp * WM_TILES;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const uint32_t kc = ks * 2u + h_hlf;
                const df_v8bf16 wf = df_u4_to_v8bf16(s_w[n_row][kc ^ (n_row & 7u)]);
                #pragma unroll
                for (uint32_t mt = 0u; mt < WM_TILES; ++mt) {
                    const uint32_t m_row = (wm_base + mt) * 16u + l_idx;
                    const df_v8bf16 xf = df_u4_to_v8bf16(s_x[m_row][kc ^ (m_row & 7u)]);
                    acc[mt] = df_wmma_bf16_16x16x16(wf, xf, acc[mt]);
                }
            }
        }
        df_lds_barrier();
    }

    const uint32_t col0 = n_base + wn_tile * 16u + h_hlf * 8u;
    if constexpr (K_SPLIT) {
        float* s_red = reinterpret_cast<float*>(&s_w[0][0]); // 4 * 16 * 16 * 4 = 4 KiB <= 16 KiB
        const uint32_t red_off = (wn_tile * 16u + l_idx) * 16u + h_hlf * 8u;
        if (w_grp == 1u) {
            auto* d4 = reinterpret_cast<float4*>(s_red + red_off);
            d4[0] = make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
            d4[1] = make_float4(acc[0][4], acc[0][5], acc[0][6], acc[0][7]);
        }
        df_lds_barrier();
        if (w_grp == 0u && (m_base + l_idx) < M) {
            const auto* r4 = reinterpret_cast<const float4*>(s_red + red_off);
            const float4 p0 = r4[0];
            const float4 p1 = r4[1];
            float vals[8] = {
                acc[0][0] + p0.x, acc[0][1] + p0.y, acc[0][2] + p0.z, acc[0][3] + p0.w,
                acc[0][4] + p1.x, acc[0][5] + p1.y, acc[0][6] + p1.z, acc[0][7] + p1.w
            };
            df_wmma_store_row8(out_raw, static_cast<uint64_t>(m_base + l_idx) * N, col0, N, vals, out_f32);
        }
    } else {
        const uint32_t wm_base = w_grp * WM_TILES;
        #pragma unroll
        for (uint32_t mt = 0u; mt < WM_TILES; ++mt) {
            const uint32_t gm = m_base + (wm_base + mt) * 16u + l_idx;
            if (gm < M) {
                float vals[8];
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) vals[j] = acc[mt][j];
                df_wmma_store_row8(out_raw, static_cast<uint64_t>(gm) * N, col0, N, vals, out_f32);
            }
        }
    }
}

__global__ __launch_bounds__(128, 4) void k_dflash_swiglu_nvfp4_wmma_bm16(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__  w_gu,
    const uint8_t* __restrict__  sc_gu,
    uint16_t* __restrict__       out_mid,
    uint32_t                     M,
    uint32_t                     I,
    uint32_t                     H,
    float                        sc2_gate,
    float                        sc2_up) {
    const uint32_t n_base = blockIdx.x * 32u;
    const uint32_t m_base = blockIdx.y * 16u;
    if (n_base >= I || m_base >= M) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t wave    = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t h_hlf   = lane >> 4u;
    const uint32_t l_idx   = lane & 15u;
    const uint32_t wn_tile = wave & 1u;
    const uint32_t wk_half = wave >> 1u;

    alignas(16) __shared__ uint4 s_x[16][16]; // 4 KiB
    alignas(16) __shared__ uint4 s_w[32][16]; // 8 KiB (reused for gate, then up, then reduction!)

    const uint32_t xm      = tid >> 4u;
    const uint32_t xc8     = tid & 15u;
    const uint32_t wn_r    = tid >> 2u;
    const uint32_t wc32    = tid & 3u;
    const bool     wn_live = (n_base + wn_r) < I;
    const uint32_t gn_cl   = wn_live ? (n_base + wn_r) : (I - 1u);
    const uint8_t* wg_row  = w_gu  + static_cast<uint64_t>(gn_cl)     * (H >> 1u);
    const uint8_t* wu_row  = w_gu  + static_cast<uint64_t>(I + gn_cl) * (H >> 1u);
    const uint8_t* sg_row  = sc_gu + static_cast<uint64_t>(gn_cl)     * (H >> 4u);
    const uint8_t* su_row  = sc_gu + static_cast<uint64_t>(I + gn_cl) * (H >> 4u);

    df_v8f32 acc_g = df_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    df_v8f32 acc_u = df_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t n_row = wn_tile * 16u + l_idx;

    for (uint32_t k0 = 0u; k0 < H; k0 += 128u) {
        #pragma unroll
        for (uint32_t it = 0u; it < 2u; ++it) {
            const uint32_t m_loc = xm + it * 8u;
            const uint32_t gm    = m_base + m_loc;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (gm < M) {
                xv = *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(gm) * H + k0 + xc8 * 8u);
            }
            s_x[m_loc][xc8 ^ (m_loc & 7u)] = xv;
        }

        // Gate weights
        if (wn_live) {
            const uint4    w4  = *reinterpret_cast<const uint4*>(wg_row + (k0 >> 1u) + wc32 * 16u);
            const uint16_t s16 = *reinterpret_cast<const uint16_t*>(sg_row + (k0 >> 4u) + wc32 * 2u);
            const float    sf0 = df_modelopt_scale_f32(s16 & 0xFFu);
            const float    sf1 = df_modelopt_scale_f32(s16 >> 8u);
            const uint32_t b8  = wc32 * 4u;
            const uint32_t sw  = wn_r & 7u;
            s_w[wn_r][(b8 + 0u) ^ sw] = df_e2m1_scaled_to_u4bf16(w4.x, sf0);
            s_w[wn_r][(b8 + 1u) ^ sw] = df_e2m1_scaled_to_u4bf16(w4.y, sf0);
            s_w[wn_r][(b8 + 2u) ^ sw] = df_e2m1_scaled_to_u4bf16(w4.z, sf1);
            s_w[wn_r][(b8 + 3u) ^ sw] = df_e2m1_scaled_to_u4bf16(w4.w, sf1);
        } else {
            const uint32_t b8 = wc32 * 4u;
            const uint32_t sw = wn_r & 7u;
            s_w[wn_r][(b8 + 0u) ^ sw] = make_uint4(0u, 0u, 0u, 0u);
            s_w[wn_r][(b8 + 1u) ^ sw] = make_uint4(0u, 0u, 0u, 0u);
            s_w[wn_r][(b8 + 2u) ^ sw] = make_uint4(0u, 0u, 0u, 0u);
            s_w[wn_r][(b8 + 3u) ^ sw] = make_uint4(0u, 0u, 0u, 0u);
        }
        df_lds_barrier();

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t c8 = wk_half * 8u + ks * 2u + h_hlf;
            const df_v8bf16 wf = df_u4_to_v8bf16(s_w[n_row][c8 ^ (n_row & 7u)]);
            const df_v8bf16 xf = df_u4_to_v8bf16(s_x[l_idx][c8 ^ (l_idx & 7u)]);
            acc_g = df_wmma_bf16_16x16x16(wf, xf, acc_g);
        }
        df_lds_barrier();

        // Up weights (reuses s_x!)
        if (wn_live) {
            const uint4    w4  = *reinterpret_cast<const uint4*>(wu_row + (k0 >> 1u) + wc32 * 16u);
            const uint16_t s16 = *reinterpret_cast<const uint16_t*>(su_row + (k0 >> 4u) + wc32 * 2u);
            const float    sf0 = df_modelopt_scale_f32(s16 & 0xFFu);
            const float    sf1 = df_modelopt_scale_f32(s16 >> 8u);
            const uint32_t b8  = wc32 * 4u;
            const uint32_t sw  = wn_r & 7u;
            s_w[wn_r][(b8 + 0u) ^ sw] = df_e2m1_scaled_to_u4bf16(w4.x, sf0);
            s_w[wn_r][(b8 + 1u) ^ sw] = df_e2m1_scaled_to_u4bf16(w4.y, sf0);
            s_w[wn_r][(b8 + 2u) ^ sw] = df_e2m1_scaled_to_u4bf16(w4.z, sf1);
            s_w[wn_r][(b8 + 3u) ^ sw] = df_e2m1_scaled_to_u4bf16(w4.w, sf1);
        } else {
            const uint32_t b8 = wc32 * 4u;
            const uint32_t sw = wn_r & 7u;
            s_w[wn_r][(b8 + 0u) ^ sw] = make_uint4(0u, 0u, 0u, 0u);
            s_w[wn_r][(b8 + 1u) ^ sw] = make_uint4(0u, 0u, 0u, 0u);
            s_w[wn_r][(b8 + 2u) ^ sw] = make_uint4(0u, 0u, 0u, 0u);
            s_w[wn_r][(b8 + 3u) ^ sw] = make_uint4(0u, 0u, 0u, 0u);
        }
        df_lds_barrier();

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t c8 = wk_half * 8u + ks * 2u + h_hlf;
            const df_v8bf16 wf = df_u4_to_v8bf16(s_w[n_row][c8 ^ (n_row & 7u)]);
            const df_v8bf16 xf = df_u4_to_v8bf16(s_x[l_idx][c8 ^ (l_idx & 7u)]);
            acc_u = df_wmma_bf16_16x16x16(wf, xf, acc_u);
        }
        df_lds_barrier();
    }

    // Reduce gate & up across wk_half (4 KiB inside 8 KiB s_w!)
    float* s_red = reinterpret_cast<float*>(&s_w[0][0]);
    const uint32_t red_g = (wn_tile * 16u + l_idx) * 16u + h_hlf * 8u;
    const uint32_t red_u = 512u + red_g;
    if (wk_half == 1u) {
        auto* dg = reinterpret_cast<float4*>(s_red + red_g);
        auto* du = reinterpret_cast<float4*>(s_red + red_u);
        dg[0] = make_float4(acc_g[0], acc_g[1], acc_g[2], acc_g[3]);
        dg[1] = make_float4(acc_g[4], acc_g[5], acc_g[6], acc_g[7]);
        du[0] = make_float4(acc_u[0], acc_u[1], acc_u[2], acc_u[3]);
        du[1] = make_float4(acc_u[4], acc_u[5], acc_u[6], acc_u[7]);
    }
    df_lds_barrier();

    if (wk_half == 0u && (m_base + l_idx) < M) {
        const auto* rg = reinterpret_cast<const float4*>(s_red + red_g);
        const auto* ru = reinterpret_cast<const float4*>(s_red + red_u);
        const float4 pg0 = rg[0], pg1 = rg[1];
        const float4 pu0 = ru[0], pu1 = ru[1];
        const float g_arr[8] = {
            (acc_g[0] + pg0.x) * sc2_gate, (acc_g[1] + pg0.y) * sc2_gate,
            (acc_g[2] + pg0.z) * sc2_gate, (acc_g[3] + pg0.w) * sc2_gate,
            (acc_g[4] + pg1.x) * sc2_gate, (acc_g[5] + pg1.y) * sc2_gate,
            (acc_g[6] + pg1.z) * sc2_gate, (acc_g[7] + pg1.w) * sc2_gate
        };
        const float u_arr[8] = {
            (acc_u[0] + pu0.x) * sc2_up, (acc_u[1] + pu0.y) * sc2_up,
            (acc_u[2] + pu0.z) * sc2_up, (acc_u[3] + pu0.w) * sc2_up,
            (acc_u[4] + pu1.x) * sc2_up, (acc_u[5] + pu1.y) * sc2_up,
            (acc_u[6] + pu1.z) * sc2_up, (acc_u[7] + pu1.w) * sc2_up
        };
        float vals[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float sg = g_arr[j];
            vals[j] = (sg * (1.0f / (1.0f + expf(-sg)))) * u_arr[j];
        }
        const uint32_t col0 = n_base + wn_tile * 16u + h_hlf * 8u;
        df_wmma_store_row8(out_mid, static_cast<uint64_t>(m_base + l_idx) * I, col0, I, vals, /*out_f32=*/false);
    }
}

template <uint32_t BM>
__global__ __launch_bounds__(256, 2) void k_dflash_swiglu_nvfp4_wmma_big(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__  w_gu,
    const uint8_t* __restrict__  sc_gu,
    uint16_t* __restrict__       out_mid,
    uint32_t                     M,
    uint32_t                     I,
    uint32_t                     H,
    float                        sc2_gate,
    float                        sc2_up) {
    static_assert(BM == 32u || BM == 64u, "BM must be 32 or 64");
    constexpr uint32_t WM_TILES = BM / 32u;

    const uint32_t n_base = blockIdx.x * 64u;
    const uint32_t m_base = blockIdx.y * BM;
    if (n_base >= I || m_base >= M) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t wave    = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t h_hlf   = lane >> 4u;
    const uint32_t l_idx   = lane & 15u;
    const uint32_t wm_base = (wave >> 2u) * WM_TILES;
    const uint32_t wn_tile = wave & 3u;

    alignas(16) __shared__ uint4 s_x[BM][16];
    alignas(16) __shared__ uint4 s_w[64][16];

    const uint32_t xm      = tid >> 4u;
    const uint32_t xc8     = tid & 15u;
    const uint32_t wn_r    = tid >> 2u;
    const uint32_t wc32    = tid & 3u;
    const bool     wn_live = (n_base + wn_r) < I;
    const uint32_t gn_cl   = wn_live ? (n_base + wn_r) : (I - 1u);
    const uint8_t* wg_row  = w_gu  + static_cast<uint64_t>(gn_cl)     * (H >> 1u);
    const uint8_t* wu_row  = w_gu  + static_cast<uint64_t>(I + gn_cl) * (H >> 1u);
    const uint8_t* sg_row  = sc_gu + static_cast<uint64_t>(gn_cl)     * (H >> 4u);
    const uint8_t* su_row  = sc_gu + static_cast<uint64_t>(I + gn_cl) * (H >> 4u);

    df_v8f32 acc_g[WM_TILES];
    df_v8f32 acc_u[WM_TILES];
    #pragma unroll
    for (uint32_t mt = 0u; mt < WM_TILES; ++mt) {
        acc_g[mt] = df_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        acc_u[mt] = df_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    const uint32_t n_row = wn_tile * 16u + l_idx;

    for (uint32_t k0 = 0u; k0 < H; k0 += 128u) {
        #pragma unroll
        for (uint32_t it = 0u; it < (BM / 16u); ++it) {
            const uint32_t m_loc = xm + it * 16u;
            const uint32_t gm    = m_base + m_loc;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (gm < M) {
                xv = *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(gm) * H + k0 + xc8 * 8u);
            }
            s_x[m_loc][xc8 ^ (m_loc & 7u)] = xv;
        }

        // Gate weights
        if (wn_live) {
            const uint4    w4  = *reinterpret_cast<const uint4*>(wg_row + (k0 >> 1u) + wc32 * 16u);
            const uint16_t s16 = *reinterpret_cast<const uint16_t*>(sg_row + (k0 >> 4u) + wc32 * 2u);
            const float    sf0 = df_modelopt_scale_f32(s16 & 0xFFu);
            const float    sf1 = df_modelopt_scale_f32(s16 >> 8u);
            const uint32_t b8  = wc32 * 4u;
            const uint32_t sw  = wn_r & 7u;
            s_w[wn_r][(b8 + 0u) ^ sw] = df_e2m1_scaled_to_u4bf16(w4.x, sf0);
            s_w[wn_r][(b8 + 1u) ^ sw] = df_e2m1_scaled_to_u4bf16(w4.y, sf0);
            s_w[wn_r][(b8 + 2u) ^ sw] = df_e2m1_scaled_to_u4bf16(w4.z, sf1);
            s_w[wn_r][(b8 + 3u) ^ sw] = df_e2m1_scaled_to_u4bf16(w4.w, sf1);
        } else {
            const uint32_t b8 = wc32 * 4u;
            const uint32_t sw = wn_r & 7u;
            s_w[wn_r][(b8 + 0u) ^ sw] = make_uint4(0u, 0u, 0u, 0u);
            s_w[wn_r][(b8 + 1u) ^ sw] = make_uint4(0u, 0u, 0u, 0u);
            s_w[wn_r][(b8 + 2u) ^ sw] = make_uint4(0u, 0u, 0u, 0u);
            s_w[wn_r][(b8 + 3u) ^ sw] = make_uint4(0u, 0u, 0u, 0u);
        }
        df_lds_barrier();

        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint32_t c8 = ks * 2u + h_hlf;
            const df_v8bf16 wf = df_u4_to_v8bf16(s_w[n_row][c8 ^ (n_row & 7u)]);
            #pragma unroll
            for (uint32_t mt = 0u; mt < WM_TILES; ++mt) {
                const uint32_t m_row = (wm_base + mt) * 16u + l_idx;
                const df_v8bf16 xf = df_u4_to_v8bf16(s_x[m_row][c8 ^ (m_row & 7u)]);
                acc_g[mt] = df_wmma_bf16_16x16x16(wf, xf, acc_g[mt]);
            }
        }
        df_lds_barrier();

        // Up weights
        if (wn_live) {
            const uint4    w4  = *reinterpret_cast<const uint4*>(wu_row + (k0 >> 1u) + wc32 * 16u);
            const uint16_t s16 = *reinterpret_cast<const uint16_t*>(su_row + (k0 >> 4u) + wc32 * 2u);
            const float    sf0 = df_modelopt_scale_f32(s16 & 0xFFu);
            const float    sf1 = df_modelopt_scale_f32(s16 >> 8u);
            const uint32_t b8  = wc32 * 4u;
            const uint32_t sw  = wn_r & 7u;
            s_w[wn_r][(b8 + 0u) ^ sw] = df_e2m1_scaled_to_u4bf16(w4.x, sf0);
            s_w[wn_r][(b8 + 1u) ^ sw] = df_e2m1_scaled_to_u4bf16(w4.y, sf0);
            s_w[wn_r][(b8 + 2u) ^ sw] = df_e2m1_scaled_to_u4bf16(w4.z, sf1);
            s_w[wn_r][(b8 + 3u) ^ sw] = df_e2m1_scaled_to_u4bf16(w4.w, sf1);
        } else {
            const uint32_t b8 = wc32 * 4u;
            const uint32_t sw = wn_r & 7u;
            s_w[wn_r][(b8 + 0u) ^ sw] = make_uint4(0u, 0u, 0u, 0u);
            s_w[wn_r][(b8 + 1u) ^ sw] = make_uint4(0u, 0u, 0u, 0u);
            s_w[wn_r][(b8 + 2u) ^ sw] = make_uint4(0u, 0u, 0u, 0u);
            s_w[wn_r][(b8 + 3u) ^ sw] = make_uint4(0u, 0u, 0u, 0u);
        }
        df_lds_barrier();

        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint32_t c8 = ks * 2u + h_hlf;
            const df_v8bf16 wf = df_u4_to_v8bf16(s_w[n_row][c8 ^ (n_row & 7u)]);
            #pragma unroll
            for (uint32_t mt = 0u; mt < WM_TILES; ++mt) {
                const uint32_t m_row = (wm_base + mt) * 16u + l_idx;
                const df_v8bf16 xf = df_u4_to_v8bf16(s_x[m_row][c8 ^ (m_row & 7u)]);
                acc_u[mt] = df_wmma_bf16_16x16x16(wf, xf, acc_u[mt]);
            }
        }
        df_lds_barrier();
    }

    const uint32_t col0 = n_base + wn_tile * 16u + h_hlf * 8u;
    #pragma unroll
    for (uint32_t mt = 0u; mt < WM_TILES; ++mt) {
        const uint32_t gm = m_base + (wm_base + mt) * 16u + l_idx;
        if (gm < M) {
            float vals[8];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float sg = acc_g[mt][j] * sc2_gate;
                const float su = acc_u[mt][j] * sc2_up;
                vals[j] = (sg * (1.0f / (1.0f + expf(-sg)))) * su;
            }
            df_wmma_store_row8(out_mid, static_cast<uint64_t>(gm) * I, col0, I, vals, /*out_f32=*/false);
        }
    }
}

template <uint32_t BM>
__global__ __launch_bounds__(256, 2) void k_dflash_swiglu_bf16_wmma(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w_gu,
    uint16_t* __restrict__       out_mid,
    uint32_t                     M,
    uint32_t                     I,
    uint32_t                     H) {
    static_assert(BM == 32u || BM == 64u, "BM must be 32 or 64");
    constexpr uint32_t WM_TILES = BM / 32u;

    const uint32_t n_base = blockIdx.x * 64u;
    const uint32_t m_base = blockIdx.y * BM;
    if (n_base >= I || m_base >= M) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t wave    = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t h_hlf   = lane >> 4u;
    const uint32_t l_idx   = lane & 15u;
    const uint32_t wm_base = (wave >> 2u) * WM_TILES;
    const uint32_t wn_tile = wave & 3u;

    alignas(16) __shared__ uint4 s_x[BM][16];
    alignas(16) __shared__ uint4 s_w[64][16];

    const uint32_t r16 = tid >> 4u;
    const uint32_t c8  = tid & 15u;

    df_v8f32 acc_g[WM_TILES];
    df_v8f32 acc_u[WM_TILES];
    #pragma unroll
    for (uint32_t mt = 0u; mt < WM_TILES; ++mt) {
        acc_g[mt] = df_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        acc_u[mt] = df_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    const uint32_t n_row = wn_tile * 16u + l_idx;

    for (uint32_t k0 = 0u; k0 < H; k0 += 128u) {
        #pragma unroll
        for (uint32_t it = 0u; it < (BM / 16u); ++it) {
            const uint32_t m_loc = r16 + it * 16u;
            const uint32_t gm    = m_base + m_loc;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (gm < M) xv = *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(gm) * H + k0 + c8 * 8u);
            s_x[m_loc][c8 ^ (m_loc & 7u)] = xv;
        }
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t n_loc = r16 + it * 16u;
            const uint32_t gn    = n_base + n_loc;
            uint4 wv = make_uint4(0u, 0u, 0u, 0u);
            if (gn < I) wv = *reinterpret_cast<const uint4*>(w_gu + static_cast<uint64_t>(gn) * H + k0 + c8 * 8u);
            s_w[n_loc][c8 ^ (n_loc & 7u)] = wv;
        }
        df_lds_barrier();
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint32_t kc = ks * 2u + h_hlf;
            const df_v8bf16 wf = df_u4_to_v8bf16(s_w[n_row][kc ^ (n_row & 7u)]);
            #pragma unroll
            for (uint32_t mt = 0u; mt < WM_TILES; ++mt) {
                const uint32_t m_row = (wm_base + mt) * 16u + l_idx;
                acc_g[mt] = df_wmma_bf16_16x16x16(wf, df_u4_to_v8bf16(s_x[m_row][kc ^ (m_row & 7u)]), acc_g[mt]);
            }
        }
        df_lds_barrier();
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t n_loc = r16 + it * 16u;
            const uint32_t gn    = n_base + n_loc;
            uint4 wv = make_uint4(0u, 0u, 0u, 0u);
            if (gn < I) wv = *reinterpret_cast<const uint4*>(w_gu + static_cast<uint64_t>(I + gn) * H + k0 + c8 * 8u);
            s_w[n_loc][c8 ^ (n_loc & 7u)] = wv;
        }
        df_lds_barrier();
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint32_t kc = ks * 2u + h_hlf;
            const df_v8bf16 wf = df_u4_to_v8bf16(s_w[n_row][kc ^ (n_row & 7u)]);
            #pragma unroll
            for (uint32_t mt = 0u; mt < WM_TILES; ++mt) {
                const uint32_t m_row = (wm_base + mt) * 16u + l_idx;
                acc_u[mt] = df_wmma_bf16_16x16x16(wf, df_u4_to_v8bf16(s_x[m_row][kc ^ (m_row & 7u)]), acc_u[mt]);
            }
        }
        df_lds_barrier();
    }

    const uint32_t col0 = n_base + wn_tile * 16u + h_hlf * 8u;
    #pragma unroll
    for (uint32_t mt = 0u; mt < WM_TILES; ++mt) {
        const uint32_t gm = m_base + (wm_base + mt) * 16u + l_idx;
        if (gm < M) {
            float vals[8];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float sg = acc_g[mt][j];
                vals[j] = (sg * (1.0f / (1.0f + expf(-sg)))) * acc_u[mt][j];
            }
            df_wmma_store_row8(out_mid, static_cast<uint64_t>(gm) * I, col0, I, vals, /*out_f32=*/false);
        }
    }
}

// ============================================================================
// 3. Vectorized Grouped Dynamic Causal Convolution (`kernel_size=2`, `group_size=16`)
//    All 8 elements of each aligned `uint4` chunk belong to the SAME group (`c8 >> 4u`),
//    giving 8x fewer `dyn_kp` loads, 16B coalesced loads/stores, `g_inv = 0`, `PRIV = 0`!
// ============================================================================
__global__ void k_dflash_dyn_conv_vec8(const uint16_t* __restrict__ x,
                                       const uint16_t* __restrict__ dyn_kp,
                                       const uint16_t* __restrict__ base_k,
                                       uint16_t* __restrict__       out,
                                       uint32_t                     T,
                                       uint32_t                     H,
                                       uint32_t                     G,
                                       uint32_t                     K_conv,
                                       uint32_t                     branch_idx,
                                       uint32_t                     seq_len) {
    const uint32_t c8_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t      = blockIdx.y;
    const uint32_t n8     = H >> 3u;
    if (c8_idx >= n8 || t >= T) return;

    const uint32_t c8        = c8_idx * 8u;
    const uint32_t g         = c8 >> 4u; // group_size = 16 -> all 8 elems share 1 group!
    const uint32_t kp_stride = 2u * K_conv * G;
    const uint64_t base_off  = static_cast<uint64_t>(branch_idx) * (static_cast<uint64_t>(K_conv) * H);
    const uint64_t dyn_off   = static_cast<uint64_t>(t) * kp_stride +
                               static_cast<uint64_t>(branch_idx) * (static_cast<uint64_t>(K_conv) * G);
    const uint64_t row_off   = static_cast<uint64_t>(t) * H + c8;

    const uint4  v0u = *reinterpret_cast<const uint4*>(x + row_off);
    const uint4  b0u = *reinterpret_cast<const uint4*>(base_k + base_off + c8);
    const float  dk0 = bf16_to_f32(dyn_kp[dyn_off + g]);

    const float4 v0a = make_float4(bf_lo(v0u.x), bf_hi(v0u.x), bf_lo(v0u.y), bf_hi(v0u.y));
    const float4 v0b = make_float4(bf_lo(v0u.z), bf_hi(v0u.z), bf_lo(v0u.w), bf_hi(v0u.w));
    const float4 b0a = make_float4(bf_lo(b0u.x), bf_hi(b0u.x), bf_lo(b0u.y), bf_hi(b0u.y));
    const float4 b0b = make_float4(bf_lo(b0u.z), bf_hi(b0u.z), bf_lo(b0u.w), bf_hi(b0u.w));

    float4 acc0 = make_float4(b0a.x * v0a.x + dk0 * v0a.x, b0a.y * v0a.y + dk0 * v0a.y,
                              b0a.z * v0a.z + dk0 * v0a.z, b0a.w * v0a.w + dk0 * v0a.w);
    float4 acc1 = make_float4(b0b.x * v0b.x + dk0 * v0b.x, b0b.y * v0b.y + dk0 * v0b.y,
                              b0b.z * v0b.z + dk0 * v0b.z, b0b.w * v0b.w + dk0 * v0b.w);

    const uint32_t t_local = (seq_len > 0u) ? (t % seq_len) : t;
    if (K_conv >= 2u && t_local > 0u) {
        const uint4  v1u = *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(t - 1u) * H + c8);
        const uint4  b1u = *reinterpret_cast<const uint4*>(base_k + base_off + H + c8);
        const float  dk1 = bf16_to_f32(dyn_kp[dyn_off + G + g]);
        const float4 v1a = make_float4(bf_lo(v1u.x), bf_hi(v1u.x), bf_lo(v1u.y), bf_hi(v1u.y));
        const float4 v1b = make_float4(bf_lo(v1u.z), bf_hi(v1u.z), bf_lo(v1u.w), bf_hi(v1u.w));
        const float4 b1a = make_float4(bf_lo(b1u.x), bf_hi(b1u.x), bf_lo(b1u.y), bf_hi(b1u.y));
        const float4 b1b = make_float4(bf_lo(b1u.z), bf_hi(b1u.z), bf_lo(b1u.w), bf_hi(b1u.w));
        acc0.x += b1a.x * v1a.x + dk1 * v1a.x; acc0.y += b1a.y * v1a.y + dk1 * v1a.y;
        acc0.z += b1a.z * v1a.z + dk1 * v1a.z; acc0.w += b1a.w * v1a.w + dk1 * v1a.w;
        acc1.x += b1b.x * v1b.x + dk1 * v1b.x; acc1.y += b1b.y * v1b.y + dk1 * v1b.y;
        acc1.z += b1b.z * v1b.z + dk1 * v1b.z; acc1.w += b1b.w * v1b.w + dk1 * v1b.w;
    }

    *reinterpret_cast<uint4*>(out + row_off) = make_uint4(
        pack_bf16x2(acc0.x, acc0.y), pack_bf16x2(acc0.z, acc0.w),
        pack_bf16x2(acc1.x, acc1.y), pack_bf16x2(acc1.z, acc1.w));
}

__global__ void k_dflash_dyn_conv(const uint16_t* x,
                                  const uint16_t* dyn_kp,
                                  const uint16_t* base_k,
                                  uint16_t*       out,
                                  uint32_t        T,
                                  uint32_t        H,
                                  uint32_t        G,
                                  uint32_t        K_conv,
                                  uint32_t        branch_idx,
                                  uint32_t        seq_len) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (c >= H || t >= T) return;

    const uint32_t g         = c >> 4u; // group_size = 16
    const uint32_t kp_stride = 2u * K_conv * G;
    const uint64_t base_off  = static_cast<uint64_t>(branch_idx) * (static_cast<uint64_t>(K_conv) * H);
    const uint64_t dyn_off   = static_cast<uint64_t>(t) * kp_stride +
                               static_cast<uint64_t>(branch_idx) * (static_cast<uint64_t>(K_conv) * G);

    const float v0  = bf16_to_f32(x[static_cast<uint64_t>(t) * H + c]);
    const float bk0 = bf16_to_f32(base_k[base_off + c]);
    const float dk0 = bf16_to_f32(dyn_kp[dyn_off + g]);
    float acc = bk0 * v0 + dk0 * v0;

    const uint32_t t_local = (seq_len > 0u) ? (t % seq_len) : t;
    if (K_conv >= 2u && t_local > 0u) {
        const float v1  = bf16_to_f32(x[static_cast<uint64_t>(t - 1u) * H + c]);
        const float bk1 = bf16_to_f32(base_k[base_off + H + c]);
        const float dk1 = bf16_to_f32(dyn_kp[dyn_off + G + g]);
        acc += bk1 * v1 + dk1 * v1;
    }
    out[static_cast<uint64_t>(t) * H + c] = f32_to_bf16(acc);
}

// Grid: (T, 1, 1), Block: (288, 1, 1) for H==2304 else (256, 1, 1) (`PRIV = 0`, `g_inv = 0`)
__global__ void k_dflash_dyn_conv_res_norm(const uint16_t* x,
                                           const uint16_t* dyn_kp,
                                           const uint16_t* base_k,
                                           const uint16_t* residual,
                                           const uint16_t* norm_w,
                                           uint16_t*       out_res,
                                           uint16_t*       out_norm,
                                           uint32_t        T,
                                           uint32_t        H,
                                           uint32_t        G,
                                           uint32_t        K_conv,
                                           uint32_t        branch_idx,
                                           uint32_t        seq_len,
                                           uint32_t        pack_k,
                                           float           eps) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t nwaves = blockDim.x >> 5u;

    const uint32_t kp_stride  = 2u * K_conv * G;
    const uint64_t base_off   = static_cast<uint64_t>(branch_idx) * (static_cast<uint64_t>(K_conv) * H);
    const uint64_t dyn_off    = static_cast<uint64_t>(t) * kp_stride +
                                static_cast<uint64_t>(branch_idx) * (static_cast<uint64_t>(K_conv) * G);
    const uint32_t seq_stride = (seq_len > 0u) ? seq_len : T;
    const uint32_t t_local    = (seq_len > 0u) ? (t % seq_len) : t;

    const bool fast_d2304 = (H == kHiddenSize) && (blockDim.x == 288u);
    float4 y0{}, y1{};
    float  ss = 0.0f;

    if (fast_d2304) {
        const uint32_t c8      = tid * 8u;
        const uint32_t g       = c8 >> 4u;
        const uint64_t row_off = static_cast<uint64_t>(t) * H + c8;
        const uint4    v0u     = *reinterpret_cast<const uint4*>(x + row_off);
        const uint4    b0u     = *reinterpret_cast<const uint4*>(base_k + base_off + c8);
        const float    dk0     = bf16_to_f32(dyn_kp[dyn_off + g]);

        const float4 v0a = make_float4(bf_lo(v0u.x), bf_hi(v0u.x), bf_lo(v0u.y), bf_hi(v0u.y));
        const float4 v0b = make_float4(bf_lo(v0u.z), bf_hi(v0u.z), bf_lo(v0u.w), bf_hi(v0u.w));
        const float4 b0a = make_float4(bf_lo(b0u.x), bf_hi(b0u.x), bf_lo(b0u.y), bf_hi(b0u.y));
        const float4 b0b = make_float4(bf_lo(b0u.z), bf_hi(b0u.z), bf_lo(b0u.w), bf_hi(b0u.w));

        y0 = make_float4(b0a.x * v0a.x + dk0 * v0a.x, b0a.y * v0a.y + dk0 * v0a.y,
                         b0a.z * v0a.z + dk0 * v0a.z, b0a.w * v0a.w + dk0 * v0a.w);
        y1 = make_float4(b0b.x * v0b.x + dk0 * v0b.x, b0b.y * v0b.y + dk0 * v0b.y,
                         b0b.z * v0b.z + dk0 * v0b.z, b0b.w * v0b.w + dk0 * v0b.w);

        if (K_conv >= 2u && t_local > 0u) {
            const uint4  v1u = *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(t - 1u) * H + c8);
            const uint4  b1u = *reinterpret_cast<const uint4*>(base_k + base_off + H + c8);
            const float  dk1 = bf16_to_f32(dyn_kp[dyn_off + G + g]);
            const float4 v1a = make_float4(bf_lo(v1u.x), bf_hi(v1u.x), bf_lo(v1u.y), bf_hi(v1u.y));
            const float4 v1b = make_float4(bf_lo(v1u.z), bf_hi(v1u.z), bf_lo(v1u.w), bf_hi(v1u.w));
            const float4 b1a = make_float4(bf_lo(b1u.x), bf_hi(b1u.x), bf_lo(b1u.y), bf_hi(b1u.y));
            const float4 b1b = make_float4(bf_lo(b1u.z), bf_hi(b1u.z), bf_lo(b1u.w), bf_hi(b1u.w));
            y0.x += b1a.x * v1a.x + dk1 * v1a.x; y0.y += b1a.y * v1a.y + dk1 * v1a.y;
            y0.z += b1a.z * v1a.z + dk1 * v1a.z; y0.w += b1a.w * v1a.w + dk1 * v1a.w;
            y1.x += b1b.x * v1b.x + dk1 * v1b.x; y1.y += b1b.y * v1b.y + dk1 * v1b.y;
            y1.z += b1b.z * v1b.z + dk1 * v1b.z; y1.w += b1b.w * v1b.w + dk1 * v1b.w;
        }

        const uint4  ru = *reinterpret_cast<const uint4*>(residual + row_off);
        const float4 r0 = make_float4(bf_lo(ru.x), bf_hi(ru.x), bf_lo(ru.y), bf_hi(ru.y));
        const float4 r1 = make_float4(bf_lo(ru.z), bf_hi(ru.z), bf_lo(ru.w), bf_hi(ru.w));
        y0.x += r0.x; y0.y += r0.y; y0.z += r0.z; y0.w += r0.w;
        y1.x += r1.x; y1.y += r1.y; y1.z += r1.z; y1.w += r1.w;

        *reinterpret_cast<uint4*>(out_res + row_off) = make_uint4(
            pack_bf16x2(y0.x, y0.y), pack_bf16x2(y0.z, y0.w),
            pack_bf16x2(y1.x, y1.y), pack_bf16x2(y1.z, y1.w));
        ss = dot4_f32(y0, y0) + dot4_f32(y1, y1);
    } else {
        uint32_t ri = 0u;
        for (uint32_t c = tid; c < H; c += blockDim.x, ++ri) {
            const uint32_t g   = c >> 4u;
            const float    v0  = bf16_to_f32(x[static_cast<uint64_t>(t) * H + c]);
            const float    bk0 = bf16_to_f32(base_k[base_off + c]);
            const float    dk0 = bf16_to_f32(dyn_kp[dyn_off + g]);
            float acc = bk0 * v0 + dk0 * v0;
            if (K_conv >= 2u && t_local > 0u) {
                const float v1  = bf16_to_f32(x[static_cast<uint64_t>(t - 1u) * H + c]);
                const float bk1 = bf16_to_f32(base_k[base_off + H + c]);
                const float dk1 = bf16_to_f32(dyn_kp[dyn_off + G + g]);
                acc += bk1 * v1 + dk1 * v1;
            }
            acc += bf16_to_f32(residual[static_cast<uint64_t>(t) * H + c]);
            out_res[static_cast<uint64_t>(t) * H + c] = f32_to_bf16(acc);
            if      (ri == 0u) y0.x = acc;
            else if (ri == 1u) y0.y = acc;
            else if (ri == 2u) y0.z = acc;
            else if (ri == 3u) y0.w = acc;
            else if (ri == 4u) y1.x = acc;
            else if (ri == 5u) y1.y = acc;
            else if (ri == 6u) y1.z = acc;
            else if (ri == 7u) y1.w = acc;
            ss = fmaf(acc, acc, ss);
        }
    }
    ss = wave_sum_f32(ss);

    __shared__ float s_ss[9];
    __shared__ float s_inv;
    if (lane == 0u) s_ss[wave] = ss;
    df_lds_barrier();
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint32_t w = 0u; w < nwaves; ++w) tot += s_ss[w];
        s_inv = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    df_lds_barrier();
    const float inv_rms = s_inv;

    if (out_norm == nullptr || norm_w == nullptr) return;
    bool     write_norm = true;
    uint32_t dst_row    = t;
    if (pack_k > 0u) {
        const uint32_t b = t / seq_stride;
        const uint32_t s = t - b * seq_stride;
        write_norm = (s >= 1u && (s - 1u) < pack_k);
        dst_row    = b * pack_k + (s - 1u);
    }
    if (!write_norm) return;

    if (fast_d2304) {
        const uint32_t c8 = tid * 8u;
        const uint4    wu = *reinterpret_cast<const uint4*>(norm_w + c8);
        const float4   w0 = make_float4(bf_lo(wu.x), bf_hi(wu.x), bf_lo(wu.y), bf_hi(wu.y));
        const float4   w1 = make_float4(bf_lo(wu.z), bf_hi(wu.z), bf_lo(wu.w), bf_hi(wu.w));
        *reinterpret_cast<uint4*>(out_norm + static_cast<uint64_t>(dst_row) * H + c8) = make_uint4(
            pack_bf16x2(y0.x * inv_rms * w0.x, y0.y * inv_rms * w0.y),
            pack_bf16x2(y0.z * inv_rms * w0.z, y0.w * inv_rms * w0.w),
            pack_bf16x2(y1.x * inv_rms * w1.x, y1.y * inv_rms * w1.y),
            pack_bf16x2(y1.z * inv_rms * w1.z, y1.w * inv_rms * w1.w));
    } else {
        uint32_t ri = 0u;
        for (uint32_t c = tid; c < H; c += blockDim.x, ++ri) {
            float v = 0.0f;
            if      (ri == 0u) v = y0.x;
            else if (ri == 1u) v = y0.y;
            else if (ri == 2u) v = y0.z;
            else if (ri == 3u) v = y0.w;
            else if (ri == 4u) v = y1.x;
            else if (ri == 5u) v = y1.y;
            else if (ri == 6u) v = y1.z;
            else if (ri == 7u) v = y1.w;
            else               v = bf16_to_f32(out_res[static_cast<uint64_t>(t) * H + c]);
            out_norm[static_cast<uint64_t>(dst_row) * H + c] = f32_to_bf16(v * inv_rms * bf16_to_f32(norm_w[c]));
        }
    }
}

// ============================================================================
// 4. QK-RMSNorm + NeoX Half-Split RoPE (`theta = 10000.0`) + Ring KV Write
//    Grid: (total_heads, M, 1), Block: (128, 1, 1) (4 wave32s, 1 dim/thread, `g_inv = 0`)
// ============================================================================
__global__ void k_dflash_qk_rope_write_ring(const uint16_t*            qkv_in,
                                            const uint16_t*            q_norm_w,
                                            const uint16_t*            k_norm_w,
                                            uint16_t*                  q_out,
                                            uint16_t*                  kv_k,
                                            uint16_t*                  kv_v,
                                            uint32_t                   M,
                                            uint32_t                   pos0,
                                            uint32_t                   num_q_heads,
                                            uint32_t                   num_kv_heads,
                                            uint32_t                   head_dim,
                                            uint32_t                   ring_cap,
                                            bool                       has_q,
                                            float                      eps,
                                            float                      rope_theta,
                                            const DFlashStepParamsDev* d_step_params) {
    const uint32_t hs      = blockIdx.x;
    const uint32_t m       = blockIdx.y;
    const uint32_t tid     = threadIdx.x;
    const uint32_t wave    = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t q_heads = has_q ? num_q_heads : 0u;
    const uint32_t total_h = q_heads + 2u * num_kv_heads;
    if (m >= M || hs >= total_h || tid >= head_dim) return;

    const uint32_t eff_pos0   = (d_step_params != nullptr) ? d_step_params->anchor_pos : pos0;
    const uint32_t row_stride = total_h * head_dim;
    const uint32_t kv_dim     = num_kv_heads * head_dim;

    if (hs >= q_heads + num_kv_heads) {
        const uint32_t hk   = hs - (q_heads + num_kv_heads);
        const uint32_t slot = (eff_pos0 + m) % ring_cap;
        kv_v[static_cast<uint64_t>(slot) * kv_dim + static_cast<uint64_t>(hk) * head_dim + tid] =
            qkv_in[static_cast<uint64_t>(m) * row_stride + static_cast<uint64_t>(hs) * head_dim + tid];
        return;
    }

    const bool      is_q   = (hs < q_heads);
    const uint16_t* norm_w = is_q ? q_norm_w : k_norm_w;
    const float     x      = bf16_to_f32(qkv_in[static_cast<uint64_t>(m) * row_stride +
                                                static_cast<uint64_t>(hs) * head_dim + tid]);
    const float     ss     = wave_sum_f32(x * x);

    __shared__ float s_ss[4];
    __shared__ float s_inv;
    __shared__ float s_vec[128];
    if (lane == 0u) s_ss[wave] = ss;
    df_lds_barrier();
    if (tid == 0u) {
        const uint32_t n_waves = (head_dim + 31u) >> 5u;
        float tot = 0.0f;
        for (uint32_t w = 0u; w < n_waves; ++w) tot += s_ss[w];
        s_inv = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    df_lds_barrier();

    const float xn = x * s_inv * bf16_to_f32(norm_w[tid]);
    s_vec[tid] = xn;
    df_lds_barrier();

    // NeoX half-split RoPE: pair (d, d + head_dim/2)
    const uint32_t half_hd  = head_dim >> 1u;
    const uint32_t pair_idx = tid % half_hd;
    const uint32_t partner  = (tid < half_hd) ? (tid + half_hd) : (tid - half_hd);
    const float    sign     = (tid < half_hd) ? -1.0f : 1.0f;
    const float    inv_freq = expf(-logf(rope_theta) * static_cast<float>(2u * pair_idx) / static_cast<float>(head_dim));
    const float    angle    = static_cast<float>(eff_pos0 + m) * inv_freq;
    const float    rotated  = xn * cosf(angle) + sign * s_vec[partner] * sinf(angle);

    if (is_q) {
        q_out[static_cast<uint64_t>(m) * (num_q_heads * head_dim) + static_cast<uint64_t>(hs) * head_dim + tid] =
            f32_to_bf16(rotated);
    } else {
        const uint32_t hk   = hs - q_heads;
        const uint32_t slot = (eff_pos0 + m) % ring_cap;
        kv_k[static_cast<uint64_t>(slot) * kv_dim + static_cast<uint64_t>(hk) * head_dim + tid] =
            f32_to_bf16(rotated);
    }
}

// Multi-slot batched QK-RMSNorm + NeoX half-split RoPE + per-slot ring KV write (`g_inv = 0`).
// Grid: (total_heads, max_rows_per_slot, B), Block: (head_dim, 1, 1)
__global__ void k_dflash_qk_rope_write_ring_batch(const uint16_t*       qkv_in,
                                                  const uint16_t*       q_norm_w,
                                                  const uint16_t*       k_norm_w,
                                                  uint16_t*             q_out,
                                                  DFlashBatchLayerSlots slots,
                                                  uint32_t              num_q_heads,
                                                  uint32_t              num_kv_heads,
                                                  uint32_t              head_dim,
                                                  bool                  has_q,
                                                  float                 eps,
                                                  float                 rope_theta) {
    const uint32_t hs      = blockIdx.x;
    const uint32_t local_m = blockIdx.y;
    const uint32_t b       = blockIdx.z;
    const uint32_t tid     = threadIdx.x;
    const uint32_t wave    = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t q_heads = has_q ? num_q_heads : 0u;
    const uint32_t total_h = q_heads + 2u * num_kv_heads;
    if (b >= slots.batch_size || local_m >= slots.num_rows[b] || hs >= total_h || tid >= head_dim) return;

    const uint32_t gm         = slots.dst_row_off[b] + local_m;
    const uint32_t pos        = slots.pos0[b] + local_m;
    const uint32_t ring_cap   = slots.ring_cap[b];
    const uint32_t row_stride = total_h * head_dim;
    const uint32_t kv_dim     = num_kv_heads * head_dim;

    if (hs >= q_heads + num_kv_heads) {
        const uint32_t hk   = hs - (q_heads + num_kv_heads);
        const uint32_t slot = pos % ring_cap;
        auto*          kv_v = static_cast<uint16_t*>(slots.kv_v[b]);
        kv_v[static_cast<uint64_t>(slot) * kv_dim + static_cast<uint64_t>(hk) * head_dim + tid] =
            qkv_in[static_cast<uint64_t>(gm) * row_stride + static_cast<uint64_t>(hs) * head_dim + tid];
        return;
    }

    const bool      is_q   = (hs < q_heads);
    const uint16_t* norm_w = is_q ? q_norm_w : k_norm_w;
    const float     x      = bf16_to_f32(qkv_in[static_cast<uint64_t>(gm) * row_stride +
                                                static_cast<uint64_t>(hs) * head_dim + tid]);
    const float     ss     = wave_sum_f32(x * x);

    __shared__ float s_ss[4];
    __shared__ float s_inv;
    __shared__ float s_vec[128];
    if (lane == 0u) s_ss[wave] = ss;
    df_lds_barrier();
    if (tid == 0u) {
        const uint32_t n_waves = (head_dim + 31u) >> 5u;
        float tot = 0.0f;
        for (uint32_t w = 0u; w < n_waves; ++w) tot += s_ss[w];
        s_inv = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    df_lds_barrier();

    const float xn = x * s_inv * bf16_to_f32(norm_w[tid]);
    s_vec[tid] = xn;
    df_lds_barrier();

    const uint32_t half_hd  = head_dim >> 1u;
    const uint32_t pair_idx = tid % half_hd;
    const uint32_t partner  = (tid < half_hd) ? (tid + half_hd) : (tid - half_hd);
    const float    sign     = (tid < half_hd) ? -1.0f : 1.0f;
    const float    inv_freq = expf(-logf(rope_theta) * static_cast<float>(2u * pair_idx) / static_cast<float>(head_dim));
    const float    angle    = static_cast<float>(pos) * inv_freq;
    const float    rotated  = xn * cosf(angle) + sign * s_vec[partner] * sinf(angle);

    if (is_q) {
        q_out[static_cast<uint64_t>(gm) * (num_q_heads * head_dim) + static_cast<uint64_t>(hs) * head_dim + tid] =
            f32_to_bf16(rotated);
    } else {
        const uint32_t hk   = hs - q_heads;
        const uint32_t slot = pos % ring_cap;
        auto*          kv_k = static_cast<uint16_t*>(slots.kv_k[b]);
        kv_k[static_cast<uint64_t>(slot) * kv_dim + static_cast<uint64_t>(hk) * head_dim + tid] =
            f32_to_bf16(rotated);
    }
}

// ============================================================================
// 5. Phase 6 High-Occupancy Zero-Scratch Wave32 GQA-4 Split-K Block Attention (SWA-2048)
//    - 16-key LDS tile (8.3 KB LDS -> 4 WGs/CU, halves barrier stalls!)
//    - Guarded online softmax (`if (qk > m_acc)` skips exp2f + 4 muls on >98% of keys!)
//    - 2x Wave-Half K-Split when `T <= 4` / `seq_len <= 4`: ALL 8 waves active (eliminates
//      50% idle waves in batched DFlash2 `K=3`!), merged once in LDS via `s_mem.red`!
//    - `g_inv = 0`, `PRIV = 0`, single-split inline BF16 epilogue!
// ============================================================================
__device__ __forceinline__ void df_online_softmax_update(float  qk,
                                                         float4 v4,
                                                         float& m_acc,
                                                         float& l_acc,
                                                         float4& o_acc) {
    if (qk > m_acc) {
        const float alpha = is_finite_f32(m_acc) ? exp2f(m_acc - qk) : 0.0f;
        l_acc   = l_acc * alpha + 1.0f;
        o_acc.x = fmaf(alpha, o_acc.x, v4.x);
        o_acc.y = fmaf(alpha, o_acc.y, v4.y);
        o_acc.z = fmaf(alpha, o_acc.z, v4.z);
        o_acc.w = fmaf(alpha, o_acc.w, v4.w);
        m_acc   = qk;
    } else {
        const float p_wt = exp2f(qk - m_acc);
        l_acc  += p_wt;
        o_acc.x = fmaf(p_wt, v4.x, o_acc.x);
        o_acc.y = fmaf(p_wt, v4.y, o_acc.y);
        o_acc.z = fmaf(p_wt, v4.z, o_acc.z);
        o_acc.w = fmaf(p_wt, v4.w, o_acc.w);
    }
}

__device__ __forceinline__ void df_merge_wave_half(float2  ml1,
                                                   float4  o1,
                                                   float&  m0,
                                                   float&  l0,
                                                   float4& o0) {
    if (!is_finite_f32(ml1.x) || ml1.y <= 0.0f) return;
    if (!is_finite_f32(m0) || l0 <= 0.0f) {
        m0 = ml1.x;
        l0 = ml1.y;
        o0 = o1;
        return;
    }
    const float m_new = fmaxf(m0, ml1.x);
    const float a0    = exp2f(m0 - m_new);
    const float a1    = exp2f(ml1.x - m_new);
    l0   = l0 * a0 + ml1.y * a1;
    o0.x = o0.x * a0 + o1.x * a1;
    o0.y = o0.y * a0 + o1.y * a1;
    o0.z = o0.z * a0 + o1.z * a1;
    o0.w = o0.w * a0 + o1.w * a1;
    m0   = m_new;
}

// Phase 7 gfx1201 BF16 WMMA + FP32-Acc Block Attention Core (`D = 128`, `gqa * T <= 32`, `BK = 32`):
//   - Packs all `gqa * T <= 32` queries across 2 waves (64 threads, 16 KB LDS -> 4 WGs/CU!)
//   - 100% coalesced 256 B/key `uint4` K/V loads, shared across ALL 32 queries (4 GQA heads x 8 rows)!
//   - Computes `S^T = K @ Q^T` & `O^T = V^T @ P^T` via `v_wmma_f32_16x16x16_bf16` (16 WMMA / 32 keys)!
//   - Strictly BF16 WMMA + FP32 acc (NEVER FP8 attention!), `PRIV=0`, `g_inv=0` (`df_lds_barrier()`).
__device__ __forceinline__ void dflash_block_attn_wmma_body(
    const uint16_t* __restrict__ q_rot,
    const uint16_t* __restrict__ kv_k,
    const uint16_t* __restrict__ kv_v,
    float2* __restrict__         out_ml,
    float* __restrict__          out_acc,
    uint16_t* __restrict__       out_attn,
    uint32_t                     hk,
    uint32_t                     sp,
    uint32_t                     T,
    uint32_t                     row_base,
    uint32_t                     out_row_stride,
    uint32_t                     pos0,
    uint32_t                     valid_pos_lo,
    uint32_t                     num_q_heads,
    uint32_t                     num_kv_heads,
    uint32_t                     ring_cap,
    uint32_t                     window,
    uint32_t                     num_splits,
    float                        attn_scale_log2) {
    const uint32_t tid   = threadIdx.x; // 0..63
    const uint32_t wave  = tid >> 5u;   // 0..1
    const uint32_t lane  = tid & 31u;   // 0..31
    const uint32_t n_row = lane & 15u;  // 0..15 (query row within wave)
    const uint32_t h_hlf = lane >> 4u;  // 0..1  (8-elem half)

    const uint32_t gqa    = num_q_heads / num_kv_heads;
    const uint32_t m_act  = gqa * T;
    const uint32_t m_idx  = wave * 16u + n_row;
    const bool     q_live = (m_idx < m_act);
    const uint32_t g_idx  = q_live ? (m_idx / T) : 0u;
    const uint32_t r_idx  = q_live ? (m_idx - g_idx * T) : 0u;
    const uint32_t hq     = hk * gqa + g_idx;
    const uint32_t q_dim  = num_q_heads * 128u;
    const uint32_t kv_dim = num_kv_heads * 128u;

    const uint32_t win_lo  = (pos0 > (window - 1u)) ? (pos0 - (window - 1u)) : 0u;
    const uint32_t ctx_lo  = (win_lo > valid_pos_lo) ? win_lo : valid_pos_lo;
    const uint32_t tot_k   = ((pos0 + T) > ctx_lo) ? ((pos0 + T) - ctx_lo) : 0u;
    const uint32_t k_split = (tot_k + num_splits - 1u) / num_splits;
    const uint32_t k_lo    = ctx_lo + sp * k_split;
    const uint32_t k_hi    = min(k_lo + k_split, pos0 + T);

    if (k_lo >= k_hi) {
        if (q_live) {
            if (num_splits == 1u && out_attn != nullptr) {
                uint16_t* dst = out_attn + static_cast<uint64_t>(row_base + r_idx) * q_dim +
                                static_cast<uint64_t>(hq) * 128u + 8u * h_hlf;
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll
                for (uint32_t dt = 0u; dt < 8u; ++dt) {
                    *reinterpret_cast<uint4*>(dst + dt * 16u) = z;
                }
            } else {
                const uint64_t ml_idx = (static_cast<uint64_t>(hq) * num_splits + sp) * out_row_stride +
                                        static_cast<uint64_t>(row_base + r_idx);
                if (h_hlf == 0u) out_ml[ml_idx] = make_float2(-INFINITY, 0.0f);
                float* dst = out_acc + ml_idx * 128ULL + 8u * h_hlf;
                const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                #pragma unroll
                for (uint32_t dt = 0u; dt < 8u; ++dt) {
                    *reinterpret_cast<float4*>(dst + dt * 16u + 0u) = z4;
                    *reinterpret_cast<float4*>(dst + dt * 16u + 4u) = z4;
                }
            }
        }
        return;
    }

    // Preload Q fragment [16, 128] per wave into 32 VGPRs (zero global Q reads in K-loop!)
    df_v8bf16 qf[8];
    const uint16_t* q_ptr = q_rot + static_cast<uint64_t>(row_base + r_idx) * q_dim +
                            static_cast<uint64_t>(hq) * 128u + 64u * h_hlf;
    #pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        const uint4 raw = q_live ? *reinterpret_cast<const uint4*>(q_ptr + ks * 8u) : make_uint4(0u, 0u, 0u, 0u);
        qf[ks] = df_u4_to_v8bf16(raw);
    }

    df_v8f32 o_acc[8];
    #pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        o_acc[dt] = df_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    float m_val  = -INFINITY;
    float l_val  = 0.0f;
    bool  has_kv = false;

    // 16 KB XOR-swizzled LDS: s_k[32][16] (8 KB) + s_vt[128][4] (8 KB) -> 4 WGs/CU!
    __shared__ uint4 s_k[32][16];
    __shared__ uint4 s_vt[128][4];

    const uint32_t grp4      = tid >> 4u;  // 0..3 (4 keys in parallel)
    const uint32_t lane_k    = tid & 15u;  // 0..15 (8 dims/lane -> 128 dims coalesced)
    const uint32_t d8        = lane_k * 8u;
    const uint64_t hk_off    = static_cast<uint64_t>(hk) * 128u + d8;
    const uint32_t fast_edge = win_lo + T;
    const bool     fast_ring = (ring_cap >= 32u);
    uint32_t       base_slot = k_lo % ring_cap;
    const uint32_t q_pos     = pos0 + r_idx;

    const uint32_t sw_k = n_row & 7u;
    const uint32_t sw_v = (n_row >> 1u) & 3u;
    const uint32_t c4_0 = (0u + h_hlf) ^ sw_v;
    const uint32_t c4_1 = (2u + h_hlf) ^ sw_v;

    // Exact 2-term BF16 split (`w ≈ p_hi + p_lo`, 16-bit mantissa <= 1.5e-5 error -> matches FP32 SIMT!)
    auto pack_exp_half = [](const df_v8f32& sc, float mn, uint32_t vmask, bool all_v,
                            float& rs_io, uint4& out_lo) -> uint4 {
        const float w0 = (all_v || (vmask &   1u)) ? exp2f(sc[0] - mn) : 0.0f;
        const float w1 = (all_v || (vmask &   2u)) ? exp2f(sc[1] - mn) : 0.0f;
        const uint32_t p0 = pack_bf16x2(w0, w1);
        const uint32_t r0 = pack_bf16x2(w0 - bf_lo(p0), w1 - bf_hi(p0));
        rs_io += (w0 + w1);
        const float w2 = (all_v || (vmask &   4u)) ? exp2f(sc[2] - mn) : 0.0f;
        const float w3 = (all_v || (vmask &   8u)) ? exp2f(sc[3] - mn) : 0.0f;
        const uint32_t p1 = pack_bf16x2(w2, w3);
        const uint32_t r1 = pack_bf16x2(w2 - bf_lo(p1), w3 - bf_hi(p1));
        rs_io += (w2 + w3);
        const float w4 = (all_v || (vmask &  16u)) ? exp2f(sc[4] - mn) : 0.0f;
        const float w5 = (all_v || (vmask &  32u)) ? exp2f(sc[5] - mn) : 0.0f;
        const uint32_t p2 = pack_bf16x2(w4, w5);
        const uint32_t r2 = pack_bf16x2(w4 - bf_lo(p2), w5 - bf_hi(p2));
        rs_io += (w4 + w5);
        const float w6 = (all_v || (vmask &  64u)) ? exp2f(sc[6] - mn) : 0.0f;
        const float w7 = (all_v || (vmask & 128u)) ? exp2f(sc[7] - mn) : 0.0f;
        const uint32_t p3 = pack_bf16x2(w6, w7);
        const uint32_t r3 = pack_bf16x2(w6 - bf_lo(p3), w7 - bf_hi(p3));
        rs_io += (w6 + w7);
        out_lo = make_uint4(r0, r1, r2, r3);
        return make_uint4(p0, p1, p2, p3);
    };

    for (uint32_t base_k = k_lo; base_k < k_hi; base_k += 32u) {
        // Cooperative 32-key K/V load into XOR-swizzled LDS (8 iterations x 4 keys = 32 keys).
        #pragma unroll
        for (uint32_t it = 0u; it < 8u; ++it) {
            const uint32_t tk    = it * 4u + grp4;
            const uint32_t k_pos = base_k + tk;
            uint4 k8 = make_uint4(0u, 0u, 0u, 0u);
            uint4 v8 = make_uint4(0u, 0u, 0u, 0u);
            if (k_pos < k_hi) {
                uint32_t slot = fast_ring ? (base_slot + tk) : (k_pos % ring_cap);
                if (fast_ring && slot >= ring_cap) slot -= ring_cap;
                const uint64_t kv_off = static_cast<uint64_t>(slot) * kv_dim + hk_off;
                k8 = *reinterpret_cast<const uint4*>(kv_k + kv_off);
                v8 = *reinterpret_cast<const uint4*>(kv_v + kv_off);
            }
            s_k[tk][lane_k ^ (tk & 7u)] = k8;
            const uint32_t c4    = tk >> 3u;
            const uint32_t t7    = tk & 7u;
            const uint32_t vw[4] = {v8.x, v8.y, v8.z, v8.w};
            #pragma unroll
            for (uint32_t p = 0u; p < 4u; ++p) {
                const uint32_t d0 = d8 + p * 2u;
                const uint32_t d1 = d0 + 1u;
                reinterpret_cast<uint16_t*>(&s_vt[d0][c4 ^ ((d0 >> 1u) & 3u)])[t7] = static_cast<uint16_t>(vw[p] & 0xFFFFu);
                reinterpret_cast<uint16_t*>(&s_vt[d1][c4 ^ ((d1 >> 1u) & 3u)])[t7] = static_cast<uint16_t>(vw[p] >> 16u);
            }
        }
        df_lds_barrier();

        // S0^T = K[0..15] @ Q^T and S1^T = K[16..31] @ Q^T via BF16 WMMA + FP32 acc!
        df_v8f32 sacc0 = df_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        df_v8f32 sacc1 = df_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint32_t c8_sw = (8u * h_hlf + ks) ^ sw_k;
            const uint4    kf0   = s_k[      n_row][c8_sw];
            const uint4    kf1   = s_k[16u + n_row][c8_sw];
            sacc0 = df_wmma_bf16_16x16x16(df_u4_to_v8bf16(kf0), qf[ks], sacc0);
            sacc1 = df_wmma_bf16_16x16x16(df_u4_to_v8bf16(kf1), qf[ks], sacc1);
            if (ks == 3u) __builtin_amdgcn_sched_barrier(0);
        }

        const bool tile_all_vis = (base_k >= fast_edge) && (base_k >= valid_pos_lo) && (base_k + 32u <= k_hi);
        float alpha    = 1.0f;
        uint4 pb0      = make_uint4(0u, 0u, 0u, 0u);
        uint4 pb0_lo   = make_uint4(0u, 0u, 0u, 0u);
        uint4 pb1      = make_uint4(0u, 0u, 0u, 0u);
        uint4 pb1_lo   = make_uint4(0u, 0u, 0u, 0u);
        bool  tile_vis = false;
        bool  sub1_vis = true;

        if (tile_all_vis) {
            float mx_local = -1e30f;
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const float s0 = sacc0[e] * attn_scale_log2;
                const float s1 = sacc1[e] * attn_scale_log2;
                sacc0[e] = s0;
                sacc1[e] = s1;
                mx_local = fmaxf(mx_local, fmaxf(s0, s1));
            }
            const float mx_tile = fmaxf(mx_local, __shfl_xor(mx_local, 16, 32));
            const float mn      = has_kv ? fmaxf(m_val, mx_tile) : mx_tile;
            alpha               = has_kv ? exp2f(m_val - mn) : 0.0f;
            float rs            = 0.0f;
            pb0                 = pack_exp_half(sacc0, mn, 0xFFu, true, rs, pb0_lo);
            pb1                 = pack_exp_half(sacc1, mn, 0xFFu, true, rs, pb1_lo);
            rs                 += __shfl_xor(rs, 16, 32);
            l_val               = l_val * alpha + rs;
            m_val               = mn;
            has_kv              = true;
            tile_vis            = true;
        } else {
            uint32_t vis0 = 0u;
            uint32_t vis1 = 0u;
            float    mx_local = -1e30f;
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t kp0 = base_k + 8u * h_hlf + e;
                const bool     v0  = q_live && (kp0 < k_hi) && (kp0 >= valid_pos_lo) &&
                                     ((kp0 >= pos0) || ((kp0 + window) > q_pos));
                if (v0) {
                    const float s0 = sacc0[e] * attn_scale_log2;
                    sacc0[e] = s0;
                    mx_local = fmaxf(mx_local, s0);
                    vis0    |= (1u << e);
                } else {
                    sacc0[e] = -1e30f;
                }
                const uint32_t kp1 = kp0 + 16u;
                const bool     v1  = q_live && (kp1 < k_hi) && (kp1 >= valid_pos_lo) &&
                                     ((kp1 >= pos0) || ((kp1 + window) > q_pos));
                if (v1) {
                    const float s1 = sacc1[e] * attn_scale_log2;
                    sacc1[e] = s1;
                    mx_local = fmaxf(mx_local, s1);
                    vis1    |= (1u << e);
                } else {
                    sacc1[e] = -1e30f;
                }
            }
            const bool  any_local = ((vis0 | vis1) != 0u);
            const float mx_peer   = __shfl_xor(mx_local, 16, 32);
            const bool  any_peer  = (__shfl_xor(any_local ? 1 : 0, 16, 32) != 0);
            tile_vis              = any_local || any_peer;
            sub1_vis              = (__ballot(vis1 != 0u) != 0ULL);
            const float mx_tile   = fmaxf(mx_local, mx_peer);

            if (tile_vis) {
                const float mn = has_kv ? fmaxf(m_val, mx_tile) : mx_tile;
                alpha          = has_kv ? exp2f(m_val - mn) : 0.0f;
                float rs       = 0.0f;
                pb0            = pack_exp_half(sacc0, mn, vis0, false, rs, pb0_lo);
                if (sub1_vis) {
                    pb1 = pack_exp_half(sacc1, mn, vis1, false, rs, pb1_lo);
                }
                rs    += __shfl_xor(rs, 16, 32);
                l_val  = l_val * alpha + rs;
                m_val  = mn;
                has_kv = true;
            }
        }

        // O^T = V^T @ P^T via 2-term BF16 WMMA + FP32 acc (single LDS read per dt -> 16-bit P precision!).
        if (__ballot(tile_vis) != 0ULL) {
            if (__ballot(alpha != 1.0f) != 0ULL) {
                #pragma unroll
                for (uint32_t dt = 0u; dt < 8u; ++dt) {
                    o_acc[dt] = o_acc[dt] * alpha;
                }
            }
            __builtin_amdgcn_sched_barrier(0);
            const df_v8bf16 p0    = df_u4_to_v8bf16(pb0);
            const df_v8bf16 p0_lo = df_u4_to_v8bf16(pb0_lo);
            #pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                const uint32_t  d   = dt * 16u + n_row;
                const df_v8bf16 vt0 = df_u4_to_v8bf16(s_vt[d][c4_0]);
                o_acc[dt] = df_wmma_bf16_16x16x16(vt0, p0,    o_acc[dt]);
                o_acc[dt] = df_wmma_bf16_16x16x16(vt0, p0_lo, o_acc[dt]);
                if (dt == 3u) __builtin_amdgcn_sched_barrier(0);
            }
            if (sub1_vis) {
                __builtin_amdgcn_sched_barrier(0);
                const df_v8bf16 p1    = df_u4_to_v8bf16(pb1);
                const df_v8bf16 p1_lo = df_u4_to_v8bf16(pb1_lo);
                #pragma unroll
                for (uint32_t dt = 0u; dt < 8u; ++dt) {
                    const uint32_t  d   = dt * 16u + n_row;
                    const df_v8bf16 vt1 = df_u4_to_v8bf16(s_vt[d][c4_1]);
                    o_acc[dt] = df_wmma_bf16_16x16x16(vt1, p1,    o_acc[dt]);
                    o_acc[dt] = df_wmma_bf16_16x16x16(vt1, p1_lo, o_acc[dt]);
                    if (dt == 3u) __builtin_amdgcn_sched_barrier(0);
                }
            }
        }

        if (base_k + 32u < k_hi) {
            df_lds_barrier();
            if (fast_ring) {
                base_slot += 32u;
                if (base_slot >= ring_cap) base_slot -= ring_cap;
            }
        }
    }

    if (q_live) {
        if (num_splits == 1u && out_attn != nullptr) {
            const float inv = (has_kv && l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
            uint16_t* dst = out_attn + static_cast<uint64_t>(row_base + r_idx) * q_dim +
                            static_cast<uint64_t>(hq) * 128u + 8u * h_hlf;
            #pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                const df_v8f32 ov = o_acc[dt] * inv;
                *reinterpret_cast<uint4*>(dst + dt * 16u) = make_uint4(
                    pack_bf16x2(ov[0], ov[1]), pack_bf16x2(ov[2], ov[3]),
                    pack_bf16x2(ov[4], ov[5]), pack_bf16x2(ov[6], ov[7]));
            }
        } else {
            const uint64_t ml_idx = (static_cast<uint64_t>(hq) * num_splits + sp) * out_row_stride +
                                    static_cast<uint64_t>(row_base + r_idx);
            if (h_hlf == 0u) {
                out_ml[ml_idx] = make_float2(has_kv ? m_val : -INFINITY, has_kv ? l_val : 0.0f);
            }
            float* dst = out_acc + ml_idx * 128ULL + 8u * h_hlf;
            #pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                *reinterpret_cast<float4*>(dst + dt * 16u + 0u) =
                    make_float4(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3]);
                *reinterpret_cast<float4*>(dst + dt * 16u + 4u) =
                    make_float4(o_acc[dt][4], o_acc[dt][5], o_acc[dt][6], o_acc[dt][7]);
            }
        }
    }
}

__global__ __launch_bounds__(64, 4) void k_dflash_block_attn_wmma_s1(
    const uint16_t* __restrict__ q_rot,
    const uint16_t* __restrict__ kv_k,
    const uint16_t* __restrict__ kv_v,
    float2* __restrict__         out_ml,
    float* __restrict__          out_acc,
    uint16_t* __restrict__       out_attn,
    uint32_t                     T,
    uint32_t                     pos0_arg,
    uint32_t                     valid_pos_lo_arg,
    uint32_t                     num_q_heads,
    uint32_t                     num_kv_heads,
    uint32_t                     ring_cap,
    uint32_t                     window,
    uint32_t                     num_splits,
    float                        attn_scale_log2,
    const DFlashStepParamsDev*   d_step_params) {
    const uint32_t hk = blockIdx.x;
    const uint32_t sp = blockIdx.y;
    if (hk >= num_kv_heads || sp >= num_splits || T == 0u) return;
    const uint32_t pos0         = (d_step_params != nullptr) ? d_step_params->anchor_pos   : pos0_arg;
    const uint32_t valid_pos_lo = (d_step_params != nullptr) ? d_step_params->valid_pos_lo : valid_pos_lo_arg;
    dflash_block_attn_wmma_body(q_rot, kv_k, kv_v, out_ml, out_acc, out_attn,
                                hk, sp, T, 0u, T, pos0, valid_pos_lo,
                                num_q_heads, num_kv_heads, ring_cap, window,
                                num_splits, attn_scale_log2);
}

__global__ __launch_bounds__(256, 4) void k_dflash_block_attn_s1(const uint16_t* __restrict__       q_rot,
                                                                 const uint16_t* __restrict__       kv_k,
                                                                 const uint16_t* __restrict__       kv_v,
                                                                 float2* __restrict__               out_ml,
                                                                 float* __restrict__                out_acc,
                                                                 uint16_t* __restrict__             out_attn,
                                                                 uint32_t                           T,
                                                                 uint32_t                           pos0_arg,
                                                                 uint32_t                           valid_pos_lo_arg,
                                                                 uint32_t                           num_q_heads,
                                                                 uint32_t                           num_kv_heads,
                                                                 uint32_t                           head_dim,
                                                                 uint32_t                           ring_cap,
                                                                 uint32_t                           window,
                                                                 uint32_t                           num_splits,
                                                                 float                              attn_scale_log2,
                                                                 const DFlashStepParamsDev*         d_step_params,
                                                                 bool                               is_causal) {
    if (num_kv_heads == 0u) return;
    const uint32_t gqa = num_q_heads / num_kv_heads; // 4 (inkling2) or 8 (qwen4)
    if (gqa == 0u) return;
    const uint32_t gqa_chunks = (gqa + 3u) >> 2u;           // 1 for gqa <= 4, 2 for gqa == 8
    const uint32_t hk     = blockIdx.x / gqa_chunks;
    const uint32_t g_base = (blockIdx.x - hk * gqa_chunks) * 4u;
    const uint32_t sp     = blockIdx.y;
    const uint32_t r_blk  = blockIdx.z * 8u;
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5u; // 0..7
    const uint32_t lane   = tid & 31u; // 0..31 -> 4 dims each (128 dims total)
    if (hk >= num_kv_heads || sp >= num_splits || T == 0u || T > 16u || r_blk >= T) return;

    const uint32_t pos0         = (d_step_params != nullptr) ? d_step_params->anchor_pos   : pos0_arg;
    const uint32_t valid_pos_lo = (d_step_params != nullptr) ? d_step_params->valid_pos_lo : valid_pos_lo_arg;

    const uint32_t kv_dim    = num_kv_heads * head_dim;
    const uint32_t q_dim     = num_q_heads * head_dim;
    const uint32_t g_loc     = wave & 3u;                  // 0..3 -> local slot (s_mem.red index)
    const uint32_t g_idx     = g_base + g_loc;             // GQA head within hk
    const uint32_t r_half    = wave >> 2u;                 // 0..1
    const bool     k_split_2 = (T <= 4u) && (gqa <= 4u);   // All 8 waves active for T<=4!
    const uint32_t r_base    = k_split_2 ? 0u : (r_blk + r_half * 4u);
    const uint32_t d4        = lane * 4u;
    const bool     w_live    = (g_idx < gqa) && (r_base < T);

    const uint32_t win_lo  = (pos0 > (window - 1u)) ? (pos0 - (window - 1u)) : 0u;
    const uint32_t ctx_lo  = (win_lo > valid_pos_lo) ? win_lo : valid_pos_lo;
    const uint32_t tot_k   = ((pos0 + T) > ctx_lo) ? ((pos0 + T) - ctx_lo) : 0u;
    const uint32_t k_split = (tot_k + num_splits - 1u) / num_splits;
    const uint32_t k_lo    = ctx_lo + sp * k_split;
    const uint32_t k_hi    = min(k_lo + k_split, pos0 + T);

    float4 q_reg[4];
    float  m_acc[4];
    float  l_acc[4];
    float4 o_acc[4];
    const uint32_t hq = hk * gqa + g_idx;
    #pragma unroll
    for (uint32_t qi = 0u; qi < 4u; ++qi) {
        const uint32_t r = r_base + qi;
        if (w_live && r < T) {
            const uint2 qp = *reinterpret_cast<const uint2*>(
                q_rot + static_cast<uint64_t>(r) * q_dim + static_cast<uint64_t>(hq) * head_dim + d4);
            q_reg[qi] = make_float4(bf_lo(qp.x) * attn_scale_log2, bf_hi(qp.x) * attn_scale_log2,
                                    bf_lo(qp.y) * attn_scale_log2, bf_hi(qp.y) * attn_scale_log2);
        } else {
            q_reg[qi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        m_acc[qi] = -INFINITY;
        l_acc[qi] = 0.0f;
        o_acc[qi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    // 8.3 KB LDS: 16-key cooperative K/V buffer reused for wave-half merge when `k_split_2`!
    __shared__ union {
        struct {
            uint2 kb[16][32];
            uint2 vb[16][32];
        } kv;
        struct {
            float4 o[4][4][32];
            float2 ml[4][4];
        } red;
    } s_mem;

    const uint64_t hk_off    = static_cast<uint64_t>(hk) * head_dim + d4;
    const uint32_t fast_edge = win_lo + T;
    const bool     fast_ring = (ring_cap >= 16u);
    uint32_t       base_slot = (k_lo < k_hi) ? (k_lo % ring_cap) : 0u;

    for (uint32_t base_k = k_lo; base_k < k_hi; base_k += 16u) {
        #pragma unroll
        for (uint32_t kl = 0u; kl < 2u; ++kl) {
            const uint32_t k_idx = wave + kl * 8u;
            const uint32_t k_pos = base_k + k_idx;
            if (k_pos < k_hi) {
                uint32_t slot = fast_ring ? (base_slot + k_idx) : (k_pos % ring_cap);
                if (fast_ring && slot >= ring_cap) slot -= ring_cap;
                const uint64_t kv_off = static_cast<uint64_t>(slot) * kv_dim + hk_off;
                s_mem.kv.kb[k_idx][lane] = *reinterpret_cast<const uint2*>(kv_k + kv_off);
                s_mem.kv.vb[k_idx][lane] = *reinterpret_cast<const uint2*>(kv_v + kv_off);
            }
        }
        df_lds_barrier();

        const uint32_t n_valid = min(16u, k_hi - base_k);
        const uint32_t kk_lo   = k_split_2 ? (r_half * 8u) : 0u;
        const uint32_t kk_hi   = k_split_2 ? min(kk_lo + 8u, n_valid) : n_valid;
        if (w_live && kk_lo < kk_hi) {
            const bool all_vis = (base_k >= fast_edge) && (base_k >= valid_pos_lo) &&
                                 (!is_causal || ((base_k + 16u) <= pos0));
            if (all_vis) {
                for (uint32_t kk = kk_lo; kk < kk_hi; ++kk) {
                    const uint2  ku = s_mem.kv.kb[kk][lane];
                    const uint2  vu = s_mem.kv.vb[kk][lane];
                    const float4 k4 = make_float4(bf_lo(ku.x), bf_hi(ku.x), bf_lo(ku.y), bf_hi(ku.y));
                    const float4 v4 = make_float4(bf_lo(vu.x), bf_hi(vu.x), bf_lo(vu.y), bf_hi(vu.y));
                    #pragma unroll
                    for (uint32_t qi = 0u; qi < 4u; ++qi) {
                        if (r_base + qi < T) {
                            const float qk = wave_sum_f32(dot4_f32(q_reg[qi], k4));
                            df_online_softmax_update(qk, v4, m_acc[qi], l_acc[qi], o_acc[qi]);
                        }
                    }
                }
            } else {
                for (uint32_t kk = kk_lo; kk < kk_hi; ++kk) {
                    const uint32_t kp = base_k + kk;
                    const uint2    ku = s_mem.kv.kb[kk][lane];
                    const uint2    vu = s_mem.kv.vb[kk][lane];
                    const float4   k4 = make_float4(bf_lo(ku.x), bf_hi(ku.x), bf_lo(ku.y), bf_hi(ku.y));
                    const float4   v4 = make_float4(bf_lo(vu.x), bf_hi(vu.x), bf_lo(vu.y), bf_hi(vu.y));
                    #pragma unroll
                    for (uint32_t qi = 0u; qi < 4u; ++qi) {
                        const uint32_t r = r_base + qi;
                        if (r < T) {
                            const uint32_t q_pos = pos0 + r;
                            const bool vis = (kp >= valid_pos_lo) &&
                                             (is_causal ? ((kp <= q_pos) && ((kp + window) > q_pos))
                                                        : ((kp >= pos0) || ((kp + window) > q_pos)));
                            if (vis) {
                                const float qk = wave_sum_f32(dot4_f32(q_reg[qi], k4));
                                df_online_softmax_update(qk, v4, m_acc[qi], l_acc[qi], o_acc[qi]);
                            }
                        }
                    }
                }
            }
        }
        df_lds_barrier();

        if (fast_ring) {
            base_slot += 16u;
            if (base_slot >= ring_cap) base_slot -= ring_cap;
        }
    }

    if (k_split_2) {
        if (w_live && r_half == 1u) {
            #pragma unroll
            for (uint32_t qi = 0u; qi < 4u; ++qi) {
                if (qi < T) {
                    s_mem.red.o[g_loc][qi][lane] = o_acc[qi];
                    if (lane == 0u) s_mem.red.ml[g_loc][qi] = make_float2(m_acc[qi], l_acc[qi]);
                }
            }
        }
        df_lds_barrier();
        if (w_live && r_half == 0u) {
            #pragma unroll
            for (uint32_t qi = 0u; qi < 4u; ++qi) {
                if (qi < T) {
                    df_merge_wave_half(s_mem.red.ml[g_loc][qi], s_mem.red.o[g_loc][qi][lane],
                                       m_acc[qi], l_acc[qi], o_acc[qi]);
                }
            }
        }
    }

    if (w_live && (!k_split_2 || r_half == 0u)) {
        if (num_splits == 1u && out_attn != nullptr) {
            #pragma unroll
            for (uint32_t qi = 0u; qi < 4u; ++qi) {
                const uint32_t r = r_base + qi;
                if (r < T) {
                    const float  inv = (l_acc[qi] > 0.0f) ? (1.0f / l_acc[qi]) : 0.0f;
                    const float4 res = make_float4(o_acc[qi].x * inv, o_acc[qi].y * inv,
                                                   o_acc[qi].z * inv, o_acc[qi].w * inv);
                    *reinterpret_cast<uint2*>(
                        out_attn + static_cast<uint64_t>(r) * q_dim + static_cast<uint64_t>(hq) * head_dim + d4) =
                        make_uint2(pack_bf16x2(res.x, res.y), pack_bf16x2(res.z, res.w));
                }
            }
        } else {
            #pragma unroll
            for (uint32_t qi = 0u; qi < 4u; ++qi) {
                const uint32_t r = r_base + qi;
                if (r < T) {
                    const uint64_t ml_idx = (static_cast<uint64_t>(hq) * num_splits + sp) * T + r;
                    if (lane == 0u) out_ml[ml_idx] = make_float2(m_acc[qi], l_acc[qi]);
                    *reinterpret_cast<float4*>(out_acc + ml_idx * head_dim + d4) = o_acc[qi];
                }
            }
        }
    }
}

__global__ void k_dflash_block_attn_comb(const float2* __restrict__ in_ml,
                                         const float* __restrict__  in_acc,
                                         uint16_t* __restrict__     out_attn,
                                         uint32_t                   T,
                                         uint32_t                   num_q_heads,
                                         uint32_t                   head_dim,
                                         uint32_t                   num_splits) {
    const uint32_t hq  = blockIdx.x;
    const uint32_t r   = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (hq >= num_q_heads || r >= T || tid >= head_dim) return;

    float m = -INFINITY;
    float l = 0.0f;
    float o = 0.0f;

    for (uint32_t sp = 0u; sp < num_splits; ++sp) {
        const uint64_t ml_idx = (static_cast<uint64_t>(hq) * num_splits + sp) * T + r;
        const float2   ml     = in_ml[ml_idx];
        if (!is_finite_f32(ml.x) || ml.y <= 0.0f) continue;
        const float m_new = fmaxf(m, ml.x);
        const float a     = is_finite_f32(m) ? exp2f(m - m_new) : 0.0f;
        const float b     = exp2f(ml.x - m_new);
        o = o * a + in_acc[ml_idx * head_dim + tid] * b;
        l = l * a + ml.y * b;
        m = m_new;
    }

    const float res = (l > 0.0f) ? (o / l) : 0.0f;
    out_attn[static_cast<uint64_t>(r) * (num_q_heads * head_dim) +
             static_cast<uint64_t>(hq) * head_dim + tid] = f32_to_bf16(res);
}

// Multi-slot batched GQA-4 Split-K Block Attention (SWA-2048) across B = 1..16 slots.
// Phase 6: 16-key LDS tile + guarded online softmax + 2x wave-half K-split for `seq_len <= 4`!
// Grid: (num_kv_heads, eff_splits, B * ceil(seq_len / 8)), Block: (256, 1, 1)
__global__ __launch_bounds__(256, 4) void k_dflash_block_attn_batch_s1(
    const uint16_t* __restrict__ q_rot,
    DFlashBatchLayerSlots        slots,
    float2* __restrict__         out_ml,
    float* __restrict__          out_acc,
    uint16_t* __restrict__       out_attn,
    uint32_t                     seq_len,
    uint32_t                     num_q_heads,
    uint32_t                     num_kv_heads,
    uint32_t                     head_dim,
    uint32_t                     window,
    uint32_t                     num_splits,
    float                        attn_scale_log2,
    bool                         is_causal) {
    if (num_kv_heads == 0u) return;
    const uint32_t gqa = num_q_heads / num_kv_heads;
    if (gqa == 0u) return;
    const uint32_t gqa_chunks = (gqa + 3u) >> 2u;
    const uint32_t hk      = blockIdx.x / gqa_chunks;
    const uint32_t g_base  = (blockIdx.x - hk * gqa_chunks) * 4u;
    const uint32_t sp      = blockIdx.y;
    const uint32_t r_tiles = (seq_len + 7u) >> 3u;
    const uint32_t b       = blockIdx.z / r_tiles;
    const uint32_t r_blk   = (blockIdx.z - b * r_tiles) * 8u;
    const uint32_t tid     = threadIdx.x;
    const uint32_t wave    = tid >> 5u; // 0..7
    const uint32_t lane    = tid & 31u;
    if (hk >= num_kv_heads || sp >= num_splits || b >= slots.batch_size ||
        seq_len == 0u || seq_len > 16u || r_blk >= seq_len) return;

    const uint32_t pos0         = slots.pos0[b];
    const uint32_t valid_pos_lo = slots.valid_pos_lo[b];
    const uint32_t ring_cap     = slots.ring_cap[b];
    const uint32_t row_base_b   = slots.dst_row_off[b];
    const uint32_t total_rows   = slots.batch_size * seq_len;
    const auto*    kv_k         = static_cast<const uint16_t*>(slots.kv_k[b]);
    const auto*    kv_v         = static_cast<const uint16_t*>(slots.kv_v[b]);

    const uint32_t kv_dim    = num_kv_heads * head_dim;
    const uint32_t q_dim     = num_q_heads * head_dim;
    const uint32_t g_loc     = wave & 3u;
    const uint32_t g_idx     = g_base + g_loc;
    const uint32_t r_half    = wave >> 2u;
    const bool     k_split_2 = (seq_len <= 4u) && (gqa <= 4u);
    const uint32_t r_base    = k_split_2 ? 0u : (r_blk + r_half * 4u);
    const uint32_t d4        = lane * 4u;
    const bool     w_live    = (g_idx < gqa) && (r_base < seq_len);

    const uint32_t win_lo  = (pos0 > (window - 1u)) ? (pos0 - (window - 1u)) : 0u;
    const uint32_t ctx_lo  = (win_lo > valid_pos_lo) ? win_lo : valid_pos_lo;
    const uint32_t tot_k   = ((pos0 + seq_len) > ctx_lo) ? ((pos0 + seq_len) - ctx_lo) : 0u;
    const uint32_t k_split = (tot_k + num_splits - 1u) / num_splits;
    const uint32_t k_lo    = ctx_lo + sp * k_split;
    const uint32_t k_hi    = min(k_lo + k_split, pos0 + seq_len);

    float4 q_reg[4];
    float  m_acc[4];
    float  l_acc[4];
    float4 o_acc[4];
    const uint32_t hq = hk * gqa + g_idx;
    #pragma unroll
    for (uint32_t qi = 0u; qi < 4u; ++qi) {
        const uint32_t r = r_base + qi;
        if (w_live && r < seq_len) {
            const uint2 qp = *reinterpret_cast<const uint2*>(
                q_rot + static_cast<uint64_t>(row_base_b + r) * q_dim + static_cast<uint64_t>(hq) * head_dim + d4);
            q_reg[qi] = make_float4(bf_lo(qp.x) * attn_scale_log2, bf_hi(qp.x) * attn_scale_log2,
                                    bf_lo(qp.y) * attn_scale_log2, bf_hi(qp.y) * attn_scale_log2);
        } else {
            q_reg[qi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        m_acc[qi] = -INFINITY;
        l_acc[qi] = 0.0f;
        o_acc[qi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    __shared__ union {
        struct {
            uint2 kb[16][32];
            uint2 vb[16][32];
        } kv;
        struct {
            float4 o[4][4][32];
            float2 ml[4][4];
        } red;
    } s_mem;

    const uint64_t hk_off    = static_cast<uint64_t>(hk) * head_dim + d4;
    const uint32_t fast_edge = win_lo + seq_len;
    const bool     fast_ring = (ring_cap >= 16u);
    uint32_t       base_slot = (k_lo < k_hi) ? (k_lo % ring_cap) : 0u;

    for (uint32_t base_k = k_lo; base_k < k_hi; base_k += 16u) {
        #pragma unroll
        for (uint32_t kl = 0u; kl < 2u; ++kl) {
            const uint32_t k_idx = wave + kl * 8u;
            const uint32_t k_pos = base_k + k_idx;
            if (k_pos < k_hi) {
                uint32_t slot = fast_ring ? (base_slot + k_idx) : (k_pos % ring_cap);
                if (fast_ring && slot >= ring_cap) slot -= ring_cap;
                const uint64_t kv_off = static_cast<uint64_t>(slot) * kv_dim + hk_off;
                s_mem.kv.kb[k_idx][lane] = *reinterpret_cast<const uint2*>(kv_k + kv_off);
                s_mem.kv.vb[k_idx][lane] = *reinterpret_cast<const uint2*>(kv_v + kv_off);
            }
        }
        df_lds_barrier();

        const uint32_t n_valid = min(16u, k_hi - base_k);
        const uint32_t kk_lo   = k_split_2 ? (r_half * 8u) : 0u;
        const uint32_t kk_hi   = k_split_2 ? min(kk_lo + 8u, n_valid) : n_valid;
        if (w_live && kk_lo < kk_hi) {
            const bool all_vis = (base_k >= fast_edge) && (base_k >= valid_pos_lo) &&
                                 (!is_causal || ((base_k + 16u) <= pos0));
            if (all_vis) {
                for (uint32_t kk = kk_lo; kk < kk_hi; ++kk) {
                    const uint2  ku = s_mem.kv.kb[kk][lane];
                    const uint2  vu = s_mem.kv.vb[kk][lane];
                    const float4 k4 = make_float4(bf_lo(ku.x), bf_hi(ku.x), bf_lo(ku.y), bf_hi(ku.y));
                    const float4 v4 = make_float4(bf_lo(vu.x), bf_hi(vu.x), bf_lo(vu.y), bf_hi(vu.y));
                    #pragma unroll
                    for (uint32_t qi = 0u; qi < 4u; ++qi) {
                        if (r_base + qi < seq_len) {
                            const float qk = wave_sum_f32(dot4_f32(q_reg[qi], k4));
                            df_online_softmax_update(qk, v4, m_acc[qi], l_acc[qi], o_acc[qi]);
                        }
                    }
                }
            } else {
                for (uint32_t kk = kk_lo; kk < kk_hi; ++kk) {
                    const uint32_t kp = base_k + kk;
                    const uint2    ku = s_mem.kv.kb[kk][lane];
                    const uint2    vu = s_mem.kv.vb[kk][lane];
                    const float4   k4 = make_float4(bf_lo(ku.x), bf_hi(ku.x), bf_lo(ku.y), bf_hi(ku.y));
                    const float4   v4 = make_float4(bf_lo(vu.x), bf_hi(vu.x), bf_lo(vu.y), bf_hi(vu.y));
                    #pragma unroll
                    for (uint32_t qi = 0u; qi < 4u; ++qi) {
                        const uint32_t r = r_base + qi;
                        if (r < seq_len) {
                            const uint32_t q_pos = pos0 + r;
                            const bool vis = (kp >= valid_pos_lo) &&
                                             (is_causal ? ((kp <= q_pos) && ((kp + window) > q_pos))
                                                        : ((kp >= pos0) || ((kp + window) > q_pos)));
                            if (vis) {
                                const float qk = wave_sum_f32(dot4_f32(q_reg[qi], k4));
                                df_online_softmax_update(qk, v4, m_acc[qi], l_acc[qi], o_acc[qi]);
                            }
                        }
                    }
                }
            }
        }
        df_lds_barrier();

        if (fast_ring) {
            base_slot += 16u;
            if (base_slot >= ring_cap) base_slot -= ring_cap;
        }
    }

    if (k_split_2) {
        if (w_live && r_half == 1u) {
            #pragma unroll
            for (uint32_t qi = 0u; qi < 4u; ++qi) {
                if (qi < seq_len) {
                    s_mem.red.o[g_loc][qi][lane] = o_acc[qi];
                    if (lane == 0u) s_mem.red.ml[g_loc][qi] = make_float2(m_acc[qi], l_acc[qi]);
                }
            }
        }
        df_lds_barrier();
        if (w_live && r_half == 0u) {
            #pragma unroll
            for (uint32_t qi = 0u; qi < 4u; ++qi) {
                if (qi < seq_len) {
                    df_merge_wave_half(s_mem.red.ml[g_loc][qi], s_mem.red.o[g_loc][qi][lane],
                                       m_acc[qi], l_acc[qi], o_acc[qi]);
                }
            }
        }
    }

    if (w_live && (!k_split_2 || r_half == 0u)) {
        if (num_splits == 1u && out_attn != nullptr) {
            #pragma unroll
            for (uint32_t qi = 0u; qi < 4u; ++qi) {
                const uint32_t r = r_base + qi;
                if (r < seq_len) {
                    const float  inv = (l_acc[qi] > 0.0f) ? (1.0f / l_acc[qi]) : 0.0f;
                    const float4 res = make_float4(o_acc[qi].x * inv, o_acc[qi].y * inv,
                                                   o_acc[qi].z * inv, o_acc[qi].w * inv);
                    *reinterpret_cast<uint2*>(
                        out_attn + static_cast<uint64_t>(row_base_b + r) * q_dim + static_cast<uint64_t>(hq) * head_dim + d4) =
                        make_uint2(pack_bf16x2(res.x, res.y), pack_bf16x2(res.z, res.w));
                }
            }
        } else {
            #pragma unroll
            for (uint32_t qi = 0u; qi < 4u; ++qi) {
                const uint32_t r = r_base + qi;
                if (r < seq_len) {
                    const uint64_t ml_idx = (static_cast<uint64_t>(hq) * num_splits + sp) * total_rows + (row_base_b + r);
                    if (lane == 0u) out_ml[ml_idx] = make_float2(m_acc[qi], l_acc[qi]);
                    *reinterpret_cast<float4*>(out_acc + ml_idx * head_dim + d4) = o_acc[qi];
                }
            }
        }
    }
}

// ============================================================================
// 6. Specialized High-Throughput 64-CU 32K Shortlist (or 200K) Target LM Head
//    - FP8_PerRow: 16 lanes/row, `uint4` (16 B = 16 FP8) coalesced loads + prefetch,
//      single branchless `v_perm_b32` FP8 decode reused across ALL `mr` (7x fewer decodes!),
//      SWAR NaN mask, `SPILL = 0`, `avoid_2048_wave_stall`!
//    - P12_Lossless: 32 lanes/row, zero-scratch monotonic `df_p12_load_chunk_mono` + `uint4` X!
//    - NVFP4: 8 lanes/row, `v_perm_b32` E2M1 + `v_perm_b32` FP8 scale + `uint4` 128 B loads!
//    - BF16: 32 lanes/row, `uint4` coalesced loads + prefetch!
// ============================================================================
template <uint32_t MB, bool FULL_MB>
__global__ __launch_bounds__(128) void k_dflash_lm_head_bf16(const uint16_t* __restrict__ h_final,
                                                             DFlashHeadWeightArgs         w_arg,
                                                             const uint32_t* __restrict__ shortlist_ids,
                                                             float* __restrict__          out_logits,
                                                             uint32_t                     M,
                                                             uint32_t                     out_vocab,
                                                             uint32_t                     H,
                                                             bool                         gather_by_shortlist) {
    const uint32_t wave   = threadIdx.x >> 5u;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t v_idx  = blockIdx.x * 4u + wave;
    const uint32_t m_base = blockIdx.y * MB;
    if (v_idx >= out_vocab || m_base >= M) return;

    const uint32_t rpb = FULL_MB ? MB : min(MB, M - m_base);
    const uint32_t w_r = (gather_by_shortlist && shortlist_ids != nullptr) ? shortlist_ids[v_idx] : v_idx;
    if (w_r >= w_arg.rows) {
        if (lane == 0u) {
            #pragma unroll
            for (uint32_t mr = 0u; mr < MB; ++mr) {
                if (FULL_MB || mr < rpb) {
                    out_logits[static_cast<uint64_t>(m_base + mr) * out_vocab + v_idx] = -INFINITY;
                }
            }
        }
        return;
    }

    const uint16_t* wr    = static_cast<const uint16_t*>(w_arg.data) + static_cast<uint64_t>(w_r) * H;
    const uint16_t* x_blk = h_final + static_cast<uint64_t>(m_base) * H;
    const bool      x_a16 = ((reinterpret_cast<uintptr_t>(x_blk) & 15ULL) == 0ULL) && ((H & 7u) == 0u);
    const bool      w_a16 = ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL) && ((H & 7u) == 0u);
    const uint32_t  k8    = H >> 3u;

    float acc[MB];
    #pragma unroll
    for (uint32_t mr = 0u; mr < MB; ++mr) acc[mr] = 0.0f;

    if (lane < k8) {
        uint4 wv = df_ld_bf8_opt(wr + static_cast<uint64_t>(lane) * 8ULL, w_a16);
        for (uint32_t c = lane; c < k8; c += 32u) {
            const uint32_t cn = c + 32u;
            uint4 wv_n = make_uint4(0u, 0u, 0u, 0u);
            if (cn < k8) {
                wv_n = df_ld_bf8_opt(wr + static_cast<uint64_t>(cn) * 8ULL, w_a16);
            }
            const uint32_t k_off = c * 8u;
            #pragma unroll
            for (uint32_t mr = 0u; mr < MB; ++mr) {
                if (FULL_MB || mr < rpb) {
                    acc[mr] += dot8_bf16(wv, df_ld_bf8_opt(x_blk + static_cast<uint64_t>(mr) * H + k_off, x_a16));
                }
            }
            wv = wv_n;
        }
    }

    #pragma unroll
    for (uint32_t mr = 0u; mr < MB; ++mr) {
        if (FULL_MB || mr < rpb) {
            const float v = wave_sum_f32(acc[mr]);
            if (lane == 0u) out_logits[static_cast<uint64_t>(m_base + mr) * out_vocab + v_idx] = v;
        }
    }
}

template <uint32_t MB, bool FULL_MB>
__global__ __launch_bounds__(128) void k_dflash_lm_head_p12(const uint16_t* __restrict__ h_final,
                                                            DFlashHeadWeightArgs         w_arg,
                                                            const uint32_t* __restrict__ shortlist_ids,
                                                            float* __restrict__          out_logits,
                                                            uint32_t                     M,
                                                            uint32_t                     out_vocab,
                                                            uint32_t                     H,
                                                            bool                         gather_by_shortlist) {
    const uint32_t wave   = threadIdx.x >> 5u;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t v_idx  = blockIdx.x * 4u + wave;
    const uint32_t m_base = blockIdx.y * MB;
    if (v_idx >= out_vocab || m_base >= M) return;

    const uint32_t rpb = FULL_MB ? MB : min(MB, M - m_base);
    const uint32_t w_r = (gather_by_shortlist && shortlist_ids != nullptr) ? shortlist_ids[v_idx] : v_idx;
    if (w_r >= w_arg.rows) {
        if (lane == 0u) {
            #pragma unroll
            for (uint32_t mr = 0u; mr < MB; ++mr) {
                if (FULL_MB || mr < rpb) {
                    out_logits[static_cast<uint64_t>(m_base + mr) * out_vocab + v_idx] = -INFINITY;
                }
            }
        }
        return;
    }

    const uint32_t  k8      = H >> 3u;
    const P12Row    pr      = p12_row(static_cast<const uint8_t*>(w_arg.data),
                                      static_cast<const uint32_t*>(w_arg.scales),
                                      w_arg.rows, w_r, k8);
    const uint16_t* x_blk   = h_final + static_cast<uint64_t>(m_base) * H;
    const bool      x_a16   = ((reinterpret_cast<uintptr_t>(x_blk) & 15ULL) == 0ULL) && ((H & 7u) == 0u);
    uint32_t        esc_pos = 0u;

    float acc[MB];
    #pragma unroll
    for (uint32_t mr = 0u; mr < MB; ++mr) acc[mr] = 0.0f;

    if (lane < k8) {
        uint4 wv = df_p12_load_chunk_mono(pr, lane, esc_pos);
        for (uint32_t c = lane; c < k8; c += 32u) {
            const uint32_t cn = c + 32u;
            uint4 wv_n = make_uint4(0u, 0u, 0u, 0u);
            if (cn < k8) {
                wv_n = df_p12_load_chunk_mono(pr, cn, esc_pos);
            }
            const uint32_t k_off = c * 8u;
            #pragma unroll
            for (uint32_t mr = 0u; mr < MB; ++mr) {
                if (FULL_MB || mr < rpb) {
                    acc[mr] += dot8_bf16(wv, df_ld_bf8_opt(x_blk + static_cast<uint64_t>(mr) * H + k_off, x_a16));
                }
            }
            wv = wv_n;
        }
    }

    #pragma unroll
    for (uint32_t mr = 0u; mr < MB; ++mr) {
        if (FULL_MB || mr < rpb) {
            const float v = wave_sum_f32(acc[mr]);
            if (lane == 0u) out_logits[static_cast<uint64_t>(m_base + mr) * out_vocab + v_idx] = v;
        }
    }
}

template <uint32_t MB, bool FULL_MB>
__global__ __launch_bounds__(128) void k_dflash_lm_head_fp8(const uint16_t* __restrict__ h_final,
                                                            DFlashHeadWeightArgs         w_arg,
                                                            const uint32_t* __restrict__ shortlist_ids,
                                                            float* __restrict__          out_logits,
                                                            uint32_t                     M,
                                                            uint32_t                     out_vocab,
                                                            uint32_t                     H,
                                                            bool                         gather_by_shortlist) {
    const uint32_t wave   = threadIdx.x >> 5u; // 0..3
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t grp    = lane >> 4u;        // 0..1 (2 vocab rows/wave32 = 8 rows/WG!)
    const uint32_t li     = lane & 15u;        // 0..15 (16 lanes x 16 B = 256 B coalesced!)
    const uint32_t v_idx  = blockIdx.x * 8u + wave * 2u + grp;
    const uint32_t m_base = blockIdx.y * MB;
    if (v_idx >= out_vocab || m_base >= M) return;

    const uint32_t rpb = FULL_MB ? MB : min(MB, M - m_base);
    const uint32_t w_r = (gather_by_shortlist && shortlist_ids != nullptr) ? shortlist_ids[v_idx] : v_idx;
    if (w_r >= w_arg.rows) {
        if (li == 0u) {
            #pragma unroll
            for (uint32_t mr = 0u; mr < MB; ++mr) {
                if (FULL_MB || mr < rpb) {
                    out_logits[static_cast<uint64_t>(m_base + mr) * out_vocab + v_idx] = -INFINITY;
                }
            }
        }
        return;
    }

    const uint8_t*  wr    = static_cast<const uint8_t*>(w_arg.data) + static_cast<uint64_t>(w_r) * H;
    const uint16_t* x_blk = h_final + static_cast<uint64_t>(m_base) * H;
    const bool      x_a16 = ((reinterpret_cast<uintptr_t>(x_blk) & 15ULL) == 0ULL) && ((H & 7u) == 0u);
    const bool      w_a16 = ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL);
    const uint32_t  k16   = H >> 4u;

    float    acc[MB];
    uint32_t nan_m = 0u;
    #pragma unroll
    for (uint32_t mr = 0u; mr < MB; ++mr) acc[mr] = 0.0f;

    if (li < k16) {
        uint4 wv = df_ld_u4_opt(wr + static_cast<uint64_t>(li) * 16ULL, w_a16);
        for (uint32_t c = li; c < k16; c += 16u) {
            const uint32_t cn = c + 16u;
            uint4 wv_n = make_uint4(0u, 0u, 0u, 0u);
            if (cn < k16) {
                wv_n = df_ld_u4_opt(wr + static_cast<uint64_t>(cn) * 16ULL, w_a16);
            }
            nan_m |= df_fp8_word_nan_mask(wv.x) | df_fp8_word_nan_mask(wv.y) |
                     df_fp8_word_nan_mask(wv.z) | df_fp8_word_nan_mask(wv.w);

            const uint32_t k_off = c * 16u;
            // Decode first 8 FP8 weights ONCE and reuse across all MB rows!
            {
                const float4 w0 = df_fp8_unpack4_div256(wv.x);
                const float4 w1 = df_fp8_unpack4_div256(wv.y);
                #pragma unroll
                for (uint32_t mr = 0u; mr < MB; ++mr) {
                    if (FULL_MB || mr < rpb) {
                        const uint4 xv = df_ld_bf8_opt(x_blk + static_cast<uint64_t>(mr) * H + k_off, x_a16);
                        acc[mr] += df_dot8_f4_bf16(w0, w1, xv);
                    }
                }
            }
            // Decode second 8 FP8 weights ONCE and reuse across all MB rows!
            {
                const float4 w0 = df_fp8_unpack4_div256(wv.z);
                const float4 w1 = df_fp8_unpack4_div256(wv.w);
                #pragma unroll
                for (uint32_t mr = 0u; mr < MB; ++mr) {
                    if (FULL_MB || mr < rpb) {
                        const uint4 xv = df_ld_bf8_opt(x_blk + static_cast<uint64_t>(mr) * H + k_off + 8u, x_a16);
                        acc[mr] += df_dot8_f4_bf16(w0, w1, xv);
                    }
                }
            }
            wv = wv_n;
        }
    }

    const uint32_t any_nan = df_group16_or(nan_m & 0x80808080u);
    const float    sc      = (w_arg.scales != nullptr) ? static_cast<const float*>(w_arg.scales)[w_r] : 1.0f;
    #pragma unroll
    for (uint32_t mr = 0u; mr < MB; ++mr) {
        if (FULL_MB || mr < rpb) {
            const float s = df_group16_sum(acc[mr]);
            if (li == 0u) {
                const float v = (any_nan != 0u) ? qnan_f32() : ((s * 256.0f) * sc);
                out_logits[static_cast<uint64_t>(m_base + mr) * out_vocab + v_idx] = v;
            }
        }
    }
}

template <uint32_t MB, bool FULL_MB>
__global__ __launch_bounds__(64) void k_dflash_lm_head_nvfp4(const uint16_t* __restrict__ h_final,
                                                             DFlashHeadWeightArgs         w_arg,
                                                             const uint32_t* __restrict__ shortlist_ids,
                                                             float* __restrict__          out_logits,
                                                             uint32_t                     M,
                                                             uint32_t                     out_vocab,
                                                             uint32_t                     H,
                                                             bool                         gather_by_shortlist) {
    const uint32_t wave   = threadIdx.x >> 5u; // 0..1
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t grp    = lane >> 3u;        // 0..3
    const uint32_t li     = lane & 7u;         // 0..7
    const uint32_t v_idx  = blockIdx.x * 8u + wave * 4u + grp;
    const uint32_t m_base = blockIdx.y * MB;
    if (v_idx >= out_vocab || m_base >= M) return;

    const uint32_t rpb = FULL_MB ? MB : min(MB, M - m_base);
    const uint32_t w_r = (gather_by_shortlist && shortlist_ids != nullptr) ? shortlist_ids[v_idx] : v_idx;
    if (w_r >= w_arg.rows) {
        if (li == 0u) {
            #pragma unroll
            for (uint32_t mr = 0u; mr < MB; ++mr) {
                if (FULL_MB || mr < rpb) {
                    out_logits[static_cast<uint64_t>(m_base + mr) * out_vocab + v_idx] = -INFINITY;
                }
            }
        }
        return;
    }

    const uint8_t*  wr    = static_cast<const uint8_t*>(w_arg.data)   + static_cast<uint64_t>(w_r) * (H >> 1u);
    const uint8_t*  sr    = static_cast<const uint8_t*>(w_arg.scales) + static_cast<uint64_t>(w_r) * (H >> 4u);
    const uint16_t* x_blk = h_final + static_cast<uint64_t>(m_base) * H;
    const bool      x_a16 = ((reinterpret_cast<uintptr_t>(x_blk) & 15ULL) == 0ULL) && ((H & 7u) == 0u);
    const bool      w_a16 = ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL);
    const bool      s_ev  = ((reinterpret_cast<uintptr_t>(sr) & 1ULL) == 0ULL);
    const uint32_t  nc32  = H >> 5u;

    float acc[MB];
    #pragma unroll
    for (uint32_t mr = 0u; mr < MB; ++mr) acc[mr] = 0.0f;

    if (li < nc32) {
        uint4    w4  = df_ld_u4_opt(wr + static_cast<uint64_t>(li) * 16ULL, w_a16);
        uint16_t s16 = df_ld_u16_opt(sr + static_cast<uint64_t>(li) * 2ULL, s_ev);
        for (uint32_t c = li; c < nc32; c += 8u) {
            const uint32_t cn = c + 8u;
            uint4    w4_n  = make_uint4(0u, 0u, 0u, 0u);
            uint16_t s16_n = 0u;
            if (cn < nc32) {
                w4_n  = df_ld_u4_opt(wr + static_cast<uint64_t>(cn) * 16ULL, w_a16);
                s16_n = df_ld_u16_opt(sr + static_cast<uint64_t>(cn) * 2ULL, s_ev);
            }
            const float    sf0   = df_fp8_e4m3_to_f32_perm(s16 & 0xFFu);
            const float    sf1   = df_fp8_e4m3_to_f32_perm(s16 >> 8u);
            const uint32_t k_off = c * 32u;
            float4 a0, a1;

            df_e2m1_unpack8_perm(w4.x, a0, a1);
            #pragma unroll
            for (uint32_t mr = 0u; mr < MB; ++mr) {
                if (FULL_MB || mr < rpb) {
                    acc[mr] = fmaf(df_dot8_f4_bf16(a0, a1, df_ld_bf8_opt(x_blk + static_cast<uint64_t>(mr) * H + k_off, x_a16)), sf0, acc[mr]);
                }
            }
            df_e2m1_unpack8_perm(df_tie_after(w4.y, acc[0]), a0, a1);
            #pragma unroll
            for (uint32_t mr = 0u; mr < MB; ++mr) {
                if (FULL_MB || mr < rpb) {
                    acc[mr] = fmaf(df_dot8_f4_bf16(a0, a1, df_ld_bf8_opt(x_blk + static_cast<uint64_t>(mr) * H + k_off + 8u, x_a16)), sf0, acc[mr]);
                }
            }
            df_e2m1_unpack8_perm(df_tie_after(w4.z, acc[0]), a0, a1);
            #pragma unroll
            for (uint32_t mr = 0u; mr < MB; ++mr) {
                if (FULL_MB || mr < rpb) {
                    acc[mr] = fmaf(df_dot8_f4_bf16(a0, a1, df_ld_bf8_opt(x_blk + static_cast<uint64_t>(mr) * H + k_off + 16u, x_a16)), sf1, acc[mr]);
                }
            }
            df_e2m1_unpack8_perm(df_tie_after(w4.w, acc[0]), a0, a1);
            #pragma unroll
            for (uint32_t mr = 0u; mr < MB; ++mr) {
                if (FULL_MB || mr < rpb) {
                    acc[mr] = fmaf(df_dot8_f4_bf16(a0, a1, df_ld_bf8_opt(x_blk + static_cast<uint64_t>(mr) * H + k_off + 24u, x_a16)), sf1, acc[mr]);
                }
            }
            w4  = w4_n;
            s16 = s16_n;
        }
    }

    if (((H & 16u) != 0u) && (li == 0u)) {
        const uint32_t u     = nc32 * 2u;
        const uint2    raw   = *reinterpret_cast<const uint2*>(wr + static_cast<uint64_t>(u) * 8ULL);
        const float    sf    = df_fp8_e4m3_to_f32_perm(static_cast<uint32_t>(sr[u]));
        const uint32_t k_off = u * 16u;
        float4 a0, a1;
        df_e2m1_unpack8_perm(raw.x, a0, a1);
        #pragma unroll
        for (uint32_t mr = 0u; mr < MB; ++mr) {
            if (FULL_MB || mr < rpb) {
                acc[mr] = fmaf(df_dot8_f4_bf16(a0, a1, df_ld_bf8_opt(x_blk + static_cast<uint64_t>(mr) * H + k_off, x_a16)), sf, acc[mr]);
            }
        }
        df_e2m1_unpack8_perm(raw.y, a0, a1);
        #pragma unroll
        for (uint32_t mr = 0u; mr < MB; ++mr) {
            if (FULL_MB || mr < rpb) {
                acc[mr] = fmaf(df_dot8_f4_bf16(a0, a1, df_ld_bf8_opt(x_blk + static_cast<uint64_t>(mr) * H + k_off + 8u, x_a16)), sf, acc[mr]);
            }
        }
    }

    const float* amax_p = static_cast<const float*>(w_arg.amax);
    const float  amax_v = (amax_p != nullptr) ? ((w_arg.amax_count >= w_arg.rows) ? amax_p[w_r] : amax_p[0]) : 1.0f;
    const float  gsc    = (w_arg.outer_denom > 0.0f) ? nv_global_scale(amax_v, w_arg.outer_denom) : amax_v;
    #pragma unroll
    for (uint32_t mr = 0u; mr < MB; ++mr) {
        if (FULL_MB || mr < rpb) {
            const float v = df_group8_sum(acc[mr]) * gsc;
            if (li == 0u) out_logits[static_cast<uint64_t>(m_base + mr) * out_vocab + v_idx] = v;
        }
    }
}

// Coalesced 128 B-cacheline BF16 WMMA FP8_PerRow 32K Shortlist / 200K LM Head (`M >= 4, H % 128 == 0`).
// Uses `wmma(xf, wf, acc)` so each lane `(h_hlf, l_idx)` owns ONE vocab column `v`, loads `sc[w_r]`
// & `s_nan[n_loc]` ONCE, and writes 64 B coalesced FP32 logits across adjacent lanes!
template <uint32_t BM, uint32_t NWAVES>
__global__ __launch_bounds__(NWAVES * 32u, 2) void k_dflash_lm_head_fp8_wmma(
    const uint16_t* __restrict__ h_final,
    DFlashHeadWeightArgs         w_arg,
    const uint32_t* __restrict__ shortlist_ids,
    float* __restrict__          out_logits,
    uint32_t                     M,
    uint32_t                     out_vocab,
    uint32_t                     H,
    bool                         gather_by_shortlist) {
    static_assert((BM == 16u && NWAVES == 4u) || (BM == 32u && NWAVES == 8u),
                  "BM/NWAVES must be (16,4) or (32,8)");
    constexpr uint32_t W_ITERS = (NWAVES == 4u) ? 4u : 2u; // 64 rows / (NWAVES * 4 rows/iter)
    constexpr uint32_t X_ITERS = (NWAVES == 4u) ? 2u : 2u; // 16 rows / 8 rows (4w) OR 32 rows / 16 rows (8w)

    const uint32_t v_base = blockIdx.x * 64u;
    const uint32_t m_base = blockIdx.y * BM;
    if (v_base >= out_vocab || m_base >= M) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t wave    = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t h_hlf   = lane >> 4u;
    const uint32_t l_idx   = lane & 15u;
    const uint32_t wm_tile = (NWAVES == 8u) ? (wave >> 2u) : 0u;
    const uint32_t wn_tile = wave & 3u;

    alignas(16) __shared__ uint4    s_x[BM][16];  // 4 KiB (BM=16) or 8 KiB (BM=32)
    alignas(16) __shared__ uint4    s_w[64][16];  // 16 KiB -> total 20/24 KiB (2-3 WGs/CU!)
    __shared__             uint32_t s_wr[64];
    __shared__             uint32_t s_nan[64];

    if (tid < 64u) {
        const uint32_t vi = v_base + tid;
        uint32_t wr = 0xFFFFFFFFu;
        if (vi < out_vocab) {
            wr = (gather_by_shortlist && shortlist_ids != nullptr) ? shortlist_ids[vi] : vi;
            if (wr >= w_arg.rows) wr = 0xFFFFFFFFu;
        }
        s_wr[tid]  = wr;
        s_nan[tid] = 0u;
    }
    df_lds_barrier();

    const uint8_t* w_data = static_cast<const uint8_t*>(w_arg.data);
    const uint32_t xm0    = tid >> 4u; // 0..7 (4w) or 0..15 (8w)
    const uint32_t xc8    = tid & 15u; // 0..15 (256 B coalesced)
    const uint32_t wr0    = tid >> 3u; // 0..15 (4w) or 0..31 (8w)
    const uint32_t wc16   = tid & 7u;  // 0..7  (8 lanes x 16 B = FULL 128 B cache line!)

    uint32_t nan_m[W_ITERS];
    #pragma unroll
    for (uint32_t it = 0u; it < W_ITERS; ++it) nan_m[it] = 0u;

    df_v8f32 acc = df_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t m_row = wm_tile * 16u + l_idx;
    const uint32_t n_row = wn_tile * 16u + l_idx;

    for (uint32_t k0 = 0u; k0 < H; k0 += 128u) {
        #pragma unroll
        for (uint32_t it = 0u; it < X_ITERS; ++it) {
            const uint32_t m_loc = xm0 + it * (NWAVES * 2u);
            const uint32_t gm    = m_base + m_loc;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (gm < M) {
                xv = *reinterpret_cast<const uint4*>(h_final + static_cast<uint64_t>(gm) * H + k0 + xc8 * 8u);
            }
            s_x[m_loc][xc8 ^ (m_loc & 7u)] = xv;
        }

        #pragma unroll
        for (uint32_t it = 0u; it < W_ITERS; ++it) {
            const uint32_t wn_r = wr0 + it * (NWAVES * 4u);
            const uint32_t wr   = s_wr[wn_r];
            const uint32_t sw   = wn_r & 7u;
            const uint32_t b8   = wc16 * 2u;
            if (wr != 0xFFFFFFFFu) {
                const uint4 wv = *reinterpret_cast<const uint4*>(
                    w_data + static_cast<uint64_t>(wr) * H + k0 + wc16 * 16u);
                nan_m[it] |= df_fp8_word_nan_mask(wv.x) | df_fp8_word_nan_mask(wv.y) |
                             df_fp8_word_nan_mask(wv.z) | df_fp8_word_nan_mask(wv.w);
                s_w[wn_r][(b8 + 0u) ^ sw] = df_fp8_div256_to_u4bf16(wv.x, wv.y);
                s_w[wn_r][(b8 + 1u) ^ sw] = df_fp8_div256_to_u4bf16(wv.z, wv.w);
            } else {
                s_w[wn_r][(b8 + 0u) ^ sw] = make_uint4(0u, 0u, 0u, 0u);
                s_w[wn_r][(b8 + 1u) ^ sw] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        df_lds_barrier();

        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint32_t c8 = ks * 2u + h_hlf;
            const df_v8bf16 xf = df_u4_to_v8bf16(s_x[m_row][c8 ^ (m_row & 7u)]);
            const df_v8bf16 wf = df_u4_to_v8bf16(s_w[n_row][c8 ^ (n_row & 7u)]);
            acc = df_wmma_bf16_16x16x16(xf, wf, acc);
        }
        df_lds_barrier();
    }

    // Reduce FP8 NaN flags across the 8 lanes that loaded each vocab row!
    #pragma unroll
    for (uint32_t it = 0u; it < W_ITERS; ++it) {
        uint32_t m = nan_m[it] & 0x80808080u;
        m |= __shfl_xor(m, 4, 32);
        m |= __shfl_xor(m, 2, 32);
        m |= __shfl_xor(m, 1, 32);
        if (wc16 == 0u) {
            s_nan[wr0 + it * (NWAVES * 4u)] = m;
        }
    }
    df_lds_barrier();

    const uint32_t vi = v_base + n_row;
    if (vi < out_vocab) {
        const uint32_t wr      = s_wr[n_row];
        const bool     bad_row = (wr == 0xFFFFFFFFu);
        const bool     any_nan = (!bad_row) && (s_nan[n_row] != 0u);
        const float    sc      = (!bad_row && w_arg.scales != nullptr)
                                   ? static_cast<const float*>(w_arg.scales)[wr] : 1.0f;
        const float    scale_m = 256.0f * sc;
        const uint32_t m_off   = m_base + wm_tile * 16u + h_hlf * 8u;
        #pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t gm = m_off + e;
            if (gm < M) {
                const float v = bad_row ? -INFINITY : (any_nan ? qnan_f32() : (acc[e] * scale_m));
                out_logits[static_cast<uint64_t>(gm) * out_vocab + vi] = v;
            }
        }
    }
}

// ============================================================================
// 7. Parallel 4-Wave In-Register Wave32 Bitonic 2-Stage Exact Top-16 + Remap
//    - ZERO LDS and ZERO barriers in the inner scan loop (`__shfl_xor` only!)
//    - 4 waves/WG across 64 chunks (448 WGs for M=7 -> 7 WGs/CU!), 10x+ faster!
//    - Strictly deterministic total order `df_cand_better` (non-NaN > NaN, lower id wins ties).
// ============================================================================
__device__ __forceinline__ void df_wave32_merge_top16(float& v, int32_t& id, uint32_t lane) {
    const uint32_t lid    = lane & 15u;
    const bool     hi_hlf = (lane >= 16u);
    // 1. Sort lanes 16..31 ascending (worst at lane 16 .. best at lane 31).
    //    `j in {1,2,4,8}` never crosses between 0..15 and 16..31, leaving 0..15 untouched!
    #pragma unroll
    for (uint32_t k = 2u; k <= 16u; k <<= 1u) {
        #pragma unroll
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
            const float   pv = __shfl_xor(v,  static_cast<int>(j), 32);
            const int32_t pi = __shfl_xor(id, static_cast<int>(j), 32);
            if (hi_hlf) {
                const bool keep_better = (((lid & k) != 0u) == ((lid & j) == 0u));
                const bool take_peer   = keep_better ? df_cand_better(pv, pi, v, id)
                                                     : df_cand_better(v, id, pv, pi);
                if (take_peer) {
                    v  = pv;
                    id = pi;
                }
            }
        }
    }
    // 2. Lanes 0..15 descending + lanes 16..31 ascending => bitonic-32; merge descending!
    #pragma unroll
    for (uint32_t j = 16u; j > 0u; j >>= 1u) {
        const float   pv = __shfl_xor(v,  static_cast<int>(j), 32);
        const int32_t pi = __shfl_xor(id, static_cast<int>(j), 32);
        const bool keep_better = ((lane & j) == 0u);
        const bool take_peer   = keep_better ? df_cand_better(pv, pi, v, id)
                                             : df_cand_better(v, id, pv, pi);
        if (take_peer) {
            v  = pv;
            id = pi;
        }
    }
}

__device__ __forceinline__ void df_wave32_feed_top16(float&   best_v,
                                                     int32_t& best_id,
                                                     float    in_v,
                                                     int32_t  in_id,
                                                     bool     valid,
                                                     uint32_t lane) {
    const float   t_v  = __shfl(best_v,  15, 32);
    const int32_t t_id = __shfl(best_id, 15, 32);
    const uint32_t mask = static_cast<uint32_t>(__ballot(valid && df_cand_better(in_v, in_id, t_v, t_id)));
    if (mask == 0u) return;

    if ((mask & 0xFFFFu) != 0u) {
        const float   lo_v = __shfl_xor(in_v,  16, 32);
        const int32_t lo_i = __shfl_xor(in_id, 16, 32);
        if (lane >= 16u) {
            best_v  = lo_v;
            best_id = lo_i;
        }
        df_wave32_merge_top16(best_v, best_id, lane);
    }
    if ((mask >> 16u) != 0u) {
        const float   t2_v  = __shfl(best_v,  15, 32);
        const int32_t t2_id = __shfl(best_id, 15, 32);
        if (__ballot(valid && (lane >= 16u) && df_cand_better(in_v, in_id, t2_v, t2_id)) != 0ULL) {
            if (lane >= 16u) {
                best_v  = in_v;
                best_id = in_id;
            }
            df_wave32_merge_top16(best_v, best_id, lane);
        }
    }
}

// Stage 1: Grid (pad(num_chunks), M, 1), Block (128, 1, 1) (4 wave32s/WG)
__global__ __launch_bounds__(128) void k_dflash_top16_s1(const float* __restrict__ logits,
                                                         int32_t* __restrict__     s1_ids,
                                                         float* __restrict__       s1_vals,
                                                         uint32_t                  M,
                                                         uint32_t                  vocab_size,
                                                         uint32_t                  num_chunks) {
    const uint32_t ch   = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5u; // 0..3
    const uint32_t lane = tid & 31u;
    if (ch >= num_chunks || m >= M) return;

    const uint32_t chunk_sz = (vocab_size + num_chunks - 1u) / num_chunks;
    const uint32_t lo       = ch * chunk_sz;
    const uint32_t hi       = min(lo + chunk_sz, vocab_size);
    const float*   row      = logits + static_cast<uint64_t>(m) * vocab_size;

    float   best_v  = -INFINITY;
    int32_t best_id = 0x7FFFFFFF;

    for (uint32_t base = lo + wave * 32u; base < hi; base += 128u) {
        const uint32_t idx   = base + lane;
        const bool     valid = (idx < hi);
        const float    v     = valid ? row[idx] : -INFINITY;
        const int32_t  id    = valid ? static_cast<int32_t>(idx) : 0x7FFFFFFF;
        df_wave32_feed_top16(best_v, best_id, v, id, valid, lane);
    }

    __shared__ float   s_wv[3][16];
    __shared__ int32_t s_wi[3][16];
    if (wave > 0u && lane < kDFlashTopK) {
        s_wv[wave - 1u][lane] = best_v;
        s_wi[wave - 1u][lane] = best_id;
    }
    df_lds_barrier();

    if (wave == 0u) {
        #pragma unroll
        for (uint32_t w = 0u; w < 3u; ++w) {
            if (lane >= 16u) {
                best_v  = s_wv[w][lane - 16u];
                best_id = s_wi[w][lane - 16u];
            }
            df_wave32_merge_top16(best_v, best_id, lane);
        }
        if (lane < kDFlashTopK) {
            const uint64_t off = (static_cast<uint64_t>(m) * num_chunks + ch) * kDFlashTopK + lane;
            s1_ids[off]  = best_id;
            s1_vals[off] = best_v;
        }
    }
}

// Stage 2: Grid (M, 1, 1), Block (128, 1, 1) (4 wave32s/WG + inline shortlist ID remap!)
__global__ __launch_bounds__(128) void k_dflash_top16_s2(const int32_t* __restrict__  s1_ids,
                                                         const float* __restrict__    s1_vals,
                                                         const uint32_t* __restrict__ shortlist_ids,
                                                         int32_t* __restrict__        out_ids,
                                                         float* __restrict__          out_vals,
                                                         uint32_t                     M,
                                                         uint32_t                     num_chunks,
                                                         uint32_t                     shortlist_vocab) {
    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5u; // 0..3
    const uint32_t lane = tid & 31u;
    if (m >= M) return;

    const uint32_t total = num_chunks * kDFlashTopK;
    const int32_t* in_i  = s1_ids  + static_cast<uint64_t>(m) * total;
    const float*   in_v  = s1_vals + static_cast<uint64_t>(m) * total;

    float   best_v  = -INFINITY;
    int32_t best_id = 0x7FFFFFFF;

    for (uint32_t base = wave * 32u; base < total; base += 128u) {
        const uint32_t idx   = base + lane;
        const bool     valid = (idx < total);
        const float    v     = valid ? in_v[idx] : -INFINITY;
        const int32_t  id    = valid ? in_i[idx] : 0x7FFFFFFF;
        df_wave32_feed_top16(best_v, best_id, v, id, valid, lane);
    }

    __shared__ float   s_wv[3][16];
    __shared__ int32_t s_wi[3][16];
    if (wave > 0u && lane < kDFlashTopK) {
        s_wv[wave - 1u][lane] = best_v;
        s_wi[wave - 1u][lane] = best_id;
    }
    df_lds_barrier();

    if (wave == 0u) {
        #pragma unroll
        for (uint32_t w = 0u; w < 3u; ++w) {
            if (lane >= 16u) {
                best_v  = s_wv[w][lane - 16u];
                best_id = s_wi[w][lane - 16u];
            }
            df_wave32_merge_top16(best_v, best_id, lane);
        }
        if (lane < kDFlashTopK) {
            int32_t final_id = best_id;
            if (shortlist_ids != nullptr && shortlist_vocab > 0u &&
                final_id >= 0 && static_cast<uint32_t>(final_id) < shortlist_vocab) {
                final_id = static_cast<int32_t>(shortlist_ids[static_cast<uint32_t>(final_id)]);
            }
            const uint64_t off = static_cast<uint64_t>(m) * kDFlashTopK + lane;
            out_ids[off]  = final_id;
            out_vals[off] = best_v;
        }
    }
}

// ============================================================================
// 8. Exact Pairwise CandidateSelector (Linear Chain + Batched B=1..16 + Mode B)
//    Grid: (batch_count, 1, 1), Block: (256, 1, 1) (16 cands x 16 lanes, wave32-uniform!)
// ============================================================================
__global__ void k_dflash_cand_select(DFlashSelectorLaunchArgs a) {
    const uint32_t b   = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (b >= a.batch_count) return;

    __shared__ float    s_ph[256];
    __shared__ float    s_logits[16];
    __shared__ int32_t  s_vids[16];
    __shared__ int32_t  s_prev;
    __shared__ uint32_t s_stop;

    const int32_t*  cand_ids    = static_cast<const int32_t*>(a.cand_ids);
    const float*    cand_base   = static_cast<const float*>(a.cand_base);
    const float*    hidden_proj = static_cast<const float*>(a.hidden_proj);
    const uint16_t* pred_cb     = static_cast<const uint16_t*>(a.pred_cb);
    const uint16_t* succ_cb     = static_cast<const uint16_t*>(a.succ_cb);
    const int32_t*  anchor_ids  = static_cast<const int32_t*>(a.anchor_ids);
    int32_t*        out_ids     = static_cast<int32_t*>(a.out_ids);
    float*          out_probs   = static_cast<float*>(a.out_probs);
    uint32_t*       out_k       = static_cast<uint32_t*>(a.out_k);
    float*          out_cprobs  = static_cast<float*>(a.out_cand_probs);

    const uint32_t K_draft  = a.K_draft;
    const uint32_t top_k    = min(a.top_k, kDFlashTopK);
    const uint32_t out_st   = (a.out_stride > 0u) ? a.out_stride : K_draft;
    const uint32_t row_base = b * K_draft;
    const auto*    dsp      = static_cast<const DFlashStepParamsDev*>(a.d_step_params);
    const bool     use_dsp  = (dsp != nullptr) && (a.batch_count == 1u);
    const uint32_t a_pos    = use_dsp ? dsp->anchor_pos : a.anchor_pos[b];
    const float    temp     = use_dsp ? dsp->temperature : a.stream_temp[b];
    const uint2    rng_key  = use_dsp ? make_uint2(dsp->seed_lo, dsp->seed_hi)
                                      : make_uint2(a.seed_lo[b], a.seed_hi[b]);
    const bool     ig_eos   = use_dsp ? (dsp->ignore_eos != 0u)
                                      : (((a.ignore_eos_mask >> min(b, 31u)) & 1u) != 0u);
    const float    step_tau = use_dsp ? dsp->step_tau    : a.step_tau;
    const float    cum_cut  = use_dsp ? dsp->cum_cut     : a.cum_cut;
    const uint32_t min_dk   = use_dsp ? dsp->min_draft_k : a.min_draft_k;
    const uint32_t cand_j   = tid >> 4u; // 0..15
    const uint32_t lane16   = tid & 15u; // 0..15

    if (tid == 0u) {
        s_prev   = (anchor_ids != nullptr) ? anchor_ids[b] : (use_dsp ? dsp->anchor_tok : 0);
        s_stop   = 0u;
        out_k[b] = 0u;
    }
    df_lds_barrier();

    float running_cum = 1.0f;
    for (uint32_t s = 0u; s < K_draft; ++s) {
        const int32_t prev_id = s_prev;
        const bool    prev_ok = (prev_id >= 0) && (a.vocab_cb == 0u || static_cast<uint32_t>(prev_id) < a.vocab_cb);
        const float   pv      = (tid < a.rank && prev_ok)
                                  ? bf16_to_f32(pred_cb[static_cast<uint64_t>(prev_id) * a.rank + tid]) : 0.0f;
        const float   hv      = (tid < a.rank)
                                  ? hidden_proj[static_cast<uint64_t>(row_base + s) * a.rank + tid] : 0.0f;
        s_ph[tid] = pv * hv;
        df_lds_barrier();

        const bool    j_ok   = (cand_j < top_k);
        const int32_t vid    = j_ok ? cand_ids[static_cast<uint64_t>(row_base + s) * kDFlashTopK + cand_j] : -1;
        const bool    vid_ok = j_ok && (vid >= 0) && (a.vocab_cb == 0u || static_cast<uint32_t>(vid) < a.vocab_cb);
        float dt = 0.0f;
        if (vid_ok) {
            const uint16_t* srow = succ_cb + static_cast<uint64_t>(vid) * a.rank;
            for (uint32_t off = lane16 * 4u; off < a.rank; off += 64u) {
                dt += dot4_f32(ld_bf4(srow + off), *reinterpret_cast<const float4*>(s_ph + off));
            }
        }
        // Wave32-uniform 16-lane butterfly reduction (lanes 0..15 and 16..31 reduce independently!)
        dt += __shfl_xor(dt, 1, 32);
        dt += __shfl_xor(dt, 2, 32);
        dt += __shfl_xor(dt, 4, 32);
        dt += __shfl_xor(dt, 8, 32);

        if (lane16 == 0u) {
            s_vids[cand_j] = vid_ok ? vid : -1;
            if (!vid_ok) {
                s_logits[cand_j] = -INFINITY;
            } else {
                const float raw = cand_base[static_cast<uint64_t>(row_base + s) * kDFlashTopK + cand_j] + dt;
                s_logits[cand_j] = (a.softcap > 0.0f) ? softcap_f32(raw, a.softcap) : raw;
            }
        }
        df_lds_barrier();

        if (tid == 0u) {
            const bool     sampled    = (temp > 0.0f);
            const uint32_t philox_tag = (out_cprobs != nullptr) ? 7u : 0u;
            const float    inv_t      = sampled ? (1.0f / temp) : 1.0f;
            float    best_score = -INFINITY;
            int32_t  best_vid   = 0;
            uint32_t best_j     = 0u;
            float    max_l      = -INFINITY;

            for (uint32_t j = 0u; j < top_k; ++j) {
                const int32_t v = s_vids[j];
                const float   l = s_logits[j];
                if (v < 0 || !is_finite_f32(l)) continue;
                const float scaled = sampled ? (l * inv_t) : l;
                max_l = fmaxf(max_l, scaled);
                const float sc = sampled
                    ? (scaled + df_philox_gumbel(static_cast<uint32_t>(v), a_pos + s, philox_tag, rng_key))
                    : scaled;
                if (df_cand_better(sc, v, best_score, best_vid)) {
                    best_score = sc;
                    best_vid   = v;
                    best_j     = j;
                }
            }

            float sum_e = 0.0f;
            const bool need_full = (out_cprobs != nullptr) && sampled;
            const bool need_conf = need_full || sampled || (step_tau > 0.0f) || (cum_cut > 0.0f);
            if (need_conf && is_finite_f32(max_l)) {
                for (uint32_t j = 0u; j < top_k; ++j) {
                    const int32_t v = s_vids[j];
                    const float   l = s_logits[j];
                    if (v >= 0 && is_finite_f32(l)) {
                        sum_e += expf((sampled ? (l * inv_t) : l) - max_l);
                    }
                }
            }

            if (out_cprobs != nullptr) {
                const uint64_t cb_base = static_cast<uint64_t>(row_base + s) * kDFlashTopK;
                if (sampled) {
                    const float inv_sum = (sum_e > 0.0f && is_finite_f32(max_l)) ? (1.0f / sum_e) : 0.0f;
                    for (uint32_t j = 0u; j < kDFlashTopK; ++j) {
                        if (j < top_k && s_vids[j] >= 0 && is_finite_f32(s_logits[j]) && inv_sum > 0.0f) {
                            out_cprobs[cb_base + j] = expf((s_logits[j] * inv_t) - max_l) * inv_sum;
                        } else {
                            out_cprobs[cb_base + j] = 0.0f;
                        }
                    }
                } else {
                    for (uint32_t j = 0u; j < kDFlashTopK; ++j) {
                        out_cprobs[cb_base + j] = (j == best_j) ? 1.0f : 0.0f;
                    }
                }
            }

            float prob_conf = 1.0f;
            float max_q     = 1.0f;
            if (need_conf && is_finite_f32(max_l) && sum_e > 0.0f) {
                const float sel_l = sampled ? (s_logits[best_j] * inv_t) : s_logits[best_j];
                prob_conf = is_finite_f32(sel_l) ? (expf(sel_l - max_l) / sum_e) : 0.0f;
                max_q     = 1.0f / sum_e;
            } else if (need_conf) {
                max_q = 0.0f;
            }

            // F_{s-1}-measurable stopping (zero bias when T > 0!)
            const float stop_conf = sampled ? max_q : prob_conf;
            const float next_cum  = running_cum * stop_conf;
            const float eff_tau   = (s == 0u && min_dk == 0u) ? fminf(step_tau, 0.35f) : step_tau;
            if (s >= min_dk &&
                ((eff_tau > 0.0f && stop_conf < eff_tau) ||
                 (cum_cut > 0.0f && next_cum < cum_cut))) {
                s_stop = 1u;
            } else {
                running_cum = next_cum;
                out_ids[static_cast<uint64_t>(b) * out_st + s]   = best_vid;
                out_probs[static_cast<uint64_t>(b) * out_st + s] = sampled ? prob_conf : 1.0f;
                s_prev                                           = best_vid;
                out_k[b]                                         = s + 1u;
                if (!ig_eos && best_vid == a.eos_token_id) {
                    s_stop = 1u;
                }
            }
        }
        df_lds_barrier();
        if (s_stop != 0u) break;
    }
}

// ============================================================================
// 9. Adaptive Multi-Branch Tree Builder (`DFlashTreeOutputDev`)
//    Grid: (1, 1, 1), Block: (256, 1, 1)
// ============================================================================
__device__ __forceinline__ void df_write_node_cands(int32_t* out_cids, float* out_cprobs, uint32_t node_u,
                                                    const int32_t vids[16], const float probs[16]) {
    if (out_cids == nullptr || out_cprobs == nullptr || node_u >= 16u) return;
    const uint64_t base = static_cast<uint64_t>(node_u) * kDFlashTopK;
    for (uint32_t j = 0u; j < kDFlashTopK; ++j) {
        out_cids[base + j]   = vids[j];
        out_cprobs[base + j] = probs[j];
    }
}

__global__ void k_dflash_tree_build(DFlashTreeBuildLaunchArgs a) {
    const uint32_t tid = threadIdx.x;

    __shared__ float               s_ph[256];
    __shared__ float               s_logits[16];
    __shared__ int32_t             s_vids[16];
    __shared__ float               s_q[16];
    __shared__ uint32_t            s_s_idx[16];
    __shared__ uint32_t            s_g_idx[16];
    __shared__ DFlashTreeOutputDev s_out;
    __shared__ float               s_path_prob[16];
    __shared__ uint32_t            s_ext_len[16];
    __shared__ uint32_t            s_branch_tips[16];
    __shared__ uint32_t            s_tip_active[16];
    __shared__ uint32_t            s_n_tips;
    __shared__ int32_t             s_alt_parent[16];
    __shared__ uint32_t            s_alt_depth[16];
    __shared__ int32_t             s_alt_tok[16];
    __shared__ float               s_alt_prob[16];
    __shared__ float               s_alt_path[16];
    __shared__ uint32_t            s_n_alts;
    __shared__ uint32_t            s_phase;
    __shared__ uint32_t            s_cur_s;
    __shared__ uint32_t            s_cur_u;
    __shared__ uint32_t            s_cmd_s;
    __shared__ int32_t             s_cmd_prev;
    __shared__ uint32_t            s_cmd_node;
    __shared__ uint32_t            s_done;
    __shared__ float               s_running_cum;
    __shared__ uint32_t            s_cfg_apos;
    __shared__ uint32_t            s_cfg_seed_lo;
    __shared__ uint32_t            s_cfg_seed_hi;
    __shared__ uint32_t            s_cfg_ig_eos;
    __shared__ uint32_t            s_cfg_min_dk;
    __shared__ float               s_cfg_temp;
    __shared__ float               s_cfg_stau;
    __shared__ float               s_cfg_ccut;

    const int32_t*  cand_ids    = static_cast<const int32_t*>(a.cand_ids);
    const float*    cand_base   = static_cast<const float*>(a.cand_base);
    const float*    hidden_proj = static_cast<const float*>(a.hidden_proj);
    const uint16_t* pred_cb     = static_cast<const uint16_t*>(a.pred_cb);
    const uint16_t* succ_cb     = static_cast<const uint16_t*>(a.succ_cb);

    const uint32_t K_draft = min(a.K_draft, 15u);
    const uint32_t R_cap   = min(max(a.max_tree_rows, 1u), 16u);
    const uint32_t top_k   = min(a.top_k, kDFlashTopK);
    const uint32_t cand_j  = tid >> 4u;
    const uint32_t lane16  = tid & 15u;

    if (tid == 0u) {
        const auto*    dsp     = static_cast<const DFlashStepParamsDev*>(a.d_step_params);
        const bool     use_dsp = (dsp != nullptr);
        const int32_t* anc_p   = static_cast<const int32_t*>(a.anchor_id);
        s_cfg_apos             = use_dsp ? dsp->anchor_pos  : a.anchor_pos;
        s_cfg_temp             = use_dsp ? dsp->temperature : a.temperature;
        s_cfg_seed_lo          = use_dsp ? dsp->seed_lo     : a.seed_lo;
        s_cfg_seed_hi          = use_dsp ? dsp->seed_hi     : a.seed_hi;
        s_cfg_ig_eos           = use_dsp ? dsp->ignore_eos  : a.ignore_eos;
        s_cfg_stau             = use_dsp ? dsp->step_tau    : a.step_tau;
        s_cfg_ccut             = use_dsp ? dsp->cum_cut     : a.cum_cut;
        s_cfg_min_dk           = use_dsp ? dsp->min_draft_k : a.min_draft_k;
        s_n_tips      = 0u;
        s_n_alts      = 0u;
        s_phase       = 0u;
        s_cur_s       = 0u;
        s_cur_u       = 0u;
        s_cmd_s       = 0u;
        s_cmd_node    = 0u;
        s_running_cum = 1.0f;
        s_done        = (K_draft == 0u || R_cap < 2u) ? 1u : 0u;
        const int32_t anc = (anc_p != nullptr) ? anc_p[0] : (use_dsp ? dsp->anchor_tok : 0);
        for (uint32_t i = 0u; i < 16u; ++i) {
            s_out.token_ids[i]     = 0;
            s_out.parent[i]        = -1;
            s_out.depth[i]         = 0u;
            s_out.ancestor_mask[i] = 0u;
            s_out.node_probs[i]    = 0.0f;
            s_out.child_count[i]   = 0u;
            s_path_prob[i]         = 0.0f;
            s_ext_len[i]           = 0u;
            s_tip_active[i]        = 0u;
        }
        for (uint32_t i = 0u; i < 256u; ++i) s_out.children[i] = -1;
        s_out.token_ids[0]     = anc;
        s_out.parent[0]        = -1;
        s_out.depth[0]         = 0u;
        s_out.ancestor_mask[0] = 1u;
        s_out.node_probs[0]    = 1.0f;
        s_out.R                = 1u;
        s_out.is_tree          = 0u;
        s_path_prob[0]         = 1.0f;
        s_cmd_prev             = anc;
        if (a.out_k != nullptr) static_cast<uint32_t*>(a.out_k)[0] = 0u;
    }

    for (;;) {
        df_lds_barrier();
        if (s_done != 0u) break;

        const uint32_t s_eval  = s_cmd_s;
        const int32_t  prev_id = s_cmd_prev;
        const bool     prev_ok = (prev_id >= 0) && (a.vocab_cb == 0u || static_cast<uint32_t>(prev_id) < a.vocab_cb);
        const float    pv      = (tid < a.rank && prev_ok)
                                   ? bf16_to_f32(pred_cb[static_cast<uint64_t>(prev_id) * a.rank + tid]) : 0.0f;
        const float    hv      = (tid < a.rank)
                                   ? hidden_proj[static_cast<uint64_t>(s_eval) * a.rank + tid] : 0.0f;
        s_ph[tid] = pv * hv;
        df_lds_barrier();

        const bool    j_ok   = (cand_j < top_k);
        const int32_t vid    = j_ok ? cand_ids[static_cast<uint64_t>(s_eval) * kDFlashTopK + cand_j] : -1;
        const bool    vid_ok = j_ok && (vid >= 0) && (a.vocab_cb == 0u || static_cast<uint32_t>(vid) < a.vocab_cb);
        float dt = 0.0f;
        if (vid_ok) {
            const uint16_t* srow = succ_cb + static_cast<uint64_t>(vid) * a.rank;
            for (uint32_t off = lane16 * 4u; off < a.rank; off += 64u) {
                dt += dot4_f32(ld_bf4(srow + off), *reinterpret_cast<const float4*>(s_ph + off));
            }
        }
        dt += __shfl_xor(dt, 1, 32);
        dt += __shfl_xor(dt, 2, 32);
        dt += __shfl_xor(dt, 4, 32);
        dt += __shfl_xor(dt, 8, 32);

        if (lane16 == 0u) {
            s_vids[cand_j] = vid_ok ? vid : -1;
            if (!vid_ok) {
                s_logits[cand_j] = -INFINITY;
            } else {
                const float raw = cand_base[static_cast<uint64_t>(s_eval) * kDFlashTopK + cand_j] + dt;
                s_logits[cand_j] = (a.softcap > 0.0f) ? softcap_f32(raw, a.softcap) : raw;
            }
        }
        df_lds_barrier();

        if (tid == 0u) {
            const uint32_t a_pos   = s_cfg_apos;
            const float    temp    = s_cfg_temp;
            const uint2    rng_key = make_uint2(s_cfg_seed_lo, s_cfg_seed_hi);
            const bool     ig_eos  = (s_cfg_ig_eos != 0u);
            const float    s_tau   = s_cfg_stau;
            const float    c_cut   = s_cfg_ccut;
            const uint32_t min_dk  = s_cfg_min_dk;
            int32_t*       out_ids    = static_cast<int32_t*>(a.out_ids);
            float*         out_probs  = static_cast<float*>(a.out_probs);
            uint32_t*      out_k      = static_cast<uint32_t*>(a.out_k);
            int32_t*       out_cids   = static_cast<int32_t*>(a.out_cand_ids);
            float*         out_cprobs = static_cast<float*>(a.out_cand_probs);
            const bool  sampled = (temp > 0.0f);
            const float inv_t   = sampled ? (1.0f / temp) : 1.0f;

            bool  active[16];
            float max_l = -INFINITY;
            for (uint32_t j = 0u; j < kDFlashTopK; ++j) {
                active[j] = (j < top_k) && (s_vids[j] >= 0) && is_finite_f32(s_logits[j]);
                if (active[j]) {
                    for (uint32_t k = 0u; k < j; ++k) {
                        if (active[k] && s_vids[k] == s_vids[j]) {
                            active[j] = false;
                            break;
                        }
                    }
                }
                if (active[j]) max_l = fmaxf(max_l, s_logits[j] * inv_t);
            }

            float sum_e = 0.0f;
            if (is_finite_f32(max_l)) {
                for (uint32_t j = 0u; j < kDFlashTopK; ++j) {
                    if (active[j]) sum_e += expf(s_logits[j] * inv_t - max_l);
                }
            }
            const float inv_sum = (sum_e > 0.0f && is_finite_f32(max_l)) ? (1.0f / sum_e) : 0.0f;

            uint32_t nv = 0u;
            float    g_score[16];
            const uint32_t node_u = s_cmd_node;
            const uint32_t tag    = (node_u == 0u) ? 7u : (7u ^ (node_u * 0x9E3779B9u));
            for (uint32_t j = 0u; j < kDFlashTopK; ++j) {
                if (active[j] && inv_sum > 0.0f) {
                    const float qv = expf(s_logits[j] * inv_t - max_l) * inv_sum;
                    s_q[j]     = qv;
                    s_s_idx[nv] = j;
                    s_g_idx[nv] = j;
                    g_score[j]  = sampled
                        ? ((qv > 0.0f ? logf(qv) : -1e9f) +
                           df_philox_gumbel(static_cast<uint32_t>(s_vids[j]), a_pos + s_eval, tag, rng_key))
                        : s_logits[j];
                    ++nv;
                } else {
                    s_q[j]     = 0.0f;
                    s_vids[j]  = -1;
                    g_score[j] = -INFINITY;
                }
            }

            for (uint32_t ii = 1u; ii < nv; ++ii) {
                const uint32_t key_s = s_s_idx[ii];
                uint32_t jj = ii;
                while (jj > 0u) {
                    const uint32_t prev_s = s_s_idx[jj - 1u];
                    if (df_cand_better(s_q[key_s], s_vids[key_s], s_q[prev_s], s_vids[prev_s])) {
                        s_s_idx[jj] = prev_s;
                        --jj;
                    } else {
                        break;
                    }
                }
                s_s_idx[jj] = key_s;

                const uint32_t key_g = s_g_idx[ii];
                jj = ii;
                while (jj > 0u) {
                    const uint32_t prev_g = s_g_idx[jj - 1u];
                    if (df_cand_better(g_score[key_g], s_vids[key_g], g_score[prev_g], s_vids[prev_g])) {
                        s_g_idx[jj] = prev_g;
                        --jj;
                    } else {
                        break;
                    }
                }
                s_g_idx[jj] = key_g;
            }

            if (s_phase == 0u) {
                const uint32_t u    = s_cur_u;
                const uint32_t s    = s_cur_s;
                bool           stop = (nv == 0u) || ((s_out.R + s_n_alts) >= R_cap);
                if (!stop) {
                    const float max_q    = s_q[s_s_idx[0]];
                    const float next_cum = s_running_cum * max_q;
                    const float eff_tau  = (s == 0u && min_dk == 0u) ? fminf(s_tau, 0.35f) : s_tau;
                    if (s >= min_dk &&
                        ((eff_tau > 0.0f && max_q < eff_tau) ||
                         (c_cut > 0.0f && next_cum < c_cut))) {
                        stop = true;
                    } else {
                        const uint32_t free_slots = R_cap - s_out.R - s_n_alts;
                        const uint32_t free_after = (free_slots > 0u) ? (free_slots - 1u) : 0u;
                        const float    p1         = max_q;
                        const float    p2         = (nv >= 2u) ? s_q[s_s_idx[1]] : 0.0f;
                        const float    p3         = (nv >= 3u) ? s_q[s_s_idx[2]] : 0.0f;
                        const float    p_parent   = s_path_prob[u];
                        uint32_t       m          = 1u;
                        if (a.tree_enabled != 0u && s <= a.max_branch_s && p1 < a.tau_branch_top1) {
                            if (nv >= 2u && free_after >= 1u && p2 >= a.tau_alt &&
                                (p_parent * p2) >= a.tau_branch_path && (s_n_alts + 1u) <= 15u) {
                                m = 2u;
                                if (nv >= 3u && free_after >= 2u && p3 >= a.tau_alt3 &&
                                    (p_parent * p3) >= a.tau_branch_path3 && (s_n_alts + 2u) <= 15u) {
                                    m = 3u;
                                }
                            }
                        }

                        df_write_node_cands(out_cids, out_cprobs, u, s_vids, s_q);

                        const uint32_t j1       = s_g_idx[0];
                        const uint32_t new_lane = s_out.R;
                        const int32_t  tok1     = s_vids[j1];
                        const float    q1       = s_q[j1];
                        s_out.token_ids[new_lane]     = tok1;
                        s_out.parent[new_lane]        = static_cast<int32_t>(u);
                        s_out.depth[new_lane]         = s + 1u;
                        s_out.ancestor_mask[new_lane] = s_out.ancestor_mask[u] | (1u << new_lane);
                        s_out.node_probs[new_lane]    = q1;
                        s_path_prob[new_lane]         = p_parent * q1;
                        s_out.children[u * 16u + 0u]  = static_cast<int32_t>(new_lane);
                        s_out.child_count[u]          = 1u;
                        s_out.R                       = new_lane + 1u;

                        if (out_ids != nullptr)   out_ids[s]   = tok1;
                        if (out_probs != nullptr) out_probs[s] = sampled ? q1 : 1.0f;
                        if (out_k != nullptr)     out_k[0]     = s + 1u;
                        s_running_cum = next_cum;

                        if (m > 1u) {
                            s_out.is_tree = 1u;
                            for (uint32_t b_i = 1u; b_i < m; ++b_i) {
                                const uint32_t jb = s_g_idx[b_i];
                                if (s_q[jb] <= 0.0f) continue;
                                const uint32_t idx = s_n_alts++;
                                s_alt_parent[idx] = static_cast<int32_t>(u);
                                s_alt_depth[idx]  = s + 1u;
                                s_alt_tok[idx]    = s_vids[jb];
                                s_alt_prob[idx]   = s_q[jb];
                                s_alt_path[idx]   = p_parent * s_q[jb];
                            }
                        }

                        const bool eos_tok = (!ig_eos && tok1 == a.eos_token_id);
                        const bool can_cont = !eos_tok && (s + 1u) < K_draft && (s_out.R + s_n_alts) < R_cap;
                        if (can_cont) {
                            s_cur_s    = s + 1u;
                            s_cur_u    = new_lane;
                            s_cmd_s    = s_cur_s;
                            s_cmd_prev = tok1;
                            s_cmd_node = s_cur_u;
                        } else {
                            stop = true;
                        }
                    }
                }

                if (stop) {
                    for (uint32_t ai = 0u; ai < s_n_alts; ++ai) {
                        if (s_out.R >= R_cap) break;
                        const uint32_t v  = s_out.R++;
                        const uint32_t pu = static_cast<uint32_t>(s_alt_parent[ai]);
                        s_out.token_ids[v]     = s_alt_tok[ai];
                        s_out.parent[v]        = s_alt_parent[ai];
                        s_out.depth[v]         = s_alt_depth[ai];
                        s_out.ancestor_mask[v] = s_out.ancestor_mask[pu] | (1u << v);
                        s_out.node_probs[v]    = s_alt_prob[ai];
                        s_path_prob[v]         = s_alt_path[ai];
                        const uint32_t cc      = s_out.child_count[pu];
                        s_out.children[pu * 16u + cc] = static_cast<int32_t>(v);
                        s_out.child_count[pu]  = cc + 1u;

                        if (a.max_branch_depth > 0u && s_alt_depth[ai] < K_draft &&
                            (ig_eos || s_alt_tok[ai] != a.eos_token_id) && s_n_tips < 16u) {
                            const uint32_t ti = s_n_tips++;
                            s_branch_tips[ti] = v;
                            s_tip_active[ti]  = 1u;
                            s_ext_len[v]      = 0u;
                        }
                    }

                    int32_t best_ti = -1;
                    float   best_p  = -1.0f;
                    if (s_out.R < R_cap) {
                        for (uint32_t ti = 0u; ti < s_n_tips; ++ti) {
                            if (s_tip_active[ti] != 0u) {
                                const uint32_t v = s_branch_tips[ti];
                                if (s_path_prob[v] > best_p) {
                                    best_p  = s_path_prob[v];
                                    best_ti = static_cast<int32_t>(ti);
                                }
                            }
                        }
                    }
                    if (best_ti >= 0) {
                        const uint32_t v = s_branch_tips[static_cast<uint32_t>(best_ti)];
                        s_phase    = 1u;
                        s_cur_u    = v;
                        s_cmd_s    = s_out.depth[v];
                        s_cmd_prev = s_out.token_ids[v];
                        s_cmd_node = v;
                    } else {
                        s_done = 1u;
                    }
                }
            } else {
                const uint32_t u = s_cur_u;
                uint32_t tip_slot = 0u;
                for (uint32_t ti = 0u; ti < s_n_tips; ++ti) {
                    if (s_tip_active[ti] != 0u && s_branch_tips[ti] == u) {
                        tip_slot = ti;
                        break;
                    }
                }

                bool extended = false;
                if (nv > 0u && s_out.R < R_cap) {
                    const float max_q      = s_q[s_s_idx[0]];
                    const float exp_path_p = s_path_prob[u] * max_q;
                    if ((a.tau_ext_step <= 0.0f || max_q >= a.tau_ext_step) &&
                        (a.tau_ext_path <= 0.0f || exp_path_p >= a.tau_ext_path)) {
                        df_write_node_cands(out_cids, out_cprobs, u, s_vids, s_q);

                        const uint32_t j1   = s_g_idx[0];
                        const uint32_t v    = s_out.R++;
                        const int32_t  tok1 = s_vids[j1];
                        const float    q1   = s_q[j1];
                        s_out.token_ids[v]           = tok1;
                        s_out.parent[v]              = static_cast<int32_t>(u);
                        s_out.depth[v]               = s_out.depth[u] + 1u;
                        s_out.ancestor_mask[v]       = s_out.ancestor_mask[u] | (1u << v);
                        s_out.node_probs[v]          = q1;
                        s_path_prob[v]               = s_path_prob[u] * q1;
                        s_out.children[u * 16u + 0u] = static_cast<int32_t>(v);
                        s_out.child_count[u]         = 1u;
                        s_ext_len[v]                 = s_ext_len[u] + 1u;

                        if (s_out.depth[v] < K_draft && s_ext_len[v] < a.max_branch_depth &&
                            (ig_eos || tok1 != a.eos_token_id)) {
                            s_branch_tips[tip_slot] = v;
                        } else {
                            s_tip_active[tip_slot] = 0u;
                        }
                        extended = true;
                    }
                }
                if (!extended) s_tip_active[tip_slot] = 0u;

                int32_t best_ti = -1;
                float   best_p  = -1.0f;
                if (s_out.R < R_cap) {
                    for (uint32_t ti = 0u; ti < s_n_tips; ++ti) {
                        if (s_tip_active[ti] != 0u) {
                            const uint32_t v = s_branch_tips[ti];
                            if (s_path_prob[v] > best_p) {
                                best_p  = s_path_prob[v];
                                best_ti = static_cast<int32_t>(ti);
                            }
                        }
                    }
                }
                if (best_ti >= 0) {
                    const uint32_t v = s_branch_tips[static_cast<uint32_t>(best_ti)];
                    s_cur_u    = v;
                    s_cmd_s    = s_out.depth[v];
                    s_cmd_prev = s_out.token_ids[v];
                    s_cmd_node = v;
                } else {
                    s_done = 1u;
                }
            }
        }
    }

    df_lds_barrier();
    auto* out_tree = static_cast<DFlashTreeOutputDev*>(a.out_tree);
    if (out_tree != nullptr) {
        if (tid < 16u) {
            out_tree->token_ids[tid]     = s_out.token_ids[tid];
            out_tree->parent[tid]        = s_out.parent[tid];
            out_tree->depth[tid]         = s_out.depth[tid];
            out_tree->ancestor_mask[tid] = s_out.ancestor_mask[tid];
            out_tree->node_probs[tid]    = s_out.node_probs[tid];
            out_tree->child_count[tid]   = s_out.child_count[tid];
        }
        out_tree->children[tid] = s_out.children[tid];
        if (tid == 0u) {
            out_tree->R       = s_out.R;
            out_tree->is_tree = s_out.is_tree;
        }
    }
}

// ============================================================================
// 10. Hazard-Free Compaction of All 4 DFlash2 Tap Buffers (`win_lanes[i] >= i`)
//     Grid: (4, 1, 1), Block: (256, 1, 1)
// ============================================================================
struct CompactTapsArgs {
    uint32_t win_lanes[16];
    uint32_t win_len;
    uint32_t H;
};

__global__ void k_dflash_compact_taps(uint16_t*       tap0,
                                      uint16_t*       tap1,
                                      uint16_t*       tap2,
                                      uint16_t*       tap3,
                                      CompactTapsArgs p) {
    const uint32_t t_id = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    if (t_id >= 4u) return;
    uint16_t* buf = (t_id == 0u) ? tap0 : ((t_id == 1u) ? tap1 : ((t_id == 2u) ? tap2 : tap3));
    if (buf == nullptr) return;

    const uint32_t n_vec4 = p.H >> 2u;
    const uint32_t L      = min(p.win_len, 16u);
    for (uint32_t i = 0u; i < L; ++i) {
        const uint32_t src_r = p.win_lanes[i];
        if (src_r == i) continue;
        const uint2* src = reinterpret_cast<const uint2*>(buf + static_cast<uint64_t>(src_r) * p.H);
        uint2*       dst = reinterpret_cast<uint2*>(buf + static_cast<uint64_t>(i) * p.H);
        for (uint32_t v = tid; v < n_vec4; v += 256u) {
            dst[v] = src[v];
        }
        __syncthreads();
    }
}

} // namespace

// ============================================================================
// Pure-C++ Launch Wrappers
// ============================================================================
void hip_launch_dflash_lookup_embed(void* hip_stream,
                                    const void* token_ids,
                                    const void* embed_table,
                                    void* out_embeds,
                                    uint32_t num_tokens,
                                    uint32_t hidden_size,
                                    uint32_t vocab_size) {
    if (num_tokens == 0u || hidden_size == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);
    hipLaunchKernelGGL(
        k_dflash_lookup_embed,
        dim3(ceil_div_u32(hidden_size >> 3u, 64u), num_tokens, 1u), dim3(64u, 1u, 1u), 0, st,
        static_cast<const int32_t*>(token_ids),
        static_cast<const uint16_t*>(embed_table),
        static_cast<uint16_t*>(out_embeds),
        num_tokens, hidden_size, vocab_size);
}

void hip_launch_dflash_concat_taps(void* hip_stream,
                                   const void* tap0,
                                   const void* tap1,
                                   const void* tap2,
                                   const void* tap3,
                                   void* out_cat,
                                   uint32_t num_rows,
                                   uint32_t hidden_size) {
    if (num_rows == 0u || hidden_size == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);
    hipLaunchKernelGGL(
        k_dflash_concat_taps,
        dim3(ceil_div_u32(hidden_size >> 3u, 64u), num_rows, 1u), dim3(64u, 1u, 1u), 0, st,
        static_cast<const uint16_t*>(tap0),
        static_cast<const uint16_t*>(tap1),
        static_cast<const uint16_t*>(tap2),
        static_cast<const uint16_t*>(tap3),
        static_cast<uint16_t*>(out_cat),
        num_rows, hidden_size);
}

void hip_launch_dflash_concat_taps_batch(void* hip_stream,
                                         const void* tap0,
                                         const void* tap1,
                                         const void* tap2,
                                         const void* tap3,
                                         void* out_cat,
                                         const DFlashBatchLayerSlots& slots,
                                         uint32_t max_rows_per_slot,
                                         uint32_t hidden_size) {
    if (slots.batch_size == 0u || max_rows_per_slot == 0u || hidden_size == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);
    hipLaunchKernelGGL(
        k_dflash_concat_taps_batch,
        dim3(ceil_div_u32(hidden_size >> 3u, 64u), max_rows_per_slot, slots.batch_size),
        dim3(64u, 1u, 1u), 0, st,
        static_cast<const uint16_t*>(tap0),
        static_cast<const uint16_t*>(tap1),
        static_cast<const uint16_t*>(tap2),
        static_cast<const uint16_t*>(tap3),
        static_cast<uint16_t*>(out_cat),
        slots, hidden_size);
}

void hip_launch_dflash_build_block_and_norm(void* hip_stream,
                                            const void* anchor_embeds,
                                            const void* mask_embed,
                                            const void* ln1_w,
                                            void* out_x0,
                                            void* out_norm,
                                            uint32_t total_rows,
                                            uint32_t seq_len,
                                            uint32_t hidden_size,
                                            float eps) {
    if (total_rows == 0u || hidden_size == 0u) return;
    hipStream_t st     = static_cast<hipStream_t>(hip_stream);
    const uint32_t blk = (hidden_size == kHiddenSize) ? 288u : 256u;
    hipLaunchKernelGGL(
        k_dflash_build_block_and_norm,
        dim3(total_rows, 1u, 1u), dim3(blk, 1u, 1u), 0, st,
        static_cast<const uint16_t*>(anchor_embeds),
        static_cast<const uint16_t*>(mask_embed),
        static_cast<const uint16_t*>(ln1_w),
        static_cast<uint16_t*>(out_x0),
        static_cast<uint16_t*>(out_norm),
        total_rows, seq_len, hidden_size, eps);
}

void hip_launch_dflash_rmsnorm(void* hip_stream,
                               const void* src_bf16,
                               const void* norm_w,
                               void* dst_bf16,
                               uint32_t num_rows,
                               uint32_t dim,
                               uint32_t src_row_offset,
                               uint32_t seq_stride,
                               uint32_t pack_k,
                               float eps) {
    if (num_rows == 0u || dim == 0u) return;
    hipStream_t st     = static_cast<hipStream_t>(hip_stream);
    const uint32_t blk = (dim == kHiddenSize) ? 288u : 256u;
    hipLaunchKernelGGL(
        k_dflash_rmsnorm,
        dim3(num_rows, 1u, 1u), dim3(blk, 1u, 1u), 0, st,
        static_cast<const uint16_t*>(src_bf16),
        static_cast<const uint16_t*>(norm_w),
        static_cast<uint16_t*>(dst_bf16),
        num_rows, dim, src_row_offset, seq_stride, pack_k, eps);
}

void hip_launch_dflash_linear_nvfp4(void* hip_stream,
                                    const void* x_bf16,
                                    const void* w_u8,
                                    const void* sc_fp8,
                                    void* out_raw,
                                    uint32_t M,
                                    uint32_t N,
                                    uint32_t K,
                                    uint32_t row_offset_w,
                                    uint32_t seg0_n,
                                    uint32_t seg1_n,
                                    float sc2_0,
                                    float sc2_1,
                                    float sc2_2,
                                    bool out_f32) {
    if (M == 0u || N == 0u || K == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);

    const bool can_wmma =
        (M >= 4u) && (N >= 256u) && ((K & 127u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(x_bf16) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(w_u8) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(sc_fp8) & 1ULL) == 0ULL);
    if (can_wmma) {
        if (M <= 16u) {
            const uint32_t gx = df_pad_gx_avoid_2048_stall(ceil_div_u32(N, 32u), 1u, 4u);
            hipLaunchKernelGGL(
                k_dflash_linear_nvfp4_wmma_bm16,
                dim3(gx, 1u, 1u), dim3(128u, 1u, 1u), 0, st,
                static_cast<const uint16_t*>(x_bf16),
                static_cast<const uint8_t*>(w_u8),
                static_cast<const uint8_t*>(sc_fp8),
                out_raw, M, N, K, row_offset_w, seg0_n, seg1_n, sc2_0, sc2_1, sc2_2, out_f32);
            return;
        } else if (M <= 32u) {
            const uint32_t gx = df_pad_gx_avoid_2048_stall(ceil_div_u32(N, 64u), 1u, 8u);
            hipLaunchKernelGGL(
                (k_dflash_linear_nvfp4_wmma_big<32u>),
                dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0, st,
                static_cast<const uint16_t*>(x_bf16),
                static_cast<const uint8_t*>(w_u8),
                static_cast<const uint8_t*>(sc_fp8),
                out_raw, M, N, K, row_offset_w, seg0_n, seg1_n, sc2_0, sc2_1, sc2_2, out_f32);
            return;
        } else {
            const uint32_t gy = ceil_div_u32(M, 64u);
            const uint32_t gx = df_pad_gx_avoid_2048_stall(ceil_div_u32(N, 64u), gy, 8u);
            hipLaunchKernelGGL(
                (k_dflash_linear_nvfp4_wmma_big<64u>),
                dim3(gx, gy, 1u), dim3(256u, 1u, 1u), 0, st,
                static_cast<const uint16_t*>(x_bf16),
                static_cast<const uint8_t*>(w_u8),
                static_cast<const uint8_t*>(sc_fp8),
                out_raw, M, N, K, row_offset_w, seg0_n, seg1_n, sc2_0, sc2_1, sc2_2, out_f32);
            return;
        }
    }

    auto dispatch = [&](auto mb_tag, auto full_tag, auto waves_tag) {
        constexpr uint32_t MB    = decltype(mb_tag)::value;
        constexpr bool     FULL  = decltype(full_tag)::value;
        constexpr uint32_t WAVES = decltype(waves_tag)::value;
        const uint32_t gy = ceil_div_u32(M, MB);
        const uint32_t gx = df_pad_gx_avoid_2048_stall(ceil_div_u32(N, WAVES * 4u), gy, WAVES);
        hipLaunchKernelGGL(
            (k_dflash_linear_nvfp4<MB, FULL, WAVES>),
            dim3(gx, gy, 1u), dim3(WAVES * 32u, 1u, 1u), 0, st,
            static_cast<const uint16_t*>(x_bf16),
            static_cast<const uint8_t*>(w_u8),
            static_cast<const uint8_t*>(sc_fp8),
            out_raw, M, N, K, row_offset_w, seg0_n, seg1_n, sc2_0, sc2_1, sc2_2, out_f32);
    };
    const bool small_n = (N <= 512u);
    if (M == 1u) {
        if (small_n) dispatch(std::integral_constant<uint32_t, 1u>{}, std::true_type{}, std::integral_constant<uint32_t, 1u>{});
        else         dispatch(std::integral_constant<uint32_t, 1u>{}, std::true_type{}, std::integral_constant<uint32_t, 2u>{});
    } else if ((M & 7u) == 0u) {
        if (small_n) dispatch(std::integral_constant<uint32_t, 8u>{}, std::true_type{}, std::integral_constant<uint32_t, 1u>{});
        else         dispatch(std::integral_constant<uint32_t, 8u>{}, std::true_type{}, std::integral_constant<uint32_t, 2u>{});
    } else if (M == 7u) {
        if (small_n) dispatch(std::integral_constant<uint32_t, 7u>{}, std::true_type{}, std::integral_constant<uint32_t, 1u>{});
        else         dispatch(std::integral_constant<uint32_t, 7u>{}, std::true_type{}, std::integral_constant<uint32_t, 2u>{});
    } else {
        if (small_n) dispatch(std::integral_constant<uint32_t, 8u>{}, std::false_type{}, std::integral_constant<uint32_t, 1u>{});
        else         dispatch(std::integral_constant<uint32_t, 8u>{}, std::false_type{}, std::integral_constant<uint32_t, 2u>{});
    }
}

void hip_launch_dflash_linear_bf16(void* hip_stream,
                                   const void* x_bf16,
                                   const void* w_bf16,
                                   void* out_raw,
                                   uint32_t M,
                                   uint32_t N,
                                   uint32_t K,
                                   uint32_t row_offset_w,
                                   bool out_f32) {
    if (M == 0u || N == 0u || K == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);

    const bool can_wmma =
        (M >= 4u) && (N >= 256u) && ((K & 127u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(x_bf16) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(w_bf16) & 15ULL) == 0ULL);
    if (can_wmma) {
        if (M <= 16u) {
            const uint32_t gx = df_pad_gx_avoid_2048_stall(ceil_div_u32(N, 64u), 1u, 8u);
            hipLaunchKernelGGL(
                (k_dflash_linear_bf16_wmma<16u>),
                dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0, st,
                static_cast<const uint16_t*>(x_bf16), static_cast<const uint16_t*>(w_bf16),
                out_raw, M, N, K, row_offset_w, out_f32);
            return;
        } else if (M <= 32u) {
            const uint32_t gx = df_pad_gx_avoid_2048_stall(ceil_div_u32(N, 64u), 1u, 8u);
            hipLaunchKernelGGL(
                (k_dflash_linear_bf16_wmma<32u>),
                dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0, st,
                static_cast<const uint16_t*>(x_bf16), static_cast<const uint16_t*>(w_bf16),
                out_raw, M, N, K, row_offset_w, out_f32);
            return;
        } else {
            const uint32_t gy = ceil_div_u32(M, 64u);
            const uint32_t gx = df_pad_gx_avoid_2048_stall(ceil_div_u32(N, 64u), gy, 8u);
            hipLaunchKernelGGL(
                (k_dflash_linear_bf16_wmma<64u>),
                dim3(gx, gy, 1u), dim3(256u, 1u, 1u), 0, st,
                static_cast<const uint16_t*>(x_bf16), static_cast<const uint16_t*>(w_bf16),
                out_raw, M, N, K, row_offset_w, out_f32);
            return;
        }
    }

    auto dispatch = [&](auto mb_tag, auto full_tag) {
        constexpr uint32_t MB   = decltype(mb_tag)::value;
        constexpr bool     FULL = decltype(full_tag)::value;
        const uint32_t gy = ceil_div_u32(M, MB);
        const uint32_t gx = df_pad_gx_avoid_2048_stall(ceil_div_u32(N, 4u), gy, 4u);
        hipLaunchKernelGGL(
            (k_dflash_linear_bf16<MB, FULL>),
            dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, st,
            static_cast<const uint16_t*>(x_bf16),
            static_cast<const uint16_t*>(w_bf16),
            out_raw, M, N, K, row_offset_w, out_f32);
    };
    if (M == 1u) {
        dispatch(std::integral_constant<uint32_t, 1u>{}, std::true_type{});
    } else if ((M & 7u) == 0u) {
        dispatch(std::integral_constant<uint32_t, 8u>{}, std::true_type{});
    } else if (M == 7u) {
        dispatch(std::integral_constant<uint32_t, 7u>{}, std::true_type{});
    } else {
        dispatch(std::integral_constant<uint32_t, 8u>{}, std::false_type{});
    }
}

void hip_launch_dflash_swiglu_nvfp4(void* hip_stream,
                                    const void* x_bf16,
                                    const void* w_gu_u8,
                                    const void* sc_gu_fp8,
                                    void* out_mid_bf16,
                                    uint32_t M,
                                    uint32_t I,
                                    uint32_t H,
                                    float sc2_gate,
                                    float sc2_up) {
    if (M == 0u || I == 0u || H == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);

    const bool can_wmma =
        (M >= 4u) && ((H & 127u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(x_bf16) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(w_gu_u8) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(sc_gu_fp8) & 1ULL) == 0ULL);
    if (can_wmma) {
        if (M <= 16u) {
            const uint32_t gx = df_pad_gx_avoid_2048_stall(ceil_div_u32(I, 32u), 1u, 4u);
            hipLaunchKernelGGL(
                k_dflash_swiglu_nvfp4_wmma_bm16,
                dim3(gx, 1u, 1u), dim3(128u, 1u, 1u), 0, st,
                static_cast<const uint16_t*>(x_bf16),
                static_cast<const uint8_t*>(w_gu_u8),
                static_cast<const uint8_t*>(sc_gu_fp8),
                static_cast<uint16_t*>(out_mid_bf16),
                M, I, H, sc2_gate, sc2_up);
            return;
        } else if (M <= 32u) {
            const uint32_t gx = df_pad_gx_avoid_2048_stall(ceil_div_u32(I, 64u), 1u, 8u);
            hipLaunchKernelGGL(
                (k_dflash_swiglu_nvfp4_wmma_big<32u>),
                dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0, st,
                static_cast<const uint16_t*>(x_bf16),
                static_cast<const uint8_t*>(w_gu_u8),
                static_cast<const uint8_t*>(sc_gu_fp8),
                static_cast<uint16_t*>(out_mid_bf16),
                M, I, H, sc2_gate, sc2_up);
            return;
        } else {
            const uint32_t gy = ceil_div_u32(M, 64u);
            const uint32_t gx = df_pad_gx_avoid_2048_stall(ceil_div_u32(I, 64u), gy, 8u);
            hipLaunchKernelGGL(
                (k_dflash_swiglu_nvfp4_wmma_big<64u>),
                dim3(gx, gy, 1u), dim3(256u, 1u, 1u), 0, st,
                static_cast<const uint16_t*>(x_bf16),
                static_cast<const uint8_t*>(w_gu_u8),
                static_cast<const uint8_t*>(sc_gu_fp8),
                static_cast<uint16_t*>(out_mid_bf16),
                M, I, H, sc2_gate, sc2_up);
            return;
        }
    }

    auto dispatch = [&](auto mb_tag, auto full_tag) {
        constexpr uint32_t MB   = decltype(mb_tag)::value;
        constexpr bool     FULL = decltype(full_tag)::value;
        const uint32_t gy = ceil_div_u32(M, MB);
        const uint32_t gx = df_pad_gx_avoid_2048_stall(ceil_div_u32(I, 8u), gy, 2u);
        hipLaunchKernelGGL(
            (k_dflash_swiglu_nvfp4<MB, FULL>),
            dim3(gx, gy, 1u), dim3(64u, 1u, 1u), 0, st,
            static_cast<const uint16_t*>(x_bf16),
            static_cast<const uint8_t*>(w_gu_u8),
            static_cast<const uint8_t*>(sc_gu_fp8),
            static_cast<uint16_t*>(out_mid_bf16),
            M, I, H, sc2_gate, sc2_up);
    };
    if ((M & 7u) == 0u) {
        dispatch(std::integral_constant<uint32_t, 8u>{}, std::true_type{});
    } else if (M == 1u) {
        dispatch(std::integral_constant<uint32_t, 1u>{}, std::true_type{});
    } else {
        dispatch(std::integral_constant<uint32_t, 8u>{}, std::false_type{});
    }
}

void hip_launch_dflash_swiglu_bf16(void* hip_stream,
                                   const void* x_bf16,
                                   const void* w_gu_bf16,
                                   void* out_mid_bf16,
                                   uint32_t M,
                                   uint32_t I,
                                   uint32_t H) {
    if (M == 0u || I == 0u || H == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);

    const bool can_wmma =
        (M >= 17u) && ((H & 127u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(x_bf16) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(w_gu_bf16) & 15ULL) == 0ULL);
    if (can_wmma) {
        if (M <= 32u) {
            const uint32_t gx = df_pad_gx_avoid_2048_stall(ceil_div_u32(I, 64u), 1u, 8u);
            hipLaunchKernelGGL(
                (k_dflash_swiglu_bf16_wmma<32u>),
                dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0, st,
                static_cast<const uint16_t*>(x_bf16), static_cast<const uint16_t*>(w_gu_bf16),
                static_cast<uint16_t*>(out_mid_bf16), M, I, H);
            return;
        } else {
            const uint32_t gy = ceil_div_u32(M, 64u);
            const uint32_t gx = df_pad_gx_avoid_2048_stall(ceil_div_u32(I, 64u), gy, 8u);
            hipLaunchKernelGGL(
                (k_dflash_swiglu_bf16_wmma<64u>),
                dim3(gx, gy, 1u), dim3(256u, 1u, 1u), 0, st,
                static_cast<const uint16_t*>(x_bf16), static_cast<const uint16_t*>(w_gu_bf16),
                static_cast<uint16_t*>(out_mid_bf16), M, I, H);
            return;
        }
    }

    auto dispatch = [&](auto mb_tag, auto full_tag) {
        constexpr uint32_t MB   = decltype(mb_tag)::value;
        constexpr bool     FULL = decltype(full_tag)::value;
        const uint32_t gy = ceil_div_u32(M, MB);
        const uint32_t gx = df_pad_gx_avoid_2048_stall(ceil_div_u32(I, 4u), gy, 4u);
        hipLaunchKernelGGL(
            (k_dflash_swiglu_bf16<MB, FULL>),
            dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, st,
            static_cast<const uint16_t*>(x_bf16),
            static_cast<const uint16_t*>(w_gu_bf16),
            static_cast<uint16_t*>(out_mid_bf16),
            M, I, H);
    };
    if ((M & 7u) == 0u) {
        dispatch(std::integral_constant<uint32_t, 8u>{}, std::true_type{});
    } else if (M == 1u) {
        dispatch(std::integral_constant<uint32_t, 1u>{}, std::true_type{});
    } else {
        dispatch(std::integral_constant<uint32_t, 8u>{}, std::false_type{});
    }
}

void hip_launch_dflash_dyn_conv(void* hip_stream,
                                const void* x_bf16,
                                const void* dyn_kp_bf16,
                                const void* base_k_bf16,
                                void* out_bf16,
                                uint32_t T,
                                uint32_t H,
                                uint32_t G,
                                uint32_t K_conv,
                                uint32_t branch_idx,
                                uint32_t seq_len) {
    if (T == 0u || H == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);
    if ((H & 7u) == 0u &&
        ((reinterpret_cast<uintptr_t>(x_bf16) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(base_k_bf16) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(out_bf16) & 15ULL) == 0ULL)) {
        hipLaunchKernelGGL(
            k_dflash_dyn_conv_vec8,
            dim3(ceil_div_u32(H >> 3u, 64u), T, 1u), dim3(64u, 1u, 1u), 0, st,
            static_cast<const uint16_t*>(x_bf16),
            static_cast<const uint16_t*>(dyn_kp_bf16),
            static_cast<const uint16_t*>(base_k_bf16),
            static_cast<uint16_t*>(out_bf16),
            T, H, G, K_conv, branch_idx, seq_len);
        return;
    }
    hipLaunchKernelGGL(
        k_dflash_dyn_conv,
        dim3(ceil_div_u32(H, 64u), T, 1u), dim3(64u, 1u, 1u), 0, st,
        static_cast<const uint16_t*>(x_bf16),
        static_cast<const uint16_t*>(dyn_kp_bf16),
        static_cast<const uint16_t*>(base_k_bf16),
        static_cast<uint16_t*>(out_bf16),
        T, H, G, K_conv, branch_idx, seq_len);
}

void hip_launch_dflash_dyn_conv_res_norm(void* hip_stream,
                                         const void* x_bf16,
                                         const void* dyn_kp_bf16,
                                         const void* base_k_bf16,
                                         const void* residual_bf16,
                                         const void* norm_w_bf16,
                                         void* out_res_bf16,
                                         void* out_norm_bf16,
                                         uint32_t T,
                                         uint32_t H,
                                         uint32_t G,
                                         uint32_t K_conv,
                                         uint32_t branch_idx,
                                         uint32_t seq_len,
                                         uint32_t pack_k,
                                         float eps) {
    if (T == 0u || H == 0u) return;
    hipStream_t st     = static_cast<hipStream_t>(hip_stream);
    const uint32_t blk = (H == kHiddenSize) ? 288u : 256u;
    hipLaunchKernelGGL(
        k_dflash_dyn_conv_res_norm,
        dim3(T, 1u, 1u), dim3(blk, 1u, 1u), 0, st,
        static_cast<const uint16_t*>(x_bf16),
        static_cast<const uint16_t*>(dyn_kp_bf16),
        static_cast<const uint16_t*>(base_k_bf16),
        static_cast<const uint16_t*>(residual_bf16),
        static_cast<const uint16_t*>(norm_w_bf16),
        static_cast<uint16_t*>(out_res_bf16),
        static_cast<uint16_t*>(out_norm_bf16),
        T, H, G, K_conv, branch_idx, seq_len, pack_k, eps);
}

void hip_launch_dflash_qk_rope_write_ring(void* hip_stream,
                                          const void* qkv_in_bf16,
                                          const void* q_norm_w,
                                          const void* k_norm_w,
                                          void* q_out_bf16,
                                          void* kv_k_ring,
                                          void* kv_v_ring,
                                          uint32_t M,
                                          uint32_t pos0,
                                          uint32_t num_q_heads,
                                          uint32_t num_kv_heads,
                                          uint32_t head_dim,
                                          uint32_t ring_cap,
                                          bool has_q,
                                          float eps,
                                          float rope_theta,
                                          const void* d_step_params) {
    if (M == 0u || head_dim == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);
    const uint32_t total_h = (has_q ? num_q_heads : 0u) + 2u * num_kv_heads;
    hipLaunchKernelGGL(
        k_dflash_qk_rope_write_ring,
        dim3(total_h, M, 1u), dim3(head_dim, 1u, 1u), 0, st,
        static_cast<const uint16_t*>(qkv_in_bf16),
        static_cast<const uint16_t*>(q_norm_w),
        static_cast<const uint16_t*>(k_norm_w),
        static_cast<uint16_t*>(q_out_bf16),
        static_cast<uint16_t*>(kv_k_ring),
        static_cast<uint16_t*>(kv_v_ring),
        M, pos0, num_q_heads, num_kv_heads, head_dim, ring_cap, has_q, eps, rope_theta,
        static_cast<const DFlashStepParamsDev*>(d_step_params));
}

void hip_launch_dflash_block_attn(void* hip_stream,
                                  const void* q_rot_bf16,
                                  const void* kv_k_ring,
                                  const void* kv_v_ring,
                                  void* scratch_ml,
                                  void* scratch_acc,
                                  void* out_attn_bf16,
                                  uint32_t T,
                                  uint32_t pos0,
                                  uint32_t valid_pos_lo,
                                  uint32_t num_q_heads,
                                  uint32_t num_kv_heads,
                                  uint32_t head_dim,
                                  uint32_t ring_cap,
                                  uint32_t window,
                                  uint32_t num_splits,
                                  const void* d_step_params,
                                  bool is_causal) {
    if (T == 0u || num_splits == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);

    const uint32_t r_tiles = ceil_div_u32(T, 8u);
    const uint32_t gqa        = (num_kv_heads > 0u) ? (num_q_heads / num_kv_heads) : 0u;
    const uint32_t gqa_chunks = (gqa + 3u) >> 2u; // 1 for gqa <= 4 (unchanged grid)
    uint32_t eff_splits = num_splits;
    if (d_step_params == nullptr) {
        const uint32_t win_lo = (pos0 > (window - 1u)) ? (pos0 - (window - 1u)) : 0u;
        const uint32_t ctx_lo = (win_lo > valid_pos_lo) ? win_lo : valid_pos_lo;
        const uint32_t tot_k  = ((pos0 + T) > ctx_lo) ? ((pos0 + T) - ctx_lo) : 0u;
        eff_splits = dflash_choose_attn_splits(tot_k, T, num_kv_heads * gqa_chunks);
    }

    const float attn_scale_log2 = (1.0f / sqrtf(static_cast<float>(head_dim))) * kLog2E;
    if (!is_causal && head_dim == 128u && gqa > 0u && gqa <= 4u && (gqa * T) == 32u && eff_splits > 1u) {
        hipLaunchKernelGGL(
            k_dflash_block_attn_wmma_s1,
            dim3(num_kv_heads, eff_splits, 1u), dim3(64u, 1u, 1u), 0, st,
            static_cast<const uint16_t*>(q_rot_bf16),
            static_cast<const uint16_t*>(kv_k_ring),
            static_cast<const uint16_t*>(kv_v_ring),
            static_cast<float2*>(scratch_ml),
            static_cast<float*>(scratch_acc),
            static_cast<uint16_t*>(out_attn_bf16),
            T, pos0, valid_pos_lo, num_q_heads, num_kv_heads, ring_cap, window,
            eff_splits, attn_scale_log2,
            static_cast<const DFlashStepParamsDev*>(d_step_params));
    } else {
        hipLaunchKernelGGL(
            k_dflash_block_attn_s1,
            dim3(num_kv_heads * gqa_chunks, eff_splits, r_tiles), dim3(256u, 1u, 1u), 0, st,
            static_cast<const uint16_t*>(q_rot_bf16),
            static_cast<const uint16_t*>(kv_k_ring),
            static_cast<const uint16_t*>(kv_v_ring),
            static_cast<float2*>(scratch_ml),
            static_cast<float*>(scratch_acc),
            static_cast<uint16_t*>(out_attn_bf16),
            T, pos0, valid_pos_lo, num_q_heads, num_kv_heads, head_dim, ring_cap, window,
            eff_splits, attn_scale_log2,
            static_cast<const DFlashStepParamsDev*>(d_step_params),
            is_causal);
    }

    if (eff_splits == 1u) {
        return; // Single-split fast path fused normalization + BF16 write directly into k_dflash_block_attn_s1!
    }

    hipLaunchKernelGGL(
        k_dflash_block_attn_comb,
        dim3(num_q_heads, T, 1u), dim3(head_dim, 1u, 1u), 0, st,
        static_cast<const float2*>(scratch_ml),
        static_cast<const float*>(scratch_acc),
        static_cast<uint16_t*>(out_attn_bf16),
        T, num_q_heads, head_dim, eff_splits);
}

void hip_launch_dflash_qk_rope_write_ring_batch(void* hip_stream,
                                                const void* qkv_in_bf16,
                                                const void* q_norm_w,
                                                const void* k_norm_w,
                                                void* q_out_bf16,
                                                const DFlashBatchLayerSlots& slots,
                                                uint32_t max_rows_per_slot,
                                                uint32_t num_q_heads,
                                                uint32_t num_kv_heads,
                                                uint32_t head_dim,
                                                bool has_q,
                                                float eps,
                                                float rope_theta) {
    if (slots.batch_size == 0u || max_rows_per_slot == 0u || head_dim == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);
    const uint32_t total_h = (has_q ? num_q_heads : 0u) + 2u * num_kv_heads;
    hipLaunchKernelGGL(
        k_dflash_qk_rope_write_ring_batch,
        dim3(total_h, max_rows_per_slot, slots.batch_size), dim3(head_dim, 1u, 1u), 0, st,
        static_cast<const uint16_t*>(qkv_in_bf16),
        static_cast<const uint16_t*>(q_norm_w),
        static_cast<const uint16_t*>(k_norm_w),
        static_cast<uint16_t*>(q_out_bf16),
        slots, num_q_heads, num_kv_heads, head_dim, has_q, eps, rope_theta);
}

void hip_launch_dflash_block_attn_batch(void* hip_stream,
                                        const void* q_rot_bf16,
                                        const DFlashBatchLayerSlots& slots,
                                        void* scratch_ml,
                                        void* scratch_acc,
                                        void* out_attn_bf16,
                                        uint32_t seq_len,
                                        uint32_t num_q_heads,
                                        uint32_t num_kv_heads,
                                        uint32_t head_dim,
                                        uint32_t window,
                                        uint32_t num_splits,
                                        bool is_causal) {
    if (slots.batch_size == 0u || seq_len == 0u || num_splits == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);
    const uint32_t r_tiles    = ceil_div_u32(seq_len, 8u);
    const uint32_t gqa_b      = (num_kv_heads > 0u) ? (num_q_heads / num_kv_heads) : 0u;
    const uint32_t gqa_chunks = (gqa_b + 3u) >> 2u; // 1 for gqa <= 4 (unchanged grid)
    const uint32_t total_rows = slots.batch_size * seq_len;
    const float    attn_scale_log2 = (1.0f / sqrtf(static_cast<float>(head_dim))) * kLog2E;

    hipLaunchKernelGGL(
        k_dflash_block_attn_batch_s1,
        dim3(num_kv_heads * gqa_chunks, num_splits, slots.batch_size * r_tiles), dim3(256u, 1u, 1u), 0, st,
        static_cast<const uint16_t*>(q_rot_bf16),
        slots,
        static_cast<float2*>(scratch_ml),
        static_cast<float*>(scratch_acc),
        static_cast<uint16_t*>(out_attn_bf16),
        seq_len, num_q_heads, num_kv_heads, head_dim, window, num_splits, attn_scale_log2, is_causal);

    if (num_splits == 1u) return;

    hipLaunchKernelGGL(
        k_dflash_block_attn_comb,
        dim3(num_q_heads, total_rows, 1u), dim3(head_dim, 1u, 1u), 0, st,
        static_cast<const float2*>(scratch_ml),
        static_cast<const float*>(scratch_acc),
        static_cast<uint16_t*>(out_attn_bf16),
        total_rows, num_q_heads, head_dim, num_splits);
}

void hip_launch_dflash_lm_head(void* hip_stream,
                               const void* h_final_bf16,
                               const DFlashHeadWeightArgs& w_head,
                               const void* shortlist_ids_u32,
                               void* out_logits_f32,
                               uint32_t M,
                               uint32_t out_vocab,
                               uint32_t H,
                               bool gather_by_shortlist) {
    if (M == 0u || out_vocab == 0u || H == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);
    const uint32_t qk = w_head.quant_kind;

    if (qk == static_cast<uint32_t>(QuantKind::FP8_PerRow)) {
        const bool can_wmma =
            (M >= 4u) && ((H & 127u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(h_final_bf16) & 15ULL) == 0ULL) &&
            ((reinterpret_cast<uintptr_t>(w_head.data) & 15ULL) == 0ULL);
        if (can_wmma) {
            if (M <= 16u) {
                const uint32_t gx = df_pad_gx_avoid_2048_stall(ceil_div_u32(out_vocab, 64u), 1u, 4u);
                hipLaunchKernelGGL(
                    (k_dflash_lm_head_fp8_wmma<16u, 4u>),
                    dim3(gx, 1u, 1u), dim3(128u, 1u, 1u), 0, st,
                    static_cast<const uint16_t*>(h_final_bf16), w_head,
                    static_cast<const uint32_t*>(shortlist_ids_u32),
                    static_cast<float*>(out_logits_f32), M, out_vocab, H, gather_by_shortlist);
                return;
            } else {
                const uint32_t gy = ceil_div_u32(M, 32u);
                const uint32_t gx = df_pad_gx_avoid_2048_stall(ceil_div_u32(out_vocab, 64u), gy, 8u);
                hipLaunchKernelGGL(
                    (k_dflash_lm_head_fp8_wmma<32u, 8u>),
                    dim3(gx, gy, 1u), dim3(256u, 1u, 1u), 0, st,
                    static_cast<const uint16_t*>(h_final_bf16), w_head,
                    static_cast<const uint32_t*>(shortlist_ids_u32),
                    static_cast<float*>(out_logits_f32), M, out_vocab, H, gather_by_shortlist);
                return;
            }
        }
    }

    auto dispatch = [&](auto mb_tag, auto full_tag) {
        constexpr uint32_t MB   = decltype(mb_tag)::value;
        constexpr bool     FULL = decltype(full_tag)::value;
        const uint32_t gy = ceil_div_u32(M, MB);
        if (qk == static_cast<uint32_t>(QuantKind::None)) {
            const uint32_t gx = df_pad_gx_avoid_2048_stall(ceil_div_u32(out_vocab, 4u), gy, 4u);
            hipLaunchKernelGGL(
                (k_dflash_lm_head_bf16<MB, FULL>),
                dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, st,
                static_cast<const uint16_t*>(h_final_bf16), w_head,
                static_cast<const uint32_t*>(shortlist_ids_u32),
                static_cast<float*>(out_logits_f32), M, out_vocab, H, gather_by_shortlist);
        } else if (qk == static_cast<uint32_t>(QuantKind::P12_Lossless)) {
            const uint32_t gx = df_pad_gx_avoid_2048_stall(ceil_div_u32(out_vocab, 4u), gy, 4u);
            hipLaunchKernelGGL(
                (k_dflash_lm_head_p12<MB, FULL>),
                dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, st,
                static_cast<const uint16_t*>(h_final_bf16), w_head,
                static_cast<const uint32_t*>(shortlist_ids_u32),
                static_cast<float*>(out_logits_f32), M, out_vocab, H, gather_by_shortlist);
        } else if (qk == static_cast<uint32_t>(QuantKind::FP8_PerRow)) {
            const uint32_t gx = df_pad_gx_avoid_2048_stall(ceil_div_u32(out_vocab, 8u), gy, 4u);
            hipLaunchKernelGGL(
                (k_dflash_lm_head_fp8<MB, FULL>),
                dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, st,
                static_cast<const uint16_t*>(h_final_bf16), w_head,
                static_cast<const uint32_t*>(shortlist_ids_u32),
                static_cast<float*>(out_logits_f32), M, out_vocab, H, gather_by_shortlist);
        } else {
            const uint32_t gx = df_pad_gx_avoid_2048_stall(ceil_div_u32(out_vocab, 8u), gy, 2u);
            hipLaunchKernelGGL(
                (k_dflash_lm_head_nvfp4<MB, FULL>),
                dim3(gx, gy, 1u), dim3(64u, 1u, 1u), 0, st,
                static_cast<const uint16_t*>(h_final_bf16), w_head,
                static_cast<const uint32_t*>(shortlist_ids_u32),
                static_cast<float*>(out_logits_f32), M, out_vocab, H, gather_by_shortlist);
        }
    };

    if (M == 7u) {
        dispatch(std::integral_constant<uint32_t, 7u>{}, std::true_type{});
    } else if (M == 1u) {
        dispatch(std::integral_constant<uint32_t, 1u>{}, std::true_type{});
    } else if ((M & 7u) == 0u) {
        dispatch(std::integral_constant<uint32_t, 8u>{}, std::true_type{});
    } else {
        dispatch(std::integral_constant<uint32_t, 8u>{}, std::false_type{});
    }
}

void hip_launch_dflash_top16(void* hip_stream,
                             const void* logits_f32,
                             const void* shortlist_ids_u32,
                             void* scratch_s1_ids,
                             void* scratch_s1_vals,
                             void* out_cand_ids,
                             void* out_cand_vals,
                             uint32_t M,
                             uint32_t vocab_size,
                             uint32_t num_chunks,
                             uint32_t shortlist_vocab) {
    if (M == 0u || vocab_size == 0u || num_chunks == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);
    const uint32_t gx_s1 = df_pad_gx_avoid_2048_stall(num_chunks, M, 4u);
    hipLaunchKernelGGL(
        k_dflash_top16_s1,
        dim3(gx_s1, M, 1u), dim3(128u, 1u, 1u), 0, st,
        static_cast<const float*>(logits_f32),
        static_cast<int32_t*>(scratch_s1_ids),
        static_cast<float*>(scratch_s1_vals),
        M, vocab_size, num_chunks);

    hipLaunchKernelGGL(
        k_dflash_top16_s2,
        dim3(M, 1u, 1u), dim3(128u, 1u, 1u), 0, st,
        static_cast<const int32_t*>(scratch_s1_ids),
        static_cast<const float*>(scratch_s1_vals),
        static_cast<const uint32_t*>(shortlist_ids_u32),
        static_cast<int32_t*>(out_cand_ids),
        static_cast<float*>(out_cand_vals),
        M, num_chunks, shortlist_vocab);
}

void hip_launch_dflash_cand_select(void* hip_stream, const DFlashSelectorLaunchArgs& a) {
    if (a.batch_count == 0u || a.K_draft == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);
    hipLaunchKernelGGL(
        k_dflash_cand_select,
        dim3(a.batch_count, 1u, 1u), dim3(256u, 1u, 1u), 0, st, a);
}

void hip_launch_dflash_tree_build(void* hip_stream, const DFlashTreeBuildLaunchArgs& a) {
    if (a.K_draft == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);
    hipLaunchKernelGGL(
        k_dflash_tree_build,
        dim3(1u, 1u, 1u), dim3(256u, 1u, 1u), 0, st, a);
}

void hip_launch_dflash_compact_taps(void* hip_stream,
                                    void* tap0,
                                    void* tap1,
                                    void* tap2,
                                    void* tap3,
                                    const uint32_t win_lanes[16],
                                    uint32_t win_len,
                                    uint32_t H) {
    if (win_len == 0u || H == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);
    CompactTapsArgs p{};
    for (uint32_t i = 0u; i < 16u; ++i) p.win_lanes[i] = win_lanes[i];
    p.win_len = win_len;
    p.H       = H;
    hipLaunchKernelGGL(
        k_dflash_compact_taps,
        dim3(4u, 1u, 1u), dim3(256u, 1u, 1u), 0, st,
        static_cast<uint16_t*>(tap0),
        static_cast<uint16_t*>(tap1),
        static_cast<uint16_t*>(tap2),
        static_cast<uint16_t*>(tap3), p);
}

} // namespace magneto::k_dflash
