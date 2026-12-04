// kernels/moe_mxfp8.hip — IEEE-Strict (`-fno-fast-math -ffp-contract=off`) Wave32 MXFP8 MoE Kernels
// (E4M3FN x UE8M0 1x32 scales, anti-FTZ s==0 handling, s==255 & 0x7F/0xFF NaN guards)
// + Phase 3c High-Throughput Coalesced `gfx1201` BF16 WMMA MoE Prefill (Split-Gate/Up w13, BN=128 w2)
// + Phase 3c Zero-Spill Templated Union (`R=2..16`) & Zero-LDS L1-Direct Decode (`R=1`)
// targeting AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4, wave32).

#include "common.cuh"

#include <type_traits>

namespace magneto {
namespace kernels {

namespace {

inline uint32_t ceil_div_u32(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

constexpr uint32_t kMxLgW13 = 8u; // 8 lanes/row (H=2304 -> 72 chunks = 9 iters/lane)
constexpr uint32_t kMxLgW2  = 4u; // 4 lanes/row (I=1152 -> 36 chunks = 9 iters/lane)

// Hardware gfx1201 wave32 BF16 WMMA vector types & intrinsic (FP32 accumulation).
typedef __bf16 v8bf16 __attribute__((ext_vector_type(8)));
typedef float  v2f32  __attribute__((ext_vector_type(2)));
typedef float  v8f32  __attribute__((ext_vector_type(8)));
typedef int    v2i32  __attribute__((ext_vector_type(2)));

__device__ __forceinline__ v8bf16 mx_u4_to_v8bf16(uint4 x) {
    return __builtin_bit_cast(v8bf16, x);
}

__device__ __forceinline__ v2i32 mx_u2_to_v2i32(uint2 x) {
    return __builtin_bit_cast(v2i32, x);
}

__device__ __forceinline__ v8f32 mx_wmma_bf16_16x16x16(v8bf16 a, v8bf16 b, v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ v8f32 mx_wmma_fp8_16x16x16(v2i32 a, v2i32 b, v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

[[maybe_unused]] __device__ __forceinline__ uint32_t mx_fp8_e4m3_encode_rne_dev(float v) {
    if (ink_isnan(v)) return 0x7Fu;
    const uint32_t sign = (__float_as_uint(v) >> 24) & 0x80u;
    const float a = fabsf(v);
    if (a >= 448.0f) return sign | 0x7Eu;
    uint32_t code;
    if (a < 0.015625f) {
        const float scaled = a * 512.0f;
        const uint32_t fl  = static_cast<uint32_t>(scaled);
        const float frac   = scaled - static_cast<float>(fl);
        code = fl + ((frac > 0.5f || (frac == 0.5f && (fl & 1u) != 0u)) ? 1u : 0u);
        if (code > 8u) code = 8u;
    } else {
        const uint32_t bits = __float_as_uint(a);
        const int      exp  = static_cast<int>((bits >> 23) & 0xFFu) - 127;
        const uint32_t mant = bits & 0x7FFFFFu;
        const uint32_t m3   = mant >> 20;
        const uint32_t rem  = mant & 0xFFFFFu;
        uint32_t r = m3 + ((rem > 0x80000u || (rem == 0x80000u && (m3 & 1u) != 0u)) ? 1u : 0u);
        int e4 = exp + 7;
        if (r == 8u) { r = 0u; ++e4; }
        code = (e4 > 15 || (e4 == 15 && r >= 7u)) ? 0x7Eu : ((static_cast<uint32_t>(e4) << 3) | r);
    }
    return sign | code;
}

__device__ __forceinline__ uint32_t mx_pack4_f32_to_fp8_u32(float a, float b, float c, float d) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    const float ca = fminf(fmaxf(a, -448.0f), 448.0f);
    const float cb = fminf(fmaxf(b, -448.0f), 448.0f);
    const float cc = fminf(fmaxf(c, -448.0f), 448.0f);
    const float cd = fminf(fmaxf(d, -448.0f), 448.0f);
    uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(ca, cb, 0u, false);
    pk          = __builtin_amdgcn_cvt_pk_fp8_f32(cc, cd, pk, true);
    return pk;
#else
    return mx_fp8_e4m3_encode_rne_dev(a)
         | (mx_fp8_e4m3_encode_rne_dev(b) << 8)
         | (mx_fp8_e4m3_encode_rne_dev(c) << 16)
         | (mx_fp8_e4m3_encode_rne_dev(d) << 24);
#endif
}

// Pure workgroup LDS-only barrier on gfx1201 (`s_wait_dscnt 0` + `s_barrier_signal/wait`),
// avoiding `__syncthreads()`'s `global_inv scope:SCOPE_SE` L0/L1 cache invalidation!
__device__ __forceinline__ void mx_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// Compact 100%-branchless hardware `v_exp_f32`/`v_rcp_f32` SiTU for non-exact prefill WMMA epilogues:
// max rel err 3.3e-5 (0 BF16 diffs across all normal floats, exact NaN/+-Inf/+-0) while keeping
// the entire WMMA kernel 100% resident in gfx1201's 32 KiB L0 instruction cache!
__device__ __forceinline__ float mx_wmma_fast_tanh(float x) {
    const float ax  = fabsf(x);
    const float arg = -2.8853900817779268f * fminf(ax, 30.0f);
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    float e, r;
    asm("v_exp_f32 %0, %1" : "=v"(e) : "v"(arg));
    asm("v_rcp_f32 %0, %1" : "=v"(r) : "v"(1.0f + e));
    const float t = copysignf((1.0f - e) * r, x);
#else
    const float e = exp2f(arg);
    const float t = copysignf((1.0f - e) / (1.0f + e), x);
#endif
    return (ax >= 0.01f) ? t : x;
}

// Exact 0-bit-diff branchless IEEE-754 RNE FP32 -> BF16 (eliminates per-element `s_and_saveexec`!).
__device__ __forceinline__ uint16_t mx_f2bf_rne_fast(float v) {
    const uint32_t u    = __float_as_uint(v);
    const uint32_t qnan = (u >> 16) | 0x0040u;
    const uint32_t rne  = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    return static_cast<uint16_t>(((u & 0x7FFFFFFFu) > 0x7F800000u) ? qnan : rne);
}

__device__ __forceinline__ uint32_t mx_bf_pack2_fast(float lo, float hi) {
    return static_cast<uint32_t>(mx_f2bf_rne_fast(lo)) |
           (static_cast<uint32_t>(mx_f2bf_rne_fast(hi)) << 16);
}

__device__ __forceinline__ uint16_t mx_wmma_situ_bf16(float g_in, float u_in, float wt,
                                                      float gcap, float inv_gcap,
                                                      float ucap, float inv_ucap) {
    const float g    = rA_f32(g_in);
    const float u    = rA_f32(u_in);
    const float gc   = (gcap > 0.0f) ? (gcap * mx_wmma_fast_tanh(g * inv_gcap)) : g;
    const float uc   = (ucap > 0.0f) ? (ucap * mx_wmma_fast_tanh(u * inv_ucap)) : u;
    const float sarg = -1.4426950408889634f * g;  // sigmoid of UNCAPPED g (matches ink_situ_bf16!)
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    float se, sig;
    asm("v_exp_f32 %0, %1" : "=v"(se) : "v"(sarg));
    asm("v_rcp_f32 %0, %1" : "=v"(sig) : "v"(1.0f + se));
#else
    const float sig = 1.0f / (1.0f + exp2f(sarg));
#endif
    return mx_f2bf_rne_fast((gc * sig) * uc * wt);
}

// Exact bit-lossless pack of two finite normal `e4m3 * 2^(s-127)` FP32 values into BF16x2
// in 1 hardware `v_perm_b32` cycle. E4M3FN has <= 4 significant bits (< 8 in BF16), so for
// normal FP32 products (s in [10, 246]) FP32 bits [15:0] are guaranteed 0x0000!
__device__ __forceinline__ uint32_t mx_pack_bf16x2_exact(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(__float_as_uint(b), __float_as_uint(a), 0x07060302u);
#else
    return (__float_as_uint(a) >> 16) | (__float_as_uint(b) & 0xFFFF0000u);
#endif
}

// 100% branchless `v_perm_b32` E4M3FN -> 4x (value * 2^-8) FP32 decoder for finite codes.
// 0-bit-diff vs `fp8_unpack4_div256_finite` across ALL 254 finite bytes (incl. -0.0f & subnormals),
// eliminating 32 divergent `if (u < 8)` control-flow diamonds per `mx_dot32`!
__device__ __forceinline__ float4 mx_fp8_unpack4_div256_perm(uint32_t w) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t sub_sel = w & 0x07070707u;
    const uint32_t sub_hi  = __builtin_amdgcn_perm(0x38383838u, 0x37373700u, sub_sel);
    const uint32_t sub_lo  = __builtin_amdgcn_perm(0x60402000u, 0xC0800000u, sub_sel);
    auto dec = [&](uint32_t idx, uint32_t b) -> float {
        const uint32_t u    = b & 0x7Fu;
        const uint32_t s    = (b & 0x80u) << 24;
        const uint32_t norm = (u << 20) + 0x38000000u;
        const uint32_t sub  = __builtin_amdgcn_perm(sub_hi, sub_lo, 0x04000C0Cu + idx * 0x01010000u);
        return __uint_as_float(s | ((u < 8u) ? sub : norm));
    };
    return make_float4(dec(0u, w), dec(1u, w >> 8), dec(2u, w >> 16), dec(3u, w >> 24));
#else
    return fp8_unpack4_div256_finite(w);
#endif
}

__device__ __forceinline__ bool mx_has_nan32(uint4 w0, uint4 w1) {
    const uint32_t m = fp8_word_nan_mask(w0.x) | fp8_word_nan_mask(w0.y)
                     | fp8_word_nan_mask(w0.z) | fp8_word_nan_mask(w0.w)
                     | fp8_word_nan_mask(w1.x) | fp8_word_nan_mask(w1.y)
                     | fp8_word_nan_mask(w1.z) | fp8_word_nan_mask(w1.w);
    return (m & 0x80808080u) != 0u;
}

__device__ __forceinline__ void mx_load_w32(const uint8_t* wp, bool w_a16, uint4& w0, uint4& w1) {
    w0 = load_u4_bytes(wp,       w_a16);
    w1 = load_u4_bytes(wp + 16u, w_a16);
}

__device__ __forceinline__ uint32_t mx_tie_after(uint32_t v, float dep) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(v) : "v"(dep));
#else
    (void)dep;
#endif
    return v;
}

// Streaming 1-uint4-at-a-time MXFP8 32-elem dot (identical IEEE FMA order to `mx_dot32_u4`,
// 100% branchless `v_perm_b32` E4M3FN decode, 0-bit-diff!).
__device__ __forceinline__ float mx_dot32_stream_bf16(uint4 v0, uint4 v1, uint32_t s_u8, bool has_nan,
                                                      const uint16_t* __restrict__ xp, bool x_a16, float acc) {
    auto f4_dot = [](float4 w, float4 x, float4& p, bool first) {
        if (first) {
            p.x = w.x * x.x;
            p.y = w.y * x.y;
            p.z = w.z * x.z;
            p.w = w.w * x.w;
        } else {
            p.x = fmaf(w.x, x.x, p.x);
            p.y = fmaf(w.y, x.y, p.y);
            p.z = fmaf(w.z, x.z, p.z);
            p.w = fmaf(w.w, x.w, p.w);
        }
    };

    float4 xa0, xa1, p = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    bf_unpack8_f4(bf_load8(xp +  0u, x_a16), xa0, xa1);
    f4_dot(mx_fp8_unpack4_div256_perm(mx_tie_after(v0.x, xa0.x)), xa0, p, true);
    f4_dot(mx_fp8_unpack4_div256_perm(mx_tie_after(v0.y, p.x)),   xa1, p, false);

    bf_unpack8_f4(bf_load8(xp +  8u, x_a16), xa0, xa1);
    f4_dot(mx_fp8_unpack4_div256_perm(mx_tie_after(v0.z, p.x)), xa0, p, false);
    f4_dot(mx_fp8_unpack4_div256_perm(mx_tie_after(v0.w, p.x)), xa1, p, false);

    bf_unpack8_f4(bf_load8(xp + 16u, x_a16), xa0, xa1);
    f4_dot(mx_fp8_unpack4_div256_perm(mx_tie_after(v1.x, p.x)), xa0, p, false);
    f4_dot(mx_fp8_unpack4_div256_perm(mx_tie_after(v1.y, p.x)), xa1, p, false);

    bf_unpack8_f4(bf_load8(xp + 24u, x_a16), xa0, xa1);
    f4_dot(mx_fp8_unpack4_div256_perm(mx_tie_after(v1.z, p.x)), xa0, p, false);
    f4_dot(mx_fp8_unpack4_div256_perm(mx_tie_after(v1.w, p.x)), xa1, p, false);

    return mx_apply_ue8m0_fma((p.x + p.y) + (p.z + p.w), s_u8, has_nan, acc);
}

__device__ __forceinline__ float mx_dot32_stream_u4(uint4 v0, uint4 v1, uint32_t s_u8, bool has_nan,
                                                    const uint4* __restrict__ xp, float acc) {
    auto f4_dot = [](float4 w, float4 x, float4& p, bool first) {
        if (first) {
            p.x = w.x * x.x;
            p.y = w.y * x.y;
            p.z = w.z * x.z;
            p.w = w.w * x.w;
        } else {
            p.x = fmaf(w.x, x.x, p.x);
            p.y = fmaf(w.y, x.y, p.y);
            p.z = fmaf(w.z, x.z, p.z);
            p.w = fmaf(w.w, x.w, p.w);
        }
    };

    float4 xa0, xa1, p = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    bf_unpack8_f4(xp[0], xa0, xa1);
    f4_dot(mx_fp8_unpack4_div256_perm(v0.x), xa0, p, true);
    f4_dot(mx_fp8_unpack4_div256_perm(v0.y), xa1, p, false);

    bf_unpack8_f4(xp[1], xa0, xa1);
    f4_dot(mx_fp8_unpack4_div256_perm(mx_tie_after(v0.z, p.x)), xa0, p, false);
    f4_dot(mx_fp8_unpack4_div256_perm(mx_tie_after(v0.w, p.x)), xa1, p, false);

    bf_unpack8_f4(xp[2], xa0, xa1);
    f4_dot(mx_fp8_unpack4_div256_perm(mx_tie_after(v1.x, p.x)), xa0, p, false);
    f4_dot(mx_fp8_unpack4_div256_perm(mx_tie_after(v1.y, p.x)), xa1, p, false);

    bf_unpack8_f4(xp[3], xa0, xa1);
    f4_dot(mx_fp8_unpack4_div256_perm(mx_tie_after(v1.z, p.x)), xa0, p, false);
    f4_dot(mx_fp8_unpack4_div256_perm(mx_tie_after(v1.w, p.x)), xa1, p, false);

    return mx_apply_ue8m0_fma((p.x + p.y) + (p.z + p.w), s_u8, has_nan, acc);
}

// Multi-row MXFP8 32-elem dot: decodes each 4-byte E4M3FN word ONCE and reuses across all WIN rows!
// For `WIN == 4`, runs 2 sub-passes of 2 rows (`p[2]` = 8 VGPRs vs 16) keeping peak VGPRs <= 128!
// Strictly 0-bit-diff vs `mx_dot32_stream_bf16` / `mx_dot32_stream_u4` (identical FMA tree per row).
template <uint32_t WIN, uint32_t ROW_STRIDE>
__device__ __forceinline__ void mx_dot32_win_u4(uint4 v0, uint4 v1, uint32_t s_u8, bool has_nan,
                                                const uint4* __restrict__ s_buf, uint32_t c_loc,
                                                float (&acc)[WIN]) {
    constexpr uint32_t SUB = (WIN <= 2u) ? WIN : 2u;
    #pragma unroll
    for (uint32_t q0 = 0u; q0 < WIN; q0 += SUB) {
        float4 p[SUB];
        auto step_word = [&](uint32_t w_u32, uint32_t u4_idx, bool hi_half, bool first) {
            const uint32_t wt = first ? mx_tie_after(w_u32, acc[q0]) : mx_tie_after(w_u32, p[SUB - 1u].x);
            const float4 w = mx_fp8_unpack4_div256_perm(wt);
            #pragma unroll
            for (uint32_t q = 0u; q < SUB; ++q) {
                const uint4 xv = s_buf[(q0 + q) * ROW_STRIDE + 4u * c_loc + u4_idx];
                const float x0 = hi_half ? bf_lo(xv.z) : bf_lo(xv.x);
                const float x1 = hi_half ? bf_hi(xv.z) : bf_hi(xv.x);
                const float x2 = hi_half ? bf_lo(xv.w) : bf_lo(xv.y);
                const float x3 = hi_half ? bf_hi(xv.w) : bf_hi(xv.y);
                if (first) {
                    p[q].x = w.x * x0;
                    p[q].y = w.y * x1;
                    p[q].z = w.z * x2;
                    p[q].w = w.w * x3;
                } else {
                    p[q].x = fmaf(w.x, x0, p[q].x);
                    p[q].y = fmaf(w.y, x1, p[q].y);
                    p[q].z = fmaf(w.z, x2, p[q].z);
                    p[q].w = fmaf(w.w, x3, p[q].w);
                }
            }
        };
        step_word(v0.x, 0u, false, true);
        step_word(v0.y, 0u, true,  false);
        step_word(v0.z, 1u, false, false);
        step_word(v0.w, 1u, true,  false);
        step_word(v1.x, 2u, false, false);
        step_word(v1.y, 2u, true,  false);
        step_word(v1.z, 3u, false, false);
        step_word(v1.w, 3u, true,  false);
        #pragma unroll
        for (uint32_t q = 0u; q < SUB; ++q) {
            acc[q0 + q] = mx_apply_ue8m0_fma((p[q].x + p[q].y) + (p[q].z + p[q].w), s_u8, has_nan, acc[q0 + q]);
        }
    }
}

// Anti-FTZ, NaN-safe 8-byte MXFP8 (E4M3FN x UE8M0) -> uint4 (8 BF16s) decoder for gfx1201 BF16 WMMA.
// On gfx1201, uses hardware `v_cvt_pk_f32_fp8` (OCP E4M3FN) + 1-cycle `v_perm_b32` exact BF16 pack
// (0-bit-diff vs `f2bf_rne` across all 65,536 (e4m3, ue8m0) pairs, automatic 0x7F/0xFF -> qNaN!).
__device__ __forceinline__ uint4 mx_decode8_to_u4_bf16(uint2 w_u2, uint32_t s_u8) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    if (__builtin_expect(s_u8 == 255u, 0)) {
        return make_uint4(0x7FC07FC0u, 0x7FC07FC0u, 0x7FC07FC0u, 0x7FC07FC0u);
    }
    const v2f32 a0 = __builtin_amdgcn_cvt_pk_f32_fp8(w_u2.x, false);
    const v2f32 a1 = __builtin_amdgcn_cvt_pk_f32_fp8(w_u2.x, true);
    const v2f32 b0 = __builtin_amdgcn_cvt_pk_f32_fp8(w_u2.y, false);
    const v2f32 b1 = __builtin_amdgcn_cvt_pk_f32_fp8(w_u2.y, true);
    if (__builtin_expect((s_u8 - 10u) <= 236u, 1)) {
        const float sc = __uint_as_float(s_u8 << 23);
        return make_uint4(
            mx_pack_bf16x2_exact(a0[0] * sc, a0[1] * sc),
            mx_pack_bf16x2_exact(a1[0] * sc, a1[1] * sc),
            mx_pack_bf16x2_exact(b0[0] * sc, b0[1] * sc),
            mx_pack_bf16x2_exact(b1[0] * sc, b1[1] * sc));
    }
    if (s_u8 == 0u) {
        const float sc = __uint_as_float(8u << 23);
        return make_uint4(
            bf_pack2((a0[0] * (1.0f / 256.0f)) * sc, (a0[1] * (1.0f / 256.0f)) * sc),
            bf_pack2((a1[0] * (1.0f / 256.0f)) * sc, (a1[1] * (1.0f / 256.0f)) * sc),
            bf_pack2((b0[0] * (1.0f / 256.0f)) * sc, (b0[1] * (1.0f / 256.0f)) * sc),
            bf_pack2((b1[0] * (1.0f / 256.0f)) * sc, (b1[1] * (1.0f / 256.0f)) * sc));
    }
    const float sc = __uint_as_float(s_u8 << 23);
    return make_uint4(
        bf_pack2(a0[0] * sc, a0[1] * sc),
        bf_pack2(a1[0] * sc, a1[1] * sc),
        bf_pack2(b0[0] * sc, b0[1] * sc),
        bf_pack2(b1[0] * sc, b1[1] * sc));
#else
    const bool any_nan = (s_u8 == 255u) || fp8_word_has_nan(w_u2.x) || fp8_word_has_nan(w_u2.y);
    if (__builtin_expect(!any_nan && ((s_u8 - 10u) <= 236u), 1)) {
        const float4 w0 = mx_fp8_unpack4_div256_perm(w_u2.x);
        const float4 w1 = mx_fp8_unpack4_div256_perm(w_u2.y);
        const float  sc = __uint_as_float((s_u8 + 8u) << 23);
        return make_uint4(
            mx_pack_bf16x2_exact(w0.x * sc, w0.y * sc),
            mx_pack_bf16x2_exact(w0.z * sc, w0.w * sc),
            mx_pack_bf16x2_exact(w1.x * sc, w1.y * sc),
            mx_pack_bf16x2_exact(w1.z * sc, w1.w * sc));
    }
    if (s_u8 == 255u) {
        return make_uint4(0x7FC07FC0u, 0x7FC07FC0u, 0x7FC07FC0u, 0x7FC07FC0u);
    }
    if (any_nan) {
        const bool  hi_s = (s_u8 > 246u);
        const float sc   = hi_s ? __uint_as_float(s_u8 << 23) : __uint_as_float((s_u8 + 8u) << 23);
        auto dec1 = [sc, hi_s](uint32_t b) -> uint16_t {
            if ((b & 0x7Fu) == 0x7Fu) return 0x7FC0u;
            const float v = fp8_e4m3_div256_finite(b);
            return f2bf_rne(hi_s ? ((v * 256.0f) * sc) : (v * sc));
        };
        const uint32_t p0 = static_cast<uint32_t>(dec1(w_u2.x & 0xFFu))
                          | (static_cast<uint32_t>(dec1((w_u2.x >> 8) & 0xFFu)) << 16);
        const uint32_t p1 = static_cast<uint32_t>(dec1((w_u2.x >> 16) & 0xFFu))
                          | (static_cast<uint32_t>(dec1(w_u2.x >> 24)) << 16);
        const uint32_t p2 = static_cast<uint32_t>(dec1(w_u2.y & 0xFFu))
                          | (static_cast<uint32_t>(dec1((w_u2.y >> 8) & 0xFFu)) << 16);
        const uint32_t p3 = static_cast<uint32_t>(dec1((w_u2.y >> 16) & 0xFFu))
                          | (static_cast<uint32_t>(dec1(w_u2.y >> 24)) << 16);
        return make_uint4(p0, p1, p2, p3);
    }
    const float4 w0 = mx_fp8_unpack4_div256_perm(w_u2.x);
    const float4 w1 = mx_fp8_unpack4_div256_perm(w_u2.y);
    if (s_u8 <= 246u) {
        const float sc = __uint_as_float((s_u8 + 8u) << 23);
        return make_uint4(
            bf_pack2(w0.x * sc, w0.y * sc),
            bf_pack2(w0.z * sc, w0.w * sc),
            bf_pack2(w1.x * sc, w1.y * sc),
            bf_pack2(w1.z * sc, w1.w * sc));
    }
    const float sc = __uint_as_float(s_u8 << 23);
    return make_uint4(
        bf_pack2((w0.x * 256.0f) * sc, (w0.y * 256.0f) * sc),
        bf_pack2((w0.z * 256.0f) * sc, (w0.w * 256.0f) * sc),
        bf_pack2((w1.x * 256.0f) * sc, (w1.y * 256.0f) * sc),
        bf_pack2((w1.z * 256.0f) * sc, (w1.w * 256.0f) * sc));
#endif
}

// ============================================================================
// 1. Wave32 SIMT MXFP8 Decode (`R = 1`) — Zero-LDS L1-Direct, Exact 9.0 WGs/CU Balance
//    - block=128 (4 waves = 16 rows/WG w13 & 32 rows/WG w2 -> 576 WGs = exact 9.0 WGs/CU!)
//    - Direct L1-cached x/mid_in (ZERO LDS, ZERO __syncthreads()!) + streaming 1-uint4 loads
//    - Ping-pong `uint4` weight prefetch -> < 96 VGPRs, 0 spills, 0-Bit-Diff Twin of `union`!
// ============================================================================
template <bool FAST_ALIGNED>
__global__ __launch_bounds__(128) void mx_moe_w13_situ_r1_kernel(const uint16_t* __restrict__ x,
                                                                 const int32_t* __restrict__  expert_ids,
                                                                 const float* __restrict__    expert_wts,
                                                                 const uint8_t* __restrict__  w13,
                                                                 const uint8_t* __restrict__  s13,
                                                                 uint16_t* __restrict__       mid_out,
                                                                 MoeSimtParams                p) {
    const uint32_t slot = blockIdx.x;
    if (slot >= p.topk) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t li   = lane & 7u;
    const uint32_t r    = blockIdx.y * 16u + sg * 4u + (lane >> 3); // 128T = 4 waves = 16 rows/WG -> 576 WGs = 9.0/CU
    const uint32_t H    = p.hidden_size;
    const uint32_t I    = p.inter_size;
    if (r >= I) return;

    const int32_t eid = expert_ids[slot];
    if (eid < 0 || static_cast<uint32_t>(eid) >= p.num_experts) {
        if (li == 0u) mid_out[static_cast<uint64_t>(slot) * I + r] = 0u;
        return;
    }

    const uint32_t e    = static_cast<uint32_t>(eid);
    const uint32_t nc   = H >> 5;
    const uint64_t roww = static_cast<uint64_t>(nc) * 32ULL;
    const uint64_t rg   = static_cast<uint64_t>(e) * 2ULL * I + r;
    const uint8_t* __restrict__ wg  = w13 + rg * roww;
    const uint8_t* __restrict__ wu  = w13 + (rg + I) * roww;
    const uint8_t* __restrict__ sgp = s13 + rg * nc;
    const uint8_t* __restrict__ sup = s13 + (rg + I) * nc;

    float ag = 0.0f, au = 0.0f;
    if constexpr (FAST_ALIGNED) {
        const uint4* __restrict__ wg4 = reinterpret_cast<const uint4*>(wg);
        const uint4* __restrict__ wu4 = reinterpret_cast<const uint4*>(wu);
        const uint4* __restrict__ x4  = reinterpret_cast<const uint4*>(x);
        if (li < nc) {
            uint4    wgb0 = wg4[2u * li + 0u];
            uint4    wgb1 = wg4[2u * li + 1u];
            uint32_t sgv  = sgp[li];
            for (uint32_t c = li; c < nc; c += kMxLgW13) {
                const uint4    wub0 = wu4[2u * c + 0u];
                const uint4    wub1 = wu4[2u * c + 1u];
                const uint32_t suv  = sup[c];
                const uint4*   xp   = x4 + 4u * c;
                ag = mx_dot32_stream_u4(wgb0, wgb1, sgv, mx_has_nan32(wgb0, wgb1), xp, ag);

                const uint32_t cn = c + kMxLgW13;
                if (cn < nc) {
                    wgb0 = wg4[2u * cn + 0u];
                    wgb1 = wg4[2u * cn + 1u];
                    sgv  = sgp[cn];
                }
                au = mx_dot32_stream_u4(wub0, wub1, suv, mx_has_nan32(wub0, wub1), xp, au);
            }
        }
    } else {
        const bool x_a16 = ((p.flags & 4u) != 0u) && ((H & 7u) == 0u);
        const bool w_a16 = ((p.flags & 8u) != 0u) && ((H & 31u) == 0u);
        for (uint32_t c = li; c < nc; c += kMxLgW13) {
            uint4 wb0, wb1;
            const uint16_t* xp = x + static_cast<uint64_t>(c) * 32ULL;
            mx_load_w32(wg + static_cast<uint64_t>(c) * 32ULL, w_a16, wb0, wb1);
            ag = mx_dot32_stream_bf16(wb0, wb1, sgp[c], mx_has_nan32(wb0, wb1), xp, x_a16, ag);
            mx_load_w32(wu + static_cast<uint64_t>(c) * 32ULL, w_a16, wb0, wb1);
            au = mx_dot32_stream_bf16(wb0, wb1, sup[c], mx_has_nan32(wb0, wb1), xp, x_a16, au);
        }
    }

    ag = group8_sum(ag);
    au = group8_sum(au);
    if (li == 0u) {
        mid_out[static_cast<uint64_t>(slot) * I + r] = ink_situ_bf16(ag, au, expert_wts[slot], p.gate_cap, p.up_cap);
    }
}

template <bool FAST_ALIGNED>
__global__ __launch_bounds__(128) void mx_moe_w2_r1_kernel(const uint16_t* __restrict__ mid_in,
                                                           const int32_t* __restrict__  expert_ids,
                                                           const uint8_t* __restrict__  w2,
                                                           const uint8_t* __restrict__  s2,
                                                           uint16_t* __restrict__       y_pair,
                                                           MoeSimtParams                p) {
    const uint32_t slot = blockIdx.x;
    if (slot >= p.topk) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t li   = lane & 3u;
    const uint32_t n    = blockIdx.y * 32u + sg * 8u + (lane >> 2); // 128T = 4 waves = 32 rows/WG -> 576 WGs = 9.0/CU
    const uint32_t H    = p.hidden_size;
    const uint32_t I    = p.inter_size;
    if (n >= H) return;

    const int32_t eid = expert_ids[slot];
    if (eid < 0 || static_cast<uint32_t>(eid) >= p.num_experts) {
        if (li == 0u) y_pair[static_cast<uint64_t>(slot) * H + n] = 0u;
        return;
    }

    const uint32_t e    = static_cast<uint32_t>(eid);
    const uint32_t nc   = I >> 5;
    const uint64_t roww = static_cast<uint64_t>(nc) * 32ULL;
    const uint64_t rn   = static_cast<uint64_t>(e) * H + n;
    const uint8_t* __restrict__ wr = w2 + rn * roww;
    const uint8_t* __restrict__ sr = s2 + rn * nc;
    const uint16_t* __restrict__ mr = mid_in + static_cast<uint64_t>(slot) * I;

    float acc = 0.0f;
    if constexpr (FAST_ALIGNED) {
        const uint4* __restrict__ w4 = reinterpret_cast<const uint4*>(wr);
        const uint4* __restrict__ m4 = reinterpret_cast<const uint4*>(mr);
        if (li < nc) {
            uint4    wb0 = w4[2u * li + 0u];
            uint4    wb1 = w4[2u * li + 1u];
            uint32_t sv  = sr[li];
            #pragma nounroll
            for (uint32_t c = li; c < nc; c += kMxLgW2) {
                const uint32_t cn = c + kMxLgW2;
                uint4    wb0_n{}, wb1_n{};
                uint32_t sv_n = 0u;
                if (cn < nc) {
                    wb0_n = w4[2u * cn + 0u];
                    wb1_n = w4[2u * cn + 1u];
                    sv_n  = sr[cn];
                }
                acc = mx_dot32_stream_u4(wb0, wb1, sv, mx_has_nan32(wb0, wb1), m4 + 4u * c, acc);
                wb0 = wb0_n; wb1 = wb1_n; sv = sv_n;
            }
        }
    } else {
        const bool m_a16 = ((p.flags & 4u) != 0u) && ((I & 7u) == 0u);
        const bool w_a16 = ((p.flags & 8u) != 0u) && ((I & 31u) == 0u);
        #pragma nounroll
        for (uint32_t c = li; c < nc; c += kMxLgW2) {
            uint4 wb0, wb1;
            mx_load_w32(wr + static_cast<uint64_t>(c) * 32ULL, w_a16, wb0, wb1);
            acc = mx_dot32_stream_bf16(wb0, wb1, sr[c], mx_has_nan32(wb0, wb1),
                                       mr + static_cast<uint64_t>(c) * 32ULL, m_a16, acc);
        }
    }

    acc = group4_sum(acc);
    if (li == 0u) {
        y_pair[static_cast<uint64_t>(slot) * H + n] = f2bf_rne(acc);
    }
}

// ============================================================================
// 2. Graph-Safe Zero-Spill Templated Union MXFP8 MoE (`R = 2..16`, fixed `U_max`,
//    0-Bit Diff vs `R = 1`!)
//    - Eliminates private scratch spill (`SPILL = 0`) via `__shared__ s_rows[4]/s_pairs[4]`
//      + compile-time templated `<uint32_t WIN>` (`1..4`)!
//    - Zero-barrier direct-L1 `WIN == 1` fast path!
// ============================================================================
template <uint32_t WIN, bool FAST_ALIGNED>
__device__ __forceinline__ void mx_w13_union_win(const uint16_t* __restrict__ x,
                                                 const float* __restrict__    expert_wts,
                                                 const uint8_t* __restrict__  wg,
                                                 const uint8_t* __restrict__  wu,
                                                 const uint8_t* __restrict__  sgp,
                                                 const uint8_t* __restrict__  sup,
                                                 uint16_t* __restrict__       mid_out,
                                                 uint4* __restrict__          s_buf,
                                                 const uint32_t* __restrict__ s_rows,
                                                 const uint32_t* __restrict__ s_pairs,
                                                 uint32_t tid,
                                                 uint32_t li,
                                                 uint32_t r,
                                                 bool     r_ok,
                                                 uint32_t H,
                                                 uint32_t I,
                                                 uint32_t nc,
                                                 bool     x_a16_rt,
                                                 bool     w_a16_rt,
                                                 float    gate_cap,
                                                 float    up_cap) {
    const bool x_a16 = FAST_ALIGNED ? true : x_a16_rt;
    const bool w_a16 = FAST_ALIGNED ? true : w_a16_rt;

    float ag[WIN], au[WIN];
    #pragma unroll
    for (uint32_t q = 0u; q < WIN; ++q) { ag[q] = 0.0f; au[q] = 0.0f; }

    if constexpr (WIN == 1u) {
        // Zero-barrier direct-L1 fast path!
        if (r_ok && li < nc) {
            const uint16_t* __restrict__ xr = x + static_cast<uint64_t>(s_rows[0]) * H;
            uint4    wgb0, wgb1;
            mx_load_w32(wg + static_cast<uint64_t>(li) * 32ULL, w_a16, wgb0, wgb1);
            uint32_t sgv = sgp[li];
            #pragma nounroll
            for (uint32_t c = li; c < nc; c += kMxLgW13) {
                uint4 wub0, wub1;
                mx_load_w32(wu + static_cast<uint64_t>(c) * 32ULL, w_a16, wub0, wub1);
                const uint32_t suv = sup[c];
                const uint16_t* xp = xr + static_cast<uint64_t>(c) * 32ULL;
                ag[0] = mx_dot32_stream_bf16(wgb0, wgb1, sgv, mx_has_nan32(wgb0, wgb1), xp, x_a16, ag[0]);

                const uint32_t cn = c + kMxLgW13;
                if (cn < nc) {
                    mx_load_w32(wg + static_cast<uint64_t>(cn) * 32ULL, w_a16, wgb0, wgb1);
                    sgv = sgp[cn];
                }
                au[0] = mx_dot32_stream_bf16(wub0, wub1, suv, mx_has_nan32(wub0, wub1), xp, x_a16, au[0]);
            }
        }
    } else {
        constexpr uint32_t STEP_C     = 16u; // multiple of kMxLgW13 = 8
        constexpr uint32_t ROW_STRIDE = STEP_C * 4u;
        #pragma nounroll
        for (uint32_t c0 = 0u; c0 < nc; c0 += STEP_C) {
            const uint32_t blk_c  = (nc - c0 < STEP_C) ? (nc - c0) : STEP_C;
            const uint32_t blk_u4 = blk_c * 4u;
            const uint32_t tot_u4 = WIN * blk_u4;
            for (uint32_t idx = tid; idx < tot_u4; idx += 128u) {
                const uint32_t q   = idx / blk_u4;
                const uint32_t u4i = idx - q * blk_u4;
                const uint32_t m   = s_rows[q];
                s_buf[q * ROW_STRIDE + u4i] = bf_load8(
                    x + static_cast<uint64_t>(m) * H + static_cast<uint64_t>(c0 * 4u + u4i) * 8ULL, x_a16);
            }
            mx_lds_barrier();

            if (r_ok && li < blk_c) {
                uint4    wgb0, wgb1;
                mx_load_w32(wg + static_cast<uint64_t>(c0 + li) * 32ULL, w_a16, wgb0, wgb1);
                uint32_t sgv = sgp[c0 + li];
                #pragma nounroll
                for (uint32_t c_loc = li; c_loc < blk_c; c_loc += kMxLgW13) {
                    uint4 wub0, wub1;
                    mx_load_w32(wu + static_cast<uint64_t>(c0 + c_loc) * 32ULL, w_a16, wub0, wub1);
                    const uint32_t suv   = sup[c0 + c_loc];
                    const bool     nan_g = mx_has_nan32(wgb0, wgb1);
                    mx_dot32_win_u4<WIN, ROW_STRIDE>(wgb0, wgb1, sgv, nan_g, s_buf, c_loc, ag);
                    const uint32_t c_loc_n = c_loc + kMxLgW13;
                    if (c_loc_n < blk_c) {
                        const uint32_t cn = c0 + c_loc_n;
                        mx_load_w32(wg + static_cast<uint64_t>(cn) * 32ULL, w_a16, wgb0, wgb1);
                        sgv = sgp[cn];
                    }
                    const bool nan_u = mx_has_nan32(wub0, wub1);
                    mx_dot32_win_u4<WIN, ROW_STRIDE>(wub0, wub1, suv, nan_u, s_buf, c_loc, au);
                }
            }
            mx_lds_barrier();
        }
    }

    if (r_ok) {
        #pragma unroll
        for (uint32_t q = 0u; q < WIN; ++q) {
            const float g_tot = group8_sum(ag[q]);
            const float u_tot = group8_sum(au[q]);
            if (li == 0u) {
                const uint64_t pi = s_pairs[q];
                mid_out[pi * I + r] = ink_situ_bf16(g_tot, u_tot, expert_wts[pi], gate_cap, up_cap);
            }
        }
    }
}

template <bool FAST_ALIGNED>
__global__ __launch_bounds__(128) void mx_moe_w13_situ_union_kernel(const uint16_t* __restrict__ x,
                                                                        const float* __restrict__    expert_wts,
                                                                        const uint8_t* __restrict__  union_buf,
                                                                        const uint32_t* __restrict__ d_u_count,
                                                                        const uint8_t* __restrict__  w13,
                                                                        const uint8_t* __restrict__  s13,
                                                                        uint16_t* __restrict__       mid_out,
                                                                        MoeSimtParams                p) {
    const uint32_t u_cnt = (d_u_count != nullptr)
                         ? d_u_count[0]
                         : reinterpret_cast<const UnionTableHeader*>(union_buf)->u_count;
    if (blockIdx.x >= u_cnt) return;

    alignas(16) __shared__ uint4 s_buf[128]; // 2 KiB = 2 rows * 16 chunks * 4 uint4
    __shared__ uint32_t          s_rows[2];
    __shared__ uint32_t          s_pairs[2];
    __shared__ uint32_t          s_wcnt;

    const uint8_t* ent_base   = union_buf + (((p.flags & 64u) != 0u) ? sizeof(UnionTableHeader) : 0ULL);
    const UnionEntry* ent_ptr = reinterpret_cast<const UnionEntry*>(ent_base) + blockIdx.x;
    const uint32_t e          = ent_ptr->expert_id;
    const uint32_t rmask      = (p.num_rows >= 16u) ? 0xFFFFu : ((1u << p.num_rows) - 1u);
    uint32_t m_rem            = ent_ptr->row_mask & rmask;
    const uint32_t H          = p.hidden_size;
    const uint32_t I          = p.inter_size;
    if (m_rem == 0u || e >= p.num_experts || blockIdx.y * 16u >= I) return;

    const uint32_t tid   = threadIdx.x;
    const uint32_t sg    = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t li    = lane & 7u;
    const uint32_t r     = blockIdx.y * 16u + sg * 4u + (lane >> 3);
    const bool     r_ok  = (r < I);
    const uint32_t nc    = H >> 5;
    const bool     x_a16 = ((p.flags & 4u) != 0u) && ((H & 7u) == 0u);
    const bool     w_a16 = ((p.flags & 8u) != 0u) && ((H & 31u) == 0u);

    const uint32_t r_cl  = r_ok ? r : (I - 1u);
    const uint64_t rg    = static_cast<uint64_t>(e) * 2ULL * I + r_cl;
    const uint8_t* __restrict__ wg  = w13 + rg * (static_cast<uint64_t>(nc) * 32ULL);
    const uint8_t* __restrict__ wu  = w13 + (rg + I) * (static_cast<uint64_t>(nc) * 32ULL);
    const uint8_t* __restrict__ sgp = s13 + rg * nc;
    const uint8_t* __restrict__ sup = s13 + (rg + I) * nc;

    while (m_rem != 0u) {
        if (tid == 0u) {
            uint32_t rem = m_rem;
            uint32_t wc  = 0u;
            while (rem != 0u && wc < 2u) {
                const uint32_t m = static_cast<uint32_t>(__ffs(static_cast<int>(rem)) - 1);
                rem &= (rem - 1u);
                s_rows[wc]  = m;
                s_pairs[wc] = m * p.topk + static_cast<uint32_t>(ent_ptr->slot_for_row[m]);
                ++wc;
            }
            s_wcnt = wc;
        }
        if (m_rem != 0u) m_rem &= (m_rem - 1u);
        if (m_rem != 0u) m_rem &= (m_rem - 1u);
        mx_lds_barrier();

        if (s_wcnt == 1u) {
            mx_w13_union_win<1u, FAST_ALIGNED>(x, expert_wts, wg, wu, sgp, sup, mid_out, s_buf, s_rows, s_pairs,
                                               tid, li, r, r_ok, H, I, nc, x_a16, w_a16, p.gate_cap, p.up_cap);
        } else {
            mx_w13_union_win<2u, FAST_ALIGNED>(x, expert_wts, wg, wu, sgp, sup, mid_out, s_buf, s_rows, s_pairs,
                                               tid, li, r, r_ok, H, I, nc, x_a16, w_a16, p.gate_cap, p.up_cap);
        }
        if (m_rem != 0u) mx_lds_barrier();
    }
}

template <uint32_t WIN, bool FAST_ALIGNED>
__device__ __forceinline__ void mx_w2_union_win(const uint16_t* __restrict__ mid_in,
                                                const uint8_t* __restrict__  wr,
                                                const uint8_t* __restrict__  sr,
                                                uint16_t* __restrict__       y_pair,
                                                uint4* __restrict__          s_buf,
                                                const uint32_t* __restrict__ s_pairs,
                                                uint32_t tid,
                                                uint32_t li,
                                                uint32_t n,
                                                bool     n_ok,
                                                uint32_t H,
                                                uint32_t I,
                                                uint32_t nc,
                                                bool     m_a16_rt,
                                                bool     w_a16_rt) {
    const bool m_a16 = FAST_ALIGNED ? true : m_a16_rt;
    const bool w_a16 = FAST_ALIGNED ? true : w_a16_rt;

    float acc[WIN];
    #pragma unroll
    for (uint32_t q = 0u; q < WIN; ++q) acc[q] = 0.0f;

    if constexpr (WIN == 1u) {
        if (n_ok && li < nc) {
            const uint16_t* __restrict__ mr = mid_in + static_cast<uint64_t>(s_pairs[0]) * I;
            uint4    wb0, wb1;
            mx_load_w32(wr + static_cast<uint64_t>(li) * 32ULL, w_a16, wb0, wb1);
            uint32_t sv = sr[li];
            #pragma nounroll
            for (uint32_t c = li; c < nc; c += kMxLgW2) {
                const uint32_t cn = c + kMxLgW2;
                uint4    wb0_n{}, wb1_n{};
                uint32_t sv_n = 0u;
                if (cn < nc) {
                    mx_load_w32(wr + static_cast<uint64_t>(cn) * 32ULL, w_a16, wb0_n, wb1_n);
                    sv_n = sr[cn];
                }
                acc[0] = mx_dot32_stream_bf16(wb0, wb1, sv, mx_has_nan32(wb0, wb1),
                                              mr + static_cast<uint64_t>(c) * 32ULL, m_a16, acc[0]);
                wb0 = wb0_n; wb1 = wb1_n; sv = sv_n;
            }
        }
    } else {
        constexpr uint32_t STEP_C     = 16u; // multiple of kMxLgW2 = 4
        constexpr uint32_t ROW_STRIDE = STEP_C * 4u;
        #pragma nounroll
        for (uint32_t c0 = 0u; c0 < nc; c0 += STEP_C) {
            const uint32_t blk_c  = (nc - c0 < STEP_C) ? (nc - c0) : STEP_C;
            const uint32_t blk_u4 = blk_c * 4u;
            const uint32_t tot_u4 = WIN * blk_u4;
            for (uint32_t idx = tid; idx < tot_u4; idx += 128u) {
                const uint32_t q   = idx / blk_u4;
                const uint32_t u4i = idx - q * blk_u4;
                const uint32_t pr  = s_pairs[q];
                s_buf[q * ROW_STRIDE + u4i] = bf_load8(
                    mid_in + static_cast<uint64_t>(pr) * I + static_cast<uint64_t>(c0 * 4u + u4i) * 8ULL, m_a16);
            }
            mx_lds_barrier();

            if (n_ok && li < blk_c) {
                uint4    wb0, wb1;
                mx_load_w32(wr + static_cast<uint64_t>(c0 + li) * 32ULL, w_a16, wb0, wb1);
                uint32_t s_u8 = sr[c0 + li];
                #pragma nounroll
                for (uint32_t c_loc = li; c_loc < blk_c; c_loc += kMxLgW2) {
                    const uint32_t c_loc_n = c_loc + kMxLgW2;
                    uint4    wb0_n{}, wb1_n{};
                    uint32_t s_n = 0u;
                    if (c_loc_n < blk_c) {
                        const uint32_t cn = c0 + c_loc_n;
                        mx_load_w32(wr + static_cast<uint64_t>(cn) * 32ULL, w_a16, wb0_n, wb1_n);
                        s_n = sr[cn];
                    }
                    const bool has_n = mx_has_nan32(wb0, wb1);
                    mx_dot32_win_u4<WIN, ROW_STRIDE>(wb0, wb1, s_u8, has_n, s_buf, c_loc, acc);
                    wb0 = wb0_n; wb1 = wb1_n; s_u8 = s_n;
                }
            }
            mx_lds_barrier();
        }
    }

    if (n_ok) {
        #pragma unroll
        for (uint32_t q = 0u; q < WIN; ++q) {
            const float tot = group4_sum(acc[q]);
            if (li == 0u) {
                y_pair[static_cast<uint64_t>(s_pairs[q]) * H + n] = f2bf_rne(tot);
            }
        }
    }
}

template <bool FAST_ALIGNED>
__global__ __launch_bounds__(128) void mx_moe_w2_union_kernel(const uint16_t* __restrict__ mid_in,
                                                                  const uint8_t* __restrict__  union_buf,
                                                                  const uint32_t* __restrict__ d_u_count,
                                                                  const uint8_t* __restrict__  w2,
                                                                  const uint8_t* __restrict__  s2,
                                                                  uint16_t* __restrict__       y_pair,
                                                                  MoeSimtParams                p) {
    const uint32_t u_cnt = (d_u_count != nullptr)
                         ? d_u_count[0]
                         : reinterpret_cast<const UnionTableHeader*>(union_buf)->u_count;
    if (blockIdx.x >= u_cnt) return;

    alignas(16) __shared__ uint4 s_buf[128]; // 2 KiB = 2 rows * 16 chunks * 4 uint4
    __shared__ uint32_t          s_pairs[2];
    __shared__ uint32_t          s_wcnt;

    const uint8_t* ent_base   = union_buf + (((p.flags & 64u) != 0u) ? sizeof(UnionTableHeader) : 0ULL);
    const UnionEntry* ent_ptr = reinterpret_cast<const UnionEntry*>(ent_base) + blockIdx.x;
    const uint32_t e          = ent_ptr->expert_id;
    const uint32_t rmask      = (p.num_rows >= 16u) ? 0xFFFFu : ((1u << p.num_rows) - 1u);
    uint32_t m_rem            = ent_ptr->row_mask & rmask;
    const uint32_t H          = p.hidden_size;
    const uint32_t I          = p.inter_size;
    if (m_rem == 0u || e >= p.num_experts || blockIdx.y * 32u >= H) return;

    const uint32_t tid   = threadIdx.x;
    const uint32_t sg    = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t li    = lane & 3u;
    const uint32_t n     = blockIdx.y * 32u + sg * 8u + (lane >> 2); // 128T = 4 waves = 32 rows/WG
    const bool     n_ok  = (n < H);
    const uint32_t nc    = I >> 5;
    const bool     m_a16 = ((p.flags & 4u) != 0u) && ((I & 7u) == 0u);
    const bool     w_a16 = ((p.flags & 8u) != 0u) && ((I & 31u) == 0u);

    const uint32_t n_cl  = n_ok ? n : (H - 1u);
    const uint64_t rn    = static_cast<uint64_t>(e) * H + n_cl;
    const uint8_t* __restrict__ wr = w2 + rn * (static_cast<uint64_t>(nc) * 32ULL);
    const uint8_t* __restrict__ sr = s2 + rn * nc;

    while (m_rem != 0u) {
        if (tid == 0u) {
            uint32_t rem = m_rem;
            uint32_t wc  = 0u;
            while (rem != 0u && wc < 2u) {
                const uint32_t m = static_cast<uint32_t>(__ffs(static_cast<int>(rem)) - 1);
                rem &= (rem - 1u);
                s_pairs[wc] = m * p.topk + static_cast<uint32_t>(ent_ptr->slot_for_row[m]);
                ++wc;
            }
            s_wcnt = wc;
        }
        if (m_rem != 0u) m_rem &= (m_rem - 1u);
        if (m_rem != 0u) m_rem &= (m_rem - 1u);
        mx_lds_barrier();

        if (s_wcnt == 1u) {
            mx_w2_union_win<1u, FAST_ALIGNED>(mid_in, wr, sr, y_pair, s_buf, s_pairs, tid, li, n, n_ok, H, I, nc, m_a16, w_a16);
        } else {
            mx_w2_union_win<2u, FAST_ALIGNED>(mid_in, wr, sr, y_pair, s_buf, s_pairs, tid, li, n, n_ok, H, I, nc, m_a16, w_a16);
        }
        if (m_rem != 0u) mx_lds_barrier();
    }
}

// ============================================================================
// 2b. Phase 6 Zero-Waste `union_r64` SIMT MXFP8 MoE (`R = 17..64`, HipGraph-Safe!)
//     - Consumes the compact `Union64Table` built by `moe_build_union64_kernel`
//       with `WIN = 1, 2, 4` (`4 KiB` LDS `s_buf[256]`, `PRIV = 0`, `g_inv = 0`),
//       strictly 0-bit-diff vs `R = 1` with exact `s==0` anti-FTZ & `s==255`/`0x7F` NaN guards!
// ============================================================================
struct MxUnion64Table {
    uint32_t u_count;
    uint32_t num_rows;
    uint32_t topk;
    uint32_t pad;
    uint32_t entries[128];
    uint32_t row_pair[512];
};
static_assert(sizeof(MxUnion64Table) == 2576u, "MxUnion64Table layout must match Union64Table");

template <uint32_t WIN, bool FAST_ALIGNED>
__device__ __forceinline__ void mx_w13_union64_win(const uint16_t* __restrict__ x,
                                                   const uint8_t* __restrict__  wg,
                                                   const uint8_t* __restrict__  wu,
                                                   const uint8_t* __restrict__  sgp,
                                                   const uint8_t* __restrict__  sup,
                                                   uint4* __restrict__          s_buf,
                                                   const uint32_t* __restrict__ s_rows,
                                                   uint32_t wcnt,
                                                   uint32_t tid,
                                                   uint32_t li,
                                                   uint32_t row_in_wg,
                                                   bool     r_ok,
                                                   uint32_t H,
                                                   uint32_t nc,
                                                   bool     x_a16_rt,
                                                   bool     w_a16_rt,
                                                   float    (&s_g)[16][4],
                                                   float    (&s_u)[16][4]) {
    const bool x_a16 = FAST_ALIGNED ? true : x_a16_rt;
    const bool w_a16 = FAST_ALIGNED ? true : w_a16_rt;

    float ag[WIN], au[WIN];
    #pragma unroll
    for (uint32_t q = 0u; q < WIN; ++q) { ag[q] = 0.0f; au[q] = 0.0f; }

    if constexpr (WIN == 1u) {
        if (r_ok && li < nc) {
            const uint16_t* __restrict__ xr = x + static_cast<uint64_t>(s_rows[0]) * H;
            uint4    wgb0, wgb1;
            mx_load_w32(wg + static_cast<uint64_t>(li) * 32ULL, w_a16, wgb0, wgb1);
            uint32_t sgv = sgp[li];
            #pragma nounroll
            for (uint32_t c = li; c < nc; c += kMxLgW13) {
                uint4 wub0, wub1;
                mx_load_w32(wu + static_cast<uint64_t>(c) * 32ULL, w_a16, wub0, wub1);
                const uint32_t suv = sup[c];
                const uint16_t* xp = xr + static_cast<uint64_t>(c) * 32ULL;
                ag[0] = mx_dot32_stream_bf16(wgb0, wgb1, sgv, mx_has_nan32(wgb0, wgb1), xp, x_a16, ag[0]);

                const uint32_t cn = c + kMxLgW13;
                if (cn < nc) {
                    mx_load_w32(wg + static_cast<uint64_t>(cn) * 32ULL, w_a16, wgb0, wgb1);
                    sgv = sgp[cn];
                }
                au[0] = mx_dot32_stream_bf16(wub0, wub1, suv, mx_has_nan32(wub0, wub1), xp, x_a16, au[0]);
            }
        }
    } else {
        constexpr uint32_t STEP_C     = 16u;
        constexpr uint32_t ROW_STRIDE = STEP_C * 4u;
        #pragma nounroll
        for (uint32_t c0 = 0u; c0 < nc; c0 += STEP_C) {
            const uint32_t blk_c  = (nc - c0 < STEP_C) ? (nc - c0) : STEP_C;
            const uint32_t blk_u4 = blk_c * 4u;
            const uint32_t tot_u4 = WIN * blk_u4;
            for (uint32_t idx = tid; idx < tot_u4; idx += 128u) {
                const uint32_t q   = idx / blk_u4;
                const uint32_t u4i = idx - q * blk_u4;
                const uint32_t m   = s_rows[q];
                s_buf[q * ROW_STRIDE + u4i] = bf_load8(
                    x + static_cast<uint64_t>(m) * H + static_cast<uint64_t>(c0 * 4u + u4i) * 8ULL, x_a16);
            }
            mx_lds_barrier();

            if (r_ok && li < blk_c) {
                uint4    wgb0, wgb1;
                mx_load_w32(wg + static_cast<uint64_t>(c0 + li) * 32ULL, w_a16, wgb0, wgb1);
                uint32_t sgv = sgp[c0 + li];
                #pragma nounroll
                for (uint32_t c_loc = li; c_loc < blk_c; c_loc += kMxLgW13) {
                    uint4 wub0, wub1;
                    mx_load_w32(wu + static_cast<uint64_t>(c0 + c_loc) * 32ULL, w_a16, wub0, wub1);
                    const uint32_t suv   = sup[c0 + c_loc];
                    const bool     nan_g = mx_has_nan32(wgb0, wgb1);
                    mx_dot32_win_u4<WIN, ROW_STRIDE>(wgb0, wgb1, sgv, nan_g, s_buf, c_loc, ag);
                    const uint32_t c_loc_n = c_loc + kMxLgW13;
                    if (c_loc_n < blk_c) {
                        const uint32_t cn = c0 + c_loc_n;
                        mx_load_w32(wg + static_cast<uint64_t>(cn) * 32ULL, w_a16, wgb0, wgb1);
                        sgv = sgp[cn];
                    }
                    const bool nan_u = mx_has_nan32(wub0, wub1);
                    mx_dot32_win_u4<WIN, ROW_STRIDE>(wub0, wub1, suv, nan_u, s_buf, c_loc, au);
                }
            }
            mx_lds_barrier();
        }
    }

    if (r_ok) {
        #pragma unroll
        for (uint32_t q = 0u; q < WIN; ++q) {
            const float g_tot = group8_sum(ag[q]);
            const float u_tot = group8_sum(au[q]);
            if (li == 0u && q < wcnt) {
                s_g[row_in_wg][q] = g_tot;
                s_u[row_in_wg][q] = u_tot;
            }
        }
    }
}

template <bool FAST_ALIGNED>
__global__ __launch_bounds__(128) void mx_moe_w13_situ_union64_kernel(const uint16_t* __restrict__       x,
                                                                      const float* __restrict__          expert_wts,
                                                                      const MxUnion64Table* __restrict__ tbl,
                                                                      const uint32_t* __restrict__       d_u_count,
                                                                      const uint8_t* __restrict__        w13,
                                                                      const uint8_t* __restrict__        s13,
                                                                      uint16_t* __restrict__             mid_out,
                                                                      MoeSimtParams                      p) {
    const uint32_t u_cnt = (d_u_count != nullptr) ? d_u_count[0] : tbl->u_count;
    if (blockIdx.x >= u_cnt) return;

    alignas(16) __shared__ uint4 s_buf[256]; // 4 KiB = 4 rows * 16 chunks * 4 uint4
    __shared__ uint32_t          s_rows[4];
    __shared__ uint32_t          s_pairs[4];
    __shared__ float             s_g[16][4]; // 256 B single-epilogue staging (1 copy of ink_situ_bf16!)
    __shared__ float             s_u[16][4]; // 256 B

    const uint32_t ent   = tbl->entries[blockIdx.x];
    const uint32_t e     = ent & 0xFFu;
    const uint32_t start = (ent >> 8) & 0x3FFu;
    const uint32_t len   = (ent >> 18) & 0x3FFu;
    const uint32_t H     = p.hidden_size;
    const uint32_t I     = p.inter_size;
    if (len == 0u || e >= p.num_experts || blockIdx.y * 16u >= I) return;

    const uint32_t tid       = threadIdx.x;
    const uint32_t sg        = tid >> 5;
    const uint32_t lane      = tid & 31u;
    const uint32_t li        = lane & 7u;
    const uint32_t row_in_wg = sg * 4u + (lane >> 3);
    const uint32_t r         = blockIdx.y * 16u + row_in_wg;
    const bool     r_ok      = (r < I);
    const uint32_t nc        = H >> 5;
    const bool     x_a16     = ((p.flags & 4u) != 0u) && ((H & 7u) == 0u);
    const bool     w_a16     = ((p.flags & 8u) != 0u) && ((H & 31u) == 0u);

    const uint32_t r_cl  = r_ok ? r : (I - 1u);
    const uint64_t rg    = static_cast<uint64_t>(e) * 2ULL * I + r_cl;
    const uint8_t* __restrict__ wg  = w13 + rg * (static_cast<uint64_t>(nc) * 32ULL);
    const uint8_t* __restrict__ wu  = w13 + (rg + I) * (static_cast<uint64_t>(nc) * 32ULL);
    const uint8_t* __restrict__ sgp = s13 + rg * nc;
    const uint8_t* __restrict__ sup = s13 + (rg + I) * nc;

    constexpr uint32_t kMaxWin = FAST_ALIGNED ? 4u : 2u;
    for (uint32_t p0 = 0u; p0 < len; p0 += kMaxWin) {
        const uint32_t rem  = len - p0;
        const uint32_t wcnt = (rem < kMaxWin) ? rem : kMaxWin;
        if (tid < 4u) {
            const uint32_t rp = tbl->row_pair[start + p0 + ((tid < wcnt) ? tid : 0u)];
            s_rows[tid]  = rp >> 16;
            s_pairs[tid] = rp & 0xFFFFu;
        }
        mx_lds_barrier();

        if (wcnt == 1u) {
            mx_w13_union64_win<1u, FAST_ALIGNED>(x, wg, wu, sgp, sup, s_buf, s_rows,
                                                 1u, tid, li, row_in_wg, r_ok, H, nc, x_a16, w_a16, s_g, s_u);
        } else if (wcnt == 2u || !FAST_ALIGNED) {
            mx_w13_union64_win<2u, FAST_ALIGNED>(x, wg, wu, sgp, sup, s_buf, s_rows,
                                                 wcnt, tid, li, row_in_wg, r_ok, H, nc, x_a16, w_a16, s_g, s_u);
        } else {
            mx_w13_union64_win<4u, FAST_ALIGNED>(x, wg, wu, sgp, sup, s_buf, s_rows,
                                                 wcnt, tid, li, row_in_wg, r_ok, H, nc, x_a16, w_a16, s_g, s_u);
        }
        if (r_ok && li == 0u) {
            #pragma nounroll
            for (uint32_t q = 0u; q < wcnt; ++q) {
                const uint64_t pi = s_pairs[q];
                mid_out[pi * I + r] = ink_situ_bf16(s_g[row_in_wg][q], s_u[row_in_wg][q],
                                                    expert_wts[pi], p.gate_cap, p.up_cap);
            }
        }
        if (p0 + kMaxWin < len) mx_lds_barrier();
    }
}

template <uint32_t WIN, bool FAST_ALIGNED>
__device__ __forceinline__ void mx_w2_union64_win(const uint16_t* __restrict__ mid_in,
                                                  const uint8_t* __restrict__  wr,
                                                  const uint8_t* __restrict__  sr,
                                                  uint16_t* __restrict__       y_pair,
                                                  uint4* __restrict__          s_buf,
                                                  const uint32_t* __restrict__ s_pairs,
                                                  uint32_t wcnt,
                                                  uint32_t tid,
                                                  uint32_t li,
                                                  uint32_t n,
                                                  bool     n_ok,
                                                  uint32_t H,
                                                  uint32_t I,
                                                  uint32_t nc,
                                                  bool     m_a16_rt,
                                                  bool     w_a16_rt) {
    const bool m_a16 = FAST_ALIGNED ? true : m_a16_rt;
    const bool w_a16 = FAST_ALIGNED ? true : w_a16_rt;

    float acc[WIN];
    #pragma unroll
    for (uint32_t q = 0u; q < WIN; ++q) acc[q] = 0.0f;

    if constexpr (WIN == 1u) {
        if (n_ok && li < nc) {
            const uint16_t* __restrict__ mr = mid_in + static_cast<uint64_t>(s_pairs[0]) * I;
            uint4    wb0, wb1;
            mx_load_w32(wr + static_cast<uint64_t>(li) * 32ULL, w_a16, wb0, wb1);
            uint32_t sv = sr[li];
            #pragma nounroll
            for (uint32_t c = li; c < nc; c += kMxLgW2) {
                const uint32_t cn = c + kMxLgW2;
                uint4    wb0_n{}, wb1_n{};
                uint32_t sv_n = 0u;
                if (cn < nc) {
                    mx_load_w32(wr + static_cast<uint64_t>(cn) * 32ULL, w_a16, wb0_n, wb1_n);
                    sv_n = sr[cn];
                }
                acc[0] = mx_dot32_stream_bf16(wb0, wb1, sv, mx_has_nan32(wb0, wb1),
                                              mr + static_cast<uint64_t>(c) * 32ULL, m_a16, acc[0]);
                wb0 = wb0_n; wb1 = wb1_n; sv = sv_n;
            }
        }
    } else {
        constexpr uint32_t STEP_C     = 16u;
        constexpr uint32_t ROW_STRIDE = STEP_C * 4u;
        #pragma nounroll
        for (uint32_t c0 = 0u; c0 < nc; c0 += STEP_C) {
            const uint32_t blk_c  = (nc - c0 < STEP_C) ? (nc - c0) : STEP_C;
            const uint32_t blk_u4 = blk_c * 4u;
            const uint32_t tot_u4 = WIN * blk_u4;
            for (uint32_t idx = tid; idx < tot_u4; idx += 128u) {
                const uint32_t q   = idx / blk_u4;
                const uint32_t u4i = idx - q * blk_u4;
                const uint32_t pr  = s_pairs[q];
                s_buf[q * ROW_STRIDE + u4i] = bf_load8(
                    mid_in + static_cast<uint64_t>(pr) * I + static_cast<uint64_t>(c0 * 4u + u4i) * 8ULL, m_a16);
            }
            mx_lds_barrier();

            if (n_ok && li < blk_c) {
                uint4    wb0, wb1;
                mx_load_w32(wr + static_cast<uint64_t>(c0 + li) * 32ULL, w_a16, wb0, wb1);
                uint32_t s_u8 = sr[c0 + li];
                #pragma nounroll
                for (uint32_t c_loc = li; c_loc < blk_c; c_loc += kMxLgW2) {
                    const uint32_t c_loc_n = c_loc + kMxLgW2;
                    uint4    wb0_n{}, wb1_n{};
                    uint32_t s_n = 0u;
                    if (c_loc_n < blk_c) {
                        const uint32_t cn = c0 + c_loc_n;
                        mx_load_w32(wr + static_cast<uint64_t>(cn) * 32ULL, w_a16, wb0_n, wb1_n);
                        s_n = sr[cn];
                    }
                    const bool has_n = mx_has_nan32(wb0, wb1);
                    mx_dot32_win_u4<WIN, ROW_STRIDE>(wb0, wb1, s_u8, has_n, s_buf, c_loc, acc);
                    wb0 = wb0_n; wb1 = wb1_n; s_u8 = s_n;
                }
            }
            mx_lds_barrier();
        }
    }

    if (n_ok) {
        #pragma unroll
        for (uint32_t q = 0u; q < WIN; ++q) {
            const float tot = group4_sum(acc[q]);
            if (li == 0u && q < wcnt) {
                y_pair[static_cast<uint64_t>(s_pairs[q]) * H + n] = f2bf_rne(tot);
            }
        }
    }
}

template <bool FAST_ALIGNED>
__global__ __launch_bounds__(128) void mx_moe_w2_union64_kernel(const uint16_t* __restrict__       mid_in,
                                                                const MxUnion64Table* __restrict__ tbl,
                                                                const uint32_t* __restrict__       d_u_count,
                                                                const uint8_t* __restrict__        w2,
                                                                const uint8_t* __restrict__        s2,
                                                                uint16_t* __restrict__             y_pair,
                                                                MoeSimtParams                      p) {
    const uint32_t u_cnt = (d_u_count != nullptr) ? d_u_count[0] : tbl->u_count;
    if (blockIdx.x >= u_cnt) return;

    alignas(16) __shared__ uint4 s_buf[256]; // 4 KiB = 4 rows * 16 chunks * 4 uint4
    __shared__ uint32_t          s_pairs[4];

    const uint32_t ent   = tbl->entries[blockIdx.x];
    const uint32_t e     = ent & 0xFFu;
    const uint32_t start = (ent >> 8) & 0x3FFu;
    const uint32_t len   = (ent >> 18) & 0x3FFu;
    const uint32_t H     = p.hidden_size;
    const uint32_t I     = p.inter_size;
    if (len == 0u || e >= p.num_experts || blockIdx.y * 32u >= H) return;

    const uint32_t tid   = threadIdx.x;
    const uint32_t sg    = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t li    = lane & 3u;
    const uint32_t n     = blockIdx.y * 32u + sg * 8u + (lane >> 2);
    const bool     n_ok  = (n < H);
    const uint32_t nc    = I >> 5;
    const bool     m_a16 = ((p.flags & 4u) != 0u) && ((I & 7u) == 0u);
    const bool     w_a16 = ((p.flags & 8u) != 0u) && ((I & 31u) == 0u);

    const uint32_t n_cl  = n_ok ? n : (H - 1u);
    const uint64_t rn    = static_cast<uint64_t>(e) * H + n_cl;
    const uint8_t* __restrict__ wr = w2 + rn * (static_cast<uint64_t>(nc) * 32ULL);
    const uint8_t* __restrict__ sr = s2 + rn * nc;

    constexpr uint32_t kMaxWin = FAST_ALIGNED ? 4u : 2u;
    for (uint32_t p0 = 0u; p0 < len; p0 += kMaxWin) {
        const uint32_t rem  = len - p0;
        const uint32_t wcnt = (rem < kMaxWin) ? rem : kMaxWin;
        if (tid < 4u) {
            const uint32_t rp = tbl->row_pair[start + p0 + ((tid < wcnt) ? tid : 0u)];
            s_pairs[tid] = rp & 0xFFFFu;
        }
        mx_lds_barrier();

        if (wcnt == 1u) {
            mx_w2_union64_win<1u, FAST_ALIGNED>(mid_in, wr, sr, y_pair, s_buf, s_pairs, 1u, tid, li, n, n_ok, H, I, nc, m_a16, w_a16);
        } else if (wcnt == 2u || !FAST_ALIGNED) {
            mx_w2_union64_win<2u, FAST_ALIGNED>(mid_in, wr, sr, y_pair, s_buf, s_pairs, wcnt, tid, li, n, n_ok, H, I, nc, m_a16, w_a16);
        } else {
            mx_w2_union64_win<4u, FAST_ALIGNED>(mid_in, wr, sr, y_pair, s_buf, s_pairs, wcnt, tid, li, n, n_ok, H, I, nc, m_a16, w_a16);
        }
        if (p0 + kMaxWin < len) mx_lds_barrier();
    }
}

// ============================================================================
// 3. Phase 5 Coalesced LDS-Staged `gfx1201` BF16 & FP8 WMMA MXFP8 MoE (`BM = 16/32/64/128`)
//    - Eliminates 16-way uncoalesced per-row W/scale loads (8x cache-line overfetch):
//      4 contiguous lanes cooperatively load 64 B (`4 x uint4`, `BK_W = 64`) per weight row
//      into 0-bank-conflict XOR-swizzled LDS tiles shared across all M-waves!
//    - `BM = 128` uses `4 M-waves x 4 N-waves` (512T, `M_TILES = 2`) -> ~96 VGPRs (down from 186!),
//      2 WGs/CU = 32 waves/CU, 4x weight reuse, 1 `uint4`/thread simultaneous gate+up load!
//    - Preserves exact MXFP8 `s == 0` anti-FTZ and `s == 255` / `0x7F` / `0xFF` NaN guards!
// ============================================================================
__device__ __forceinline__ uint4 mx_load_w_k64_u4(const uint8_t* __restrict__ w_base,
                                                  uint64_t row_idx, uint32_t K,
                                                  uint32_t k_blk, uint32_t c4, bool w_a16) {
    const uint32_t kc = k_blk + c4 * 16u;
    if (kc + 16u <= K) {
        return load_u4_bytes(w_base + row_idx * K + kc, w_a16);
    }
    return make_uint4(0u, 0u, 0u, 0u);
}

__device__ __forceinline__ uint16_t mx_load_s_k64_u16(const uint8_t* __restrict__ s_base,
                                                      uint64_t row_idx, uint32_t nb32,
                                                      uint32_t k_blk, bool s_even) {
    const uint32_t u0 = k_blk >> 5;
    const uint8_t* sr = s_base + row_idx * nb32;
    if (u0 + 2u <= nb32) {
        return load_u16_bytes(sr + u0, s_even);
    }
    if (u0 < nb32) {
        return static_cast<uint16_t>(sr[u0]);
    }
    return 0u;
}

// Phase 6: Cooperative BF16-LDS `gfx1201` WMMA MXFP8 MoE (`BM = 128`, 256T)
// - Eliminates 2x redundant MXFP8 decode + `s==0`/`s==255` branches inside the WMMA loop!
// - Exact 32 KiB double-buffered BF16 LDS (`2 WGs/CU = 16 waves/CU`), 0 bank conflicts,
//   ping-pong `xf0/xf1` (`<= 128 VGPRs`, `PRIV=0`, `g_inv=0`), dedicated `<FAST_K>` template!
template <bool FAST_K>
__global__ __launch_bounds__(256, 2)
void mx_moe_wmma_w13_situ_bm128_kernel(
    const uint16_t* __restrict__ mlp_in,
    const float* __restrict__    expert_wts,
    const int32_t* __restrict__  pairs,
    const uint2* __restrict__    tile_map,
    const uint32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__  w13,
    const uint8_t* __restrict__  s13,
    uint16_t* __restrict__       mid_sorted,
    uint32_t hidden_size,
    uint32_t inter_size,
    uint32_t topk,
    float    gate_cap,
    float    up_cap) {
    constexpr uint32_t BM         = 128u;
    constexpr uint32_t M_PER_WAVE = 64u;
    constexpr uint32_t M_TILES    = 4u;
    constexpr uint32_t X_STEP     = 64u;
    constexpr uint32_t X_ITERS    = 2u;

    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= d_num_tiles[0]) return;
    const uint32_t nb = blockIdx.x;
    const uint32_t n0 = nb * 64u;
    if (n0 >= inter_size) return;

    union SharedMxW13 {
        struct {
            alignas(16) uint4 s_x[2][128][4];  // 16,384 B
            alignas(16) uint4 s_wg[2][64][4];  //  8,192 B
            alignas(16) uint4 s_wu[2][64][4];  //  8,192 B
        } k;
        uint32_t s_tok[128];
        float    s_wt[128];
    };
    static_assert(sizeof(SharedMxW13) == 32768u, "SharedMxW13 must be exact 32 KiB for 2 WGs/CU");
    __shared__ SharedMxW13 sh;

    const uint2    tm   = tile_map[tile_idx];
    const uint32_t e    = tm.x & 0xFFFFu;
    const uint32_t rows = tm.x >> 16;
    const uint32_t s0   = tm.y;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t m_wave = wave >> 2;
    const uint32_t n_wave = wave & 3u;
    const uint32_t h_hlf  = lane >> 4;
    const uint32_t l_idx  = lane & 15u;

    if (tid < BM) {
        if (tid < rows) {
            const uint32_t pr = static_cast<uint32_t>(pairs[s0 + tid]);
            sh.s_tok[tid] = (topk == 8u) ? (pr >> 3) : (pr / topk);
        } else {
            sh.s_tok[tid] = 0u;
        }
    }
    mx_lds_barrier();

    const uint32_t nb32   = hidden_size >> 5;
    const uint64_t e_base = static_cast<uint64_t>(e) * 2ULL * inter_size;
    const bool     w_a16  = FAST_K || (((reinterpret_cast<uintptr_t>(w13) & 15ULL) == 0ULL) && ((hidden_size & 15u) == 0u));
    const bool     x_a16  = FAST_K || (((reinterpret_cast<uintptr_t>(mlp_in) & 15ULL) == 0ULL) && ((hidden_size & 7u) == 0u));

    const uint32_t ld_m0  = tid >> 2;
    const uint32_t ld_c4  = tid & 3u;
    const uint32_t ld_ck  = ld_c4 << 3;
    const uint32_t m_base = m_wave * M_PER_WAVE;

    const uint16_t* x_ptrs[X_ITERS];
    bool            x_ok[X_ITERS];
    #pragma unroll
    for (uint32_t q = 0u; q < X_ITERS; ++q) {
        const uint32_t m = ld_m0 + q * X_STEP;
        x_ok[q]   = (m < rows);
        x_ptrs[q] = x_ok[q] ? (mlp_in + static_cast<uint64_t>(sh.s_tok[m]) * hidden_size + ld_ck) : mlp_in;
    }
    mx_lds_barrier();

    const bool     w_is_u = (wave >= 4u);
    const uint32_t wr_loc = (tid & 127u) >> 1;
    const uint32_t wc2    = tid & 1u;
    const uint32_t wn_cl  = (n0 + wr_loc < inter_size) ? (n0 + wr_loc) : (inter_size - 1u);
    const uint64_t w_rg   = e_base + (w_is_u ? static_cast<uint64_t>(inter_size) : 0ULL) + wn_cl;
    const uint8_t* w_ptr  = w13 + w_rg * hidden_size + static_cast<uint64_t>(wc2) * 16ULL;
    const uint8_t* s_ptr  = s13 + w_rg * nb32;
    const uint32_t wr_sw  = (wr_loc >> 1) & 3u;

    auto fetch_x = [&](uint32_t k_cur, uint4 (&px)[X_ITERS]) {
        if constexpr (FAST_K) {
            #pragma unroll
            for (uint32_t q = 0u; q < X_ITERS; ++q) {
                px[q] = x_ok[q] ? *reinterpret_cast<const uint4*>(x_ptrs[q] + k_cur)
                                : make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            const bool k_ok = (k_cur + ld_ck < hidden_size);
            #pragma unroll
            for (uint32_t q = 0u; q < X_ITERS; ++q) {
                px[q] = (x_ok[q] && k_ok) ? bf_load8(x_ptrs[q] + k_cur, x_a16)
                                          : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto store_x = [&](const uint4 (&px)[X_ITERS], uint32_t wb) {
        #pragma unroll
        for (uint32_t q = 0u; q < X_ITERS; ++q) {
            const uint32_t m = ld_m0 + q * X_STEP;
            sh.k.s_x[wb][m][ld_c4 ^ ((m >> 1) & 3u)] = px[q];
        }
    };

    auto fetch_w = [&](uint32_t k_cur, uint4& pw, uint32_t& ps) {
        if constexpr (FAST_K) {
            pw = *reinterpret_cast<const uint4*>(w_ptr + k_cur);
            ps = static_cast<uint32_t>(s_ptr[k_cur >> 5]);
        } else {
            pw = mx_load_w_k64_u4(w13, w_rg, hidden_size, k_cur, wc2, w_a16);
            const uint32_t u0 = k_cur >> 5;
            ps = (u0 < nb32) ? static_cast<uint32_t>(s_ptr[u0]) : 0u;
        }
    };

    auto decode_store_w = [&](uint4 pw, uint32_t ps, uint32_t wb) {
        const uint4 bf0 = mx_decode8_to_u4_bf16(make_uint2(pw.x, pw.y), ps);
        const uint4 bf1 = mx_decode8_to_u4_bf16(make_uint2(pw.z, pw.w), ps);
        const uint32_t c0 = (wc2 * 2u + 0u) ^ wr_sw;
        const uint32_t c1 = (wc2 * 2u + 1u) ^ wr_sw;
        if (!w_is_u) {
            sh.k.s_wg[wb][wr_loc][c0] = bf0;
            sh.k.s_wg[wb][wr_loc][c1] = bf1;
        } else {
            sh.k.s_wu[wb][wr_loc][c0] = bf0;
            sh.k.s_wu[wb][wr_loc][c1] = bf1;
        }
    };

    const v8f32 z8 = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32 acc_g[M_TILES] = {z8, z8, z8, z8};
    v8f32 acc_u[M_TILES] = {z8, z8, z8, z8};

    const uint32_t w_row = n_wave * 16u + l_idx;
    const uint32_t w_rsh = (w_row >> 1) & 3u;
    const uint32_t mr0   = m_base +  0u + l_idx;
    const uint32_t mr1   = m_base + 16u + l_idx;
    const uint32_t mr2   = m_base + 32u + l_idx;
    const uint32_t mr3   = m_base + 48u + l_idx;
    const uint32_t x_sw  = (mr0 >> 1) & 3u;

    if (hidden_size > 0u) {
        uint4    px[X_ITERS];
        uint4    pw{};
        uint32_t ps = 0u;
        fetch_w(0u, pw, ps);
        fetch_x(0u, px);
        decode_store_w(pw, ps, 0u);
        store_x(px, 0u);
        mx_lds_barrier();

        uint32_t buf = 0u;
        for (uint32_t k_cur = 0u; k_cur < hidden_size; k_cur += 32u) {
            const uint32_t next_k   = k_cur + 32u;
            const uint32_t next_buf = buf ^ 1u;
            const bool     has_next = (next_k < hidden_size);

            if (has_next) {
                fetch_x(next_k, px);
                fetch_w(next_k, pw, ps);
            }

            #pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                const uint32_t kc  = ks * 2u + h_hlf;
                const v8bf16   wgf = mx_u4_to_v8bf16(sh.k.s_wg[buf][w_row][kc ^ w_rsh]);
                const v8bf16   wuf = mx_u4_to_v8bf16(sh.k.s_wu[buf][w_row][kc ^ w_rsh]);
                const uint32_t xc  = kc ^ x_sw;
                v8bf16 xf0 = mx_u4_to_v8bf16(sh.k.s_x[buf][mr0][xc]);
                v8bf16 xf1 = mx_u4_to_v8bf16(sh.k.s_x[buf][mr1][xc]);
                acc_g[0] = mx_wmma_bf16_16x16x16(wgf, xf0, acc_g[0]);
                acc_u[0] = mx_wmma_bf16_16x16x16(wuf, xf0, acc_u[0]);
                xf0 = mx_u4_to_v8bf16(sh.k.s_x[buf][mr2][xc]);
                acc_g[1] = mx_wmma_bf16_16x16x16(wgf, xf1, acc_g[1]);
                acc_u[1] = mx_wmma_bf16_16x16x16(wuf, xf1, acc_u[1]);
                xf1 = mx_u4_to_v8bf16(sh.k.s_x[buf][mr3][xc]);
                acc_g[2] = mx_wmma_bf16_16x16x16(wgf, xf0, acc_g[2]);
                acc_u[2] = mx_wmma_bf16_16x16x16(wuf, xf0, acc_u[2]);
                acc_g[3] = mx_wmma_bf16_16x16x16(wgf, xf1, acc_g[3]);
                acc_u[3] = mx_wmma_bf16_16x16x16(wuf, xf1, acc_u[3]);
            }

            if (has_next) {
                decode_store_w(pw, ps, next_buf);
                store_x(px, next_buf);
                mx_lds_barrier();
                buf = next_buf;
            }
        }
    }

    mx_lds_barrier();
    if (tid < BM) {
        sh.s_wt[tid] = (tid < rows) ? expert_wts[static_cast<uint32_t>(pairs[s0 + tid])] : 0.0f;
    }
    mx_lds_barrier();

    const float    inv_gcap = (gate_cap > 0.0f) ? (1.0f / gate_cap) : 0.0f;
    const float    inv_ucap = (up_cap > 0.0f) ? (1.0f / up_cap) : 0.0f;
    const uint32_t col0     = n0 + n_wave * 16u + h_hlf * 8u;
    if (col0 >= inter_size) return;

    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        const uint32_t m_loc = m_base + ms * 16u + l_idx;
        if (m_loc < rows) {
            const float wt = sh.s_wt[m_loc];
            uint16_t o[8];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                o[j] = mx_wmma_situ_bf16(acc_g[ms][j], acc_u[ms][j], wt,
                                         gate_cap, inv_gcap, up_cap, inv_ucap);
            }
            uint16_t* dst = mid_sorted + static_cast<uint64_t>(s0 + m_loc) * inter_size + col0;
            if (col0 + 8u <= inter_size && ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL)) {
                *reinterpret_cast<uint4*>(dst) = make_uint4(
                    static_cast<uint32_t>(o[0]) | (static_cast<uint32_t>(o[1]) << 16),
                    static_cast<uint32_t>(o[2]) | (static_cast<uint32_t>(o[3]) << 16),
                    static_cast<uint32_t>(o[4]) | (static_cast<uint32_t>(o[5]) << 16),
                    static_cast<uint32_t>(o[6]) | (static_cast<uint32_t>(o[7]) << 16));
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    if (col0 + j < inter_size) dst[j] = o[j];
                }
            }
        }
    }
}

template <bool FAST_K>
__global__ __launch_bounds__(256, 2)
void mx_moe_wmma_w2_scatter_bm128_kernel(
    const uint16_t* __restrict__ mid_sorted,
    const int32_t* __restrict__  pairs,
    const uint2* __restrict__    tile_map,
    const uint32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__  w2,
    const uint8_t* __restrict__  s2,
    uint16_t* __restrict__       y_pair,
    uint32_t hidden_size,
    uint32_t inter_size) {
    constexpr uint32_t BM         = 128u;
    constexpr uint32_t BN         = 128u;
    constexpr uint32_t M_PER_WAVE = 64u;
    constexpr uint32_t M_TILES    = 4u;
    constexpr uint32_t N_TILES    = 2u;
    constexpr uint32_t M_STEP     = 64u;
    constexpr uint32_t M_ITERS    = 2u;

    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= d_num_tiles[0]) return;
    const uint32_t nb = blockIdx.x;
    const uint32_t n0 = nb * BN;
    if (n0 >= hidden_size) return;

    union SharedMxW2 {
        struct {
            alignas(16) uint4 s_m[2][128][4];  // 16,384 B
            alignas(16) uint4 s_w[2][128][4];  // 16,384 B
        } k;
        uint32_t s_pair[128];
    };
    static_assert(sizeof(SharedMxW2) == 32768u, "SharedMxW2 must be exact 32 KiB for 2 WGs/CU");
    __shared__ SharedMxW2 sh;

    const uint2    tm   = tile_map[tile_idx];
    const uint32_t e    = tm.x & 0xFFFFu;
    const uint32_t rows = tm.x >> 16;
    const uint32_t s0   = tm.y;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t m_wave = wave >> 2;
    const uint32_t n_wave = wave & 3u;
    const uint32_t h_hlf  = lane >> 4;
    const uint32_t l_idx  = lane & 15u;

    const uint32_t nb32   = inter_size >> 5;
    const uint64_t e_base = static_cast<uint64_t>(e) * hidden_size;
    const bool     w_a16  = FAST_K || (((reinterpret_cast<uintptr_t>(w2) & 15ULL) == 0ULL) && ((inter_size & 15u) == 0u));
    const bool     m_a16  = FAST_K || (((reinterpret_cast<uintptr_t>(mid_sorted) & 15ULL) == 0ULL) && ((inter_size & 7u) == 0u));

    const uint32_t ld_m0  = tid >> 2;
    const uint32_t ld_c4  = tid & 3u;
    const uint32_t ld_ck  = ld_c4 << 3;
    const uint32_t m_base = m_wave * M_PER_WAVE;

    const uint32_t wr_loc = tid >> 1;
    const uint32_t wc2    = tid & 1u;
    const uint32_t wn_cl  = (n0 + wr_loc < hidden_size) ? (n0 + wr_loc) : (hidden_size - 1u);
    const uint64_t w_rg   = e_base + wn_cl;
    const uint8_t* w_ptr  = w2 + w_rg * inter_size + static_cast<uint64_t>(wc2) * 16ULL;
    const uint8_t* s_ptr  = s2 + w_rg * nb32;
    const uint32_t wr_sw  = (wr_loc >> 1) & 3u;

    const uint16_t* m_ptrs[M_ITERS];
    bool            m_ok[M_ITERS];
    #pragma unroll
    for (uint32_t q = 0u; q < M_ITERS; ++q) {
        const uint32_t m = ld_m0 + q * M_STEP;
        m_ok[q]   = (m < rows);
        m_ptrs[q] = m_ok[q] ? (mid_sorted + static_cast<uint64_t>(s0 + m) * inter_size + ld_ck) : mid_sorted;
    }

    auto fetch_m = [&](uint32_t k_cur, uint4 (&pm)[M_ITERS]) {
        if constexpr (FAST_K) {
            #pragma unroll
            for (uint32_t q = 0u; q < M_ITERS; ++q) {
                pm[q] = m_ok[q] ? *reinterpret_cast<const uint4*>(m_ptrs[q] + k_cur)
                                : make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            const bool k_ok = (k_cur + ld_ck < inter_size);
            #pragma unroll
            for (uint32_t q = 0u; q < M_ITERS; ++q) {
                pm[q] = (m_ok[q] && k_ok) ? bf_load8(m_ptrs[q] + k_cur, m_a16)
                                          : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto store_m = [&](const uint4 (&pm)[M_ITERS], uint32_t wb) {
        #pragma unroll
        for (uint32_t q = 0u; q < M_ITERS; ++q) {
            const uint32_t m = ld_m0 + q * M_STEP;
            sh.k.s_m[wb][m][ld_c4 ^ ((m >> 1) & 3u)] = pm[q];
        }
    };

    auto fetch_w = [&](uint32_t k_cur, uint4& pw, uint32_t& ps) {
        if constexpr (FAST_K) {
            pw = *reinterpret_cast<const uint4*>(w_ptr + k_cur);
            ps = static_cast<uint32_t>(s_ptr[k_cur >> 5]);
        } else {
            pw = mx_load_w_k64_u4(w2, w_rg, inter_size, k_cur, wc2, w_a16);
            const uint32_t u0 = k_cur >> 5;
            ps = (u0 < nb32) ? static_cast<uint32_t>(s_ptr[u0]) : 0u;
        }
    };

    auto decode_store_w = [&](uint4 pw, uint32_t ps, uint32_t wb) {
        sh.k.s_w[wb][wr_loc][(wc2 * 2u + 0u) ^ wr_sw] = mx_decode8_to_u4_bf16(make_uint2(pw.x, pw.y), ps);
        sh.k.s_w[wb][wr_loc][(wc2 * 2u + 1u) ^ wr_sw] = mx_decode8_to_u4_bf16(make_uint2(pw.z, pw.w), ps);
    };

    const v8f32 z8 = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32 acc[N_TILES][M_TILES];
    #pragma unroll
    for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
        #pragma unroll
        for (uint32_t ms = 0u; ms < M_TILES; ++ms) acc[nt][ms] = z8;
    }

    const uint32_t w_row0 = n_wave * 16u + l_idx;
    const uint32_t w_row1 = 64u + w_row0;
    const uint32_t w_rsh  = (w_row0 >> 1) & 3u;
    const uint32_t mr0    = m_base +  0u + l_idx;
    const uint32_t mr1    = m_base + 16u + l_idx;
    const uint32_t mr2    = m_base + 32u + l_idx;
    const uint32_t mr3    = m_base + 48u + l_idx;
    const uint32_t m_sw   = (mr0 >> 1) & 3u;

    if (inter_size > 0u) {
        uint4    pm[M_ITERS];
        uint4    pw{};
        uint32_t ps = 0u;
        fetch_w(0u, pw, ps);
        fetch_m(0u, pm);
        decode_store_w(pw, ps, 0u);
        store_m(pm, 0u);
        mx_lds_barrier();

        uint32_t buf = 0u;
        for (uint32_t k_cur = 0u; k_cur < inter_size; k_cur += 32u) {
            const uint32_t next_k   = k_cur + 32u;
            const uint32_t next_buf = buf ^ 1u;
            const bool     has_next = (next_k < inter_size);

            if (has_next) {
                fetch_m(next_k, pm);
                fetch_w(next_k, pw, ps);
            }

            #pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                const uint32_t kc  = ks * 2u + h_hlf;
                const v8bf16   wf0 = mx_u4_to_v8bf16(sh.k.s_w[buf][w_row0][kc ^ w_rsh]);
                const v8bf16   wf1 = mx_u4_to_v8bf16(sh.k.s_w[buf][w_row1][kc ^ w_rsh]);
                const uint32_t mc  = kc ^ m_sw;
                v8bf16 mf0 = mx_u4_to_v8bf16(sh.k.s_m[buf][mr0][mc]);
                v8bf16 mf1 = mx_u4_to_v8bf16(sh.k.s_m[buf][mr1][mc]);
                acc[0][0] = mx_wmma_bf16_16x16x16(wf0, mf0, acc[0][0]);
                acc[1][0] = mx_wmma_bf16_16x16x16(wf1, mf0, acc[1][0]);
                mf0 = mx_u4_to_v8bf16(sh.k.s_m[buf][mr2][mc]);
                acc[0][1] = mx_wmma_bf16_16x16x16(wf0, mf1, acc[0][1]);
                acc[1][1] = mx_wmma_bf16_16x16x16(wf1, mf1, acc[1][1]);
                mf1 = mx_u4_to_v8bf16(sh.k.s_m[buf][mr3][mc]);
                acc[0][2] = mx_wmma_bf16_16x16x16(wf0, mf0, acc[0][2]);
                acc[1][2] = mx_wmma_bf16_16x16x16(wf1, mf0, acc[1][2]);
                acc[0][3] = mx_wmma_bf16_16x16x16(wf0, mf1, acc[0][3]);
                acc[1][3] = mx_wmma_bf16_16x16x16(wf1, mf1, acc[1][3]);
            }

            if (has_next) {
                decode_store_w(pw, ps, next_buf);
                store_m(pm, next_buf);
                mx_lds_barrier();
                buf = next_buf;
            }
        }
    }

    mx_lds_barrier();
    if (tid < BM) {
        sh.s_pair[tid] = (tid < rows) ? static_cast<uint32_t>(pairs[s0 + tid]) : 0u;
    }
    mx_lds_barrier();

    #pragma unroll
    for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
        const uint32_t col0 = n0 + nt * 64u + n_wave * 16u + h_hlf * 8u;
        if (col0 >= hidden_size) continue;
        #pragma unroll
        for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
            const uint32_t m_loc = m_base + ms * 16u + l_idx;
            if (m_loc < rows) {
                uint16_t* dst = y_pair + static_cast<uint64_t>(sh.s_pair[m_loc]) * hidden_size + col0;
                if (col0 + 8u <= hidden_size && ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL)) {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(
                        mx_bf_pack2_fast(acc[nt][ms][0], acc[nt][ms][1]),
                        mx_bf_pack2_fast(acc[nt][ms][2], acc[nt][ms][3]),
                        mx_bf_pack2_fast(acc[nt][ms][4], acc[nt][ms][5]),
                        mx_bf_pack2_fast(acc[nt][ms][6], acc[nt][ms][7]));
                } else {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        if (col0 + j < hidden_size) dst[j] = mx_f2bf_rne_fast(acc[nt][ms][j]);
                    }
                }
            }
        }
    }
}

template <uint32_t BM, bool FAST_K>
__global__ __launch_bounds__(128)
void mx_moe_wmma_w13_situ_coalesced_kernel(
    const uint16_t* __restrict__ mlp_in,
    const float* __restrict__    expert_wts,
    const int32_t* __restrict__  pairs,
    const uint2* __restrict__    tile_map,
    const uint32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__  w13,
    const uint8_t* __restrict__  s13,
    uint16_t* __restrict__       mid_sorted,
    uint32_t hidden_size,
    uint32_t inter_size,
    uint32_t topk,
    float    gate_cap,
    float    up_cap) {
    static_assert(BM == 16u || BM == 32u || BM == 64u, "BM must be 16, 32, or 64 (128 uses bm128)");
    constexpr uint32_t NTHREADS = 128u;
    constexpr uint32_t M_TILES  = BM / 16u;
    constexpr uint32_t X_STEP   = NTHREADS / 4u;
    constexpr uint32_t X_ITERS  = (BM + X_STEP - 1u) / X_STEP;

    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= d_num_tiles[0]) return;
    const uint32_t nb = blockIdx.x;
    const uint32_t n0 = nb * 64u;
    if (n0 >= inter_size) return;

    alignas(16) __shared__ uint4   s_x[2][BM][4];
    alignas(16) __shared__ uint4   s_wg[2][64][2];
    alignas(16) __shared__ uint4   s_wu[2][64][2];
    alignas(4)  __shared__ uint8_t s_sg[2][64];
    alignas(4)  __shared__ uint8_t s_su[2][64];
    __shared__ uint32_t            s_tok[BM];
    __shared__ float               s_wt[BM];

    const uint2    tm   = tile_map[tile_idx];
    const uint32_t e    = tm.x & 0xFFFFu;
    const uint32_t rows = tm.x >> 16;
    const uint32_t s0   = tm.y;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t n_wave = wave & 3u;
    const uint32_t h_hlf  = lane >> 4;
    const uint32_t l_idx  = lane & 15u;

    if (tid < BM) {
        if (tid < rows) {
            const uint32_t pr = static_cast<uint32_t>(pairs[s0 + tid]);
            s_tok[tid] = (topk == 8u) ? (pr >> 3) : (pr / topk);
            s_wt[tid]  = expert_wts[pr];
        } else {
            s_tok[tid] = 0u;
            s_wt[tid]  = 0.0f;
        }
    }
    mx_lds_barrier();

    const uint32_t nb32   = hidden_size >> 5;
    const uint64_t e_base = static_cast<uint64_t>(e) * 2ULL * inter_size;
    const bool     w_a16  = FAST_K || (((reinterpret_cast<uintptr_t>(w13) & 15ULL) == 0ULL) && ((hidden_size & 15u) == 0u));
    const bool     x_a16  = FAST_K || (((reinterpret_cast<uintptr_t>(mlp_in) & 15ULL) == 0ULL) && ((hidden_size & 7u) == 0u));

    const uint32_t ld_m0  = tid >> 2;
    const uint32_t ld_c4  = tid & 3u;
    const uint32_t ld_ck  = ld_c4 << 3;

    const uint16_t* x_ptrs[X_ITERS];
    bool            x_ok[X_ITERS];
    #pragma unroll
    for (uint32_t q = 0u; q < X_ITERS; ++q) {
        const uint32_t m = ld_m0 + q * X_STEP;
        x_ok[q]   = (m < rows) && (m < BM);
        x_ptrs[q] = x_ok[q] ? (mlp_in + static_cast<uint64_t>(s_tok[m]) * hidden_size + ld_ck) : mlp_in;
    }

    const uint32_t wr_loc = tid >> 1;
    const uint32_t wc2    = tid & 1u;
    const uint32_t wn_cl  = (n0 + wr_loc < inter_size) ? (n0 + wr_loc) : (inter_size - 1u);
    const uint64_t wg_rg  = e_base + wn_cl;
    const uint64_t wu_rg  = e_base + static_cast<uint64_t>(inter_size) + wn_cl;

    const bool     s_is_u = (tid >= 64u);
    const uint32_t sr_loc = tid & 63u;
    const uint32_t sn_cl  = (n0 + sr_loc < inter_size) ? (n0 + sr_loc) : (inter_size - 1u);
    const uint64_t s_rg   = e_base + (s_is_u ? static_cast<uint64_t>(inter_size) : 0ULL) + sn_cl;

    const uint8_t* wg_ptr = w13 + wg_rg * hidden_size + static_cast<uint64_t>(wc2) * 16ULL;
    const uint8_t* wu_ptr = w13 + wu_rg * hidden_size + static_cast<uint64_t>(wc2) * 16ULL;
    const uint8_t* s_ptr  = s13 + s_rg * nb32;

    auto store_x_k32 = [&](const uint4 (&px)[X_ITERS], uint32_t buf) {
        #pragma unroll
        for (uint32_t q = 0u; q < X_ITERS; ++q) {
            const uint32_t m = ld_m0 + q * X_STEP;
            if (m < BM) {
                s_x[buf][m][ld_c4 ^ ((m >> 1) & 3u)] = px[q];
            }
        }
    };

    auto store_w_k32 = [&](uint4 pw0, uint4 pw1, uint8_t ps, uint32_t wb) {
        const uint32_t c_sw = wc2 ^ ((wr_loc >> 2) & 1u);
        s_wg[wb][wr_loc][c_sw] = pw0;
        s_wu[wb][wr_loc][c_sw] = pw1;
        if (!s_is_u) s_sg[wb][sr_loc] = ps;
        else         s_su[wb][sr_loc] = ps;
    };

    const v8f32 z8 = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32 acc_g[M_TILES], acc_u[M_TILES];
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        acc_g[ms] = z8;
        acc_u[ms] = z8;
    }

    auto fetch_x = [&](uint32_t k_cur, uint4 (&px)[X_ITERS]) {
        if constexpr (FAST_K) {
            #pragma unroll
            for (uint32_t q = 0u; q < X_ITERS; ++q) {
                px[q] = x_ok[q] ? *reinterpret_cast<const uint4*>(x_ptrs[q] + k_cur)
                                : make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            const bool k_ok = (k_cur + ld_ck < hidden_size);
            #pragma unroll
            for (uint32_t q = 0u; q < X_ITERS; ++q) {
                px[q] = (x_ok[q] && k_ok) ? bf_load8(x_ptrs[q] + k_cur, x_a16)
                                          : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto fetch_w = [&](uint32_t k_cur, uint4& pw0, uint4& pw1, uint8_t& ps) {
        if constexpr (FAST_K) {
            pw0 = *reinterpret_cast<const uint4*>(wg_ptr + k_cur);
            pw1 = *reinterpret_cast<const uint4*>(wu_ptr + k_cur);
            ps  = s_ptr[k_cur >> 5];
        } else {
            pw0 = mx_load_w_k64_u4(w13, wg_rg, hidden_size, k_cur, wc2, w_a16);
            pw1 = mx_load_w_k64_u4(w13, wu_rg, hidden_size, k_cur, wc2, w_a16);
            const uint32_t u0 = k_cur >> 5;
            ps = (u0 < nb32) ? s_ptr[u0] : 0u;
        }
    };

    if (hidden_size > 0u) {
        uint4   px[X_ITERS];
        uint4   pw0{}, pw1{};
        uint8_t ps = 0u;
        fetch_w(0u, pw0, pw1, ps);
        fetch_x(0u, px);
        store_w_k32(pw0, pw1, ps, 0u);
        store_x_k32(px, 0u);
        mx_lds_barrier();

        uint32_t buf = 0u;
        const uint32_t w_row = n_wave * 16u + l_idx;
        const uint32_t w_rsh = (w_row >> 2) & 1u;

        for (uint32_t k_cur = 0u; k_cur < hidden_size; k_cur += 32u) {
            const uint32_t next_k   = k_cur + 32u;
            const uint32_t next_buf = buf ^ 1u;
            const bool     has_next = (next_k < hidden_size);

            if (has_next) {
                fetch_x(next_k, px);
                fetch_w(next_k, pw0, pw1, ps);
            }

            const uint32_t sg = s_sg[buf][w_row];
            const uint32_t su = s_su[buf][w_row];
            #pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                v8bf16 xf[M_TILES];
                #pragma unroll
                for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                    const uint32_t mr = ms * 16u + l_idx;
                    xf[ms] = mx_u4_to_v8bf16(s_x[buf][mr][(ks * 2u + h_hlf) ^ ((mr >> 1) & 3u)]);
                }
                const uint32_t c_swiz = ks ^ w_rsh;
                const uint2    wg_u2  = reinterpret_cast<const uint2*>(&s_wg[buf][w_row][c_swiz])[h_hlf];
                const uint2    wu_u2  = reinterpret_cast<const uint2*>(&s_wu[buf][w_row][c_swiz])[h_hlf];
                const v8bf16   wgf    = mx_u4_to_v8bf16(mx_decode8_to_u4_bf16(wg_u2, sg));
                const v8bf16   wuf    = mx_u4_to_v8bf16(mx_decode8_to_u4_bf16(wu_u2, su));
                #pragma unroll
                for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                    acc_g[ms] = mx_wmma_bf16_16x16x16(wgf, xf[ms], acc_g[ms]);
                    acc_u[ms] = mx_wmma_bf16_16x16x16(wuf, xf[ms], acc_u[ms]);
                }
            }

            if (has_next) {
                store_x_k32(px, next_buf);
                store_w_k32(pw0, pw1, ps, next_buf);
                mx_lds_barrier();
                buf = next_buf;
            }
        }
    }

    const float    inv_gcap = (gate_cap > 0.0f) ? (1.0f / gate_cap) : 0.0f;
    const float    inv_ucap = (up_cap > 0.0f) ? (1.0f / up_cap) : 0.0f;
    const uint32_t col0     = n0 + n_wave * 16u + h_hlf * 8u;
    if (col0 >= inter_size) return;

    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        const uint32_t m_loc = ms * 16u + l_idx;
        if (m_loc < rows) {
            const float wt = s_wt[m_loc];
            uint16_t o[8];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                o[j] = mx_wmma_situ_bf16(acc_g[ms][j], acc_u[ms][j], wt,
                                         gate_cap, inv_gcap, up_cap, inv_ucap);
            }
            uint16_t* dst = mid_sorted + static_cast<uint64_t>(s0 + m_loc) * inter_size + col0;
            if (col0 + 8u <= inter_size && ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL)) {
                *reinterpret_cast<uint4*>(dst) = make_uint4(
                    static_cast<uint32_t>(o[0]) | (static_cast<uint32_t>(o[1]) << 16),
                    static_cast<uint32_t>(o[2]) | (static_cast<uint32_t>(o[3]) << 16),
                    static_cast<uint32_t>(o[4]) | (static_cast<uint32_t>(o[5]) << 16),
                    static_cast<uint32_t>(o[6]) | (static_cast<uint32_t>(o[7]) << 16));
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    if (col0 + j < inter_size) dst[j] = o[j];
                }
            }
        }
    }
}

template <uint32_t BM, bool FAST_K>
__global__ __launch_bounds__(128)
void mx_moe_wmma_w2_scatter_coalesced_kernel(
    const uint16_t* __restrict__ mid_sorted,
    const int32_t* __restrict__  pairs,
    const uint2* __restrict__    tile_map,
    const uint32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__  w2,
    const uint8_t* __restrict__  s2,
    uint16_t* __restrict__       y_pair,
    uint32_t hidden_size,
    uint32_t inter_size) {
    static_assert(BM == 16u || BM == 32u || BM == 64u, "BM must be 16, 32, or 64 (128 uses bm128)");
    constexpr uint32_t BN       = 64u;
    constexpr uint32_t NTHREADS = 128u;
    constexpr uint32_t M_TILES  = BM / 16u;
    constexpr uint32_t M_STEP   = NTHREADS / 4u;
    constexpr uint32_t M_ITERS  = (BM + M_STEP - 1u) / M_STEP;

    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= d_num_tiles[0]) return;
    const uint32_t nb = blockIdx.x;
    const uint32_t n0 = nb * BN;
    if (n0 >= hidden_size) return;

    alignas(16) __shared__ uint4   s_m[2][BM][4];
    alignas(16) __shared__ uint4   s_w[2][BN][2];
    alignas(4)  __shared__ uint8_t s_s[2][BN];
    __shared__ uint32_t            s_pair[BM];

    const uint2    tm   = tile_map[tile_idx];
    const uint32_t e    = tm.x & 0xFFFFu;
    const uint32_t rows = tm.x >> 16;
    const uint32_t s0   = tm.y;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t n_wave = wave & 3u;
    const uint32_t h_hlf  = lane >> 4;
    const uint32_t l_idx  = lane & 15u;

    if (tid < BM) {
        s_pair[tid] = (tid < rows) ? static_cast<uint32_t>(pairs[s0 + tid]) : 0u;
    }
    mx_lds_barrier();

    const uint32_t nb32   = inter_size >> 5;
    const uint64_t e_base = static_cast<uint64_t>(e) * hidden_size;
    const bool     w_a16  = FAST_K || (((reinterpret_cast<uintptr_t>(w2) & 15ULL) == 0ULL) && ((inter_size & 15u) == 0u));
    const bool     m_a16  = FAST_K || (((reinterpret_cast<uintptr_t>(mid_sorted) & 15ULL) == 0ULL) && ((inter_size & 7u) == 0u));

    const uint32_t ld_m0  = tid >> 2;
    const uint32_t ld_c4  = tid & 3u;
    const uint32_t ld_ck  = ld_c4 << 3;

    const uint32_t wr_loc = tid >> 1;
    const uint32_t wc2    = tid & 1u;
    const uint32_t wn_cl  = (n0 + wr_loc < hidden_size) ? (n0 + wr_loc) : (hidden_size - 1u);
    const uint64_t w_rg   = e_base + wn_cl;
    const uint32_t sn_cl  = (n0 + tid < hidden_size) ? (n0 + tid) : (hidden_size - 1u);
    const uint64_t s_rg   = e_base + sn_cl;

    const uint8_t* w_ptr = w2 + w_rg * inter_size + static_cast<uint64_t>(wc2) * 16ULL;
    const uint8_t* s_ptr = s2 + s_rg * nb32;
    const uint16_t* m_ptrs[M_ITERS];
    bool            m_ok[M_ITERS];
    #pragma unroll
    for (uint32_t q = 0u; q < M_ITERS; ++q) {
        const uint32_t m = ld_m0 + q * M_STEP;
        m_ok[q]   = (m < rows) && (m < BM);
        m_ptrs[q] = m_ok[q] ? (mid_sorted + static_cast<uint64_t>(s0 + m) * inter_size + ld_ck) : mid_sorted;
    }

    auto store_m_k32 = [&](const uint4 (&pm)[M_ITERS], uint32_t buf) {
        #pragma unroll
        for (uint32_t q = 0u; q < M_ITERS; ++q) {
            const uint32_t m = ld_m0 + q * M_STEP;
            if (m < BM) {
                s_m[buf][m][ld_c4 ^ ((m >> 1) & 3u)] = pm[q];
            }
        }
    };

    auto store_w_k32 = [&](uint4 pw, uint8_t ps, uint32_t wb) {
        s_w[wb][wr_loc][wc2 ^ ((wr_loc >> 2) & 1u)] = pw;
        if (wave < 2u) {
            s_s[wb][tid] = ps;
        }
    };

    const v8f32 z8 = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32 acc[M_TILES];
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) acc[ms] = z8;

    auto fetch_m = [&](uint32_t k_cur, uint4 (&pm)[M_ITERS]) {
        if constexpr (FAST_K) {
            #pragma unroll
            for (uint32_t q = 0u; q < M_ITERS; ++q) {
                pm[q] = m_ok[q] ? *reinterpret_cast<const uint4*>(m_ptrs[q] + k_cur)
                                : make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            const bool k_ok = (k_cur + ld_ck < inter_size);
            #pragma unroll
            for (uint32_t q = 0u; q < M_ITERS; ++q) {
                pm[q] = (m_ok[q] && k_ok) ? bf_load8(m_ptrs[q] + k_cur, m_a16)
                                          : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto fetch_w = [&](uint32_t k_cur, uint4& pw, uint8_t& ps) {
        if constexpr (FAST_K) {
            pw = *reinterpret_cast<const uint4*>(w_ptr + k_cur);
            if (wave < 2u) ps = s_ptr[k_cur >> 5];
        } else {
            pw = mx_load_w_k64_u4(w2, w_rg, inter_size, k_cur, wc2, w_a16);
            if (wave < 2u) {
                const uint32_t u0 = k_cur >> 5;
                ps = (u0 < nb32) ? s_ptr[u0] : 0u;
            }
        }
    };

    if (inter_size > 0u) {
        uint4   pm[M_ITERS];
        uint4   pw{};
        uint8_t ps = 0u;
        fetch_w(0u, pw, ps);
        fetch_m(0u, pm);
        store_w_k32(pw, ps, 0u);
        store_m_k32(pm, 0u);
        mx_lds_barrier();

        uint32_t buf = 0u;
        const uint32_t w_row0 = n_wave * 16u + l_idx;
        const uint32_t w_rsh  = (w_row0 >> 2) & 1u;

        for (uint32_t k_cur = 0u; k_cur < inter_size; k_cur += 32u) {
            const uint32_t next_k   = k_cur + 32u;
            const uint32_t next_buf = buf ^ 1u;
            const bool     has_next = (next_k < inter_size);

            if (has_next) {
                fetch_m(next_k, pm);
                fetch_w(next_k, pw, ps);
            }

            const uint32_t sw = s_s[buf][w_row0];
            #pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                v8bf16 mf[M_TILES];
                #pragma unroll
                for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                    const uint32_t mr = ms * 16u + l_idx;
                    mf[ms] = mx_u4_to_v8bf16(s_m[buf][mr][(ks * 2u + h_hlf) ^ ((mr >> 1) & 3u)]);
                }
                const uint32_t c_swiz = ks ^ w_rsh;
                const uint2    w_u2   = reinterpret_cast<const uint2*>(&s_w[buf][w_row0][c_swiz])[h_hlf];
                const v8bf16   wf     = mx_u4_to_v8bf16(mx_decode8_to_u4_bf16(w_u2, sw));
                #pragma unroll
                for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                    acc[ms] = mx_wmma_bf16_16x16x16(wf, mf[ms], acc[ms]);
                }
            }

            if (has_next) {
                store_m_k32(pm, next_buf);
                store_w_k32(pw, ps, next_buf);
                mx_lds_barrier();
                buf = next_buf;
            }
        }
    }

    const uint32_t col0 = n0 + n_wave * 16u + h_hlf * 8u;
    if (col0 >= hidden_size) return;
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        const uint32_t m_loc = ms * 16u + l_idx;
        if (m_loc < rows) {
            uint16_t* dst = y_pair + static_cast<uint64_t>(s_pair[m_loc]) * hidden_size + col0;
            if (col0 + 8u <= hidden_size && ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL)) {
                *reinterpret_cast<uint4*>(dst) = make_uint4(
                    mx_bf_pack2_fast(acc[ms][0], acc[ms][1]),
                    mx_bf_pack2_fast(acc[ms][2], acc[ms][3]),
                    mx_bf_pack2_fast(acc[ms][4], acc[ms][5]),
                    mx_bf_pack2_fast(acc[ms][6], acc[ms][7]));
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    if (col0 + j < hidden_size) dst[j] = mx_f2bf_rne_fast(acc[ms][j]);
                }
            }
        }
    }
}

// ============================================================================
// 3b. Phase 5 Opt-In Coalesced `gfx1201` FP8 WMMA MXFP8 MoE (`383 TF/s`, `BM = 16/32/64/128`)
//     - Gated by `p.use_wmma_fp8` or env `MAGNETO_MOE_FP8=1` (default-off until G3 verified).
//     - ZERO weight decode (MXFP8 weights are already native OCP E4M3FN!), per-32 UE8M0 scale
//       applied ONCE per two consecutive 16x16x16 FP8 WMMAs with anti-FTZ `s==0` & `s==255` NaN!
// ============================================================================
__device__ __forceinline__ uint32_t mx_u32_has_0_or_255(uint32_t u) {
    const uint32_t has0   = (u - 0x01010101u) & ~u & 0x80808080u;
    const uint32_t nu     = ~u;
    const uint32_t has255 = (nu - 0x01010101u) & ~nu & 0x80808080u;
    return has0 | has255;
}

__device__ __forceinline__ void mx_fp8_accum_ue8m0(v8f32& acc, v8f32 d, float xsc, uint2 s8_raw) {
    const uint32_t special = mx_u32_has_0_or_255(s8_raw.x) | mx_u32_has_0_or_255(s8_raw.y);
    if (__builtin_expect(special == 0u, 1)) {
        const float dx0 = d[0] * xsc, dx1 = d[1] * xsc, dx2 = d[2] * xsc, dx3 = d[3] * xsc;
        const float dx4 = d[4] * xsc, dx5 = d[5] * xsc, dx6 = d[6] * xsc, dx7 = d[7] * xsc;
        acc[0] = fmaf(dx0, __uint_as_float(( s8_raw.x        & 0xFFu) << 23), acc[0]);
        acc[1] = fmaf(dx1, __uint_as_float(((s8_raw.x >>  8) & 0xFFu) << 23), acc[1]);
        acc[2] = fmaf(dx2, __uint_as_float(((s8_raw.x >> 16) & 0xFFu) << 23), acc[2]);
        acc[3] = fmaf(dx3, __uint_as_float(( s8_raw.x >> 24         ) << 23), acc[3]);
        acc[4] = fmaf(dx4, __uint_as_float(( s8_raw.y        & 0xFFu) << 23), acc[4]);
        acc[5] = fmaf(dx5, __uint_as_float(((s8_raw.y >>  8) & 0xFFu) << 23), acc[5]);
        acc[6] = fmaf(dx6, __uint_as_float(((s8_raw.y >> 16) & 0xFFu) << 23), acc[6]);
        acc[7] = fmaf(dx7, __uint_as_float(( s8_raw.y >> 24         ) << 23), acc[7]);
    } else {
        auto apply1 = [&](float a, float dj, uint32_t sb) -> float {
            if (sb == 255u) return __uint_as_float(0x7FC00000u);
            if (sb == 0u)   return fmaf((dj * (1.0f / 256.0f)) * xsc, __uint_as_float(8u << 23), a);
            return fmaf(dj * xsc, __uint_as_float(sb << 23), a);
        };
        acc[0] = apply1(acc[0], d[0],  s8_raw.x        & 0xFFu);
        acc[1] = apply1(acc[1], d[1], (s8_raw.x >>  8) & 0xFFu);
        acc[2] = apply1(acc[2], d[2], (s8_raw.x >> 16) & 0xFFu);
        acc[3] = apply1(acc[3], d[3],  s8_raw.x >> 24);
        acc[4] = apply1(acc[4], d[4],  s8_raw.y        & 0xFFu);
        acc[5] = apply1(acc[5], d[5], (s8_raw.y >>  8) & 0xFFu);
        acc[6] = apply1(acc[6], d[6], (s8_raw.y >> 16) & 0xFFu);
        acc[7] = apply1(acc[7], d[7],  s8_raw.y >> 24);
    }
}

template <uint32_t BM>
__global__ __launch_bounds__((BM == 128u) ? 512u : ((BM == 64u) ? 256u : 128u))
void mx_moe_wmma_w13_situ_fp8_kernel(
    const uint16_t* __restrict__ mlp_in,
    const float* __restrict__    expert_wts,
    const int32_t* __restrict__  pairs,
    const uint2* __restrict__    tile_map,
    const uint32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__  w13,
    const uint8_t* __restrict__  s13,
    uint16_t* __restrict__       mid_sorted,
    uint32_t hidden_size,
    uint32_t inter_size,
    uint32_t topk,
    float    gate_cap,
    float    up_cap) {
    static_assert(BM == 16u || BM == 32u || BM == 64u || BM == 128u, "BM must be 16, 32, 64, or 128");
    constexpr uint32_t M_WAVES    = (BM == 128u) ? 4u : ((BM == 64u) ? 2u : 1u);
    constexpr uint32_t N_WAVES    = 4u;
    constexpr uint32_t NTHREADS   = M_WAVES * N_WAVES * 32u;
    constexpr uint32_t M_PER_WAVE = BM / M_WAVES;
    constexpr uint32_t M_TILES    = M_PER_WAVE / 16u;

    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= d_num_tiles[0]) return;
    const uint32_t nb = blockIdx.x;
    const uint32_t n0 = nb * 64u;
    if (n0 >= inter_size) return;

    alignas(16) __shared__ uint2   s_xf8[2][BM][4];   // 1/2/4/8 KiB double-buffered FP8 acts
    alignas(8)  __shared__ float   s_xsc[2][BM];      // 0.125/0.25/0.5/1 KiB per-32 act scales
    alignas(16) __shared__ uint4   s_wg[2][64][4];    // 8 KiB double-buffered coalesced gate weights
    alignas(16) __shared__ uint4   s_wu[2][64][4];    // 8 KiB double-buffered coalesced up weights
    alignas(8)  __shared__ uint8_t s_sg_t[2][2][64];  // 256 B transposed gate scales
    alignas(8)  __shared__ uint8_t s_su_t[2][2][64];  // 256 B transposed up scales
    __shared__ uint32_t            s_tok[BM];
    __shared__ float               s_wt[BM];

    const uint2    tm   = tile_map[tile_idx];
    const uint32_t e    = tm.x & 0xFFFFu;
    const uint32_t rows = tm.x >> 16;
    const uint32_t s0   = tm.y;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t m_wave = wave >> 2;
    const uint32_t n_wave = wave & 3u;
    const uint32_t h_hlf  = lane >> 4;
    const uint32_t l_idx  = lane & 15u;

    if (tid < BM) {
        if (tid < rows) {
            const uint32_t pr = static_cast<uint32_t>(pairs[s0 + tid]);
            s_tok[tid] = pr / topk;
            s_wt[tid]  = expert_wts[pr];
        } else {
            s_tok[tid] = 0u;
            s_wt[tid]  = 0.0f;
        }
    }
    mx_lds_barrier();

    const uint32_t nb32   = hidden_size >> 5;
    const uint64_t e_base = static_cast<uint64_t>(e) * 2ULL * inter_size;
    const bool     w_a16  = ((reinterpret_cast<uintptr_t>(w13) & 15ULL) == 0ULL) && ((hidden_size & 15u) == 0u);
    const bool     s_even = ((reinterpret_cast<uintptr_t>(s13) & 1ULL) == 0ULL) && ((nb32 & 1u) == 0u);
    const bool     x_a16  = ((reinterpret_cast<uintptr_t>(mlp_in) & 15ULL) == 0ULL) && ((hidden_size & 7u) == 0u);

    const uint32_t ld_m    = tid >> 2;
    const uint32_t ld_c4   = tid & 3u;
    const uint32_t ld_ck   = ld_c4 << 3;
    const uint32_t m_base  = m_wave * M_PER_WAVE;
    const uint32_t m_slice = (rows > m_base)
                           ? ((rows - m_base < M_PER_WAVE) ? (rows - m_base) : M_PER_WAVE)
                           : 0u;

    auto load_x_fp8_k32 = [&](uint32_t k_cur, uint32_t buf) {
        float4 xa, xb;
        const bool ok = (ld_m < rows) && (ld_m < BM) && (k_cur + ld_ck < hidden_size);
        if (ok) {
            bf_unpack8_f4(bf_load8(mlp_in + static_cast<uint64_t>(s_tok[ld_m]) * hidden_size + k_cur + ld_ck, x_a16), xa, xb);
        } else {
            xa = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            xb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        float am = fmaxf(fmaxf(fabsf(xa.x), fabsf(xa.y)), fmaxf(fabsf(xa.z), fabsf(xa.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(xb.x), fabsf(xb.y)), fmaxf(fabsf(xb.z), fabsf(xb.w))));
        am = fmaxf(am, __shfl_xor(am, 1, 32));
        am = fmaxf(am, __shfl_xor(am, 2, 32));
        if (ld_m < BM) {
            const float x_sc   = am * (1.0f / 448.0f);
            const float inv_sc = (am > 0.0f) ? (448.0f / am) : 0.0f;
            const uint32_t q0  = mx_pack4_f32_to_fp8_u32(xa.x * inv_sc, xa.y * inv_sc, xa.z * inv_sc, xa.w * inv_sc);
            const uint32_t q1  = mx_pack4_f32_to_fp8_u32(xb.x * inv_sc, xb.y * inv_sc, xb.z * inv_sc, xb.w * inv_sc);
            s_xf8[buf][ld_m][ld_c4 ^ ((ld_m >> 2) & 3u)] = make_uint2(q0, q1);
            if (ld_c4 == 0u) s_xsc[buf][ld_m] = x_sc;
        }
    };

    auto load_w_k64 = [&](uint32_t k_blk, uint32_t wb) {
        if constexpr (NTHREADS == 512u) {
            const bool     is_u = (tid >= 256u);
            const uint32_t r    = (tid & 255u) >> 2;
            const uint32_t c4   = tid & 3u;
            const uint32_t n_cl = (n0 + r < inter_size) ? (n0 + r) : (inter_size - 1u);
            const uint64_t rg   = e_base + (is_u ? static_cast<uint64_t>(inter_size) : 0ULL) + n_cl;
            const uint4    wv   = mx_load_w_k64_u4(w13, rg, hidden_size, k_blk, c4, w_a16);
            if (!is_u) s_wg[wb][r][c4 ^ ((r >> 1) & 3u)] = wv;
            else       s_wu[wb][r][c4 ^ ((r >> 1) & 3u)] = wv;
        } else if constexpr (NTHREADS == 256u) {
            const uint32_t r    = tid >> 2;
            const uint32_t c4   = tid & 3u;
            const uint32_t n_cl = (n0 + r < inter_size) ? (n0 + r) : (inter_size - 1u);
            const uint64_t rg   = e_base + n_cl;
            s_wg[wb][r][c4 ^ ((r >> 1) & 3u)] = mx_load_w_k64_u4(w13, rg, hidden_size, k_blk, c4, w_a16);
            s_wu[wb][r][c4 ^ ((r >> 1) & 3u)] = mx_load_w_k64_u4(w13, rg + inter_size, hidden_size, k_blk, c4, w_a16);
        } else {
            const uint32_t r0 = tid >> 2;
            const uint32_t c4 = tid & 3u;
            #pragma unroll
            for (uint32_t q = 0u; q < 2u; ++q) {
                const uint32_t r    = r0 + q * 32u;
                const uint32_t n_cl = (n0 + r < inter_size) ? (n0 + r) : (inter_size - 1u);
                const uint64_t rg   = e_base + n_cl;
                s_wg[wb][r][c4 ^ ((r >> 1) & 3u)] = mx_load_w_k64_u4(w13, rg, hidden_size, k_blk, c4, w_a16);
                s_wu[wb][r][c4 ^ ((r >> 1) & 3u)] = mx_load_w_k64_u4(w13, rg + inter_size, hidden_size, k_blk, c4, w_a16);
            }
        }
        if (tid < 128u) {
            const bool     is_u = (tid >= 64u);
            const uint32_t sr   = tid & 63u;
            const uint32_t n_cl = (n0 + sr < inter_size) ? (n0 + sr) : (inter_size - 1u);
            const uint64_t rg   = e_base + (is_u ? static_cast<uint64_t>(inter_size) : 0ULL) + n_cl;
            const uint16_t sv   = mx_load_s_k64_u16(s13, rg, nb32, k_blk, s_even);
            if (!is_u) {
                s_sg_t[wb][0][sr] = static_cast<uint8_t>(sv);
                s_sg_t[wb][1][sr] = static_cast<uint8_t>(sv >> 8);
            } else {
                s_su_t[wb][0][sr] = static_cast<uint8_t>(sv);
                s_su_t[wb][1][sr] = static_cast<uint8_t>(sv >> 8);
            }
        }
    };

    const v8f32 z8 = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32 ag[M_TILES], au[M_TILES];
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        ag[ms] = z8;
        au[ms] = z8;
    }

    if (hidden_size > 0u) {
        load_w_k64(0u, 0u);
        load_x_fp8_k32(0u, 0u);
        mx_lds_barrier();

        uint32_t x_buf = 0u, w_buf = 0u;
        const uint32_t w_row     = n_wave * 16u + l_idx;
        const uint32_t w_rsh     = (w_row >> 1) & 3u;
        const uint32_t sc_coloff = n_wave * 16u + h_hlf * 8u;

        for (uint32_t k_blk = 0u; k_blk < hidden_size; k_blk += 64u) {
            const uint32_t next_k_blk = k_blk + 64u;
            #pragma unroll
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t k_cur = k_blk + sub * 32u;
                if (k_cur >= hidden_size) break;
                const uint32_t next_k   = k_cur + 32u;
                const uint32_t next_buf = x_buf ^ 1u;

                if (next_k < hidden_size) {
                    load_x_fp8_k32(next_k, next_buf);
                }
                if (sub == 0u && next_k_blk < hidden_size) {
                    load_w_k64(next_k_blk, w_buf ^ 1u);
                }

                if (m_slice > 0u) {
                    const uint32_t c0 = (sub * 2u) ^ w_rsh;
                    const uint32_t c1 = (sub * 2u + 1u) ^ w_rsh;
                    const v2i32 wg0 = mx_u2_to_v2i32(reinterpret_cast<const uint2*>(&s_wg[w_buf][w_row][c0])[h_hlf]);
                    const v2i32 wg1 = mx_u2_to_v2i32(reinterpret_cast<const uint2*>(&s_wg[w_buf][w_row][c1])[h_hlf]);
                    const v2i32 wu0 = mx_u2_to_v2i32(reinterpret_cast<const uint2*>(&s_wu[w_buf][w_row][c0])[h_hlf]);
                    const v2i32 wu1 = mx_u2_to_v2i32(reinterpret_cast<const uint2*>(&s_wu[w_buf][w_row][c1])[h_hlf]);
                    const uint2 sg8 = *reinterpret_cast<const uint2*>(&s_sg_t[w_buf][sub][sc_coloff]);
                    const uint2 su8 = *reinterpret_cast<const uint2*>(&s_su_t[w_buf][sub][sc_coloff]);

                    #pragma unroll
                    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                        if (ms * 16u < m_slice) {
                            const uint32_t mr   = m_base + ms * 16u + l_idx;
                            const uint32_t mrsh = (mr >> 2) & 3u;
                            const v2i32    xf0  = mx_u2_to_v2i32(s_xf8[x_buf][mr][h_hlf ^ mrsh]);
                            const v2i32    xf1  = mx_u2_to_v2i32(s_xf8[x_buf][mr][(2u + h_hlf) ^ mrsh]);
                            const float    xsc  = s_xsc[x_buf][mr];
                            v8f32 dg = mx_wmma_fp8_16x16x16(wg0, xf0, z8);
                            dg       = mx_wmma_fp8_16x16x16(wg1, xf1, dg);
                            mx_fp8_accum_ue8m0(ag[ms], dg, xsc, sg8);
                            v8f32 du = mx_wmma_fp8_16x16x16(wu0, xf0, z8);
                            du       = mx_wmma_fp8_16x16x16(wu1, xf1, du);
                            mx_fp8_accum_ue8m0(au[ms], du, xsc, su8);
                        }
                    }
                }

                if (next_k < hidden_size) {
                    mx_lds_barrier();
                    x_buf = next_buf;
                }
            }
            w_buf ^= 1u;
        }
    }

    if (m_slice == 0u) return;
    const float    inv_gcap = (gate_cap > 0.0f) ? (1.0f / gate_cap) : 0.0f;
    const float    inv_ucap = (up_cap > 0.0f)   ? (1.0f / up_cap)   : 0.0f;
    const uint32_t col0     = n0 + n_wave * 16u + h_hlf * 8u;
    if (col0 >= inter_size) return;

    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        const uint32_t m_loc = m_base + ms * 16u + l_idx;
        if (m_loc < rows) {
            const float wt = s_wt[m_loc];
            uint16_t* dst  = mid_sorted + static_cast<uint64_t>(s0 + m_loc) * inter_size + col0;
            if (col0 + 8u <= inter_size && ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL)) {
                uint16_t o[8];
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    o[j] = mx_wmma_situ_bf16(ag[ms][j], au[ms][j], wt, gate_cap, inv_gcap, up_cap, inv_ucap);
                }
                *reinterpret_cast<uint4*>(dst) = make_uint4(
                    static_cast<uint32_t>(o[0]) | (static_cast<uint32_t>(o[1]) << 16),
                    static_cast<uint32_t>(o[2]) | (static_cast<uint32_t>(o[3]) << 16),
                    static_cast<uint32_t>(o[4]) | (static_cast<uint32_t>(o[5]) << 16),
                    static_cast<uint32_t>(o[6]) | (static_cast<uint32_t>(o[7]) << 16));
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    if (col0 + j < inter_size) {
                        dst[j] = mx_wmma_situ_bf16(ag[ms][j], au[ms][j], wt, gate_cap, inv_gcap, up_cap, inv_ucap);
                    }
                }
            }
        }
    }
}

template <uint32_t BM>
__global__ __launch_bounds__((BM == 128u) ? 512u : ((BM == 64u) ? 256u : 128u))
void mx_moe_wmma_w2_scatter_fp8_kernel(
    const uint16_t* __restrict__ mid_sorted,
    const int32_t* __restrict__  pairs,
    const uint2* __restrict__    tile_map,
    const uint32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__  w2,
    const uint8_t* __restrict__  s2,
    uint16_t* __restrict__       y_pair,
    uint32_t hidden_size,
    uint32_t inter_size) {
    static_assert(BM == 16u || BM == 32u || BM == 64u || BM == 128u, "BM must be 16, 32, 64, or 128");
    constexpr uint32_t M_WAVES    = (BM == 128u) ? 4u : ((BM == 64u) ? 2u : 1u);
    constexpr uint32_t N_WAVES    = 4u;
    constexpr uint32_t NTHREADS   = M_WAVES * N_WAVES * 32u;
    constexpr uint32_t M_PER_WAVE = BM / M_WAVES;
    constexpr uint32_t M_TILES    = M_PER_WAVE / 16u;

    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= d_num_tiles[0]) return;
    const uint32_t nb = blockIdx.x;
    const uint32_t n0 = nb * 64u;
    if (n0 >= hidden_size) return;

    alignas(16) __shared__ uint2   s_mf8[2][BM][4];  // 1/2/4/8 KiB
    alignas(8)  __shared__ float   s_msc[2][BM];     // 0.125/0.25/0.5/1 KiB
    alignas(16) __shared__ uint4   s_w[2][64][4];    // 8 KiB
    alignas(8)  __shared__ uint8_t s_s_t[2][2][64];  // 256 B
    __shared__ uint32_t            s_pair[BM];

    const uint2    tm   = tile_map[tile_idx];
    const uint32_t e    = tm.x & 0xFFFFu;
    const uint32_t rows = tm.x >> 16;
    const uint32_t s0   = tm.y;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t m_wave = wave >> 2;
    const uint32_t n_wave = wave & 3u;
    const uint32_t h_hlf  = lane >> 4;
    const uint32_t l_idx  = lane & 15u;

    if (tid < BM) {
        s_pair[tid] = (tid < rows) ? static_cast<uint32_t>(pairs[s0 + tid]) : 0u;
    }
    mx_lds_barrier();

    const uint32_t nb32   = inter_size >> 5;
    const uint64_t e_base = static_cast<uint64_t>(e) * hidden_size;
    const bool     w_a16  = ((reinterpret_cast<uintptr_t>(w2) & 15ULL) == 0ULL) && ((inter_size & 15u) == 0u);
    const bool     s_even = ((reinterpret_cast<uintptr_t>(s2) & 1ULL) == 0ULL) && ((nb32 & 1u) == 0u);
    const bool     m_a16  = ((reinterpret_cast<uintptr_t>(mid_sorted) & 15ULL) == 0ULL) && ((inter_size & 7u) == 0u);

    const uint32_t ld_m    = tid >> 2;
    const uint32_t ld_c4   = tid & 3u;
    const uint32_t ld_ck   = ld_c4 << 3;
    const uint32_t m_base  = m_wave * M_PER_WAVE;
    const uint32_t m_slice = (rows > m_base)
                           ? ((rows - m_base < M_PER_WAVE) ? (rows - m_base) : M_PER_WAVE)
                           : 0u;

    auto load_m_fp8_k32 = [&](uint32_t k_cur, uint32_t buf) {
        float4 ma, mb;
        const bool ok = (ld_m < rows) && (ld_m < BM) && (k_cur + ld_ck < inter_size);
        if (ok) {
            bf_unpack8_f4(bf_load8(mid_sorted + static_cast<uint64_t>(s0 + ld_m) * inter_size + k_cur + ld_ck, m_a16), ma, mb);
        } else {
            ma = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            mb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        float am = fmaxf(fmaxf(fabsf(ma.x), fabsf(ma.y)), fmaxf(fabsf(ma.z), fabsf(ma.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(mb.x), fabsf(mb.y)), fmaxf(fabsf(mb.z), fabsf(mb.w))));
        am = fmaxf(am, __shfl_xor(am, 1, 32));
        am = fmaxf(am, __shfl_xor(am, 2, 32));
        if (ld_m < BM) {
            const float m_sc   = am * (1.0f / 448.0f);
            const float inv_sc = (am > 0.0f) ? (448.0f / am) : 0.0f;
            const uint32_t q0  = mx_pack4_f32_to_fp8_u32(ma.x * inv_sc, ma.y * inv_sc, ma.z * inv_sc, ma.w * inv_sc);
            const uint32_t q1  = mx_pack4_f32_to_fp8_u32(mb.x * inv_sc, mb.y * inv_sc, mb.z * inv_sc, mb.w * inv_sc);
            s_mf8[buf][ld_m][ld_c4 ^ ((ld_m >> 2) & 3u)] = make_uint2(q0, q1);
            if (ld_c4 == 0u) s_msc[buf][ld_m] = m_sc;
        }
    };

    auto load_w_k64 = [&](uint32_t k_blk, uint32_t wb) {
        if constexpr (NTHREADS >= 256u) {
            if (tid < 256u) {
                const uint32_t r    = tid >> 2;
                const uint32_t c4   = tid & 3u;
                const uint32_t n_cl = (n0 + r < hidden_size) ? (n0 + r) : (hidden_size - 1u);
                s_w[wb][r][c4 ^ ((r >> 1) & 3u)] = mx_load_w_k64_u4(w2, e_base + n_cl, inter_size, k_blk, c4, w_a16);
            }
            if constexpr (NTHREADS == 512u) {
                if (tid >= 256u && tid < 320u) {
                    const uint32_t sr   = tid - 256u;
                    const uint32_t n_cl = (n0 + sr < hidden_size) ? (n0 + sr) : (hidden_size - 1u);
                    const uint16_t sv   = mx_load_s_k64_u16(s2, e_base + n_cl, nb32, k_blk, s_even);
                    s_s_t[wb][0][sr] = static_cast<uint8_t>(sv);
                    s_s_t[wb][1][sr] = static_cast<uint8_t>(sv >> 8);
                }
            } else {
                if (tid < 64u) {
                    const uint32_t n_cl = (n0 + tid < hidden_size) ? (n0 + tid) : (hidden_size - 1u);
                    const uint16_t sv   = mx_load_s_k64_u16(s2, e_base + n_cl, nb32, k_blk, s_even);
                    s_s_t[wb][0][tid] = static_cast<uint8_t>(sv);
                    s_s_t[wb][1][tid] = static_cast<uint8_t>(sv >> 8);
                }
            }
        } else {
            const uint32_t r0 = tid >> 2;
            const uint32_t c4 = tid & 3u;
            #pragma unroll
            for (uint32_t q = 0u; q < 2u; ++q) {
                const uint32_t r    = r0 + q * 32u;
                const uint32_t n_cl = (n0 + r < hidden_size) ? (n0 + r) : (hidden_size - 1u);
                s_w[wb][r][c4 ^ ((r >> 1) & 3u)] = mx_load_w_k64_u4(w2, e_base + n_cl, inter_size, k_blk, c4, w_a16);
            }
            if (tid < 64u) {
                const uint32_t n_cl = (n0 + tid < hidden_size) ? (n0 + tid) : (hidden_size - 1u);
                const uint16_t sv   = mx_load_s_k64_u16(s2, e_base + n_cl, nb32, k_blk, s_even);
                s_s_t[wb][0][tid] = static_cast<uint8_t>(sv);
                s_s_t[wb][1][tid] = static_cast<uint8_t>(sv >> 8);
            }
        }
    };

    const v8f32 z8 = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32 acc[M_TILES];
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) acc[ms] = z8;

    if (inter_size > 0u) {
        load_w_k64(0u, 0u);
        load_m_fp8_k32(0u, 0u);
        mx_lds_barrier();

        uint32_t m_buf = 0u, w_buf = 0u;
        const uint32_t w_row     = n_wave * 16u + l_idx;
        const uint32_t w_rsh     = (w_row >> 1) & 3u;
        const uint32_t sc_coloff = n_wave * 16u + h_hlf * 8u;

        for (uint32_t k_blk = 0u; k_blk < inter_size; k_blk += 64u) {
            const uint32_t next_k_blk = k_blk + 64u;
            #pragma unroll
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t k_cur = k_blk + sub * 32u;
                if (k_cur >= inter_size) break;
                const uint32_t next_k     = k_cur + 32u;
                const uint32_t next_m_buf = m_buf ^ 1u;

                if (next_k < inter_size) {
                    load_m_fp8_k32(next_k, next_m_buf);
                }
                if (sub == 0u && next_k_blk < inter_size) {
                    load_w_k64(next_k_blk, w_buf ^ 1u);
                }

                if (m_slice > 0u) {
                    const uint32_t c0 = (sub * 2u) ^ w_rsh;
                    const uint32_t c1 = (sub * 2u + 1u) ^ w_rsh;
                    const v2i32 w0 = mx_u2_to_v2i32(reinterpret_cast<const uint2*>(&s_w[w_buf][w_row][c0])[h_hlf]);
                    const v2i32 w1 = mx_u2_to_v2i32(reinterpret_cast<const uint2*>(&s_w[w_buf][w_row][c1])[h_hlf]);
                    const uint2 s8 = *reinterpret_cast<const uint2*>(&s_s_t[w_buf][sub][sc_coloff]);

                    #pragma unroll
                    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                        if (ms * 16u < m_slice) {
                            const uint32_t mr   = m_base + ms * 16u + l_idx;
                            const uint32_t mrsh = (mr >> 2) & 3u;
                            const v2i32    mf0  = mx_u2_to_v2i32(s_mf8[m_buf][mr][h_hlf ^ mrsh]);
                            const v2i32    mf1  = mx_u2_to_v2i32(s_mf8[m_buf][mr][(2u + h_hlf) ^ mrsh]);
                            const float    msc  = s_msc[m_buf][mr];
                            v8f32 d = mx_wmma_fp8_16x16x16(w0, mf0, z8);
                            d       = mx_wmma_fp8_16x16x16(w1, mf1, d);
                            mx_fp8_accum_ue8m0(acc[ms], d, msc, s8);
                        }
                    }
                }

                if (next_k < inter_size) {
                    mx_lds_barrier();
                    m_buf = next_m_buf;
                }
            }
            w_buf ^= 1u;
        }
    }

    if (m_slice == 0u) return;
    const uint32_t col0 = n0 + n_wave * 16u + h_hlf * 8u;
    if (col0 >= hidden_size) return;

    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        const uint32_t m_loc = m_base + ms * 16u + l_idx;
        if (m_loc < rows) {
            uint16_t* dst = y_pair + static_cast<uint64_t>(s_pair[m_loc]) * hidden_size + col0;
            if (col0 + 8u <= hidden_size && ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL)) {
                uint16_t o[8];
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) o[j] = f2bf_rne(acc[ms][j]);
                *reinterpret_cast<uint4*>(dst) = make_uint4(
                    static_cast<uint32_t>(o[0]) | (static_cast<uint32_t>(o[1]) << 16),
                    static_cast<uint32_t>(o[2]) | (static_cast<uint32_t>(o[3]) << 16),
                    static_cast<uint32_t>(o[4]) | (static_cast<uint32_t>(o[5]) << 16),
                    static_cast<uint32_t>(o[6]) | (static_cast<uint32_t>(o[7]) << 16));
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    if (col0 + j < hidden_size) dst[j] = f2bf_rne(acc[ms][j]);
                }
            }
        }
    }
}

// ============================================================================
// 4. Legacy Phase 2 Prefill MXFP8 MoE Helpers (Retained for `MAGNETO_MOE_FORCE_BLASLT=1`)
// ============================================================================
__global__ void mx_moe_dequant_expert_kernel(const uint8_t* w_fp8,
                                             const uint8_t* s_ue8m0,
                                             uint32_t expert_id,
                                             uint32_t nrows_per_expert,
                                             uint32_t cols,
                                             uint16_t* out_bf16) {
    const uint64_t total = static_cast<uint64_t>(nrows_per_expert) * cols;
    const uint64_t idx   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const uint32_t row  = static_cast<uint32_t>(idx / cols);
    const uint32_t col  = static_cast<uint32_t>(idx - static_cast<uint64_t>(row) * cols);
    const uint64_t gr   = static_cast<uint64_t>(expert_id) * nrows_per_expert + row;
    const uint32_t nb32 = cols >> 5;
    const uint32_t b    = w_fp8[gr * cols + col];
    const uint32_t s    = s_ue8m0[gr * nb32 + (col >> 5)];
    if ((b & 0x7Fu) == 0x7Fu || s == 255u) {
        out_bf16[idx] = 0x7FC0u;
        return;
    }
    const float w_div256 = fp8_e4m3_div256_finite(b);
    float val;
    if (s <= 246u) {
        val = w_div256 * __uint_as_float((s + 8u) << 23);
    } else {
        val = (w_div256 * 256.0f) * __uint_as_float(s << 23);
    }
    out_bf16[idx] = f2bf_rne(val);
}

__global__ void mx_moe_prefill_situ_kernel(const float* gu_f32,
                                           const float* wts_sorted,
                                           uint32_t cnt,
                                           uint32_t inter_size,
                                           float gate_cap,
                                           float up_cap,
                                           uint16_t* mid_out) {
    const uint64_t idx   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(cnt) * inter_size;
    if (idx >= total) return;

    const uint32_t row  = static_cast<uint32_t>(idx / inter_size);
    const uint32_t col  = static_cast<uint32_t>(idx - static_cast<uint64_t>(row) * inter_size);
    const uint64_t base = static_cast<uint64_t>(row) * (2ULL * inter_size);
    mid_out[idx] = ink_situ_bf16(gu_f32[base + col], gu_f32[base + inter_size + col],
                                 wts_sorted[row], gate_cap, up_cap);
}

__global__ void mx_moe_prefill_scatter_y_kernel(const float*   y_f32,
                                                const int32_t* pairs,
                                                uint32_t cnt,
                                                uint32_t hidden_size,
                                                uint16_t* y_pair) {
    const uint64_t idx   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(cnt) * hidden_size;
    if (idx >= total) return;

    const uint32_t row = static_cast<uint32_t>(idx / hidden_size);
    const uint32_t col = static_cast<uint32_t>(idx - static_cast<uint64_t>(row) * hidden_size);
    const uint64_t pr  = static_cast<uint64_t>(pairs[row]);
    y_pair[pr * hidden_size + col] = f2bf_rne(y_f32[idx]);
}

} // namespace

// ============================================================================
// 5. Host-Callable Launcher Wrappers
// ============================================================================
void launch_mx_moe_w13_r1(void* stream, const void* x, const void* expert_ids, const void* expert_wts,
                          const void* w13, const void* s13,
                          void* mid_out, const MoeSimtParams& p) {
    const uint32_t gy = ceil_div_u32(p.inter_size, 16u);
    const uint32_t gx = avoid_2048_wave_stall(p.topk, gy, 128u);
    const bool fast_aligned = ((p.hidden_size & 31u) == 0u) &&
                              ((p.flags & 4u) != 0u) && ((p.flags & 8u) != 0u);
    auto hs = static_cast<hipStream_t>(stream);
    if (fast_aligned) {
        hipLaunchKernelGGL((mx_moe_w13_situ_r1_kernel<true>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(x),
                           static_cast<const int32_t*>(expert_ids),
                           static_cast<const float*>(expert_wts),
                           static_cast<const uint8_t*>(w13),
                           static_cast<const uint8_t*>(s13),
                           static_cast<uint16_t*>(mid_out), p);
    } else {
        hipLaunchKernelGGL((mx_moe_w13_situ_r1_kernel<false>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(x),
                           static_cast<const int32_t*>(expert_ids),
                           static_cast<const float*>(expert_wts),
                           static_cast<const uint8_t*>(w13),
                           static_cast<const uint8_t*>(s13),
                           static_cast<uint16_t*>(mid_out), p);
    }
}

void launch_mx_moe_w2_r1(void* stream, const void* mid_in, const void* expert_ids,
                         const void* w2, const void* s2,
                         void* y_pair, const MoeSimtParams& p) {
    const uint32_t gy = ceil_div_u32(p.hidden_size, 32u);
    const uint32_t gx = avoid_2048_wave_stall(p.topk, gy, 128u);
    const bool fast_aligned = ((p.inter_size & 31u) == 0u) &&
                              ((p.flags & 4u) != 0u) && ((p.flags & 8u) != 0u);
    auto hs = static_cast<hipStream_t>(stream);
    if (fast_aligned) {
        hipLaunchKernelGGL((mx_moe_w2_r1_kernel<true>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(mid_in),
                           static_cast<const int32_t*>(expert_ids),
                           static_cast<const uint8_t*>(w2),
                           static_cast<const uint8_t*>(s2),
                           static_cast<uint16_t*>(y_pair), p);
    } else {
        hipLaunchKernelGGL((mx_moe_w2_r1_kernel<false>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(mid_in),
                           static_cast<const int32_t*>(expert_ids),
                           static_cast<const uint8_t*>(w2),
                           static_cast<const uint8_t*>(s2),
                           static_cast<uint16_t*>(y_pair), p);
    }
}

void launch_mx_moe_w13_union(void* stream, const void* x, const void* expert_wts,
                             const void* union_buf, const void* d_u_count,
                             const void* w13, const void* s13,
                             void* mid_out, uint32_t u_max, const MoeSimtParams& p) {
    const uint32_t gy = ceil_div_u32(p.inter_size, 16u);
    const uint32_t gx = avoid_2048_wave_stall(u_max, gy, 128u);
    const bool fast_aligned = ((p.hidden_size & 31u) == 0u) &&
                              ((p.flags & 4u) != 0u) && ((p.flags & 8u) != 0u);
    auto hs = static_cast<hipStream_t>(stream);
    if (fast_aligned) {
        hipLaunchKernelGGL((mx_moe_w13_situ_union_kernel<true>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(x),
                           static_cast<const float*>(expert_wts),
                           static_cast<const uint8_t*>(union_buf),
                           static_cast<const uint32_t*>(d_u_count),
                           static_cast<const uint8_t*>(w13),
                           static_cast<const uint8_t*>(s13),
                           static_cast<uint16_t*>(mid_out),
                           p);
    } else {
        hipLaunchKernelGGL((mx_moe_w13_situ_union_kernel<false>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(x),
                           static_cast<const float*>(expert_wts),
                           static_cast<const uint8_t*>(union_buf),
                           static_cast<const uint32_t*>(d_u_count),
                           static_cast<const uint8_t*>(w13),
                           static_cast<const uint8_t*>(s13),
                           static_cast<uint16_t*>(mid_out),
                           p);
    }
}

void launch_mx_moe_w2_union(void* stream, const void* mid_in,
                            const void* union_buf, const void* d_u_count,
                            const void* w2, const void* s2,
                            void* y_pair, uint32_t u_max, const MoeSimtParams& p) {
    const uint32_t gy = ceil_div_u32(p.hidden_size, 32u);
    const uint32_t gx = avoid_2048_wave_stall(u_max, gy, 128u);
    const bool fast_aligned = ((p.inter_size & 31u) == 0u) &&
                              ((p.flags & 4u) != 0u) && ((p.flags & 8u) != 0u);
    auto hs = static_cast<hipStream_t>(stream);
    if (fast_aligned) {
        hipLaunchKernelGGL((mx_moe_w2_union_kernel<true>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(mid_in),
                           static_cast<const uint8_t*>(union_buf),
                           static_cast<const uint32_t*>(d_u_count),
                           static_cast<const uint8_t*>(w2),
                           static_cast<const uint8_t*>(s2),
                           static_cast<uint16_t*>(y_pair),
                           p);
    } else {
        hipLaunchKernelGGL((mx_moe_w2_union_kernel<false>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(mid_in),
                           static_cast<const uint8_t*>(union_buf),
                           static_cast<const uint32_t*>(d_u_count),
                           static_cast<const uint8_t*>(w2),
                           static_cast<const uint8_t*>(s2),
                           static_cast<uint16_t*>(y_pair),
                           p);
    }
}

void launch_mx_moe_w13_union64(void* stream, const void* x, const void* expert_wts,
                               const void* union64_buf, const void* d_u_count,
                               const void* w13, const void* s13,
                               void* mid_out, uint32_t u_max, const MoeSimtParams& p) {
    const uint32_t gy = ceil_div_u32(p.inter_size, 16u);
    const uint32_t gx = avoid_2048_wave_stall(u_max, gy, 128u);
    const bool fast_aligned = ((p.hidden_size & 31u) == 0u) &&
                              ((p.flags & 4u) != 0u) && ((p.flags & 8u) != 0u);
    auto hs = static_cast<hipStream_t>(stream);
    if (fast_aligned) {
        hipLaunchKernelGGL((mx_moe_w13_situ_union64_kernel<true>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(x),
                           static_cast<const float*>(expert_wts),
                           static_cast<const MxUnion64Table*>(union64_buf),
                           static_cast<const uint32_t*>(d_u_count),
                           static_cast<const uint8_t*>(w13),
                           static_cast<const uint8_t*>(s13),
                           static_cast<uint16_t*>(mid_out),
                           p);
    } else {
        hipLaunchKernelGGL((mx_moe_w13_situ_union64_kernel<false>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(x),
                           static_cast<const float*>(expert_wts),
                           static_cast<const MxUnion64Table*>(union64_buf),
                           static_cast<const uint32_t*>(d_u_count),
                           static_cast<const uint8_t*>(w13),
                           static_cast<const uint8_t*>(s13),
                           static_cast<uint16_t*>(mid_out),
                           p);
    }
}

void launch_mx_moe_w2_union64(void* stream, const void* mid_in,
                              const void* union64_buf, const void* d_u_count,
                              const void* w2, const void* s2,
                              void* y_pair, uint32_t u_max, const MoeSimtParams& p) {
    const uint32_t gy = ceil_div_u32(p.hidden_size, 32u);
    const uint32_t gx = avoid_2048_wave_stall(u_max, gy, 128u);
    const bool fast_aligned = ((p.inter_size & 31u) == 0u) &&
                              ((p.flags & 4u) != 0u) && ((p.flags & 8u) != 0u);
    auto hs = static_cast<hipStream_t>(stream);
    if (fast_aligned) {
        hipLaunchKernelGGL((mx_moe_w2_union64_kernel<true>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(mid_in),
                           static_cast<const MxUnion64Table*>(union64_buf),
                           static_cast<const uint32_t*>(d_u_count),
                           static_cast<const uint8_t*>(w2),
                           static_cast<const uint8_t*>(s2),
                           static_cast<uint16_t*>(y_pair),
                           p);
    } else {
        hipLaunchKernelGGL((mx_moe_w2_union64_kernel<false>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(mid_in),
                           static_cast<const MxUnion64Table*>(union64_buf),
                           static_cast<const uint32_t*>(d_u_count),
                           static_cast<const uint8_t*>(w2),
                           static_cast<const uint8_t*>(s2),
                           static_cast<uint16_t*>(y_pair),
                           p);
    }
}

void launch_mx_moe_wmma_w13_situ(void* stream,
                                 const void* mlp_in, const void* expert_wts,
                                 const void* pairs, const void* tile_map, const void* d_num_tiles,
                                 const void* w13, const void* s13,
                                 void* mid_sorted,
                                 uint32_t max_tiles, uint32_t hidden_size, uint32_t inter_size,
                                 uint32_t topk, float gate_cap, float up_cap,
                                 uint32_t bm, bool use_fp8) {
    if (max_tiles == 0u || inter_size == 0u) return;
    auto hs = static_cast<hipStream_t>(stream);
    const uint32_t nb_cnt = ceil_div_u32(inter_size, 64u);
    auto dispatch = [&](auto tag) {
        constexpr uint32_t BM = decltype(tag)::value;
        if (use_fp8) {
            constexpr uint32_t NT = (BM == 128u) ? 512u : ((BM == 64u) ? 256u : 128u);
            const uint32_t gx     = avoid_2048_wave_stall(nb_cnt, max_tiles, NT);
            hipLaunchKernelGGL((mx_moe_wmma_w13_situ_fp8_kernel<BM>), dim3(gx, max_tiles, 1u), dim3(NT, 1u, 1u), 0, hs,
                               static_cast<const uint16_t*>(mlp_in),
                               static_cast<const float*>(expert_wts),
                               static_cast<const int32_t*>(pairs),
                               static_cast<const uint2*>(tile_map),
                               static_cast<const uint32_t*>(d_num_tiles),
                               static_cast<const uint8_t*>(w13),
                               static_cast<const uint8_t*>(s13),
                               static_cast<uint16_t*>(mid_sorted),
                               hidden_size, inter_size, topk, gate_cap, up_cap);
        } else {
            constexpr uint32_t NT = (BM == 128u) ? 256u : 128u;
            const uint32_t gx     = avoid_2048_wave_stall(nb_cnt, max_tiles, NT);
            const bool fast_k     = ((hidden_size & 31u) == 0u) &&
                                    ((reinterpret_cast<uintptr_t>(w13) & 15ULL) == 0ULL) &&
                                    ((reinterpret_cast<uintptr_t>(mlp_in) & 15ULL) == 0ULL);
            if constexpr (BM == 128u) {
                if (fast_k) {
                    hipLaunchKernelGGL((mx_moe_wmma_w13_situ_bm128_kernel<true>), dim3(gx, max_tiles, 1u), dim3(NT, 1u, 1u), 0, hs,
                                       static_cast<const uint16_t*>(mlp_in),
                                       static_cast<const float*>(expert_wts),
                                       static_cast<const int32_t*>(pairs),
                                       static_cast<const uint2*>(tile_map),
                                       static_cast<const uint32_t*>(d_num_tiles),
                                       static_cast<const uint8_t*>(w13),
                                       static_cast<const uint8_t*>(s13),
                                       static_cast<uint16_t*>(mid_sorted),
                                       hidden_size, inter_size, topk, gate_cap, up_cap);
                } else {
                    hipLaunchKernelGGL((mx_moe_wmma_w13_situ_bm128_kernel<false>), dim3(gx, max_tiles, 1u), dim3(NT, 1u, 1u), 0, hs,
                                       static_cast<const uint16_t*>(mlp_in),
                                       static_cast<const float*>(expert_wts),
                                       static_cast<const int32_t*>(pairs),
                                       static_cast<const uint2*>(tile_map),
                                       static_cast<const uint32_t*>(d_num_tiles),
                                       static_cast<const uint8_t*>(w13),
                                       static_cast<const uint8_t*>(s13),
                                       static_cast<uint16_t*>(mid_sorted),
                                       hidden_size, inter_size, topk, gate_cap, up_cap);
                }
            } else {
                if (fast_k) {
                    hipLaunchKernelGGL((mx_moe_wmma_w13_situ_coalesced_kernel<BM, true>), dim3(gx, max_tiles, 1u), dim3(NT, 1u, 1u), 0, hs,
                                       static_cast<const uint16_t*>(mlp_in),
                                       static_cast<const float*>(expert_wts),
                                       static_cast<const int32_t*>(pairs),
                                       static_cast<const uint2*>(tile_map),
                                       static_cast<const uint32_t*>(d_num_tiles),
                                       static_cast<const uint8_t*>(w13),
                                       static_cast<const uint8_t*>(s13),
                                       static_cast<uint16_t*>(mid_sorted),
                                       hidden_size, inter_size, topk, gate_cap, up_cap);
                } else {
                    hipLaunchKernelGGL((mx_moe_wmma_w13_situ_coalesced_kernel<BM, false>), dim3(gx, max_tiles, 1u), dim3(NT, 1u, 1u), 0, hs,
                                       static_cast<const uint16_t*>(mlp_in),
                                       static_cast<const float*>(expert_wts),
                                       static_cast<const int32_t*>(pairs),
                                       static_cast<const uint2*>(tile_map),
                                       static_cast<const uint32_t*>(d_num_tiles),
                                       static_cast<const uint8_t*>(w13),
                                       static_cast<const uint8_t*>(s13),
                                       static_cast<uint16_t*>(mid_sorted),
                                       hidden_size, inter_size, topk, gate_cap, up_cap);
                }
            }
        }
    };
    if (bm == 128u)      dispatch(std::integral_constant<uint32_t, 128u>{});
    else if (bm == 64u)  dispatch(std::integral_constant<uint32_t, 64u>{});
    else if (bm == 16u)  dispatch(std::integral_constant<uint32_t, 16u>{});
    else                 dispatch(std::integral_constant<uint32_t, 32u>{});
}

void launch_mx_moe_wmma_w13_situ(void* stream,
                                 const void* mlp_in, const void* expert_wts,
                                 const void* pairs, const void* tile_map, const void* d_num_tiles,
                                 const void* w13, const void* s13,
                                 void* mid_sorted,
                                 uint32_t max_tiles, uint32_t hidden_size, uint32_t inter_size,
                                 uint32_t topk, float gate_cap, float up_cap,
                                 uint32_t bm) {
    launch_mx_moe_wmma_w13_situ(stream, mlp_in, expert_wts, pairs, tile_map, d_num_tiles,
                                w13, s13, mid_sorted, max_tiles, hidden_size, inter_size,
                                topk, gate_cap, up_cap, bm, false);
}

void launch_mx_moe_wmma_w2_scatter(void* stream,
                                   const void* mid_sorted, const void* pairs,
                                   const void* tile_map, const void* d_num_tiles,
                                   const void* w2, const void* s2,
                                   void* y_pair,
                                   uint32_t max_tiles, uint32_t hidden_size, uint32_t inter_size,
                                   uint32_t bm, bool use_fp8) {
    if (max_tiles == 0u || hidden_size == 0u) return;
    auto hs = static_cast<hipStream_t>(stream);
    auto dispatch = [&](auto tag) {
        constexpr uint32_t BM = decltype(tag)::value;
        if (use_fp8) {
            constexpr uint32_t NT = (BM == 128u) ? 512u : ((BM == 64u) ? 256u : 128u);
            const uint32_t nb_cnt = ceil_div_u32(hidden_size, 64u);
            const uint32_t gx     = avoid_2048_wave_stall(nb_cnt, max_tiles, NT);
            hipLaunchKernelGGL((mx_moe_wmma_w2_scatter_fp8_kernel<BM>), dim3(gx, max_tiles, 1u), dim3(NT, 1u, 1u), 0, hs,
                               static_cast<const uint16_t*>(mid_sorted),
                               static_cast<const int32_t*>(pairs),
                               static_cast<const uint2*>(tile_map),
                               static_cast<const uint32_t*>(d_num_tiles),
                               static_cast<const uint8_t*>(w2),
                               static_cast<const uint8_t*>(s2),
                               static_cast<uint16_t*>(y_pair),
                               hidden_size, inter_size);
        } else {
            constexpr uint32_t NT = (BM == 128u) ? 256u : 128u;
            constexpr uint32_t BN = (BM == 128u) ? 128u : 64u;
            const uint32_t nb_cnt = ceil_div_u32(hidden_size, BN);
            const uint32_t gx     = avoid_2048_wave_stall(nb_cnt, max_tiles, NT);
            const bool fast_k     = ((inter_size & 31u) == 0u) &&
                                    ((reinterpret_cast<uintptr_t>(w2) & 15ULL) == 0ULL) &&
                                    ((reinterpret_cast<uintptr_t>(mid_sorted) & 15ULL) == 0ULL);
            if constexpr (BM == 128u) {
                if (fast_k) {
                    hipLaunchKernelGGL((mx_moe_wmma_w2_scatter_bm128_kernel<true>), dim3(gx, max_tiles, 1u), dim3(NT, 1u, 1u), 0, hs,
                                       static_cast<const uint16_t*>(mid_sorted),
                                       static_cast<const int32_t*>(pairs),
                                       static_cast<const uint2*>(tile_map),
                                       static_cast<const uint32_t*>(d_num_tiles),
                                       static_cast<const uint8_t*>(w2),
                                       static_cast<const uint8_t*>(s2),
                                       static_cast<uint16_t*>(y_pair),
                                       hidden_size, inter_size);
                } else {
                    hipLaunchKernelGGL((mx_moe_wmma_w2_scatter_bm128_kernel<false>), dim3(gx, max_tiles, 1u), dim3(NT, 1u, 1u), 0, hs,
                                       static_cast<const uint16_t*>(mid_sorted),
                                       static_cast<const int32_t*>(pairs),
                                       static_cast<const uint2*>(tile_map),
                                       static_cast<const uint32_t*>(d_num_tiles),
                                       static_cast<const uint8_t*>(w2),
                                       static_cast<const uint8_t*>(s2),
                                       static_cast<uint16_t*>(y_pair),
                                       hidden_size, inter_size);
                }
            } else {
                if (fast_k) {
                    hipLaunchKernelGGL((mx_moe_wmma_w2_scatter_coalesced_kernel<BM, true>), dim3(gx, max_tiles, 1u), dim3(NT, 1u, 1u), 0, hs,
                                       static_cast<const uint16_t*>(mid_sorted),
                                       static_cast<const int32_t*>(pairs),
                                       static_cast<const uint2*>(tile_map),
                                       static_cast<const uint32_t*>(d_num_tiles),
                                       static_cast<const uint8_t*>(w2),
                                       static_cast<const uint8_t*>(s2),
                                       static_cast<uint16_t*>(y_pair),
                                       hidden_size, inter_size);
                } else {
                    hipLaunchKernelGGL((mx_moe_wmma_w2_scatter_coalesced_kernel<BM, false>), dim3(gx, max_tiles, 1u), dim3(NT, 1u, 1u), 0, hs,
                                       static_cast<const uint16_t*>(mid_sorted),
                                       static_cast<const int32_t*>(pairs),
                                       static_cast<const uint2*>(tile_map),
                                       static_cast<const uint32_t*>(d_num_tiles),
                                       static_cast<const uint8_t*>(w2),
                                       static_cast<const uint8_t*>(s2),
                                       static_cast<uint16_t*>(y_pair),
                                       hidden_size, inter_size);
                }
            }
        }
    };
    if (bm == 128u)      dispatch(std::integral_constant<uint32_t, 128u>{});
    else if (bm == 64u)  dispatch(std::integral_constant<uint32_t, 64u>{});
    else if (bm == 16u)  dispatch(std::integral_constant<uint32_t, 16u>{});
    else                 dispatch(std::integral_constant<uint32_t, 32u>{});
}

void launch_mx_moe_wmma_w2_scatter(void* stream,
                                   const void* mid_sorted, const void* pairs,
                                   const void* tile_map, const void* d_num_tiles,
                                   const void* w2, const void* s2,
                                   void* y_pair,
                                   uint32_t max_tiles, uint32_t hidden_size, uint32_t inter_size,
                                   uint32_t bm) {
    launch_mx_moe_wmma_w2_scatter(stream, mid_sorted, pairs, tile_map, d_num_tiles,
                                  w2, s2, y_pair, max_tiles, hidden_size, inter_size, bm, false);
}

void launch_mx_moe_dequant_expert(void* stream, const void* w_fp8, const void* s_ue8m0,
                                  uint32_t expert_id, uint32_t nrows_per_expert, uint32_t cols,
                                  void* out_bf16) {
    const uint64_t total = static_cast<uint64_t>(nrows_per_expert) * cols;
    if (total == 0ULL) return;
    const uint32_t gx = static_cast<uint32_t>((total + 255ULL) / 256ULL);
    hipLaunchKernelGGL(mx_moe_dequant_expert_kernel, dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const uint8_t*>(w_fp8),
                       static_cast<const uint8_t*>(s_ue8m0),
                       expert_id, nrows_per_expert, cols,
                       static_cast<uint16_t*>(out_bf16));
}

void launch_mx_moe_prefill_situ(void* stream, const void* gu_f32, const void* wts_sorted,
                                uint32_t cnt, uint32_t inter_size,
                                float gate_cap, float up_cap, void* mid_out) {
    const uint64_t total = static_cast<uint64_t>(cnt) * inter_size;
    if (total == 0ULL) return;
    const uint32_t gx = static_cast<uint32_t>((total + 255ULL) / 256ULL);
    hipLaunchKernelGGL(mx_moe_prefill_situ_kernel, dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const float*>(gu_f32),
                       static_cast<const float*>(wts_sorted),
                       cnt, inter_size, gate_cap, up_cap,
                       static_cast<uint16_t*>(mid_out));
}

void launch_mx_moe_prefill_scatter_y(void* stream, const void* y_f32, const void* pairs,
                                     uint32_t cnt, uint32_t hidden_size, void* y_pair) {
    const uint64_t total = static_cast<uint64_t>(cnt) * hidden_size;
    if (total == 0ULL) return;
    const uint32_t gx = static_cast<uint32_t>((total + 255ULL) / 256ULL);
    hipLaunchKernelGGL(mx_moe_prefill_scatter_y_kernel, dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const float*>(y_f32),
                       static_cast<const int32_t*>(pairs),
                       cnt, hidden_size,
                       static_cast<uint16_t*>(y_pair));
}

} // namespace kernels
} // namespace magneto
