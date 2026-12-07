// kernels/dense_gemv.hip — IEEE-Strict (`-fno-fast-math -ffp-contract=off`) Wave32 Dense GEMVs,
// InProj Unified/Split, LM Head, Rigorous Exact FP8 HeadScreen, and Dequantization Kernels
// targeting AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4, wave32).

#include "common.cuh"

#include <type_traits>

namespace magneto {
namespace kernels {

namespace {

inline uint32_t ceil_div_u32(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

// Hardware gfx1201 wave32 BF16 WMMA vector types & intrinsics (FP32 accumulation).
typedef __bf16 d_v8bf16 __attribute__((ext_vector_type(8)));
typedef float  d_v2f32  __attribute__((ext_vector_type(2)));
typedef float  d_v8f32  __attribute__((ext_vector_type(8)));

__device__ __forceinline__ d_v8bf16 dense_u4_to_v8bf16(uint4 x) {
    return __builtin_bit_cast(d_v8bf16, x);
}

__device__ __forceinline__ d_v8f32 dense_wmma_bf16_16x16x16(d_v8bf16 a, d_v8bf16 b, d_v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

// Hardware `v_perm_b32` + `v_cvt_pk_f32_fp8` exact zero-LUT E2M1 -> 8x FP32 decoder on gfx1201
// (0-bit-diff vs `nv_e2m1_to_f32` across ALL 16 nibble codes including -0.0f!).
__device__ __forceinline__ void dense_nv_unpack8_f4_perm(uint32_t w, float4& a, float4& b) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    const uint32_t sel_e = w & 0x07070707u;
    const uint32_t sgn_e = (w & 0x08080808u) << 4;
    const uint32_t fp8_e = __builtin_amdgcn_perm(0x4C484440u, 0x3C383000u, sel_e) | sgn_e;

    const uint32_t w_odd = w >> 4;
    const uint32_t sel_o = w_odd & 0x07070707u;
    const uint32_t sgn_o = (w_odd & 0x08080808u) << 4;
    const uint32_t fp8_o = __builtin_amdgcn_perm(0x4C484440u, 0x3C383000u, sel_o) | sgn_o;

    const d_v2f32 e02 = __builtin_amdgcn_cvt_pk_f32_fp8(fp8_e, false);
    const d_v2f32 e46 = __builtin_amdgcn_cvt_pk_f32_fp8(fp8_e, true);
    const d_v2f32 o13 = __builtin_amdgcn_cvt_pk_f32_fp8(fp8_o, false);
    const d_v2f32 o57 = __builtin_amdgcn_cvt_pk_f32_fp8(fp8_o, true);

    a = make_float4(e02[0], o13[0], e02[1], o13[1]);
    b = make_float4(e46[0], o57[0], e46[1], o57[1]);
#elif defined(__HIP_DEVICE_COMPILE__)
    const uint32_t sel_e = w & 0x07070707u;
    const uint32_t sgn_e = (w & 0x08080808u) << 4;
    const uint32_t hi_e  = __builtin_amdgcn_perm(0x40404040u, 0x3F3F3F00u, sel_e) | sgn_e;
    const uint32_t lo_e  = __builtin_amdgcn_perm(0xC0804000u, 0xC0800000u, sel_e);

    const uint32_t w_odd = w >> 4;
    const uint32_t sel_o = w_odd & 0x07070707u;
    const uint32_t sgn_o = (w_odd & 0x08080808u) << 4;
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
    nv_unpack8_f4(w, a, b);
#endif
}

// Exact bit-lossless pack of two FP32 values whose bits [15:0] == 0 (e.g. finite E4M3FN,
// finite `e2m1 * e4m3`, or normal `e4m3 * 2^(s-127)`) into BF16x2 in 1 `v_perm_b32` cycle.
__device__ __forceinline__ uint32_t dense_pack_bf16x2_exact(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(__float_as_uint(b), __float_as_uint(a), 0x07060302u);
#else
    return (__float_as_uint(a) >> 16) | (__float_as_uint(b) & 0xFFFF0000u);
#endif
}

// Exact 0-bit-diff branchless IEEE-754 RNE FP32 -> BF16 (eliminates per-element `s_and_saveexec`!).
__device__ __forceinline__ uint16_t dense_f2bf_rne_fast(float v) {
    const uint32_t u    = __float_as_uint(v);
    const uint32_t qnan = (u >> 16) | 0x0040u;
    const uint32_t rne  = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    return static_cast<uint16_t>(((u & 0x7FFFFFFFu) > 0x7F800000u) ? qnan : rne);
}

__device__ __forceinline__ uint32_t dense_bf_pack2_fast(float lo, float hi) {
    return static_cast<uint32_t>(dense_f2bf_rne_fast(lo)) |
           (static_cast<uint32_t>(dense_f2bf_rne_fast(hi)) << 16);
}

// 1-instruction hardware OCP E4M3FN byte -> exact FP32 on gfx1201 (0-bit-diff vs `fp8_e4m3_to_f32`
// across ALL 256 bytes incl. 0x7F/0xFF -> qNaN, 0x80 -> -0.0f, and all 14 subnormals!).
__device__ __forceinline__ float dense_fp8_e4m3_to_f32_perm(uint32_t b) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_cvt_f32_fp8(b, 0);
#elif defined(__HIP_DEVICE_COMPILE__)
    const uint32_t u      = b & 0x7Fu;
    const uint32_t s      = (b & 0x80u) << 24;
    const uint32_t norm   = (u << 20) + 0x3C000000u;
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

// 100% branchless `v_perm_b32` E4M3FN -> 4x (value * 2^-8) FP32 decoder for finite codes.
__device__ __forceinline__ float4 dense_fp8_unpack4_div256_perm(uint32_t w) {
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

// ============================================================================
// 1. Shared Device Helpers (Optional Sigmoid Gate Fusion & FP8 Dot)
// ============================================================================
__device__ __forceinline__ uint4 load_x_gated8(const uint16_t* xr, const uint16_t* gr,
                                               uint32_t c, bool x_a16, bool g_a16, bool fuse_gate) {
    const uint4 xv = bf_load8(xr + static_cast<uint64_t>(c) * 8ULL, x_a16);
    if (!fuse_gate) return xv;
    const uint4 gv = bf_load8(gr + static_cast<uint64_t>(c) * 8ULL, g_a16);
    auto gate_pair = [](uint32_t xw, uint32_t gw) -> uint32_t {
        const float a0 = bf_lo(xw), a1 = bf_hi(xw);
        const float g0 = bf_lo(gw), g1 = bf_hi(gw);
        const float s0 = 1.0f / (1.0f + expf(-g0));
        const float s1 = 1.0f / (1.0f + expf(-g1));
        return bf_pack2(a0 * s0, a1 * s1);
    };
    return make_uint4(gate_pair(xv.x, gv.x),
                      gate_pair(xv.y, gv.y),
                      gate_pair(xv.z, gv.z),
                      gate_pair(xv.w, gv.w));
}

// Compact 2-instruction hardware `v_exp_f32`/`v_rcp_f32` gated-X loader for non-exact WMMA kernels:
// cuts ~8,000 dead/inlined `expf` insns from `dense_wmma_*_kernel` (`wo_proj`), 0 BF16 diffs vs exact!
__device__ __forceinline__ uint4 load_x_gated8_wmma(const uint16_t* xr, const uint16_t* gr,
                                                    uint32_t c, bool x_a16, bool g_a16, bool fuse_gate) {
    const uint4 xv = bf_load8(xr + static_cast<uint64_t>(c) * 8ULL, x_a16);
    if (!fuse_gate) return xv;
    const uint4 gv = bf_load8(gr + static_cast<uint64_t>(c) * 8ULL, g_a16);
    auto fast_sig = [](float g) -> float {
        const float arg = -1.4426950408889634f * g;
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
        float e, r;
        asm("v_exp_f32 %0, %1" : "=v"(e) : "v"(arg));
        asm("v_rcp_f32 %0, %1" : "=v"(r) : "v"(1.0f + e));
        return r;
#else
        return 1.0f / (1.0f + exp2f(arg));
#endif
    };
    auto gate_pair = [&fast_sig](uint32_t xw, uint32_t gw) -> uint32_t {
        return dense_bf_pack2_fast(bf_lo(xw) * fast_sig(bf_lo(gw)),
                                   bf_hi(xw) * fast_sig(bf_hi(gw)));
    };
    return make_uint4(gate_pair(xv.x, gv.x),
                      gate_pair(xv.y, gv.y),
                      gate_pair(xv.z, gv.z),
                      gate_pair(xv.w, gv.w));
}

__device__ __forceinline__ float fp8_dot8_decoded(float4 w0, float4 w1, uint4 x) {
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
// 2. Rows-Exact Wave32 Dense Cores (0-Bit Diff R=1..16 AND P12 == BF16 Twin!)
// ============================================================================
template <int MB, bool IS_P12>
__device__ __forceinline__ void dense_rows32_bf16_p12(const uint8_t*  w_bytes,
                                                      const uint32_t* p12_aux,
                                                      uint32_t total_nrows,
                                                      uint32_t wrow_base,
                                                      uint32_t seg_row0,
                                                      uint32_t seg_nrows,
                                                      const uint16_t* X,
                                                      const uint16_t* G,
                                                      uint32_t K,
                                                      bool x_a16,
                                                      bool w_a16,
                                                      bool g_a16,
                                                      bool fuse_gate,
                                                      uint32_t m_valid,
                                                      uint32_t lane,
                                                      float* out_totals) {
    constexpr int P = 2;
    const uint32_t k8 = K >> 3;

    P12Row pr[P];
    const uint16_t* wr_bf16[P];
    uint32_t esc_pos[P];
    float acc[P][MB];

    #pragma unroll
    for (int q = 0; q < P; ++q) {
        const uint32_t local_r = (seg_row0 + static_cast<uint32_t>(q) < seg_nrows)
                               ? (seg_row0 + static_cast<uint32_t>(q))
                               : (seg_nrows - 1u);
        const uint32_t gr = wrow_base + local_r;
        if constexpr (IS_P12) {
            pr[q]      = p12_row(w_bytes, p12_aux, total_nrows, gr, k8);
            wr_bf16[q] = nullptr;
        } else {
            wr_bf16[q] = reinterpret_cast<const uint16_t*>(w_bytes) + static_cast<uint64_t>(gr) * K;
        }
        esc_pos[q] = 0u;
        #pragma unroll
        for (int m = 0; m < MB; ++m) acc[q][m] = 0.0f;
    }

    const bool fast_bf16 = (!IS_P12) && !fuse_gate && x_a16 && w_a16;
    if constexpr (MB == 1) {
        if (lane < k8) {
            if (fast_bf16) {
                const uint4* __restrict__ w4_0 = reinterpret_cast<const uint4*>(wr_bf16[0]);
                const uint4* __restrict__ w4_1 = reinterpret_cast<const uint4*>(wr_bf16[1]);
                const uint4* __restrict__ x4   = reinterpret_cast<const uint4*>(X);
                uint4 wv0 = w4_0[lane];
                uint4 wv1 = w4_1[lane];
                uint4 xv  = x4[lane];
                for (uint32_t c = lane; c + kWaveSize < k8; c += kWaveSize) {
                    const uint32_t cn    = c + kWaveSize;
                    const uint4    wv0_n = w4_0[cn];
                    const uint4    wv1_n = w4_1[cn];
                    const uint4    xv_n  = x4[cn];
                    float4 x0, x1, w0, w1;
                    bf_unpack8_f4(xv, x0, x1);
                    bf_unpack8_f4(wv0, w0, w1);
                    acc[0][0] += bf_dot8_f4(w0, w1, x0, x1);
                    bf_unpack8_f4(wv1, w0, w1);
                    acc[1][0] += bf_dot8_f4(w0, w1, x0, x1);
                    wv0 = wv0_n;
                    wv1 = wv1_n;
                    xv  = xv_n;
                }
                float4 x0, x1, w0, w1;
                bf_unpack8_f4(xv, x0, x1);
                bf_unpack8_f4(wv0, w0, w1);
                acc[0][0] += bf_dot8_f4(w0, w1, x0, x1);
                bf_unpack8_f4(wv1, w0, w1);
                acc[1][0] += bf_dot8_f4(w0, w1, x0, x1);
            } else {
                uint4 wv[P];
                #pragma unroll
                for (int q = 0; q < P; ++q) {
                    wv[q] = IS_P12 ? p12_load_chunk_mono(pr[q], lane, esc_pos[q])
                                   : bf_load8(wr_bf16[q] + static_cast<uint64_t>(lane) * 8ULL, w_a16);
                }
                for (uint32_t c = lane; c < k8; c += kWaveSize) {
                    const uint32_t cn = c + kWaveSize;
                    uint4 wv_n[P] = {};
                    if (cn < k8) {
                        #pragma unroll
                        for (int q = 0; q < P; ++q) {
                            wv_n[q] = IS_P12 ? p12_load_chunk_mono(pr[q], cn, esc_pos[q])
                                             : bf_load8(wr_bf16[q] + static_cast<uint64_t>(cn) * 8ULL, w_a16);
                        }
                    }
                    const uint4 xv = load_x_gated8(X, G, c, x_a16, g_a16, fuse_gate);
                    float4 x0, x1;
                    bf_unpack8_f4(xv, x0, x1);
                    #pragma unroll
                    for (int q = 0; q < P; ++q) {
                        float4 w0, w1;
                        bf_unpack8_f4(wv[q], w0, w1);
                        acc[q][0] += bf_dot8_f4(w0, w1, x0, x1);
                        wv[q] = wv_n[q];
                    }
                }
            }
        }
    } else if (fast_bf16) {
        const uint4* __restrict__ w4_0 = reinterpret_cast<const uint4*>(wr_bf16[0]);
        const uint4* __restrict__ w4_1 = reinterpret_cast<const uint4*>(wr_bf16[1]);
        for (uint32_t c = lane; c < k8; c += kWaveSize) {
            float4 w0[P], w1[P];
            bf_unpack8_f4(w4_0[c], w0[0], w1[0]);
            bf_unpack8_f4(w4_1[c], w0[1], w1[1]);
            #pragma unroll
            for (int m = 0; m < MB; ++m) {
                if (static_cast<uint32_t>(m) < m_valid) {
                    const uint4 xv = reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(m) * K)[c];
                    float4 x0, x1;
                    bf_unpack8_f4(xv, x0, x1);
                    #pragma unroll
                    for (int q = 0; q < P; ++q) {
                        acc[q][m] += bf_dot8_f4(w0[q], w1[q], x0, x1);
                    }
                }
            }
        }
    } else {
        for (uint32_t c = lane; c < k8; c += kWaveSize) {
            float4 w0[P], w1[P];
            #pragma unroll
            for (int q = 0; q < P; ++q) {
                const uint4 wv = IS_P12 ? p12_load_chunk_mono(pr[q], c, esc_pos[q])
                                        : bf_load8(wr_bf16[q] + static_cast<uint64_t>(c) * 8ULL, w_a16);
                bf_unpack8_f4(wv, w0[q], w1[q]);
            }
            #pragma unroll
            for (int m = 0; m < MB; ++m) {
                if (static_cast<uint32_t>(m) < m_valid) {
                    const uint4 xv = load_x_gated8(X + static_cast<uint64_t>(m) * K,
                                                   G ? (G + static_cast<uint64_t>(m) * K) : nullptr,
                                                   c, x_a16, g_a16, fuse_gate);
                    float4 x0, x1;
                    bf_unpack8_f4(xv, x0, x1);
                    #pragma unroll
                    for (int q = 0; q < P; ++q) {
                        acc[q][m] += bf_dot8_f4(w0[q], w1[q], x0, x1);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int q = 0; q < P; ++q) {
        #pragma unroll
        for (int m = 0; m < MB; ++m) {
            if (static_cast<uint32_t>(m) < m_valid) {
                out_totals[q * MB + m] = wave32_sum(acc[q][m]);
            }
        }
    }
}

template <int MB>
__device__ __forceinline__ void dense_rows32_fp8(const uint8_t*  w_fp8,
                                                 const float*    row_scales,
                                                 bool scale_per_row,
                                                 uint32_t wrow_base,
                                                 uint32_t seg_row0,
                                                 uint32_t seg_nrows,
                                                 const uint16_t* X,
                                                 const uint16_t* G,
                                                 uint32_t K,
                                                 bool x_a16,
                                                 bool w_a8,
                                                 bool g_a16,
                                                 bool fuse_gate,
                                                 uint32_t m_valid,
                                                 uint32_t lane,
                                                 float* out_totals) {
    constexpr int P = 2;
    const uint32_t k8 = K >> 3;

    const uint8_t* wr[P];
    float sc[P];
    uint32_t nan_m[P];
    float acc[P][MB];

    #pragma unroll
    for (int q = 0; q < P; ++q) {
        const uint32_t local_r = (seg_row0 + static_cast<uint32_t>(q) < seg_nrows)
                               ? (seg_row0 + static_cast<uint32_t>(q))
                               : (seg_nrows - 1u);
        const uint32_t gr = wrow_base + local_r;
        wr[q]    = w_fp8 + static_cast<uint64_t>(gr) * K;
        sc[q]    = row_scales[scale_per_row ? gr : 0u];
        nan_m[q] = 0u;
        #pragma unroll
        for (int m = 0; m < MB; ++m) acc[q][m] = 0.0f;
    }

    if constexpr (MB == 1) {
        if (lane < k8) {
            uint2 wv[P];
            #pragma unroll
            for (int q = 0; q < P; ++q) {
                wv[q] = load_u2_bytes(wr[q] + static_cast<uint64_t>(lane) * 8ULL, w_a8);
            }
            for (uint32_t c = lane; c < k8; c += kWaveSize) {
                const uint32_t cn = c + kWaveSize;
                uint2 wv_n[P] = {};
                if (cn < k8) {
                    #pragma unroll
                    for (int q = 0; q < P; ++q) {
                        wv_n[q] = load_u2_bytes(wr[q] + static_cast<uint64_t>(cn) * 8ULL, w_a8);
                    }
                }
                const uint4 xv = load_x_gated8(X, G, c, x_a16, g_a16, fuse_gate);
                #pragma unroll
                for (int q = 0; q < P; ++q) {
                    nan_m[q] |= fp8_word_nan_mask(wv[q].x) | fp8_word_nan_mask(wv[q].y);
                    const float4 w0 = dense_fp8_unpack4_div256_perm(wv[q].x);
                    const float4 w1 = dense_fp8_unpack4_div256_perm(wv[q].y);
                    acc[q][0] += fp8_dot8_decoded(w0, w1, xv);
                    wv[q] = wv_n[q];
                }
            }
        }
    } else {
        for (uint32_t c = lane; c < k8; c += kWaveSize) {
            float4 w0[P], w1[P];
            #pragma unroll
            for (int q = 0; q < P; ++q) {
                const uint2 wv = load_u2_bytes(wr[q] + static_cast<uint64_t>(c) * 8ULL, w_a8);
                nan_m[q] |= fp8_word_nan_mask(wv.x) | fp8_word_nan_mask(wv.y);
                w0[q] = dense_fp8_unpack4_div256_perm(wv.x);
                w1[q] = dense_fp8_unpack4_div256_perm(wv.y);
            }
            #pragma unroll
            for (int m = 0; m < MB; ++m) {
                if (static_cast<uint32_t>(m) < m_valid) {
                    const uint4 xv = load_x_gated8(X + static_cast<uint64_t>(m) * K,
                                                   G ? (G + static_cast<uint64_t>(m) * K) : nullptr,
                                                   c, x_a16, g_a16, fuse_gate);
                    #pragma unroll
                    for (int q = 0; q < P; ++q) {
                        acc[q][m] += fp8_dot8_decoded(w0[q], w1[q], xv);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int q = 0; q < P; ++q) {
        const uint32_t any_nan = wave32_or_u32(nan_m[q] & 0x80808080u);
        #pragma unroll
        for (int m = 0; m < MB; ++m) {
            if (static_cast<uint32_t>(m) < m_valid) {
                const float s = wave32_sum(acc[q][m]);
                out_totals[q * MB + m] = (any_nan != 0u)
                    ? __uint_as_float(0x7FC00000u)
                    : ((s * 256.0f) * sc[q]);
            }
        }
    }
}

template <int MB>
__device__ __forceinline__ void dense_row8_nvfp4(const uint8_t*  wr,
                                                 const uint8_t*  br,
                                                 const uint16_t* X,
                                                 const uint16_t* G,
                                                 uint32_t K,
                                                 bool x_a16,
                                                 bool w_a16,
                                                 bool s_even,
                                                 bool g_a16,
                                                 bool fuse_gate,
                                                 uint32_t m_valid,
                                                 uint32_t li,
                                                 float* acc) {
    #pragma unroll
    for (int m = 0; m < MB; ++m) acc[m] = 0.0f;

    const uint32_t nc32 = K >> 5;
    if (li < nc32) {
        if constexpr (MB == 1) {
            if (w_a16 && x_a16 && s_even && !fuse_gate) {
                const uint4*    __restrict__ w4p = reinterpret_cast<const uint4*>(wr);
                const uint16_t* __restrict__ s2p = reinterpret_cast<const uint16_t*>(br);
                const uint4*    __restrict__ x4p = reinterpret_cast<const uint4*>(X);
                uint4    w4  = w4p[li];
                uint16_t s16 = s2p[li];
                #pragma nounroll
                for (uint32_t c = li; c < nc32; c += 8u) {
                    const uint32_t cn = c + 8u;
                    uint4    w4_n{};
                    uint16_t s16_n = 0u;
                    if (cn < nc32) {
                        w4_n  = w4p[cn];
                        s16_n = s2p[cn];
                    }
                    const float sb0 = dense_fp8_e4m3_to_f32_perm(s16 & 0xFFu);
                    const float sb1 = dense_fp8_e4m3_to_f32_perm(s16 >> 8);
                    float4 w0, w1, w2, w3, xa0, xa1, xb0, xb1;
                    dense_nv_unpack8_f4_perm(w4.x, w0, w1);
                    dense_nv_unpack8_f4_perm(w4.y, w2, w3);
                    bf_unpack8_f4(x4p[4u * c + 0u], xa0, xa1);
                    bf_unpack8_f4(x4p[4u * c + 1u], xb0, xb1);
                    acc[0] = nv_dot16_decoded(w0, w1, w2, w3, sb0, xa0, xa1, xb0, xb1, acc[0]);
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    dense_nv_unpack8_f4_perm(w4.z, w0, w1);
                    dense_nv_unpack8_f4_perm(w4.w, w2, w3);
                    bf_unpack8_f4(x4p[4u * c + 2u], xa0, xa1);
                    bf_unpack8_f4(x4p[4u * c + 3u], xb0, xb1);
                    acc[0] = nv_dot16_decoded(w0, w1, w2, w3, sb1, xa0, xa1, xb0, xb1, acc[0]);
                    w4 = w4_n; s16 = s16_n;
                }
            } else {
                uint4    w4  = load_u4_bytes(wr + static_cast<uint64_t>(li) * 16ULL, w_a16);
                uint16_t s16 = load_u16_bytes(br + static_cast<uint64_t>(li) * 2ULL, s_even);
                for (uint32_t c = li; c < nc32; c += 8u) {
                    const uint32_t cn = c + 8u;
                    uint4    w4_n{};
                    uint16_t s16_n = 0u;
                    if (cn < nc32) {
                        w4_n  = load_u4_bytes(wr + static_cast<uint64_t>(cn) * 16ULL, w_a16);
                        s16_n = load_u16_bytes(br + static_cast<uint64_t>(cn) * 2ULL, s_even);
                    }
                    const float sb0 = dense_fp8_e4m3_to_f32_perm(s16 & 0xFFu);
                    const float sb1 = dense_fp8_e4m3_to_f32_perm(s16 >> 8);
                    float4 w0, w1, w2, w3, xa0, xa1, xb0, xb1;
                    dense_nv_unpack8_f4_perm(w4.x, w0, w1);
                    dense_nv_unpack8_f4_perm(w4.y, w2, w3);
                    bf_unpack8_f4(load_x_gated8(X, G, 4u * c + 0u, x_a16, g_a16, fuse_gate), xa0, xa1);
                    bf_unpack8_f4(load_x_gated8(X, G, 4u * c + 1u, x_a16, g_a16, fuse_gate), xb0, xb1);
                    acc[0] = nv_dot16_decoded(w0, w1, w2, w3, sb0, xa0, xa1, xb0, xb1, acc[0]);
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    dense_nv_unpack8_f4_perm(w4.z, w0, w1);
                    dense_nv_unpack8_f4_perm(w4.w, w2, w3);
                    bf_unpack8_f4(load_x_gated8(X, G, 4u * c + 2u, x_a16, g_a16, fuse_gate), xa0, xa1);
                    bf_unpack8_f4(load_x_gated8(X, G, 4u * c + 3u, x_a16, g_a16, fuse_gate), xb0, xb1);
                    acc[0] = nv_dot16_decoded(w0, w1, w2, w3, sb1, xa0, xa1, xb0, xb1, acc[0]);
                    w4 = w4_n; s16 = s16_n;
                }
            }
        } else {
            uint4    w4  = load_u4_bytes(wr + static_cast<uint64_t>(li) * 16ULL, w_a16);
            uint16_t s16 = load_u16_bytes(br + static_cast<uint64_t>(li) * 2ULL, s_even);
            for (uint32_t c = li; c < nc32; c += 8u) {
                const uint32_t cn = c + 8u;
                uint4    w4_n{};
                uint16_t s16_n = 0u;
                if (cn < nc32) {
                    w4_n  = load_u4_bytes(wr + static_cast<uint64_t>(cn) * 16ULL, w_a16);
                    s16_n = load_u16_bytes(br + static_cast<uint64_t>(cn) * 2ULL, s_even);
                }
                const float sb0 = dense_fp8_e4m3_to_f32_perm(s16 & 0xFFu);
                const float sb1 = dense_fp8_e4m3_to_f32_perm(s16 >> 8);

                float4 w0, w1, w2, w3;
                dense_nv_unpack8_f4_perm(w4.x, w0, w1);
                dense_nv_unpack8_f4_perm(w4.y, w2, w3);
                #pragma unroll
                for (int m = 0; m < MB; ++m) {
                    if (static_cast<uint32_t>(m) < m_valid) {
                        const uint64_t x_off = static_cast<uint64_t>(m) * K;
                        const uint4 x0 = load_x_gated8(X + x_off, G ? (G + x_off) : nullptr, 4u * c + 0u, x_a16, g_a16, fuse_gate);
                        const uint4 x1 = load_x_gated8(X + x_off, G ? (G + x_off) : nullptr, 4u * c + 1u, x_a16, g_a16, fuse_gate);
                        float4 xa0, xa1, xb0, xb1;
                        bf_unpack8_f4(x0, xa0, xa1);
                        bf_unpack8_f4(x1, xb0, xb1);
                        acc[m] = nv_dot16_decoded(w0, w1, w2, w3, sb0, xa0, xa1, xb0, xb1, acc[m]);
                    }
                }

                dense_nv_unpack8_f4_perm(w4.z, w0, w1);
                dense_nv_unpack8_f4_perm(w4.w, w2, w3);
                #pragma unroll
                for (int m = 0; m < MB; ++m) {
                    if (static_cast<uint32_t>(m) < m_valid) {
                        const uint64_t x_off = static_cast<uint64_t>(m) * K;
                        const uint4 x2 = load_x_gated8(X + x_off, G ? (G + x_off) : nullptr, 4u * c + 2u, x_a16, g_a16, fuse_gate);
                        const uint4 x3 = load_x_gated8(X + x_off, G ? (G + x_off) : nullptr, 4u * c + 3u, x_a16, g_a16, fuse_gate);
                        float4 xa0, xa1, xb0, xb1;
                        bf_unpack8_f4(x2, xa0, xa1);
                        bf_unpack8_f4(x3, xb0, xb1);
                        acc[m] = nv_dot16_decoded(w0, w1, w2, w3, sb1, xa0, xa1, xb0, xb1, acc[m]);
                    }
                }
                w4 = w4_n; s16 = s16_n;
            }
        }
    }

    if (((K & 16u) != 0u) && (li == 0u)) {
        const uint32_t u = nc32 * 2u;
        const uint2 wv   = load_u2_bytes(wr + static_cast<uint64_t>(u) * 8ULL, false);
        const float sb   = dense_fp8_e4m3_to_f32_perm(br[u]);
        float4 w0, w1, w2, w3;
        dense_nv_unpack8_f4_perm(wv.x, w0, w1);
        dense_nv_unpack8_f4_perm(wv.y, w2, w3);
        #pragma unroll
        for (int m = 0; m < MB; ++m) {
            if (static_cast<uint32_t>(m) < m_valid) {
                const uint64_t x_off = static_cast<uint64_t>(m) * K;
                const uint4 x0 = load_x_gated8(X + x_off, G ? (G + x_off) : nullptr, 2u * u + 0u, x_a16, g_a16, fuse_gate);
                const uint4 x1 = load_x_gated8(X + x_off, G ? (G + x_off) : nullptr, 2u * u + 1u, x_a16, g_a16, fuse_gate);
                float4 xa0, xa1, xb0, xb1;
                bf_unpack8_f4(x0, xa0, xa1);
                bf_unpack8_f4(x1, xb0, xb1);
                acc[m] = nv_dot16_decoded(w0, w1, w2, w3, sb, xa0, xa1, xb0, xb1, acc[m]);
            }
        }
    }
}

// ============================================================================
// 3. Generic Single-Matrix Dense GEMV Kernels (wo_ud, wr, sink, lm_head, ctrl)
// ============================================================================
template <int MB, bool IS_P12, typename OutT, bool FUSE_GATE = false>
__global__ __launch_bounds__(128) void dense_gemv_bf16_p12_kernel(const uint8_t* __restrict__  w_bytes,
                                                                  const uint32_t* __restrict__ p12_aux,
                                                                  const uint16_t* __restrict__ X,
                                                                  const uint16_t* __restrict__ G,
                                                                  OutT* __restrict__           Y,
                                                                  DenseGemvParams              p) {
    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row0 = (blockIdx.x * 4u + sg) * 2u;
    const uint32_t m0   = blockIdx.y * static_cast<uint32_t>(MB);
    if (row0 >= p.out_rows || m0 >= p.num_rows) return;
    const uint32_t m_valid = (p.num_rows - m0 < static_cast<uint32_t>(MB)) ? (p.num_rows - m0) : static_cast<uint32_t>(MB);

    if constexpr (!FUSE_GATE) (void)G;
    float totals[2 * MB];
    dense_rows32_bf16_p12<MB, IS_P12>(
        w_bytes, p12_aux, p.out_rows, 0u, row0, p.out_rows,
        X + static_cast<uint64_t>(m0) * p.in_cols,
        FUSE_GATE ? (G ? (G + static_cast<uint64_t>(m0) * p.in_cols) : nullptr) : nullptr,
        p.in_cols,
        (p.flags & 2u) != 0u, (p.flags & 4u) != 0u,
        (p.flags & 8u) != 0u, FUSE_GATE,
        m_valid, lane, totals);

    if (lane == 0u) {
        #pragma unroll
        for (uint32_t q = 0u; q < 2u; ++q) {
            if (row0 + q < p.out_rows) {
                // Compile-time bound keeps totals[] in registers (no scratch).
                #pragma unroll
                for (int m = 0; m < MB; ++m) {
                    if (static_cast<uint32_t>(m) < m_valid) {
                        const uint64_t idx = static_cast<uint64_t>(m0 + static_cast<uint32_t>(m)) * p.out_rows + (row0 + q);
                        if constexpr (sizeof(OutT) == 2) {
                            Y[idx] = f2bf_rne(totals[q * MB + m]);
                        } else {
                            Y[idx] = totals[q * MB + m];
                        }
                    }
                }
            }
        }
    }
}

template <int MB, typename OutT>
__global__ __launch_bounds__(128) void dense_gemv_fp8_kernel(const uint8_t* __restrict__  w_fp8,
                                                             const float* __restrict__    scales,
                                                             const uint16_t* __restrict__ X,
                                                             const uint16_t* __restrict__ G,
                                                             OutT* __restrict__           Y,
                                                             DenseGemvParams              p) {
    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row0 = (blockIdx.x * 4u + sg) * 2u;
    const uint32_t m0   = blockIdx.y * static_cast<uint32_t>(MB);
    if (row0 >= p.out_rows || m0 >= p.num_rows) return;
    const uint32_t m_valid = (p.num_rows - m0 < static_cast<uint32_t>(MB)) ? (p.num_rows - m0) : static_cast<uint32_t>(MB);

    const bool w_a8 = ((p.flags & 4u) != 0u) && ((p.in_cols & 7u) == 0u);
    float totals[2 * MB];
    dense_rows32_fp8<MB>(
        w_fp8, scales, (p.flags & 32u) != 0u, 0u, row0, p.out_rows,
        X + static_cast<uint64_t>(m0) * p.in_cols,
        G ? (G + static_cast<uint64_t>(m0) * p.in_cols) : nullptr,
        p.in_cols,
        (p.flags & 2u) != 0u, w_a8,
        (p.flags & 8u) != 0u, (p.flags & 1u) != 0u,
        m_valid, lane, totals);

    if (lane == 0u) {
        #pragma unroll
        for (uint32_t q = 0u; q < 2u; ++q) {
            if (row0 + q < p.out_rows) {
                for (uint32_t m = 0u; m < m_valid; ++m) {
                    const uint64_t idx = static_cast<uint64_t>(m0 + m) * p.out_rows + (row0 + q);
                    if constexpr (sizeof(OutT) == 2) {
                        Y[idx] = f2bf_rne(totals[q * MB + m]);
                    } else {
                        Y[idx] = totals[q * MB + m];
                    }
                }
            }
        }
    }
}

template <int MB, typename OutT>
__global__ __launch_bounds__(128) void dense_gemv_nvfp4_kernel(const uint8_t* __restrict__  w_nv,
                                                               const uint8_t* __restrict__  s_e4m3,
                                                               const float* __restrict__    amax_b,
                                                               const uint16_t* __restrict__ X,
                                                               const uint16_t* __restrict__ G,
                                                               OutT* __restrict__           Y,
                                                               DenseGemvParams              p) {
    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 16u + sg * 4u + (lane >> 3);
    const uint32_t li   = lane & 7u;
    const uint32_t m0   = blockIdx.y * static_cast<uint32_t>(MB);
    if (row >= p.out_rows || m0 >= p.num_rows) return;
    const uint32_t m_valid = (p.num_rows - m0 < static_cast<uint32_t>(MB)) ? (p.num_rows - m0) : static_cast<uint32_t>(MB);

    const uint32_t K         = p.in_cols;
    const bool fuse_gate     = (p.flags & 1u) != 0u;
    const bool x_a16         = (p.flags & 2u) != 0u;
    const bool w_a16         = ((p.flags & 4u) != 0u) && ((K & 31u) == 0u);
    const bool g_a16         = (p.flags & 8u) != 0u;
    const bool amax_per_row  = (p.flags & 16u) != 0u;
    const bool s_even        = ((reinterpret_cast<uintptr_t>(s_e4m3) & 1ULL) == 0ULL) && ((K & 31u) == 0u);

    const uint8_t* wr = w_nv   + static_cast<uint64_t>(row) * (K >> 1);
    const uint8_t* br = s_e4m3 + static_cast<uint64_t>(row) * (K >> 4);
    const float gs    = nv_global_scale(amax_b[amax_per_row ? row : 0u], p.outer_denom);

    float acc[MB];
    dense_row8_nvfp4<MB>(
        wr, br,
        X + static_cast<uint64_t>(m0) * K,
        G ? (G + static_cast<uint64_t>(m0) * K) : nullptr,
        K, x_a16, w_a16, s_even, g_a16, fuse_gate, m_valid, li, acc);

    #pragma unroll
    for (int m = 0; m < MB; ++m) {
        if (static_cast<uint32_t>(m) < m_valid) {
            const float s = group8_sum(acc[m]);
            if (li == 0u) {
                const uint64_t idx = static_cast<uint64_t>(m0 + static_cast<uint32_t>(m)) * p.out_rows + row;
                if constexpr (sizeof(OutT) == 2) {
                    Y[idx] = f2bf_rne(s * gs);
                } else {
                    Y[idx] = s * gs;
                }
            }
        }
    }
}

// ============================================================================
// 4. Stacked Unified & Split `in_proj` + `kv_taps` Kernels
// ============================================================================
__device__ __forceinline__ void map_unified_inproj_row(uint32_t global_row,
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
                                                       uint32_t flags,
                                                       uint32_t& wrow_base,
                                                       uint32_t& seg_row0,
                                                       uint32_t& seg_nrows,
                                                       const uint16_t*& X_sel,
                                                       uint16_t*& Y_sel,
                                                       bool& x_a16) {
    const bool xq_a16 = (flags & 2u) != 0u;
    const bool xk_a16 = (flags & 4u) != 0u;
    const bool xv_a16 = (flags & 8u) != 0u;

    if (global_row < 3072u) {
        wrow_base = 0u;    seg_row0 = global_row;         seg_nrows = 3072u; X_sel = x_q; Y_sel = out_q;    x_a16 = xq_a16;
    } else if (global_row < 3456u) {
        wrow_base = 3072u; seg_row0 = global_row - 3072u; seg_nrows = 384u;  X_sel = x_q; Y_sel = out_r;    x_a16 = xq_a16;
    } else if (global_row < 6528u) {
        wrow_base = 3456u; seg_row0 = global_row - 3456u; seg_nrows = 3072u; X_sel = x_q; Y_sel = out_gate; x_a16 = xq_a16;
    } else if (global_row < 6552u) {
        wrow_base = 6528u; seg_row0 = global_row - 6528u; seg_nrows = 24u;   X_sel = x_q; Y_sel = out_sink; x_a16 = xq_a16;
    } else if (global_row < 7576u) {
        wrow_base = 6552u; seg_row0 = global_row - 6552u; seg_nrows = 1024u; X_sel = x_k; Y_sel = out_k;    x_a16 = xk_a16;
    } else if (global_row < 8600u) {
        wrow_base = 7576u; seg_row0 = global_row - 7576u; seg_nrows = 1024u; X_sel = x_v; Y_sel = out_v;    x_a16 = xv_a16;
    } else if (global_row < 8632u) {
        wrow_base = 8600u; seg_row0 = global_row - 8600u; seg_nrows = 32u;   X_sel = x_k; Y_sel = out_kt;   x_a16 = xk_a16;
    } else {
        wrow_base = 8632u; seg_row0 = global_row - 8632u; seg_nrows = 32u;   X_sel = x_v; Y_sel = out_vt;   x_a16 = xv_a16;
    }
}

__device__ __forceinline__ void map_main_inproj_row(uint32_t global_row,
                                                    const uint16_t* x_q,
                                                    const uint16_t* x_k,
                                                    const uint16_t* x_v,
                                                    uint16_t* out_q,
                                                    uint16_t* out_gate,
                                                    uint16_t* out_k,
                                                    uint16_t* out_v,
                                                    uint32_t flags,
                                                    uint32_t& sub_idx,
                                                    uint32_t& wrow_base,
                                                    uint32_t& seg_row0,
                                                    uint32_t& seg_nrows,
                                                    const uint16_t*& X_sel,
                                                    uint16_t*& Y_sel,
                                                    bool& x_a16) {
    if (global_row < 3072u) {
        sub_idx = 0u; wrow_base = 0u;    seg_row0 = global_row;         seg_nrows = 3072u; X_sel = x_q; Y_sel = out_q;    x_a16 = (flags & 2u) != 0u;
    } else if (global_row < 6144u) {
        sub_idx = 1u; wrow_base = 3072u; seg_row0 = global_row - 3072u; seg_nrows = 3072u; X_sel = x_q; Y_sel = out_gate; x_a16 = (flags & 2u) != 0u;
    } else if (global_row < 7168u) {
        sub_idx = 2u; wrow_base = 6144u; seg_row0 = global_row - 6144u; seg_nrows = 1024u; X_sel = x_k; Y_sel = out_k;    x_a16 = (flags & 4u) != 0u;
    } else {
        sub_idx = 3u; wrow_base = 7168u; seg_row0 = global_row - 7168u; seg_nrows = 1024u; X_sel = x_v; Y_sel = out_v;    x_a16 = (flags & 8u) != 0u;
    }
}

template <int MB, bool IS_P12>
__global__ __launch_bounds__(128) void inproj_unified_bf16_p12_kernel(const uint8_t* __restrict__  w_bytes,
                                                                      const uint32_t* __restrict__ p12_aux,
                                                                      const uint16_t* __restrict__ x_q,
                                                                      const uint16_t* __restrict__ x_k,
                                                                      const uint16_t* __restrict__ x_v,
                                                                      uint16_t* __restrict__ out_q, uint16_t* __restrict__ out_r,
                                                                      uint16_t* __restrict__ out_gate, uint16_t* __restrict__ out_sink,
                                                                      uint16_t* __restrict__ out_k, uint16_t* __restrict__ out_v,
                                                                      uint16_t* __restrict__ out_kt, uint16_t* __restrict__ out_vt,
                                                                      InProjParams p) {
    const uint32_t sg         = threadIdx.x >> 5;
    const uint32_t lane       = threadIdx.x & 31u;
    const uint32_t global_row = (blockIdx.x * 4u + sg) * 2u;
    const uint32_t m0         = blockIdx.y * static_cast<uint32_t>(MB);
    if (global_row >= p.total_out_rows || m0 >= p.num_rows) return;
    const uint32_t m_valid = (p.num_rows - m0 < static_cast<uint32_t>(MB)) ? (p.num_rows - m0) : static_cast<uint32_t>(MB);

    uint32_t wrow_base, seg_row0, seg_nrows;
    const uint16_t* X_sel;
    uint16_t* Y_sel;
    bool x_a16;
    map_unified_inproj_row(global_row, x_q, x_k, x_v, out_q, out_r, out_gate, out_sink,
                           out_k, out_v, out_kt, out_vt, p.flags,
                           wrow_base, seg_row0, seg_nrows, X_sel, Y_sel, x_a16);

    float totals[2 * MB];
    dense_rows32_bf16_p12<MB, IS_P12>(
        w_bytes, p12_aux, p.total_out_rows, wrow_base, seg_row0, seg_nrows,
        X_sel + static_cast<uint64_t>(m0) * p.in_cols, nullptr, p.in_cols,
        x_a16, (p.flags & 16u) != 0u, false, false, m_valid, lane, totals);

    if (lane == 0u) {
        #pragma unroll
        for (uint32_t q = 0u; q < 2u; ++q) {
            if (seg_row0 + q < seg_nrows) {
                for (uint32_t m = 0u; m < m_valid; ++m) {
                    Y_sel[static_cast<uint64_t>(m0 + m) * seg_nrows + (seg_row0 + q)] = f2bf_rne(totals[q * MB + m]);
                }
            }
        }
    }
}

template <int MB>
__global__ void inproj_unified_fp8_kernel(const uint8_t*  w_fp8,
                                          const float*    scales,
                                          const uint16_t* x_q,
                                          const uint16_t* x_k,
                                          const uint16_t* x_v,
                                          uint16_t* out_q, uint16_t* out_r,
                                          uint16_t* out_gate, uint16_t* out_sink,
                                          uint16_t* out_k, uint16_t* out_v,
                                          uint16_t* out_kt, uint16_t* out_vt,
                                          InProjParams p) {
    const uint32_t sg         = threadIdx.x >> 5;
    const uint32_t lane       = threadIdx.x & 31u;
    const uint32_t global_row = (blockIdx.x * 4u + sg) * 2u;
    const uint32_t m0         = blockIdx.y * static_cast<uint32_t>(MB);
    if (global_row >= p.total_out_rows || m0 >= p.num_rows) return;
    const uint32_t m_valid = (p.num_rows - m0 < static_cast<uint32_t>(MB)) ? (p.num_rows - m0) : static_cast<uint32_t>(MB);

    uint32_t wrow_base, seg_row0, seg_nrows;
    const uint16_t* X_sel;
    uint16_t* Y_sel;
    bool x_a16;
    map_unified_inproj_row(global_row, x_q, x_k, x_v, out_q, out_r, out_gate, out_sink,
                           out_k, out_v, out_kt, out_vt, p.flags,
                           wrow_base, seg_row0, seg_nrows, X_sel, Y_sel, x_a16);

    const bool w_a8 = ((p.flags & 16u) != 0u) && ((p.in_cols & 7u) == 0u);
    float totals[2 * MB];
    dense_rows32_fp8<MB>(
        w_fp8, scales, (p.flags & 128u) != 0u, wrow_base, seg_row0, seg_nrows,
        X_sel + static_cast<uint64_t>(m0) * p.in_cols, nullptr, p.in_cols,
        x_a16, w_a8, false, false, m_valid, lane, totals);

    if (lane == 0u) {
        #pragma unroll
        for (uint32_t q = 0u; q < 2u; ++q) {
            if (seg_row0 + q < seg_nrows) {
                for (uint32_t m = 0u; m < m_valid; ++m) {
                    Y_sel[static_cast<uint64_t>(m0 + m) * seg_nrows + (seg_row0 + q)] = f2bf_rne(totals[q * MB + m]);
                }
            }
        }
    }
}

template <int MB>
__global__ void inproj_unified_nvfp4_kernel(const uint8_t*  w_nv,
                                            const uint8_t*  s_e4m3,
                                            const float*    amax_b,
                                            const uint16_t* x_q,
                                            const uint16_t* x_k,
                                            const uint16_t* x_v,
                                            uint16_t* out_q, uint16_t* out_r,
                                            uint16_t* out_gate, uint16_t* out_sink,
                                            uint16_t* out_k, uint16_t* out_v,
                                            uint16_t* out_kt, uint16_t* out_vt,
                                            InProjParams p) {
    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gr   = blockIdx.x * 16u + sg * 4u + (lane >> 3);
    const uint32_t li   = lane & 7u;
    const uint32_t m0   = blockIdx.y * static_cast<uint32_t>(MB);
    if (gr >= p.total_out_rows || m0 >= p.num_rows) return;
    const uint32_t m_valid = (p.num_rows - m0 < static_cast<uint32_t>(MB)) ? (p.num_rows - m0) : static_cast<uint32_t>(MB);

    uint32_t wrow_base, seg_row0, seg_nrows;
    const uint16_t* X_sel;
    uint16_t* Y_sel;
    bool x_a16;
    map_unified_inproj_row(gr, x_q, x_k, x_v, out_q, out_r, out_gate, out_sink,
                           out_k, out_v, out_kt, out_vt, p.flags,
                           wrow_base, seg_row0, seg_nrows, X_sel, Y_sel, x_a16);

    const uint32_t K         = p.in_cols;
    const bool w_a16         = ((p.flags & 16u) != 0u) && ((K & 31u) == 0u);
    const bool s_even        = ((reinterpret_cast<uintptr_t>(s_e4m3) & 1ULL) == 0ULL) && ((K & 31u) == 0u);
    const uint32_t amax_mode = (p.flags >> 5) & 3u;
    const uint32_t ai        = (amax_mode == 2u) ? gr : 0u;
    const float gs           = nv_global_scale(amax_b[ai], p.outer_denom);

    float acc[MB];
    dense_row8_nvfp4<MB>(
        w_nv + static_cast<uint64_t>(gr) * (K >> 1),
        s_e4m3 + static_cast<uint64_t>(gr) * (K >> 4),
        X_sel + static_cast<uint64_t>(m0) * K, nullptr,
        K, x_a16, w_a16, s_even, false, false, m_valid, li, acc);

    #pragma unroll
    for (int m = 0; m < MB; ++m) {
        if (static_cast<uint32_t>(m) < m_valid) {
            const float s = group8_sum(acc[m]);
            if (li == 0u) {
                Y_sel[static_cast<uint64_t>(m0 + static_cast<uint32_t>(m)) * seg_nrows + seg_row0] = f2bf_rne(s * gs);
            }
        }
    }
}

template <int MB, bool IS_P12>
__global__ void inproj_main_bf16_p12_kernel(const uint8_t*  w_bytes,
                                            const uint32_t* p12_aux,
                                            const uint16_t* x_q,
                                            const uint16_t* x_k,
                                            const uint16_t* x_v,
                                            uint16_t* out_q, uint16_t* out_gate,
                                            uint16_t* out_k, uint16_t* out_v,
                                            InProjParams p) {
    const uint32_t sg         = threadIdx.x >> 5;
    const uint32_t lane       = threadIdx.x & 31u;
    const uint32_t global_row = (blockIdx.x * 4u + sg) * 2u;
    const uint32_t m0         = blockIdx.y * static_cast<uint32_t>(MB);
    if (global_row >= kInProjMainRows || m0 >= p.num_rows) return;
    const uint32_t m_valid = (p.num_rows - m0 < static_cast<uint32_t>(MB)) ? (p.num_rows - m0) : static_cast<uint32_t>(MB);

    uint32_t sub_idx, wrow_base, seg_row0, seg_nrows;
    const uint16_t* X_sel;
    uint16_t* Y_sel;
    bool x_a16;
    map_main_inproj_row(global_row, x_q, x_k, x_v, out_q, out_gate, out_k, out_v, p.flags,
                        sub_idx, wrow_base, seg_row0, seg_nrows, X_sel, Y_sel, x_a16);

    float totals[2 * MB];
    dense_rows32_bf16_p12<MB, IS_P12>(
        w_bytes, p12_aux, kInProjMainRows, wrow_base, seg_row0, seg_nrows,
        X_sel + static_cast<uint64_t>(m0) * p.in_cols, nullptr, p.in_cols,
        x_a16, (p.flags & 16u) != 0u, false, false, m_valid, lane, totals);

    if (lane == 0u) {
        #pragma unroll
        for (uint32_t q = 0u; q < 2u; ++q) {
            if (seg_row0 + q < seg_nrows) {
                for (uint32_t m = 0u; m < m_valid; ++m) {
                    Y_sel[static_cast<uint64_t>(m0 + m) * seg_nrows + (seg_row0 + q)] = f2bf_rne(totals[q * MB + m]);
                }
            }
        }
    }
}

template <int MB>
__global__ void inproj_main_fp8_kernel(const uint8_t*  w_fp8,
                                       const float*    scales,
                                       const uint16_t* x_q,
                                       const uint16_t* x_k,
                                       const uint16_t* x_v,
                                       uint16_t* out_q, uint16_t* out_gate,
                                       uint16_t* out_k, uint16_t* out_v,
                                       InProjParams p) {
    const uint32_t sg         = threadIdx.x >> 5;
    const uint32_t lane       = threadIdx.x & 31u;
    const uint32_t global_row = (blockIdx.x * 4u + sg) * 2u;
    const uint32_t m0         = blockIdx.y * static_cast<uint32_t>(MB);
    if (global_row >= kInProjMainRows || m0 >= p.num_rows) return;
    const uint32_t m_valid = (p.num_rows - m0 < static_cast<uint32_t>(MB)) ? (p.num_rows - m0) : static_cast<uint32_t>(MB);

    uint32_t sub_idx, wrow_base, seg_row0, seg_nrows;
    const uint16_t* X_sel;
    uint16_t* Y_sel;
    bool x_a16;
    map_main_inproj_row(global_row, x_q, x_k, x_v, out_q, out_gate, out_k, out_v, p.flags,
                        sub_idx, wrow_base, seg_row0, seg_nrows, X_sel, Y_sel, x_a16);

    const bool w_a8 = ((p.flags & 16u) != 0u) && ((p.in_cols & 7u) == 0u);
    float totals[2 * MB];
    dense_rows32_fp8<MB>(
        w_fp8, scales, (p.flags & 128u) != 0u, wrow_base, seg_row0, seg_nrows,
        X_sel + static_cast<uint64_t>(m0) * p.in_cols, nullptr, p.in_cols,
        x_a16, w_a8, false, false, m_valid, lane, totals);

    if (lane == 0u) {
        #pragma unroll
        for (uint32_t q = 0u; q < 2u; ++q) {
            if (seg_row0 + q < seg_nrows) {
                for (uint32_t m = 0u; m < m_valid; ++m) {
                    Y_sel[static_cast<uint64_t>(m0 + m) * seg_nrows + (seg_row0 + q)] = f2bf_rne(totals[q * MB + m]);
                }
            }
        }
    }
}

template <int MB>
__global__ __launch_bounds__(128) void inproj_main_nvfp4_kernel(const uint8_t* __restrict__  w_nv,
                                                                const uint8_t* __restrict__  s_e4m3,
                                                                const float* __restrict__    amax_b,
                                                                const uint16_t* __restrict__ x_q,
                                                                const uint16_t* __restrict__ x_k,
                                                                const uint16_t* __restrict__ x_v,
                                                                uint16_t* __restrict__ out_q, uint16_t* __restrict__ out_gate,
                                                                uint16_t* __restrict__ out_k, uint16_t* __restrict__ out_v,
                                                                InProjParams p) {
    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gr   = blockIdx.x * 16u + sg * 4u + (lane >> 3);
    const uint32_t li   = lane & 7u;
    const uint32_t m0   = blockIdx.y * static_cast<uint32_t>(MB);
    if (gr >= kInProjMainRows || m0 >= p.num_rows) return;
    const uint32_t m_valid = (p.num_rows - m0 < static_cast<uint32_t>(MB)) ? (p.num_rows - m0) : static_cast<uint32_t>(MB);

    uint32_t sub_idx, wrow_base, seg_row0, seg_nrows;
    const uint16_t* X_sel;
    uint16_t* Y_sel;
    bool x_a16;
    map_main_inproj_row(gr, x_q, x_k, x_v, out_q, out_gate, out_k, out_v, p.flags,
                        sub_idx, wrow_base, seg_row0, seg_nrows, X_sel, Y_sel, x_a16);

    const uint32_t K         = p.in_cols;
    const bool w_a16         = ((p.flags & 16u) != 0u) && ((K & 31u) == 0u);
    const bool s_even        = ((reinterpret_cast<uintptr_t>(s_e4m3) & 1ULL) == 0ULL) && ((K & 31u) == 0u);
    const uint32_t amax_mode = (p.flags >> 5) & 3u;
    const uint32_t ai        = (amax_mode == 2u) ? gr : ((amax_mode == 1u) ? sub_idx : 0u);
    const float gs           = nv_global_scale(amax_b[ai], p.outer_denom);

    float acc[MB];
    dense_row8_nvfp4<MB>(
        w_nv + static_cast<uint64_t>(gr) * (K >> 1),
        s_e4m3 + static_cast<uint64_t>(gr) * (K >> 4),
        X_sel + static_cast<uint64_t>(m0) * K, nullptr,
        K, x_a16, w_a16, s_even, false, false, m_valid, li, acc);

    #pragma unroll
    for (int m = 0; m < MB; ++m) {
        if (static_cast<uint32_t>(m) < m_valid) {
            const float s = group8_sum(acc[m]);
            if (li == 0u) {
                Y_sel[static_cast<uint64_t>(m0 + static_cast<uint32_t>(m)) * seg_nrows + seg_row0] = f2bf_rne(s * gs);
            }
        }
    }
}

template <int MB, bool IS_P12>
__global__ void kv_taps_bf16_p12_kernel(const uint8_t*  w_bytes,
                                        const uint32_t* p12_aux,
                                        const uint16_t* x_k,
                                        const uint16_t* x_v,
                                        uint16_t* out_kt,
                                        uint16_t* out_vt,
                                        InProjParams p) {
    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gr   = (blockIdx.x * 4u + sg) * 2u;
    const uint32_t m0   = blockIdx.y * static_cast<uint32_t>(MB);
    if (gr >= 64u || m0 >= p.num_rows) return;
    const uint32_t m_valid = (p.num_rows - m0 < static_cast<uint32_t>(MB)) ? (p.num_rows - m0) : static_cast<uint32_t>(MB);

    const bool is_v          = (gr >= 32u);
    const uint32_t wrow_base = is_v ? 32u : 0u;
    const uint32_t seg_row0  = gr - wrow_base;
    const uint16_t* X_sel    = is_v ? x_v : x_k;
    uint16_t* Y_sel          = is_v ? out_vt : out_kt;
    const bool x_a16         = is_v ? ((p.flags & 8u) != 0u) : ((p.flags & 4u) != 0u);

    float totals[2 * MB];
    dense_rows32_bf16_p12<MB, IS_P12>(
        w_bytes, p12_aux, 64u, wrow_base, seg_row0, 32u,
        X_sel + static_cast<uint64_t>(m0) * p.in_cols, nullptr, p.in_cols,
        x_a16, (p.flags & 16u) != 0u, false, false, m_valid, lane, totals);

    if (lane == 0u) {
        #pragma unroll
        for (uint32_t q = 0u; q < 2u; ++q) {
            if (seg_row0 + q < 32u) {
                for (uint32_t m = 0u; m < m_valid; ++m) {
                    Y_sel[static_cast<uint64_t>(m0 + m) * 32ULL + (seg_row0 + q)] = f2bf_rne(totals[q * MB + m]);
                }
            }
        }
    }
}

template <int MB>
__global__ void kv_taps_fp8_kernel(const uint8_t*  w_fp8,
                                   const float*    scales,
                                   const uint16_t* x_k,
                                   const uint16_t* x_v,
                                   uint16_t* out_kt,
                                   uint16_t* out_vt,
                                   InProjParams p) {
    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gr   = (blockIdx.x * 4u + sg) * 2u;
    const uint32_t m0   = blockIdx.y * static_cast<uint32_t>(MB);
    if (gr >= 64u || m0 >= p.num_rows) return;
    const uint32_t m_valid = (p.num_rows - m0 < static_cast<uint32_t>(MB)) ? (p.num_rows - m0) : static_cast<uint32_t>(MB);

    const bool is_v          = (gr >= 32u);
    const uint32_t wrow_base = is_v ? 32u : 0u;
    const uint32_t seg_row0  = gr - wrow_base;
    const uint16_t* X_sel    = is_v ? x_v : x_k;
    uint16_t* Y_sel          = is_v ? out_vt : out_kt;
    const bool x_a16         = is_v ? ((p.flags & 8u) != 0u) : ((p.flags & 4u) != 0u);
    const bool w_a8          = ((p.flags & 16u) != 0u) && ((p.in_cols & 7u) == 0u);

    float totals[2 * MB];
    dense_rows32_fp8<MB>(
        w_fp8, scales, (p.flags & 128u) != 0u, wrow_base, seg_row0, 32u,
        X_sel + static_cast<uint64_t>(m0) * p.in_cols, nullptr, p.in_cols,
        x_a16, w_a8, false, false, m_valid, lane, totals);

    if (lane == 0u) {
        #pragma unroll
        for (uint32_t q = 0u; q < 2u; ++q) {
            if (seg_row0 + q < 32u) {
                for (uint32_t m = 0u; m < m_valid; ++m) {
                    Y_sel[static_cast<uint64_t>(m0 + m) * 32ULL + (seg_row0 + q)] = f2bf_rne(totals[q * MB + m]);
                }
            }
        }
    }
}

template <int MB>
__global__ void kv_taps_nvfp4_kernel(const uint8_t*  w_nv,
                                     const uint8_t*  s_e4m3,
                                     const float*    amax_b,
                                     const uint16_t* x_k,
                                     const uint16_t* x_v,
                                     uint16_t* out_kt,
                                     uint16_t* out_vt,
                                     InProjParams p) {
    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gr   = blockIdx.x * 16u + sg * 4u + (lane >> 3);
    const uint32_t li   = lane & 7u;
    const uint32_t m0   = blockIdx.y * static_cast<uint32_t>(MB);
    if (gr >= 64u || m0 >= p.num_rows) return;
    const uint32_t m_valid = (p.num_rows - m0 < static_cast<uint32_t>(MB)) ? (p.num_rows - m0) : static_cast<uint32_t>(MB);

    const bool is_v          = (gr >= 32u);
    const uint32_t seg_row0  = is_v ? (gr - 32u) : gr;
    const uint16_t* X_sel    = is_v ? x_v : x_k;
    uint16_t* Y_sel          = is_v ? out_vt : out_kt;
    const bool x_a16         = is_v ? ((p.flags & 8u) != 0u) : ((p.flags & 4u) != 0u);
    const uint32_t K         = p.in_cols;
    const bool w_a16         = ((p.flags & 16u) != 0u) && ((K & 31u) == 0u);
    const bool s_even        = ((reinterpret_cast<uintptr_t>(s_e4m3) & 1ULL) == 0ULL) && ((K & 31u) == 0u);
    const uint32_t amax_mode = (p.flags >> 5) & 3u;
    const uint32_t ai        = (amax_mode == 2u) ? gr : 0u;
    const float gs           = nv_global_scale(amax_b[ai], p.outer_denom);

    float acc[MB];
    dense_row8_nvfp4<MB>(
        w_nv + static_cast<uint64_t>(gr) * (K >> 1),
        s_e4m3 + static_cast<uint64_t>(gr) * (K >> 4),
        X_sel + static_cast<uint64_t>(m0) * K, nullptr,
        K, x_a16, w_a16, s_even, false, false, m_valid, li, acc);

    #pragma unroll
    for (int m = 0; m < MB; ++m) {
        if (static_cast<uint32_t>(m) < m_valid) {
            const float s = group8_sum(acc[m]);
            if (li == 0u) {
                Y_sel[static_cast<uint64_t>(m0 + static_cast<uint32_t>(m)) * 32ULL + seg_row0] = f2bf_rne(s * gs);
            }
        }
    }
}

// ============================================================================
// 4b. Phase 6 Fused `c=1` (`R = 1..8` / `exact_rows`) Split-Sensitive `in_proj` Aux Kernel
//     Fuses `w_r [384] + w_sink [24] [+ w_kv_taps [64]]` into ONE kernel launch calling
//     exact `dense_rows32_*` / `dense_row8_nvfp4` -> 0-bit-diff `rows_exact`, -56..104 launches/step!
// ============================================================================
template <int MB, bool IS_P12>
__global__ __launch_bounds__(128) void inproj_aux_bf16_p12_kernel(
    const uint8_t* wr_bytes, const uint32_t* wr_aux, uint32_t wr_flags,
    const uint8_t* ws_bytes, const uint32_t* ws_aux, uint32_t ws_flags,
    const uint8_t* wt_bytes, const uint32_t* wt_aux, uint32_t wt_flags, bool has_taps,
    const uint16_t* x_q, const uint16_t* x_k, const uint16_t* x_v,
    uint16_t* out_r, uint16_t* out_sink, uint16_t* out_kt, uint16_t* out_vt,
    uint32_t num_rows, uint32_t in_cols, uint32_t x_flags) {
    const uint32_t bx      = blockIdx.x;
    const uint32_t nblks   = has_taps ? 59u : 51u;
    const uint32_t m0      = blockIdx.y * static_cast<uint32_t>(MB);
    if (bx >= nblks || m0 >= num_rows) return;
    const uint32_t sg      = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t m_valid = (num_rows - m0 < static_cast<uint32_t>(MB)) ? (num_rows - m0) : static_cast<uint32_t>(MB);

    const uint8_t*  w_bytes;
    const uint32_t* w_aux;
    const uint16_t* X_sel;
    uint16_t*       Y_sel;
    uint32_t        total_nrows, wrow_base, seg_row0, seg_nrows;
    bool            x_a16, w_a16;

    if (bx < 48u) {
        w_bytes = wr_bytes; w_aux = wr_aux; X_sel = x_q; Y_sel = out_r;
        total_nrows = 384u; wrow_base = 0u; seg_row0 = (bx * 4u + sg) * 2u; seg_nrows = 384u;
        x_a16 = (x_flags & 2u) != 0u; w_a16 = (wr_flags & 4u) != 0u;
    } else if (bx < 51u) {
        w_bytes = ws_bytes; w_aux = ws_aux; X_sel = x_q; Y_sel = out_sink;
        total_nrows = 24u; wrow_base = 0u; seg_row0 = ((bx - 48u) * 4u + sg) * 2u; seg_nrows = 24u;
        x_a16 = (x_flags & 2u) != 0u; w_a16 = (ws_flags & 4u) != 0u;
    } else if (bx < 55u) {
        w_bytes = wt_bytes; w_aux = wt_aux; X_sel = x_k; Y_sel = out_kt;
        total_nrows = 64u; wrow_base = 0u; seg_row0 = ((bx - 51u) * 4u + sg) * 2u; seg_nrows = 32u;
        x_a16 = (x_flags & 4u) != 0u; w_a16 = (wt_flags & 4u) != 0u;
    } else {
        w_bytes = wt_bytes; w_aux = wt_aux; X_sel = x_v; Y_sel = out_vt;
        total_nrows = 64u; wrow_base = 32u; seg_row0 = ((bx - 55u) * 4u + sg) * 2u; seg_nrows = 32u;
        x_a16 = (x_flags & 8u) != 0u; w_a16 = (wt_flags & 4u) != 0u;
    }

    float totals[2 * MB];
    dense_rows32_bf16_p12<MB, IS_P12>(
        w_bytes, w_aux, total_nrows, wrow_base, seg_row0, seg_nrows,
        X_sel + static_cast<uint64_t>(m0) * in_cols, nullptr, in_cols,
        x_a16, w_a16, false, false, m_valid, lane, totals);

    if (lane == 0u) {
        #pragma unroll
        for (uint32_t q = 0u; q < 2u; ++q) {
            if (seg_row0 + q < seg_nrows) {
                for (uint32_t m = 0u; m < m_valid; ++m) {
                    Y_sel[static_cast<uint64_t>(m0 + m) * seg_nrows + (seg_row0 + q)] = f2bf_rne(totals[q * MB + m]);
                }
            }
        }
    }
}

template <int MB>
__global__ __launch_bounds__(128) void inproj_aux_fp8_kernel(
    const uint8_t* wr_fp8, const float* wr_scales, uint32_t wr_flags,
    const uint8_t* ws_fp8, const float* ws_scales, uint32_t ws_flags,
    const uint8_t* wt_fp8, const float* wt_scales, uint32_t wt_flags, bool has_taps,
    const uint16_t* x_q, const uint16_t* x_k, const uint16_t* x_v,
    uint16_t* out_r, uint16_t* out_sink, uint16_t* out_kt, uint16_t* out_vt,
    uint32_t num_rows, uint32_t in_cols, uint32_t x_flags) {
    const uint32_t bx      = blockIdx.x;
    const uint32_t nblks   = has_taps ? 59u : 51u;
    const uint32_t m0      = blockIdx.y * static_cast<uint32_t>(MB);
    if (bx >= nblks || m0 >= num_rows) return;
    const uint32_t sg      = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t m_valid = (num_rows - m0 < static_cast<uint32_t>(MB)) ? (num_rows - m0) : static_cast<uint32_t>(MB);

    const uint8_t*  w_fp8;
    const float*    w_scales;
    const uint16_t* X_sel;
    uint16_t*       Y_sel;
    uint32_t        wrow_base, seg_row0, seg_nrows, w_flags;
    bool            x_a16;

    if (bx < 48u) {
        w_fp8 = wr_fp8; w_scales = wr_scales; w_flags = wr_flags; X_sel = x_q; Y_sel = out_r;
        wrow_base = 0u; seg_row0 = (bx * 4u + sg) * 2u; seg_nrows = 384u; x_a16 = (x_flags & 2u) != 0u;
    } else if (bx < 51u) {
        w_fp8 = ws_fp8; w_scales = ws_scales; w_flags = ws_flags; X_sel = x_q; Y_sel = out_sink;
        wrow_base = 0u; seg_row0 = ((bx - 48u) * 4u + sg) * 2u; seg_nrows = 24u; x_a16 = (x_flags & 2u) != 0u;
    } else if (bx < 55u) {
        w_fp8 = wt_fp8; w_scales = wt_scales; w_flags = wt_flags; X_sel = x_k; Y_sel = out_kt;
        wrow_base = 0u; seg_row0 = ((bx - 51u) * 4u + sg) * 2u; seg_nrows = 32u; x_a16 = (x_flags & 4u) != 0u;
    } else {
        w_fp8 = wt_fp8; w_scales = wt_scales; w_flags = wt_flags; X_sel = x_v; Y_sel = out_vt;
        wrow_base = 32u; seg_row0 = ((bx - 55u) * 4u + sg) * 2u; seg_nrows = 32u; x_a16 = (x_flags & 8u) != 0u;
    }

    const bool w_a8 = ((w_flags & 4u) != 0u) && ((in_cols & 7u) == 0u);
    const bool spr  = (w_flags & 32u) != 0u;

    float totals[2 * MB];
    dense_rows32_fp8<MB>(
        w_fp8, w_scales, spr, wrow_base, seg_row0, seg_nrows,
        X_sel + static_cast<uint64_t>(m0) * in_cols, nullptr, in_cols,
        x_a16, w_a8, false, false, m_valid, lane, totals);

    if (lane == 0u) {
        #pragma unroll
        for (uint32_t q = 0u; q < 2u; ++q) {
            if (seg_row0 + q < seg_nrows) {
                for (uint32_t m = 0u; m < m_valid; ++m) {
                    Y_sel[static_cast<uint64_t>(m0 + m) * seg_nrows + (seg_row0 + q)] = f2bf_rne(totals[q * MB + m]);
                }
            }
        }
    }
}

template <int MB>
__global__ __launch_bounds__(128) void inproj_aux_nvfp4_kernel(
    const uint8_t* wr_nv, const uint8_t* wr_sc, const float* wr_amax, uint32_t wr_flags, float wr_denom,
    const uint8_t* ws_nv, const uint8_t* ws_sc, const float* ws_amax, uint32_t ws_flags, float ws_denom,
    const uint8_t* wt_nv, const uint8_t* wt_sc, const float* wt_amax, uint32_t wt_flags, float wt_denom, bool has_taps,
    const uint16_t* x_q, const uint16_t* x_k, const uint16_t* x_v,
    uint16_t* out_r, uint16_t* out_sink, uint16_t* out_kt, uint16_t* out_vt,
    uint32_t num_rows, uint32_t in_cols, uint32_t x_flags) {
    const uint32_t bx      = blockIdx.x;
    const uint32_t nblks   = has_taps ? 30u : 26u;
    const uint32_t m0      = blockIdx.y * static_cast<uint32_t>(MB);
    if (bx >= nblks || m0 >= num_rows) return;
    const uint32_t sg      = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t li      = lane & 7u;
    const uint32_t loc_r   = sg * 4u + (lane >> 3);
    const uint32_t m_valid = (num_rows - m0 < static_cast<uint32_t>(MB)) ? (num_rows - m0) : static_cast<uint32_t>(MB);

    const uint8_t*  w_nv;
    const uint8_t*  w_sc;
    const float*    w_amax;
    const uint16_t* X_sel;
    uint16_t*       Y_sel;
    uint32_t        wrow_base, seg_row0, seg_nrows, w_flags;
    float           w_denom;
    bool            x_a16;

    if (bx < 24u) {
        w_nv = wr_nv; w_sc = wr_sc; w_amax = wr_amax; w_flags = wr_flags; w_denom = wr_denom;
        X_sel = x_q; Y_sel = out_r; wrow_base = 0u; seg_row0 = bx * 16u + loc_r; seg_nrows = 384u;
        x_a16 = (x_flags & 2u) != 0u;
    } else if (bx < 26u) {
        w_nv = ws_nv; w_sc = ws_sc; w_amax = ws_amax; w_flags = ws_flags; w_denom = ws_denom;
        X_sel = x_q; Y_sel = out_sink; wrow_base = 0u; seg_row0 = (bx - 24u) * 16u + loc_r; seg_nrows = 24u;
        x_a16 = (x_flags & 2u) != 0u;
    } else if (bx < 28u) {
        w_nv = wt_nv; w_sc = wt_sc; w_amax = wt_amax; w_flags = wt_flags; w_denom = wt_denom;
        X_sel = x_k; Y_sel = out_kt; wrow_base = 0u; seg_row0 = (bx - 26u) * 16u + loc_r; seg_nrows = 32u;
        x_a16 = (x_flags & 4u) != 0u;
    } else {
        w_nv = wt_nv; w_sc = wt_sc; w_amax = wt_amax; w_flags = wt_flags; w_denom = wt_denom;
        X_sel = x_v; Y_sel = out_vt; wrow_base = 32u; seg_row0 = (bx - 28u) * 16u + loc_r; seg_nrows = 32u;
        x_a16 = (x_flags & 8u) != 0u;
    }
    if (seg_row0 >= seg_nrows) return;

    const uint32_t gr     = wrow_base + seg_row0;
    const uint32_t K      = in_cols;
    const bool     w_a16  = ((w_flags & 4u) != 0u) && ((K & 31u) == 0u);
    const bool     s_even = ((reinterpret_cast<uintptr_t>(w_sc) & 1ULL) == 0ULL) && ((K & 31u) == 0u);
    const bool     apr    = (w_flags & 16u) != 0u;
    const float    gs     = nv_global_scale(w_amax[apr ? gr : 0u], w_denom);

    float acc[MB];
    dense_row8_nvfp4<MB>(
        w_nv + static_cast<uint64_t>(gr) * (K >> 1),
        w_sc + static_cast<uint64_t>(gr) * (K >> 4),
        X_sel + static_cast<uint64_t>(m0) * K, nullptr,
        K, x_a16, w_a16, s_even, false, false, m_valid, li, acc);

    #pragma unroll
    for (int m = 0; m < MB; ++m) {
        if (static_cast<uint32_t>(m) < m_valid) {
            const float s = group8_sum(acc[m]);
            if (li == 0u) {
                Y_sel[static_cast<uint64_t>(m0 + static_cast<uint32_t>(m)) * seg_nrows + seg_row0] = f2bf_rne(s * gs);
            }
        }
    }
}

// ============================================================================
// 5. Rigorous Exact FP8 `HeadScreen` 3-Stage Pipeline (HIP Graph-Safe, Zero Atomics!)
// ============================================================================
// Workspace layout in `ws_u32`:
//   [0..63]     : tg_lkey[64]
//   [64..127]   : tg_bad[64]
//   [128]       : hn_bits
//   [192..255]  : tg_cnt[64]
//   [256..4351] : tg_cands[64 * 64]  (17,408 B total <= 20 KiB)

__device__ __forceinline__ float2 sc_lohi_exact(float a, float hn, float b) {
    const float m  = fmaf(hn, b, fabsf(a));
    const float lo = fmaf(-kScWiden, m, fmaf(-hn, b, a)) - kScTAbs;
    const float hi = fmaf(kScWiden,  m, fmaf(hn,  b, a)) + kScTAbs;
    return make_float2(lo, hi);
}

__device__ __forceinline__ uint32_t sc_compute_hn_wave0(const uint16_t* h_bf16, uint32_t D, uint32_t lane) {
    float q = 0.0f;
    uint32_t h_bad = 0u;
    for (uint32_t k = lane; k < D; k += kWaveSize) {
        const float x = bf2f(h_bf16[k]);
        h_bad |= ink_isfinite(x) ? 0u : 1u;
        q = fmaf(x, x, q);
    }
    q += __shfl_xor(q, 16, 32);
    q += __shfl_xor(q, 8, 32);
    q += __shfl_xor(q, 4, 32);
    q += __shfl_xor(q, 2, 32);
    q += __shfl_xor(q, 1, 32);
    h_bad = wave32_or_u32(h_bad);
    const float hn_v = fmaf(sqrtf(q), kScHnMargin, kScHnFloor);
    return (h_bad != 0u || !ink_isfinite(hn_v)) ? 0x7FC00000u : __float_as_uint(hn_v);
}

__global__ void screen_fp8_gemv_f32_kernel(const uint16_t* h_bf16,
                                           const uint8_t*  q_fp8,
                                           const float*    scales,
                                           uint32_t*       a_bits,
                                           uint32_t vocab_size,
                                           uint32_t hidden_size,
                                           bool x_a16,
                                           bool w_a8,
                                           bool scale_per_row) {
    __shared__ uint4 s_h[288]; // 4.5 KiB fits D <= 2304 in LDS!
    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (hidden_size <= 2304u) {
        const uint32_t k8 = hidden_size >> 3;
        for (uint32_t i = tid; i < k8; i += 256u) {
            s_h[i] = bf_load8(h_bf16 + static_cast<uint64_t>(i) * 8ULL, x_a16);
        }
        __syncthreads();
    }

    constexpr uint32_t LG = 16u;
    constexpr int      RS = 2; // 2 rows per 16-lane half-wave -> 4 rows/wave -> 32 rows/block
    const uint32_t half_sg = lane >> 4;
    const uint32_t li      = lane & 15u;
    const uint32_t nb      = (blockIdx.x * 16u + sg * 2u + half_sg) * static_cast<uint32_t>(RS);
    if (nb >= vocab_size) return;

    const uint8_t* wr[RS];
    float sc[RS];
    uint32_t nan_m[RS];
    float acc[RS];
    #pragma unroll
    for (int r = 0; r < RS; ++r) {
        const uint32_t n = (nb + static_cast<uint32_t>(r) < vocab_size) ? (nb + static_cast<uint32_t>(r)) : (vocab_size - 1u);
        wr[r]    = q_fp8 + static_cast<uint64_t>(n) * hidden_size;
        sc[r]    = scales[scale_per_row ? n : 0u];
        nan_m[r] = 0u;
        acc[r]   = 0.0f;
    }

    const uint32_t k8 = hidden_size >> 3;
    for (uint32_t c = li; c < k8; c += LG) {
        const uint4 xv = (hidden_size <= 2304u) ? s_h[c] : bf_load8(h_bf16 + static_cast<uint64_t>(c) * 8ULL, x_a16);
        #pragma unroll
        for (int r = 0; r < RS; ++r) {
            const uint2 wv = load_u2_bytes(wr[r] + static_cast<uint64_t>(c) * 8ULL, w_a8);
            nan_m[r] |= fp8_word_nan_mask(wv.x) | fp8_word_nan_mask(wv.y);
            const float4 w0 = dense_fp8_unpack4_div256_perm(wv.x);
            const float4 w1 = dense_fp8_unpack4_div256_perm(wv.y);
            acc[r] += fp8_dot8_decoded(w0, w1, xv);
        }
    }

    #pragma unroll
    for (int r = 0; r < RS; ++r) {
        const float s = group16_sum(acc[r]);
        uint32_t nm = nan_m[r] & 0x80808080u;
        nm |= __shfl_xor(nm, 1, 32);
        nm |= __shfl_xor(nm, 2, 32);
        nm |= __shfl_xor(nm, 4, 32);
        nm |= __shfl_xor(nm, 8, 32);
        if (li == 0u && (nb + static_cast<uint32_t>(r)) < vocab_size) {
            const float out_v = (s * 256.0f) * sc[r];
            a_bits[nb + static_cast<uint32_t>(r)] =
                (nm != 0u || !ink_isfinite(sc[r])) ? 0x7FC00000u : __float_as_uint(out_v);
        }
    }
}

__global__ void head_screen_pass1_kernel(const uint32_t* a_bits,
                                         const uint16_t* h_bf16,
                                         const uint32_t* b_bits,
                                         uint32_t*       ws_u32,
                                         uint32_t vocab_size,
                                         uint32_t hidden_size) {
    __shared__ uint32_t s_hn[1];
    __shared__ uint32_t s_lkey[8];
    __shared__ uint32_t s_bad[8];

    const uint32_t g    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (sg == 0u) {
        const uint32_t hnu = sc_compute_hn_wave0(h_bf16, hidden_size, lane);
        if (lane == 0u) {
            s_hn[0] = hnu;
            if (g == 0u) ws_u32[128u] = hnu;
        }
    }
    __syncthreads();

    const uint32_t hn_u = s_hn[0];
    const float    hn   = __uint_as_float(hn_u);
    uint32_t bad = ((hn_u & 0x7F800000u) == 0x7F800000u || vocab_size == 0u) ? 1u : 0u;

    const uint32_t blk = (vocab_size + kScGridTgs - 1u) / kScGridTgs;
    const uint32_t g0  = (g * blk < vocab_size) ? (g * blk) : vocab_size;
    const uint32_t g1  = (g0 + blk < vocab_size) ? (g0 + blk) : vocab_size;

    uint32_t lmax_key = 0u;
    for (uint32_t n = g0 + tid; n < g1; n += 256u) {
        const uint32_t au = a_bits[n];
        const uint32_t bu = b_bits[n];
        const bool ok_ab = ((au & 0x7F800000u) != 0x7F800000u)
                        && ((bu & 0x7F800000u) != 0x7F800000u)
                        && ((bu & 0x80000000u) == 0u);
        if (!ok_ab) { bad = 1u; continue; }
        const float an = __uint_as_float(au);
        const float bn = __uint_as_float(bu);
        const float mn = fmaf(hn, bn, fabsf(an));
        if (!ink_isfinite(mn) || !(mn <= kScMMax)) { bad = 1u; continue; }
        const float lo = sc_lohi_exact(an, hn, bn).x;
        if (!ink_isfinite(lo)) { bad = 1u; continue; }
        const uint32_t k = ink_ieee_order_key(lo);
        if (k > lmax_key) lmax_key = k;
    }

    lmax_key = wave32_max_u32(lmax_key);
    bad      = wave32_or_u32(bad);
    if (lane == 0u) {
        s_lkey[sg] = lmax_key;
        s_bad[sg]  = bad;
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t lk = 0u, bd = 0u;
        for (uint32_t j = 0u; j < 8u; ++j) {
            if (s_lkey[j] > lk) lk = s_lkey[j];
            bd |= s_bad[j];
        }
        ws_u32[g]       = lk;
        ws_u32[64u + g] = bd;
    }
}

__global__ void head_screen_pass2_kernel(const uint32_t* a_bits,
                                         const uint32_t* b_bits,
                                         uint32_t*       ws_u32,
                                         uint32_t vocab_size,
                                         uint32_t cand_cap) {
    __shared__ uint32_t s_lkey[1];
    __shared__ uint32_t s_bad[1];
    __shared__ uint32_t s_cnt[8];

    const uint32_t g    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (sg == 0u) {
        uint32_t lk = 0u, bd = 0u;
        for (uint32_t i = lane; i < kScGridTgs; i += kWaveSize) {
            const uint32_t v = ws_u32[i];
            if (v > lk) lk = v;
            bd |= ws_u32[64u + i];
        }
        lk = wave32_max_u32(lk);
        bd = wave32_or_u32(bd);
        if (lane == 0u) {
            s_lkey[0] = lk;
            s_bad[0]  = bd;
        }
    }
    __syncthreads();

    if (s_bad[0] != 0u || s_lkey[0] == 0u) {
        if (tid == 0u) ws_u32[192u + g] = 0xFFFFFFFFu;
        return;
    }

    const uint32_t C      = (cand_cap < 64u) ? cand_cap : 64u;
    const float    hn     = __uint_as_float(ws_u32[128u]);
    const uint32_t gk     = s_lkey[0];
    const uint32_t L_bits = (gk & 0x80000000u) ? (gk ^ 0x80000000u) : (~gk);
    const float    L      = __uint_as_float(L_bits);

    const uint32_t blk = (vocab_size + kScGridTgs - 1u) / kScGridTgs;
    const uint32_t g0  = (g * blk < vocab_size) ? (g * blk) : vocab_size;
    const uint32_t g1  = (g0 + blk < vocab_size) ? (g0 + blk) : vocab_size;
    const uint32_t sub = ((g1 - g0) + 255u) / 256u;
    const uint32_t n0  = (g0 + tid * sub < g1) ? (g0 + tid * sub) : g1;
    const uint32_t n1  = (n0 + sub < g1) ? (n0 + sub) : g1;

    uint32_t mine = 0u;
    for (uint32_t n = n0; n < n1; ++n) {
        const float hi = sc_lohi_exact(__uint_as_float(a_bits[n]), hn, __uint_as_float(b_bits[n])).y;
        if (hi >= L) ++mine;
    }

    const uint32_t pre = wave32_excl_scan_u32(mine, lane);
    const uint32_t tot = wave32_sum_u32(mine);
    if (lane == 0u) s_cnt[sg] = tot;
    __syncthreads();

    uint32_t base = 0u, all = 0u;
    for (uint32_t j = 0u; j < 8u; ++j) {
        if (j < sg) base += s_cnt[j];
        all += s_cnt[j];
    }

    uint32_t* dst = ws_u32 + 256u + g * 64u;
    uint32_t pos = base + pre;
    if (mine != 0u && pos < C) {
        for (uint32_t n = n0; n < n1 && pos < C; ++n) {
            const float hi = sc_lohi_exact(__uint_as_float(a_bits[n]), hn, __uint_as_float(b_bits[n])).y;
            if (hi >= L) dst[pos++] = n;
        }
    }
    if (tid == 0u) ws_u32[192u + g] = all;
}

__global__ void head_screen_compact_kernel(const uint32_t* ws_u32,
                                           int32_t*        cand,
                                           int32_t*        cnt,
                                           uint32_t        cand_cap) {
    const uint32_t lane = threadIdx.x;
    if (lane >= kWaveSize) return;

    uint32_t bad = 0u;
    for (uint32_t g = lane; g < kScGridTgs; g += kWaveSize) {
        if (ws_u32[192u + g] == 0xFFFFFFFFu) bad = 1u;
    }
    bad = wave32_or_u32(bad);

    if (bad != 0u) {
        for (uint32_t j = lane; j < cand_cap; j += kWaveSize) cand[j] = -1;
        if (lane == 0u) cnt[0] = kScNonFinite;
        return;
    }

    if (lane == 0u) {
        uint32_t total = 0u;
        uint32_t out_p = 0u;
        for (uint32_t g = 0u; g < kScGridTgs; ++g) {
            const uint32_t gc   = ws_u32[192u + g];
            const uint32_t rem  = (out_p < cand_cap) ? (cand_cap - out_p) : 0u;
            const uint32_t take = (gc < rem) ? gc : rem;
            const uint32_t* src = ws_u32 + 256u + g * 64u;
            for (uint32_t k = 0u; k < take; ++k) {
                cand[out_p++] = static_cast<int32_t>(src[k]);
            }
            total += gc;
        }
        while (out_p < cand_cap) cand[out_p++] = -1;
        const uint32_t cap_max = static_cast<uint32_t>(kScNonFinite - 1);
        cnt[0] = static_cast<int32_t>((total < cap_max) ? total : cap_max);
    }
}

// Single-block fallback for custom cand_cap > 64 (100% identical math).
__global__ void head_screen_candidates_1blk_kernel(const uint32_t* a_bits,
                                                   const uint16_t* h_bf16,
                                                   const uint32_t* b_bits,
                                                   int32_t*        cand,
                                                   int32_t*        cnt,
                                                   uint32_t vocab_size,
                                                   uint32_t hidden_size,
                                                   uint32_t cand_cap) {
    __shared__ uint32_t s_hn[1];
    __shared__ uint32_t s_lkey[8];
    __shared__ uint32_t s_bad[8];
    __shared__ uint32_t s_cnt[8];

    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (sg == 0u) {
        const uint32_t hnu = sc_compute_hn_wave0(h_bf16, hidden_size, lane);
        if (lane == 0u) s_hn[0] = hnu;
    }
    __syncthreads();

    const uint32_t hn_u = s_hn[0];
    const float    hn   = __uint_as_float(hn_u);
    uint32_t bad = ((hn_u & 0x7F800000u) == 0x7F800000u || vocab_size == 0u) ? 1u : 0u;

    uint32_t lmax_key = 0u;
    for (uint32_t n = tid; n < vocab_size; n += 256u) {
        const uint32_t au = a_bits[n];
        const uint32_t bu = b_bits[n];
        const bool ok_ab = ((au & 0x7F800000u) != 0x7F800000u)
                        && ((bu & 0x7F800000u) != 0x7F800000u)
                        && ((bu & 0x80000000u) == 0u);
        if (!ok_ab) { bad = 1u; continue; }
        const float an = __uint_as_float(au);
        const float bn = __uint_as_float(bu);
        const float mn = fmaf(hn, bn, fabsf(an));
        if (!ink_isfinite(mn) || !(mn <= kScMMax)) { bad = 1u; continue; }
        const float lo = sc_lohi_exact(an, hn, bn).x;
        if (!ink_isfinite(lo)) { bad = 1u; continue; }
        const uint32_t k = ink_ieee_order_key(lo);
        if (k > lmax_key) lmax_key = k;
    }

    lmax_key = wave32_max_u32(lmax_key);
    bad      = wave32_or_u32(bad);
    if (lane == 0u) { s_lkey[sg] = lmax_key; s_bad[sg] = bad; }
    __syncthreads();

    uint32_t gk = 0u, any_bad = 0u;
    for (uint32_t j = 0u; j < 8u; ++j) {
        if (s_lkey[j] > gk) gk = s_lkey[j];
        any_bad |= s_bad[j];
    }

    if (any_bad != 0u || gk == 0u) {
        for (uint32_t j = tid; j < cand_cap; j += 256u) cand[j] = -1;
        if (tid == 0u) cnt[0] = kScNonFinite;
        return;
    }

    const uint32_t L_bits = (gk & 0x80000000u) ? (gk ^ 0x80000000u) : (~gk);
    const float    L      = __uint_as_float(L_bits);
    const uint32_t chunk  = (vocab_size + 255u) / 256u;
    const uint32_t n0     = (tid * chunk < vocab_size) ? (tid * chunk) : vocab_size;
    const uint32_t n1     = (n0 + chunk < vocab_size) ? (n0 + chunk) : vocab_size;

    uint32_t mine = 0u;
    for (uint32_t n = n0; n < n1; ++n) {
        const float hi = sc_lohi_exact(__uint_as_float(a_bits[n]), hn, __uint_as_float(b_bits[n])).y;
        if (hi >= L) ++mine;
    }

    const uint32_t pre = wave32_excl_scan_u32(mine, lane);
    const uint32_t tot = wave32_sum_u32(mine);
    if (lane == 0u) s_cnt[sg] = tot;
    __syncthreads();

    uint32_t base = 0u, all = 0u;
    for (uint32_t j = 0u; j < 8u; ++j) {
        if (j < sg) base += s_cnt[j];
        all += s_cnt[j];
    }
    for (uint32_t j = all + tid; j < cand_cap; j += 256u) cand[j] = -1;

    uint32_t pos = base + pre;
    if (mine != 0u && pos < cand_cap) {
        for (uint32_t n = n0; n < n1 && pos < cand_cap; ++n) {
            const float hi = sc_lohi_exact(__uint_as_float(a_bits[n]), hn, __uint_as_float(b_bits[n])).y;
            if (hi >= L) cand[pos++] = static_cast<int32_t>(n);
        }
    }
    if (tid == 0u) {
        const uint32_t cap_max = static_cast<uint32_t>(kScNonFinite - 1);
        cnt[0] = static_cast<int32_t>((all < cap_max) ? all : cap_max);
    }
}

// Stage 3a: Graph-safe persistent grid-stride exact rescore (0-bit-diff vs lm_head_full!)
template <bool IS_P12>
__global__ void head_screen_rescore_bf16_p12_kernel(const uint8_t*  w_bytes,
                                                    const uint32_t* p12_aux,
                                                    const uint16_t* X,
                                                    const int32_t*  cand,
                                                    const int32_t*  cnt,
                                                    float*          y_out,
                                                    uint32_t vocab_size,
                                                    uint32_t hidden_size,
                                                    uint32_t cand_cap,
                                                    bool x_a16,
                                                    bool w_a16) {
    const int32_t  ct   = cnt[0];
    const bool     fast = (ct >= 1) && (static_cast<uint32_t>(ct) <= cand_cap);
    const uint32_t lim  = fast ? static_cast<uint32_t>(ct) : vocab_size;
    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t k8   = hidden_size >> 3;

    for (uint32_t row0 = (blockIdx.x * 4u + sg) * 2u; row0 < lim; row0 += gridDim.x * 8u) {
        P12Row pr[2];
        const uint16_t* wr[2];
        uint32_t esc_pos[2] = {0u, 0u};
        float acc[2] = {0.0f, 0.0f};
        #pragma unroll
        for (uint32_t q = 0u; q < 2u; ++q) {
            const uint32_t j = (row0 + q < lim) ? (row0 + q) : (lim - 1u);
            const uint32_t r = fast ? static_cast<uint32_t>(cand[j]) : j;
            if constexpr (IS_P12) {
                pr[q] = p12_row(w_bytes, p12_aux, vocab_size, r, k8);
                wr[q] = nullptr;
            } else {
                wr[q] = reinterpret_cast<const uint16_t*>(w_bytes) + static_cast<uint64_t>(r) * hidden_size;
            }
        }
        for (uint32_t c = lane; c < k8; c += kWaveSize) {
            const uint4 xv = bf_load8(X + static_cast<uint64_t>(c) * 8ULL, x_a16);
            #pragma unroll
            for (uint32_t q = 0u; q < 2u; ++q) {
                const uint4 wv = IS_P12 ? p12_load_chunk_mono(pr[q], c, esc_pos[q])
                                        : bf_load8(wr[q] + static_cast<uint64_t>(c) * 8ULL, w_a16);
                const float4 w0 = make_float4(bf_lo(wv.x), bf_hi(wv.x), bf_lo(wv.y), bf_hi(wv.y));
                const float4 w1 = make_float4(bf_lo(wv.z), bf_hi(wv.z), bf_lo(wv.w), bf_hi(wv.w));
                acc[q] += bf_dot8_decoded(w0, w1, xv);
            }
        }
        const float s0 = wave32_sum(acc[0]);
        const float s1 = wave32_sum(acc[1]);
        if (lane == 0u) {
            y_out[row0] = s0;
            if (row0 + 1u < lim) y_out[row0 + 1u] = s1;
        }
    }
}

__global__ void head_screen_rescore_fp8_kernel(const uint8_t*  w_fp8,
                                               const float*    scales,
                                               const uint16_t* X,
                                               const int32_t*  cand,
                                               const int32_t*  cnt,
                                               float*          y_out,
                                               uint32_t vocab_size,
                                               uint32_t hidden_size,
                                               uint32_t cand_cap,
                                               bool x_a16,
                                               bool w_a8,
                                               bool scale_per_row) {
    const int32_t  ct   = cnt[0];
    const bool     fast = (ct >= 1) && (static_cast<uint32_t>(ct) <= cand_cap);
    const uint32_t lim  = fast ? static_cast<uint32_t>(ct) : vocab_size;
    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t k8   = hidden_size >> 3;

    for (uint32_t row0 = (blockIdx.x * 4u + sg) * 2u; row0 < lim; row0 += gridDim.x * 8u) {
        const uint8_t* wr[2];
        float sc[2];
        uint32_t nm[2] = {0u, 0u};
        float acc[2] = {0.0f, 0.0f};
        #pragma unroll
        for (uint32_t q = 0u; q < 2u; ++q) {
            const uint32_t j = (row0 + q < lim) ? (row0 + q) : (lim - 1u);
            const uint32_t r = fast ? static_cast<uint32_t>(cand[j]) : j;
            wr[q] = w_fp8 + static_cast<uint64_t>(r) * hidden_size;
            sc[q] = scales[scale_per_row ? r : 0u];
        }
        for (uint32_t c = lane; c < k8; c += kWaveSize) {
            const uint4 xv = bf_load8(X + static_cast<uint64_t>(c) * 8ULL, x_a16);
            #pragma unroll
            for (uint32_t q = 0u; q < 2u; ++q) {
                const uint2 wv = load_u2_bytes(wr[q] + static_cast<uint64_t>(c) * 8ULL, w_a8);
                nm[q] |= fp8_word_nan_mask(wv.x) | fp8_word_nan_mask(wv.y);
                acc[q] += fp8_dot8_decoded(dense_fp8_unpack4_div256_perm(wv.x),
                                           dense_fp8_unpack4_div256_perm(wv.y), xv);
            }
        }
        #pragma unroll
        for (uint32_t q = 0u; q < 2u; ++q) {
            const uint32_t any_nan = wave32_or_u32(nm[q] & 0x80808080u);
            const float s = wave32_sum(acc[q]);
            if (lane == 0u && row0 + q < lim) {
                y_out[row0 + q] = (any_nan != 0u) ? __uint_as_float(0x7FC00000u) : ((s * 256.0f) * sc[q]);
            }
        }
    }
}

__global__ void head_screen_rescore_nvfp4_kernel(const uint8_t*  w_nv,
                                                 const uint8_t*  s_e4m3,
                                                 const float*    amax_b,
                                                 const uint16_t* X,
                                                 const int32_t*  cand,
                                                 const int32_t*  cnt,
                                                 float*          y_out,
                                                 uint32_t vocab_size,
                                                 uint32_t hidden_size,
                                                 uint32_t cand_cap,
                                                 bool x_a16,
                                                 bool w_a16,
                                                 bool amax_per_row,
                                                 float outer_denom) {
    const int32_t  ct   = cnt[0];
    const bool     fast = (ct >= 1) && (static_cast<uint32_t>(ct) <= cand_cap);
    const uint32_t lim  = fast ? static_cast<uint32_t>(ct) : vocab_size;
    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t li   = lane & 7u;
    const bool s_even   = ((reinterpret_cast<uintptr_t>(s_e4m3) & 1ULL) == 0ULL) && ((hidden_size & 31u) == 0u);

    for (uint32_t idx = blockIdx.x * 16u + sg * 4u + (lane >> 3); idx < lim; idx += gridDim.x * 16u) {
        const uint32_t r  = fast ? static_cast<uint32_t>(cand[idx]) : idx;
        const float gs    = nv_global_scale(amax_b[amax_per_row ? r : 0u], outer_denom);
        float acc[1];
        dense_row8_nvfp4<1>(
            w_nv + static_cast<uint64_t>(r) * (hidden_size >> 1),
            s_e4m3 + static_cast<uint64_t>(r) * (hidden_size >> 4),
            X, nullptr, hidden_size, x_a16, w_a16 && ((hidden_size & 31u) == 0u),
            s_even, false, false, 1u, li, acc);
        const float s = group8_sum(acc[0]);
        if (li == 0u) y_out[idx] = s * gs;
    }
}

__global__ void screen_argmax_f32_kernel(const int32_t*  cand,
                                         const int32_t*  cnt,
                                         const uint32_t* y_bits,
                                         int32_t*        out_token_id,
                                         uint32_t*       out_max_logit,
                                         uint32_t vocab_size,
                                         uint32_t cand_cap,
                                         bool write_max_logit) {
    __shared__ float    s_val[8];
    __shared__ uint32_t s_idx[8];

    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;

    const int32_t  ct   = cnt[0];
    const bool     fast = (ct >= 1) && (static_cast<uint32_t>(ct) <= cand_cap);
    const uint32_t neff = fast ? static_cast<uint32_t>(ct) : vocab_size;

    float    bv = 0.0f;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t j = tid; j < neff; j += 256u) {
        const float    x  = __uint_as_float(y_bits[j]);
        const uint32_t id = fast ? static_cast<uint32_t>(cand[j]) : j;
        if (ink_argmax_better(x, id, bv, bi)) {
            bv = x;
            bi = id;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float    ov = __uint_as_float(__shfl_xor(__float_as_uint(bv), off, 32));
        const uint32_t oi = __shfl_xor(bi, off, 32);
        if (ink_argmax_better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }

    if (lane == 0u) {
        s_val[sg] = bv;
        s_idx[sg] = bi;
    }
    __syncthreads();

    if (tid == 0u) {
        float    gm = 0.0f;
        uint32_t gi = 0xFFFFFFFFu;
        for (uint32_t j = 0u; j < 8u; ++j) {
            if (ink_argmax_better(s_val[j], s_idx[j], gm, gi)) {
                gm = s_val[j];
                gi = s_idx[j];
            }
        }
        if (gi == 0xFFFFFFFFu) {
            out_token_id[0] = fast ? cand[0] : 0;
            if (write_max_logit && out_max_logit != nullptr) {
                out_max_logit[0] = (neff > 0u) ? y_bits[0] : 0x7FC00000u;
            }
        } else {
            out_token_id[0] = static_cast<int32_t>(gi);
            if (write_max_logit && out_max_logit != nullptr) {
                out_max_logit[0] = __float_as_uint(gm);
            }
        }
    }
}

// ============================================================================
// 5b. Phase 7 Exact 0-Bit-Diff Multi-Row NVFP4 `HeadScreen` (`R = 1..16`)
//     - Startup GPU builder quantizes `unembed` (BF16 / P12 / FP8_PerRow) into
//       group-16 NVFP4 + rigorous FP64 Higham Lemma 3.1 + Cauchy-Schwarz `beta[n]`.
//     - Runtime 5-stage HipGraph-safe pipeline (ZERO host syncs, fixed grids, `ginv=0`,
//       `PRIV=0`, exact `ignore_eos`, exact lowest-id tie-break, automatic on-device
//       full-vocab exact fallback on overflow `>64` or non-finite!).
// ============================================================================
inline constexpr uint32_t kNvhsMaxRows  = 16u;
inline constexpr uint32_t kNvhsCandCap  = 2048u;
inline constexpr uint32_t kNvhsFbBlocks = 64u;

struct alignas(64) NvhsWorkspace {
    uint32_t hn_bits[kNvhsMaxRows];
    uint32_t global_lkey[kNvhsMaxRows];
    uint32_t global_bad[kNvhsMaxRows];
    uint64_t best_approx[kNvhsMaxRows];
    uint32_t cand_cnt[kNvhsMaxRows];
    int32_t  cands[kNvhsMaxRows][kNvhsCandCap];
    uint32_t cand_logits[kNvhsMaxRows][kNvhsCandCap];
    uint32_t fb_val[kNvhsMaxRows][kNvhsFbBlocks];
    uint32_t fb_id[kNvhsMaxRows][kNvhsFbBlocks];
};

__device__ __forceinline__ uint64_t wave32_max_u64(uint64_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t lo = __shfl_xor(static_cast<uint32_t>(v & 0xFFFFFFFFULL), off, 32);
        const uint32_t hi = __shfl_xor(static_cast<uint32_t>(v >> 32), off, 32);
        const uint64_t o  = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
        if (o > v) v = o;
    }
    return v;
}

__device__ __forceinline__ void nvhs_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float2 dense_fp8_e4m3x2_to_f32x2(uint32_t s16) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    const d_v2f32 v = __builtin_amdgcn_cvt_pk_f32_fp8(s16, false);
    return make_float2(v[0], v[1]);
#else
    return make_float2(dense_fp8_e4m3_to_f32_perm(s16 & 0xFFu),
                       dense_fp8_e4m3_to_f32_perm((s16 >> 8) & 0xFFu));
#endif
}

__device__ __forceinline__ float dense_nv_dot16_u4(float4 w0, float4 w1, float4 w2, float4 w3,
                                                   float sc, uint4 x0, uint4 x1, float acc) {
    float p0 = fmaf(w1.x, bf_lo(x0.z), w0.x * bf_lo(x0.x));
    float p1 = fmaf(w1.y, bf_hi(x0.z), w0.y * bf_hi(x0.x));
    float p2 = fmaf(w1.z, bf_lo(x0.w), w0.z * bf_lo(x0.y));
    float p3 = fmaf(w1.w, bf_hi(x0.w), w0.w * bf_hi(x0.y));
    p0 = fmaf(w3.x, bf_lo(x1.z), fmaf(w2.x, bf_lo(x1.x), p0));
    p1 = fmaf(w3.y, bf_hi(x1.z), fmaf(w2.y, bf_hi(x1.x), p1));
    p2 = fmaf(w3.z, bf_lo(x1.w), fmaf(w2.z, bf_lo(x1.y), p2));
    p3 = fmaf(w3.w, bf_hi(x1.w), fmaf(w2.w, bf_hi(x1.y), p3));
    return fmaf((p0 + p1) + (p2 + p3), sc, acc);
}

__device__ __forceinline__ uint32_t nvhs_tie_after(uint32_t v, float dep) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(v) : "v"(dep));
#else
    (void)dep;
#endif
    return v;
}

__device__ __forceinline__ double wave32_sum_f64(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t bits = __double_as_longlong(v);
        const uint32_t lo   = __shfl_xor(static_cast<uint32_t>(bits & 0xFFFFFFFFULL), off, 32);
        const uint32_t hi   = __shfl_xor(static_cast<uint32_t>(bits >> 32), off, 32);
        v += __longlong_as_double((static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo));
    }
    return v;
}

__device__ __forceinline__ float wave32_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __uint_as_float(__shfl_xor(__float_as_uint(v), off, 32));
        if (o > v) v = o;
    }
    return v;
}

// IEEE RNE encode of non-negative finite float -> OCP E4M3FN byte (clamped to [0, 448.0f], never 0x7F).
__device__ __forceinline__ uint32_t nvhs_encode_e4m3fn_pos(float a) {
    if (!(a > 0.0f)) return 0u;
    if (a >= 448.0f) return 0x7Eu;
    if (a < 0.015625f) {
        return static_cast<uint32_t>(rintf(a * 512.0f));
    }
    uint32_t b = __float_as_uint(a);
    b += 0x7FFFFu + ((b >> 20) & 1u);
    const uint32_t code = (b >> 20) - 960u;
    return (code > 0x7Eu) ? 0x7Eu : code;
}

// Nearest E2M1 nibble in {+-0, +-0.5, +-1.0, +-1.5, +-2.0, +-3.0, +-4.0, +-6.0}.
__device__ __forceinline__ uint32_t nvhs_encode_e2m1(float v) {
    const uint32_t s = (__float_as_uint(v) >> 28) & 8u;
    const float    a = fabsf(v);
    uint32_t u;
    if (a < 0.25f)      u = 0u;
    else if (a < 0.75f) u = 1u;
    else if (a < 1.25f) u = 2u;
    else if (a < 1.75f) u = 3u;
    else if (a < 2.50f) u = 4u;
    else if (a < 3.50f) u = 5u;
    else if (a < 5.00f) u = 6u;
    else                u = 7u;
    return (u == 0u) ? 0u : (s | u);
}

// Decode 16 consecutive exact weights `w[n, g*16 .. g*16+15]` for QK_MODE in {0=BF16, 1=P12, 2=FP8}.
template <uint32_t QK_MODE>
__device__ __forceinline__ void nvhs_load16_exact(const uint8_t*  w_data,
                                                  const void*     w_scales,
                                                  bool            scale_per_row,
                                                  uint32_t        vocab_size,
                                                  uint32_t        hidden_size,
                                                  uint32_t        n,
                                                  uint32_t        g,
                                                  const P12Row&   pr,
                                                  float           fp8_row_sc,
                                                  float           out_w[16],
                                                  uint32_t&       bad_flag) {
    if constexpr (QK_MODE == 0u) {
        const uint16_t* row_p = reinterpret_cast<const uint16_t*>(w_data) + static_cast<uint64_t>(n) * hidden_size + static_cast<uint64_t>(g) * 16ULL;
        const bool a16 = ((reinterpret_cast<uintptr_t>(row_p) & 15ULL) == 0ULL);
        const uint4 v0 = bf_load8(row_p, a16);
        const uint4 v1 = bf_load8(row_p + 8u, a16);
        out_w[0]  = bf_lo(v0.x); out_w[1]  = bf_hi(v0.x); out_w[2]  = bf_lo(v0.y); out_w[3]  = bf_hi(v0.y);
        out_w[4]  = bf_lo(v0.z); out_w[5]  = bf_hi(v0.z); out_w[6]  = bf_lo(v0.w); out_w[7]  = bf_hi(v0.w);
        out_w[8]  = bf_lo(v1.x); out_w[9]  = bf_hi(v1.x); out_w[10] = bf_lo(v1.y); out_w[11] = bf_hi(v1.y);
        out_w[12] = bf_lo(v1.z); out_w[13] = bf_hi(v1.z); out_w[14] = bf_lo(v1.w); out_w[15] = bf_hi(v1.w);
    } else if constexpr (QK_MODE == 1u) {
        (void)w_data; (void)w_scales; (void)scale_per_row; (void)vocab_size; (void)hidden_size; (void)n; (void)fp8_row_sc;
        const uint4 v0 = p12_load_chunk(pr, 2u * g);
        const uint4 v1 = p12_load_chunk(pr, 2u * g + 1u);
        out_w[0]  = bf_lo(v0.x); out_w[1]  = bf_hi(v0.x); out_w[2]  = bf_lo(v0.y); out_w[3]  = bf_hi(v0.y);
        out_w[4]  = bf_lo(v0.z); out_w[5]  = bf_hi(v0.z); out_w[6]  = bf_lo(v0.w); out_w[7]  = bf_hi(v0.w);
        out_w[8]  = bf_lo(v1.x); out_w[9]  = bf_hi(v1.x); out_w[10] = bf_lo(v1.y); out_w[11] = bf_hi(v1.y);
        out_w[12] = bf_lo(v1.z); out_w[13] = bf_hi(v1.z); out_w[14] = bf_lo(v1.w); out_w[15] = bf_hi(v1.w);
    } else {
        (void)w_scales; (void)scale_per_row; (void)vocab_size; (void)pr;
        const uint8_t* rp = w_data + static_cast<uint64_t>(n) * hidden_size + static_cast<uint64_t>(g) * 16ULL;
        const bool a16 = ((reinterpret_cast<uintptr_t>(rp) & 15ULL) == 0ULL);
        const uint4 wv = load_u4_bytes(rp, a16);
        const uint32_t nm = fp8_word_nan_mask(wv.x) | fp8_word_nan_mask(wv.y) |
                            fp8_word_nan_mask(wv.z) | fp8_word_nan_mask(wv.w);
        if ((nm & 0x80808080u) != 0u || !ink_isfinite(fp8_row_sc)) {
            bad_flag = 1u;
        }
        const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            const float4 f = dense_fp8_unpack4_div256_perm(words[q]);
            out_w[q * 4u + 0u] = (f.x * 256.0f) * fp8_row_sc;
            out_w[q * 4u + 1u] = (f.y * 256.0f) * fp8_row_sc;
            out_w[q * 4u + 2u] = (f.z * 256.0f) * fp8_row_sc;
            out_w[q * 4u + 3u] = (f.w * 256.0f) * fp8_row_sc;
        }
    }
    #pragma unroll
    for (uint32_t j = 0u; j < 16u; ++j) {
        if (!ink_isfinite(out_w[j])) bad_flag = 1u;
    }
}

// Startup GPU builder: quantizes exact `unembed [V, D]` into NVFP4 + rigorous FP64 `beta[V]`.
template <uint32_t QK_MODE>
__global__ __launch_bounds__(128) void nvhs_build_kernel(const uint8_t* __restrict__ w_data,
                                                         const void* __restrict__    w_scales,
                                                         bool                        scale_per_row,
                                                         uint8_t* __restrict__       out_nv_data,
                                                         uint8_t* __restrict__       out_nv_scales,
                                                         float* __restrict__         out_row_gs,
                                                         float* __restrict__         out_beta,
                                                         uint32_t                    vocab_size,
                                                         uint32_t                    hidden_size) {
    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 4u + sg;
    if (n >= vocab_size) return;

    const uint32_t nb16 = hidden_size >> 4;
    const uint32_t k8   = hidden_size >> 3;
    P12Row pr{};
    float fp8_row_sc = 1.0f;
    if constexpr (QK_MODE == 1u) {
        pr = p12_row(w_data, static_cast<const uint32_t*>(w_scales), vocab_size, n, k8);
    } else if constexpr (QK_MODE == 2u) {
        const float* sp = static_cast<const float*>(w_scales);
        fp8_row_sc = sp[scale_per_row ? n : 0u];
    }

    float local_amax = 0.0f;
    uint32_t bad     = (QK_MODE == 2u && !ink_isfinite(fp8_row_sc)) ? 1u : 0u;
    for (uint32_t g = lane; g < nb16; g += 32u) {
        float w[16];
        nvhs_load16_exact<QK_MODE>(w_data, w_scales, scale_per_row, vocab_size, hidden_size,
                                   n, g, pr, fp8_row_sc, w, bad);
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            const float a = fabsf(w[j]);
            if (a > local_amax) local_amax = a;
        }
    }

    bad = wave32_or_u32(bad);
    const float row_amax = wave32_max_f32(local_amax);
    uint8_t* dst_d = out_nv_data   + static_cast<uint64_t>(n) * (hidden_size >> 1);
    uint8_t* dst_s = out_nv_scales + static_cast<uint64_t>(n) * nb16;

    if (bad != 0u || !ink_isfinite(row_amax)) {
        for (uint32_t g = lane; g < nb16; g += 32u) {
            *reinterpret_cast<uint2*>(dst_d + static_cast<uint64_t>(g) * 8ULL) = make_uint2(0u, 0u);
            dst_s[g] = 0u;
        }
        if (lane == 0u) {
            out_row_gs[n] = 0.0f;
            out_beta[n]   = __uint_as_float(0x7FC00000u);
        }
        return;
    }

    float row_gs = (row_amax > 0.0f) ? (row_amax / 2688.0f) : 0.0f;
    if (!(row_gs >= 1.0e-34f) || !ink_isfinite(row_gs)) {
        row_gs = 0.0f;
    }

    double err2 = 0.0, w2 = 0.0, wnv2 = 0.0;
    for (uint32_t g = lane; g < nb16; g += 32u) {
        float w[16];
        uint32_t dummy_bad = 0u;
        nvhs_load16_exact<QK_MODE>(w_data, w_scales, scale_per_row, vocab_size, hidden_size,
                                   n, g, pr, fp8_row_sc, w, dummy_bad);
        float g_amax = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            const float a = fabsf(w[j]);
            if (a > g_amax) g_amax = a;
        }
        uint32_t s_byte = 0u;
        float    s_f32  = 0.0f;
        float    inv_sc = 0.0f;
        if (row_gs > 0.0f && g_amax > 0.0f) {
            const float s_ideal = g_amax / (6.0f * row_gs);
            s_byte = nvhs_encode_e4m3fn_pos(s_ideal);
            s_f32  = dense_fp8_e4m3_to_f32_perm(s_byte);
            const float eff = row_gs * s_f32;
            if (eff > 0.0f && ink_isfinite(1.0f / eff)) {
                inv_sc = 1.0f / eff;
            } else {
                s_byte = 0u;
                s_f32  = 0.0f;
            }
        }
        const double eff_d = static_cast<double>(row_gs) * static_cast<double>(s_f32);
        uint32_t pk0 = 0u, pk1 = 0u;
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint32_t nib = (inv_sc > 0.0f) ? nvhs_encode_e2m1(w[j] * inv_sc) : 0u;
            if (j < 8u) pk0 |= (nib << (j * 4u));
            else        pk1 |= (nib << ((j - 8u) * 4u));
            const double wd   = static_cast<double>(w[j]);
            const double w_nv = eff_d * static_cast<double>(nv_e2m1_to_f32(nib));
            const double df   = wd - w_nv;
            err2 += df * df;
            w2   += wd * wd;
            wnv2 += w_nv * w_nv;
        }
        *reinterpret_cast<uint2*>(dst_d + static_cast<uint64_t>(g) * 8ULL) = make_uint2(pk0, pk1);
        dst_s[g] = static_cast<uint8_t>(s_byte);
    }

    err2 = wave32_sum_f64(err2);
    w2   = wave32_sum_f64(w2);
    wnv2 = wave32_sum_f64(wnv2);

    if (lane == 0u) {
        const double err_l2 = sqrt(err2);
        const double w_l2   = sqrt(w2);
        const double wnv_l2 = sqrt(wnv2);
        constexpr double kU32 = 5.9604644775390625e-8; // 2^-24
        const double nd    = static_cast<double>(hidden_size) + 16.0;
        const double gamma = (nd * kU32) / (1.0 - nd * kU32);
        const double b_raw = (err_l2 + gamma * (w_l2 + wnv_l2)) * (1.0 + 9.765625e-4);
        float b_f = static_cast<float>(b_raw);
        if (ink_isfinite(b_f)) {
            if (static_cast<double>(b_f) < b_raw) {
                b_f = __uint_as_float(__float_as_uint(b_f) + 1u);
            }
        } else {
            b_f = __uint_as_float(0x7FC00000u);
        }
        out_row_gs[n] = row_gs;
        out_beta[n]   = b_f;
    }
}

// Stage 1a: Per-row L2 norm + workspace init (1 block, R waves, ~1.5 us, HipGraph-safe!).
__global__ __launch_bounds__(512) void nvhs_norms_init_kernel(const uint16_t* __restrict__ hidden,
                                                              NvhsWorkspace* __restrict__  ws,
                                                              uint32_t num_rows,
                                                              uint32_t vocab_size,
                                                              uint32_t hidden_size,
                                                              bool     force_fallback) {
    const uint32_t r    = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (r >= num_rows || r >= kNvhsMaxRows) return;

    const uint32_t hnu = sc_compute_hn_wave0(hidden + static_cast<uint64_t>(r) * hidden_size, hidden_size, lane);
    if (lane == 0u) {
        ws->hn_bits[r]     = hnu;
        ws->global_lkey[r] = 0u;
        ws->best_approx[r] = 0ULL;
        const bool bad_x   = force_fallback || ((hnu & 0x7F800000u) == 0x7F800000u) || (vocab_size == 0u);
        ws->global_bad[r]  = bad_x ? 1u : 0u;
        ws->cand_cnt[r]    = force_fallback ? static_cast<uint32_t>(kScNonFinite) : 0u;
    }
}

// Stage 1b: Single-pass NVFP4 vocab scoring for R = 1..16 + on-the-fly `max_lo` reduction!
// Reads 248 MB NVFP4 weights ONCE for all R rows (~0.38-0.44 ms @ V=200058, D=2304).
template <uint32_t MB>
__global__ __launch_bounds__(128, (MB <= 8u) ? 4 : 3)
void nvhs_score_kernel(const uint16_t* __restrict__ hidden,
                       const uint8_t* __restrict__  nv_data,
                       const uint8_t* __restrict__  nv_scales,
                       const float* __restrict__    row_gs,
                       const uint32_t* __restrict__ beta_bits,
                       uint32_t* __restrict__       a_bits,
                       NvhsWorkspace* __restrict__  ws,
                       uint32_t num_rows,
                       uint32_t vocab_size,
                       uint32_t hidden_size,
                       bool     x_a16,
                       bool     ignore_eos,
                       int32_t  eos_token_id) {
    static_assert(MB == 1u || MB == 4u || MB == 8u || MB == 16u, "MB must be 1, 4, 8, or 16");
    constexpr uint32_t kRowsPerWg = 64u;
    const uint32_t v0 = blockIdx.x * kRowsPerWg;
    if (v0 >= vocab_size) return;

    const uint32_t tid       = threadIdx.x;
    const uint32_t sg        = tid >> 5;
    const uint32_t lane      = tid & 31u;
    const uint32_t li        = lane & 7u;
    const uint32_t row_in_wg = sg * 4u + (lane >> 3); // 0..15

    const uint32_t nc32  = hidden_size >> 5;
    const uint32_t nb16  = hidden_size >> 4;
    const uint32_t row_w = nb16 * 8u;
    const uint32_t h8    = hidden_size >> 3;
    const bool     has_tail16  = (hidden_size & 16u) != 0u;
    const bool     w_a16       = !has_tail16 && ((reinterpret_cast<uintptr_t>(nv_data) & 15ULL) == 0ULL);
    const bool     s_a2        = !has_tail16 && ((reinterpret_cast<uintptr_t>(nv_scales) & 1ULL) == 0ULL);
    const bool     fast_lds_r1 = (MB == 1u) && (hidden_size <= 2304u) && !has_tail16 && x_a16 && w_a16 && s_a2;

    // Shared memory: stride-5 0-bank-conflict X cache (aliased with post-dot `acc` staging) + 4-wave red.
    // MB==1: 5.76 KiB (full D<=2304 in LDS, ZERO K-loop barriers!);
    // MB==4/8/16: double-buffered BK=256 tile (`s_x[2][MB][40]` = 5 / 10 / 20 KiB, 0 bank conflicts!).
    union ScoreShared {
        alignas(16) uint4 x_full[360];           // MB == 1 full row (D <= 2304)
        alignas(16) uint4 x_tile[2][MB][40];     // Streamed BK = 256 double-buffered tile
        float             acc_tmp[16][MB];       // Post-dot staging (avoids dynamic VGPR indexing & SSP!)
    };
    __shared__ ScoreShared sh;
    __shared__ uint32_t    s_lkey[4][MB];
    __shared__ uint32_t    s_bad[4][MB];
    __shared__ uint64_t    s_akey[4][MB];

    if (tid < 4u * MB) {
        s_lkey[tid / MB][tid % MB] = 0u;
        s_bad[tid / MB][tid % MB]  = 0u;
        s_akey[tid / MB][tid % MB] = 0ULL;
    }

    float    hn0     = __uint_as_float(ws->hn_bits[0]);
    uint32_t wg_lk0  = 0u;
    uint32_t wg_bd0  = 0u;
    uint64_t wg_ak0  = 0ULL;

    if constexpr (MB == 1u) {
        if (fast_lds_r1) {
            const uint4* __restrict__ x4p = reinterpret_cast<const uint4*>(hidden);
            for (uint32_t i = tid; i < h8; i += 128u) {
                sh.x_full[(i >> 2) * 5u + (i & 3u)] = x4p[i];
            }
            nvhs_lds_barrier();
        }
    } else {
        nvhs_lds_barrier();
    }

    const uint32_t ntiles = (nc32 + 7u) >> 3;
    const uint32_t k_tid  = tid & 31u;
    const uint32_t li_ld  = k_tid >> 2;
    const uint32_t j_ld   = k_tid & 3u;
    const uint32_t s_col  = li_ld * 5u + j_ld;
    const uint32_t q_tid  = tid >> 5; // 0..3

    auto load_x_tile = [&](uint32_t t, uint32_t buf) {
        const uint32_t c_ld = t * 8u + li_ld;
        if (c_ld < nc32) {
            const uint32_t col_off = (t * 32u + k_tid) * 8u;
            #pragma unroll
            for (uint32_t m_grp = 0u; m_grp < MB; m_grp += 4u) {
                const uint32_t m = m_grp + q_tid;
                if (m < MB) {
                    const uint32_t rm = (m < num_rows) ? m : 0u;
                    sh.x_tile[buf][m][s_col] = bf_load8(hidden + static_cast<uint64_t>(rm) * hidden_size + col_off, x_a16);
                }
            }
        }
    };

    #pragma nounroll
    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        const uint32_t n = v0 + pass * 16u + row_in_wg;
        const bool n_ok  = (n < vocab_size);
        const uint32_t n_cl = n_ok ? n : (vocab_size - 1u);

        const uint8_t* __restrict__ wr = nv_data   + static_cast<uint64_t>(n_cl) * row_w;
        const uint8_t* __restrict__ sr = nv_scales + static_cast<uint64_t>(n_cl) * nb16;

        float acc[MB];
        #pragma unroll
        for (uint32_t m = 0u; m < MB; ++m) acc[m] = 0.0f;

        if constexpr (MB == 1u) {
            if (fast_lds_r1) {
                if (li < nc32) {
                    uint32_t w_off = li * 16u;
                    uint32_t s_off = li * 2u;
                    uint4    w4    = *reinterpret_cast<const uint4*>(wr + w_off);
                    uint16_t s16   = *reinterpret_cast<const uint16_t*>(sr + s_off);
                    #pragma nounroll
                    for (uint32_t c = li; c < nc32; c += 8u) {
                        const uint32_t c_nxt = c + 8u;
                        w_off += 8u * 16u;
                        s_off += 8u * 2u;
                        uint4    w4_n{};
                        uint16_t s16_n = 0u;
                        if (c_nxt < nc32) {
                            w4_n  = *reinterpret_cast<const uint4*>(wr + w_off);
                            s16_n = *reinterpret_cast<const uint16_t*>(sr + s_off);
                        }
                        const float2   sc   = dense_fp8_e4m3x2_to_f32x2(s16);
                        const uint32_t sx_b = c * 5u;
                        float4 a0, a1, a2, a3;
                        dense_nv_unpack8_f4_perm(w4.x, a0, a1);
                        dense_nv_unpack8_f4_perm(w4.y, a2, a3);
                        acc[0] = dense_nv_dot16_u4(a0, a1, a2, a3, sc.x, sh.x_full[sx_b + 0u], sh.x_full[sx_b + 1u], acc[0]);
                        dense_nv_unpack8_f4_perm(nvhs_tie_after(w4.z, acc[0]), a0, a1);
                        dense_nv_unpack8_f4_perm(nvhs_tie_after(w4.w, acc[0]), a2, a3);
                        acc[0] = dense_nv_dot16_u4(a0, a1, a2, a3, sc.y, sh.x_full[sx_b + 2u], sh.x_full[sx_b + 3u], acc[0]);
                        w4 = w4_n; s16 = s16_n;
                    }
                }
            } else {
                for (uint32_t c = li; c < nc32; c += 8u) {
                    const uint4    w4  = load_u4_bytes(wr + c * 16u, w_a16);
                    const uint16_t s16 = load_u16_bytes(sr + c * 2u, s_a2);
                    const float2   sc  = dense_fp8_e4m3x2_to_f32x2(s16);
                    float4 a0, a1, a2, a3;
                    const uint4 x0 = bf_load8(hidden + static_cast<uint64_t>(4u * c + 0u) * 8ULL, x_a16);
                    const uint4 x1 = bf_load8(hidden + static_cast<uint64_t>(4u * c + 1u) * 8ULL, x_a16);
                    dense_nv_unpack8_f4_perm(w4.x, a0, a1);
                    dense_nv_unpack8_f4_perm(w4.y, a2, a3);
                    acc[0] = dense_nv_dot16_u4(a0, a1, a2, a3, sc.x, x0, x1, acc[0]);
                    const uint4 x2 = bf_load8(hidden + static_cast<uint64_t>(4u * c + 2u) * 8ULL, x_a16);
                    const uint4 x3 = bf_load8(hidden + static_cast<uint64_t>(4u * c + 3u) * 8ULL, x_a16);
                    dense_nv_unpack8_f4_perm(w4.z, a0, a1);
                    dense_nv_unpack8_f4_perm(w4.w, a2, a3);
                    acc[0] = dense_nv_dot16_u4(a0, a1, a2, a3, sc.y, x2, x3, acc[0]);
                }
            }
        } else {
            if (ntiles > 0u) {
                uint32_t w_off = li * 16u;
                uint32_t s_off = li * 2u;
                uint4    w4{};
                uint16_t s16 = 0u;
                if (li < nc32) {
                    w4  = load_u4_bytes(wr + w_off, w_a16);
                    s16 = load_u16_bytes(sr + s_off, s_a2);
                }
                load_x_tile(0u, 0u);
                nvhs_lds_barrier();

                const uint32_t sx_b = li * 5u;
                #pragma nounroll
                for (uint32_t t = 0u, buf = 0u; t < ntiles; ++t, buf ^= 1u) {
                    const uint32_t c       = t * 8u + li;
                    const bool     c_ok    = (c < nc32);
                    const uint32_t c_nxt   = c + 8u;
                    const bool     has_nxt = (t + 1u < ntiles);

                    w_off += 8u * 16u;
                    s_off += 8u * 2u;
                    uint4    w4_n{};
                    uint16_t s16_n = 0u;
                    if (c_nxt < nc32) {
                        w4_n  = load_u4_bytes(wr + w_off, w_a16);
                        s16_n = load_u16_bytes(sr + s_off, s_a2);
                    }
                    if (has_nxt) {
                        load_x_tile(t + 1u, buf ^ 1u);
                    }

                    if (c_ok) {
                        const float2 sc = dense_fp8_e4m3x2_to_f32x2(s16);
                        float4 a0, a1, a2, a3;
                        dense_nv_unpack8_f4_perm(w4.x, a0, a1);
                        dense_nv_unpack8_f4_perm(w4.y, a2, a3);
                        #pragma unroll
                        for (uint32_t m = 0u; m < MB; ++m) {
                            acc[m] = dense_nv_dot16_u4(a0, a1, a2, a3, sc.x,
                                                       sh.x_tile[buf][m][sx_b + 0u],
                                                       sh.x_tile[buf][m][sx_b + 1u], acc[m]);
                        }
                        dense_nv_unpack8_f4_perm(nvhs_tie_after(w4.z, acc[MB - 1u]), a0, a1);
                        dense_nv_unpack8_f4_perm(nvhs_tie_after(w4.w, acc[MB - 1u]), a2, a3);
                        #pragma unroll
                        for (uint32_t m = 0u; m < MB; ++m) {
                            acc[m] = dense_nv_dot16_u4(a0, a1, a2, a3, sc.y,
                                                       sh.x_tile[buf][m][sx_b + 2u],
                                                       sh.x_tile[buf][m][sx_b + 3u], acc[m]);
                        }
                    }

                    w4 = w4_n; s16 = s16_n;
                    if (has_nxt) nvhs_lds_barrier();
                }
            }
        }

        if (has_tail16 && li == 0u) {
            const uint32_t u  = nc32 * 2u;
            const uint2    w2 = load_u2_bytes(wr + static_cast<uint64_t>(u) * 8ULL, false);
            const float    sc = dense_fp8_e4m3_to_f32_perm(sr[u]);
            float4 a0, a1, a2, a3;
            dense_nv_unpack8_f4_perm(w2.x, a0, a1);
            dense_nv_unpack8_f4_perm(w2.y, a2, a3);
            #pragma unroll
            for (uint32_t m = 0u; m < MB; ++m) {
                if (m < num_rows) {
                    const uint16_t* xp = hidden + static_cast<uint64_t>(m) * hidden_size + static_cast<uint64_t>(u) * 16ULL;
                    const uint4 x0 = bf_load8(xp, x_a16);
                    const uint4 x1 = bf_load8(xp + 8u, x_a16);
                    acc[m] = dense_nv_dot16_u4(a0, a1, a2, a3, sc, x0, x1, acc[m]);
                }
            }
        }

        const float    gs       = row_gs[n_cl];
        const uint32_t bu       = beta_bits[n_cl];
        const bool     b_ok     = ((bu & 0x7F800000u) != 0x7F800000u) && ((bu & 0x80000000u) == 0u);
        const float    bn       = __uint_as_float(bu);
        const bool     skip_eos = ignore_eos && (static_cast<int32_t>(n_cl) == eos_token_id);

        if constexpr (MB == 1u) {
            const float s = group8_sum(acc[0]);
            if (li == 0u && n_ok) {
                const float    an = s * gs;
                const uint32_t au = __float_as_uint(an);
                a_bits[n] = au;
                if (!skip_eos) {
                    if (((au & 0x7F800000u) == 0x7F800000u) || !b_ok) {
                        wg_bd0 = 1u;
                    } else {
                        const uint64_t ak = (static_cast<uint64_t>(ink_ieee_order_key(an)) << 32) |
                                            static_cast<uint64_t>(~n);
                        if (ak > wg_ak0) wg_ak0 = ak;
                        const float mn = fmaf(hn0, bn, fabsf(an));
                        const float lo = sc_lohi_exact(an, hn0, bn).x;
                        if (!ink_isfinite(mn) || !(mn <= kScMMax) || !ink_isfinite(lo)) {
                            wg_bd0 = 1u;
                        } else {
                            const uint32_t k = ink_ieee_order_key(lo);
                            if (k > wg_lk0) wg_lk0 = k;
                        }
                    }
                }
            }
        } else {
            nvhs_lds_barrier();
            #pragma unroll
            for (uint32_t m = 0u; m < MB; ++m) {
                const float s = group8_sum(acc[m]);
                if (li == 0u) sh.acc_tmp[row_in_wg][m] = s;
            }
            #pragma nounroll
            for (uint32_t m = 0u; m < num_rows; ++m) {
                const float hnm = __uint_as_float(ws->hn_bits[m]);
                uint32_t k_lane = 0u;
                uint32_t b_lane = 0u;
                uint64_t a_lane = 0ULL;
                if (li == 0u && n_ok) {
                    const float    an = sh.acc_tmp[row_in_wg][m] * gs;
                    const uint32_t au = __float_as_uint(an);
                    a_bits[static_cast<uint64_t>(m) * vocab_size + n] = au;
                    if (!skip_eos) {
                        if (((au & 0x7F800000u) == 0x7F800000u) || !b_ok) {
                            b_lane = 1u;
                        } else {
                            a_lane = (static_cast<uint64_t>(ink_ieee_order_key(an)) << 32) |
                                     static_cast<uint64_t>(~n);
                            const float mn = fmaf(hnm, bn, fabsf(an));
                            const float lo = sc_lohi_exact(an, hnm, bn).x;
                            if (!ink_isfinite(mn) || !(mn <= kScMMax) || !ink_isfinite(lo)) {
                                b_lane = 1u;
                            } else {
                                k_lane = ink_ieee_order_key(lo);
                            }
                        }
                    }
                }
                const uint32_t lk = wave32_max_u32(k_lane);
                const uint32_t bd = wave32_or_u32(b_lane);
                const uint64_t ak = wave32_max_u64(a_lane);
                if (lane == 0u) {
                    if (lk > s_lkey[sg][m]) s_lkey[sg][m] = lk;
                    s_bad[sg][m] |= bd;
                    if (ak > s_akey[sg][m]) s_akey[sg][m] = ak;
                }
            }
            if (pass + 1u < 4u) nvhs_lds_barrier();
        }
    }

    // Reduce per-row `s_lkey`, `s_bad`, and `s_akey` across the 4 waves in the WG -> 1 atomic per WG per row!
    if constexpr (MB == 1u) {
        const uint32_t lk = wave32_max_u32(wg_lk0);
        const uint32_t bd = wave32_or_u32(wg_bd0);
        const uint64_t ak = wave32_max_u64(wg_ak0);
        if (lane == 0u) {
            s_lkey[sg][0] = lk;
            s_bad[sg][0]  = bd;
            s_akey[sg][0] = ak;
        }
    }
    nvhs_lds_barrier();

    if (tid < num_rows && tid < MB) {
        uint32_t lk = s_lkey[0][tid];
        uint32_t bd = s_bad[0][tid];
        uint64_t ak = s_akey[0][tid];
        #pragma unroll
        for (uint32_t w = 1u; w < 4u; ++w) {
            if (s_lkey[w][tid] > lk) lk = s_lkey[w][tid];
            bd |= s_bad[w][tid];
            if (s_akey[w][tid] > ak) ak = s_akey[w][tid];
        }
        if (lk != 0u) atomicMax(&ws->global_lkey[tid], lk);
        if (bd != 0u) atomicOr(&ws->global_bad[tid], bd);
        if (ak != 0ULL) {
            atomicMax(reinterpret_cast<unsigned long long*>(&ws->best_approx[tid]),
                      static_cast<unsigned long long>(ak));
        }
    }
}

// Stage 2: Parallel candidate filter (`hi >= L`) across `V` for all `R` rows (`~10-20 us`, HipGraph-safe!).
__global__ __launch_bounds__(256) void nvhs_filter_kernel(const uint32_t* __restrict__ a_bits,
                                                          const uint32_t* __restrict__ beta_bits,
                                                          NvhsWorkspace* __restrict__  ws,
                                                          uint32_t vocab_size,
                                                          bool     ignore_eos,
                                                          int32_t  eos_token_id) {
    const uint32_t r = blockIdx.y;
    if (r >= kNvhsMaxRows) return;

    const uint32_t bad = ws->global_bad[r];
    const uint32_t gk  = ws->global_lkey[r];
    if (bad != 0u || gk == 0u) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) {
            ws->cand_cnt[r] = static_cast<uint32_t>(kScNonFinite);
        }
        return;
    }

    const float    hn     = __uint_as_float(ws->hn_bits[r]);
    const uint32_t L_bits = (gk & 0x80000000u) ? (gk ^ 0x80000000u) : (~gk);
    const float    L      = __uint_as_float(L_bits);
    const uint32_t* ar    = a_bits + static_cast<uint64_t>(r) * vocab_size;

    for (uint32_t n = blockIdx.x * 256u + threadIdx.x; n < vocab_size; n += gridDim.x * 256u) {
        if (ignore_eos && static_cast<int32_t>(n) == eos_token_id) continue;
        const float hi = sc_lohi_exact(__uint_as_float(ar[n]), hn, __uint_as_float(beta_bits[n])).y;
        if (hi >= L) {
            const uint32_t slot = atomicAdd(&ws->cand_cnt[r], 1u);
            if (slot < kNvhsCandCap) {
                ws->cands[r][slot] = static_cast<int32_t>(n);
            }
        }
    }
}

// Exact single-row dot product helper matching `dense_rows32_{bf16_p12,fp8}` 0-bit-diff!
template <uint32_t QK_MODE>
__device__ __forceinline__ float nvhs_exact_row_dot_wave(const uint8_t* __restrict__  w_data,
                                                         const void* __restrict__     w_scales,
                                                         bool                         scale_per_row,
                                                         const uint16_t* __restrict__ xr,
                                                         uint32_t                     vocab_size,
                                                         uint32_t                     hidden_size,
                                                         uint32_t                     vocab_row,
                                                         uint32_t                     lane,
                                                         bool                         x_a16,
                                                         bool                         w_a16) {
    const uint32_t k8 = hidden_size >> 3;
    if constexpr (QK_MODE == 0u) {
        const uint16_t* wr = reinterpret_cast<const uint16_t*>(w_data) + static_cast<uint64_t>(vocab_row) * hidden_size;
        float acc = 0.0f;
        for (uint32_t c = lane; c < k8; c += 32u) {
            const uint4 xv = bf_load8(xr + static_cast<uint64_t>(c) * 8ULL, x_a16);
            const uint4 wv = bf_load8(wr + static_cast<uint64_t>(c) * 8ULL, w_a16);
            const float4 w0 = make_float4(bf_lo(wv.x), bf_hi(wv.x), bf_lo(wv.y), bf_hi(wv.y));
            const float4 w1 = make_float4(bf_lo(wv.z), bf_hi(wv.z), bf_lo(wv.w), bf_hi(wv.w));
            acc += bf_dot8_decoded(w0, w1, xv);
        }
        return wave32_sum(acc);
    } else if constexpr (QK_MODE == 1u) {
        const P12Row pr = p12_row(w_data, static_cast<const uint32_t*>(w_scales), vocab_size, vocab_row, k8);
        uint32_t esc_pos = 0u;
        float acc = 0.0f;
        for (uint32_t c = lane; c < k8; c += 32u) {
            const uint4 xv = bf_load8(xr + static_cast<uint64_t>(c) * 8ULL, x_a16);
            const uint4 wv = p12_load_chunk_mono(pr, c, esc_pos);
            const float4 w0 = make_float4(bf_lo(wv.x), bf_hi(wv.x), bf_lo(wv.y), bf_hi(wv.y));
            const float4 w1 = make_float4(bf_lo(wv.z), bf_hi(wv.z), bf_lo(wv.w), bf_hi(wv.w));
            acc += bf_dot8_decoded(w0, w1, xv);
        }
        return wave32_sum(acc);
    } else {
        const uint8_t* wr = w_data + static_cast<uint64_t>(vocab_row) * hidden_size;
        const float    sc = static_cast<const float*>(w_scales)[scale_per_row ? vocab_row : 0u];
        const bool     w_a8 = w_a16 && ((hidden_size & 7u) == 0u);
        uint32_t nm = 0u;
        float acc   = 0.0f;
        for (uint32_t c = lane; c < k8; c += 32u) {
            const uint4 xv = bf_load8(xr + static_cast<uint64_t>(c) * 8ULL, x_a16);
            const uint2 wv = load_u2_bytes(wr + static_cast<uint64_t>(c) * 8ULL, w_a8);
            nm |= fp8_word_nan_mask(wv.x) | fp8_word_nan_mask(wv.y);
            acc += fp8_dot8_decoded(dense_fp8_unpack4_div256_perm(wv.x),
                                    dense_fp8_unpack4_div256_perm(wv.y), xv);
        }
        const uint32_t any_nan = wave32_or_u32(nm & 0x80808080u);
        const float s = wave32_sum(acc);
        return (any_nan != 0u) ? __uint_as_float(0x7FC00000u) : ((s * 256.0f) * sc);
    }
}

// Stage 1c: Exact evaluation of top-1 NVFP4 candidate to tighten lower bound L (`exact(v*) >= exact(n0)`).
template <uint32_t QK_MODE>
__global__ __launch_bounds__(32) void nvhs_seed_exact_lb_kernel(const uint8_t* __restrict__  w_data,
                                                                const void* __restrict__     w_scales,
                                                                bool                         scale_per_row,
                                                                const uint16_t* __restrict__ hidden,
                                                                NvhsWorkspace* __restrict__  ws,
                                                                uint32_t vocab_size,
                                                                uint32_t hidden_size,
                                                                bool     x_a16,
                                                                bool     w_a16,
                                                                bool     ignore_eos,
                                                                int32_t  eos_token_id) {
    const uint32_t r    = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    if (r >= kNvhsMaxRows || ws->global_bad[r] != 0u) return;
    const uint64_t ak = ws->best_approx[r];
    if (ak == 0ULL) return;
    const uint32_t n0 = ~static_cast<uint32_t>(ak & 0xFFFFFFFFULL);
    if (n0 >= vocab_size || (ignore_eos && static_cast<int32_t>(n0) == eos_token_id)) return;
    const uint16_t* xr  = hidden + static_cast<uint64_t>(r) * hidden_size;
    const float     val = nvhs_exact_row_dot_wave<QK_MODE>(
        w_data, w_scales, scale_per_row, xr, vocab_size, hidden_size, n0, lane, x_a16, w_a16);
    if (lane == 0u) {
        if (!ink_isfinite(val)) {
            ws->global_bad[r] = 1u;
        } else {
            const uint32_t ek = ink_ieee_order_key(val);
            if (ek > ws->global_lkey[r]) ws->global_lkey[r] = ek;
        }
    }
}

// Stage 3: Exact rescore of `<= 2048` candidates OR seamless on-device full-vocab fallback!
template <uint32_t QK_MODE>
__global__ __launch_bounds__(128) void nvhs_rescore_exact_kernel(const uint8_t* __restrict__  w_data,
                                                                 const void* __restrict__     w_scales,
                                                                 bool                         scale_per_row,
                                                                 const uint16_t* __restrict__ hidden,
                                                                 NvhsWorkspace* __restrict__  ws,
                                                                 uint32_t vocab_size,
                                                                 uint32_t hidden_size,
                                                                 bool     x_a16,
                                                                 bool     w_a16,
                                                                 bool     ignore_eos,
                                                                 int32_t  eos_token_id) {
    const uint32_t r    = blockIdx.y;
    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t ct   = ws->cand_cnt[r];
    const bool     fast = (ct >= 1u) && (ct <= kNvhsCandCap);
    const uint16_t* xr  = hidden + static_cast<uint64_t>(r) * hidden_size;

    if (fast) {
        for (uint32_t idx = blockIdx.x * 4u + sg; idx < ct; idx += kNvhsFbBlocks * 4u) {
            const uint32_t vocab_row = static_cast<uint32_t>(ws->cands[r][idx]);
            const float val = nvhs_exact_row_dot_wave<QK_MODE>(
                w_data, w_scales, scale_per_row, xr, vocab_size, hidden_size, vocab_row, lane, x_a16, w_a16);
            if (lane == 0u) {
                ws->cand_logits[r][idx] = __float_as_uint(val);
            }
        }
        return;
    }

    // Rare on-device exact full-vocab fallback (zero host sync, 100% HipGraph-safe!).
    __shared__ float    s_val[4];
    __shared__ uint32_t s_idx[4];

    float    bv = 0.0f;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t n = blockIdx.x * 4u + sg; n < vocab_size; n += kNvhsFbBlocks * 4u) {
        if (ignore_eos && static_cast<int32_t>(n) == eos_token_id) continue;
        const float val = nvhs_exact_row_dot_wave<QK_MODE>(
            w_data, w_scales, scale_per_row, xr, vocab_size, hidden_size, n, lane, x_a16, w_a16);
        if (lane == 0u && ink_argmax_better(val, n, bv, bi)) {
            bv = val;
            bi = n;
        }
    }
    if (lane == 0u) {
        s_val[sg] = bv;
        s_idx[sg] = bi;
    }
    nvhs_lds_barrier();

    if (threadIdx.x == 0u) {
        float    gb = 0.0f;
        uint32_t gi = 0xFFFFFFFFu;
        #pragma unroll
        for (uint32_t w = 0u; w < 4u; ++w) {
            if (ink_argmax_better(s_val[w], s_idx[w], gb, gi)) {
                gb = s_val[w];
                gi = s_idx[w];
            }
        }
        ws->fb_val[r][blockIdx.x] = __float_as_uint(gb);
        ws->fb_id[r][blockIdx.x]  = gi;
    }
}

// Stage 4: Final per-row exact argmax over `<=64` candidates or `64` fallback block partials (~1.5 us!).
__global__ __launch_bounds__(512) void nvhs_argmax_kernel(const NvhsWorkspace* __restrict__ ws,
                                                          int32_t* __restrict__             out_argmax_ids,
                                                          uint32_t* __restrict__            out_max_logits,
                                                          uint32_t num_rows,
                                                          uint32_t vocab_size,
                                                          bool     write_max_logit,
                                                          bool     ignore_eos,
                                                          int32_t  eos_token_id) {
    const uint32_t r    = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (r >= num_rows || r >= kNvhsMaxRows) return;

    const uint32_t ct   = ws->cand_cnt[r];
    const bool     fast = (ct >= 1u) && (ct <= kNvhsCandCap);
    const uint32_t neff = fast ? ct : kNvhsFbBlocks;

    float    bv = 0.0f;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t j = lane; j < neff; j += 32u) {
        const float    v  = __uint_as_float(fast ? ws->cand_logits[r][j] : ws->fb_val[r][j]);
        const uint32_t id = fast ? static_cast<uint32_t>(ws->cands[r][j]) : ws->fb_id[r][j];
        if (ink_argmax_better(v, id, bv, bi)) {
            bv = v;
            bi = id;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float    ov = __uint_as_float(__shfl_xor(__float_as_uint(bv), off, 32));
        const uint32_t oi = __shfl_xor(bi, off, 32);
        if (ink_argmax_better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }

    if (lane == 0u) {
        if (bi == 0xFFFFFFFFu) {
            int32_t def_id = 0;
            if (ignore_eos && eos_token_id == 0 && vocab_size > 1u) def_id = 1;
            out_argmax_ids[r] = fast ? ws->cands[r][0] : def_id;
            if (write_max_logit && out_max_logits != nullptr) {
                out_max_logits[r] = 0x7FC00000u;
            }
        } else {
            out_argmax_ids[r] = static_cast<int32_t>(bi);
            if (write_max_logit && out_max_logits != nullptr) {
                out_max_logits[r] = __float_as_uint(bv);
            }
        }
    }
}

// ============================================================================
// 6. Fast Vectorized Dequantization & Prefill Support Kernels (0 Int-Div, 2048-Wave Safe)
// ============================================================================
__global__ void apply_gate_bf16_kernel(const uint16_t* x, const uint16_t* gate, uint16_t* y,
                                       uint64_t total_elems) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    const float a = bf2f(x[idx]);
    const float g = bf2f(gate[idx]);
    y[idx] = f2bf_rne(a * (1.0f / (1.0f + expf(-g))));
}

__global__ __launch_bounds__(256) void apply_gate_bf16_vec8_kernel(const uint4* __restrict__ x,
                                                                   const uint4* __restrict__ gate,
                                                                   uint4* __restrict__       y,
                                                                   uint64_t total_u4) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_u4) return;
    const uint4 xv = x[idx];
    const uint4 gv = gate[idx];
    auto gate2 = [](uint32_t xw, uint32_t gw) -> uint32_t {
        const float a0 = bf_lo(xw), a1 = bf_hi(xw);
        const float g0 = bf_lo(gw), g1 = bf_hi(gw);
        return bf_pack2(a0 * (1.0f / (1.0f + expf(-g0))),
                        a1 * (1.0f / (1.0f + expf(-g1))));
    };
    y[idx] = make_uint4(gate2(xv.x, gv.x), gate2(xv.y, gv.y),
                        gate2(xv.z, gv.z), gate2(xv.w, gv.w));
}

__global__ void dequant_p12_to_bf16_kernel(const uint8_t* codes, const uint32_t* aux,
                                           uint32_t total_nrows, uint32_t row_start,
                                           uint32_t nrows, uint32_t cols, uint16_t* out_bf16) {
    const uint32_t sg    = threadIdx.x >> 5;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t loc_r = blockIdx.x * 4u + sg;
    if (loc_r >= nrows) return;
    const uint32_t gr    = row_start + loc_r;
    const uint32_t k8    = cols >> 3;
    const P12Row pr      = p12_row(codes, aux, total_nrows, gr, k8);
    uint16_t* dst        = out_bf16 + static_cast<uint64_t>(loc_r) * cols;
    const bool dst_a16   = ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL);
    uint32_t esc_pos     = 0u;
    for (uint32_t c = lane; c < k8; c += kWaveSize) {
        const uint4 v = p12_load_chunk_mono(pr, c, esc_pos);
        if (dst_a16) {
            reinterpret_cast<uint4*>(dst)[c] = v;
        } else {
            uint16_t* p = dst + static_cast<uint64_t>(c) * 8ULL;
            p[0] = static_cast<uint16_t>(v.x & 0xFFFFu); p[1] = static_cast<uint16_t>(v.x >> 16);
            p[2] = static_cast<uint16_t>(v.y & 0xFFFFu); p[3] = static_cast<uint16_t>(v.y >> 16);
            p[4] = static_cast<uint16_t>(v.z & 0xFFFFu); p[5] = static_cast<uint16_t>(v.z >> 16);
            p[6] = static_cast<uint16_t>(v.w & 0xFFFFu); p[7] = static_cast<uint16_t>(v.w >> 16);
        }
    }
}

__global__ void dequant_fp8_to_bf16_kernel(const uint8_t* w_fp8, const float* scales,
                                           bool scale_per_row, bool apply_scale,
                                           uint32_t row_start, uint32_t nrows, uint32_t cols,
                                           uint16_t* out_bf16) {
    const uint64_t idx   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(nrows) * cols;
    if (idx >= total) return;
    const uint32_t loc_r = static_cast<uint32_t>(idx / cols);
    const uint32_t col   = static_cast<uint32_t>(idx - static_cast<uint64_t>(loc_r) * cols);
    const uint32_t gr    = row_start + loc_r;
    const float wv       = dense_fp8_e4m3_to_f32_perm(w_fp8[static_cast<uint64_t>(gr) * cols + col]);
    const float val      = apply_scale ? (wv * scales[scale_per_row ? gr : 0u]) : wv;
    out_bf16[idx]        = f2bf_rne(val);
}

__global__ __launch_bounds__(256) void dequant_fp8_to_bf16_vec8_kernel(const uint8_t* __restrict__ w_fp8,
                                                                       const float* __restrict__   scales,
                                                                       bool scale_per_row, bool apply_scale,
                                                                       uint32_t row_start, uint32_t nrows,
                                                                       uint32_t cols, uint16_t* __restrict__ out_bf16) {
    const uint32_t loc_r = blockIdx.x;
    if (loc_r >= nrows) return;
    const uint32_t gr       = row_start + loc_r;
    const uint32_t cols8    = cols >> 3;
    const uint32_t c8_begin = blockIdx.y * 512u;
    const uint32_t c8_end   = (cols8 - c8_begin < 512u) ? cols8 : (c8_begin + 512u);
    const float    sc       = apply_scale ? scales[scale_per_row ? gr : 0u] : 1.0f;
    const bool     w_a8     = ((reinterpret_cast<uintptr_t>(w_fp8) & 7ULL) == 0ULL);

    const uint8_t* __restrict__ src = w_fp8 + static_cast<uint64_t>(gr) * cols;
    uint4* __restrict__         dst = reinterpret_cast<uint4*>(out_bf16 + static_cast<uint64_t>(loc_r) * cols);

    for (uint32_t c8 = c8_begin + threadIdx.x; c8 < c8_end; c8 += 256u) {
        const uint2 wv = load_u2_bytes(src + static_cast<uint64_t>(c8) * 8ULL, w_a8);
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
        // Hardware 1-cycle `v_cvt_pk_f32_fp8` handles ALL 256 OCP E4M3FN bytes incl. 0x7F/0xFF -> qNaN!
        const d_v2f32 a0 = __builtin_amdgcn_cvt_pk_f32_fp8(wv.x, false);
        const d_v2f32 a1 = __builtin_amdgcn_cvt_pk_f32_fp8(wv.x, true);
        const d_v2f32 b0 = __builtin_amdgcn_cvt_pk_f32_fp8(wv.y, false);
        const d_v2f32 b1 = __builtin_amdgcn_cvt_pk_f32_fp8(wv.y, true);
        if (!apply_scale) {
            dst[c8] = make_uint4(
                dense_pack_bf16x2_exact(a0[0], a0[1]),
                dense_pack_bf16x2_exact(a1[0], a1[1]),
                dense_pack_bf16x2_exact(b0[0], b0[1]),
                dense_pack_bf16x2_exact(b1[0], b1[1]));
        } else {
            dst[c8] = make_uint4(
                dense_bf_pack2_fast(a0[0] * sc, a0[1] * sc),
                dense_bf_pack2_fast(a1[0] * sc, a1[1] * sc),
                dense_bf_pack2_fast(b0[0] * sc, b0[1] * sc),
                dense_bf_pack2_fast(b1[0] * sc, b1[1] * sc));
        }
#else
        const bool any_nan = fp8_word_has_nan(wv.x) || fp8_word_has_nan(wv.y);
        if (__builtin_expect(!any_nan, 1)) {
            const float4 w0 = dense_fp8_unpack4_div256_perm(wv.x);
            const float4 w1 = dense_fp8_unpack4_div256_perm(wv.y);
            if (!apply_scale) {
                dst[c8] = make_uint4(
                    dense_pack_bf16x2_exact(w0.x * 256.0f, w0.y * 256.0f),
                    dense_pack_bf16x2_exact(w0.z * 256.0f, w0.w * 256.0f),
                    dense_pack_bf16x2_exact(w1.x * 256.0f, w1.y * 256.0f),
                    dense_pack_bf16x2_exact(w1.z * 256.0f, w1.w * 256.0f));
            } else {
                dst[c8] = make_uint4(
                    dense_bf_pack2_fast((w0.x * 256.0f) * sc, (w0.y * 256.0f) * sc),
                    dense_bf_pack2_fast((w0.z * 256.0f) * sc, (w0.w * 256.0f) * sc),
                    dense_bf_pack2_fast((w1.x * 256.0f) * sc, (w1.y * 256.0f) * sc),
                    dense_bf_pack2_fast((w1.z * 256.0f) * sc, (w1.w * 256.0f) * sc));
            }
        } else {
            auto dec1 = [sc, apply_scale](uint32_t b) -> uint16_t {
                const float v = dense_fp8_e4m3_to_f32_perm(b);
                return dense_f2bf_rne_fast(apply_scale ? (v * sc) : v);
            };
            const uint32_t p0 = static_cast<uint32_t>(dec1(wv.x & 0xFFu))
                              | (static_cast<uint32_t>(dec1((wv.x >> 8) & 0xFFu)) << 16);
            const uint32_t p1 = static_cast<uint32_t>(dec1((wv.x >> 16) & 0xFFu))
                              | (static_cast<uint32_t>(dec1(wv.x >> 24)) << 16);
            const uint32_t p2 = static_cast<uint32_t>(dec1(wv.y & 0xFFu))
                              | (static_cast<uint32_t>(dec1((wv.y >> 8) & 0xFFu)) << 16);
            const uint32_t p3 = static_cast<uint32_t>(dec1((wv.y >> 16) & 0xFFu))
                              | (static_cast<uint32_t>(dec1(wv.y >> 24)) << 16);
            dst[c8] = make_uint4(p0, p1, p2, p3);
        }
#endif
    }
}

__device__ __forceinline__ uint32_t nv_amax_index(uint32_t gr, uint32_t amax_mode) {
    if (amax_mode == 2u) return gr;
    if (amax_mode == 1u) {
        if (gr < 3072u) return 0u;
        if (gr < 6144u) return 1u;
        if (gr < 7168u) return 2u;
        return 3u;
    }
    return 0u;
}

__global__ __launch_bounds__(256) void dequant_nvfp4_to_bf16_kernel(const uint8_t* __restrict__ w_nv,
                                                                    const uint8_t* __restrict__ s_e4m3,
                                                                    const float* __restrict__   amax_b,
                                                                    uint32_t amax_mode,
                                                                    bool apply_global_scale, float outer_denom,
                                                                    uint32_t row_start, uint32_t nrows,
                                                                    uint32_t cols, uint16_t* __restrict__ out_bf16) {
    const uint32_t loc_r = blockIdx.x;
    if (loc_r >= nrows) return;
    const uint32_t gr      = row_start + loc_r;
    const uint32_t nb16    = cols >> 4;
    const uint32_t u_begin = blockIdx.y * 512u;
    const uint32_t u_end   = (nb16 - u_begin < 512u) ? nb16 : (u_begin + 512u);
    const float    gs      = apply_global_scale
                           ? nv_global_scale(amax_b[nv_amax_index(gr, amax_mode)], outer_denom)
                           : 1.0f;
    const bool w_a8        = ((reinterpret_cast<uintptr_t>(w_nv) & 7ULL) == 0ULL);
    const bool dst_a16     = ((reinterpret_cast<uintptr_t>(out_bf16) & 15ULL) == 0ULL);

    const uint8_t* __restrict__ w_row = w_nv   + static_cast<uint64_t>(gr) * nb16 * 8ULL;
    const uint8_t* __restrict__ s_row = s_e4m3 + static_cast<uint64_t>(gr) * nb16;
    uint16_t* __restrict__      d_row = out_bf16 + static_cast<uint64_t>(loc_r) * cols;

    for (uint32_t u = u_begin + threadIdx.x; u < u_end; u += 256u) {
        const uint8_t sb = s_row[u];
        uint4 o0, o1;
        if (!apply_global_scale && __builtin_expect((sb & 0x7Fu) != 0x7Fu, 1)) {
            const float sc = dense_fp8_e4m3_to_f32_perm(sb);
            const uint2 wv = load_u2_bytes(w_row + static_cast<uint64_t>(u) * 8ULL, w_a8);
            float4 w0, w1, w2, w3;
            dense_nv_unpack8_f4_perm(wv.x, w0, w1);
            dense_nv_unpack8_f4_perm(wv.y, w2, w3);
            o0 = make_uint4(
                dense_pack_bf16x2_exact(w0.x * sc, w0.y * sc),
                dense_pack_bf16x2_exact(w0.z * sc, w0.w * sc),
                dense_pack_bf16x2_exact(w1.x * sc, w1.y * sc),
                dense_pack_bf16x2_exact(w1.z * sc, w1.w * sc));
            o1 = make_uint4(
                dense_pack_bf16x2_exact(w2.x * sc, w2.y * sc),
                dense_pack_bf16x2_exact(w2.z * sc, w2.w * sc),
                dense_pack_bf16x2_exact(w3.x * sc, w3.y * sc),
                dense_pack_bf16x2_exact(w3.z * sc, w3.w * sc));
        } else if ((sb & 0x7Fu) == 0x7Fu) {
            o0 = make_uint4(0x7FC07FC0u, 0x7FC07FC0u, 0x7FC07FC0u, 0x7FC07FC0u);
            o1 = o0;
        } else {
            const float sc = dense_fp8_e4m3_to_f32_perm(sb);
            const uint2 wv = load_u2_bytes(w_row + static_cast<uint64_t>(u) * 8ULL, w_a8);
            float4 w0, w1, w2, w3;
            dense_nv_unpack8_f4_perm(wv.x, w0, w1);
            dense_nv_unpack8_f4_perm(wv.y, w2, w3);
            o0 = make_uint4(
                dense_bf_pack2_fast((w0.x * sc) * gs, (w0.y * sc) * gs),
                dense_bf_pack2_fast((w0.z * sc) * gs, (w0.w * sc) * gs),
                dense_bf_pack2_fast((w1.x * sc) * gs, (w1.y * sc) * gs),
                dense_bf_pack2_fast((w1.z * sc) * gs, (w1.w * sc) * gs));
            o1 = make_uint4(
                dense_bf_pack2_fast((w2.x * sc) * gs, (w2.y * sc) * gs),
                dense_bf_pack2_fast((w2.z * sc) * gs, (w2.w * sc) * gs),
                dense_bf_pack2_fast((w3.x * sc) * gs, (w3.y * sc) * gs),
                dense_bf_pack2_fast((w3.z * sc) * gs, (w3.w * sc) * gs));
        }
        uint16_t* dst = d_row + static_cast<uint64_t>(u) * 16ULL;
        if (dst_a16) {
            reinterpret_cast<uint4*>(dst)[0] = o0;
            reinterpret_cast<uint4*>(dst)[1] = o1;
        } else {
            dst[ 0] = static_cast<uint16_t>(o0.x & 0xFFFFu); dst[ 1] = static_cast<uint16_t>(o0.x >> 16);
            dst[ 2] = static_cast<uint16_t>(o0.y & 0xFFFFu); dst[ 3] = static_cast<uint16_t>(o0.y >> 16);
            dst[ 4] = static_cast<uint16_t>(o0.z & 0xFFFFu); dst[ 5] = static_cast<uint16_t>(o0.z >> 16);
            dst[ 6] = static_cast<uint16_t>(o0.w & 0xFFFFu); dst[ 7] = static_cast<uint16_t>(o0.w >> 16);
            dst[ 8] = static_cast<uint16_t>(o1.x & 0xFFFFu); dst[ 9] = static_cast<uint16_t>(o1.x >> 16);
            dst[10] = static_cast<uint16_t>(o1.y & 0xFFFFu); dst[11] = static_cast<uint16_t>(o1.y >> 16);
            dst[12] = static_cast<uint16_t>(o1.z & 0xFFFFu); dst[13] = static_cast<uint16_t>(o1.z >> 16);
            dst[14] = static_cast<uint16_t>(o1.w & 0xFFFFu); dst[15] = static_cast<uint16_t>(o1.w >> 16);
        }
    }
}

__global__ void dequant_mxfp8_to_bf16_kernel(const uint8_t* w_fp8, const uint8_t* s_ue8m0,
                                             uint32_t row_start, uint32_t nrows, uint32_t cols,
                                             uint16_t* out_bf16) {
    const uint64_t idx   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(nrows) * cols;
    if (idx >= total) return;

    const uint32_t loc_r = static_cast<uint32_t>(idx / cols);
    const uint32_t col   = static_cast<uint32_t>(idx - static_cast<uint64_t>(loc_r) * cols);
    const uint32_t gr    = row_start + loc_r;
    const uint32_t nb32  = cols >> 5;
    const uint32_t b     = w_fp8[static_cast<uint64_t>(gr) * cols + col];
    const uint32_t s     = s_ue8m0[static_cast<uint64_t>(gr) * nb32 + (col >> 5)];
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

__global__ __launch_bounds__(256) void dequant_mxfp8_to_bf16_vec8_kernel(const uint8_t* __restrict__ w_fp8,
                                                                         const uint8_t* __restrict__ s_ue8m0,
                                                                         uint32_t row_start, uint32_t nrows,
                                                                         uint32_t cols, uint16_t* __restrict__ out_bf16) {
    const uint32_t loc_r = blockIdx.x;
    if (loc_r >= nrows) return;
    const uint32_t gr       = row_start + loc_r;
    const uint32_t cols8    = cols >> 3;
    const uint32_t nb32     = cols >> 5;
    const uint32_t c8_begin = blockIdx.y * 512u;
    const uint32_t c8_end   = (cols8 - c8_begin < 512u) ? cols8 : (c8_begin + 512u);
    const bool     w_a8     = ((reinterpret_cast<uintptr_t>(w_fp8) & 7ULL) == 0ULL);

    const uint8_t* __restrict__ w_row = w_fp8   + static_cast<uint64_t>(gr) * cols;
    const uint8_t* __restrict__ s_row = s_ue8m0 + static_cast<uint64_t>(gr) * nb32;
    uint4* __restrict__         dst   = reinterpret_cast<uint4*>(out_bf16 + static_cast<uint64_t>(loc_r) * cols);

    for (uint32_t c8 = c8_begin + threadIdx.x; c8 < c8_end; c8 += 256u) {
        const uint2    wv      = load_u2_bytes(w_row + static_cast<uint64_t>(c8) * 8ULL, w_a8);
        const uint32_t s_u8    = s_row[c8 >> 2];
        const bool     any_nan = (s_u8 == 255u) || fp8_word_has_nan(wv.x) || fp8_word_has_nan(wv.y);
        if (__builtin_expect(!any_nan && ((s_u8 - 10u) <= 236u), 1)) {
            const float4 w0 = dense_fp8_unpack4_div256_perm(wv.x);
            const float4 w1 = dense_fp8_unpack4_div256_perm(wv.y);
            const float  sc = __uint_as_float((s_u8 + 8u) << 23);
            dst[c8] = make_uint4(
                dense_pack_bf16x2_exact(w0.x * sc, w0.y * sc),
                dense_pack_bf16x2_exact(w0.z * sc, w0.w * sc),
                dense_pack_bf16x2_exact(w1.x * sc, w1.y * sc),
                dense_pack_bf16x2_exact(w1.z * sc, w1.w * sc));
        } else if (s_u8 == 255u) {
            dst[c8] = make_uint4(0x7FC07FC0u, 0x7FC07FC0u, 0x7FC07FC0u, 0x7FC07FC0u);
        } else {
            const bool  hi_s = (s_u8 > 246u);
            const float sc   = hi_s ? __uint_as_float(s_u8 << 23) : __uint_as_float((s_u8 + 8u) << 23);
            auto dec1 = [sc, hi_s](uint32_t b) -> uint16_t {
                if ((b & 0x7Fu) == 0x7Fu) return 0x7FC0u;
                const float v = fp8_e4m3_div256_finite(b);
                return f2bf_rne(hi_s ? ((v * 256.0f) * sc) : (v * sc));
            };
            const uint32_t p0 = static_cast<uint32_t>(dec1(wv.x & 0xFFu))
                              | (static_cast<uint32_t>(dec1((wv.x >> 8) & 0xFFu)) << 16);
            const uint32_t p1 = static_cast<uint32_t>(dec1((wv.x >> 16) & 0xFFu))
                              | (static_cast<uint32_t>(dec1(wv.x >> 24)) << 16);
            const uint32_t p2 = static_cast<uint32_t>(dec1(wv.y & 0xFFu))
                              | (static_cast<uint32_t>(dec1((wv.y >> 8) & 0xFFu)) << 16);
            const uint32_t p3 = static_cast<uint32_t>(dec1((wv.y >> 16) & 0xFFu))
                              | (static_cast<uint32_t>(dec1(wv.y >> 24)) << 16);
            dst[c8] = make_uint4(p0, p1, p2, p3);
        }
    }
}

// scale_mode: 0=identity, 1=fp8 scalar, 2=fp8 per-row, 3=nvfp4 scalar, 4=nvfp4 subtensor4, 5=nvfp4 per-row
__device__ __forceinline__ float fetch_post_scale(const float* scales, uint32_t scale_mode,
                                                  float outer_denom, uint32_t global_col) {
    switch (scale_mode) {
        case 1u: return scales[0];
        case 2u: return scales[global_col];
        case 3u: return nv_global_scale(scales[0], outer_denom);
        case 4u: return nv_global_scale(scales[nv_amax_index(global_col, 1u)], outer_denom);
        case 5u: return nv_global_scale(scales[global_col], outer_denom);
        default: return 1.0f;
    }
}

__global__ void scale_f32_to_bf16_kernel(const float* in_f32, const float* scales,
                                         uint32_t scale_mode, float outer_denom,
                                         uint32_t num_rows, uint32_t slab_cols, uint32_t full_cols,
                                         uint32_t col_offset, uint32_t scale_row_offset,
                                         uint16_t* out_bf16) {
    const uint64_t idx   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(num_rows) * slab_cols;
    if (idx >= total) return;
    const uint32_t m   = static_cast<uint32_t>(idx / slab_cols);
    const uint32_t col = static_cast<uint32_t>(idx - static_cast<uint64_t>(m) * slab_cols);
    const float    sc  = fetch_post_scale(scales, scale_mode, outer_denom, scale_row_offset + col);
    out_bf16[static_cast<uint64_t>(m) * full_cols + (col_offset + col)] = f2bf_rne(in_f32[idx] * sc);
}

__global__ __launch_bounds__(256) void scale_f32_to_bf16_vec8_kernel(const float* __restrict__    in_f32,
                                                                     const float* __restrict__    scales,
                                                                     uint32_t scale_mode, float outer_denom,
                                                                     uint32_t num_rows, uint32_t slab_cols,
                                                                     uint32_t full_cols, uint32_t col_offset,
                                                                     uint32_t scale_row_offset,
                                                                     uint16_t* __restrict__       out_bf16) {
    const uint32_t m = blockIdx.x;
    if (m >= num_rows) return;
    const uint32_t cols8    = slab_cols >> 3;
    const uint32_t c8_begin = blockIdx.y * 512u;
    const uint32_t c8_end   = (cols8 - c8_begin < 512u) ? cols8 : (c8_begin + 512u);

    const float4* __restrict__ in4  = reinterpret_cast<const float4*>(in_f32 + static_cast<uint64_t>(m) * slab_cols);
    uint4* __restrict__        out4 = reinterpret_cast<uint4*>(out_bf16 + static_cast<uint64_t>(m) * full_cols + col_offset);
    const bool s_a16 = ((reinterpret_cast<uintptr_t>(scales) & 15ULL) == 0ULL) && ((scale_row_offset & 3u) == 0u);

    for (uint32_t c8 = c8_begin + threadIdx.x; c8 < c8_end; c8 += 256u) {
        const float4   a  = in4[2u * c8 + 0u];
        const float4   b  = in4[2u * c8 + 1u];
        const uint32_t gc = scale_row_offset + c8 * 8u;
        if (scale_mode == 0u) {
            out4[c8] = make_uint4(bf_pack2(a.x, a.y), bf_pack2(a.z, a.w),
                                  bf_pack2(b.x, b.y), bf_pack2(b.z, b.w));
        } else if (scale_mode == 1u || scale_mode == 3u || (scale_mode == 4u && ((scale_row_offset & 7u) == 0u))) {
            const float sc = fetch_post_scale(scales, scale_mode, outer_denom, gc);
            out4[c8] = make_uint4(bf_pack2(a.x * sc, a.y * sc), bf_pack2(a.z * sc, a.w * sc),
                                  bf_pack2(b.x * sc, b.y * sc), bf_pack2(b.z * sc, b.w * sc));
        } else if (scale_mode == 2u) {
            float4 s0, s1;
            if (s_a16) {
                const float4* sp = reinterpret_cast<const float4*>(scales + gc);
                s0 = sp[0];
                s1 = sp[1];
            } else {
                s0 = make_float4(scales[gc + 0u], scales[gc + 1u], scales[gc + 2u], scales[gc + 3u]);
                s1 = make_float4(scales[gc + 4u], scales[gc + 5u], scales[gc + 6u], scales[gc + 7u]);
            }
            out4[c8] = make_uint4(bf_pack2(a.x * s0.x, a.y * s0.y), bf_pack2(a.z * s0.z, a.w * s0.w),
                                  bf_pack2(b.x * s1.x, b.y * s1.y), bf_pack2(b.z * s1.z, b.w * s1.w));
        } else {
            out4[c8] = make_uint4(
                bf_pack2(a.x * fetch_post_scale(scales, scale_mode, outer_denom, gc + 0u),
                         a.y * fetch_post_scale(scales, scale_mode, outer_denom, gc + 1u)),
                bf_pack2(a.z * fetch_post_scale(scales, scale_mode, outer_denom, gc + 2u),
                         a.w * fetch_post_scale(scales, scale_mode, outer_denom, gc + 3u)),
                bf_pack2(b.x * fetch_post_scale(scales, scale_mode, outer_denom, gc + 4u),
                         b.y * fetch_post_scale(scales, scale_mode, outer_denom, gc + 5u)),
                bf_pack2(b.z * fetch_post_scale(scales, scale_mode, outer_denom, gc + 6u),
                         b.w * fetch_post_scale(scales, scale_mode, outer_denom, gc + 7u)));
        }
    }
}

__global__ void copy_scale_slab_f32_kernel(const float* slab_f32, const float* scales,
                                           uint32_t scale_mode, float outer_denom,
                                           uint32_t num_rows, uint32_t slab_cols, uint32_t full_cols,
                                           uint32_t col_offset, float* out_full_f32) {
    const uint64_t idx   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(num_rows) * slab_cols;
    if (idx >= total) return;
    const uint32_t m   = static_cast<uint32_t>(idx / slab_cols);
    const uint32_t col = static_cast<uint32_t>(idx - static_cast<uint64_t>(m) * slab_cols);
    const uint32_t gc  = col_offset + col;
    const float    sc  = fetch_post_scale(scales, scale_mode, outer_denom, gc);
    out_full_f32[static_cast<uint64_t>(m) * full_cols + gc] = slab_f32[idx] * sc;
}

__global__ __launch_bounds__(256) void copy_scale_slab_f32_vec4_kernel(const float* __restrict__ slab_f32,
                                                                       const float* __restrict__ scales,
                                                                       uint32_t scale_mode, float outer_denom,
                                                                       uint32_t num_rows, uint32_t slab_cols,
                                                                       uint32_t full_cols, uint32_t col_offset,
                                                                       float* __restrict__       out_full_f32) {
    const uint32_t m = blockIdx.x;
    if (m >= num_rows) return;
    const uint32_t cols4    = slab_cols >> 2;
    const uint32_t c4_begin = blockIdx.y * 512u;
    const uint32_t c4_end   = (cols4 - c4_begin < 512u) ? cols4 : (c4_begin + 512u);

    const float4* __restrict__ in4  = reinterpret_cast<const float4*>(slab_f32 + static_cast<uint64_t>(m) * slab_cols);
    float4* __restrict__       out4 = reinterpret_cast<float4*>(out_full_f32 + static_cast<uint64_t>(m) * full_cols + col_offset);

    for (uint32_t c4 = c4_begin + threadIdx.x; c4 < c4_end; c4 += 256u) {
        const float4   a  = in4[c4];
        const uint32_t gc = col_offset + c4 * 4u;
        if (scale_mode == 0u) {
            out4[c4] = a;
        } else if (scale_mode == 1u || scale_mode == 3u || (scale_mode == 4u && ((col_offset & 3u) == 0u))) {
            const float sc = fetch_post_scale(scales, scale_mode, outer_denom, gc);
            out4[c4] = make_float4(a.x * sc, a.y * sc, a.z * sc, a.w * sc);
        } else {
            out4[c4] = make_float4(
                a.x * fetch_post_scale(scales, scale_mode, outer_denom, gc + 0u),
                a.y * fetch_post_scale(scales, scale_mode, outer_denom, gc + 1u),
                a.z * fetch_post_scale(scales, scale_mode, outer_denom, gc + 2u),
                a.w * fetch_post_scale(scales, scale_mode, outer_denom, gc + 3u));
        }
    }
}

__global__ void quant_lut_verify_kernel(float* out_e2m1_16, float* out_e4m3_256, float* out_ue8m0_256) {
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        // Exhaustively verify all 16 E2M1 codes through our runtime hardware `v_perm_b32` +
        // `v_cvt_pk_f32_fp8` decoder (opaque VGPR barrier prevents ROCm 10.2 LLVM from
        // mis-constant-folding 0x3800 into FP32 inline literal `0.5` = 0x3F000000!).
        uint32_t w_lo = 0x76543210u;
        uint32_t w_hi = 0xFEDCBA98u;
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+v"(w_lo));
        asm volatile("" : "+v"(w_hi));
#endif
        float4 a, b;
        dense_nv_unpack8_f4_perm(w_lo, a, b);
        out_e2m1_16[0] = a.x; out_e2m1_16[1] = a.y; out_e2m1_16[2] = a.z; out_e2m1_16[3] = a.w;
        out_e2m1_16[4] = b.x; out_e2m1_16[5] = b.y; out_e2m1_16[6] = b.z; out_e2m1_16[7] = b.w;
        dense_nv_unpack8_f4_perm(w_hi, a, b);
        out_e2m1_16[ 8] = a.x; out_e2m1_16[ 9] = a.y; out_e2m1_16[10] = a.z; out_e2m1_16[11] = a.w;
        out_e2m1_16[12] = b.x; out_e2m1_16[13] = b.y; out_e2m1_16[14] = b.z; out_e2m1_16[15] = b.w;
    }
    if (tid < 256u) {
        out_e4m3_256[tid]  = dense_fp8_e4m3_to_f32_perm(tid);
        // Evaluate exact anti-FTZ UE8M0 scaling:
        //   tid == 0:      dot = 256.0f (dot_div256 = 1.0f) -> 256 * 2^-127 = 2^-119 (normal FP32, FTZ-immune)
        //   tid == 1..254: dot = 1.0f   (dot_div256 = 2^-8) -> 2^(tid - 127)         (normal FP32)
        //   tid == 255:    quiet NaN
        const float dot_div256 = (tid == 0u) ? 1.0f : (1.0f / 256.0f);
        out_ue8m0_256[tid] = mx_apply_ue8m0_fma(dot_div256, tid, false, 0.0f);
    }
}

// ============================================================================
// 6b. Phase 5 100%-Coalesced 1-Launch HipGraph-Safe `BM=16/32/64` BF16 WMMA
//     for `B = 8..64 && !exact_rows` Batched Decode & `DFlash2` (`wo_proj`, `lm_head`, `in_proj`, `w_r+w_sink`)
//     - Eliminates 16-way uncoalesced per-row W/scale loads across BF16, P12, FP8_PerRow, AND NVFP4!
//     - Wave-private XOR-swizzled `s_w` (`BK=64` BF16/P12/FP8, `BK=128` NVFP4 -> 64B/128B exact cache lines!),
//       double-buffered XOR-swizzled `s_x[2][BM][8]` (0 bank conflicts, 1 barrier per 64 K!),
//       `M_TILES = 1/2/4` (`BM=16/32/64`) reads compressed weights ONCE for `R <= 64`,
//       `NWAVES = 1/2/8` + fused `inproj_r_sink` eliminates tiny-N CU underutilization!
// ============================================================================
__device__ __forceinline__ float2 dense_wmma_fp8x2_to_f32x2(uint32_t s16) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    const d_v2f32 v = __builtin_amdgcn_cvt_pk_f32_fp8(s16, false);
    return make_float2(v[0], v[1]);
#else
    return make_float2(dense_fp8_e4m3_to_f32_perm(s16 & 0xFFu),
                       dense_fp8_e4m3_to_f32_perm((s16 >> 8) & 0xFFu));
#endif
}

__device__ __forceinline__ uint4 dense_wmma_fp8_decode8_to_u4_bf16(uint2 w_u2) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    const d_v2f32 a0 = __builtin_amdgcn_cvt_pk_f32_fp8(w_u2.x, false);
    const d_v2f32 a1 = __builtin_amdgcn_cvt_pk_f32_fp8(w_u2.x, true);
    const d_v2f32 b0 = __builtin_amdgcn_cvt_pk_f32_fp8(w_u2.y, false);
    const d_v2f32 b1 = __builtin_amdgcn_cvt_pk_f32_fp8(w_u2.y, true);
    return make_uint4(
        dense_pack_bf16x2_exact(a0[0], a0[1]),
        dense_pack_bf16x2_exact(a1[0], a1[1]),
        dense_pack_bf16x2_exact(b0[0], b0[1]),
        dense_pack_bf16x2_exact(b1[0], b1[1]));
#else
    auto dec2 = [](uint32_t b0, uint32_t b1) -> uint32_t {
        return dense_pack_bf16x2_exact(dense_fp8_e4m3_to_f32_perm(b0),
                                       dense_fp8_e4m3_to_f32_perm(b1));
    };
    return make_uint4(
        dec2(w_u2.x & 0xFFu, (w_u2.x >> 8) & 0xFFu),
        dec2((w_u2.x >> 16) & 0xFFu, w_u2.x >> 24),
        dec2(w_u2.y & 0xFFu, (w_u2.y >> 8) & 0xFFu),
        dec2((w_u2.y >> 16) & 0xFFu, w_u2.y >> 24));
#endif
}

__device__ __forceinline__ uint4 dense_wmma_nv_decode8_to_u4_bf16(uint32_t w_u32, float sc) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    const uint32_t sel_e = w_u32 & 0x07070707u;
    const uint32_t sgn_e = (w_u32 & 0x08080808u) << 4;
    const uint32_t fp8_e = __builtin_amdgcn_perm(0x4C484440u, 0x3C383000u, sel_e) | sgn_e;

    const uint32_t w_odd = w_u32 >> 4;
    const uint32_t sel_o = w_odd & 0x07070707u;
    const uint32_t sgn_o = (w_odd & 0x08080808u) << 4;
    const uint32_t fp8_o = __builtin_amdgcn_perm(0x4C484440u, 0x3C383000u, sel_o) | sgn_o;

    const uint32_t p0 = __builtin_amdgcn_perm(fp8_o, fp8_e, 0x05010400u);
    const uint32_t p1 = __builtin_amdgcn_perm(fp8_o, fp8_e, 0x07030602u);

    const d_v2f32 a0 = __builtin_amdgcn_cvt_pk_f32_fp8(p0, false);
    const uint32_t b0 = dense_pack_bf16x2_exact(a0[0] * sc, a0[1] * sc);
    const d_v2f32 a1 = __builtin_amdgcn_cvt_pk_f32_fp8(p0, true);
    const uint32_t b1 = dense_pack_bf16x2_exact(a1[0] * sc, a1[1] * sc);
    const d_v2f32 a2 = __builtin_amdgcn_cvt_pk_f32_fp8(p1, false);
    const uint32_t b2 = dense_pack_bf16x2_exact(a2[0] * sc, a2[1] * sc);
    const d_v2f32 a3 = __builtin_amdgcn_cvt_pk_f32_fp8(p1, true);
    const uint32_t b3 = dense_pack_bf16x2_exact(a3[0] * sc, a3[1] * sc);
    return make_uint4(b0, b1, b2, b3);
#else
    float4 w0, w1;
    dense_nv_unpack8_f4_perm(w_u32, w0, w1);
    return make_uint4(
        dense_pack_bf16x2_exact(w0.x * sc, w0.y * sc),
        dense_pack_bf16x2_exact(w0.z * sc, w0.w * sc),
        dense_pack_bf16x2_exact(w1.x * sc, w1.y * sc),
        dense_pack_bf16x2_exact(w1.z * sc, w1.w * sc));
#endif
}

__device__ __forceinline__ uint2 dense_nv_load_s_k128_u2(const uint8_t* __restrict__ sr,
                                                         uint32_t nb16, uint32_t k_blk, bool s_a8) {
    const uint32_t u0 = k_blk >> 4;
    if (u0 + 8u <= nb16) {
        return load_u2_bytes(sr + u0, s_a8);
    }
    uint32_t lo = 0u, hi = 0u;
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        if (u0 + j < nb16)      lo |= static_cast<uint32_t>(sr[u0 + j]) << (j * 8u);
        if (u0 + 4u + j < nb16) hi |= static_cast<uint32_t>(sr[u0 + 4u + j]) << (j * 8u);
    }
    return make_uint2(lo, hi);
}

// Workgroup LDS-only barrier for gfx1201 (no L0/L1 global_inv flush)
__device__ __forceinline__ void dense_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// 100%-Coalesced `BK=64` BF16 / P12 Dense WMMA Core (`BM = M_TILES*16`, `BN = NWAVES*16`)
template <bool IS_P12, uint32_t M_TILES, uint32_t NWAVES>
__device__ __forceinline__ void dense_wmma_core_bf16_p12_k64(const uint8_t* __restrict__  w_bytes,
                                                             const uint32_t* __restrict__ p12_aux,
                                                             uint32_t total_nrows,
                                                             uint32_t wrow_base,
                                                             uint32_t seg_row_base,
                                                             uint32_t seg_nrows,
                                                             const uint16_t* __restrict__ X_m0,
                                                             const uint16_t* __restrict__ G_m0,
                                                             uint32_t K,
                                                             uint32_t m_valid,
                                                             bool x_a16,
                                                             bool w_a16,
                                                             bool g_a16,
                                                             bool fuse_gate,
                                                             uint4 (&s_x)[2][M_TILES * 16u][8],
                                                             uint4 (&s_w)[NWAVES][16][8],
                                                             d_v8f32 (&acc)[M_TILES]) {
    (void)p12_aux;
    (void)total_nrows;
    (void)w_a16;
    constexpr uint32_t BM            = M_TILES * 16u;
    constexpr uint32_t ROWS_PER_STEP = (NWAVES * 32u) / 8u;
    constexpr uint32_t X_ITERS       = (BM + ROWS_PER_STEP - 1u) / ROWS_PER_STEP;

    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t h_hlf = lane >> 4;
    const uint32_t l_idx = lane & 15u;
    const uint32_t sub_r = lane >> 3;
    const uint32_t sub_c = lane & 7u;
    const uint32_t k8    = K >> 3;

    const uint32_t ld_m0 = tid >> 3;
    const uint32_t ld_c8 = tid & 7u;
    const uint32_t ld_ck = ld_c8 << 3;

    auto load_x = [&](uint32_t k0, uint32_t buf) {
        #pragma unroll
        for (uint32_t i = 0u; i < X_ITERS; ++i) {
            const uint32_t ld_m = ld_m0 + i * ROWS_PER_STEP;
            if (ld_m < BM) {
                const uint32_t kc = k0 + ld_ck;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (ld_m < m_valid && kc < K) {
                    const uint64_t m_off = static_cast<uint64_t>(ld_m) * K;
                    v = load_x_gated8_wmma(X_m0 + m_off, G_m0 ? (G_m0 + m_off) : nullptr, kc >> 3, x_a16, g_a16, fuse_gate);
                }
                s_x[buf][ld_m][ld_c8 ^ (ld_m & 7u)] = v;
            }
        }
    };

    uint32_t esc_pos[4] = {0u, 0u, 0u, 0u};

    auto load_w_k64 = [&](uint32_t k0) {
        const uint32_t c = (k0 >> 3) + sub_c;
        #pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t r_loc = q * 4u + sub_r;
            const uint32_t seg_r = seg_row_base + wave * 16u + r_loc;
            const uint32_t r_cl  = (seg_r < seg_nrows) ? (wrow_base + seg_r) : (wrow_base + seg_nrows - 1u);
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (c < k8) {
                if constexpr (IS_P12) {
                    const P12Row pr = p12_row(w_bytes, p12_aux, total_nrows, r_cl, k8);
                    v = p12_load_chunk_mono(pr, c, esc_pos[q]);
                } else {
                    const uint16_t* __restrict__ wr =
                        reinterpret_cast<const uint16_t*>(w_bytes) + static_cast<uint64_t>(r_cl) * K;
                    v = bf_load8(wr + static_cast<uint64_t>(c) * 8ULL, w_a16);
                }
            }
            s_w[wave][r_loc][sub_c ^ (r_loc & 7u)] = v;
        }
    };

    const d_v8f32 z8 = d_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) acc[ms] = z8;
    if (K == 0u) return;

    load_x(0u, 0u);
    dense_lds_barrier();

    uint32_t buf = 0u;
    for (uint32_t k0 = 0u; k0 < K; k0 += 64u) {
        const uint32_t next_k   = k0 + 64u;
        const uint32_t next_buf = buf ^ 1u;
        load_w_k64(k0);
        if (next_k < K) {
            load_x(next_k, next_buf);
        }
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_wave_barrier();
#endif
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t c_loc = ks * 2u + h_hlf;
            const d_v8bf16 wf    = dense_u4_to_v8bf16(s_w[wave][l_idx][c_loc ^ (l_idx & 7u)]);
            #pragma unroll
            for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                const uint32_t mr = ms * 16u + l_idx;
                const d_v8bf16 xf = dense_u4_to_v8bf16(s_x[buf][mr][c_loc ^ (mr & 7u)]);
                acc[ms] = dense_wmma_bf16_16x16x16(wf, xf, acc[ms]);
            }
        }
        if (next_k < K) {
            dense_lds_barrier();
            buf = next_buf;
        }
    }
}

// 100%-Coalesced `BK=64` FP8_PerRow Dense WMMA Core (`BM = M_TILES*16`, `BN = NWAVES*16`)
// 4 contiguous lanes load 64 B (`4 x uint4`) per weight row into wave-private XOR-swizzled `s_w[NWAVES][16][4]` (1 KiB/wave!)
template <uint32_t M_TILES, uint32_t NWAVES>
__device__ __forceinline__ void dense_wmma_core_fp8_k64(const uint8_t* __restrict__  w_fp8,
                                                        uint32_t wrow_base,
                                                        uint32_t seg_row_base,
                                                        uint32_t seg_nrows,
                                                        const uint16_t* __restrict__ X_m0,
                                                        const uint16_t* __restrict__ G_m0,
                                                        uint32_t K,
                                                        uint32_t m_valid,
                                                        bool x_a16,
                                                        bool w_a16,
                                                        bool g_a16,
                                                        bool fuse_gate,
                                                        uint4 (&s_x)[2][M_TILES * 16u][8],
                                                        uint4 (&s_w)[NWAVES][16][4],
                                                        d_v8f32 (&acc)[M_TILES]) {
    constexpr uint32_t BM            = M_TILES * 16u;
    constexpr uint32_t ROWS_PER_STEP = (NWAVES * 32u) / 8u;
    constexpr uint32_t X_ITERS       = (BM + ROWS_PER_STEP - 1u) / ROWS_PER_STEP;

    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t h_hlf = lane >> 4;
    const uint32_t l_idx = lane & 15u;
    const uint32_t sub_r = lane >> 2; // 0..7 (8 rows concurrently)
    const uint32_t sub_c = lane & 3u; // 0..3 (4 contiguous uint4 = 64 B exact cache line!)

    const uint32_t ld_m0 = tid >> 3;
    const uint32_t ld_c8 = tid & 7u;
    const uint32_t ld_ck = ld_c8 << 3;

    auto load_x = [&](uint32_t k0, uint32_t buf) {
        #pragma unroll
        for (uint32_t i = 0u; i < X_ITERS; ++i) {
            const uint32_t ld_m = ld_m0 + i * ROWS_PER_STEP;
            if (ld_m < BM) {
                const uint32_t kc = k0 + ld_ck;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (ld_m < m_valid && kc < K) {
                    const uint64_t m_off = static_cast<uint64_t>(ld_m) * K;
                    v = load_x_gated8_wmma(X_m0 + m_off, G_m0 ? (G_m0 + m_off) : nullptr, kc >> 3, x_a16, g_a16, fuse_gate);
                }
                s_x[buf][ld_m][ld_c8 ^ (ld_m & 7u)] = v;
            }
        }
    };

    auto load_w_k64 = [&](uint32_t k0) {
        const uint32_t kc = k0 + sub_c * 16u;
        #pragma unroll
        for (uint32_t q = 0u; q < 2u; ++q) {
            const uint32_t r_loc = q * 8u + sub_r;
            const uint32_t seg_r = seg_row_base + wave * 16u + r_loc;
            const uint32_t r_cl  = (seg_r < seg_nrows) ? (wrow_base + seg_r) : (wrow_base + seg_nrows - 1u);
            const uint8_t* __restrict__ wr = w_fp8 + static_cast<uint64_t>(r_cl) * K;
            uint4 v;
            if (kc + 16u <= K) {
                v = load_u4_bytes(wr + kc, w_a16);
            } else if (kc + 8u <= K) {
                const uint2 lo = load_u2_bytes(wr + kc, false);
                v = make_uint4(lo.x, lo.y, 0u, 0u);
            } else {
                v = make_uint4(0u, 0u, 0u, 0u);
            }
            s_w[wave][r_loc][sub_c ^ ((r_loc >> 1) & 3u)] = v;
        }
    };

    const d_v8f32 z8 = d_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) acc[ms] = z8;
    if (K == 0u) return;

    load_x(0u, 0u);
    dense_lds_barrier();

    uint32_t buf = 0u;
    const uint32_t w_rsh = (l_idx >> 1) & 3u;
    for (uint32_t k0 = 0u; k0 < K; k0 += 64u) {
        const uint32_t next_k   = k0 + 64u;
        const uint32_t next_buf = buf ^ 1u;
        load_w_k64(k0);
        if (next_k < K) {
            load_x(next_k, next_buf);
        }
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_wave_barrier();
#endif
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint2    w_u2  = reinterpret_cast<const uint2*>(&s_w[wave][l_idx][ks ^ w_rsh])[h_hlf];
            const d_v8bf16 wf    = dense_u4_to_v8bf16(dense_wmma_fp8_decode8_to_u4_bf16(w_u2));
            const uint32_t c_loc = ks * 2u + h_hlf;
            #pragma unroll
            for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                const uint32_t mr = ms * 16u + l_idx;
                const d_v8bf16 xf = dense_u4_to_v8bf16(s_x[buf][mr][c_loc ^ (mr & 7u)]);
                acc[ms] = dense_wmma_bf16_16x16x16(wf, xf, acc[ms]);
            }
        }
        if (next_k < K) {
            dense_lds_barrier();
            buf = next_buf;
        }
    }
}

// 100%-Coalesced `BK_W=128, BK_X=64` NVFP4 Dense WMMA Core (`BM = M_TILES*16`, `BN = NWAVES*16`)
// 4 contiguous lanes load 64 B (`4 x uint4` = 128 FP4s) + `uint2` (8 scales) into wave-private LDS!
template <uint32_t M_TILES, uint32_t NWAVES>
__device__ __forceinline__ void dense_wmma_core_nvfp4_k128(const uint8_t* __restrict__  w_nv,
                                                           const uint8_t* __restrict__  s_e4m3,
                                                           uint32_t wrow_base,
                                                           uint32_t seg_row_base,
                                                           uint32_t seg_nrows,
                                                           const uint16_t* __restrict__ X_m0,
                                                           const uint16_t* __restrict__ G_m0,
                                                           uint32_t K,
                                                           uint32_t m_valid,
                                                           bool x_a16,
                                                           bool w_a16,
                                                           bool s_a8,
                                                           bool g_a16,
                                                           bool fuse_gate,
                                                           uint4 (&s_x)[2][M_TILES * 16u][8],
                                                           uint4 (&s_w)[NWAVES][16][4],
                                                           uint2 (&s_s)[NWAVES][16],
                                                           d_v8f32 (&acc)[M_TILES]) {
    constexpr uint32_t BM            = M_TILES * 16u;
    constexpr uint32_t ROWS_PER_STEP = (NWAVES * 32u) / 8u;
    constexpr uint32_t X_ITERS       = (BM + ROWS_PER_STEP - 1u) / ROWS_PER_STEP;

    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t h_hlf = lane >> 4;
    const uint32_t l_idx = lane & 15u;
    const uint32_t sub_r = lane >> 2;
    const uint32_t sub_c = lane & 3u;
    const uint32_t nb16  = K >> 4;
    const uint64_t row_w = static_cast<uint64_t>(nb16) * 8ULL;

    const uint32_t ld_m0 = tid >> 3;
    const uint32_t ld_c8 = tid & 7u;
    const uint32_t ld_ck = ld_c8 << 3;

    auto load_x = [&](uint32_t k0, uint32_t buf) {
        #pragma unroll
        for (uint32_t i = 0u; i < X_ITERS; ++i) {
            const uint32_t ld_m = ld_m0 + i * ROWS_PER_STEP;
            if (ld_m < BM) {
                const uint32_t kc = k0 + ld_ck;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (ld_m < m_valid && kc < K) {
                    const uint64_t m_off = static_cast<uint64_t>(ld_m) * K;
                    v = load_x_gated8_wmma(X_m0 + m_off, G_m0 ? (G_m0 + m_off) : nullptr, kc >> 3, x_a16, g_a16, fuse_gate);
                }
                s_x[buf][ld_m][ld_c8 ^ (ld_m & 7u)] = v;
            }
        }
    };

    auto load_w_k128 = [&](uint32_t k_blk) {
        const uint32_t kc = k_blk + sub_c * 32u;
        #pragma unroll
        for (uint32_t q = 0u; q < 2u; ++q) {
            const uint32_t r_loc = q * 8u + sub_r;
            const uint32_t seg_r = seg_row_base + wave * 16u + r_loc;
            const uint32_t r_cl  = (seg_r < seg_nrows) ? (wrow_base + seg_r) : (wrow_base + seg_nrows - 1u);
            const uint8_t* __restrict__ wr = w_nv + static_cast<uint64_t>(r_cl) * row_w;
            uint4 v;
            if (kc + 32u <= K) {
                v = load_u4_bytes(wr + (static_cast<uint64_t>(kc) >> 1), w_a16);
            } else if (kc < K) {
                const uint2 lo = load_u2_bytes(wr + (static_cast<uint64_t>(kc) >> 1), false);
                v = make_uint4(lo.x, lo.y, 0u, 0u);
            } else {
                v = make_uint4(0u, 0u, 0u, 0u);
            }
            s_w[wave][r_loc][sub_c ^ ((r_loc >> 1) & 3u)] = v;
        }
        if (lane < 16u) {
            const uint32_t seg_r = seg_row_base + wave * 16u + lane;
            const uint32_t r_cl  = (seg_r < seg_nrows) ? (wrow_base + seg_r) : (wrow_base + seg_nrows - 1u);
            s_s[wave][lane] = dense_nv_load_s_k128_u2(s_e4m3 + static_cast<uint64_t>(r_cl) * nb16, nb16, k_blk, s_a8);
        }
    };

    const d_v8f32 z8 = d_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) acc[ms] = z8;
    if (K == 0u) return;

    load_x(0u, 0u);
    dense_lds_barrier();

    uint32_t buf = 0u;
    const uint32_t w_rsh = (l_idx >> 1) & 3u;
    for (uint32_t k_blk = 0u; k_blk < K; k_blk += 128u) {
        load_w_k128(k_blk);
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_wave_barrier();
#endif
        #pragma unroll
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t k_cur = k_blk + sub * 64u;
            if (k_cur >= K) break;
            const uint32_t next_k   = k_cur + 64u;
            const uint32_t next_buf = buf ^ 1u;
            if (next_k < K) {
                load_x(next_k, next_buf);
            }

            const uint32_t sw   = (sub == 0u) ? s_s[wave][l_idx].x : s_s[wave][l_idx].y;
            const float2   sc01 = dense_wmma_fp8x2_to_f32x2(sw & 0xFFFFu);
            const float2   sc23 = dense_wmma_fp8x2_to_f32x2(sw >> 16);
            const float    sc_a[4] = {sc01.x, sc01.y, sc23.x, sc23.y};

            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t  c_w  = (sub * 2u + (ks >> 1)) ^ w_rsh;
                const uint32_t* wp   = reinterpret_cast<const uint32_t*>(&s_w[wave][l_idx][c_w]);
                const d_v8bf16  wf   = dense_u4_to_v8bf16(
                    dense_wmma_nv_decode8_to_u4_bf16(wp[(ks & 1u) * 2u + h_hlf], sc_a[ks]));
                const uint32_t  c_x  = ks * 2u + h_hlf;
                #pragma unroll
                for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
                    const uint32_t mr = ms * 16u + l_idx;
                    const d_v8bf16 xf = dense_u4_to_v8bf16(s_x[buf][mr][c_x ^ (mr & 7u)]);
                    acc[ms] = dense_wmma_bf16_16x16x16(wf, xf, acc[ms]);
                }
            }

            if (next_k < K) {
                dense_lds_barrier();
                buf = next_buf;
            }
        }
    }
}

template <typename OutT>
__device__ __forceinline__ void dense_wmma_store_row8(OutT* __restrict__ dst_row,
                                                      uint32_t col0,
                                                      uint32_t ncols,
                                                      const float (&vals)[8]) {
    if (col0 >= ncols) return;
    if constexpr (sizeof(OutT) == 2) {
        if (col0 + 8u <= ncols && ((reinterpret_cast<uintptr_t>(dst_row + col0) & 15ULL) == 0ULL)) {
            *reinterpret_cast<uint4*>(dst_row + col0) = make_uint4(
                bf_pack2(vals[0], vals[1]),
                bf_pack2(vals[2], vals[3]),
                bf_pack2(vals[4], vals[5]),
                bf_pack2(vals[6], vals[7]));
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (col0 + j < ncols) dst_row[col0 + j] = f2bf_rne(vals[j]);
            }
        }
    } else {
        if (col0 + 8u <= ncols && ((reinterpret_cast<uintptr_t>(dst_row + col0) & 15ULL) == 0ULL)) {
            auto* d4 = reinterpret_cast<float4*>(dst_row + col0);
            d4[0] = make_float4(vals[0], vals[1], vals[2], vals[3]);
            d4[1] = make_float4(vals[4], vals[5], vals[6], vals[7]);
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (col0 + j < ncols) dst_row[col0 + j] = vals[j];
            }
        }
    }
}

template <bool IS_P12, typename OutT, uint32_t M_TILES, uint32_t NWAVES>
__global__ __launch_bounds__(NWAVES * 32u) void dense_wmma_bf16_p12_kernel(const uint8_t* __restrict__  w_bytes,
                                                                           const uint32_t* __restrict__ p12_aux,
                                                                           const uint16_t* __restrict__ X,
                                                                           const uint16_t* __restrict__ G,
                                                                           OutT* __restrict__           Y,
                                                                           DenseGemvParams              p) {
    constexpr uint32_t BM  = M_TILES * 16u;
    constexpr uint32_t BN  = NWAVES * 16u;
    const uint32_t col_blk = blockIdx.x * BN;
    const uint32_t m0      = blockIdx.y * BM;
    if (col_blk >= p.out_rows || m0 >= p.num_rows) return;
    const uint32_t m_valid = (p.num_rows - m0 < BM) ? (p.num_rows - m0) : BM;

    alignas(16) __shared__ uint4 s_x[2][BM][8];
    alignas(16) __shared__ uint4 s_w[NWAVES][16][8];
    d_v8f32 acc[M_TILES];
    dense_wmma_core_bf16_p12_k64<IS_P12, M_TILES, NWAVES>(
        w_bytes, p12_aux, p.out_rows, 0u, col_blk, p.out_rows,
        X + static_cast<uint64_t>(m0) * p.in_cols,
        G ? (G + static_cast<uint64_t>(m0) * p.in_cols) : nullptr,
        p.in_cols, m_valid,
        (p.flags & 2u) != 0u, (p.flags & 4u) != 0u, (p.flags & 8u) != 0u, (p.flags & 1u) != 0u,
        s_x, s_w, acc);

    const uint32_t wave  = threadIdx.x >> 5;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t h_hlf = lane >> 4;
    const uint32_t l_idx = lane & 15u;
    const uint32_t col0  = col_blk + wave * 16u + h_hlf * 8u;
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        const uint32_t mr = ms * 16u + l_idx;
        if (mr < m_valid) {
            float vals[8];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) vals[j] = acc[ms][j];
            dense_wmma_store_row8<OutT>(
                Y + static_cast<uint64_t>(m0 + mr) * p.out_rows, col0, p.out_rows, vals);
        }
    }
}

template <typename OutT, uint32_t M_TILES, uint32_t NWAVES>
__global__ __launch_bounds__(NWAVES * 32u) void dense_wmma_fp8_kernel(const uint8_t* __restrict__  w_fp8,
                                                                      const float* __restrict__    scales,
                                                                      const uint16_t* __restrict__ X,
                                                                      const uint16_t* __restrict__ G,
                                                                      OutT* __restrict__           Y,
                                                                      DenseGemvParams              p) {
    constexpr uint32_t BM  = M_TILES * 16u;
    constexpr uint32_t BN  = NWAVES * 16u;
    const uint32_t col_blk = blockIdx.x * BN;
    const uint32_t m0      = blockIdx.y * BM;
    if (col_blk >= p.out_rows || m0 >= p.num_rows) return;
    const uint32_t m_valid = (p.num_rows - m0 < BM) ? (p.num_rows - m0) : BM;

    alignas(16) __shared__ uint4 s_x[2][BM][8];
    alignas(16) __shared__ uint4 s_w[NWAVES][16][4];
    const bool w_a16 = ((reinterpret_cast<uintptr_t>(w_fp8) & 15ULL) == 0ULL) && ((p.in_cols & 15u) == 0u);
    d_v8f32 acc[M_TILES];
    dense_wmma_core_fp8_k64<M_TILES, NWAVES>(
        w_fp8, 0u, col_blk, p.out_rows,
        X + static_cast<uint64_t>(m0) * p.in_cols,
        G ? (G + static_cast<uint64_t>(m0) * p.in_cols) : nullptr,
        p.in_cols, m_valid,
        (p.flags & 2u) != 0u, w_a16, (p.flags & 8u) != 0u, (p.flags & 1u) != 0u,
        s_x, s_w, acc);

    const uint32_t wave  = threadIdx.x >> 5;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t h_hlf = lane >> 4;
    const uint32_t l_idx = lane & 15u;
    const uint32_t col0  = col_blk + wave * 16u + h_hlf * 8u;
    const bool per_row   = (p.flags & 32u) != 0u;
    const float sc_uni   = per_row ? 1.0f : scales[0];
    float sc_v[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t c = col0 + j;
        sc_v[j] = (per_row && c < p.out_rows) ? scales[c] : sc_uni;
    }
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        const uint32_t mr = ms * 16u + l_idx;
        if (mr < m_valid) {
            float vals[8];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) vals[j] = acc[ms][j] * sc_v[j];
            dense_wmma_store_row8<OutT>(
                Y + static_cast<uint64_t>(m0 + mr) * p.out_rows, col0, p.out_rows, vals);
        }
    }
}

template <typename OutT, uint32_t M_TILES, uint32_t NWAVES>
__global__ __launch_bounds__(NWAVES * 32u) void dense_wmma_nvfp4_kernel(const uint8_t* __restrict__  w_nv,
                                                                        const uint8_t* __restrict__  s_e4m3,
                                                                        const float* __restrict__    amax_b,
                                                                        const uint16_t* __restrict__ X,
                                                                        const uint16_t* __restrict__ G,
                                                                        OutT* __restrict__           Y,
                                                                        DenseGemvParams              p) {
    constexpr uint32_t BM  = M_TILES * 16u;
    constexpr uint32_t BN  = NWAVES * 16u;
    const uint32_t col_blk = blockIdx.x * BN;
    const uint32_t m0      = blockIdx.y * BM;
    if (col_blk >= p.out_rows || m0 >= p.num_rows) return;
    const uint32_t m_valid = (p.num_rows - m0 < BM) ? (p.num_rows - m0) : BM;

    alignas(16) __shared__ uint4 s_x[2][BM][8];
    alignas(16) __shared__ uint4 s_w[NWAVES][16][4];
    alignas(8)  __shared__ uint2 s_s[NWAVES][16];
    const bool w_a16 = ((p.flags & 4u) != 0u) && ((p.in_cols & 31u) == 0u);
    const bool s_a8  = ((reinterpret_cast<uintptr_t>(s_e4m3) & 7ULL) == 0ULL) && (((p.in_cols >> 4) & 7u) == 0u);
    d_v8f32 acc[M_TILES];
    dense_wmma_core_nvfp4_k128<M_TILES, NWAVES>(
        w_nv, s_e4m3, 0u, col_blk, p.out_rows,
        X + static_cast<uint64_t>(m0) * p.in_cols,
        G ? (G + static_cast<uint64_t>(m0) * p.in_cols) : nullptr,
        p.in_cols, m_valid,
        (p.flags & 2u) != 0u, w_a16, s_a8, (p.flags & 8u) != 0u, (p.flags & 1u) != 0u,
        s_x, s_w, s_s, acc);

    const uint32_t wave  = threadIdx.x >> 5;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t h_hlf = lane >> 4;
    const uint32_t l_idx = lane & 15u;
    const uint32_t col0  = col_blk + wave * 16u + h_hlf * 8u;
    const bool per_row   = (p.flags & 16u) != 0u;
    const float gs_uni   = per_row ? 1.0f : nv_global_scale(amax_b[0], p.outer_denom);
    float gs_v[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t c = col0 + j;
        gs_v[j] = (per_row && c < p.out_rows) ? nv_global_scale(amax_b[c], p.outer_denom) : gs_uni;
    }
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        const uint32_t mr = ms * 16u + l_idx;
        if (mr < m_valid) {
            float vals[8];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) vals[j] = acc[ms][j] * gs_v[j];
            dense_wmma_store_row8<OutT>(
                Y + static_cast<uint64_t>(m0 + mr) * p.out_rows, col0, p.out_rows, vals);
        }
    }
}

// Phase 6 High-Occupancy Split-K (`K_WAVES=4`, 128T) Fused `w_r [384] + w_sink [24] [+ w_kv_taps [64]]`
// `BM=16, BN=16` BF16 WMMA kernel:
//   - Fixes 26-wave CU starvation (`104..120` waves @ R=16, `416..480` waves @ R=64 -> 6.5..7.5 waves/CU!).
//   - ZERO `s_x` LDS and ZERO workgroup barriers in K-loop (direct L2-resident `x` loads per lane!);
//     4 KiB wave-private `s_w` unioned with `s_red[4][16][16]` (exact 1 single LDS reduction at end!).
template <uint32_t QK_CODE>
__global__ __launch_bounds__(128) void inproj_r_sink_wmma_kernel(
    const uint8_t* __restrict__  wr_data, const void* __restrict__ wr_scales, const float* __restrict__ wr_amax,
    uint32_t wr_flags, float wr_denom,
    const uint8_t* __restrict__  ws_data, const void* __restrict__ ws_scales, const float* __restrict__ ws_amax,
    uint32_t ws_flags, float ws_denom,
    const uint8_t* __restrict__  wt_data, const void* __restrict__ wt_scales, const float* __restrict__ wt_amax,
    uint32_t wt_flags, float wt_denom, bool has_taps,
    const uint16_t* __restrict__ x_q, const uint16_t* __restrict__ x_k, const uint16_t* __restrict__ x_v,
    uint16_t* __restrict__       out_r, uint16_t* __restrict__ out_sink,
    uint16_t* __restrict__       out_kt, uint16_t* __restrict__ out_vt,
    uint32_t num_rows, uint32_t in_cols, uint32_t x_flags) {
    constexpr uint32_t K_WAVES = 4u;
    const uint32_t bx    = blockIdx.x;
    const uint32_t nblks = has_taps ? 30u : 26u;
    const uint32_t m0    = blockIdx.y * 16u;
    if (bx >= nblks || m0 >= num_rows) return;
    const uint32_t m_valid = (num_rows - m0 < 16u) ? (num_rows - m0) : 16u;

    const uint8_t*  w_data;
    const void*     w_scales;
    const float*    w_amax;
    const uint16_t* X_sel;
    uint16_t*       y_dst;
    uint32_t        total_nrows, wrow_base, seg_row_base, seg_nrows, w_flags;
    float           w_denom;
    bool            x_a16;

    if (bx < 24u) {
        w_data = wr_data; w_scales = wr_scales; w_amax = wr_amax; w_flags = wr_flags; w_denom = wr_denom;
        total_nrows = 384u; wrow_base = 0u; seg_row_base = bx * 16u; seg_nrows = 384u;
        X_sel = x_q; y_dst = out_r; x_a16 = (x_flags & 2u) != 0u;
    } else if (bx < 26u) {
        w_data = ws_data; w_scales = ws_scales; w_amax = ws_amax; w_flags = ws_flags; w_denom = ws_denom;
        total_nrows = 24u; wrow_base = 0u; seg_row_base = (bx - 24u) * 16u; seg_nrows = 24u;
        X_sel = x_q; y_dst = out_sink; x_a16 = (x_flags & 2u) != 0u;
    } else if (bx < 28u) {
        w_data = wt_data; w_scales = wt_scales; w_amax = wt_amax; w_flags = wt_flags; w_denom = wt_denom;
        total_nrows = 64u; wrow_base = 0u; seg_row_base = (bx - 26u) * 16u; seg_nrows = 32u;
        X_sel = x_k; y_dst = out_kt; x_a16 = (x_flags & 4u) != 0u;
    } else {
        w_data = wt_data; w_scales = wt_scales; w_amax = wt_amax; w_flags = wt_flags; w_denom = wt_denom;
        total_nrows = 64u; wrow_base = 32u; seg_row_base = (bx - 28u) * 16u; seg_nrows = 32u;
        X_sel = x_v; y_dst = out_vt; x_a16 = (x_flags & 8u) != 0u;
    }

    const uint32_t tid   = threadIdx.x;
    const uint32_t kw    = tid >> 5;      // 0..3 (Split-K wave index)
    const uint32_t lane  = tid & 31u;
    const uint32_t h_hlf = lane >> 4;
    const uint32_t l_idx = lane & 15u;
    const uint32_t K     = in_cols;

    const bool      mr_ok     = (l_idx < m_valid);
    const uint16_t* x_row_ptr = X_sel + static_cast<uint64_t>(m0 + (mr_ok ? l_idx : 0u)) * K;
    const bool      x_fast    = x_a16 && ((K & 7u) == 0u);

    auto load_x_frag = [&](uint32_t k_sub) -> d_v8bf16 {
        const uint32_t kc = k_sub + h_hlf * 8u;
        if (mr_ok && kc < K) {
            return dense_u4_to_v8bf16(bf_load8(x_row_ptr + kc, x_fast));
        }
        return dense_u4_to_v8bf16(make_uint4(0u, 0u, 0u, 0u));
    };

    union SharedRSink {
        alignas(16) uint4 s_w8[K_WAVES][16][8]; // 8 KiB (BF16/P12)
        struct {
            alignas(16) uint4 s_w4[K_WAVES][16][4]; // 4 KiB (FP8/NVFP4)
            alignas(8)  uint2 s_s[K_WAVES][16];     // 512 B (NVFP4 scales)
        } q;
        alignas(16) float s_red[K_WAVES][16][16];   // 4 KiB (end-of-K reduction)
    };
    __shared__ SharedRSink sh;

    d_v8f32 acc = d_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if constexpr (QK_CODE == 0u || QK_CODE == 1u) {
        const uint32_t sub_r = lane >> 3;
        const uint32_t sub_c = lane & 7u;
        const uint32_t k8    = K >> 3;
        const bool     w_a16 = (w_flags & 4u) != 0u;
        const auto*    p12_a = static_cast<const uint32_t*>(w_scales);
        uint32_t esc_pos[4]  = {0u, 0u, 0u, 0u};

        for (uint32_t k0 = kw * 64u; k0 < K; k0 += K_WAVES * 64u) {
            const uint32_t c = (k0 >> 3) + sub_c;
            #pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t r_loc = q * 4u + sub_r;
                const uint32_t seg_r = seg_row_base + r_loc;
                const uint32_t r_cl  = (seg_r < seg_nrows) ? (wrow_base + seg_r) : (wrow_base + seg_nrows - 1u);
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (c < k8) {
                    if constexpr (QK_CODE == 1u) {
                        const P12Row pr = p12_row(w_data, p12_a, total_nrows, r_cl, k8);
                        v = p12_load_chunk_mono(pr, c, esc_pos[q]);
                    } else {
                        const uint16_t* wr = reinterpret_cast<const uint16_t*>(w_data) + static_cast<uint64_t>(r_cl) * K;
                        v = bf_load8(wr + static_cast<uint64_t>(c) * 8ULL, w_a16);
                    }
                }
                sh.s_w8[kw][r_loc][sub_c ^ (r_loc & 7u)] = v;
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_wave_barrier();
#endif
            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t c_loc = ks * 2u + h_hlf;
                const d_v8bf16 wf    = dense_u4_to_v8bf16(sh.s_w8[kw][l_idx][c_loc ^ (l_idx & 7u)]);
                const d_v8bf16 xf    = load_x_frag(k0 + ks * 16u);
                acc = dense_wmma_bf16_16x16x16(wf, xf, acc);
            }
        }
    } else if constexpr (QK_CODE == 2u) {
        const uint32_t sub_r = lane >> 2;
        const uint32_t sub_c = lane & 3u;
        const uint32_t w_rsh = (l_idx >> 1) & 3u;
        const bool     w_a16 = ((reinterpret_cast<uintptr_t>(w_data) & 15ULL) == 0ULL) && ((K & 15u) == 0u);

        // Precompute the 2 weight row pointers for this lane's coalesced 64B load!
        const uint32_t seg_r0 = seg_row_base + sub_r;
        const uint32_t seg_r1 = seg_row_base + 8u + sub_r;
        const uint32_t r_cl0  = (seg_r0 < seg_nrows) ? (wrow_base + seg_r0) : (wrow_base + seg_nrows - 1u);
        const uint32_t r_cl1  = (seg_r1 < seg_nrows) ? (wrow_base + seg_r1) : (wrow_base + seg_nrows - 1u);
        const uint8_t* wr0    = w_data + static_cast<uint64_t>(r_cl0) * K;
        const uint8_t* wr1    = w_data + static_cast<uint64_t>(r_cl1) * K;

        for (uint32_t k0 = kw * 64u; k0 < K; k0 += K_WAVES * 64u) {
            const uint32_t kc = k0 + sub_c * 16u;
            uint4 v0, v1;
            if (kc + 16u <= K) {
                v0 = load_u4_bytes(wr0 + kc, w_a16);
                v1 = load_u4_bytes(wr1 + kc, w_a16);
            } else if (kc + 8u <= K) {
                const uint2 lo0 = load_u2_bytes(wr0 + kc, false);
                const uint2 lo1 = load_u2_bytes(wr1 + kc, false);
                v0 = make_uint4(lo0.x, lo0.y, 0u, 0u);
                v1 = make_uint4(lo1.x, lo1.y, 0u, 0u);
            } else {
                v0 = make_uint4(0u, 0u, 0u, 0u);
                v1 = make_uint4(0u, 0u, 0u, 0u);
            }
            sh.q.s_w4[kw][sub_r][sub_c ^ ((sub_r >> 1) & 3u)]           = v0;
            sh.q.s_w4[kw][8u + sub_r][sub_c ^ (((8u + sub_r) >> 1) & 3u)] = v1;
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_wave_barrier();
#endif
            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint2    w_u2 = reinterpret_cast<const uint2*>(&sh.q.s_w4[kw][l_idx][ks ^ w_rsh])[h_hlf];
                const d_v8bf16 wf   = dense_u4_to_v8bf16(dense_wmma_fp8_decode8_to_u4_bf16(w_u2));
                const d_v8bf16 xf   = load_x_frag(k0 + ks * 16u);
                acc = dense_wmma_bf16_16x16x16(wf, xf, acc);
            }
        }
    } else {
        const uint32_t sub_r = lane >> 2;
        const uint32_t sub_c = lane & 3u;
        const uint32_t w_rsh = (l_idx >> 1) & 3u;
        const uint32_t nb16  = K >> 4;
        const uint64_t row_w = static_cast<uint64_t>(nb16) * 8ULL;
        const bool     w_a16 = ((w_flags & 4u) != 0u) && ((K & 31u) == 0u);
        const bool     s_a8  = ((reinterpret_cast<uintptr_t>(w_scales) & 7ULL) == 0ULL) && ((nb16 & 7u) == 0u);
        const auto*    sc_b  = static_cast<const uint8_t*>(w_scales);

        const uint32_t seg_r0 = seg_row_base + sub_r;
        const uint32_t seg_r1 = seg_row_base + 8u + sub_r;
        const uint32_t r_cl0  = (seg_r0 < seg_nrows) ? (wrow_base + seg_r0) : (wrow_base + seg_nrows - 1u);
        const uint32_t r_cl1  = (seg_r1 < seg_nrows) ? (wrow_base + seg_r1) : (wrow_base + seg_nrows - 1u);
        const uint8_t* wr0    = w_data + static_cast<uint64_t>(r_cl0) * row_w;
        const uint8_t* wr1    = w_data + static_cast<uint64_t>(r_cl1) * row_w;
        const uint32_t s_seg  = seg_row_base + l_idx;
        const uint32_t s_rcl  = (s_seg < seg_nrows) ? (wrow_base + s_seg) : (wrow_base + seg_nrows - 1u);
        const uint8_t* sr     = sc_b + static_cast<uint64_t>(s_rcl) * nb16;

        for (uint32_t k_blk = kw * 128u; k_blk < K; k_blk += K_WAVES * 128u) {
            const uint32_t kc = k_blk + sub_c * 32u;
            uint4 v0, v1;
            if (kc + 32u <= K) {
                v0 = load_u4_bytes(wr0 + (kc >> 1), w_a16);
                v1 = load_u4_bytes(wr1 + (kc >> 1), w_a16);
            } else if (kc + 16u <= K) {
                const uint2 lo0 = load_u2_bytes(wr0 + (kc >> 1), false);
                const uint2 lo1 = load_u2_bytes(wr1 + (kc >> 1), false);
                v0 = make_uint4(lo0.x, lo0.y, 0u, 0u);
                v1 = make_uint4(lo1.x, lo1.y, 0u, 0u);
            } else {
                v0 = make_uint4(0u, 0u, 0u, 0u);
                v1 = make_uint4(0u, 0u, 0u, 0u);
            }
            sh.q.s_w4[kw][sub_r][sub_c ^ ((sub_r >> 1) & 3u)]           = v0;
            sh.q.s_w4[kw][8u + sub_r][sub_c ^ (((8u + sub_r) >> 1) & 3u)] = v1;
            if (lane < 16u) {
                sh.q.s_s[kw][lane] = dense_nv_load_s_k128_u2(sr, nb16, k_blk, s_a8);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_wave_barrier();
#endif
            const uint2 sc8 = sh.q.s_s[kw][l_idx];
            #pragma unroll
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t k0 = k_blk + sub * 64u;
                if (k0 >= K) break;
                const uint32_t sc4 = (sub == 0u) ? sc8.x : sc8.y;
                #pragma unroll
                for (uint32_t ks = 0u; ks < 4u; ++ks) {
                    const uint32_t  c_sw = (sub * 2u + (ks >> 1)) ^ w_rsh;
                    const uint32_t* wp   = reinterpret_cast<const uint32_t*>(&sh.q.s_w4[kw][l_idx][c_sw]);
                    const uint32_t  w_u32 = wp[(ks & 1u) * 2u + h_hlf];
                    const float     sc    = dense_fp8_e4m3_to_f32_perm((sc4 >> (ks * 8u)) & 0xFFu);
                    const d_v8bf16  wf    = dense_u4_to_v8bf16(dense_wmma_nv_decode8_to_u4_bf16(w_u32, sc));
                    const d_v8bf16  xf    = load_x_frag(k0 + ks * 16u);
                    acc = dense_wmma_bf16_16x16x16(wf, xf, acc);
                }
            }
        }
    }

    // End-of-K Split-K reduction across the 4 waves (aliases `sh.s_w` -> ZERO extra LDS!)
    dense_lds_barrier();
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        sh.s_red[kw][l_idx][h_hlf * 8u + j] = acc[j];
    }
    dense_lds_barrier();

    if (kw != 0u || !mr_ok) return;

    const uint32_t col0 = seg_row_base + h_hlf * 8u;
    float sc_v[8];
    if constexpr (QK_CODE == 2u) {
        const auto* sp      = static_cast<const float*>(w_scales);
        const bool  per_row = (w_flags & 32u) != 0u;
        const float sc_uni  = per_row ? 1.0f : sp[0];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            sc_v[j] = (per_row && col0 + j < seg_nrows) ? sp[wrow_base + col0 + j] : sc_uni;
        }
    } else if constexpr (QK_CODE == 3u) {
        const bool  per_row = (w_flags & 16u) != 0u;
        const float gs_uni  = per_row ? 1.0f : nv_global_scale(w_amax[0], w_denom);
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            sc_v[j] = (per_row && col0 + j < seg_nrows) ? nv_global_scale(w_amax[wrow_base + col0 + j], w_denom) : gs_uni;
        }
    } else {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) sc_v[j] = 1.0f;
    }

    float vals[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t col = h_hlf * 8u + j;
        const float sum = (sh.s_red[0][l_idx][col] + sh.s_red[1][l_idx][col])
                        + (sh.s_red[2][l_idx][col] + sh.s_red[3][l_idx][col]);
        vals[j] = (QK_CODE >= 2u) ? (sum * sc_v[j]) : sum;
    }
    dense_wmma_store_row8<uint16_t>(
        y_dst + static_cast<uint64_t>(m0 + l_idx) * seg_nrows, col0, seg_nrows, vals);
}

// Uniform-block `inproj_main` (`64` blocks = 3072 Q + 3072 Gate + 1024 K + 1024 V)
__device__ __forceinline__ bool map_main_inproj_blk128(uint32_t bx,
                                                       const uint16_t* x_q, const uint16_t* x_k, const uint16_t* x_v,
                                                       uint16_t* out_q, uint16_t* out_gate, uint16_t* out_k, uint16_t* out_v,
                                                       uint32_t flags,
                                                       uint32_t& sub_idx, uint32_t& wrow_base, uint32_t& seg_row_base,
                                                       uint32_t& seg_nrows, const uint16_t*& X_sel, uint16_t*& Y_sel, bool& x_a16) {
    if (bx < 24u) {
        sub_idx = 0u; wrow_base = 0u;    seg_row_base = bx * 128u;        seg_nrows = 3072u; X_sel = x_q; Y_sel = out_q;    x_a16 = (flags & 2u) != 0u; return true;
    }
    if (bx < 48u) {
        sub_idx = 1u; wrow_base = 3072u; seg_row_base = (bx - 24u) * 128u; seg_nrows = 3072u; X_sel = x_q; Y_sel = out_gate; x_a16 = (flags & 2u) != 0u; return true;
    }
    if (bx < 56u) {
        sub_idx = 2u; wrow_base = 6144u; seg_row_base = (bx - 48u) * 128u; seg_nrows = 1024u; X_sel = x_k; Y_sel = out_k;    x_a16 = (flags & 4u) != 0u; return true;
    }
    if (bx < 64u) {
        sub_idx = 3u; wrow_base = 7168u; seg_row_base = (bx - 56u) * 128u; seg_nrows = 1024u; X_sel = x_v; Y_sel = out_v;    x_a16 = (flags & 8u) != 0u; return true;
    }
    return false;
}

// Uniform-block `inproj_unified` (`70` blocks covering all 8 segments cleanly with 0 warp divergence!)
__device__ __forceinline__ bool map_unified_inproj_blk128(uint32_t bx,
                                                          const uint16_t* x_q, const uint16_t* x_k, const uint16_t* x_v,
                                                          uint16_t* out_q, uint16_t* out_r, uint16_t* out_gate, uint16_t* out_sink,
                                                          uint16_t* out_k, uint16_t* out_v, uint16_t* out_kt, uint16_t* out_vt,
                                                          uint32_t flags,
                                                          uint32_t& wrow_base, uint32_t& seg_row_base, uint32_t& seg_nrows,
                                                          const uint16_t*& X_sel, uint16_t*& Y_sel, bool& x_a16) {
    if (bx < 24u) {
        wrow_base = 0u;    seg_row_base = bx * 128u;         seg_nrows = 3072u; X_sel = x_q; Y_sel = out_q;    x_a16 = (flags & 2u) != 0u; return true;
    }
    if (bx < 27u) {
        wrow_base = 3072u; seg_row_base = (bx - 24u) * 128u; seg_nrows = 384u;  X_sel = x_q; Y_sel = out_r;    x_a16 = (flags & 2u) != 0u; return true;
    }
    if (bx < 51u) {
        wrow_base = 3456u; seg_row_base = (bx - 27u) * 128u; seg_nrows = 3072u; X_sel = x_q; Y_sel = out_gate; x_a16 = (flags & 2u) != 0u; return true;
    }
    if (bx == 51u) {
        wrow_base = 6528u; seg_row_base = 0u;                seg_nrows = 24u;   X_sel = x_q; Y_sel = out_sink; x_a16 = (flags & 2u) != 0u; return true;
    }
    if (bx < 60u) {
        wrow_base = 6552u; seg_row_base = (bx - 52u) * 128u; seg_nrows = 1024u; X_sel = x_k; Y_sel = out_k;    x_a16 = (flags & 4u) != 0u; return true;
    }
    if (bx < 68u) {
        wrow_base = 7576u; seg_row_base = (bx - 60u) * 128u; seg_nrows = 1024u; X_sel = x_v; Y_sel = out_v;    x_a16 = (flags & 8u) != 0u; return true;
    }
    if (bx == 68u) {
        if ((flags & 1u) == 0u) return false;
        wrow_base = 8600u; seg_row_base = 0u;                seg_nrows = 32u;   X_sel = x_k; Y_sel = out_kt;   x_a16 = (flags & 4u) != 0u; return true;
    }
    if (bx == 69u) {
        if ((flags & 1u) == 0u) return false;
        wrow_base = 8632u; seg_row_base = 0u;                seg_nrows = 32u;   X_sel = x_v; Y_sel = out_vt;   x_a16 = (flags & 8u) != 0u; return true;
    }
    return false;
}

template <bool IS_P12, uint32_t M_TILES>
__global__ __launch_bounds__(256) void inproj_main_wmma_bf16_p12_kernel(
    const uint8_t* __restrict__ w_bytes, const uint32_t* __restrict__ p12_aux,
    const uint16_t* __restrict__ x_q, const uint16_t* __restrict__ x_k, const uint16_t* __restrict__ x_v,
    uint16_t* __restrict__ out_q, uint16_t* __restrict__ out_gate,
    uint16_t* __restrict__ out_k, uint16_t* __restrict__ out_v,
    InProjParams p) {
    constexpr uint32_t BM = M_TILES * 16u;
    const uint32_t m0     = blockIdx.y * BM;
    if (m0 >= p.num_rows) return;
    uint32_t sub_idx, wrow_base, seg_row_base, seg_nrows;
    const uint16_t* X_sel;
    uint16_t* Y_sel;
    bool x_a16;
    if (!map_main_inproj_blk128(blockIdx.x, x_q, x_k, x_v, out_q, out_gate, out_k, out_v, p.flags,
                                sub_idx, wrow_base, seg_row_base, seg_nrows, X_sel, Y_sel, x_a16)) return;
    const uint32_t m_valid = (p.num_rows - m0 < BM) ? (p.num_rows - m0) : BM;

    alignas(16) __shared__ uint4 s_x[2][BM][8];
    alignas(16) __shared__ uint4 s_w[8][16][8];
    d_v8f32 acc[M_TILES];
    dense_wmma_core_bf16_p12_k64<IS_P12, M_TILES, 8u>(
        w_bytes, p12_aux, kInProjMainRows, wrow_base, seg_row_base, seg_nrows,
        X_sel + static_cast<uint64_t>(m0) * p.in_cols, nullptr, p.in_cols, m_valid,
        x_a16, (p.flags & 16u) != 0u, false, false, s_x, s_w, acc);

    const uint32_t wave  = threadIdx.x >> 5;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t h_hlf = lane >> 4;
    const uint32_t l_idx = lane & 15u;
    const uint32_t col0  = seg_row_base + wave * 16u + h_hlf * 8u;
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        const uint32_t mr = ms * 16u + l_idx;
        if (mr < m_valid) {
            float vals[8];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) vals[j] = acc[ms][j];
            dense_wmma_store_row8<uint16_t>(
                Y_sel + static_cast<uint64_t>(m0 + mr) * seg_nrows, col0, seg_nrows, vals);
        }
    }
}

template <uint32_t M_TILES>
__global__ __launch_bounds__(256) void inproj_main_wmma_fp8_kernel(
    const uint8_t* __restrict__ w_fp8, const float* __restrict__ scales,
    const uint16_t* __restrict__ x_q, const uint16_t* __restrict__ x_k, const uint16_t* __restrict__ x_v,
    uint16_t* __restrict__ out_q, uint16_t* __restrict__ out_gate,
    uint16_t* __restrict__ out_k, uint16_t* __restrict__ out_v,
    InProjParams p) {
    constexpr uint32_t BM = M_TILES * 16u;
    const uint32_t m0     = blockIdx.y * BM;
    if (m0 >= p.num_rows) return;
    uint32_t sub_idx, wrow_base, seg_row_base, seg_nrows;
    const uint16_t* X_sel;
    uint16_t* Y_sel;
    bool x_a16;
    if (!map_main_inproj_blk128(blockIdx.x, x_q, x_k, x_v, out_q, out_gate, out_k, out_v, p.flags,
                                sub_idx, wrow_base, seg_row_base, seg_nrows, X_sel, Y_sel, x_a16)) return;
    const uint32_t m_valid = (p.num_rows - m0 < BM) ? (p.num_rows - m0) : BM;

    alignas(16) __shared__ uint4 s_x[2][BM][8];
    alignas(16) __shared__ uint4 s_w[8][16][4];
    const bool w_a16 = ((reinterpret_cast<uintptr_t>(w_fp8) & 15ULL) == 0ULL) && ((p.in_cols & 15u) == 0u);
    d_v8f32 acc[M_TILES];
    dense_wmma_core_fp8_k64<M_TILES, 8u>(
        w_fp8, wrow_base, seg_row_base, seg_nrows,
        X_sel + static_cast<uint64_t>(m0) * p.in_cols, nullptr, p.in_cols, m_valid,
        x_a16, w_a16, false, false, s_x, s_w, acc);

    const uint32_t wave  = threadIdx.x >> 5;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t h_hlf = lane >> 4;
    const uint32_t l_idx = lane & 15u;
    const uint32_t col0  = seg_row_base + wave * 16u + h_hlf * 8u;
    const bool per_row   = (p.flags & 128u) != 0u;
    const float sc_uni   = per_row ? 1.0f : scales[0];
    float sc_v[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        sc_v[j] = (per_row && col0 + j < seg_nrows) ? scales[wrow_base + col0 + j] : sc_uni;
    }
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        const uint32_t mr = ms * 16u + l_idx;
        if (mr < m_valid) {
            float vals[8];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) vals[j] = acc[ms][j] * sc_v[j];
            dense_wmma_store_row8<uint16_t>(
                Y_sel + static_cast<uint64_t>(m0 + mr) * seg_nrows, col0, seg_nrows, vals);
        }
    }
}

template <uint32_t M_TILES>
__global__ __launch_bounds__(256) void inproj_main_wmma_nvfp4_kernel(
    const uint8_t* __restrict__ w_nv, const uint8_t* __restrict__ s_e4m3, const float* __restrict__ amax_b,
    const uint16_t* __restrict__ x_q, const uint16_t* __restrict__ x_k, const uint16_t* __restrict__ x_v,
    uint16_t* __restrict__ out_q, uint16_t* __restrict__ out_gate,
    uint16_t* __restrict__ out_k, uint16_t* __restrict__ out_v,
    InProjParams p) {
    constexpr uint32_t BM = M_TILES * 16u;
    const uint32_t m0     = blockIdx.y * BM;
    if (m0 >= p.num_rows) return;
    uint32_t sub_idx, wrow_base, seg_row_base, seg_nrows;
    const uint16_t* X_sel;
    uint16_t* Y_sel;
    bool x_a16;
    if (!map_main_inproj_blk128(blockIdx.x, x_q, x_k, x_v, out_q, out_gate, out_k, out_v, p.flags,
                                sub_idx, wrow_base, seg_row_base, seg_nrows, X_sel, Y_sel, x_a16)) return;
    const uint32_t m_valid = (p.num_rows - m0 < BM) ? (p.num_rows - m0) : BM;

    alignas(16) __shared__ uint4 s_x[2][BM][8];
    alignas(16) __shared__ uint4 s_w[8][16][4];
    alignas(8)  __shared__ uint2 s_s[8][16];
    const bool w_a16 = ((p.flags & 16u) != 0u) && ((p.in_cols & 31u) == 0u);
    const bool s_a8  = ((reinterpret_cast<uintptr_t>(s_e4m3) & 7ULL) == 0ULL) && (((p.in_cols >> 4) & 7u) == 0u);
    d_v8f32 acc[M_TILES];
    dense_wmma_core_nvfp4_k128<M_TILES, 8u>(
        w_nv, s_e4m3, wrow_base, seg_row_base, seg_nrows,
        X_sel + static_cast<uint64_t>(m0) * p.in_cols, nullptr, p.in_cols, m_valid,
        x_a16, w_a16, s_a8, false, false, s_x, s_w, s_s, acc);

    const uint32_t wave  = threadIdx.x >> 5;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t h_hlf = lane >> 4;
    const uint32_t l_idx = lane & 15u;
    const uint32_t col0  = seg_row_base + wave * 16u + h_hlf * 8u;
    const uint32_t amax_mode = (p.flags >> 5) & 3u;
    const float gs_uni = (amax_mode == 2u) ? 1.0f
                       : nv_global_scale(amax_b[(amax_mode == 1u) ? sub_idx : 0u], p.outer_denom);
    float gs_v[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        gs_v[j] = (amax_mode == 2u && col0 + j < seg_nrows)
                ? nv_global_scale(amax_b[wrow_base + col0 + j], p.outer_denom)
                : gs_uni;
    }
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        const uint32_t mr = ms * 16u + l_idx;
        if (mr < m_valid) {
            float vals[8];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) vals[j] = acc[ms][j] * gs_v[j];
            dense_wmma_store_row8<uint16_t>(
                Y_sel + static_cast<uint64_t>(m0 + mr) * seg_nrows, col0, seg_nrows, vals);
        }
    }
}

template <bool IS_P12, uint32_t M_TILES>
__global__ __launch_bounds__(256) void inproj_unified_wmma_bf16_p12_kernel(
    const uint8_t* __restrict__ w_bytes, const uint32_t* __restrict__ p12_aux,
    const uint16_t* __restrict__ x_q, const uint16_t* __restrict__ x_k, const uint16_t* __restrict__ x_v,
    uint16_t* __restrict__ out_q, uint16_t* __restrict__ out_r,
    uint16_t* __restrict__ out_gate, uint16_t* __restrict__ out_sink,
    uint16_t* __restrict__ out_k, uint16_t* __restrict__ out_v,
    uint16_t* __restrict__ out_kt, uint16_t* __restrict__ out_vt,
    InProjParams p) {
    constexpr uint32_t BM = M_TILES * 16u;
    const uint32_t m0     = blockIdx.y * BM;
    if (m0 >= p.num_rows) return;
    uint32_t wrow_base, seg_row_base, seg_nrows;
    const uint16_t* X_sel;
    uint16_t* Y_sel;
    bool x_a16;
    if (!map_unified_inproj_blk128(blockIdx.x, x_q, x_k, x_v, out_q, out_r, out_gate, out_sink,
                                   out_k, out_v, out_kt, out_vt, p.flags,
                                   wrow_base, seg_row_base, seg_nrows, X_sel, Y_sel, x_a16)) return;
    const uint32_t m_valid = (p.num_rows - m0 < BM) ? (p.num_rows - m0) : BM;

    alignas(16) __shared__ uint4 s_x[2][BM][8];
    alignas(16) __shared__ uint4 s_w[8][16][8];
    d_v8f32 acc[M_TILES];
    dense_wmma_core_bf16_p12_k64<IS_P12, M_TILES, 8u>(
        w_bytes, p12_aux, p.total_out_rows, wrow_base, seg_row_base, seg_nrows,
        X_sel + static_cast<uint64_t>(m0) * p.in_cols, nullptr, p.in_cols, m_valid,
        x_a16, (p.flags & 16u) != 0u, false, false, s_x, s_w, acc);

    const uint32_t wave  = threadIdx.x >> 5;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t h_hlf = lane >> 4;
    const uint32_t l_idx = lane & 15u;
    const uint32_t col0  = seg_row_base + wave * 16u + h_hlf * 8u;
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        const uint32_t mr = ms * 16u + l_idx;
        if (mr < m_valid) {
            float vals[8];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) vals[j] = acc[ms][j];
            dense_wmma_store_row8<uint16_t>(
                Y_sel + static_cast<uint64_t>(m0 + mr) * seg_nrows, col0, seg_nrows, vals);
        }
    }
}

template <uint32_t M_TILES>
__global__ __launch_bounds__(256) void inproj_unified_wmma_fp8_kernel(
    const uint8_t* __restrict__ w_fp8, const float* __restrict__ scales,
    const uint16_t* __restrict__ x_q, const uint16_t* __restrict__ x_k, const uint16_t* __restrict__ x_v,
    uint16_t* __restrict__ out_q, uint16_t* __restrict__ out_r,
    uint16_t* __restrict__ out_gate, uint16_t* __restrict__ out_sink,
    uint16_t* __restrict__ out_k, uint16_t* __restrict__ out_v,
    uint16_t* __restrict__ out_kt, uint16_t* __restrict__ out_vt,
    InProjParams p) {
    constexpr uint32_t BM = M_TILES * 16u;
    const uint32_t m0     = blockIdx.y * BM;
    if (m0 >= p.num_rows) return;
    uint32_t wrow_base, seg_row_base, seg_nrows;
    const uint16_t* X_sel;
    uint16_t* Y_sel;
    bool x_a16;
    if (!map_unified_inproj_blk128(blockIdx.x, x_q, x_k, x_v, out_q, out_r, out_gate, out_sink,
                                   out_k, out_v, out_kt, out_vt, p.flags,
                                   wrow_base, seg_row_base, seg_nrows, X_sel, Y_sel, x_a16)) return;
    const uint32_t m_valid = (p.num_rows - m0 < BM) ? (p.num_rows - m0) : BM;

    alignas(16) __shared__ uint4 s_x[2][BM][8];
    alignas(16) __shared__ uint4 s_w[8][16][4];
    const bool w_a16 = ((reinterpret_cast<uintptr_t>(w_fp8) & 15ULL) == 0ULL) && ((p.in_cols & 15u) == 0u);
    d_v8f32 acc[M_TILES];
    dense_wmma_core_fp8_k64<M_TILES, 8u>(
        w_fp8, wrow_base, seg_row_base, seg_nrows,
        X_sel + static_cast<uint64_t>(m0) * p.in_cols, nullptr, p.in_cols, m_valid,
        x_a16, w_a16, false, false, s_x, s_w, acc);

    const uint32_t wave  = threadIdx.x >> 5;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t h_hlf = lane >> 4;
    const uint32_t l_idx = lane & 15u;
    const uint32_t col0  = seg_row_base + wave * 16u + h_hlf * 8u;
    const bool per_row   = (p.flags & 128u) != 0u;
    const float sc_uni   = per_row ? 1.0f : scales[0];
    float sc_v[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        sc_v[j] = (per_row && col0 + j < seg_nrows) ? scales[wrow_base + col0 + j] : sc_uni;
    }
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        const uint32_t mr = ms * 16u + l_idx;
        if (mr < m_valid) {
            float vals[8];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) vals[j] = acc[ms][j] * sc_v[j];
            dense_wmma_store_row8<uint16_t>(
                Y_sel + static_cast<uint64_t>(m0 + mr) * seg_nrows, col0, seg_nrows, vals);
        }
    }
}

template <uint32_t M_TILES>
__global__ __launch_bounds__(256) void inproj_unified_wmma_nvfp4_kernel(
    const uint8_t* __restrict__ w_nv, const uint8_t* __restrict__ s_e4m3, const float* __restrict__ amax_b,
    const uint16_t* __restrict__ x_q, const uint16_t* __restrict__ x_k, const uint16_t* __restrict__ x_v,
    uint16_t* __restrict__ out_q, uint16_t* __restrict__ out_r,
    uint16_t* __restrict__ out_gate, uint16_t* __restrict__ out_sink,
    uint16_t* __restrict__ out_k, uint16_t* __restrict__ out_v,
    uint16_t* __restrict__ out_kt, uint16_t* __restrict__ out_vt,
    InProjParams p) {
    constexpr uint32_t BM = M_TILES * 16u;
    const uint32_t m0     = blockIdx.y * BM;
    if (m0 >= p.num_rows) return;
    uint32_t wrow_base, seg_row_base, seg_nrows;
    const uint16_t* X_sel;
    uint16_t* Y_sel;
    bool x_a16;
    if (!map_unified_inproj_blk128(blockIdx.x, x_q, x_k, x_v, out_q, out_r, out_gate, out_sink,
                                   out_k, out_v, out_kt, out_vt, p.flags,
                                   wrow_base, seg_row_base, seg_nrows, X_sel, Y_sel, x_a16)) return;
    const uint32_t m_valid = (p.num_rows - m0 < BM) ? (p.num_rows - m0) : BM;

    alignas(16) __shared__ uint4 s_x[2][BM][8];
    alignas(16) __shared__ uint4 s_w[8][16][4];
    alignas(8)  __shared__ uint2 s_s[8][16];
    const bool w_a16 = ((p.flags & 16u) != 0u) && ((p.in_cols & 31u) == 0u);
    const bool s_a8  = ((reinterpret_cast<uintptr_t>(s_e4m3) & 7ULL) == 0ULL) && (((p.in_cols >> 4) & 7u) == 0u);
    d_v8f32 acc[M_TILES];
    dense_wmma_core_nvfp4_k128<M_TILES, 8u>(
        w_nv, s_e4m3, wrow_base, seg_row_base, seg_nrows,
        X_sel + static_cast<uint64_t>(m0) * p.in_cols, nullptr, p.in_cols, m_valid,
        x_a16, w_a16, s_a8, false, false, s_x, s_w, s_s, acc);

    const uint32_t wave  = threadIdx.x >> 5;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t h_hlf = lane >> 4;
    const uint32_t l_idx = lane & 15u;
    const uint32_t col0  = seg_row_base + wave * 16u + h_hlf * 8u;
    const uint32_t amax_mode = (p.flags >> 5) & 3u;
    const float gs_uni = (amax_mode == 2u) ? 1.0f : nv_global_scale(amax_b[0], p.outer_denom);
    float gs_v[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        gs_v[j] = (amax_mode == 2u && col0 + j < seg_nrows)
                ? nv_global_scale(amax_b[wrow_base + col0 + j], p.outer_denom)
                : gs_uni;
    }
    #pragma unroll
    for (uint32_t ms = 0u; ms < M_TILES; ++ms) {
        const uint32_t mr = ms * 16u + l_idx;
        if (mr < m_valid) {
            float vals[8];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) vals[j] = acc[ms][j] * gs_v[j];
            dense_wmma_store_row8<uint16_t>(
                Y_sel + static_cast<uint64_t>(m0 + mr) * seg_nrows, col0, seg_nrows, vals);
        }
    }
}

template <bool IS_P12, typename OutT, bool FUSE_GATE>
void launch_dense_bf16_p12_impl(hipStream_t hs, dim3 grid, dim3 block, uint32_t mb,
                                const uint8_t* wb, const uint32_t* ab,
                                const uint16_t* xp, const uint16_t* gp, OutT* yp,
                                const DenseGemvParams& p) {
    if (mb == 1u)      hipLaunchKernelGGL((dense_gemv_bf16_p12_kernel<1, IS_P12, OutT, FUSE_GATE>), grid, block, 0, hs, wb, ab, xp, gp, yp, p);
    else if (mb == 4u) hipLaunchKernelGGL((dense_gemv_bf16_p12_kernel<4, IS_P12, OutT, FUSE_GATE>), grid, block, 0, hs, wb, ab, xp, gp, yp, p);
    else if (mb == 8u) hipLaunchKernelGGL((dense_gemv_bf16_p12_kernel<8, IS_P12, OutT, FUSE_GATE>), grid, block, 0, hs, wb, ab, xp, gp, yp, p);
    else if constexpr (!IS_P12) {
        hipLaunchKernelGGL((dense_gemv_bf16_p12_kernel<16, false, OutT, FUSE_GATE>), grid, block, 0, hs, wb, ab, xp, gp, yp, p);
    }
}

} // namespace

// ============================================================================
// 7. Host-Callable Launcher Wrappers (Zero HIP Leakage Outside `.hip`)
// ============================================================================
void launch_dense_gemv_bf16(void* stream, const void* w_bf16, const void* x, const void* gate,
                            void* y, bool f32_out, const DenseGemvParams& p) {
    auto hs = static_cast<hipStream_t>(stream);
    const uint32_t mb = (p.num_rows == 1u) ? 1u : ((p.num_rows <= 4u) ? 4u : ((p.num_rows <= 8u) ? 8u : 16u));
    const uint32_t gy = ceil_div_u32(p.num_rows, mb);
    const uint32_t gx = avoid_2048_wave_stall(ceil_div_u32(p.out_rows, 8u), gy, 128u);
    dim3 grid(gx, gy, 1u), block(128u, 1u, 1u);
    auto* wb = static_cast<const uint8_t*>(w_bf16);
    auto* xp = static_cast<const uint16_t*>(x);
    auto* gp = static_cast<const uint16_t*>(gate);
    const bool fuse_gate = (p.flags & 1u) != 0u;
    if (f32_out) {
        auto* yp = static_cast<float*>(y);
        if (fuse_gate) launch_dense_bf16_p12_impl<false, float, true>(hs, grid, block, mb, wb, nullptr, xp, gp, yp, p);
        else           launch_dense_bf16_p12_impl<false, float, false>(hs, grid, block, mb, wb, nullptr, xp, gp, yp, p);
    } else {
        auto* yp = static_cast<uint16_t*>(y);
        if (fuse_gate) launch_dense_bf16_p12_impl<false, uint16_t, true>(hs, grid, block, mb, wb, nullptr, xp, gp, yp, p);
        else           launch_dense_bf16_p12_impl<false, uint16_t, false>(hs, grid, block, mb, wb, nullptr, xp, gp, yp, p);
    }
}

void launch_dense_gemv_p12(void* stream, const void* w_codes, const void* p12_aux,
                           const void* x, const void* gate, void* y, bool f32_out,
                           const DenseGemvParams& p) {
    auto hs = static_cast<hipStream_t>(stream);
    const uint32_t mb = (p.num_rows == 1u) ? 1u : ((p.num_rows <= 4u) ? 4u : 8u);
    const uint32_t gy = ceil_div_u32(p.num_rows, mb);
    const uint32_t gx = avoid_2048_wave_stall(ceil_div_u32(p.out_rows, 8u), gy, 128u);
    dim3 grid(gx, gy, 1u), block(128u, 1u, 1u);
    auto* wb = static_cast<const uint8_t*>(w_codes);
    auto* ab = static_cast<const uint32_t*>(p12_aux);
    auto* xp = static_cast<const uint16_t*>(x);
    auto* gp = static_cast<const uint16_t*>(gate);
    const bool fuse_gate = (p.flags & 1u) != 0u;
    if (f32_out) {
        auto* yp = static_cast<float*>(y);
        if (fuse_gate) launch_dense_bf16_p12_impl<true, float, true>(hs, grid, block, mb, wb, ab, xp, gp, yp, p);
        else           launch_dense_bf16_p12_impl<true, float, false>(hs, grid, block, mb, wb, ab, xp, gp, yp, p);
    } else {
        auto* yp = static_cast<uint16_t*>(y);
        if (fuse_gate) launch_dense_bf16_p12_impl<true, uint16_t, true>(hs, grid, block, mb, wb, ab, xp, gp, yp, p);
        else           launch_dense_bf16_p12_impl<true, uint16_t, false>(hs, grid, block, mb, wb, ab, xp, gp, yp, p);
    }
}

void launch_dense_gemv_fp8(void* stream, const void* w_fp8, const void* scales,
                           const void* x, const void* gate, void* y, bool f32_out,
                           const DenseGemvParams& p) {
    auto hs = static_cast<hipStream_t>(stream);
    const uint32_t mb = (p.num_rows == 1u) ? 1u : ((p.num_rows <= 4u) ? 4u : 8u);
    const uint32_t gy = ceil_div_u32(p.num_rows, mb);
    const uint32_t gx = avoid_2048_wave_stall(ceil_div_u32(p.out_rows, 8u), gy, 128u);
    dim3 grid(gx, gy, 1u), block(128u, 1u, 1u);
    auto* wb = static_cast<const uint8_t*>(w_fp8);
    auto* sb = static_cast<const float*>(scales);
    auto* xp = static_cast<const uint16_t*>(x);
    auto* gp = static_cast<const uint16_t*>(gate);
    if (f32_out) {
        auto* yp = static_cast<float*>(y);
        if (mb == 1u)      hipLaunchKernelGGL((dense_gemv_fp8_kernel<1, float>), grid, block, 0, hs, wb, sb, xp, gp, yp, p);
        else if (mb == 4u) hipLaunchKernelGGL((dense_gemv_fp8_kernel<4, float>), grid, block, 0, hs, wb, sb, xp, gp, yp, p);
        else               hipLaunchKernelGGL((dense_gemv_fp8_kernel<8, float>), grid, block, 0, hs, wb, sb, xp, gp, yp, p);
    } else {
        auto* yp = static_cast<uint16_t*>(y);
        if (mb == 1u)      hipLaunchKernelGGL((dense_gemv_fp8_kernel<1, uint16_t>), grid, block, 0, hs, wb, sb, xp, gp, yp, p);
        else if (mb == 4u) hipLaunchKernelGGL((dense_gemv_fp8_kernel<4, uint16_t>), grid, block, 0, hs, wb, sb, xp, gp, yp, p);
        else               hipLaunchKernelGGL((dense_gemv_fp8_kernel<8, uint16_t>), grid, block, 0, hs, wb, sb, xp, gp, yp, p);
    }
}

void launch_dense_gemv_nvfp4(void* stream, const void* w_nv, const void* s_e4m3, const void* amax,
                             const void* x, const void* gate, void* y, bool f32_out,
                             const DenseGemvParams& p) {
    auto hs = static_cast<hipStream_t>(stream);
    const uint32_t mb = (p.num_rows == 1u) ? 1u : ((p.num_rows <= 4u) ? 4u : 8u);
    const uint32_t gy = ceil_div_u32(p.num_rows, mb);
    const uint32_t gx = avoid_2048_wave_stall(ceil_div_u32(p.out_rows, 16u), gy, 128u);
    dim3 grid(gx, gy, 1u), block(128u, 1u, 1u);
    auto* wb = static_cast<const uint8_t*>(w_nv);
    auto* sb = static_cast<const uint8_t*>(s_e4m3);
    auto* ab = static_cast<const float*>(amax);
    auto* xp = static_cast<const uint16_t*>(x);
    auto* gp = static_cast<const uint16_t*>(gate);
    if (f32_out) {
        auto* yp = static_cast<float*>(y);
        if (mb == 1u)      hipLaunchKernelGGL((dense_gemv_nvfp4_kernel<1, float>), grid, block, 0, hs, wb, sb, ab, xp, gp, yp, p);
        else if (mb == 4u) hipLaunchKernelGGL((dense_gemv_nvfp4_kernel<4, float>), grid, block, 0, hs, wb, sb, ab, xp, gp, yp, p);
        else               hipLaunchKernelGGL((dense_gemv_nvfp4_kernel<8, float>), grid, block, 0, hs, wb, sb, ab, xp, gp, yp, p);
    } else {
        auto* yp = static_cast<uint16_t*>(y);
        if (mb == 1u)      hipLaunchKernelGGL((dense_gemv_nvfp4_kernel<1, uint16_t>), grid, block, 0, hs, wb, sb, ab, xp, gp, yp, p);
        else if (mb == 4u) hipLaunchKernelGGL((dense_gemv_nvfp4_kernel<4, uint16_t>), grid, block, 0, hs, wb, sb, ab, xp, gp, yp, p);
        else               hipLaunchKernelGGL((dense_gemv_nvfp4_kernel<8, uint16_t>), grid, block, 0, hs, wb, sb, ab, xp, gp, yp, p);
    }
}

void launch_inproj_unified_simt(void* stream, QuantKind qk,
                                const void* w_data, const void* w_scales, const void* w_amax,
                                const void* x_q, const void* x_k, const void* x_v,
                                void* out_q, void* out_r, void* out_gate, void* out_sink,
                                void* out_k, void* out_v, void* out_kt, void* out_vt,
                                const InProjParams& p) {
    auto hs = static_cast<hipStream_t>(stream);
    const uint32_t mb = (p.num_rows == 1u) ? 1u : ((p.num_rows <= 4u) ? 4u : 8u);
    const uint32_t gy = ceil_div_u32(p.num_rows, mb);
    const bool is_nv  = (qk == QuantKind::NVFP4_G16 || qk == QuantKind::NVFP4_AWQ_GPTQ);
    const uint32_t gx = avoid_2048_wave_stall(ceil_div_u32(p.total_out_rows, is_nv ? 16u : 8u), gy, 128u);
    dim3 grid(gx, gy, 1u), block(128u, 1u, 1u);

    auto* xq = static_cast<const uint16_t*>(x_q);
    auto* xk = static_cast<const uint16_t*>(x_k);
    auto* xv = static_cast<const uint16_t*>(x_v);
    auto* oq = static_cast<uint16_t*>(out_q);
    auto* orp = static_cast<uint16_t*>(out_r);
    auto* og = static_cast<uint16_t*>(out_gate);
    auto* os = static_cast<uint16_t*>(out_sink);
    auto* ok = static_cast<uint16_t*>(out_k);
    auto* ov = static_cast<uint16_t*>(out_v);
    auto* okt = static_cast<uint16_t*>(out_kt);
    auto* ovt = static_cast<uint16_t*>(out_vt);

    if (is_nv) {
        auto* wb = static_cast<const uint8_t*>(w_data);
        auto* sb = static_cast<const uint8_t*>(w_scales);
        auto* ab = static_cast<const float*>(w_amax);
        if (mb == 1u)      hipLaunchKernelGGL((inproj_unified_nvfp4_kernel<1>), grid, block, 0, hs, wb, sb, ab, xq, xk, xv, oq, orp, og, os, ok, ov, okt, ovt, p);
        else if (mb == 4u) hipLaunchKernelGGL((inproj_unified_nvfp4_kernel<4>), grid, block, 0, hs, wb, sb, ab, xq, xk, xv, oq, orp, og, os, ok, ov, okt, ovt, p);
        else               hipLaunchKernelGGL((inproj_unified_nvfp4_kernel<8>), grid, block, 0, hs, wb, sb, ab, xq, xk, xv, oq, orp, og, os, ok, ov, okt, ovt, p);
    } else if (qk == QuantKind::FP8_PerRow) {
        auto* wb = static_cast<const uint8_t*>(w_data);
        auto* sb = static_cast<const float*>(w_scales);
        if (mb == 1u)      hipLaunchKernelGGL((inproj_unified_fp8_kernel<1>), grid, block, 0, hs, wb, sb, xq, xk, xv, oq, orp, og, os, ok, ov, okt, ovt, p);
        else if (mb == 4u) hipLaunchKernelGGL((inproj_unified_fp8_kernel<4>), grid, block, 0, hs, wb, sb, xq, xk, xv, oq, orp, og, os, ok, ov, okt, ovt, p);
        else               hipLaunchKernelGGL((inproj_unified_fp8_kernel<8>), grid, block, 0, hs, wb, sb, xq, xk, xv, oq, orp, og, os, ok, ov, okt, ovt, p);
    } else if (qk == QuantKind::P12_Lossless) {
        auto* wb = static_cast<const uint8_t*>(w_data);
        auto* ab = static_cast<const uint32_t*>(w_scales);
        if (mb == 1u)      hipLaunchKernelGGL((inproj_unified_bf16_p12_kernel<1, true>), grid, block, 0, hs, wb, ab, xq, xk, xv, oq, orp, og, os, ok, ov, okt, ovt, p);
        else if (mb == 4u) hipLaunchKernelGGL((inproj_unified_bf16_p12_kernel<4, true>), grid, block, 0, hs, wb, ab, xq, xk, xv, oq, orp, og, os, ok, ov, okt, ovt, p);
        else               hipLaunchKernelGGL((inproj_unified_bf16_p12_kernel<8, true>), grid, block, 0, hs, wb, ab, xq, xk, xv, oq, orp, og, os, ok, ov, okt, ovt, p);
    } else {
        auto* wb = static_cast<const uint8_t*>(w_data);
        if (mb == 1u)      hipLaunchKernelGGL((inproj_unified_bf16_p12_kernel<1, false>), grid, block, 0, hs, wb, nullptr, xq, xk, xv, oq, orp, og, os, ok, ov, okt, ovt, p);
        else if (mb == 4u) hipLaunchKernelGGL((inproj_unified_bf16_p12_kernel<4, false>), grid, block, 0, hs, wb, nullptr, xq, xk, xv, oq, orp, og, os, ok, ov, okt, ovt, p);
        else               hipLaunchKernelGGL((inproj_unified_bf16_p12_kernel<8, false>), grid, block, 0, hs, wb, nullptr, xq, xk, xv, oq, orp, og, os, ok, ov, okt, ovt, p);
    }
}

void launch_inproj_main_simt(void* stream, QuantKind qk,
                             const void* w_data, const void* w_scales, const void* w_amax,
                             const void* x_q, const void* x_k, const void* x_v,
                             void* out_q, void* out_gate, void* out_k, void* out_v,
                             const InProjParams& p) {
    auto hs = static_cast<hipStream_t>(stream);
    const uint32_t mb = (p.num_rows == 1u) ? 1u : ((p.num_rows <= 4u) ? 4u : 8u);
    const uint32_t gy = ceil_div_u32(p.num_rows, mb);
    const bool is_nv  = (qk == QuantKind::NVFP4_G16 || qk == QuantKind::NVFP4_AWQ_GPTQ);
    const uint32_t gx = avoid_2048_wave_stall(ceil_div_u32(kInProjMainRows, is_nv ? 16u : 8u), gy, 128u);
    dim3 grid(gx, gy, 1u), block(128u, 1u, 1u);

    auto* xq = static_cast<const uint16_t*>(x_q);
    auto* xk = static_cast<const uint16_t*>(x_k);
    auto* xv = static_cast<const uint16_t*>(x_v);
    auto* oq = static_cast<uint16_t*>(out_q);
    auto* og = static_cast<uint16_t*>(out_gate);
    auto* ok = static_cast<uint16_t*>(out_k);
    auto* ov = static_cast<uint16_t*>(out_v);

    if (is_nv) {
        auto* wb = static_cast<const uint8_t*>(w_data);
        auto* sb = static_cast<const uint8_t*>(w_scales);
        auto* ab = static_cast<const float*>(w_amax);
        if (mb == 1u)      hipLaunchKernelGGL((inproj_main_nvfp4_kernel<1>), grid, block, 0, hs, wb, sb, ab, xq, xk, xv, oq, og, ok, ov, p);
        else if (mb == 4u) hipLaunchKernelGGL((inproj_main_nvfp4_kernel<4>), grid, block, 0, hs, wb, sb, ab, xq, xk, xv, oq, og, ok, ov, p);
        else               hipLaunchKernelGGL((inproj_main_nvfp4_kernel<8>), grid, block, 0, hs, wb, sb, ab, xq, xk, xv, oq, og, ok, ov, p);
    } else if (qk == QuantKind::FP8_PerRow) {
        auto* wb = static_cast<const uint8_t*>(w_data);
        auto* sb = static_cast<const float*>(w_scales);
        if (mb == 1u)      hipLaunchKernelGGL((inproj_main_fp8_kernel<1>), grid, block, 0, hs, wb, sb, xq, xk, xv, oq, og, ok, ov, p);
        else if (mb == 4u) hipLaunchKernelGGL((inproj_main_fp8_kernel<4>), grid, block, 0, hs, wb, sb, xq, xk, xv, oq, og, ok, ov, p);
        else               hipLaunchKernelGGL((inproj_main_fp8_kernel<8>), grid, block, 0, hs, wb, sb, xq, xk, xv, oq, og, ok, ov, p);
    } else if (qk == QuantKind::P12_Lossless) {
        auto* wb = static_cast<const uint8_t*>(w_data);
        auto* ab = static_cast<const uint32_t*>(w_scales);
        if (mb == 1u)      hipLaunchKernelGGL((inproj_main_bf16_p12_kernel<1, true>), grid, block, 0, hs, wb, ab, xq, xk, xv, oq, og, ok, ov, p);
        else if (mb == 4u) hipLaunchKernelGGL((inproj_main_bf16_p12_kernel<4, true>), grid, block, 0, hs, wb, ab, xq, xk, xv, oq, og, ok, ov, p);
        else               hipLaunchKernelGGL((inproj_main_bf16_p12_kernel<8, true>), grid, block, 0, hs, wb, ab, xq, xk, xv, oq, og, ok, ov, p);
    } else {
        auto* wb = static_cast<const uint8_t*>(w_data);
        if (mb == 1u)      hipLaunchKernelGGL((inproj_main_bf16_p12_kernel<1, false>), grid, block, 0, hs, wb, nullptr, xq, xk, xv, oq, og, ok, ov, p);
        else if (mb == 4u) hipLaunchKernelGGL((inproj_main_bf16_p12_kernel<4, false>), grid, block, 0, hs, wb, nullptr, xq, xk, xv, oq, og, ok, ov, p);
        else               hipLaunchKernelGGL((inproj_main_bf16_p12_kernel<8, false>), grid, block, 0, hs, wb, nullptr, xq, xk, xv, oq, og, ok, ov, p);
    }
}

void launch_kv_taps_simt(void* stream, QuantKind qk,
                         const void* w_data, const void* w_scales, const void* w_amax,
                         const void* x_k, const void* x_v, void* out_kt, void* out_vt,
                         const InProjParams& p) {
    auto hs = static_cast<hipStream_t>(stream);
    const uint32_t mb = (p.num_rows == 1u) ? 1u : ((p.num_rows <= 4u) ? 4u : 8u);
    const uint32_t gy = ceil_div_u32(p.num_rows, mb);
    const bool is_nv  = (qk == QuantKind::NVFP4_G16 || qk == QuantKind::NVFP4_AWQ_GPTQ);
    const uint32_t gx = ceil_div_u32(64u, is_nv ? 16u : 8u);
    dim3 grid(gx, gy, 1u), block(128u, 1u, 1u);

    auto* xk  = static_cast<const uint16_t*>(x_k);
    auto* xv  = static_cast<const uint16_t*>(x_v);
    auto* okt = static_cast<uint16_t*>(out_kt);
    auto* ovt = static_cast<uint16_t*>(out_vt);

    if (is_nv) {
        auto* wb = static_cast<const uint8_t*>(w_data);
        auto* sb = static_cast<const uint8_t*>(w_scales);
        auto* ab = static_cast<const float*>(w_amax);
        if (mb == 1u)      hipLaunchKernelGGL((kv_taps_nvfp4_kernel<1>), grid, block, 0, hs, wb, sb, ab, xk, xv, okt, ovt, p);
        else if (mb == 4u) hipLaunchKernelGGL((kv_taps_nvfp4_kernel<4>), grid, block, 0, hs, wb, sb, ab, xk, xv, okt, ovt, p);
        else               hipLaunchKernelGGL((kv_taps_nvfp4_kernel<8>), grid, block, 0, hs, wb, sb, ab, xk, xv, okt, ovt, p);
    } else if (qk == QuantKind::FP8_PerRow) {
        auto* wb = static_cast<const uint8_t*>(w_data);
        auto* sb = static_cast<const float*>(w_scales);
        if (mb == 1u)      hipLaunchKernelGGL((kv_taps_fp8_kernel<1>), grid, block, 0, hs, wb, sb, xk, xv, okt, ovt, p);
        else if (mb == 4u) hipLaunchKernelGGL((kv_taps_fp8_kernel<4>), grid, block, 0, hs, wb, sb, xk, xv, okt, ovt, p);
        else               hipLaunchKernelGGL((kv_taps_fp8_kernel<8>), grid, block, 0, hs, wb, sb, xk, xv, okt, ovt, p);
    } else if (qk == QuantKind::P12_Lossless) {
        auto* wb = static_cast<const uint8_t*>(w_data);
        auto* ab = static_cast<const uint32_t*>(w_scales);
        if (mb == 1u)      hipLaunchKernelGGL((kv_taps_bf16_p12_kernel<1, true>), grid, block, 0, hs, wb, ab, xk, xv, okt, ovt, p);
        else if (mb == 4u) hipLaunchKernelGGL((kv_taps_bf16_p12_kernel<4, true>), grid, block, 0, hs, wb, ab, xk, xv, okt, ovt, p);
        else               hipLaunchKernelGGL((kv_taps_bf16_p12_kernel<8, true>), grid, block, 0, hs, wb, ab, xk, xv, okt, ovt, p);
    } else {
        auto* wb = static_cast<const uint8_t*>(w_data);
        if (mb == 1u)      hipLaunchKernelGGL((kv_taps_bf16_p12_kernel<1, false>), grid, block, 0, hs, wb, nullptr, xk, xv, okt, ovt, p);
        else if (mb == 4u) hipLaunchKernelGGL((kv_taps_bf16_p12_kernel<4, false>), grid, block, 0, hs, wb, nullptr, xk, xv, okt, ovt, p);
        else               hipLaunchKernelGGL((kv_taps_bf16_p12_kernel<8, false>), grid, block, 0, hs, wb, nullptr, xk, xv, okt, ovt, p);
    }
}

void launch_inproj_aux_simt(void* stream, QuantKind qk,
                            const void* wr_data, const void* wr_scales, const void* wr_amax, uint32_t wr_flags, float wr_denom,
                            const void* ws_data, const void* ws_scales, const void* ws_amax, uint32_t ws_flags, float ws_denom,
                            const void* wt_data, const void* wt_scales, const void* wt_amax, uint32_t wt_flags, float wt_denom, bool has_taps,
                            const void* x_q, const void* x_k, const void* x_v,
                            void* out_r, void* out_sink, void* out_kt, void* out_vt,
                            uint32_t num_rows, uint32_t in_cols, uint32_t x_flags) {
    if (num_rows == 0u || in_cols == 0u) return;
    auto hs = static_cast<hipStream_t>(stream);
    const uint32_t mb    = (num_rows == 1u) ? 1u : ((num_rows <= 4u) ? 4u : 8u);
    const uint32_t gy    = ceil_div_u32(num_rows, mb);
    const bool     is_nv = (qk == QuantKind::NVFP4_G16 || qk == QuantKind::NVFP4_AWQ_GPTQ);
    const uint32_t nblks = is_nv ? (has_taps ? 30u : 26u) : (has_taps ? 59u : 51u);
    const uint32_t gx    = avoid_2048_wave_stall(nblks, gy, 128u);
    dim3 grid(gx, gy, 1u), block(128u, 1u, 1u);

    auto* xq  = static_cast<const uint16_t*>(x_q);
    auto* xk  = static_cast<const uint16_t*>(x_k);
    auto* xv  = static_cast<const uint16_t*>(x_v);
    auto* orp = static_cast<uint16_t*>(out_r);
    auto* osp = static_cast<uint16_t*>(out_sink);
    auto* okt = static_cast<uint16_t*>(out_kt);
    auto* ovt = static_cast<uint16_t*>(out_vt);

    if (is_nv) {
        auto* wrb = static_cast<const uint8_t*>(wr_data);  auto* wrs = static_cast<const uint8_t*>(wr_scales); auto* wra = static_cast<const float*>(wr_amax);
        auto* wsb = static_cast<const uint8_t*>(ws_data);  auto* wss = static_cast<const uint8_t*>(ws_scales); auto* wsa = static_cast<const float*>(ws_amax);
        auto* wtb = static_cast<const uint8_t*>(wt_data);  auto* wts = static_cast<const uint8_t*>(wt_scales); auto* wta = static_cast<const float*>(wt_amax);
        if (mb == 1u)      hipLaunchKernelGGL((inproj_aux_nvfp4_kernel<1>), grid, block, 0, hs, wrb, wrs, wra, wr_flags, wr_denom, wsb, wss, wsa, ws_flags, ws_denom, wtb, wts, wta, wt_flags, wt_denom, has_taps, xq, xk, xv, orp, osp, okt, ovt, num_rows, in_cols, x_flags);
        else if (mb == 4u) hipLaunchKernelGGL((inproj_aux_nvfp4_kernel<4>), grid, block, 0, hs, wrb, wrs, wra, wr_flags, wr_denom, wsb, wss, wsa, ws_flags, ws_denom, wtb, wts, wta, wt_flags, wt_denom, has_taps, xq, xk, xv, orp, osp, okt, ovt, num_rows, in_cols, x_flags);
        else               hipLaunchKernelGGL((inproj_aux_nvfp4_kernel<8>), grid, block, 0, hs, wrb, wrs, wra, wr_flags, wr_denom, wsb, wss, wsa, ws_flags, ws_denom, wtb, wts, wta, wt_flags, wt_denom, has_taps, xq, xk, xv, orp, osp, okt, ovt, num_rows, in_cols, x_flags);
    } else if (qk == QuantKind::FP8_PerRow) {
        auto* wrb = static_cast<const uint8_t*>(wr_data); auto* wrs = static_cast<const float*>(wr_scales);
        auto* wsb = static_cast<const uint8_t*>(ws_data); auto* wss = static_cast<const float*>(ws_scales);
        auto* wtb = static_cast<const uint8_t*>(wt_data); auto* wts = static_cast<const float*>(wt_scales);
        if (mb == 1u)      hipLaunchKernelGGL((inproj_aux_fp8_kernel<1>), grid, block, 0, hs, wrb, wrs, wr_flags, wsb, wss, ws_flags, wtb, wts, wt_flags, has_taps, xq, xk, xv, orp, osp, okt, ovt, num_rows, in_cols, x_flags);
        else if (mb == 4u) hipLaunchKernelGGL((inproj_aux_fp8_kernel<4>), grid, block, 0, hs, wrb, wrs, wr_flags, wsb, wss, ws_flags, wtb, wts, wt_flags, has_taps, xq, xk, xv, orp, osp, okt, ovt, num_rows, in_cols, x_flags);
        else               hipLaunchKernelGGL((inproj_aux_fp8_kernel<8>), grid, block, 0, hs, wrb, wrs, wr_flags, wsb, wss, ws_flags, wtb, wts, wt_flags, has_taps, xq, xk, xv, orp, osp, okt, ovt, num_rows, in_cols, x_flags);
    } else if (qk == QuantKind::P12_Lossless) {
        auto* wrb = static_cast<const uint8_t*>(wr_data); auto* wra = static_cast<const uint32_t*>(wr_scales);
        auto* wsb = static_cast<const uint8_t*>(ws_data); auto* wsa = static_cast<const uint32_t*>(ws_scales);
        auto* wtb = static_cast<const uint8_t*>(wt_data); auto* wta = static_cast<const uint32_t*>(wt_scales);
        if (mb == 1u)      hipLaunchKernelGGL((inproj_aux_bf16_p12_kernel<1, true>), grid, block, 0, hs, wrb, wra, wr_flags, wsb, wsa, ws_flags, wtb, wta, wt_flags, has_taps, xq, xk, xv, orp, osp, okt, ovt, num_rows, in_cols, x_flags);
        else if (mb == 4u) hipLaunchKernelGGL((inproj_aux_bf16_p12_kernel<4, true>), grid, block, 0, hs, wrb, wra, wr_flags, wsb, wsa, ws_flags, wtb, wta, wt_flags, has_taps, xq, xk, xv, orp, osp, okt, ovt, num_rows, in_cols, x_flags);
        else               hipLaunchKernelGGL((inproj_aux_bf16_p12_kernel<8, true>), grid, block, 0, hs, wrb, wra, wr_flags, wsb, wsa, ws_flags, wtb, wta, wt_flags, has_taps, xq, xk, xv, orp, osp, okt, ovt, num_rows, in_cols, x_flags);
    } else {
        auto* wrb = static_cast<const uint8_t*>(wr_data);
        auto* wsb = static_cast<const uint8_t*>(ws_data);
        auto* wtb = static_cast<const uint8_t*>(wt_data);
        if (mb == 1u)      hipLaunchKernelGGL((inproj_aux_bf16_p12_kernel<1, false>), grid, block, 0, hs, wrb, nullptr, wr_flags, wsb, nullptr, ws_flags, wtb, nullptr, wt_flags, has_taps, xq, xk, xv, orp, osp, okt, ovt, num_rows, in_cols, x_flags);
        else if (mb == 4u) hipLaunchKernelGGL((inproj_aux_bf16_p12_kernel<4, false>), grid, block, 0, hs, wrb, nullptr, wr_flags, wsb, nullptr, ws_flags, wtb, nullptr, wt_flags, has_taps, xq, xk, xv, orp, osp, okt, ovt, num_rows, in_cols, x_flags);
        else               hipLaunchKernelGGL((inproj_aux_bf16_p12_kernel<8, false>), grid, block, 0, hs, wrb, nullptr, wr_flags, wsb, nullptr, ws_flags, wtb, nullptr, wt_flags, has_taps, xq, xk, xv, orp, osp, okt, ovt, num_rows, in_cols, x_flags);
    }
}

void launch_lm_head_simt(void* stream, QuantKind qk,
                         const void* w_data, const void* w_scales, const void* w_amax,
                         const void* x, void* out_logits, const DenseGemvParams& p) {
    if (qk == QuantKind::NVFP4_G16 || qk == QuantKind::NVFP4_AWQ_GPTQ) {
        launch_dense_gemv_nvfp4(stream, w_data, w_scales, w_amax, x, nullptr, out_logits, true, p);
    } else if (qk == QuantKind::FP8_PerRow) {
        launch_dense_gemv_fp8(stream, w_data, w_scales, x, nullptr, out_logits, true, p);
    } else if (qk == QuantKind::P12_Lossless) {
        launch_dense_gemv_p12(stream, w_data, w_scales, x, nullptr, out_logits, true, p);
    } else {
        launch_dense_gemv_bf16(stream, w_data, x, nullptr, out_logits, true, p);
    }
}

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
                                 uint32_t vocab_size, uint32_t hidden_size, uint32_t cand_cap) {
    auto hs = static_cast<hipStream_t>(stream);
    const bool x_a16  = (reinterpret_cast<uintptr_t>(hidden) & 15ULL) == 0ULL;
    const bool sw_a8  = (reinterpret_cast<uintptr_t>(screen_fp8) & 7ULL) == 0ULL && ((hidden_size & 7u) == 0u);
    const bool ew_a16 = (reinterpret_cast<uintptr_t>(exact_data) & 15ULL) == 0ULL;
    const bool ew_a8  = (reinterpret_cast<uintptr_t>(exact_data) & 7ULL) == 0ULL && ((hidden_size & 7u) == 0u);

    // Stage 1: FP8 screen GEMV -> a_bits [V]
    const uint32_t s1_gx = avoid_2048_wave_stall(ceil_div_u32(vocab_size, 32u), 1u, 256u);
    hipLaunchKernelGGL(screen_fp8_gemv_f32_kernel,
                       dim3(s1_gx, 1u, 1u), dim3(256u, 1u, 1u), 0, hs,
                       static_cast<const uint16_t*>(hidden),
                       static_cast<const uint8_t*>(screen_fp8),
                       static_cast<const float*>(screen_scale),
                       static_cast<uint32_t*>(scratch_logits),
                       vocab_size, hidden_size, x_a16, sw_a8, screen_scale_per_row);

    // Stage 2: Exact Cauchy-Schwarz + Higham Lemma 3.1 screening -> ascending cand[0..C-1], cnt[0]
    if (cand_cap <= 64u) {
        hipLaunchKernelGGL(head_screen_pass1_kernel,
                           dim3(kScGridTgs, 1u, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint32_t*>(scratch_logits),
                           static_cast<const uint16_t*>(hidden),
                           static_cast<const uint32_t*>(screen_err_l2),
                           static_cast<uint32_t*>(scratch_ws),
                           vocab_size, hidden_size);
        hipLaunchKernelGGL(head_screen_pass2_kernel,
                           dim3(kScGridTgs, 1u, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint32_t*>(scratch_logits),
                           static_cast<const uint32_t*>(screen_err_l2),
                           static_cast<uint32_t*>(scratch_ws),
                           vocab_size, cand_cap);
        hipLaunchKernelGGL(head_screen_compact_kernel,
                           dim3(1u, 1u, 1u), dim3(32u, 1u, 1u), 0, hs,
                           static_cast<const uint32_t*>(scratch_ws),
                           static_cast<int32_t*>(scratch_cand),
                           static_cast<int32_t*>(scratch_cnt),
                           cand_cap);
    } else {
        hipLaunchKernelGGL(head_screen_candidates_1blk_kernel,
                           dim3(1u, 1u, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint32_t*>(scratch_logits),
                           static_cast<const uint16_t*>(hidden),
                           static_cast<const uint32_t*>(screen_err_l2),
                           static_cast<int32_t*>(scratch_cand),
                           static_cast<int32_t*>(scratch_cnt),
                           vocab_size, hidden_size, cand_cap);
    }

    // Stage 3a: Graph-safe persistent grid-stride exact rescore (fast path early-exits inactive blocks;
    // full-vocab fallback saturates 64 CUs across 256 blocks = 1024 waves, cleanly away from 2048!).
    const uint32_t rescore_blocks = 256u;
    if (exact_qk == QuantKind::NVFP4_G16 || exact_qk == QuantKind::NVFP4_AWQ_GPTQ) {
        hipLaunchKernelGGL(head_screen_rescore_nvfp4_kernel,
                           dim3(rescore_blocks, 1u, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint8_t*>(exact_data),
                           static_cast<const uint8_t*>(exact_scales),
                           static_cast<const float*>(exact_amax),
                           static_cast<const uint16_t*>(hidden),
                           static_cast<const int32_t*>(scratch_cand),
                           static_cast<const int32_t*>(scratch_cnt),
                           static_cast<float*>(scratch_logits),
                           vocab_size, hidden_size, cand_cap, x_a16, ew_a16, exact_amax_per_row, exact_outer_denom);
    } else if (exact_qk == QuantKind::FP8_PerRow) {
        hipLaunchKernelGGL(head_screen_rescore_fp8_kernel,
                           dim3(rescore_blocks, 1u, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint8_t*>(exact_data),
                           static_cast<const float*>(exact_scales),
                           static_cast<const uint16_t*>(hidden),
                           static_cast<const int32_t*>(scratch_cand),
                           static_cast<const int32_t*>(scratch_cnt),
                           static_cast<float*>(scratch_logits),
                           vocab_size, hidden_size, cand_cap, x_a16, ew_a8, exact_scale_per_row);
    } else if (exact_qk == QuantKind::P12_Lossless) {
        hipLaunchKernelGGL((head_screen_rescore_bf16_p12_kernel<true>),
                           dim3(rescore_blocks, 1u, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint8_t*>(exact_data),
                           static_cast<const uint32_t*>(exact_scales),
                           static_cast<const uint16_t*>(hidden),
                           static_cast<const int32_t*>(scratch_cand),
                           static_cast<const int32_t*>(scratch_cnt),
                           static_cast<float*>(scratch_logits),
                           vocab_size, hidden_size, cand_cap, x_a16, ew_a16);
    } else {
        hipLaunchKernelGGL((head_screen_rescore_bf16_p12_kernel<false>),
                           dim3(rescore_blocks, 1u, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint8_t*>(exact_data),
                           nullptr,
                           static_cast<const uint16_t*>(hidden),
                           static_cast<const int32_t*>(scratch_cand),
                           static_cast<const int32_t*>(scratch_cnt),
                           static_cast<float*>(scratch_logits),
                           vocab_size, hidden_size, cand_cap, x_a16, ew_a16);
    }

    // Stage 3b: Exact lowest-ID argmax (NaN never wins, +0 == -0)
    hipLaunchKernelGGL(screen_argmax_f32_kernel,
                       dim3(1u, 1u, 1u), dim3(256u, 1u, 1u), 0, hs,
                       static_cast<const int32_t*>(scratch_cand),
                       static_cast<const int32_t*>(scratch_cnt),
                       static_cast<const uint32_t*>(scratch_logits),
                       static_cast<int32_t*>(out_token_id),
                       static_cast<uint32_t*>(out_max_logit),
                       vocab_size, cand_cap, out_max_logit != nullptr);
}

void launch_apply_gate_bf16(void* stream, const void* x, const void* gate, void* y,
                            uint32_t num_rows, uint32_t cols) {
    const uint64_t total = static_cast<uint64_t>(num_rows) * cols;
    if (total == 0ULL) return;
    auto hs = static_cast<hipStream_t>(stream);
    const bool vec8_ok = ((total & 7ULL) == 0ULL) &&
                         ((reinterpret_cast<uintptr_t>(x) & 15ULL) == 0ULL) &&
                         ((reinterpret_cast<uintptr_t>(gate) & 15ULL) == 0ULL) &&
                         ((reinterpret_cast<uintptr_t>(y) & 15ULL) == 0ULL);
    if (vec8_ok) {
        const uint64_t total_u4 = total >> 3;
        const uint32_t gx = avoid_2048_wave_stall(static_cast<uint32_t>((total_u4 + 255ULL) / 256ULL), 1u, 256u);
        hipLaunchKernelGGL(apply_gate_bf16_vec8_kernel, dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint4*>(x),
                           static_cast<const uint4*>(gate),
                           static_cast<uint4*>(y),
                           total_u4);
    } else {
        const uint32_t gx = avoid_2048_wave_stall(static_cast<uint32_t>((total + 255ULL) / 256ULL), 1u, 256u);
        hipLaunchKernelGGL(apply_gate_bf16_kernel, dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(x),
                           static_cast<const uint16_t*>(gate),
                           static_cast<uint16_t*>(y),
                           total);
    }
}

void launch_dequant_p12_to_bf16(void* stream, const void* codes, const void* aux,
                                uint32_t total_nrows, uint32_t row_start, uint32_t nrows, uint32_t cols,
                                void* out_bf16) {
    if (nrows == 0u || cols == 0u) return;
    const uint32_t gx = avoid_2048_wave_stall(ceil_div_u32(nrows, 4u), 1u, 128u);
    hipLaunchKernelGGL(dequant_p12_to_bf16_kernel, dim3(gx, 1u, 1u), dim3(128u, 1u, 1u), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const uint8_t*>(codes),
                       static_cast<const uint32_t*>(aux),
                       total_nrows, row_start, nrows, cols,
                       static_cast<uint16_t*>(out_bf16));
}

void launch_dequant_fp8_to_bf16(void* stream, const void* w_fp8, const void* scales,
                                bool scale_per_row, bool apply_scale,
                                uint32_t row_start, uint32_t nrows, uint32_t cols,
                                void* out_bf16) {
    const uint64_t total = static_cast<uint64_t>(nrows) * cols;
    if (total == 0ULL) return;
    auto hs = static_cast<hipStream_t>(stream);
    const bool vec8_ok = ((cols & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(out_bf16) & 15ULL) == 0ULL);
    if (vec8_ok) {
        const uint32_t gy = ceil_div_u32(cols >> 3, 512u);
        const uint32_t gx = avoid_2048_wave_stall(nrows, gy, 256u);
        hipLaunchKernelGGL(dequant_fp8_to_bf16_vec8_kernel, dim3(gx, gy, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint8_t*>(w_fp8),
                           static_cast<const float*>(scales),
                           scale_per_row, apply_scale, row_start, nrows, cols,
                           static_cast<uint16_t*>(out_bf16));
    } else {
        const uint32_t gx = avoid_2048_wave_stall(static_cast<uint32_t>((total + 255ULL) / 256ULL), 1u, 256u);
        hipLaunchKernelGGL(dequant_fp8_to_bf16_kernel, dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint8_t*>(w_fp8),
                           static_cast<const float*>(scales),
                           scale_per_row, apply_scale, row_start, nrows, cols,
                           static_cast<uint16_t*>(out_bf16));
    }
}

void launch_dequant_nvfp4_to_bf16(void* stream, const void* w_nv, const void* s_e4m3, const void* amax,
                                  uint32_t amax_mode, bool apply_global_scale, float outer_denom,
                                  uint32_t row_start, uint32_t nrows, uint32_t cols,
                                  void* out_bf16) {
    const uint32_t nb16 = cols >> 4;
    if (nrows == 0u || nb16 == 0u) return;
    const uint32_t gy = ceil_div_u32(nb16, 512u);
    const uint32_t gx = avoid_2048_wave_stall(nrows, gy, 256u);
    hipLaunchKernelGGL(dequant_nvfp4_to_bf16_kernel, dim3(gx, gy, 1u), dim3(256u, 1u, 1u), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const uint8_t*>(w_nv),
                       static_cast<const uint8_t*>(s_e4m3),
                       static_cast<const float*>(amax),
                       amax_mode, apply_global_scale, outer_denom, row_start, nrows, cols,
                       static_cast<uint16_t*>(out_bf16));
}

void launch_dequant_mxfp8_to_bf16(void* stream, const void* w_fp8, const void* s_ue8m0,
                                  uint32_t row_start, uint32_t nrows, uint32_t cols,
                                  void* out_bf16) {
    const uint64_t total = static_cast<uint64_t>(nrows) * cols;
    if (total == 0ULL) return;
    auto hs = static_cast<hipStream_t>(stream);
    const bool vec8_ok = ((cols & 31u) == 0u) && ((reinterpret_cast<uintptr_t>(out_bf16) & 15ULL) == 0ULL);
    if (vec8_ok) {
        const uint32_t gy = ceil_div_u32(cols >> 3, 512u);
        const uint32_t gx = avoid_2048_wave_stall(nrows, gy, 256u);
        hipLaunchKernelGGL(dequant_mxfp8_to_bf16_vec8_kernel, dim3(gx, gy, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint8_t*>(w_fp8),
                           static_cast<const uint8_t*>(s_ue8m0),
                           row_start, nrows, cols,
                           static_cast<uint16_t*>(out_bf16));
    } else {
        const uint32_t gx = avoid_2048_wave_stall(static_cast<uint32_t>((total + 255ULL) / 256ULL), 1u, 256u);
        hipLaunchKernelGGL(dequant_mxfp8_to_bf16_kernel, dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint8_t*>(w_fp8),
                           static_cast<const uint8_t*>(s_ue8m0),
                           row_start, nrows, cols,
                           static_cast<uint16_t*>(out_bf16));
    }
}

void launch_scale_f32_to_bf16(void* stream, const void* in_f32, const void* scales,
                              uint32_t scale_mode, float outer_denom,
                              uint32_t num_rows, uint32_t slab_cols, uint32_t full_cols,
                              uint32_t col_offset, uint32_t scale_row_offset,
                              void* out_bf16) {
    const uint64_t total = static_cast<uint64_t>(num_rows) * slab_cols;
    if (total == 0ULL) return;
    auto hs = static_cast<hipStream_t>(stream);
    const bool vec8_ok = ((slab_cols & 7u) == 0u) && ((full_cols & 7u) == 0u) && ((col_offset & 7u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(in_f32) & 15ULL) == 0ULL) &&
                         ((reinterpret_cast<uintptr_t>(out_bf16) & 15ULL) == 0ULL);
    if (vec8_ok) {
        const uint32_t gy = ceil_div_u32(slab_cols >> 3, 512u);
        const uint32_t gx = avoid_2048_wave_stall(num_rows, gy, 256u);
        hipLaunchKernelGGL(scale_f32_to_bf16_vec8_kernel, dim3(gx, gy, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const float*>(in_f32),
                           static_cast<const float*>(scales),
                           scale_mode, outer_denom, num_rows, slab_cols, full_cols,
                           col_offset, scale_row_offset,
                           static_cast<uint16_t*>(out_bf16));
    } else {
        const uint32_t gx = avoid_2048_wave_stall(static_cast<uint32_t>((total + 255ULL) / 256ULL), 1u, 256u);
        hipLaunchKernelGGL(scale_f32_to_bf16_kernel, dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const float*>(in_f32),
                           static_cast<const float*>(scales),
                           scale_mode, outer_denom, num_rows, slab_cols, full_cols,
                           col_offset, scale_row_offset,
                           static_cast<uint16_t*>(out_bf16));
    }
}

void launch_copy_scale_slab_f32(void* stream, const void* slab_f32, const void* scales,
                                uint32_t scale_mode, float outer_denom,
                                uint32_t num_rows, uint32_t slab_cols, uint32_t full_cols,
                                uint32_t col_offset, void* out_full_f32) {
    const uint64_t total = static_cast<uint64_t>(num_rows) * slab_cols;
    if (total == 0ULL) return;
    auto hs = static_cast<hipStream_t>(stream);
    const bool vec4_ok = ((slab_cols & 3u) == 0u) && ((full_cols & 3u) == 0u) && ((col_offset & 3u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(slab_f32) & 15ULL) == 0ULL) &&
                         ((reinterpret_cast<uintptr_t>(out_full_f32) & 15ULL) == 0ULL);
    if (vec4_ok) {
        const uint32_t gy = ceil_div_u32(slab_cols >> 2, 512u);
        const uint32_t gx = avoid_2048_wave_stall(num_rows, gy, 256u);
        hipLaunchKernelGGL(copy_scale_slab_f32_vec4_kernel, dim3(gx, gy, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const float*>(slab_f32),
                           static_cast<const float*>(scales),
                           scale_mode, outer_denom, num_rows, slab_cols, full_cols, col_offset,
                           static_cast<float*>(out_full_f32));
    } else {
        const uint32_t gx = avoid_2048_wave_stall(static_cast<uint32_t>((total + 255ULL) / 256ULL), 1u, 256u);
        hipLaunchKernelGGL(copy_scale_slab_f32_kernel, dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const float*>(slab_f32),
                           static_cast<const float*>(scales),
                           scale_mode, outer_denom, num_rows, slab_cols, full_cols, col_offset,
                           static_cast<float*>(out_full_f32));
    }
}

void launch_quant_lut_verify(void* stream, void* out_e2m1_f32_16,
                             void* out_e4m3_f32_256, void* out_ue8m0_f32_256) {
    hipLaunchKernelGGL(quant_lut_verify_kernel, dim3(1u, 1u, 1u), dim3(256u, 1u, 1u), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<float*>(out_e2m1_f32_16),
                       static_cast<float*>(out_e4m3_f32_256),
                       static_cast<float*>(out_ue8m0_f32_256));
}

// Phase 5: 100%-Coalesced 1-Launch HipGraph-Safe `BM=16/32/64` BF16 WMMA Launchers (`R = 8..64 && !exact_rows`)
//   - `N <= 512`: `NWAVES=1` (BN=16 -> 24 WGs on w_r, 2 WGs on w_sink!)
//   - `512 < N <= 4096`: `NWAVES=2` (BN=32 -> 72 WGs across all 64 CUs on wo_proj!)
//   - `N > 4096`: `NWAVES=8` (BN=128 -> 8x X reuse on lm_head!)
//   - Adaptive `BM`: `<=16 -> 16`, `<=32 -> 32`, `>32 -> 64` (reads compressed weights ONCE for R <= 64!)
void launch_dense_wmma_bm16_bf16(void* stream, const void* w_bf16, const void* x, const void* gate,
                                 void* y, bool f32_out, const DenseGemvParams& p) {
    if (p.num_rows == 0u || p.out_rows == 0u) return;
    auto hs = static_cast<hipStream_t>(stream);
    auto run = [&](auto mt_tag, auto nw_tag) {
        constexpr uint32_t MT = decltype(mt_tag)::value;
        constexpr uint32_t NW = decltype(nw_tag)::value;
        const uint32_t gy = ceil_div_u32(p.num_rows, MT * 16u);
        const uint32_t gx = avoid_2048_wave_stall(ceil_div_u32(p.out_rows, NW * 16u), gy, NW * 32u);
        dim3 grid(gx, gy, 1u), block(NW * 32u, 1u, 1u);
        if (f32_out) {
            hipLaunchKernelGGL((dense_wmma_bf16_p12_kernel<false, float, MT, NW>), grid, block, 0, hs,
                               static_cast<const uint8_t*>(w_bf16), nullptr,
                               static_cast<const uint16_t*>(x), static_cast<const uint16_t*>(gate),
                               static_cast<float*>(y), p);
        } else {
            hipLaunchKernelGGL((dense_wmma_bf16_p12_kernel<false, uint16_t, MT, NW>), grid, block, 0, hs,
                               static_cast<const uint8_t*>(w_bf16), nullptr,
                               static_cast<const uint16_t*>(x), static_cast<const uint16_t*>(gate),
                               static_cast<uint16_t*>(y), p);
        }
    };
    auto dispatch_mt = [&](auto nw_tag) {
        constexpr uint32_t NW = decltype(nw_tag)::value;
        if (p.num_rows <= 16u)      run(std::integral_constant<uint32_t, 1u>{}, nw_tag);
        else if (p.num_rows <= 32u || NW == 8u) run(std::integral_constant<uint32_t, 2u>{}, nw_tag);
        else                        run(std::integral_constant<uint32_t, 4u>{}, nw_tag);
    };
    if (p.out_rows <= 512u)       dispatch_mt(std::integral_constant<uint32_t, 1u>{});
    else if (p.out_rows <= 4096u) dispatch_mt(std::integral_constant<uint32_t, 2u>{});
    else                          dispatch_mt(std::integral_constant<uint32_t, 8u>{});
}

void launch_dense_wmma_bm16_p12(void* stream, const void* w_codes, const void* p12_aux,
                                const void* x, const void* gate, void* y, bool f32_out,
                                const DenseGemvParams& p) {
    if (p.num_rows == 0u || p.out_rows == 0u) return;
    auto hs = static_cast<hipStream_t>(stream);
    auto run = [&](auto mt_tag, auto nw_tag) {
        constexpr uint32_t MT = decltype(mt_tag)::value;
        constexpr uint32_t NW = decltype(nw_tag)::value;
        const uint32_t gy = ceil_div_u32(p.num_rows, MT * 16u);
        const uint32_t gx = avoid_2048_wave_stall(ceil_div_u32(p.out_rows, NW * 16u), gy, NW * 32u);
        dim3 grid(gx, gy, 1u), block(NW * 32u, 1u, 1u);
        if (f32_out) {
            hipLaunchKernelGGL((dense_wmma_bf16_p12_kernel<true, float, MT, NW>), grid, block, 0, hs,
                               static_cast<const uint8_t*>(w_codes), static_cast<const uint32_t*>(p12_aux),
                               static_cast<const uint16_t*>(x), static_cast<const uint16_t*>(gate),
                               static_cast<float*>(y), p);
        } else {
            hipLaunchKernelGGL((dense_wmma_bf16_p12_kernel<true, uint16_t, MT, NW>), grid, block, 0, hs,
                               static_cast<const uint8_t*>(w_codes), static_cast<const uint32_t*>(p12_aux),
                               static_cast<const uint16_t*>(x), static_cast<const uint16_t*>(gate),
                               static_cast<uint16_t*>(y), p);
        }
    };
    auto dispatch_mt = [&](auto nw_tag) {
        constexpr uint32_t NW = decltype(nw_tag)::value;
        if (p.num_rows <= 16u)      run(std::integral_constant<uint32_t, 1u>{}, nw_tag);
        else if (p.num_rows <= 32u || NW == 8u) run(std::integral_constant<uint32_t, 2u>{}, nw_tag);
        else                        run(std::integral_constant<uint32_t, 4u>{}, nw_tag);
    };
    if (p.out_rows <= 512u)       dispatch_mt(std::integral_constant<uint32_t, 1u>{});
    else if (p.out_rows <= 4096u) dispatch_mt(std::integral_constant<uint32_t, 2u>{});
    else                          dispatch_mt(std::integral_constant<uint32_t, 8u>{});
}

void launch_dense_wmma_bm16_fp8(void* stream, const void* w_fp8, const void* scales,
                                const void* x, const void* gate, void* y, bool f32_out,
                                const DenseGemvParams& p) {
    if (p.num_rows == 0u || p.out_rows == 0u) return;
    auto hs = static_cast<hipStream_t>(stream);
    auto run = [&](auto mt_tag, auto nw_tag) {
        constexpr uint32_t MT = decltype(mt_tag)::value;
        constexpr uint32_t NW = decltype(nw_tag)::value;
        const uint32_t gy = ceil_div_u32(p.num_rows, MT * 16u);
        const uint32_t gx = avoid_2048_wave_stall(ceil_div_u32(p.out_rows, NW * 16u), gy, NW * 32u);
        dim3 grid(gx, gy, 1u), block(NW * 32u, 1u, 1u);
        if (f32_out) {
            hipLaunchKernelGGL((dense_wmma_fp8_kernel<float, MT, NW>), grid, block, 0, hs,
                               static_cast<const uint8_t*>(w_fp8), static_cast<const float*>(scales),
                               static_cast<const uint16_t*>(x), static_cast<const uint16_t*>(gate),
                               static_cast<float*>(y), p);
        } else {
            hipLaunchKernelGGL((dense_wmma_fp8_kernel<uint16_t, MT, NW>), grid, block, 0, hs,
                               static_cast<const uint8_t*>(w_fp8), static_cast<const float*>(scales),
                               static_cast<const uint16_t*>(x), static_cast<const uint16_t*>(gate),
                               static_cast<uint16_t*>(y), p);
        }
    };
    auto dispatch_mt = [&](auto nw_tag) {
        if (p.num_rows <= 16u)      run(std::integral_constant<uint32_t, 1u>{}, nw_tag);
        else if (p.num_rows <= 32u) run(std::integral_constant<uint32_t, 2u>{}, nw_tag);
        else                        run(std::integral_constant<uint32_t, 4u>{}, nw_tag);
    };
    if (p.out_rows <= 512u)       dispatch_mt(std::integral_constant<uint32_t, 1u>{});
    else if (p.out_rows <= 4096u) dispatch_mt(std::integral_constant<uint32_t, 2u>{});
    else                          dispatch_mt(std::integral_constant<uint32_t, 8u>{});
}

void launch_dense_wmma_bm16_nvfp4(void* stream, const void* w_nv, const void* s_e4m3, const void* amax,
                                  const void* x, const void* gate, void* y, bool f32_out,
                                  const DenseGemvParams& p) {
    if (p.num_rows == 0u || p.out_rows == 0u) return;
    auto hs = static_cast<hipStream_t>(stream);
    auto run = [&](auto mt_tag, auto nw_tag) {
        constexpr uint32_t MT = decltype(mt_tag)::value;
        constexpr uint32_t NW = decltype(nw_tag)::value;
        const uint32_t gy = ceil_div_u32(p.num_rows, MT * 16u);
        const uint32_t gx = avoid_2048_wave_stall(ceil_div_u32(p.out_rows, NW * 16u), gy, NW * 32u);
        dim3 grid(gx, gy, 1u), block(NW * 32u, 1u, 1u);
        if (f32_out) {
            hipLaunchKernelGGL((dense_wmma_nvfp4_kernel<float, MT, NW>), grid, block, 0, hs,
                               static_cast<const uint8_t*>(w_nv), static_cast<const uint8_t*>(s_e4m3),
                               static_cast<const float*>(amax),
                               static_cast<const uint16_t*>(x), static_cast<const uint16_t*>(gate),
                               static_cast<float*>(y), p);
        } else {
            hipLaunchKernelGGL((dense_wmma_nvfp4_kernel<uint16_t, MT, NW>), grid, block, 0, hs,
                               static_cast<const uint8_t*>(w_nv), static_cast<const uint8_t*>(s_e4m3),
                               static_cast<const float*>(amax),
                               static_cast<const uint16_t*>(x), static_cast<const uint16_t*>(gate),
                               static_cast<uint16_t*>(y), p);
        }
    };
    auto dispatch_mt = [&](auto nw_tag) {
        if (p.num_rows <= 16u)      run(std::integral_constant<uint32_t, 1u>{}, nw_tag);
        else if (p.num_rows <= 32u) run(std::integral_constant<uint32_t, 2u>{}, nw_tag);
        else                        run(std::integral_constant<uint32_t, 4u>{}, nw_tag);
    };
    if (p.out_rows <= 512u)       dispatch_mt(std::integral_constant<uint32_t, 1u>{});
    else if (p.out_rows <= 4096u) dispatch_mt(std::integral_constant<uint32_t, 2u>{});
    else                          dispatch_mt(std::integral_constant<uint32_t, 8u>{});
}

void launch_inproj_r_sink_wmma(void* stream, uint32_t quant_kind,
                               const void* wr_data, const void* wr_scales, const void* wr_amax,
                               uint32_t wr_flags, float wr_denom,
                               const void* ws_data, const void* ws_scales, const void* ws_amax,
                               uint32_t ws_flags, float ws_denom,
                               const void* wt_data, const void* wt_scales, const void* wt_amax,
                               uint32_t wt_flags, float wt_denom, bool has_taps,
                               const void* x_q, const void* x_k, const void* x_v,
                               void* out_r, void* out_sink, void* out_kt, void* out_vt,
                               uint32_t num_rows, uint32_t in_cols, uint32_t x_flags) {
    if (num_rows == 0u || in_cols == 0u) return;
    auto hs = static_cast<hipStream_t>(stream);
    const uint32_t nblks = has_taps ? 30u : 26u;
    const uint32_t gy    = ceil_div_u32(num_rows, 16u);
    const uint32_t gx    = avoid_2048_wave_stall(nblks, gy, 128u);
    auto run = [&](auto qk_tag) {
        constexpr uint32_t QK = decltype(qk_tag)::value;
        hipLaunchKernelGGL((inproj_r_sink_wmma_kernel<QK>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint8_t*>(wr_data), wr_scales, static_cast<const float*>(wr_amax),
                           wr_flags, wr_denom,
                           static_cast<const uint8_t*>(ws_data), ws_scales, static_cast<const float*>(ws_amax),
                           ws_flags, ws_denom,
                           static_cast<const uint8_t*>(wt_data), wt_scales, static_cast<const float*>(wt_amax),
                           wt_flags, wt_denom, has_taps,
                           static_cast<const uint16_t*>(x_q),
                           static_cast<const uint16_t*>(x_k),
                           static_cast<const uint16_t*>(x_v),
                           static_cast<uint16_t*>(out_r), static_cast<uint16_t*>(out_sink),
                           static_cast<uint16_t*>(out_kt), static_cast<uint16_t*>(out_vt),
                           num_rows, in_cols, x_flags);
    };
    if (quant_kind == 0u)      run(std::integral_constant<uint32_t, 0u>{});
    else if (quant_kind == 1u) run(std::integral_constant<uint32_t, 1u>{});
    else if (quant_kind == 2u) run(std::integral_constant<uint32_t, 2u>{});
    else                       run(std::integral_constant<uint32_t, 3u>{});
}

void launch_inproj_main_wmma_bm16(void* stream, uint32_t quant_kind,
                                  const void* w_data, const void* w_scales, const void* w_amax,
                                  const void* x_q, const void* x_k, const void* x_v,
                                  void* out_q, void* out_gate, void* out_k, void* out_v,
                                  const InProjParams& p) {
    if (p.num_rows == 0u) return;
    auto hs = static_cast<hipStream_t>(stream);
    auto run_bp = [&](auto p12_tag, auto mt_tag) {
        constexpr bool     IS_P12 = decltype(p12_tag)::value;
        constexpr uint32_t MT     = decltype(mt_tag)::value;
        const uint32_t gy = ceil_div_u32(p.num_rows, MT * 16u);
        const uint32_t gx = avoid_2048_wave_stall(64u, gy, 256u);
        hipLaunchKernelGGL((inproj_main_wmma_bf16_p12_kernel<IS_P12, MT>), dim3(gx, gy, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint8_t*>(w_data),
                           IS_P12 ? static_cast<const uint32_t*>(w_scales) : nullptr,
                           static_cast<const uint16_t*>(x_q), static_cast<const uint16_t*>(x_k), static_cast<const uint16_t*>(x_v),
                           static_cast<uint16_t*>(out_q), static_cast<uint16_t*>(out_gate),
                           static_cast<uint16_t*>(out_k), static_cast<uint16_t*>(out_v), p);
    };
    auto run_fp8 = [&](auto mt_tag) {
        constexpr uint32_t MT = decltype(mt_tag)::value;
        const uint32_t gy = ceil_div_u32(p.num_rows, MT * 16u);
        const uint32_t gx = avoid_2048_wave_stall(64u, gy, 256u);
        hipLaunchKernelGGL((inproj_main_wmma_fp8_kernel<MT>), dim3(gx, gy, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint8_t*>(w_data), static_cast<const float*>(w_scales),
                           static_cast<const uint16_t*>(x_q), static_cast<const uint16_t*>(x_k), static_cast<const uint16_t*>(x_v),
                           static_cast<uint16_t*>(out_q), static_cast<uint16_t*>(out_gate),
                           static_cast<uint16_t*>(out_k), static_cast<uint16_t*>(out_v), p);
    };
    auto run_nv = [&](auto mt_tag) {
        constexpr uint32_t MT = decltype(mt_tag)::value;
        const uint32_t gy = ceil_div_u32(p.num_rows, MT * 16u);
        const uint32_t gx = avoid_2048_wave_stall(64u, gy, 256u);
        hipLaunchKernelGGL((inproj_main_wmma_nvfp4_kernel<MT>), dim3(gx, gy, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint8_t*>(w_data), static_cast<const uint8_t*>(w_scales),
                           static_cast<const float*>(w_amax),
                           static_cast<const uint16_t*>(x_q), static_cast<const uint16_t*>(x_k), static_cast<const uint16_t*>(x_v),
                           static_cast<uint16_t*>(out_q), static_cast<uint16_t*>(out_gate),
                           static_cast<uint16_t*>(out_k), static_cast<uint16_t*>(out_v), p);
    };
    if (quant_kind == 0u) {
        if (p.num_rows <= 16u) run_bp(std::false_type{}, std::integral_constant<uint32_t, 1u>{});
        else                   run_bp(std::false_type{}, std::integral_constant<uint32_t, 2u>{});
    } else if (quant_kind == 1u) {
        if (p.num_rows <= 16u) run_bp(std::true_type{}, std::integral_constant<uint32_t, 1u>{});
        else                   run_bp(std::true_type{}, std::integral_constant<uint32_t, 2u>{});
    } else if (quant_kind == 2u) {
        if (p.num_rows <= 16u)      run_fp8(std::integral_constant<uint32_t, 1u>{});
        else if (p.num_rows <= 32u) run_fp8(std::integral_constant<uint32_t, 2u>{});
        else                        run_fp8(std::integral_constant<uint32_t, 4u>{});
    } else {
        if (p.num_rows <= 16u)      run_nv(std::integral_constant<uint32_t, 1u>{});
        else if (p.num_rows <= 32u) run_nv(std::integral_constant<uint32_t, 2u>{});
        else                        run_nv(std::integral_constant<uint32_t, 4u>{});
    }
}

void launch_inproj_unified_wmma_bm16(void* stream, uint32_t quant_kind,
                                     const void* w_data, const void* w_scales, const void* w_amax,
                                     const void* x_q, const void* x_k, const void* x_v,
                                     void* out_q, void* out_r, void* out_gate, void* out_sink,
                                     void* out_k, void* out_v, void* out_kt, void* out_vt,
                                     const InProjParams& p) {
    if (p.num_rows == 0u) return;
    auto hs = static_cast<hipStream_t>(stream);
    const uint32_t nblks = ((p.flags & 1u) != 0u) ? 70u : 68u;
    auto run_bp = [&](auto p12_tag, auto mt_tag) {
        constexpr bool     IS_P12 = decltype(p12_tag)::value;
        constexpr uint32_t MT     = decltype(mt_tag)::value;
        const uint32_t gy = ceil_div_u32(p.num_rows, MT * 16u);
        const uint32_t gx = avoid_2048_wave_stall(nblks, gy, 256u);
        hipLaunchKernelGGL((inproj_unified_wmma_bf16_p12_kernel<IS_P12, MT>), dim3(gx, gy, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint8_t*>(w_data),
                           IS_P12 ? static_cast<const uint32_t*>(w_scales) : nullptr,
                           static_cast<const uint16_t*>(x_q), static_cast<const uint16_t*>(x_k), static_cast<const uint16_t*>(x_v),
                           static_cast<uint16_t*>(out_q), static_cast<uint16_t*>(out_r),
                           static_cast<uint16_t*>(out_gate), static_cast<uint16_t*>(out_sink),
                           static_cast<uint16_t*>(out_k), static_cast<uint16_t*>(out_v),
                           static_cast<uint16_t*>(out_kt), static_cast<uint16_t*>(out_vt), p);
    };
    auto run_fp8 = [&](auto mt_tag) {
        constexpr uint32_t MT = decltype(mt_tag)::value;
        const uint32_t gy = ceil_div_u32(p.num_rows, MT * 16u);
        const uint32_t gx = avoid_2048_wave_stall(nblks, gy, 256u);
        hipLaunchKernelGGL((inproj_unified_wmma_fp8_kernel<MT>), dim3(gx, gy, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint8_t*>(w_data), static_cast<const float*>(w_scales),
                           static_cast<const uint16_t*>(x_q), static_cast<const uint16_t*>(x_k), static_cast<const uint16_t*>(x_v),
                           static_cast<uint16_t*>(out_q), static_cast<uint16_t*>(out_r),
                           static_cast<uint16_t*>(out_gate), static_cast<uint16_t*>(out_sink),
                           static_cast<uint16_t*>(out_k), static_cast<uint16_t*>(out_v),
                           static_cast<uint16_t*>(out_kt), static_cast<uint16_t*>(out_vt), p);
    };
    auto run_nv = [&](auto mt_tag) {
        constexpr uint32_t MT = decltype(mt_tag)::value;
        const uint32_t gy = ceil_div_u32(p.num_rows, MT * 16u);
        const uint32_t gx = avoid_2048_wave_stall(nblks, gy, 256u);
        hipLaunchKernelGGL((inproj_unified_wmma_nvfp4_kernel<MT>), dim3(gx, gy, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint8_t*>(w_data), static_cast<const uint8_t*>(w_scales),
                           static_cast<const float*>(w_amax),
                           static_cast<const uint16_t*>(x_q), static_cast<const uint16_t*>(x_k), static_cast<const uint16_t*>(x_v),
                           static_cast<uint16_t*>(out_q), static_cast<uint16_t*>(out_r),
                           static_cast<uint16_t*>(out_gate), static_cast<uint16_t*>(out_sink),
                           static_cast<uint16_t*>(out_k), static_cast<uint16_t*>(out_v),
                           static_cast<uint16_t*>(out_kt), static_cast<uint16_t*>(out_vt), p);
    };
    if (quant_kind == 0u) {
        if (p.num_rows <= 16u) run_bp(std::false_type{}, std::integral_constant<uint32_t, 1u>{});
        else                   run_bp(std::false_type{}, std::integral_constant<uint32_t, 2u>{});
    } else if (quant_kind == 1u) {
        if (p.num_rows <= 16u) run_bp(std::true_type{}, std::integral_constant<uint32_t, 1u>{});
        else                   run_bp(std::true_type{}, std::integral_constant<uint32_t, 2u>{});
    } else if (quant_kind == 2u) {
        if (p.num_rows <= 16u)      run_fp8(std::integral_constant<uint32_t, 1u>{});
        else if (p.num_rows <= 32u) run_fp8(std::integral_constant<uint32_t, 2u>{});
        else                        run_fp8(std::integral_constant<uint32_t, 4u>{});
    } else {
        if (p.num_rows <= 16u)      run_nv(std::integral_constant<uint32_t, 1u>{});
        else if (p.num_rows <= 32u) run_nv(std::integral_constant<uint32_t, 2u>{});
        else                        run_nv(std::integral_constant<uint32_t, 4u>{});
    }
}

// ============================================================================
// Phase 7 Host-Callable NVFP4 Multi-Row HeadScreen Launchers
// ============================================================================
uint64_t nvhs_workspace_bytes() noexcept {
    return sizeof(NvhsWorkspace);
}

void launch_nvhs_build(void* stream,
                       QuantKind exact_qk,
                       const void* exact_data,
                       const void* exact_scales,
                       bool scale_per_row,
                       void* out_nv_data,
                       void* out_nv_scales,
                       void* out_row_gs,
                       void* out_beta,
                       uint32_t vocab_size,
                       uint32_t hidden_size) {
    if (vocab_size == 0u || hidden_size == 0u || (hidden_size & 15u) != 0u) return;
    auto hs = static_cast<hipStream_t>(stream);
    const uint32_t gx = avoid_2048_wave_stall(ceil_div_u32(vocab_size, 4u), 1u, 128u);
    if (exact_qk == QuantKind::FP8_PerRow) {
        hipLaunchKernelGGL((nvhs_build_kernel<2u>), dim3(gx, 1u, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint8_t*>(exact_data), exact_scales, scale_per_row,
                           static_cast<uint8_t*>(out_nv_data), static_cast<uint8_t*>(out_nv_scales),
                           static_cast<float*>(out_row_gs), static_cast<float*>(out_beta),
                           vocab_size, hidden_size);
    } else if (exact_qk == QuantKind::P12_Lossless) {
        hipLaunchKernelGGL((nvhs_build_kernel<1u>), dim3(gx, 1u, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint8_t*>(exact_data), exact_scales, false,
                           static_cast<uint8_t*>(out_nv_data), static_cast<uint8_t*>(out_nv_scales),
                           static_cast<float*>(out_row_gs), static_cast<float*>(out_beta),
                           vocab_size, hidden_size);
    } else {
        hipLaunchKernelGGL((nvhs_build_kernel<0u>), dim3(gx, 1u, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint8_t*>(exact_data), exact_scales, false,
                           static_cast<uint8_t*>(out_nv_data), static_cast<uint8_t*>(out_nv_scales),
                           static_cast<float*>(out_row_gs), static_cast<float*>(out_beta),
                           vocab_size, hidden_size);
    }
}

void launch_nvhs_multi_pipeline(void* stream,
                                const void* hidden,
                                const void* nv_data,
                                const void* nv_scales,
                                const void* row_gs,
                                const void* beta,
                                QuantKind   exact_qk,
                                const void* exact_data,
                                const void* exact_scales,
                                bool        exact_scale_per_row,
                                void*       scratch_a_bits,
                                void*       scratch_ws,
                                void*       out_argmax_ids,
                                void*       out_max_logits,
                                uint32_t    num_rows,
                                uint32_t    vocab_size,
                                uint32_t    hidden_size,
                                bool        ignore_eos,
                                int32_t     eos_token_id,
                                bool        force_exact_fallback) {
    if (num_rows == 0u || vocab_size == 0u || hidden_size == 0u) return;
    const uint32_t R = (num_rows > kNvhsMaxRows) ? kNvhsMaxRows : num_rows;
    auto hs = static_cast<hipStream_t>(stream);
    auto* ws = static_cast<NvhsWorkspace*>(scratch_ws);

    const bool x_a16 = ((reinterpret_cast<uintptr_t>(hidden) & 15ULL) == 0ULL) && ((hidden_size & 7u) == 0u);
    const bool w_a16 = ((reinterpret_cast<uintptr_t>(exact_data) & 15ULL) == 0ULL) && ((hidden_size & 7u) == 0u);

    // Stage 1a: Norms + workspace init
    hipLaunchKernelGGL(nvhs_norms_init_kernel, dim3(1u, 1u, 1u), dim3(R * 32u, 1u, 1u), 0, hs,
                       static_cast<const uint16_t*>(hidden), ws, R, vocab_size, hidden_size,
                       force_exact_fallback);

    if (!force_exact_fallback) {
        // Stage 1b: Single-pass NVFP4 vocab scoring + on-the-fly max_lo reduction
        const uint32_t gx = avoid_2048_wave_stall(ceil_div_u32(vocab_size, 64u), 1u, 128u);
        auto run_score = [&](auto mb_tag) {
            constexpr uint32_t MB = decltype(mb_tag)::value;
            hipLaunchKernelGGL((nvhs_score_kernel<MB>), dim3(gx, 1u, 1u), dim3(128u, 1u, 1u), 0, hs,
                               static_cast<const uint16_t*>(hidden),
                               static_cast<const uint8_t*>(nv_data),
                               static_cast<const uint8_t*>(nv_scales),
                               static_cast<const float*>(row_gs),
                               static_cast<const uint32_t*>(beta),
                               static_cast<uint32_t*>(scratch_a_bits),
                               ws, R, vocab_size, hidden_size, x_a16, ignore_eos, eos_token_id);
        };
        if (R == 1u)       run_score(std::integral_constant<uint32_t, 1u>{});
        else if (R <= 4u)  run_score(std::integral_constant<uint32_t, 4u>{});
        else if (R <= 8u)  run_score(std::integral_constant<uint32_t, 8u>{});
        else               run_score(std::integral_constant<uint32_t, 16u>{});

        // Stage 1c: Seed exact lower bound from top-1 NVFP4 candidate (cuts acceptance error radius in half)
        if (exact_qk == QuantKind::FP8_PerRow) {
            hipLaunchKernelGGL((nvhs_seed_exact_lb_kernel<2u>), dim3(1u, R, 1u), dim3(32u, 1u, 1u), 0, hs,
                               static_cast<const uint8_t*>(exact_data), exact_scales, exact_scale_per_row,
                               static_cast<const uint16_t*>(hidden), ws, vocab_size, hidden_size,
                               x_a16, w_a16, ignore_eos, eos_token_id);
        } else if (exact_qk == QuantKind::P12_Lossless) {
            hipLaunchKernelGGL((nvhs_seed_exact_lb_kernel<1u>), dim3(1u, R, 1u), dim3(32u, 1u, 1u), 0, hs,
                               static_cast<const uint8_t*>(exact_data), exact_scales, false,
                               static_cast<const uint16_t*>(hidden), ws, vocab_size, hidden_size,
                               x_a16, w_a16, ignore_eos, eos_token_id);
        } else {
            hipLaunchKernelGGL((nvhs_seed_exact_lb_kernel<0u>), dim3(1u, R, 1u), dim3(32u, 1u, 1u), 0, hs,
                               static_cast<const uint8_t*>(exact_data), exact_scales, false,
                               static_cast<const uint16_t*>(hidden), ws, vocab_size, hidden_size,
                               x_a16, w_a16, ignore_eos, eos_token_id);
        }

        // Stage 2: Parallel candidate collection (hi >= L)
        const uint32_t fgx_raw = ceil_div_u32(vocab_size, 256u);
        const uint32_t fgx     = (vocab_size >= 8192u) ? 32u : ((fgx_raw > 0u) ? fgx_raw : 1u);
        hipLaunchKernelGGL(nvhs_filter_kernel, dim3(fgx, R, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint32_t*>(scratch_a_bits),
                           static_cast<const uint32_t*>(beta),
                           ws, vocab_size, ignore_eos, eos_token_id);
    }

    // Stage 3: Exact rescore (<=2048 candidates) OR seamless on-device full-vocab fallback
    if (exact_qk == QuantKind::FP8_PerRow) {
        hipLaunchKernelGGL((nvhs_rescore_exact_kernel<2u>), dim3(kNvhsFbBlocks, R, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint8_t*>(exact_data), exact_scales, exact_scale_per_row,
                           static_cast<const uint16_t*>(hidden), ws, vocab_size, hidden_size,
                           x_a16, w_a16, ignore_eos, eos_token_id);
    } else if (exact_qk == QuantKind::P12_Lossless) {
        hipLaunchKernelGGL((nvhs_rescore_exact_kernel<1u>), dim3(kNvhsFbBlocks, R, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint8_t*>(exact_data), exact_scales, false,
                           static_cast<const uint16_t*>(hidden), ws, vocab_size, hidden_size,
                           x_a16, w_a16, ignore_eos, eos_token_id);
    } else {
        hipLaunchKernelGGL((nvhs_rescore_exact_kernel<0u>), dim3(kNvhsFbBlocks, R, 1u), dim3(128u, 1u, 1u), 0, hs,
                           static_cast<const uint8_t*>(exact_data), exact_scales, false,
                           static_cast<const uint16_t*>(hidden), ws, vocab_size, hidden_size,
                           x_a16, w_a16, ignore_eos, eos_token_id);
    }

    // Stage 4: Final per-row exact argmax (lowest-id tie-break!)
    hipLaunchKernelGGL(nvhs_argmax_kernel, dim3(1u, 1u, 1u), dim3(R * 32u, 1u, 1u), 0, hs,
                       ws, static_cast<int32_t*>(out_argmax_ids),
                       static_cast<uint32_t*>(out_max_logits),
                       R, vocab_size, (out_max_logits != nullptr), ignore_eos, eos_token_id);
}

// ============================================================================
// Phase 7: Fast Per-Row BF16 -> OCP FP8 E4M3FN Quantizers (Opt-In `MAGNETO_BLASLT_FP8=1`)
// ============================================================================
namespace {

__device__ __forceinline__ uint32_t dense_pack4_f32_to_fp8_u32(float a, float b, float c, float d) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    const float ca = fminf(fmaxf(a, -448.0f), 448.0f);
    const float cb = fminf(fmaxf(b, -448.0f), 448.0f);
    const float cc = fminf(fmaxf(c, -448.0f), 448.0f);
    const float cd = fminf(fmaxf(d, -448.0f), 448.0f);
    uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(ca, cb, 0u, false);
    pk          = __builtin_amdgcn_cvt_pk_fp8_f32(cc, cd, pk, true);
    return pk;
#else
    auto enc = [](float v) -> uint32_t {
        if (ink_isnan(v)) return 0x7Fu;
        const uint32_t s = (__float_as_uint(v) >> 24) & 0x80u;
        const float a_v  = fabsf(v);
        if (a_v >= 448.0f) return s | 0x7Eu;
        if (a_v < 0.015625f) return s | static_cast<uint32_t>(rintf(a_v * 512.0f));
        uint32_t bits = __float_as_uint(a_v);
        bits += 0x7FFFFu + ((bits >> 20) & 1u);
        return s | ((bits >> 20) - 960u);
    };
    return enc(a) | (enc(b) << 8) | (enc(c) << 16) | (enc(d) << 24);
#endif
}

template <bool FUSE_GATE>
__global__ __launch_bounds__(256) void quantize_bf16_to_fp8_per_row_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ gate,
    uint8_t* __restrict__        out_fp8,
    float* __restrict__          out_scales,
    uint32_t num_rows,
    uint32_t cols,
    bool     x_a16,
    bool     g_a16) {
    const uint32_t r = blockIdx.x;
    if (r >= num_rows) return;

    __shared__ uint4 s_row[512]; // 8 KiB caches up to cols <= 4096 BF16 in LDS (single DRAM read!)
    __shared__ float s_am[8];

    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t k8   = cols >> 3;
    const bool     use_lds = (k8 <= 512u);

    const uint16_t* xr = x + static_cast<uint64_t>(r) * cols;
    const uint16_t* gr = FUSE_GATE ? (gate + static_cast<uint64_t>(r) * cols) : nullptr;
    uint8_t*        dr = out_fp8 + static_cast<uint64_t>(r) * cols;

    float am = 0.0f;
    for (uint32_t c = tid; c < k8; c += 256u) {
        const uint4 v = FUSE_GATE ? load_x_gated8_wmma(xr, gr, c, x_a16, g_a16, true)
                                  : bf_load8(xr + static_cast<uint64_t>(c) * 8ULL, x_a16);
        if (use_lds) s_row[c] = v;
        am = fmaxf(am, fmaxf(fabsf(bf_lo(v.x)), fabsf(bf_hi(v.x))));
        am = fmaxf(am, fmaxf(fabsf(bf_lo(v.y)), fabsf(bf_hi(v.y))));
        am = fmaxf(am, fmaxf(fabsf(bf_lo(v.z)), fabsf(bf_hi(v.z))));
        am = fmaxf(am, fmaxf(fabsf(bf_lo(v.w)), fabsf(bf_hi(v.w))));
    }

    am = wave32_max_f32(am);
    if (lane == 0u) s_am[sg] = am;
    nvhs_lds_barrier();

    float row_am = s_am[0];
    #pragma unroll
    for (uint32_t w = 1u; w < 8u; ++w) {
        if (s_am[w] > row_am) row_am = s_am[w];
    }

    const float sc     = (row_am > 0.0f) ? (row_am * (1.0f / 448.0f)) : 1.0f;
    const float inv_sc = (row_am > 0.0f) ? (448.0f / row_am) : 0.0f;
    if (tid == 0u) out_scales[r] = sc;

    for (uint32_t c = tid; c < k8; c += 256u) {
        const uint4 v = use_lds ? s_row[c]
                                : (FUSE_GATE ? load_x_gated8_wmma(xr, gr, c, x_a16, g_a16, true)
                                             : bf_load8(xr + static_cast<uint64_t>(c) * 8ULL, x_a16));
        const uint32_t q0 = dense_pack4_f32_to_fp8_u32(bf_lo(v.x) * inv_sc, bf_hi(v.x) * inv_sc,
                                                       bf_lo(v.y) * inv_sc, bf_hi(v.y) * inv_sc);
        const uint32_t q1 = dense_pack4_f32_to_fp8_u32(bf_lo(v.z) * inv_sc, bf_hi(v.z) * inv_sc,
                                                       bf_lo(v.w) * inv_sc, bf_hi(v.w) * inv_sc);
        *reinterpret_cast<uint2*>(dr + static_cast<uint64_t>(c) * 8ULL) = make_uint2(q0, q1);
    }
}

} // namespace

void launch_quantize_bf16_to_fp8_per_row(void* stream, const void* x_bf16,
                                         void* out_fp8, void* out_scales_f32,
                                         uint32_t num_rows, uint32_t cols) {
    if (num_rows == 0u || cols == 0u || (cols & 7u) != 0u) return;
    auto hs = static_cast<hipStream_t>(stream);
    const bool x_a16 = ((reinterpret_cast<uintptr_t>(x_bf16) & 15ULL) == 0ULL);
    hipLaunchKernelGGL((quantize_bf16_to_fp8_per_row_kernel<false>), dim3(num_rows, 1u, 1u), dim3(256u, 1u, 1u), 0, hs,
                       static_cast<const uint16_t*>(x_bf16), nullptr,
                       static_cast<uint8_t*>(out_fp8), static_cast<float*>(out_scales_f32),
                       num_rows, cols, x_a16, false);
}

void launch_apply_gate_quant_fp8_per_row(void* stream, const void* x_bf16, const void* gate_bf16,
                                         void* out_fp8, void* out_scales_f32,
                                         uint32_t num_rows, uint32_t cols) {
    if (num_rows == 0u || cols == 0u || (cols & 7u) != 0u) return;
    auto hs = static_cast<hipStream_t>(stream);
    const bool x_a16 = ((reinterpret_cast<uintptr_t>(x_bf16) & 15ULL) == 0ULL);
    const bool g_a16 = ((reinterpret_cast<uintptr_t>(gate_bf16) & 15ULL) == 0ULL);
    hipLaunchKernelGGL((quantize_bf16_to_fp8_per_row_kernel<true>), dim3(num_rows, 1u, 1u), dim3(256u, 1u, 1u), 0, hs,
                       static_cast<const uint16_t*>(x_bf16), static_cast<const uint16_t*>(gate_bf16),
                       static_cast<uint8_t*>(out_fp8), static_cast<float*>(out_scales_f32),
                       num_rows, cols, x_a16, g_a16);
}

} // namespace kernels
} // namespace magneto
