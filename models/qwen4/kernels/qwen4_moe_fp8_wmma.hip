// models/qwen4/kernels/qwen4_moe_fp8_wmma.hip — Qwen4 routed-MoE Class F (prefill, fast-math TU: `*_wmma*.hip`).
//
// Grouped BF16 WMMA with in-register FP8 -> BF16 weight dequant (G1-Q fallback: activations stay exact BF16,
// zero activation-quantization loss) over the device-built tile list (expert e, sorted-pair slice [m0, m0 + 32)):
//   1. k_moe_gate_up_wmma: D[n][m] = W[e][n][:] . x[m][:]  (A = weights, B = activations), per 128-K block the
//      8 WMMA steps (`v_wmma_f32_16x16x16_bf16`) accumulate into a fresh FP32 accumulator, which is then scaled by
//      weight_scale_inv[n/128, kb] and added to the running FP32 sum. mid = bf16(silu(g) * u).
//   2. k_moe_down_wmma  : same mainloop over mid; unweighted partials part[pair, n] (combined in ascending k
//      by the IEEE-strict TU, zero float atomics): FP32, or BF16 (half the bytes) for tokens > 16 when the launcher
//      pairs it with k_moe_combine_bf16_vec8.
// E4M3FN -> BF16 is exact (<= 4 mantissa bits vs 7), so only the BF16 rounding of x / mid remains.
//
// K permutation: WMMA sums over K, so any K ordering shared by A and B is exact. A lane (row l & 15, half
// h = l >> 4) loads 16 contiguous FP8 weights per 32-element K group (offset 32 j + 16 h) and the matching 16
// BF16 activations (two uint4), and feeds elements [0, 8) to the first K=16 step and [8, 16) to the second.
// Accumulator layout: acc[v] of lane l = D[row 8 h + v][col l & 15], i.e. n = 8 h + v (weights = A) and activation
// row m = l & 15.
//
// BF16 mainloop pipeline (k_moe_gate_up_wmma / k_moe_down_wmma): the 32 x 128 activation tile of K-block kb is
// double-buffered in LDS (stage kb & 1). While the WMMAs of step kb read stage kb & 1, every thread already holds the
// step kb + 1 activation slice, FP8 weights and block scales in registers (issued at the top of step kb), then writes
// the activation slice to the OTHER stage and hits ONE LDS barrier (was 2): the stage it overwrites was last read in
// step kb - 1, i.e. before the previous barrier. The barrier after the last step is skipped (the epilogue only reads
// s_pair, published before the prologue barrier). Per-kb WMMA order and scale application are unchanged (bit-exact).

#include "qwen4_moe_internal.hpp"

#include "common.cuh"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <string>

namespace magneto::qwen4 {
namespace {

using kernels::f2bf_rne;

typedef float  v8f32 __attribute__((ext_vector_type(8)));
typedef float  v2f32 __attribute__((ext_vector_type(2)));
typedef __bf16 v8bf16 __attribute__((ext_vector_type(8)));
typedef int    v2i32 __attribute__((ext_vector_type(2)));

constexpr uint32_t kBM         = kQ4MoeTileM;  // 32 sorted-pair rows per tile (2 WMMA M-subtiles)
constexpr uint32_t kBN         = 128u;         // output columns per wave-row group (8 waves x 16)
constexpr uint32_t kXStride    = kQ4Fp8Block + 8u;   // padded BF16 row stride in LDS
constexpr uint32_t kXFp8Stride = kQ4Fp8Block + 16u;  // padded FP8 row stride in LDS (16B aligned)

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

__device__ __forceinline__ v8f32 wmma_fp8(v2i32 a, v2i32 b, v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ v2i32 u2_to_v2i32(uint32_t x, uint32_t y) {
    return __builtin_bit_cast(v2i32, make_uint2(x, y));
}

__device__ __forceinline__ uint32_t pack4_f32_to_fp8_u32(float a, float b, float c, float d) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    const float ca = fminf(fmaxf(a, -448.0f), 448.0f);
    const float cb = fminf(fmaxf(b, -448.0f), 448.0f);
    const float cc = fminf(fmaxf(c, -448.0f), 448.0f);
    const float cd = fminf(fmaxf(d, -448.0f), 448.0f);
    uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(ca, cb, 0u, false);
    pk          = __builtin_amdgcn_cvt_pk_fp8_f32(cc, cd, pk, true);
    return pk;
#else
    (void)a; (void)b; (void)c; (void)d;
    return 0u;
#endif
}

// Stage 32 x 128 BF16 activation slice -> per-row FP8 E4M3FN in `s_x` + FP32 scale `s_xs[r] = amax / 448`.
// 256 threads == 32 rows x 8 lanes/row (16 elems/thread, subgroup xor reduction within wave32 -> 0 barriers).
__device__ __forceinline__ void stage_bf16_to_fp8_k128(const uint4 xv0, const uint4 xv1,
                                                       uint8_t* __restrict__ s_x_row, float* __restrict__ s_xs_r,
                                                       uint32_t sub, uint32_t c0) {
    using kernels::bf_hi;
    using kernels::bf_lo;
    const float f[16] = {
        bf_lo(xv0.x), bf_hi(xv0.x), bf_lo(xv0.y), bf_hi(xv0.y),
        bf_lo(xv0.z), bf_hi(xv0.z), bf_lo(xv0.w), bf_hi(xv0.w),
        bf_lo(xv1.x), bf_hi(xv1.x), bf_lo(xv1.y), bf_hi(xv1.y),
        bf_lo(xv1.z), bf_hi(xv1.z), bf_lo(xv1.w), bf_hi(xv1.w),
    };
    float lmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) lmax = fmaxf(lmax, fabsf(f[i]));
    lmax = fmaxf(lmax, __shfl_xor(lmax, 4, 32));
    lmax = fmaxf(lmax, __shfl_xor(lmax, 2, 32));
    lmax = fmaxf(lmax, __shfl_xor(lmax, 1, 32));
    const float inv_s = (lmax > 0.0f) ? (448.0f / lmax) : 0.0f;
    if (sub == 0u) *s_xs_r = lmax * (1.0f / 448.0f);
    uint4 q4;
    q4.x = pack4_f32_to_fp8_u32(f[0] * inv_s, f[1] * inv_s, f[2] * inv_s, f[3] * inv_s);
    q4.y = pack4_f32_to_fp8_u32(f[4] * inv_s, f[5] * inv_s, f[6] * inv_s, f[7] * inv_s);
    q4.z = pack4_f32_to_fp8_u32(f[8] * inv_s, f[9] * inv_s, f[10] * inv_s, f[11] * inv_s);
    q4.w = pack4_f32_to_fp8_u32(f[12] * inv_s, f[13] * inv_s, f[14] * inv_s, f[15] * inv_s);
    *reinterpret_cast<uint4*>(s_x_row + c0) = q4;
}

// 8 packed E4M3FN bytes -> 8 BF16, bit-exact: a decoded E4M3FN FP32 has bits [15:0] == 0 (<= 4 significant bits),
// so the BF16 is its upper half (qNaN 0x7FC0 for the 0x7F / 0xFF NaN encodings). One v_perm_b32 packs a pair.
__device__ __forceinline__ v8bf16 fp8_decode8_to_v8bf16(uint2 w_u2) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    const v2f32 a0 = __builtin_amdgcn_cvt_pk_f32_fp8(w_u2.x, false);
    const v2f32 a1 = __builtin_amdgcn_cvt_pk_f32_fp8(w_u2.x, true);
    const v2f32 b0 = __builtin_amdgcn_cvt_pk_f32_fp8(w_u2.y, false);
    const v2f32 b1 = __builtin_amdgcn_cvt_pk_f32_fp8(w_u2.y, true);
    uint4 u;
    u.x = __builtin_amdgcn_perm(__float_as_uint(a0[1]), __float_as_uint(a0[0]), 0x07060302u);
    u.y = __builtin_amdgcn_perm(__float_as_uint(a1[1]), __float_as_uint(a1[0]), 0x07060302u);
    u.z = __builtin_amdgcn_perm(__float_as_uint(b0[1]), __float_as_uint(b0[0]), 0x07060302u);
    u.w = __builtin_amdgcn_perm(__float_as_uint(b1[1]), __float_as_uint(b1[0]), 0x07060302u);
    return u4_to_v8bf16(u);
#else
    (void)w_u2;  // host pass: device-only builtins (the target is gfx1201 only)
    return v8bf16{};
#endif
}

__device__ __forceinline__ float silu_f(float v) { return v / (1.0f + expf(-v)); }

// ---------------------------------------------------------------------------------------------------------
// Gate/up: grid (I / 128, max_tiles); wave w -> n subtile [n0 + 16 w, +16) for BOTH gate and up and both
// M-subtiles of the tile. Per-lane epilogue holds g and u of the same (n, m) so silu(g) * u needs no LDS.
// ---------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void store_mid8(uint16_t* dst, v8f32 g, v8f32 u) {
    uint32_t o[4];
#pragma unroll
    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t lo = f2bf_rne(silu_f(g[2u * q]) * u[2u * q]);
        const uint32_t hi = f2bf_rne(silu_f(g[2u * q + 1u]) * u[2u * q + 1u]);
        o[q] = lo | (hi << 16);
    }
    *reinterpret_cast<uint4*>(dst) = make_uint4(o[0], o[1], o[2], o[3]);
}

// Activation staging map shared by the BF16 mainloops: thread tid copies 16 B (8 BF16) of tile rows sr and sr + 16.
__device__ __forceinline__ uint4 ld_row16(const uint16_t* p, uint32_t kb) {
    return p != nullptr ? *reinterpret_cast<const uint4*>(p + kb * kQ4Fp8Block) : make_uint4(0u, 0u, 0u, 0u);
}

__global__ __launch_bounds__(256) void k_moe_gate_up_wmma(
    const uint16_t* __restrict__ x, const uint32_t* __restrict__ cnt,
    const uint32_t* __restrict__ offs, const uint32_t* __restrict__ sorted, const uint2* __restrict__ tiles,
    const uint32_t* __restrict__ scal, const uint8_t* __restrict__ gw, const float* __restrict__ gs,
    const uint8_t* __restrict__ uw, const float* __restrict__ us, uint16_t* __restrict__ mid, uint32_t hidden,
    uint32_t inter, uint32_t topk) {
    __shared__ __attribute__((aligned(16))) uint16_t s_x[2u][kBM * kXStride];  // double-buffered activation tile
    __shared__ uint32_t s_pair[kBM];

    const uint32_t tile = blockIdx.y;
    if (tile >= scal[1]) return;  // block-uniform, before any barrier
    const uint32_t n0 = blockIdx.x * kBN;
    if (n0 >= inter) return;
    const uint2     tl   = tiles[tile];
    const uint32_t  e    = tl.x;
    const uint32_t  m0   = tl.y;
    const uint32_t  rows = min(cnt[e] - m0, kBM);
    const uint32_t  tid  = threadIdx.x;
    const uint32_t* srt  = sorted + offs[e] + m0;
    if (tid < kBM) s_pair[tid] = srt[tid < rows ? tid : 0u];

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t l16  = lane & 15u;
    const uint32_t h    = lane >> 4;
    const uint32_t kb_n = hidden / kQ4Fp8Block;
    const uint32_t nw0  = n0 + wave * 16u;

    const uint64_t wrow = (uint64_t(e) * inter + nw0 + l16) * hidden + h * 16u;
    const uint8_t* gp   = gw + wrow;
    const uint8_t* up   = uw + wrow;
    const uint64_t srow = (uint64_t(e) * (inter / kQ4Fp8Block) + (nw0 / kQ4Fp8Block)) * kb_n;
    const float*   gsr  = gs + srow;
    const float*   usr  = us + srow;

    // Staging rows sr / sr + 16 (token rows straight from `sorted`, no LDS round trip); nullptr rows stage zeros.
    const uint32_t  sr  = tid >> 4;
    const uint32_t  sc8 = (tid & 15u) * 8u;
    const uint16_t* xr0 = sr < rows ? x + uint64_t(srt[sr] / topk) * hidden + sc8 : nullptr;
    const uint16_t* xr1 = (sr + 16u) < rows ? x + uint64_t(srt[sr + 16u] / topk) * hidden + sc8 : nullptr;
    const uint32_t  so0 = sr * kXStride + sc8;
    const uint32_t  so1 = (sr + 16u) * kXStride + sc8;

    // Prologue: stage 0 activations into s_x[0]; K-block 0 weights / scales into registers.
    uint4 wg[4], wu[4];
    float wsg = 0.0f, wsu = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        wg[j] = make_uint4(0u, 0u, 0u, 0u);
        wu[j] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (kb_n != 0u) {  // block-uniform
        *reinterpret_cast<uint4*>(&s_x[0][so0]) = ld_row16(xr0, 0u);
        *reinterpret_cast<uint4*>(&s_x[0][so1]) = ld_row16(xr1, 0u);
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            wg[j] = *reinterpret_cast<const uint4*>(gp + j * 32u);
            wu[j] = *reinterpret_cast<const uint4*>(up + j * 32u);
        }
        wsg = gsr[0];
        wsu = usr[0];
    }
    q4_lds_barrier();  // s_pair + stage 0 visible

    const v8f32 z = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32 ag0 = z, ag1 = z, au0 = z, au1 = z;
    for (uint32_t kb = 0u; kb < kb_n; ++kb) {
        const bool     more = (kb + 1u) < kb_n;  // block-uniform
        const uint32_t kn   = more ? kb + 1u : kb;  // last step re-reads step kb (in bounds, discarded)

        // Software pipeline: step kn global loads are in flight during this step's decode + WMMAs.
        const uint4 xn0 = ld_row16(xr0, kn);
        const uint4 xn1 = ld_row16(xr1, kn);
        uint4       ng[4], nu[4];
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            ng[j] = *reinterpret_cast<const uint4*>(gp + kn * kQ4Fp8Block + j * 32u);
            nu[j] = *reinterpret_cast<const uint4*>(up + kn * kQ4Fp8Block + j * 32u);
        }
        const float nsg = gsr[kn];
        const float nsu = usr[kn];

        const uint16_t* sx = s_x[kb & 1u];
        v8f32 bg0 = z, bg1 = z, bu0 = z, bu1 = z;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t lo = j * 32u + h * 16u;
            const v8bf16 x0a = u4_to_v8bf16(*reinterpret_cast<const uint4*>(&sx[l16 * kXStride + lo]));
            const v8bf16 x1a = u4_to_v8bf16(*reinterpret_cast<const uint4*>(&sx[(16u + l16) * kXStride + lo]));
            const v8bf16 wga = fp8_decode8_to_v8bf16(make_uint2(wg[j].x, wg[j].y));
            const v8bf16 wua = fp8_decode8_to_v8bf16(make_uint2(wu[j].x, wu[j].y));
            bg0 = wmma_bf16(wga, x0a, bg0);
            bg1 = wmma_bf16(wga, x1a, bg1);
            bu0 = wmma_bf16(wua, x0a, bu0);
            bu1 = wmma_bf16(wua, x1a, bu1);
            const v8bf16 x0b = u4_to_v8bf16(*reinterpret_cast<const uint4*>(&sx[l16 * kXStride + lo + 8u]));
            const v8bf16 x1b = u4_to_v8bf16(*reinterpret_cast<const uint4*>(&sx[(16u + l16) * kXStride + lo + 8u]));
            const v8bf16 wgb = fp8_decode8_to_v8bf16(make_uint2(wg[j].z, wg[j].w));
            const v8bf16 wub = fp8_decode8_to_v8bf16(make_uint2(wu[j].z, wu[j].w));
            bg0 = wmma_bf16(wgb, x0b, bg0);
            bg1 = wmma_bf16(wgb, x1b, bg1);
            bu0 = wmma_bf16(wub, x0b, bu0);
            bu1 = wmma_bf16(wub, x1b, bu1);
        }
        ag0 += bg0 * wsg;
        ag1 += bg1 * wsg;
        au0 += bu0 * wsu;
        au1 += bu1 * wsu;

        if (more) {  // block-uniform
            uint16_t* sn = s_x[(kb & 1u) ^ 1u];  // last read in step kb - 1, i.e. before the previous barrier
            *reinterpret_cast<uint4*>(&sn[so0]) = xn0;
            *reinterpret_cast<uint4*>(&sn[so1]) = xn1;
            q4_lds_barrier();  // stage kb + 1 visible; every wave is done reading stage kb & 1
        }
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            wg[j] = ng[j];
            wu[j] = nu[j];
        }
        wsg = nsg;
        wsu = nsu;
    }
    const bool     ok0  = l16 < rows;
    const bool     ok1  = (16u + l16) < rows;
    const uint32_t ncol = nw0 + h * 8u;
    if (ok0) store_mid8(mid + uint64_t(s_pair[l16]) * inter + ncol, ag0, au0);
    if (ok1) store_mid8(mid + uint64_t(s_pair[16u + l16]) * inter + ncol, ag1, au1);
}

// ---------------------------------------------------------------------------------------------------------
// Down: grid (H / (128 * kNSubs), max_tiles); wave w -> kNSubs output column tiles (n0 + 16 w + 128 s).
// Stages 32x128 mid tile into LDS once per 128-K block across all waves and both N-subtiles.
// ---------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void store_part8(float* dst, v8f32 a) {
    *reinterpret_cast<float4*>(dst)     = make_float4(a[0], a[1], a[2], a[3]);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(a[4], a[5], a[6], a[7]);
}

// BF16 variant: 8 accumulators -> one 16 B store of 8 RNE-rounded BF16 (`dst` is 16 B aligned: ncol % 8 == 0 and
// H % 8 == 0). Consumed by k_moe_combine_bf16_vec8 (unpack -> FP32 fmaf, k ascending).
__device__ __forceinline__ void store_part8_bf16(uint16_t* dst, v8f32 a) {
    *reinterpret_cast<uint4*>(dst) =
        make_uint4(kernels::bf_pack2(a[0], a[1]), kernels::bf_pack2(a[2], a[3]), kernels::bf_pack2(a[4], a[5]),
                   kernels::bf_pack2(a[6], a[7]));
}

// kPartBf16 == false: `part` is F32 [pairs, H]; true: `part` storage is reinterpreted as BF16 [pairs, H].
template <uint32_t kNSubs, bool kPartBf16>
__global__ __launch_bounds__(256) void k_moe_down_wmma(
    const uint16_t* __restrict__ mid, const uint32_t* __restrict__ cnt,
    const uint32_t* __restrict__ offs, const uint32_t* __restrict__ sorted, const uint2* __restrict__ tiles,
    const uint32_t* __restrict__ scal, const uint8_t* __restrict__ dw, const float* __restrict__ ds,
    float* __restrict__ part, uint32_t hidden, uint32_t inter) {
    __shared__ __attribute__((aligned(16))) uint16_t s_mid[2u][kBM * kXStride];  // double-buffered mid tile
    __shared__ uint32_t s_pair[kBM];

    const uint32_t tile = blockIdx.y;
    if (tile >= scal[1]) return;  // block-uniform, before any barrier
    const uint32_t n0 = blockIdx.x * (kBN * kNSubs);
    if (n0 >= hidden) return;
    const uint2     tl   = tiles[tile];
    const uint32_t  e    = tl.x;
    const uint32_t  m0   = tl.y;
    const uint32_t  rows = min(cnt[e] - m0, kBM);
    const uint32_t  tid  = threadIdx.x;
    const uint32_t* srt  = sorted + offs[e] + m0;
    if (tid < kBM) s_pair[tid] = srt[tid < rows ? tid : 0u];

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t l16  = lane & 15u;
    const uint32_t h    = lane >> 4;
    const uint32_t ib_n = inter / kQ4Fp8Block;

    const uint8_t* wp[kNSubs];
    const float*   wsr[kNSubs];
#pragma unroll
    for (uint32_t s = 0u; s < kNSubs; ++s) {
        const uint32_t nws = n0 + s * kBN + wave * 16u;
        wp[s]  = dw + (uint64_t(e) * hidden + nws + l16) * inter + h * 16u;
        wsr[s] = ds + (uint64_t(e) * (hidden / kQ4Fp8Block) + (nws / kQ4Fp8Block)) * ib_n;
    }

    // Staging rows sr / sr + 16 (pair rows straight from `sorted`, no LDS round trip); nullptr rows stage zeros.
    const uint32_t  sr  = tid >> 4;
    const uint32_t  sc8 = (tid & 15u) * 8u;
    const uint16_t* mr0 = sr < rows ? mid + uint64_t(srt[sr]) * inter + sc8 : nullptr;
    const uint16_t* mr1 = (sr + 16u) < rows ? mid + uint64_t(srt[sr + 16u]) * inter + sc8 : nullptr;
    const uint32_t  so0 = sr * kXStride + sc8;
    const uint32_t  so1 = (sr + 16u) * kXStride + sc8;

    // Prologue: stage 0 into s_mid[0]; K-block 0 weights / scales into registers.
    uint4 wc[kNSubs][4];
    float wsc[kNSubs];
#pragma unroll
    for (uint32_t s = 0u; s < kNSubs; ++s) {
        wsc[s] = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) wc[s][j] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (ib_n != 0u) {  // block-uniform
        *reinterpret_cast<uint4*>(&s_mid[0][so0]) = ld_row16(mr0, 0u);
        *reinterpret_cast<uint4*>(&s_mid[0][so1]) = ld_row16(mr1, 0u);
#pragma unroll
        for (uint32_t s = 0u; s < kNSubs; ++s) {
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) wc[s][j] = *reinterpret_cast<const uint4*>(wp[s] + j * 32u);
            wsc[s] = wsr[s][0];
        }
    }
    q4_lds_barrier();  // s_pair + stage 0 visible

    const v8f32 z = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32 a0[kNSubs];
    v8f32 a1[kNSubs];
#pragma unroll
    for (uint32_t s = 0u; s < kNSubs; ++s) {
        a0[s] = z;
        a1[s] = z;
    }
    for (uint32_t ib = 0u; ib < ib_n; ++ib) {
        const bool     more = (ib + 1u) < ib_n;  // block-uniform
        const uint32_t kn   = more ? ib + 1u : ib;  // last step re-reads step ib (in bounds, discarded)

        // Software pipeline: step kn global loads are in flight during this step's decode + WMMAs.
        const uint4 mn0 = ld_row16(mr0, kn);
        const uint4 mn1 = ld_row16(mr1, kn);
        uint4       wn[kNSubs][4];
        float       wsn[kNSubs];
#pragma unroll
        for (uint32_t s = 0u; s < kNSubs; ++s) {
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                wn[s][j] = *reinterpret_cast<const uint4*>(wp[s] + kn * kQ4Fp8Block + j * 32u);
            }
            wsn[s] = wsr[s][kn];
        }

        const uint16_t* sm = s_mid[ib & 1u];
        v8f32 b0[kNSubs];
        v8f32 b1[kNSubs];
#pragma unroll
        for (uint32_t s = 0u; s < kNSubs; ++s) {
            b0[s] = z;
            b1[s] = z;
        }
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t lo = j * 32u + h * 16u;
            const v8bf16 x0a = u4_to_v8bf16(*reinterpret_cast<const uint4*>(&sm[l16 * kXStride + lo]));
            const v8bf16 x1a = u4_to_v8bf16(*reinterpret_cast<const uint4*>(&sm[(16u + l16) * kXStride + lo]));
            const v8bf16 x0b = u4_to_v8bf16(*reinterpret_cast<const uint4*>(&sm[l16 * kXStride + lo + 8u]));
            const v8bf16 x1b = u4_to_v8bf16(*reinterpret_cast<const uint4*>(&sm[(16u + l16) * kXStride + lo + 8u]));
#pragma unroll
            for (uint32_t s = 0u; s < kNSubs; ++s) {
                const uint4  w4 = wc[s][j];
                const v8bf16 wa = fp8_decode8_to_v8bf16(make_uint2(w4.x, w4.y));
                const v8bf16 wb = fp8_decode8_to_v8bf16(make_uint2(w4.z, w4.w));
                b0[s] = wmma_bf16(wa, x0a, b0[s]);
                b1[s] = wmma_bf16(wa, x1a, b1[s]);
                b0[s] = wmma_bf16(wb, x0b, b0[s]);
                b1[s] = wmma_bf16(wb, x1b, b1[s]);
            }
        }
#pragma unroll
        for (uint32_t s = 0u; s < kNSubs; ++s) {
            a0[s] += b0[s] * wsc[s];
            a1[s] += b1[s] * wsc[s];
        }

        if (more) {  // block-uniform
            uint16_t* sn = s_mid[(ib & 1u) ^ 1u];  // last read in step ib - 1, i.e. before the previous barrier
            *reinterpret_cast<uint4*>(&sn[so0]) = mn0;
            *reinterpret_cast<uint4*>(&sn[so1]) = mn1;
            q4_lds_barrier();  // stage ib + 1 visible; every wave is done reading stage ib & 1
        }
#pragma unroll
        for (uint32_t s = 0u; s < kNSubs; ++s) {
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) wc[s][j] = wn[s][j];
            wsc[s] = wsn[s];
        }
    }
    const bool ok0 = l16 < rows;
    const bool ok1 = (16u + l16) < rows;
#pragma unroll
    for (uint32_t s = 0u; s < kNSubs; ++s) {
        const uint32_t ncol = n0 + s * kBN + wave * 16u + h * 8u;
        if constexpr (kPartBf16) {
            uint16_t* const pb = reinterpret_cast<uint16_t*>(part);
            if (ok0) store_part8_bf16(pb + uint64_t(s_pair[l16]) * hidden + ncol, a0[s]);
            if (ok1) store_part8_bf16(pb + uint64_t(s_pair[16u + l16]) * hidden + ncol, a1[s]);
        } else {
            if (ok0) store_part8(part + uint64_t(s_pair[l16]) * hidden + ncol, a0[s]);
            if (ok1) store_part8(part + uint64_t(s_pair[16u + l16]) * hidden + ncol, a1[s]);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// BM = 16 small-batch Decode/Verify Gate/Up (`T <= 16`, single M-subtile -> 1/2 VGPRs & 1/2 work of BM=32).
// ---------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void k_moe_gate_up_wmma_bm16(
    const uint16_t* __restrict__ x, const uint32_t* __restrict__ cnt,
    const uint32_t* __restrict__ offs, const uint32_t* __restrict__ sorted, const uint2* __restrict__ tiles,
    const uint32_t* __restrict__ scal, const uint8_t* __restrict__ gw, const float* __restrict__ gs,
    const uint8_t* __restrict__ uw, const float* __restrict__ us, uint16_t* __restrict__ mid, uint32_t hidden,
    uint32_t inter, uint32_t topk) {
    constexpr uint32_t kBM16 = 16u;
    __shared__ __attribute__((aligned(16))) uint16_t s_x[2u][kBM16 * kXStride];
    __shared__ uint32_t s_pair[kBM16];

    const uint32_t tile = blockIdx.y;
    if (tile >= scal[1]) return;
    const uint32_t n0 = blockIdx.x * kBN;
    if (n0 >= inter) return;
    const uint2     tl   = tiles[tile];
    const uint32_t  e    = tl.x;
    const uint32_t  m0   = tl.y;
    const uint32_t  rows = min(cnt[e] - m0, kBM16);
    const uint32_t  tid  = threadIdx.x;
    const uint32_t* srt  = sorted + offs[e] + m0;
    if (tid < kBM16) s_pair[tid] = srt[tid < rows ? tid : 0u];

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t l16  = lane & 15u;
    const uint32_t h    = lane >> 4;
    const uint32_t kb_n = hidden / kQ4Fp8Block;
    const uint32_t nw0  = n0 + wave * 16u;

    const uint64_t wrow = (uint64_t(e) * inter + nw0 + l16) * hidden + h * 16u;
    const uint8_t* gp   = gw + wrow;
    const uint8_t* up   = uw + wrow;
    const uint64_t srow = (uint64_t(e) * (inter / kQ4Fp8Block) + (nw0 / kQ4Fp8Block)) * kb_n;
    const float*   gsr  = gs + srow;
    const float*   usr  = us + srow;

    const uint32_t  sr  = tid >> 4;
    const uint32_t  sc8 = (tid & 15u) * 8u;
    const uint16_t* xr0 = sr < rows ? x + uint64_t(srt[sr] / topk) * hidden + sc8 : nullptr;
    const uint32_t  so0 = sr * kXStride + sc8;

    uint4 wg[4], wu[4];
    float wsg = 0.0f, wsu = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        wg[j] = make_uint4(0u, 0u, 0u, 0u);
        wu[j] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (kb_n != 0u) {
        *reinterpret_cast<uint4*>(&s_x[0][so0]) = ld_row16(xr0, 0u);
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            wg[j] = *reinterpret_cast<const uint4*>(gp + j * 32u);
            wu[j] = *reinterpret_cast<const uint4*>(up + j * 32u);
        }
        wsg = gsr[0];
        wsu = usr[0];
    }
    q4_lds_barrier();

    const v8f32 z = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32 ag0 = z, au0 = z;
    for (uint32_t kb = 0u; kb < kb_n; ++kb) {
        const bool     more = (kb + 1u) < kb_n;
        const uint32_t kn   = more ? kb + 1u : kb;
        const uint4    xn0  = ld_row16(xr0, kn);
        uint4          ng[4], nu[4];
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            ng[j] = *reinterpret_cast<const uint4*>(gp + kn * kQ4Fp8Block + j * 32u);
            nu[j] = *reinterpret_cast<const uint4*>(up + kn * kQ4Fp8Block + j * 32u);
        }
        const float nsg = gsr[kn];
        const float nsu = usr[kn];

        const uint16_t* sx = s_x[kb & 1u];
        v8f32 bg0 = z, bu0 = z;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t lo  = j * 32u + h * 16u;
            const v8bf16   x0a = u4_to_v8bf16(*reinterpret_cast<const uint4*>(&sx[l16 * kXStride + lo]));
            const v8bf16   wga = fp8_decode8_to_v8bf16(make_uint2(wg[j].x, wg[j].y));
            const v8bf16   wua = fp8_decode8_to_v8bf16(make_uint2(wu[j].x, wu[j].y));
            bg0 = wmma_bf16(wga, x0a, bg0);
            bu0 = wmma_bf16(wua, x0a, bu0);
            const v8bf16 x0b = u4_to_v8bf16(*reinterpret_cast<const uint4*>(&sx[l16 * kXStride + lo + 8u]));
            const v8bf16 wgb = fp8_decode8_to_v8bf16(make_uint2(wg[j].z, wg[j].w));
            const v8bf16 wub = fp8_decode8_to_v8bf16(make_uint2(wu[j].z, wu[j].w));
            bg0 = wmma_bf16(wgb, x0b, bg0);
            bu0 = wmma_bf16(wub, x0b, bu0);
        }
        ag0 += bg0 * wsg;
        au0 += bu0 * wsu;

        if (more) {
            uint16_t* sn = s_x[(kb & 1u) ^ 1u];
            *reinterpret_cast<uint4*>(&sn[so0]) = xn0;
            q4_lds_barrier();
        }
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            wg[j] = ng[j];
            wu[j] = nu[j];
        }
        wsg = nsg;
        wsu = nsu;
    }
    if (l16 < rows) {
        store_mid8(mid + uint64_t(s_pair[l16]) * inter + nw0 + h * 8u, ag0, au0);
    }
}

template <uint32_t kNSubs>
__global__ __launch_bounds__(256) void k_moe_down_wmma_bm16(
    const uint16_t* __restrict__ mid, const uint32_t* __restrict__ cnt,
    const uint32_t* __restrict__ offs, const uint32_t* __restrict__ sorted, const uint2* __restrict__ tiles,
    const uint32_t* __restrict__ scal, const uint8_t* __restrict__ dw, const float* __restrict__ ds,
    float* __restrict__ part, uint32_t hidden, uint32_t inter) {
    constexpr uint32_t kBM16 = 16u;
    __shared__ __attribute__((aligned(16))) uint16_t s_mid[2u][kBM16 * kXStride];
    __shared__ uint32_t s_pair[kBM16];

    const uint32_t tile = blockIdx.y;
    if (tile >= scal[1]) return;
    const uint32_t n0 = blockIdx.x * (kBN * kNSubs);
    if (n0 >= hidden) return;
    const uint2     tl   = tiles[tile];
    const uint32_t  e    = tl.x;
    const uint32_t  m0   = tl.y;
    const uint32_t  rows = min(cnt[e] - m0, kBM16);
    const uint32_t  tid  = threadIdx.x;
    const uint32_t* srt  = sorted + offs[e] + m0;
    if (tid < kBM16) s_pair[tid] = srt[tid < rows ? tid : 0u];

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t l16  = lane & 15u;
    const uint32_t h    = lane >> 4;
    const uint32_t ib_n = inter / kQ4Fp8Block;

    const uint8_t* wp[kNSubs];
    const float*   wsr[kNSubs];
#pragma unroll
    for (uint32_t s = 0u; s < kNSubs; ++s) {
        const uint32_t nws = n0 + s * kBN + wave * 16u;
        wp[s]  = dw + (uint64_t(e) * hidden + nws + l16) * inter + h * 16u;
        wsr[s] = ds + (uint64_t(e) * (hidden / kQ4Fp8Block) + (nws / kQ4Fp8Block)) * ib_n;
    }

    const uint32_t  sr  = tid >> 4;
    const uint32_t  sc8 = (tid & 15u) * 8u;
    const uint16_t* mr0 = sr < rows ? mid + uint64_t(srt[sr]) * inter + sc8 : nullptr;
    const uint32_t  so0 = sr * kXStride + sc8;

    uint4 wc[kNSubs][4];
    float wsc[kNSubs];
#pragma unroll
    for (uint32_t s = 0u; s < kNSubs; ++s) {
        wsc[s] = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) wc[s][j] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (ib_n != 0u) {
        *reinterpret_cast<uint4*>(&s_mid[0][so0]) = ld_row16(mr0, 0u);
#pragma unroll
        for (uint32_t s = 0u; s < kNSubs; ++s) {
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) wc[s][j] = *reinterpret_cast<const uint4*>(wp[s] + j * 32u);
            wsc[s] = wsr[s][0];
        }
    }
    q4_lds_barrier();

    const v8f32 z = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32 a0[kNSubs];
#pragma unroll
    for (uint32_t s = 0u; s < kNSubs; ++s) a0[s] = z;
    for (uint32_t ib = 0u; ib < ib_n; ++ib) {
        const bool     more = (ib + 1u) < ib_n;
        const uint32_t kn   = more ? ib + 1u : ib;
        const uint4    mn0  = ld_row16(mr0, kn);
        uint4          wn[kNSubs][4];
        float          wsn[kNSubs];
#pragma unroll
        for (uint32_t s = 0u; s < kNSubs; ++s) {
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                wn[s][j] = *reinterpret_cast<const uint4*>(wp[s] + kn * kQ4Fp8Block + j * 32u);
            }
            wsn[s] = wsr[s][kn];
        }

        const uint16_t* sm = s_mid[ib & 1u];
        v8f32 b0[kNSubs];
#pragma unroll
        for (uint32_t s = 0u; s < kNSubs; ++s) b0[s] = z;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t lo  = j * 32u + h * 16u;
            const v8bf16   x0a = u4_to_v8bf16(*reinterpret_cast<const uint4*>(&sm[l16 * kXStride + lo]));
            const v8bf16   x0b = u4_to_v8bf16(*reinterpret_cast<const uint4*>(&sm[l16 * kXStride + lo + 8u]));
#pragma unroll
            for (uint32_t s = 0u; s < kNSubs; ++s) {
                const uint4  w4 = wc[s][j];
                const v8bf16 wa = fp8_decode8_to_v8bf16(make_uint2(w4.x, w4.y));
                const v8bf16 wb = fp8_decode8_to_v8bf16(make_uint2(w4.z, w4.w));
                b0[s] = wmma_bf16(wa, x0a, b0[s]);
                b0[s] = wmma_bf16(wb, x0b, b0[s]);
            }
        }
#pragma unroll
        for (uint32_t s = 0u; s < kNSubs; ++s) a0[s] += b0[s] * wsc[s];

        if (more) {
            uint16_t* sn = s_mid[(ib & 1u) ^ 1u];
            *reinterpret_cast<uint4*>(&sn[so0]) = mn0;
            q4_lds_barrier();
        }
#pragma unroll
        for (uint32_t s = 0u; s < kNSubs; ++s) {
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) wc[s][j] = wn[s][j];
            wsc[s] = wsn[s];
        }
    }
    if (l16 < rows) {
#pragma unroll
        for (uint32_t s = 0u; s < kNSubs; ++s) {
            const uint32_t ncol = n0 + s * kBN + wave * 16u + h * 8u;
            store_part8(part + uint64_t(s_pair[l16]) * hidden + ncol, a0[s]);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Native RDNA 4 383 TF FP8 WMMA gate/up & down kernels (per-(row, kb) E4M3FN activation quantization, zero weight unpack).
__global__ __launch_bounds__(256) void k_moe_gate_up_fp8_wmma(
    const uint16_t* __restrict__ x, const uint32_t* __restrict__ cnt,
    const uint32_t* __restrict__ offs, const uint32_t* __restrict__ sorted, const uint2* __restrict__ tiles,
    const uint32_t* __restrict__ scal, const uint8_t* __restrict__ gw, const float* __restrict__ gs,
    const uint8_t* __restrict__ uw, const float* __restrict__ us, uint16_t* __restrict__ mid, uint32_t hidden,
    uint32_t inter, uint32_t topk) {
    __shared__ __attribute__((aligned(16))) uint8_t s_x[kBM * kXFp8Stride];
    __shared__ float    s_xs[kBM];
    __shared__ uint32_t s_pair[kBM];
    __shared__ uint32_t s_tok[kBM];

    const uint32_t tile = blockIdx.y;
    if (tile >= scal[1]) return;  // block-uniform, before any barrier
    const uint32_t n0 = blockIdx.x * kBN;
    if (n0 >= inter) return;
    const uint2    tl   = tiles[tile];
    const uint32_t e    = tl.x;
    const uint32_t m0   = tl.y;
    const uint32_t rows = min(cnt[e] - m0, kBM);
    const uint32_t tid  = threadIdx.x;
    if (tid < kBM) {
        const uint32_t p = sorted[offs[e] + m0 + (tid < rows ? tid : 0u)];
        s_pair[tid] = p;
        s_tok[tid]  = p / topk;
    }
    q4_lds_barrier();

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t l16  = lane & 15u;
    const uint32_t h    = lane >> 4;
    const uint32_t kb_n = hidden / kQ4Fp8Block;
    const uint32_t nw0  = n0 + wave * 16u;

    const uint32_t srow_r = tid >> 3;  // 0..31
    const uint32_t ssub   = tid & 7u;  // 0..7 (inside same wave32 for __shfl_xor)
    const uint32_t sc0    = ssub * 16u;
    const uint16_t* xrow  = (srow_r < rows) ? (x + uint64_t(s_tok[srow_r]) * hidden + sc0) : nullptr;

    const uint64_t wrow = (uint64_t(e) * inter + nw0 + l16) * hidden + h * 16u;
    const uint8_t* gp   = gw + wrow;
    const uint8_t* up   = uw + wrow;
    const uint64_t srow = (uint64_t(e) * (inter / kQ4Fp8Block) + (nw0 / kQ4Fp8Block)) * kb_n;
    const float*   gsr  = gs + srow;
    const float*   usr  = us + srow;

    const v8f32 z = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32 ag0 = z, ag1 = z, au0 = z, au1 = z;
    for (uint32_t kb = 0u; kb < kb_n; ++kb) {
        const uint4 xv0 = xrow ? *reinterpret_cast<const uint4*>(xrow + kb * kQ4Fp8Block) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 xv1 = xrow ? *reinterpret_cast<const uint4*>(xrow + kb * kQ4Fp8Block + 8u) : make_uint4(0u, 0u, 0u, 0u);
        stage_bf16_to_fp8_k128(xv0, xv1, &s_x[srow_r * kXFp8Stride], &s_xs[srow_r], ssub, sc0);
        q4_lds_barrier();

        v8f32 bg0 = z, bg1 = z, bu0 = z, bu1 = z;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t ko = kb * kQ4Fp8Block + j * 32u;
            const uint32_t lo = j * 32u + h * 16u;
            const uint4 wg = *reinterpret_cast<const uint4*>(gp + ko);
            const uint4 wu = *reinterpret_cast<const uint4*>(up + ko);
            const uint4 x0 = *reinterpret_cast<const uint4*>(&s_x[l16 * kXFp8Stride + lo]);
            const uint4 x1 = *reinterpret_cast<const uint4*>(&s_x[(16u + l16) * kXFp8Stride + lo]);
            const v2i32 wga = u2_to_v2i32(wg.x, wg.y);
            const v2i32 wgb = u2_to_v2i32(wg.z, wg.w);
            const v2i32 wua = u2_to_v2i32(wu.x, wu.y);
            const v2i32 wub = u2_to_v2i32(wu.z, wu.w);
            const v2i32 x0a = u2_to_v2i32(x0.x, x0.y);
            const v2i32 x0b = u2_to_v2i32(x0.z, x0.w);
            const v2i32 x1a = u2_to_v2i32(x1.x, x1.y);
            const v2i32 x1b = u2_to_v2i32(x1.z, x1.w);
            bg0 = wmma_fp8(wga, x0a, bg0);
            bg1 = wmma_fp8(wga, x1a, bg1);
            bu0 = wmma_fp8(wua, x0a, bu0);
            bu1 = wmma_fp8(wua, x1a, bu1);
            bg0 = wmma_fp8(wgb, x0b, bg0);
            bg1 = wmma_fp8(wgb, x1b, bg1);
            bu0 = wmma_fp8(wub, x0b, bu0);
            bu1 = wmma_fp8(wub, x1b, bu1);
        }
        const float wsg = gsr[kb];
        const float wsu = usr[kb];
        const float xs0 = s_xs[l16];
        const float xs1 = s_xs[16u + l16];
        ag0 += bg0 * (wsg * xs0);
        ag1 += bg1 * (wsg * xs1);
        au0 += bu0 * (wsu * xs0);
        au1 += bu1 * (wsu * xs1);
        q4_lds_barrier();
    }
    const bool     ok0  = l16 < rows;
    const bool     ok1  = (16u + l16) < rows;
    const uint32_t ncol = nw0 + h * 8u;
    if (ok0) store_mid8(mid + uint64_t(s_pair[l16]) * inter + ncol, ag0, au0);
    if (ok1) store_mid8(mid + uint64_t(s_pair[16u + l16]) * inter + ncol, ag1, au1);
}

template <uint32_t kNSubs>
__global__ __launch_bounds__(256) void k_moe_down_fp8_wmma(
    const uint16_t* __restrict__ mid, const uint32_t* __restrict__ cnt,
    const uint32_t* __restrict__ offs, const uint32_t* __restrict__ sorted, const uint2* __restrict__ tiles,
    const uint32_t* __restrict__ scal, const uint8_t* __restrict__ dw, const float* __restrict__ ds,
    float* __restrict__ part, uint32_t hidden, uint32_t inter) {
    __shared__ __attribute__((aligned(16))) uint8_t s_mid[kBM * kXFp8Stride];
    __shared__ float    s_ms[kBM];
    __shared__ uint32_t s_pair[kBM];

    const uint32_t tile = blockIdx.y;
    if (tile >= scal[1]) return;  // block-uniform, before any barrier
    const uint32_t n0 = blockIdx.x * (kBN * kNSubs);
    if (n0 >= hidden) return;
    const uint2    tl   = tiles[tile];
    const uint32_t e    = tl.x;
    const uint32_t m0   = tl.y;
    const uint32_t rows = min(cnt[e] - m0, kBM);
    const uint32_t tid  = threadIdx.x;
    if (tid < kBM) {
        s_pair[tid] = sorted[offs[e] + m0 + (tid < rows ? tid : 0u)];
    }
    q4_lds_barrier();

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t l16  = lane & 15u;
    const uint32_t h    = lane >> 4;
    const uint32_t ib_n = inter / kQ4Fp8Block;

    const uint32_t srow_r = tid >> 3;
    const uint32_t ssub   = tid & 7u;
    const uint32_t sc0    = ssub * 16u;
    const uint16_t* mrow  = (srow_r < rows) ? (mid + uint64_t(s_pair[srow_r]) * inter + sc0) : nullptr;

    const uint8_t* wp[kNSubs];
    const float*   wsr[kNSubs];
#pragma unroll
    for (uint32_t s = 0u; s < kNSubs; ++s) {
        const uint32_t nws = n0 + s * kBN + wave * 16u;
        wp[s]  = dw + (uint64_t(e) * hidden + nws + l16) * inter + h * 16u;
        wsr[s] = ds + (uint64_t(e) * (hidden / kQ4Fp8Block) + (nws / kQ4Fp8Block)) * ib_n;
    }

    const v8f32 z = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32 a0[kNSubs];
    v8f32 a1[kNSubs];
#pragma unroll
    for (uint32_t s = 0u; s < kNSubs; ++s) {
        a0[s] = z;
        a1[s] = z;
    }
    for (uint32_t ib = 0u; ib < ib_n; ++ib) {
        const uint4 mv0 = mrow ? *reinterpret_cast<const uint4*>(mrow + ib * kQ4Fp8Block) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 mv1 = mrow ? *reinterpret_cast<const uint4*>(mrow + ib * kQ4Fp8Block + 8u) : make_uint4(0u, 0u, 0u, 0u);
        stage_bf16_to_fp8_k128(mv0, mv1, &s_mid[srow_r * kXFp8Stride], &s_ms[srow_r], ssub, sc0);
        q4_lds_barrier();

        v8f32 b0[kNSubs];
        v8f32 b1[kNSubs];
#pragma unroll
        for (uint32_t s = 0u; s < kNSubs; ++s) {
            b0[s] = z;
            b1[s] = z;
        }
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t ko = ib * kQ4Fp8Block + j * 32u;
            const uint32_t lo = j * 32u + h * 16u;
            const uint4 x0 = *reinterpret_cast<const uint4*>(&s_mid[l16 * kXFp8Stride + lo]);
            const uint4 x1 = *reinterpret_cast<const uint4*>(&s_mid[(16u + l16) * kXFp8Stride + lo]);
            const v2i32 x0a = u2_to_v2i32(x0.x, x0.y);
            const v2i32 x0b = u2_to_v2i32(x0.z, x0.w);
            const v2i32 x1a = u2_to_v2i32(x1.x, x1.y);
            const v2i32 x1b = u2_to_v2i32(x1.z, x1.w);
#pragma unroll
            for (uint32_t s = 0u; s < kNSubs; ++s) {
                const uint4 w4 = *reinterpret_cast<const uint4*>(wp[s] + ko);
                const v2i32 wa = u2_to_v2i32(w4.x, w4.y);
                const v2i32 wb = u2_to_v2i32(w4.z, w4.w);
                b0[s] = wmma_fp8(wa, x0a, b0[s]);
                b1[s] = wmma_fp8(wa, x1a, b1[s]);
                b0[s] = wmma_fp8(wb, x0b, b0[s]);
                b1[s] = wmma_fp8(wb, x1b, b1[s]);
            }
        }
        const float ms0 = s_ms[l16];
        const float ms1 = s_ms[16u + l16];
#pragma unroll
        for (uint32_t s = 0u; s < kNSubs; ++s) {
            const float ws = wsr[s][ib];
            a0[s] += b0[s] * (ws * ms0);
            a1[s] += b1[s] * (ws * ms1);
        }
        q4_lds_barrier();
    }
    const bool ok0 = l16 < rows;
    const bool ok1 = (16u + l16) < rows;
#pragma unroll
    for (uint32_t s = 0u; s < kNSubs; ++s) {
        const uint32_t ncol = n0 + s * kBN + wave * 16u + h * 8u;
        if (ok0) store_part8(part + uint64_t(s_pair[l16]) * hidden + ncol, a0[s]);
        if (ok1) store_part8(part + uint64_t(s_pair[16u + l16]) * hidden + ncol, a1[s]);
    }
}

Status hip_err(hipError_t err, const char* op) {
    if (err == hipSuccess) return Status::Ok();
    const char* name = hipGetErrorName(err);
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::BackendError,
                       std::string(op) + " failed: " + (name ? name : "unknown"));
}

// ---------------------------------------------------------------------------------------------------------
// Split-K=4 BF16-WMMA Shared Expert (`T in [9, 16]`, `H == 2048`, `I in {256, 512}`).
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kShSplits = 4u;

__global__ __launch_bounds__(256) void k_shared_gate_up_wmma_p1(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ gw, const uint16_t* __restrict__ uw,
    float* __restrict__ partial_g, float* __restrict__ partial_u, uint32_t tokens, uint32_t hidden, uint32_t inter) {
    const uint32_t n0    = blockIdx.x * 16u;
    const uint32_t split = blockIdx.y;
    if (n0 >= inter || split >= kShSplits) return;

    union ShGuLds {
        uint4 x[16][16];        // 4 KiB
        float red[8][16][16];   // 8 KiB
    };
    __shared__ ShGuLds sh;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wid    = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t h_hlf  = lane >> 4;
    const uint32_t tm     = tid >> 4;
    const uint32_t c8     = tid & 15u;
    const uint32_t sliceK = hidden / kShSplits;  // 512
    const uint32_t k0_sp  = split * sliceK;
    const v8f32    z      = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32          ag     = z;
    v8f32          au     = z;

    for (uint32_t kc = 0u; kc < sliceK; kc += 128u) {
        const uint32_t k_cur = k0_sp + kc;
        sh.x[tm][c8 ^ tm] = (tm < tokens) ? *reinterpret_cast<const uint4*>(x + uint64_t(tm) * hidden + k_cur + c8 * 8u)
                                          : make_uint4(0u, 0u, 0u, 0u);
        q4_lds_barrier();

        const uint64_t w_off = uint64_t(n0 + l_idx) * hidden + k_cur + wid * 16u + h_hlf * 8u;
        const v8bf16   wg    = u4_to_v8bf16(*reinterpret_cast<const uint4*>(gw + w_off));
        const v8bf16   wu    = u4_to_v8bf16(*reinterpret_cast<const uint4*>(uw + w_off));
        const v8bf16   xf    = u4_to_v8bf16(sh.x[l_idx][(wid * 2u + h_hlf) ^ l_idx]);
        ag = wmma_bf16(wg, xf, ag);
        au = wmma_bf16(wu, xf, au);
        q4_lds_barrier();
    }

#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) sh.red[wid][l_idx][h_hlf * 8u + j] = ag[j];
    q4_lds_barrier();
    if (tid < tokens * 16u) {
        const uint32_t t = tid >> 4;
        const uint32_t r = tid & 15u;
        float          s = sh.red[0][t][r];
#pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) s += sh.red[w][t][r];
        partial_g[(uint64_t(split) * tokens + t) * inter + n0 + r] = s;
    }
    q4_lds_barrier();

#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) sh.red[wid][l_idx][h_hlf * 8u + j] = au[j];
    q4_lds_barrier();
    if (tid < tokens * 16u) {
        const uint32_t t = tid >> 4;
        const uint32_t r = tid & 15u;
        float          s = sh.red[0][t][r];
#pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) s += sh.red[w][t][r];
        partial_u[(uint64_t(split) * tokens + t) * inter + n0 + r] = s;
    }
}

__global__ __launch_bounds__(256) void k_shared_gate_up_wmma_p2(
    const float* __restrict__ partial_g, const float* __restrict__ partial_u, const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ gate_inp, uint16_t* __restrict__ mid, float* __restrict__ sgate, uint32_t tokens,
    uint32_t hidden, uint32_t inter) {
    const uint32_t n_tiles = inter >> 4;
    const uint32_t b       = blockIdx.x;
    const uint32_t tid     = threadIdx.x;
    if (b < n_tiles) {
        if (tid < tokens * 16u) {
            const uint32_t t      = tid >> 4;
            const uint32_t r      = b * 16u + (tid & 15u);
            const uint64_t stride = uint64_t(tokens) * inter;
            const uint64_t off    = uint64_t(t) * inter + r;
            float          g      = partial_g[off];
            float          u      = partial_u[off];
#pragma unroll
            for (uint32_t sp = 1u; sp < kShSplits; ++sp) {
                g += partial_g[uint64_t(sp) * stride + off];
                u += partial_u[uint64_t(sp) * stride + off];
            }
            mid[off] = f2bf_rne(silu_f(g) * u);
        }
        return;
    }
    if (b == n_tiles) {
        const uint32_t wid  = tid >> 5;
        const uint32_t lane = tid & 31u;
        const uint32_t k8   = hidden >> 3;
        for (uint32_t t = wid; t < tokens; t += 8u) {
            const uint16_t* xr = x + uint64_t(t) * hidden;
            float           a  = 0.0f;
            for (uint32_t c = lane; c < k8; c += 32u) {
                const uint4 g4 = *reinterpret_cast<const uint4*>(gate_inp + uint64_t(c) * 8u);
                const uint4 x4 = *reinterpret_cast<const uint4*>(xr + uint64_t(c) * 8u);
                float4      g0, g1, x0, x1;
                kernels::bf_unpack8_f4(g4, g0, g1);
                kernels::bf_unpack8_f4(x4, x0, x1);
                a += kernels::bf_dot8_f4(g0, g1, x0, x1);
            }
            a = kernels::wave32_sum(a);
            if (lane == 0u) sgate[t] = 1.0f / (1.0f + expf(-a));
        }
    }
}

template <bool kOutBf16>
__global__ __launch_bounds__(256) void k_shared_down_combine_wmma(
    const uint16_t* __restrict__ mid, const float* __restrict__ sgate, const uint16_t* __restrict__ dw,
    const float* routed, void* out, uint32_t tokens, uint32_t hidden, uint32_t inter) {
    const uint32_t n0 = blockIdx.x * 32u;
    if (n0 >= hidden) return;

    union ShDownLds {
        uint4 m[16][64];          // 16 KiB
        float red[2][4][16][16];  // 8 KiB, aliases m
    };
    __shared__ ShDownLds sh;

    const uint32_t tid   = threadIdx.x;
    const uint32_t wid   = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t l_idx = lane & 15u;
    const uint32_t h_hlf = lane >> 4;
    const uint32_t nc8   = inter >> 3;

    for (uint32_t tm = wid; tm < 16u; tm += 8u) {
        const uint16_t* mr = (tm < tokens) ? (mid + uint64_t(tm) * inter) : nullptr;
        for (uint32_t c8 = lane; c8 < nc8; c8 += 32u) {
            sh.m[tm][c8 ^ tm] = (mr != nullptr) ? *reinterpret_cast<const uint4*>(mr + c8 * 8u)
                                                : make_uint4(0u, 0u, 0u, 0u);
        }
    }
    q4_lds_barrier();

    const uint32_t c16     = wid >> 2;  // 0..1 -> 16 cols each (32 cols total)
    const uint32_t ks      = wid & 3u;  // 0..3 -> 4 K-splits of inter/4
    const uint32_t k_slice = inter >> 2;
    const uint32_t k0      = ks * k_slice;
    const uint64_t dw_row  = uint64_t(n0 + c16 * 16u + l_idx) * inter;
    v8f32          acc     = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t k = k0; k < k0 + k_slice; k += 16u) {
        const v8bf16 wf = u4_to_v8bf16(*reinterpret_cast<const uint4*>(dw + dw_row + k + h_hlf * 8u));
        const v8bf16 mf = u4_to_v8bf16(sh.m[l_idx][((k >> 3) + h_hlf) ^ l_idx]);
        acc = wmma_bf16(wf, mf, acc);
    }
    q4_lds_barrier();

#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) sh.red[c16][ks][l_idx][h_hlf * 8u + j] = acc[j];
    q4_lds_barrier();

    for (uint32_t e = tid; e < tokens * 32u; e += 256u) {
        const uint32_t t    = e >> 5;
        const uint32_t col  = e & 31u;
        const uint32_t tc16 = col >> 4;
        const uint32_t tr   = col & 15u;
        const float    sum  = sh.red[tc16][0][t][tr] + sh.red[tc16][1][t][tr] + sh.red[tc16][2][t][tr] +
                              sh.red[tc16][3][t][tr];
        const uint64_t o    = uint64_t(t) * hidden + n0 + col;
        const float    rval = (routed != nullptr) ? routed[o] : 0.0f;
        const float    v    = rval + sgate[t] * sum;
        if constexpr (kOutBf16) static_cast<uint16_t*>(out)[o] = f2bf_rne(v);
        else                    static_cast<float*>(out)[o] = v;
    }
}

} // namespace

namespace detail {

static bool moe_use_fp8_wmma() {
    static const bool kUseFp8Wmma = []() {
        const char* v = std::getenv("MAGNETO_Q4_MOE_FP8_WMMA");
        return v != nullptr && v[0] == '1';
    }();
    return kUseFp8Wmma;
}

// Only the default BF16 BM=32 WMMA path (tokens > 16) can emit BF16 `part`.
bool moe_class_f_part_bf16_supported(uint32_t tokens) { return !moe_use_fp8_wmma() && tokens > 16u; }

Status moe_class_f_run(const MoeClassFArgs& a) {
    const bool kUseFp8Wmma = moe_use_fp8_wmma();
    if (a.part_bf16 && !moe_class_f_part_bf16_supported(a.tokens)) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "qwen4_moe_fp8_wmma: BF16 part requires the BF16 BM=32 WMMA path (tokens > 16)");
    }
    const auto st = static_cast<hipStream_t>(a.stream);
    const uint64_t pairs = uint64_t(a.tokens) * a.topk;
    if (pairs == 0u) return Status::Ok();
    constexpr uint32_t kWpb = 8u;  // waves per block (256 threads)
    const uint32_t H = a.hidden, I = a.inter;
    const uint32_t max_tiles = moe_max_tiles(pairs, a.num_experts);

    if (!kUseFp8Wmma) {
        // Default BF16 WMMA (exact BF16 activations: passes G1-Q tiny 1.574e-3 & 35B KL21 ~0.0132)
        if (a.tokens <= 16u) {
            {
                const uint32_t gx = I / kBN;
                const uint32_t gy = moe_grid_avoid_stall(gx, max_tiles, kWpb);
                hipLaunchKernelGGL(k_moe_gate_up_wmma_bm16, dim3(gx, gy), dim3(256), 0, st, a.x, a.cnt, a.offs,
                                   a.sorted, static_cast<const uint2*>(a.tiles), a.scal, a.gate_w, a.gate_s, a.up_w,
                                   a.up_s, a.mid, H, I, a.topk);
            }
            if ((H % (2u * kBN)) == 0u) {
                const uint32_t gx = H / (2u * kBN);
                const uint32_t gy = moe_grid_avoid_stall(gx, max_tiles, kWpb);
                hipLaunchKernelGGL((k_moe_down_wmma_bm16<2u>), dim3(gx, gy), dim3(256), 0, st,
                                   static_cast<const uint16_t*>(a.mid), a.cnt, a.offs, a.sorted,
                                   static_cast<const uint2*>(a.tiles), a.scal, a.down_w, a.down_s, a.part, H, I);
            } else {
                const uint32_t gx = H / kBN;
                const uint32_t gy = moe_grid_avoid_stall(gx, max_tiles, kWpb);
                hipLaunchKernelGGL((k_moe_down_wmma_bm16<1u>), dim3(gx, gy), dim3(256), 0, st,
                                   static_cast<const uint16_t*>(a.mid), a.cnt, a.offs, a.sorted,
                                   static_cast<const uint2*>(a.tiles), a.scal, a.down_w, a.down_s, a.part, H, I);
            }
            return hip_err(hipGetLastError(), "moe_class_f_run(bf16_bm16)");
        }
        {
            const uint32_t gx = I / kBN;
            const uint32_t gy = moe_grid_avoid_stall(gx, max_tiles, kWpb);
            hipLaunchKernelGGL(k_moe_gate_up_wmma, dim3(gx, gy), dim3(256), 0, st, a.x, a.cnt, a.offs, a.sorted,
                               static_cast<const uint2*>(a.tiles), a.scal, a.gate_w, a.gate_s, a.up_w, a.up_s, a.mid, H, I,
                               a.topk);
        }
#define Q4_MOE_DOWN_WMMA(NS, PB)                                                                                    \
    hipLaunchKernelGGL((k_moe_down_wmma<NS, PB>), dim3(gx, gy), dim3(256), 0, st, static_cast<const uint16_t*>(a.mid), \
                       a.cnt, a.offs, a.sorted, static_cast<const uint2*>(a.tiles), a.scal, a.down_w, a.down_s,       \
                       a.part, H, I)
        if ((H % (2u * kBN)) == 0u) {
            const uint32_t gx = H / (2u * kBN);
            const uint32_t gy = moe_grid_avoid_stall(gx, max_tiles, kWpb);
            if (a.part_bf16) Q4_MOE_DOWN_WMMA(2u, true);
            else             Q4_MOE_DOWN_WMMA(2u, false);
        } else {
            const uint32_t gx = H / kBN;
            const uint32_t gy = moe_grid_avoid_stall(gx, max_tiles, kWpb);
            if (a.part_bf16) Q4_MOE_DOWN_WMMA(1u, true);
            else             Q4_MOE_DOWN_WMMA(1u, false);
        }
#undef Q4_MOE_DOWN_WMMA
        return hip_err(hipGetLastError(), "moe_class_f_run(bf16)");
    }

    // Opt-in native gfx1201 FP8 WMMA (`MAGNETO_Q4_MOE_FP8_WMMA=1`)
    {
        const uint32_t gx = I / kBN;
        const uint32_t gy = moe_grid_avoid_stall(gx, max_tiles, kWpb);
        hipLaunchKernelGGL(k_moe_gate_up_fp8_wmma, dim3(gx, gy), dim3(256), 0, st, a.x, a.cnt, a.offs, a.sorted,
                           static_cast<const uint2*>(a.tiles), a.scal, a.gate_w, a.gate_s, a.up_w, a.up_s, a.mid, H, I,
                           a.topk);
    }
    if ((H % (2u * kBN)) == 0u) {
        const uint32_t gx = H / (2u * kBN);
        const uint32_t gy = moe_grid_avoid_stall(gx, max_tiles, kWpb);
        hipLaunchKernelGGL((k_moe_down_fp8_wmma<2u>), dim3(gx, gy), dim3(256), 0, st, static_cast<const uint16_t*>(a.mid),
                           a.cnt, a.offs, a.sorted, static_cast<const uint2*>(a.tiles), a.scal, a.down_w, a.down_s,
                           a.part, H, I);
    } else {
        const uint32_t gx = H / kBN;
        const uint32_t gy = moe_grid_avoid_stall(gx, max_tiles, kWpb);
        hipLaunchKernelGGL((k_moe_down_fp8_wmma<1u>), dim3(gx, gy), dim3(256), 0, st, static_cast<const uint16_t*>(a.mid),
                           a.cnt, a.offs, a.sorted, static_cast<const uint2*>(a.tiles), a.scal, a.down_w, a.down_s,
                           a.part, H, I);
    }
    return hip_err(hipGetLastError(), "moe_class_f_run(fp8)");
}

Status moe_shared_wmma_bm16_run(const MoeSharedWmmaArgs& a) {
    const auto st = static_cast<hipStream_t>(a.stream);
    if (a.tokens == 0u) return Status::Ok();
    const uint32_t n_tiles = a.inter >> 4;
    hipLaunchKernelGGL(k_shared_gate_up_wmma_p1, dim3(n_tiles, kShSplits), dim3(256), 0, st, a.x, a.gate_w, a.up_w,
                       a.part_g, a.part_u, a.tokens, a.hidden, a.inter);
    Status s = hip_err(hipGetLastError(), "moe_shared_wmma_bm16_run(p1)");
    if (!s.ok()) return s;
    hipLaunchKernelGGL(k_shared_gate_up_wmma_p2, dim3(n_tiles + 1u), dim3(256), 0, st, a.part_g, a.part_u, a.x,
                       a.gate_inp, a.mid, a.sgate, a.tokens, a.hidden, a.inter);
    s = hip_err(hipGetLastError(), "moe_shared_wmma_bm16_run(p2)");
    if (!s.ok()) return s;
    const uint32_t gx_d = a.hidden >> 5;
    if (a.out_bf16) {
        hipLaunchKernelGGL((k_shared_down_combine_wmma<true>), dim3(gx_d), dim3(256), 0, st, a.mid, a.sgate, a.down_w,
                           a.routed, a.out, a.tokens, a.hidden, a.inter);
    } else {
        hipLaunchKernelGGL((k_shared_down_combine_wmma<false>), dim3(gx_d), dim3(256), 0, st, a.mid, a.sgate, a.down_w,
                           a.routed, a.out, a.tokens, a.hidden, a.inter);
    }
    return hip_err(hipGetLastError(), "moe_shared_wmma_bm16_run(down)");
}

constexpr uint32_t kLinBm16SkSplits = 4u;

template <bool kOutF32>
__global__ __launch_bounds__(256) void k_q4_linear_bf16_wmma_bm16(const uint16_t* __restrict__ x,
                                                                  const uint16_t* __restrict__ w, void* __restrict__ y,
                                                                  uint32_t m, uint32_t n, uint32_t k) {
    const uint32_t n0 = blockIdx.x * 32u;
    if (n0 >= n) return;

    union LinBm16Lds {
        uint4 x[2][16][16];      // 8 KiB double-buffered BK=128 tile
        float red[2][4][16][16]; // 8 KiB aliases x
    };
    __shared__ LinBm16Lds sh;

    const uint32_t tid   = threadIdx.x;
    const uint32_t wid   = tid >> 5;
    const uint32_t c16   = wid >> 2;  // 0..1 -> 16 output cols each
    const uint32_t ks    = wid & 3u;  // 0..3 -> 4 K-splits of BK=128
    const uint32_t lane  = tid & 31u;
    const uint32_t l_idx = lane & 15u;
    const uint32_t h_hlf = lane >> 4;
    const uint32_t tm    = tid >> 4;
    const uint32_t c8    = tid & 15u;
    const uint64_t w_row = uint64_t(n0 + c16 * 16u + l_idx) * k;

    sh.x[0][tm][c8 ^ tm] = (tm < m) ? *reinterpret_cast<const uint4*>(x + uint64_t(tm) * k + c8 * 8u)
                                    : make_uint4(0u, 0u, 0u, 0u);
    q4_lds_barrier();

    v8f32    acc = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t buf = 0u;
    for (uint32_t kc = 0u; kc < k; kc += 128u) {
        const bool has_next = (kc + 128u) < k;
        uint4      x_nxt    = make_uint4(0u, 0u, 0u, 0u);
        if (has_next && tm < m) {
            x_nxt = *reinterpret_cast<const uint4*>(x + uint64_t(tm) * k + kc + 128u + c8 * 8u);
        }
#pragma unroll
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t k_off = kc + ks * 32u + sub * 16u;
            const v8bf16   wf    = u4_to_v8bf16(*reinterpret_cast<const uint4*>(w + w_row + k_off + h_hlf * 8u));
            const v8bf16   xf    = u4_to_v8bf16(sh.x[buf][l_idx][(ks * 4u + sub * 2u + h_hlf) ^ l_idx]);
            acc = wmma_bf16(wf, xf, acc);
        }
        if (has_next) {
            sh.x[buf ^ 1u][tm][c8 ^ tm] = x_nxt;
            buf ^= 1u;
        }
        q4_lds_barrier();
    }

#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) sh.red[c16][ks][l_idx][h_hlf * 8u + j] = acc[j];
    q4_lds_barrier();

    for (uint32_t e = tid; e < m * 32u; e += 256u) {
        const uint32_t t    = e >> 5;
        const uint32_t col  = e & 31u;
        const uint32_t tc16 = col >> 4;
        const uint32_t tr   = col & 15u;
        const float    sum  = sh.red[tc16][0][t][tr] + sh.red[tc16][1][t][tr] + sh.red[tc16][2][t][tr] +
                              sh.red[tc16][3][t][tr];
        const uint64_t o    = uint64_t(t) * n + n0 + col;
        if constexpr (kOutF32) static_cast<float*>(y)[o] = sum;
        else                   static_cast<uint16_t*>(y)[o] = f2bf_rne(sum);
    }
}

__global__ __launch_bounds__(256) void k_q4_linear_bf16_wmma_bm16_sk_p1(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, float* __restrict__ partial, uint32_t m,
    uint32_t n, uint32_t k) {
    const uint32_t n0    = blockIdx.x * 16u;
    const uint32_t split = blockIdx.y;
    if (n0 >= n || split >= kLinBm16SkSplits) return;

    union LinSkP1Lds {
        uint4 x[2][16][16];    // 8 KiB
        float red[8][16][16];  // 8 KiB aliases x
    };
    __shared__ LinSkP1Lds sh;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wid    = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t h_hlf  = lane >> 4;
    const uint32_t tm     = tid >> 4;
    const uint32_t c8     = tid & 15u;
    const uint32_t sliceK = k / kLinBm16SkSplits;
    const uint32_t k0_sp  = split * sliceK;
    const uint64_t w_row  = uint64_t(n0 + l_idx) * k;

    sh.x[0][tm][c8 ^ tm] = (tm < m) ? *reinterpret_cast<const uint4*>(x + uint64_t(tm) * k + k0_sp + c8 * 8u)
                                    : make_uint4(0u, 0u, 0u, 0u);
    q4_lds_barrier();

    v8f32    acc = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t buf = 0u;
    for (uint32_t kc = 0u; kc < sliceK; kc += 128u) {
        const uint32_t k_cur    = k0_sp + kc;
        const bool     has_next = (kc + 128u) < sliceK;
        uint4          x_nxt    = make_uint4(0u, 0u, 0u, 0u);
        if (has_next && tm < m) {
            x_nxt = *reinterpret_cast<const uint4*>(x + uint64_t(tm) * k + k_cur + 128u + c8 * 8u);
        }
        const v8bf16 wf = u4_to_v8bf16(*reinterpret_cast<const uint4*>(w + w_row + k_cur + wid * 16u + h_hlf * 8u));
        const v8bf16 xf = u4_to_v8bf16(sh.x[buf][l_idx][(wid * 2u + h_hlf) ^ l_idx]);
        acc = wmma_bf16(wf, xf, acc);
        if (has_next) {
            sh.x[buf ^ 1u][tm][c8 ^ tm] = x_nxt;
            buf ^= 1u;
        }
        q4_lds_barrier();
    }

#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) sh.red[wid][l_idx][h_hlf * 8u + j] = acc[j];
    q4_lds_barrier();

    if (tid < m * 16u) {
        const uint32_t t = tid >> 4;
        const uint32_t r = tid & 15u;
        float          s = sh.red[0][t][r];
#pragma unroll
        for (uint32_t widx = 1u; widx < 8u; ++widx) s += sh.red[widx][t][r];
        partial[(uint64_t(split) * m + t) * n + n0 + r] = s;
    }
}

template <bool kOutF32>
__global__ __launch_bounds__(256) void k_q4_linear_bf16_wmma_bm16_sk_p2(const float* __restrict__ partial,
                                                                        void* __restrict__ y, uint32_t m, uint32_t n) {
    const uint32_t n0  = blockIdx.x * 16u;
    const uint32_t tid = threadIdx.x;
    if (n0 >= n || tid >= m * 16u) return;
    const uint32_t t      = tid >> 4;
    const uint32_t r      = n0 + (tid & 15u);
    const uint64_t stride = uint64_t(m) * n;
    const uint64_t off    = uint64_t(t) * n + r;
    float          s      = partial[off];
#pragma unroll
    for (uint32_t sp = 1u; sp < kLinBm16SkSplits; ++sp) s += partial[uint64_t(sp) * stride + off];
    if constexpr (kOutF32) static_cast<float*>(y)[off] = s;
    else                   static_cast<uint16_t*>(y)[off] = f2bf_rne(s);
}

} // namespace detail

Status launch_q4_linear_bf16_wmma_bm16(HipStream& stream, const DeviceView& x, const DeviceView& w,
                                       const DeviceView& y, const DeviceView& workspace, uint32_t m, uint32_t n,
                                       uint32_t k, bool f32_out) {
    if (m == 0u || m > 16u || n == 0u || n > 4096u || k == 0u || (k & 127u) != 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_q4_linear_bf16_wmma_bm16: unsupported shape");
    }
    const uint64_t ob = f32_out ? 4u : 2u;
    if (x.size < uint64_t(m) * k * 2u || w.size < uint64_t(n) * k * 2u || y.size < uint64_t(m) * n * ob) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_q4_linear_bf16_wmma_bm16: views too small");
    }
    if (((reinterpret_cast<uintptr_t>(x.dev_ptr) | reinterpret_cast<uintptr_t>(w.dev_ptr) |
          reinterpret_cast<uintptr_t>(y.dev_ptr)) &
         15u) != 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_q4_linear_bf16_wmma_bm16: 16B alignment required");
    }
    const auto st = static_cast<hipStream_t>(stream.native_handle());
    if (n >= 1024u) {
        if ((n & 31u) != 0u) {
            return Status::Err(ErrorCode::InvalidArgument, "launch_q4_linear_bf16_wmma_bm16: N must be mult of 32");
        }
        const uint32_t gx = n >> 5;
        if (f32_out) {
            hipLaunchKernelGGL((detail::k_q4_linear_bf16_wmma_bm16<true>), dim3(gx), dim3(256), 0, st,
                               static_cast<const uint16_t*>(x.dev_ptr), static_cast<const uint16_t*>(w.dev_ptr),
                               y.dev_ptr, m, n, k);
        } else {
            hipLaunchKernelGGL((detail::k_q4_linear_bf16_wmma_bm16<false>), dim3(gx), dim3(256), 0, st,
                               static_cast<const uint16_t*>(x.dev_ptr), static_cast<const uint16_t*>(w.dev_ptr),
                               y.dev_ptr, m, n, k);
        }
        return hip_err(hipGetLastError(), "launch_q4_linear_bf16_wmma_bm16");
    }
    if ((n & 15u) != 0u || (k & 511u) != 0u) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "launch_q4_linear_bf16_wmma_bm16: split-K path requires N%16==0 and K%512==0");
    }
    if (!workspace.valid() || workspace.size < uint64_t(detail::kLinBm16SkSplits) * m * n * sizeof(float)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_q4_linear_bf16_wmma_bm16: workspace too small");
    }
    const uint32_t gx   = n >> 4;
    auto* const    part = static_cast<float*>(workspace.dev_ptr);
    hipLaunchKernelGGL(detail::k_q4_linear_bf16_wmma_bm16_sk_p1, dim3(gx, detail::kLinBm16SkSplits), dim3(256), 0, st,
                       static_cast<const uint16_t*>(x.dev_ptr), static_cast<const uint16_t*>(w.dev_ptr), part, m, n, k);
    Status s = hip_err(hipGetLastError(), "launch_q4_linear_bf16_wmma_bm16(sk_p1)");
    if (!s.ok()) return s;
    if (f32_out) {
        hipLaunchKernelGGL((detail::k_q4_linear_bf16_wmma_bm16_sk_p2<true>), dim3(gx), dim3(256), 0, st, part, y.dev_ptr,
                           m, n);
    } else {
        hipLaunchKernelGGL((detail::k_q4_linear_bf16_wmma_bm16_sk_p2<false>), dim3(gx), dim3(256), 0, st, part,
                           y.dev_ptr, m, n);
    }
    return hip_err(hipGetLastError(), "launch_q4_linear_bf16_wmma_bm16(sk_p2)");
}

} // namespace magneto::qwen4
