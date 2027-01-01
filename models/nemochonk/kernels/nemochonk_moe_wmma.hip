// models/nemochonk/kernels/nemochonk_moe_wmma.hip -- NemoChonk grouped-expert MXFP4 MoE prefill (fast-math TU:
// `*_wmma*.hip`, cmake/HipR9700.cmake). Contract: launch_mxfp4_moe_forward_grouped (nemochonk_dsa_moe.hpp); glue:
// nemochonk_moe_internal.hpp.
//
// Tiles = (expert e, 32 consecutive pairs of e in the expert-sorted pair list), built on device. Per tile and per
// 128-column output block (8 waves x 16 rows):
//   stage 1: inter[p, n] = clamped_relu2( sum_k W1[e][n][k] * x[t_p][k] )        (K = k_in,    N = n_inter)
//   stage 2: part[p, j]  = sum_n W2[e][j][n] * inter[p][n]                      (K = n_inter, N = k_in)
// as `v_wmma_f32_16x16x16_bf16` (FP32 accumulate) with A = weights, B = activations. The weights are read ONCE per
// tile (instead of once per pair) and dequantized in registers: E2M1 (<= 2 significant bits) x UE8M0 scale (a power of
// two) is EXACT in BF16 (scale folded, no per-block FP32 rescale). Stage-2 activations are the F32 stage-1 rows split
// into hi = bf16_rne(x) and lo = bf16_rne(x - hi) (x - hi is exact): two WMMAs per weight fragment keep ~16 mantissa
// bits of the F32 intermediate.
//
// WMMA operand layout (gfx12 wave32, the qwen4_moe_fp8_wmma.hip convention): lane l (row l & 15, half h = l >> 4)
// supplies 8 K-elements per 16x16x16 step; any K permutation shared by A and B is exact, so in each 128-K slice lane
// half h owns K-elements [64 h, 64 h + 64) = 2 uint4 of packed weights (two whole MXFP4 blocks, one scale byte each)
// and step s (0..7) uses elements [64 h + 8 s, + 8). Accumulator acc[v] of lane l = D[row 8 h + v][col l & 15], i.e.
// output row n = n0 + 16 wave + 8 h + v, activation row m = l & 15 (+ 16 for the second M-subtile).
// Pipeline: the 32 x 128 activation slice is double-buffered in LDS; the next slice's activations, weights and scales
// are loaded into registers at the top of a step and written to the other stage before ONE LDS barrier.
//
// FP8 variant (launch_mxfp4_moe_forward_grouped_fp8, k_nc_moe_fp8<stage>): native RDNA 4 383 TF
// `v_wmma_f32_16x16x16_fp8_fp8` (gfx12 `v2i32` fragments, the qwen4_moe_fp8_wmma.hip lane layout) with
//   * weights: E2M1 nibbles -> EXACT E4M3FN bytes by one v_perm_b32 + sign OR per 4 nibbles (no cvt_pk_f32_fp8, no
//     BF16); the largest byte is 0xCC (-6.0), so the E4M3FN NaN codes 0x7F / 0xFF can never be produced;
//   * activations: per (row, 32-K MXFP4 block) E4M3FN with scale = amax / 448 (stage 1: the BF16 x rows; stage 2: the
//     F32 clamped_relu2 rows in [0, clamp^2]) quantized while staging into LDS (1 B / element, half the BF16 LDS);
//   * one 32-K block = 2 FP8 WMMAs into a fresh `blk = 0`, then acc += blk * (sc_w * sc_x) in FP32. Every WMMA's 16
//     K-elements lie inside ONE MXFP4 block for both operands (lane half h owns elements [16 h, 16 h + 16) of block j:
//     one uint2 of packed weights, one uint4 of LDS activation bytes), unlike the BF16 layout above.
//   * Roles are swapped vs the BF16 kernels: A = activations, B = weights, so acc[v] of lane l = D[m = 8 h + v][n =
//     l & 15]: the weight scale is the lane's own row (one uint32 = 4 block scales per 128-K slice) and the 8 activation
//     scales of acc[0..7] are two broadcast float4 LDS reads per M-subtile and block.
//   * K order inside one 8-element WMMA fragment is {0, 2, 4, 6, 1, 3, 5, 7} (v_perm emits even / odd nibbles as two
//     words); the activation quantizer writes the same order, and a K permutation shared by A and B is exact.
//
// [NC-W6] k_nc_moe_fp8_w6<stage> (MAGNETO_NC_MOE_FP8_W6, default on; needs an output width that is a multiple of 256,
// else W4 runs): the same per-element math and accumulation order as k_nc_moe_fp8 (bit-identical outputs) with
//   * 16 waves x 16 = 256 output columns per block, so each activation slice is loaded, quantized and staged once per
//     256 columns instead of once per 128 (8 elements per thread);
//   * tiles with <= 16 pair rows skip the second M-subtile (its rows are never stored).
// The FP8 LDS layout is unchanged: stride 144 B = 36 dwords already gives the minimum 4 accesses per bank for the
// 32 lanes' 16 B fragment reads.

#include "nemochonk_moe_internal.hpp"
#include "nemochonk_trunk_w6_wmma.hpp"

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>

namespace magneto::nemochonk::detail {
namespace {

typedef float  v8f32 __attribute__((ext_vector_type(8)));
typedef float  v2f32 __attribute__((ext_vector_type(2)));
typedef __bf16 v8bf16 __attribute__((ext_vector_type(8)));
typedef int    v2i32 __attribute__((ext_vector_type(2)));

constexpr uint32_t kBM      = kNcMoeTileM;  // 32 pair rows per tile (2 WMMA M-subtiles)
constexpr uint32_t kBN      = 128u;         // output rows per block (8 waves x 16)
constexpr uint32_t kKB      = 128u;         // K slice per pipeline step (4 MXFP4 blocks)
constexpr uint32_t kXS      = kKB + 8u;     // padded BF16 LDS row stride
constexpr uint32_t kXS8     = kKB + 16u;    // padded FP8 LDS row stride (bytes, 16 B aligned)
constexpr uint32_t kMxBlk   = kKB / 32u;    // MXFP4 blocks per K slice (4)
constexpr uint32_t kThreads = 256u;
constexpr uint32_t kW6Threads = 512u;   // [NC-W6] 16 waves
constexpr uint32_t kW6BN      = 256u;   // output columns per W6 block (16 waves x 16)

__device__ __forceinline__ void nc_lds_barrier() {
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

[[maybe_unused]] __device__ __forceinline__ float nc_e2m1(uint32_t nib) {
    const uint32_t mag  = nib & 7u;
    const uint32_t bits = mag >= 2u ? ((mag + 252u) << 22) : (mag == 1u ? 0x3F000000u : 0u);
    return __builtin_bit_cast(float, bits | ((nib & 8u) << 28));
}

__device__ __forceinline__ float nc_ue8m0(uint32_t u8) { return __builtin_bit_cast(float, u8 << 23); }

// 8 packed E2M1 nibbles -> 8 exact F32 (see nemochonk_dsa_moe.hip: v_perm_b32 -> E4M3FN byte -> v_cvt_pk_f32_fp8).
__device__ __forceinline__ void nc_unpack8_e2m1(uint32_t w, float4& a, float4& b) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    const uint32_t fe  = __builtin_amdgcn_perm(0x4C484440u, 0x3C383000u, w & 0x07070707u) | ((w & 0x08080808u) << 4);
    const uint32_t wo  = w >> 4;
    const uint32_t fo  = __builtin_amdgcn_perm(0x4C484440u, 0x3C383000u, wo & 0x07070707u) | ((wo & 0x08080808u) << 4);
    const v2f32    e02 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(fe), false);
    const v2f32    e46 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(fe), true);
    const v2f32    o13 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(fo), false);
    const v2f32    o57 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(fo), true);
    a = make_float4(e02[0], o13[0], e02[1], o13[1]);
    b = make_float4(e46[0], o57[0], e46[1], o57[1]);
#else
    a = make_float4(nc_e2m1(w & 15u), nc_e2m1((w >> 4) & 15u), nc_e2m1((w >> 8) & 15u), nc_e2m1((w >> 12) & 15u));
    b = make_float4(nc_e2m1((w >> 16) & 15u), nc_e2m1((w >> 20) & 15u), nc_e2m1((w >> 24) & 15u), nc_e2m1(w >> 28));
#endif
}

// Two F32 whose low 16 bits are zero -> one packed BF16 pair (exact truncation).
__device__ __forceinline__ uint32_t nc_hi16x2(float lo, float hi) {
    return (__builtin_bit_cast(uint32_t, lo) >> 16) | (__builtin_bit_cast(uint32_t, hi) & 0xFFFF0000u);
}

// One packed word (8 E2M1 of one MXFP4 block) x its UE8M0 scale -> 8 exact BF16.
__device__ __forceinline__ v8bf16 nc_mx_word_bf16(uint32_t w, float sc) {
    float4 a, b;
    nc_unpack8_e2m1(w, a, b);
    uint4 u;
    u.x = nc_hi16x2(a.x * sc, a.y * sc);
    u.y = nc_hi16x2(a.z * sc, a.w * sc);
    u.z = nc_hi16x2(b.x * sc, b.y * sc);
    u.w = nc_hi16x2(b.z * sc, b.w * sc);
    return u4_to_v8bf16(u);
}

__device__ __forceinline__ uint32_t nc_bf16_rne(float f) {
    const uint32_t u = __builtin_bit_cast(uint32_t, f);
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

// 8 F32 -> hi = bf16_rne(x), lo = bf16_rne(x - hi) (x - hi exact).
__device__ __forceinline__ void nc_split8(const float4& p, const float4& q, uint4& hi, uint4& lo) {
    const float f[8] = {p.x, p.y, p.z, p.w, q.x, q.y, q.z, q.w};
    uint32_t    h[8], l[8];
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        h[i]           = nc_bf16_rne(f[i]);
        const float hf = __builtin_bit_cast(float, h[i] << 16);
        l[i]           = nc_bf16_rne(f[i] - hf);
    }
    hi = make_uint4(h[0] | (h[1] << 16), h[2] | (h[3] << 16), h[4] | (h[5] << 16), h[6] | (h[7] << 16));
    lo = make_uint4(l[0] | (l[1] << 16), l[2] | (l[3] << 16), l[4] | (l[5] << 16), l[6] | (l[7] << 16));
}

__device__ __forceinline__ float nc_clamped_relu2(float v, float c) {
    const float y = fmaxf(0.0f, c * tanhf(v / c));
    return y * y;
}

__device__ __forceinline__ uint4 ld_bf16_row(const uint16_t* p, uint32_t kb) {
    return p != nullptr ? *reinterpret_cast<const uint4*>(p + kb * kKB) : make_uint4(0u, 0u, 0u, 0u);
}

__device__ __forceinline__ void ld_f32_row(const float* p, uint32_t kb, float4& a, float4& b) {
    if (p != nullptr) {
        a = *reinterpret_cast<const float4*>(p + kb * kKB);
        b = *reinterpret_cast<const float4*>(p + kb * kKB + 4u);
    } else {
        a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        b = a;
    }
}

__device__ __forceinline__ uint32_t u4_word(const uint4& u, uint32_t i) {
    return i == 0u ? u.x : (i == 1u ? u.y : (i == 2u ? u.z : u.w));
}

// ---------------------------------------------------------------------------------------------------------------------
// Stage 1: grid (n_inter / 128, max_tiles).
// ---------------------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(kThreads) void k_nc_moe_g1(const uint16_t* __restrict__ x, const uint8_t* __restrict__ w1,
                                                        const uint8_t* __restrict__ s1, const uint32_t* __restrict__ cnt,
                                                        const uint32_t* __restrict__ offs,
                                                        const uint32_t* __restrict__ sorted,
                                                        const uint2* __restrict__ tiles,
                                                        const uint32_t* __restrict__ scal, float* __restrict__ inter,
                                                        uint32_t topk, uint32_t K1, uint32_t N1, float clamp_scale) {
    __shared__ __attribute__((aligned(16))) uint16_t s_x[2u][kBM * kXS];
    __shared__ uint32_t                              s_pair[kBM];

    const uint32_t tile = blockIdx.y;
    if (tile >= scal[1]) return;  // block-uniform, before any barrier
    const uint32_t n0 = blockIdx.x * kBN;
    if (n0 >= N1) return;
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
    const uint32_t nw   = n0 + wave * 16u + l16;  // A row of this lane
    const uint64_t wrow = uint64_t(e) * N1 + nw;
    const uint4*   wp   = reinterpret_cast<const uint4*>(w1 + wrow * (K1 / 2u)) + 2u * h;   // + 4 kb
    const uint16_t* sp  = reinterpret_cast<const uint16_t*>(s1 + wrow * (K1 / 32u)) + h;   // + 2 kb

    const uint32_t  sr  = tid >> 4;
    const uint32_t  sc8 = (tid & 15u) * 8u;
    const uint16_t* xr0 = sr < rows ? x + uint64_t(srt[sr] / topk) * K1 + sc8 : nullptr;
    const uint16_t* xr1 = (sr + 16u) < rows ? x + uint64_t(srt[sr + 16u] / topk) * K1 + sc8 : nullptr;
    const uint32_t  so0 = sr * kXS + sc8;
    const uint32_t  so1 = (sr + 16u) * kXS + sc8;
    const uint32_t  kb_n = K1 / kKB;

    *reinterpret_cast<uint4*>(&s_x[0][so0]) = ld_bf16_row(xr0, 0u);
    *reinterpret_cast<uint4*>(&s_x[0][so1]) = ld_bf16_row(xr1, 0u);
    uint4    wc0 = wp[0], wc1 = wp[1];
    uint32_t scw = sp[0];
    nc_lds_barrier();  // s_pair + stage 0 visible

    const v8f32 z    = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32       acc0 = z, acc1 = z;
    for (uint32_t kb = 0u; kb < kb_n; ++kb) {
        const bool     more = (kb + 1u) < kb_n;  // block-uniform
        const uint32_t kn   = more ? kb + 1u : kb;
        const uint4    xn0  = ld_bf16_row(xr0, kn);
        const uint4    xn1  = ld_bf16_row(xr1, kn);
        const uint4    wn0  = wp[4u * kn];
        const uint4    wn1  = wp[4u * kn + 1u];
        const uint32_t scn  = sp[2u * kn];

        const float     sc0 = nc_ue8m0(scw & 0xFFu);
        const float     sc1 = nc_ue8m0((scw >> 8) & 0xFFu);
        const uint16_t* sx  = s_x[kb & 1u];
#pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            const uint32_t w  = s < 4u ? u4_word(wc0, s) : u4_word(wc1, s - 4u);
            const v8bf16   a  = nc_mx_word_bf16(w, s < 4u ? sc0 : sc1);
            const uint32_t ko = 64u * h + 8u * s;
            const v8bf16   b0 = u4_to_v8bf16(*reinterpret_cast<const uint4*>(&sx[l16 * kXS + ko]));
            const v8bf16   b1 = u4_to_v8bf16(*reinterpret_cast<const uint4*>(&sx[(16u + l16) * kXS + ko]));
            acc0              = wmma_bf16(a, b0, acc0);
            acc1              = wmma_bf16(a, b1, acc1);
        }
        if (more) {  // block-uniform
            uint16_t* sn = s_x[(kb & 1u) ^ 1u];  // last read in step kb - 1, i.e. before the previous barrier
            *reinterpret_cast<uint4*>(&sn[so0]) = xn0;
            *reinterpret_cast<uint4*>(&sn[so1]) = xn1;
            nc_lds_barrier();
        }
        wc0 = wn0;
        wc1 = wn1;
        scw = scn;
    }

    const uint32_t ncol = n0 + wave * 16u + 8u * h;
    if (l16 < rows) {
        float* d = inter + uint64_t(s_pair[l16]) * N1 + ncol;
        *reinterpret_cast<float4*>(d)      = make_float4(nc_clamped_relu2(acc0[0], clamp_scale), nc_clamped_relu2(acc0[1], clamp_scale),
                                                         nc_clamped_relu2(acc0[2], clamp_scale), nc_clamped_relu2(acc0[3], clamp_scale));
        *reinterpret_cast<float4*>(d + 4u) = make_float4(nc_clamped_relu2(acc0[4], clamp_scale), nc_clamped_relu2(acc0[5], clamp_scale),
                                                         nc_clamped_relu2(acc0[6], clamp_scale), nc_clamped_relu2(acc0[7], clamp_scale));
    }
    if (16u + l16 < rows) {
        float* d = inter + uint64_t(s_pair[16u + l16]) * N1 + ncol;
        *reinterpret_cast<float4*>(d)      = make_float4(nc_clamped_relu2(acc1[0], clamp_scale), nc_clamped_relu2(acc1[1], clamp_scale),
                                                         nc_clamped_relu2(acc1[2], clamp_scale), nc_clamped_relu2(acc1[3], clamp_scale));
        *reinterpret_cast<float4*>(d + 4u) = make_float4(nc_clamped_relu2(acc1[4], clamp_scale), nc_clamped_relu2(acc1[5], clamp_scale),
                                                         nc_clamped_relu2(acc1[6], clamp_scale), nc_clamped_relu2(acc1[7], clamp_scale));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Stage 2: grid (k_in / 128, max_tiles). Activations = F32 stage-1 rows of the tile's pairs, split hi / lo in LDS.
// ---------------------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(kThreads) void k_nc_moe_g2(const float* __restrict__ inter, const uint8_t* __restrict__ w2,
                                                        const uint8_t* __restrict__ s2, const uint32_t* __restrict__ cnt,
                                                        const uint32_t* __restrict__ offs,
                                                        const uint32_t* __restrict__ sorted,
                                                        const uint2* __restrict__ tiles,
                                                        const uint32_t* __restrict__ scal, float* __restrict__ part,
                                                        uint32_t N2, uint32_t K2) {
    __shared__ __attribute__((aligned(16))) uint16_t s_hi[2u][kBM * kXS];
    __shared__ __attribute__((aligned(16))) uint16_t s_lo[2u][kBM * kXS];
    __shared__ uint32_t                              s_pair[kBM];

    const uint32_t tile = blockIdx.y;
    if (tile >= scal[1]) return;  // block-uniform, before any barrier
    const uint32_t n0 = blockIdx.x * kBN;
    if (n0 >= N2) return;
    const uint2     tl   = tiles[tile];
    const uint32_t  e    = tl.x;
    const uint32_t  m0   = tl.y;
    const uint32_t  rows = min(cnt[e] - m0, kBM);
    const uint32_t  tid  = threadIdx.x;
    const uint32_t* srt  = sorted + offs[e] + m0;
    if (tid < kBM) s_pair[tid] = srt[tid < rows ? tid : 0u];

    const uint32_t  wave = tid >> 5;
    const uint32_t  lane = tid & 31u;
    const uint32_t  l16  = lane & 15u;
    const uint32_t  h    = lane >> 4;
    const uint32_t  nw   = n0 + wave * 16u + l16;
    const uint64_t  wrow = uint64_t(e) * N2 + nw;
    const uint4*    wp   = reinterpret_cast<const uint4*>(w2 + wrow * (K2 / 2u)) + 2u * h;
    const uint16_t* sp   = reinterpret_cast<const uint16_t*>(s2 + wrow * (K2 / 32u)) + h;

    const uint32_t sr   = tid >> 4;
    const uint32_t sc8  = (tid & 15u) * 8u;
    const float*   ir0  = sr < rows ? inter + uint64_t(srt[sr]) * K2 + sc8 : nullptr;
    const float*   ir1  = (sr + 16u) < rows ? inter + uint64_t(srt[sr + 16u]) * K2 + sc8 : nullptr;
    const uint32_t so0  = sr * kXS + sc8;
    const uint32_t so1  = (sr + 16u) * kXS + sc8;
    const uint32_t kb_n = K2 / kKB;

    {
        float4 a0, b0, a1, b1;
        uint4  h0, l0, h1, l1;
        ld_f32_row(ir0, 0u, a0, b0);
        ld_f32_row(ir1, 0u, a1, b1);
        nc_split8(a0, b0, h0, l0);
        nc_split8(a1, b1, h1, l1);
        *reinterpret_cast<uint4*>(&s_hi[0][so0]) = h0;
        *reinterpret_cast<uint4*>(&s_lo[0][so0]) = l0;
        *reinterpret_cast<uint4*>(&s_hi[0][so1]) = h1;
        *reinterpret_cast<uint4*>(&s_lo[0][so1]) = l1;
    }
    uint4    wc0 = wp[0], wc1 = wp[1];
    uint32_t scw = sp[0];
    nc_lds_barrier();

    const v8f32 z    = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32       acc0 = z, acc1 = z;
    for (uint32_t kb = 0u; kb < kb_n; ++kb) {
        const bool     more = (kb + 1u) < kb_n;
        const uint32_t kn   = more ? kb + 1u : kb;
        float4         na0, nb0, na1, nb1;
        ld_f32_row(ir0, kn, na0, nb0);
        ld_f32_row(ir1, kn, na1, nb1);
        const uint4    wn0 = wp[4u * kn];
        const uint4    wn1 = wp[4u * kn + 1u];
        const uint32_t scn = sp[2u * kn];

        const float     sc0 = nc_ue8m0(scw & 0xFFu);
        const float     sc1 = nc_ue8m0((scw >> 8) & 0xFFu);
        const uint16_t* sh  = s_hi[kb & 1u];
        const uint16_t* sl  = s_lo[kb & 1u];
#pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            const uint32_t w   = s < 4u ? u4_word(wc0, s) : u4_word(wc1, s - 4u);
            const v8bf16   a   = nc_mx_word_bf16(w, s < 4u ? sc0 : sc1);
            const uint32_t ko  = 64u * h + 8u * s;
            const uint32_t r0o = l16 * kXS + ko, r1o = (16u + l16) * kXS + ko;
            acc0 = wmma_bf16(a, u4_to_v8bf16(*reinterpret_cast<const uint4*>(&sh[r0o])), acc0);
            acc0 = wmma_bf16(a, u4_to_v8bf16(*reinterpret_cast<const uint4*>(&sl[r0o])), acc0);
            acc1 = wmma_bf16(a, u4_to_v8bf16(*reinterpret_cast<const uint4*>(&sh[r1o])), acc1);
            acc1 = wmma_bf16(a, u4_to_v8bf16(*reinterpret_cast<const uint4*>(&sl[r1o])), acc1);
        }
        if (more) {
            uint4 h0, l0, h1, l1;
            nc_split8(na0, nb0, h0, l0);
            nc_split8(na1, nb1, h1, l1);
            const uint32_t st = (kb & 1u) ^ 1u;
            *reinterpret_cast<uint4*>(&s_hi[st][so0]) = h0;
            *reinterpret_cast<uint4*>(&s_lo[st][so0]) = l0;
            *reinterpret_cast<uint4*>(&s_hi[st][so1]) = h1;
            *reinterpret_cast<uint4*>(&s_lo[st][so1]) = l1;
            nc_lds_barrier();
        }
        wc0 = wn0;
        wc1 = wn1;
        scw = scn;
    }

    const uint32_t ncol = n0 + wave * 16u + 8u * h;
    if (l16 < rows) {
        float* d = part + uint64_t(s_pair[l16]) * N2 + ncol;
        *reinterpret_cast<float4*>(d)      = make_float4(acc0[0], acc0[1], acc0[2], acc0[3]);
        *reinterpret_cast<float4*>(d + 4u) = make_float4(acc0[4], acc0[5], acc0[6], acc0[7]);
    }
    if (16u + l16 < rows) {
        float* d = part + uint64_t(s_pair[16u + l16]) * N2 + ncol;
        *reinterpret_cast<float4*>(d)      = make_float4(acc1[0], acc1[1], acc1[2], acc1[3]);
        *reinterpret_cast<float4*>(d + 4u) = make_float4(acc1[4], acc1[5], acc1[6], acc1[7]);
    }
}

// =====================================================================================================================
// FP8 WMMA path (launch_mxfp4_moe_forward_grouped_fp8). Fast-math TU: every NaN / inf / zero decision below is an
// INTEGER test on the IEEE bits (never isnan / isinf / float compares, which -ffast-math may fold away).
// =====================================================================================================================
__device__ __forceinline__ v8f32 wmma_fp8(v2i32 a, v2i32 b, v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ v2i32 nc_v2i32(uint32_t x, uint32_t y) { return __builtin_bit_cast(v2i32, make_uint2(x, y)); }

// 8 packed E2M1 nibbles (one word of an MXFP4 block) -> 8 EXACT E4M3FN bytes as one WMMA fragment in K order
// {0, 2, 4, 6, 1, 3, 5, 7}: v_perm_b32 maps each 3-bit magnitude {0, .5, 1, 1.5, 2, 3, 4, 6} to its E4M3FN byte
// {0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C}, the nibble sign (bit 3) moves to bit 7 (8 -> 0x80 = -0). The
// largest byte is 0xCC, never 0x7F / 0xFF (E4M3FN NaN). The UE8M0 block scale is NOT folded (applied in FP32).
__device__ __forceinline__ v2i32 nc_e2m1x8_e4m3(uint32_t w) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    const uint32_t fe = __builtin_amdgcn_perm(0x4C484440u, 0x3C383000u, w & 0x07070707u) | ((w & 0x08080808u) << 4);
    const uint32_t wo = w >> 4;
    const uint32_t fo = __builtin_amdgcn_perm(0x4C484440u, 0x3C383000u, wo & 0x07070707u) | ((wo & 0x08080808u) << 4);
    return nc_v2i32(fe, fo);
#else
    (void)w;  // host pass only (gfx1201 is the only device target)
    return nc_v2i32(0u, 0u);
#endif
}

// Lane l <-> lane l ^ 1 (DPP quad_perm [1, 0, 3, 2]); all 32 lanes active (uniform control flow at every call site).
__device__ __forceinline__ uint32_t nc_xor1_u32(uint32_t v) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return static_cast<uint32_t>(
        __builtin_amdgcn_update_dpp(static_cast<int>(v), static_cast<int>(v), 0xB1, 0xF, 0xF, false));
#else
    return v;
#endif
}

// 4 F32 (pre-scaled) -> 4 E4M3FN bytes, RNE, saturating clamp to +-448 first (cvt_pk never sees an out-of-range finite
// value, so a finite input can never become the 0x7F / 0xFF NaN code).
__device__ __forceinline__ uint32_t nc_pack_fp8x4(float a, float b, float c, float d) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    int pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(a, -448.0f), 448.0f), fminf(fmaxf(b, -448.0f), 448.0f), 0, false);
    pk     = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(c, -448.0f), 448.0f), fminf(fmaxf(d, -448.0f), 448.0f), pk, true);
    return static_cast<uint32_t>(pk);
#else
    (void)a, (void)b, (void)c, (void)d;
    return 0u;  // host pass only
#endif
}

// Correctly rounded F32 quotient in this -ffast-math TU, where `a / b` carries `afn` / `arcp` and lowers to
// v_rcp_f32 * a (~1 ulp), and where `#pragma float_control(precise, on)` is rejected under -Werror on ROCm 10.2.
// This is the backend's own IEEE f32 fdiv expansion written out with the AMDGPU builtins (div_scale -> rcp -> 2
// Newton / FMA residual steps -> div_fmas -> div_fixup), so fast-math flags cannot weaken it. f32 denormals are
// enabled on gfx12 (default mode), so no s_denorm_mode toggle is needed. The `bool` out-flags are SSA after SROA (no
// scratch: PRIV = 0). Callers pass finite normal operands only (nc_fp8_block_scale clamps amax to [2^-110, FLT_MAX]).
__device__ __forceinline__ float nc_div_ieee(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    bool        den_flag = false, num_flag = false;
    const float den = __builtin_amdgcn_div_scalef(a, b, false, &den_flag);  // scaled denominator
    const float num = __builtin_amdgcn_div_scalef(a, b, true, &num_flag);   // scaled numerator (+ VCC flag)
    (void)den_flag;
    const float nden = -den;
    const float r0   = __builtin_amdgcn_rcpf(den);
    const float r1   = __builtin_fmaf(__builtin_fmaf(nden, r0, 1.0f), r0, r0);  // refined reciprocal
    const float q0   = num * r1;
    const float q1   = __builtin_fmaf(__builtin_fmaf(nden, q0, num), r1, q0);  // residual-corrected quotient
    const float rem  = __builtin_fmaf(nden, q1, num);                           // exact residual
    const float q2   = __builtin_amdgcn_div_fmasf(rem, r1, q1, num_flag);      // final RNE step (+ 2^64 rescale)
    return __builtin_amdgcn_div_fixupf(q2, b, a);                             // undo scaling / special cases
#else
    return a / b;  // host pass only (gfx1201 is the only device target)
#endif
}

// Block scale from the |x| max bits (integer max over `bits & 0x7FFFFFFF`, so a NaN element wins and propagates):
//   amax == 0          -> scale 0, inv 0 (all-zero block: bytes 0, contributes exactly 0)
//   amax finite > 0    -> scale = amax / 448, inv = 448 / amax (both IEEE); amax below 2^-110 uses 2^-110 for BOTH
//                         (inv stays finite, scale stays normal; q * scale still reconstructs x)
//   amax = inf / NaN   -> scale = amax (inf / NaN), inv 0: the block result becomes non-finite through the FP32 scale
//                         (finite elements quantize to 0; whatever byte the non-finite element yields is irrelevant).
//                         Finite inputs never produce the 0x7F / 0xFF NaN codes (clamp to +-448 before cvt_pk).
__device__ __forceinline__ void nc_fp8_block_scale(uint32_t amax_bits, float& scale, float& inv) {
    constexpr uint32_t kFloor = 17u << 23;  // 2^-110
    const uint32_t     fin    = amax_bits < 0x7F800000u ? amax_bits : 0x7F7FFFFFu;
    const float        a      = __builtin_bit_cast(float, fin > kFloor ? fin : kFloor);
    const float        s      = nc_div_ieee(a, 448.0f);
    const float        iv     = nc_div_ieee(448.0f, a);
    const bool         finite = amax_bits - 1u < 0x7F7FFFFFu;  // 0 < amax_bits < 0x7F800000
    scale = amax_bits == 0u ? 0.0f : (finite ? s : __builtin_bit_cast(float, amax_bits));
    inv   = finite ? iv : 0.0f;
}

// 16 F32 = elements [16 sub, 16 sub + 16) of one row of a 128-K slice. Lanes sub / sub ^ 1 (adjacent lanes) share one
// 32-element MXFP4 block. Returns 16 E4M3FN bytes, each 8-group in the {0, 2, 4, 6, 1, 3, 5, 7} fragment K order, and
// the block scale (identical on both lanes of the pair).
__device__ __forceinline__ uint4 nc_quant16_fp8(const float (&f)[16], float& scale) {
    uint32_t mb = 0u;
#pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint32_t b = __builtin_bit_cast(uint32_t, f[i]) & 0x7FFFFFFFu;
        mb               = b > mb ? b : mb;
    }
    const uint32_t mo = nc_xor1_u32(mb);
    mb                = mo > mb ? mo : mb;
    float inv;
    nc_fp8_block_scale(mb, scale, inv);
    uint4 q;
    q.x = nc_pack_fp8x4(f[0] * inv, f[2] * inv, f[4] * inv, f[6] * inv);
    q.y = nc_pack_fp8x4(f[1] * inv, f[3] * inv, f[5] * inv, f[7] * inv);
    q.z = nc_pack_fp8x4(f[8] * inv, f[10] * inv, f[12] * inv, f[14] * inv);
    q.w = nc_pack_fp8x4(f[9] * inv, f[11] * inv, f[13] * inv, f[15] * inv);
    return q;
}

__device__ __forceinline__ float nc_bf16_lo(uint32_t u) { return __builtin_bit_cast(float, u << 16); }
__device__ __forceinline__ float nc_bf16_hi(uint32_t u) { return __builtin_bit_cast(float, u & 0xFFFF0000u); }

// 16 activations of one staging row (null row = padding pair -> zeros). Stage 1: BF16 x; stage 2: F32 inter.
template <bool kS1>
__device__ __forceinline__ void nc_ld_act16(const void* row, uint32_t kb, float (&f)[16]) {
    if (row == nullptr) {
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) f[i] = 0.0f;
        return;
    }
    if constexpr (kS1) {
        const uint4* p = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(row) + kb * kKB);
        const uint4  a = p[0], b = p[1];
        const uint32_t u[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            f[2u * i]      = nc_bf16_lo(u[i]);
            f[2u * i + 1u] = nc_bf16_hi(u[i]);
        }
    } else {
        const float4* p = reinterpret_cast<const float4*>(static_cast<const float*>(row) + kb * kKB);
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const float4 v = p[i];
            f[4u * i]      = v.x;
            f[4u * i + 1u] = v.y;
            f[4u * i + 2u] = v.z;
            f[4u * i + 3u] = v.w;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Grouped FP8 WMMA stage. kS1: act = BF16 x [T, K] (row = pair / topk), out = inter [P, N] after clamped_relu2;
// !kS1: act = F32 inter [P, K] (row = pair), out = part [P, N]. W [E, N, K / 2] packed E2M1, S [E, N, K / 32] UE8M0.
// grid (N / 128, max_tiles); 8 waves x 16 output columns n (B = weights) x 32 pair rows m (A = activations, 2 subtiles).
// ---------------------------------------------------------------------------------------------------------------------
template <bool kS1>
__global__ __launch_bounds__(kThreads) void k_nc_moe_fp8(const void* __restrict__ act, const uint8_t* __restrict__ w,
                                                         const uint8_t* __restrict__ s,
                                                         const uint32_t* __restrict__ cnt,
                                                         const uint32_t* __restrict__ offs,
                                                         const uint32_t* __restrict__ sorted,
                                                         const uint2* __restrict__ tiles,
                                                         const uint32_t* __restrict__ scal, float* __restrict__ out,
                                                         uint32_t topk, uint32_t K, uint32_t N, float clamp_scale) {
    (void)topk;         // stage 1 only
    (void)clamp_scale;  // stage 1 only
    __shared__ __attribute__((aligned(16))) uint8_t s_x[2u][kBM * kXS8];   // E4M3FN activations (9 KiB)
    __shared__ __attribute__((aligned(16))) float   s_xs[2u][kMxBlk][kBM]; // per (block, row) activation scales
    __shared__ uint32_t                              s_pair[kBM];

    const uint32_t tile = blockIdx.y;
    if (tile >= scal[1]) return;  // block-uniform, before any barrier
    const uint32_t n0 = blockIdx.x * kBN;
    if (n0 >= N) return;
    const uint2     tl   = tiles[tile];
    const uint32_t  e    = tl.x;
    const uint32_t  m0   = tl.y;
    const uint32_t  rows = min(cnt[e] - m0, kBM);
    const uint32_t  tid  = threadIdx.x;
    const uint32_t* srt  = sorted + offs[e] + m0;
    if (tid < kBM) s_pair[tid] = srt[tid < rows ? tid : 0u];

    const uint32_t  wave = tid >> 5;
    const uint32_t  lane = tid & 31u;
    const uint32_t  l16  = lane & 15u;
    const uint32_t  h    = lane >> 4;
    const uint32_t  nw   = n0 + wave * 16u + l16;  // B column (weight row) of this lane
    const uint64_t  wrow = uint64_t(e) * N + nw;
    const uint2*    wp   = reinterpret_cast<const uint2*>(w + wrow * (K / 2u)) + h;  // block b of the row: wp[2 b]
    const uint32_t* sp   = reinterpret_cast<const uint32_t*>(s + wrow * (K / 32u));  // slice kb: sp[kb] (4 scales)

    // Staging: thread -> row sr (0..31), elements [16 sub, + 16) of the slice = half (sub & 1) of block (sub >> 1).
    const uint32_t sr  = tid >> 3;
    const uint32_t sub = tid & 7u;
    const uint32_t sj  = sub >> 1;
    const uint32_t so  = sr * kXS8 + 16u * sub;
    const void*    ar  = nullptr;
    if (sr < rows) {
        const uint32_t p = srt[sr];
        if constexpr (kS1) {
            ar = static_cast<const uint16_t*>(act) + uint64_t(p / topk) * K + 16u * sub;
        } else {
            ar = static_cast<const float*>(act) + uint64_t(p) * K + 16u * sub;
        }
    }
    const uint32_t kb_n = K / kKB;

    {
        float f[16];
        nc_ld_act16<kS1>(ar, 0u, f);
        float          sc;
        const uint4    q = nc_quant16_fp8(f, sc);
        *reinterpret_cast<uint4*>(&s_x[0][so]) = q;
        if ((sub & 1u) == 0u) s_xs[0][sj][sr] = sc;
    }
    uint2 wc[kMxBlk];
#pragma unroll
    for (uint32_t j = 0u; j < kMxBlk; ++j) wc[j] = wp[2u * j];
    uint32_t scw = sp[0];
    nc_lds_barrier();  // s_pair + stage 0 visible

    const v8f32 z    = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32       acc0 = z, acc1 = z;
    for (uint32_t kb = 0u; kb < kb_n; ++kb) {
        const bool     more = (kb + 1u) < kb_n;  // block-uniform
        const uint32_t kn   = more ? kb + 1u : kb;
        float          fn[16];
        nc_ld_act16<kS1>(ar, kn, fn);
        uint2 wn[kMxBlk];
#pragma unroll
        for (uint32_t j = 0u; j < kMxBlk; ++j) wn[j] = wp[2u * (kMxBlk * kn + j)];
        const uint32_t scn = sp[kn];

        const uint8_t* sx  = s_x[kb & 1u];
        const float*   sxs = &s_xs[kb & 1u][0][0];
#pragma unroll
        for (uint32_t j = 0u; j < kMxBlk; ++j) {
            const v2i32    b0 = nc_e2m1x8_e4m3(wc[j].x);  // block j, elements 16 h + [0, 8)
            const v2i32    b1 = nc_e2m1x8_e4m3(wc[j].y);  // block j, elements 16 h + [8, 16)
            const uint32_t ko = 32u * j + 16u * h;
            const uint4    a0 = *reinterpret_cast<const uint4*>(&sx[l16 * kXS8 + ko]);
            const uint4    a1 = *reinterpret_cast<const uint4*>(&sx[(16u + l16) * kXS8 + ko]);
            v8f32          blk0 = wmma_fp8(nc_v2i32(a0.x, a0.y), b0, z);
            blk0                = wmma_fp8(nc_v2i32(a0.z, a0.w), b1, blk0);
            v8f32 blk1          = wmma_fp8(nc_v2i32(a1.x, a1.y), b0, z);
            blk1                = wmma_fp8(nc_v2i32(a1.z, a1.w), b1, blk1);

            const float   sw  = nc_ue8m0((scw >> (8u * j)) & 0xFFu);  // 0 -> 0.0f, 255 -> +inf (SIMT semantics)
            const float4* xs  = reinterpret_cast<const float4*>(sxs + j * kBM);
            const float4  x0a = xs[2u * h], x0b = xs[2u * h + 1u];            // rows 8 h + [0, 8)
            const float4  x1a = xs[4u + 2u * h], x1b = xs[4u + 2u * h + 1u];  // rows 16 + 8 h + [0, 8)
            acc0[0] += blk0[0] * (sw * x0a.x);
            acc0[1] += blk0[1] * (sw * x0a.y);
            acc0[2] += blk0[2] * (sw * x0a.z);
            acc0[3] += blk0[3] * (sw * x0a.w);
            acc0[4] += blk0[4] * (sw * x0b.x);
            acc0[5] += blk0[5] * (sw * x0b.y);
            acc0[6] += blk0[6] * (sw * x0b.z);
            acc0[7] += blk0[7] * (sw * x0b.w);
            acc1[0] += blk1[0] * (sw * x1a.x);
            acc1[1] += blk1[1] * (sw * x1a.y);
            acc1[2] += blk1[2] * (sw * x1a.z);
            acc1[3] += blk1[3] * (sw * x1a.w);
            acc1[4] += blk1[4] * (sw * x1b.x);
            acc1[5] += blk1[5] * (sw * x1b.y);
            acc1[6] += blk1[6] * (sw * x1b.z);
            acc1[7] += blk1[7] * (sw * x1b.w);
        }
        if (more) {  // block-uniform
            const uint32_t st = (kb & 1u) ^ 1u;  // last read in step kb - 1, i.e. before the previous barrier
            float          sc;
            const uint4    q = nc_quant16_fp8(fn, sc);
            *reinterpret_cast<uint4*>(&s_x[st][so]) = q;
            if ((sub & 1u) == 0u) s_xs[st][sj][sr] = sc;
            nc_lds_barrier();
        }
#pragma unroll
        for (uint32_t j = 0u; j < kMxBlk; ++j) wc[j] = wn[j];
        scw = scn;
    }

    // acc0[v] = D[m = 8 h + v][n = nw], acc1[v] = D[m = 16 + 8 h + v][n = nw]; 16 lanes of a half store 64 B per row.
#pragma unroll
    for (uint32_t v = 0u; v < 8u; ++v) {
        const uint32_t r0 = 8u * h + v, r1 = 16u + 8u * h + v;
        if (r0 < rows) {
            out[uint64_t(s_pair[r0]) * N + nw] = kS1 ? nc_clamped_relu2(acc0[v], clamp_scale) : acc0[v];
        }
        if (r1 < rows) {
            out[uint64_t(s_pair[r1]) * N + nw] = kS1 ? nc_clamped_relu2(acc1[v], clamp_scale) : acc1[v];
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// [NC-W6] Grouped FP8 WMMA stage, 16 waves / 256 output columns per block. Same arguments, LDS layout, per-element math
// and accumulation order as k_nc_moe_fp8. N % 256 == 0 (checked by the runner). grid (N / 256, max_tiles).
// ---------------------------------------------------------------------------------------------------------------------
// Lane l <-> lane l ^ 2 (DPP quad_perm [2, 3, 0, 1]).
__device__ __forceinline__ uint32_t nc_xor2_u32(uint32_t v) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return static_cast<uint32_t>(
        __builtin_amdgcn_update_dpp(static_cast<int>(v), static_cast<int>(v), 0x4E, 0xF, 0xF, false));
#else
    return v;
#endif
}

// 8 F32 = elements [8 sub, 8 sub + 8) of one row of a 128-K slice. The four lanes of a quad share one 32-element MXFP4
// block. Returns 8 E4M3FN bytes in the {0, 2, 4, 6, 1, 3, 5, 7} fragment K order and the block scale.
__device__ __forceinline__ uint2 nc_quant8_fp8(const float (&f)[8], float& scale) {
    uint32_t mb = 0u;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t b = __builtin_bit_cast(uint32_t, f[i]) & 0x7FFFFFFFu;
        mb               = b > mb ? b : mb;
    }
    const uint32_t m1 = nc_xor1_u32(mb);
    mb                = m1 > mb ? m1 : mb;
    const uint32_t m2 = nc_xor2_u32(mb);
    mb                = m2 > mb ? m2 : mb;
    float inv;
    nc_fp8_block_scale(mb, scale, inv);
    uint2 q;
    q.x = nc_pack_fp8x4(f[0] * inv, f[2] * inv, f[4] * inv, f[6] * inv);
    q.y = nc_pack_fp8x4(f[1] * inv, f[3] * inv, f[5] * inv, f[7] * inv);
    return q;
}

// 8 activations of one staging row (null row = padding pair -> zeros). Stage 1: BF16 x; stage 2: F32 inter.
template <bool kS1>
__device__ __forceinline__ void nc_ld_act8(const void* row, uint32_t kb, float (&f)[8]) {
    if (row == nullptr) {
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) f[i] = 0.0f;
        return;
    }
    if constexpr (kS1) {
        const uint4    a    = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(row) + kb * kKB);
        const uint32_t u[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            f[2u * i]      = nc_bf16_lo(u[i]);
            f[2u * i + 1u] = nc_bf16_hi(u[i]);
        }
    } else {
        const float4* p = reinterpret_cast<const float4*>(static_cast<const float*>(row) + kb * kKB);
        const float4  a = p[0], b = p[1];
        f[0] = a.x, f[1] = a.y, f[2] = a.z, f[3] = a.w;
        f[4] = b.x, f[5] = b.y, f[6] = b.z, f[7] = b.w;
    }
}

// acc[v] += blk[v] * (sw * act_scale[v]).
__device__ __forceinline__ void nc_rescale_add(v8f32& acc, const v8f32 blk, float sw, const float4& xa,
                                               const float4& xb) {
    acc[0] += blk[0] * (sw * xa.x);
    acc[1] += blk[1] * (sw * xa.y);
    acc[2] += blk[2] * (sw * xa.z);
    acc[3] += blk[3] * (sw * xa.w);
    acc[4] += blk[4] * (sw * xb.x);
    acc[5] += blk[5] * (sw * xb.y);
    acc[6] += blk[6] * (sw * xb.z);
    acc[7] += blk[7] * (sw * xb.w);
}

template <bool kS1>
__global__ __launch_bounds__(kW6Threads) void k_nc_moe_fp8_w6(const void* __restrict__ act, const uint8_t* __restrict__ w,
                                                              const uint8_t* __restrict__ s,
                                                              const uint32_t* __restrict__ cnt,
                                                              const uint32_t* __restrict__ offs,
                                                              const uint32_t* __restrict__ sorted,
                                                              const uint2* __restrict__ tiles,
                                                              const uint32_t* __restrict__ scal, float* __restrict__ out,
                                                              uint32_t topk, uint32_t K, uint32_t N, float clamp_scale) {
    (void)topk;         // stage 1 only
    (void)clamp_scale;  // stage 1 only
    __shared__ __attribute__((aligned(16))) uint8_t s_x[2u][kBM * kXS8];    // E4M3FN activations (9 KiB)
    __shared__ __attribute__((aligned(16))) float   s_xs[2u][kMxBlk][kBM];  // per (block, row) activation scales
    __shared__ uint32_t                              s_pair[kBM];

    const uint32_t tile = blockIdx.y;
    if (tile >= scal[1]) return;  // block-uniform, before any barrier
    const uint32_t n0 = blockIdx.x * kW6BN;
    if (n0 >= N) return;
    const uint2     tl   = tiles[tile];
    const uint32_t  e    = tl.x;
    const uint32_t  m0   = tl.y;
    const uint32_t  rows = min(cnt[e] - m0, kBM);
    const bool      two  = rows > 16u;  // block-uniform: does the second M-subtile hold any pair?
    const uint32_t  tid  = threadIdx.x;
    const uint32_t* srt  = sorted + offs[e] + m0;
    if (tid < kBM) s_pair[tid] = srt[tid < rows ? tid : 0u];

    const uint32_t  wave = tid >> 5;
    const uint32_t  lane = tid & 31u;
    const uint32_t  l16  = lane & 15u;
    const uint32_t  h    = lane >> 4;
    const uint32_t  nw   = n0 + wave * 16u + l16;  // B column (weight row) of this lane
    const uint64_t  wrow = uint64_t(e) * N + nw;
    const uint2*    wp   = reinterpret_cast<const uint2*>(w + wrow * (K / 2u)) + h;  // block b of the row: wp[2 b]
    const uint32_t* sp   = reinterpret_cast<const uint32_t*>(s + wrow * (K / 32u));  // slice kb: sp[kb] (4 scales)

    // Staging: thread -> row sr (0..31), elements [8 sub, + 8) of the slice = quarter (sub & 3) of block (sub >> 2).
    const uint32_t sr  = tid >> 4;
    const uint32_t sub = tid & 15u;
    const uint32_t sj  = sub >> 2;
    const uint32_t so  = sr * kXS8 + 8u * sub;
    const void*    ar  = nullptr;
    if (sr < rows) {
        const uint32_t p = srt[sr];
        if constexpr (kS1) {
            ar = static_cast<const uint16_t*>(act) + uint64_t(p / topk) * K + 8u * sub;
        } else {
            ar = static_cast<const float*>(act) + uint64_t(p) * K + 8u * sub;
        }
    }
    const uint32_t kb_n = K / kKB;

    {
        float f[8];
        nc_ld_act8<kS1>(ar, 0u, f);
        float       sc;
        const uint2 q = nc_quant8_fp8(f, sc);
        *reinterpret_cast<uint2*>(&s_x[0][so]) = q;
        if ((sub & 3u) == 0u) s_xs[0][sj][sr] = sc;
    }
    uint2 wc[kMxBlk];
#pragma unroll
    for (uint32_t j = 0u; j < kMxBlk; ++j) wc[j] = wp[2u * j];
    uint32_t scw = sp[0];
    nc_lds_barrier();  // s_pair + stage 0 visible

    const v8f32 z    = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32       acc0 = z, acc1 = z;
    for (uint32_t kb = 0u; kb < kb_n; ++kb) {
        const bool     more = (kb + 1u) < kb_n;  // block-uniform
        const uint32_t kn   = more ? kb + 1u : kb;
        float          fn[8];
        nc_ld_act8<kS1>(ar, kn, fn);
        uint2 wn[kMxBlk];
#pragma unroll
        for (uint32_t j = 0u; j < kMxBlk; ++j) wn[j] = wp[2u * (kMxBlk * kn + j)];
        const uint32_t scn = sp[kn];

        const uint8_t* sx  = s_x[kb & 1u];
        const float*   sxs = &s_xs[kb & 1u][0][0];
#pragma unroll
        for (uint32_t j = 0u; j < kMxBlk; ++j) {
            const v2i32    b0 = nc_e2m1x8_e4m3(wc[j].x);  // block j, elements 16 h + [0, 8)
            const v2i32    b1 = nc_e2m1x8_e4m3(wc[j].y);  // block j, elements 16 h + [8, 16)
            const uint32_t ko = 32u * j + 16u * h;
            const float    sw = nc_ue8m0((scw >> (8u * j)) & 0xFFu);  // 0 -> 0.0f, 255 -> +inf (SIMT semantics)
            const float4*  xs = reinterpret_cast<const float4*>(sxs + j * kBM);
            const uint4    a0 = *reinterpret_cast<const uint4*>(&sx[l16 * kXS8 + ko]);
            v8f32          blk0 = wmma_fp8(nc_v2i32(a0.x, a0.y), b0, z);
            blk0                = wmma_fp8(nc_v2i32(a0.z, a0.w), b1, blk0);
            nc_rescale_add(acc0, blk0, sw, xs[2u * h], xs[2u * h + 1u]);
            if (two) {
                const uint4 a1   = *reinterpret_cast<const uint4*>(&sx[(16u + l16) * kXS8 + ko]);
                v8f32       blk1 = wmma_fp8(nc_v2i32(a1.x, a1.y), b0, z);
                blk1             = wmma_fp8(nc_v2i32(a1.z, a1.w), b1, blk1);
                nc_rescale_add(acc1, blk1, sw, xs[4u + 2u * h], xs[4u + 2u * h + 1u]);
            }
        }
        if (more) {  // block-uniform
            const uint32_t st = (kb & 1u) ^ 1u;  // last read in step kb - 1, i.e. before the previous barrier
            float          sc;
            const uint2    q = nc_quant8_fp8(fn, sc);
            *reinterpret_cast<uint2*>(&s_x[st][so]) = q;
            if ((sub & 3u) == 0u) s_xs[st][sj][sr] = sc;
            nc_lds_barrier();
        }
#pragma unroll
        for (uint32_t j = 0u; j < kMxBlk; ++j) wc[j] = wn[j];
        scw = scn;
    }

    // acc0[v] = D[m = 8 h + v][n = nw], acc1[v] = D[m = 16 + 8 h + v][n = nw].
#pragma unroll
    for (uint32_t v = 0u; v < 8u; ++v) {
        const uint32_t r0 = 8u * h + v, r1 = 16u + 8u * h + v;
        if (r0 < rows) {
            out[uint64_t(s_pair[r0]) * N + nw] = kS1 ? nc_clamped_relu2(acc0[v], clamp_scale) : acc0[v];
        }
        if (r1 < rows) {
            out[uint64_t(s_pair[r1]) * N + nw] = kS1 ? nc_clamped_relu2(acc1[v], clamp_scale) : acc1[v];
        }
    }
}

// ---- Bucketing + reduce for the FP8 launcher. Ownership copies of k_nc_moe_bucket / k_nc_moe_reduce
// (nemochonk_dsa_moe.hip, anonymous namespace there): same algorithm, same outputs. The bucketing is integer-only; the
// reduce keeps the k-ascending order with an explicit fmaf chain (this TU is fast-math). ----
constexpr uint32_t kBkThreads = 512u;
constexpr uint32_t kBkWaves   = kBkThreads / 32u;
constexpr uint32_t kRdThreads = 256u;
constexpr uint32_t kNoIdx     = 0xFFFFFFFFu;

__device__ __forceinline__ uint32_t nc_bperm(uint32_t src_lane, uint32_t v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>(src_lane << 2), static_cast<int>(v)));
#else
    (void)src_lane;
    return v;
#endif
}

// =====================================================================================================================
// [NC-W10] Stage-1 E4M3 + per-32 F32 scale `inter` kernels (0-bit identical `part`/`out` vs F32-inter path).
// Stage 1 quantizes `clamped_relu2` directly in the epilogue into `inter_q` (E4M3FN bytes in `{0,2,4,6,1,3,5,7}`
// fragment K order) + `inter_s` (F32 `amax / 448` per 32-element block, shared across wave pair `(2g, 2g+1)`).
// Stage 2 loads `inter_q` / `inter_s` straight into LDS with zero F32 reads and zero activation quantization.
// =====================================================================================================================
__device__ __forceinline__ uint32_t nc_pack_fp8x1(float a) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    const float ca = fminf(fmaxf(a, -448.0f), 448.0f);
    return static_cast<uint32_t>(__builtin_amdgcn_cvt_pk_fp8_f32(ca, 0.0f, 0, false)) & 0xFFu;
#else
    (void)a;
    return 0u;
#endif
}

__device__ __forceinline__ uint32_t nc_max16_u32(uint32_t mb, uint32_t lane) {
    const uint32_t m1 = nc_xor1_u32(mb);
    mb                = m1 > mb ? m1 : mb;
    const uint32_t m2 = nc_xor2_u32(mb);
    mb                = m2 > mb ? m2 : mb;
    const uint32_t m4 = nc_bperm(lane ^ 4u, mb);
    mb                = m4 > mb ? m4 : mb;
    const uint32_t m8 = nc_bperm(lane ^ 8u, mb);
    mb                = m8 > mb ? m8 : mb;
    return mb;
}

// Quantize one 16-row subtile (`row_base` = 0 or 16) of Stage-1 `clamped_relu2` outputs in `y` across a 32-col wave
// pair `(wave, wave ^ 1)` and store directly into `inter_q` (fragment K order) + `inter_s` (F32 block scale).
__device__ __forceinline__ void nc_store_e4m3_subtile(const float (&y)[8], const uint32_t (*s_hmax)[kBM],
                                                      const uint32_t* s_pair, uint8_t* __restrict__ inter_q,
                                                      float* __restrict__ inter_s, uint32_t n0, uint32_t N,
                                                      uint32_t wave, uint32_t l16, uint32_t h, uint32_t row_base,
                                                      uint32_t rows) {
    const uint32_t base_l = (h << 4) | ((l16 & 2u) << 2) | (l16 & 1u);
    const uint32_t n_col  = n0 + wave * 16u;
    const uint32_t n_blk  = n_col >> 5;
    const uint32_t n_blks = N >> 5;
#pragma unroll
    for (uint32_t v = 0u; v < 8u; ++v) {
        const uint32_t r  = row_base + 8u * h + v;
        const uint32_t ma = s_hmax[wave][r];
        const uint32_t mb = s_hmax[wave ^ 1u][r];
        float          sc, inv;
        nc_fp8_block_scale(ma > mb ? ma : mb, sc, inv);
        const uint32_t b   = nc_pack_fp8x1(y[v] * inv);
        const uint32_t b0  = nc_bperm(base_l, b);
        const uint32_t b1  = nc_bperm(base_l + 2u, b);
        const uint32_t b2  = nc_bperm(base_l + 4u, b);
        const uint32_t b3  = nc_bperm(base_l + 6u, b);
        const uint32_t pk4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        if (r < rows) {
            const uint32_t pair = s_pair[r];
            if (l16 < 4u) {
                reinterpret_cast<uint32_t*>(inter_q + uint64_t(pair) * N + n_col)[l16] = pk4;
            }
            if ((wave & 1u) == 0u && l16 == 0u) {
                inter_s[uint64_t(pair) * n_blks + n_blk] = sc;
            }
        }
    }
}

__global__ __launch_bounds__(kW6Threads) void k_nc_moe_fp8_w6_e4m3_s1(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ w, const uint8_t* __restrict__ s,
    const uint32_t* __restrict__ cnt, const uint32_t* __restrict__ offs, const uint32_t* __restrict__ sorted,
    const uint2* __restrict__ tiles, const uint32_t* __restrict__ scal, uint8_t* __restrict__ inter_q,
    float* __restrict__ inter_s, uint32_t topk, uint32_t K, uint32_t N, float clamp_scale) {
    __shared__ __attribute__((aligned(16))) uint8_t  s_x[2u][kBM * kXS8];
    __shared__ __attribute__((aligned(16))) uint32_t s_hmax[16u][kBM];
    __shared__ __attribute__((aligned(16))) float    s_xs[2u][kMxBlk][kBM];
    __shared__ uint32_t                              s_pair[kBM];

    const uint32_t tile = blockIdx.y;
    if (tile >= scal[1]) return;  // block-uniform, before any barrier
    const uint32_t n0 = blockIdx.x * kW6BN;
    if (n0 >= N) return;
    const uint2     tl   = tiles[tile];
    const uint32_t  e    = tl.x;
    const uint32_t  m0   = tl.y;
    const uint32_t  rows = min(cnt[e] - m0, kBM);
    const bool      two  = rows > 16u;
    const uint32_t  tid  = threadIdx.x;
    const uint32_t* srt  = sorted + offs[e] + m0;
    if (tid < kBM) s_pair[tid] = srt[tid < rows ? tid : 0u];

    const uint32_t  wave = tid >> 5;
    const uint32_t  lane = tid & 31u;
    const uint32_t  l16  = lane & 15u;
    const uint32_t  h    = lane >> 4;
    const uint32_t  nw   = n0 + wave * 16u + l16;
    const uint64_t  wrow = uint64_t(e) * N + nw;
    const uint2*    wp   = reinterpret_cast<const uint2*>(w + wrow * (K / 2u)) + h;
    const uint32_t* sp   = reinterpret_cast<const uint32_t*>(s + wrow * (K / 32u));

    const uint32_t  sr  = tid >> 4;
    const uint32_t  sub = tid & 15u;
    const uint32_t  sj  = sub >> 2;
    const uint32_t  so  = sr * kXS8 + 8u * sub;
    const uint16_t* ar  = (sr < rows) ? (x + uint64_t(srt[sr] / topk) * K + 8u * sub) : nullptr;
    const uint32_t  kb_n = K / kKB;

    {
        float f[8];
        nc_ld_act8<true>(ar, 0u, f);
        float       sc;
        const uint2 q = nc_quant8_fp8(f, sc);
        *reinterpret_cast<uint2*>(&s_x[0][so]) = q;
        if ((sub & 3u) == 0u) s_xs[0][sj][sr] = sc;
    }
    uint2 wc[kMxBlk];
#pragma unroll
    for (uint32_t j = 0u; j < kMxBlk; ++j) wc[j] = wp[2u * j];
    uint32_t scw = sp[0];
    nc_lds_barrier();

    const v8f32 z    = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32       acc0 = z, acc1 = z;
    for (uint32_t kb = 0u; kb < kb_n; ++kb) {
        const bool     more = (kb + 1u) < kb_n;
        const uint32_t kn   = more ? kb + 1u : kb;
        float          fn[8];
        nc_ld_act8<true>(ar, kn, fn);
        uint2 wn[kMxBlk];
#pragma unroll
        for (uint32_t j = 0u; j < kMxBlk; ++j) wn[j] = wp[2u * (kMxBlk * kn + j)];
        const uint32_t scn = sp[kn];

        const uint8_t* sx  = s_x[kb & 1u];
        const float*   sxs = &s_xs[kb & 1u][0][0];
#pragma unroll
        for (uint32_t j = 0u; j < kMxBlk; ++j) {
            const v2i32    b0 = nc_e2m1x8_e4m3(wc[j].x);
            const v2i32    b1 = nc_e2m1x8_e4m3(wc[j].y);
            const uint32_t ko = 32u * j + 16u * h;
            const float    sw = nc_ue8m0((scw >> (8u * j)) & 0xFFu);
            const float4*  xs = reinterpret_cast<const float4*>(sxs + j * kBM);
            const uint4    a0 = *reinterpret_cast<const uint4*>(&sx[l16 * kXS8 + ko]);
            v8f32          blk0 = wmma_fp8(nc_v2i32(a0.x, a0.y), b0, z);
            blk0                = wmma_fp8(nc_v2i32(a0.z, a0.w), b1, blk0);
            nc_rescale_add(acc0, blk0, sw, xs[2u * h], xs[2u * h + 1u]);
            if (two) {
                const uint4 a1   = *reinterpret_cast<const uint4*>(&sx[(16u + l16) * kXS8 + ko]);
                v8f32       blk1 = wmma_fp8(nc_v2i32(a1.x, a1.y), b0, z);
                blk1             = wmma_fp8(nc_v2i32(a1.z, a1.w), b1, blk1);
                nc_rescale_add(acc1, blk1, sw, xs[4u + 2u * h], xs[4u + 2u * h + 1u]);
            }
        }
        if (more) {
            const uint32_t st = (kb & 1u) ^ 1u;
            float          sc;
            const uint2    q = nc_quant8_fp8(fn, sc);
            *reinterpret_cast<uint2*>(&s_x[st][so]) = q;
            if ((sub & 3u) == 0u) s_xs[st][sj][sr] = sc;
            nc_lds_barrier();
        }
#pragma unroll
        for (uint32_t j = 0u; j < kMxBlk; ++j) wc[j] = wn[j];
        scw = scn;
    }

    float y0[8], y1[8];
#pragma unroll
    for (uint32_t v = 0u; v < 8u; ++v) {
        const float yv    = nc_clamped_relu2(acc0[v], clamp_scale);
        y0[v]             = yv;
        const uint32_t hm = nc_max16_u32(__builtin_bit_cast(uint32_t, yv) & 0x7FFFFFFFu, lane);
        if (l16 == 0u) s_hmax[wave][8u * h + v] = hm;
    }
    if (two) {
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) {
            const float yv    = nc_clamped_relu2(acc1[v], clamp_scale);
            y1[v]             = yv;
            const uint32_t hm = nc_max16_u32(__builtin_bit_cast(uint32_t, yv) & 0x7FFFFFFFu, lane);
            if (l16 == 0u) s_hmax[wave][16u + 8u * h + v] = hm;
        }
    }
    nc_lds_barrier();
    nc_store_e4m3_subtile(y0, s_hmax, s_pair, inter_q, inter_s, n0, N, wave, l16, h, 0u, rows);
    if (two) {
        nc_store_e4m3_subtile(y1, s_hmax, s_pair, inter_q, inter_s, n0, N, wave, l16, h, 16u, rows);
    }
}

__device__ __forceinline__ uint32_t nc_wave_nz_mask(bool is_scale_lane, uint32_t sj, float sc) {
    uint32_t m = (is_scale_lane && ((__builtin_bit_cast(uint32_t, sc) & 0x7FFFFFFFu) != 0u)) ? (1u << sj) : 0u;
    m |= __shfl_xor(m, 1, 32);
    m |= __shfl_xor(m, 2, 32);
    m |= __shfl_xor(m, 4, 32);
    m |= __shfl_xor(m, 8, 32);
    m |= __shfl_xor(m, 16, 32);
    return m;
}

template <bool kSkipZero>
__global__ __launch_bounds__(kW6Threads) void k_nc_moe_fp8_w6_e4m3_s2(
    const uint8_t* __restrict__ inter_q, const float* __restrict__ inter_s, const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ s, const uint32_t* __restrict__ cnt, const uint32_t* __restrict__ offs,
    const uint32_t* __restrict__ sorted, const uint2* __restrict__ tiles, const uint32_t* __restrict__ scal,
    float* __restrict__ out, uint32_t K, uint32_t N) {
    __shared__ __attribute__((aligned(16))) uint8_t s_x[2u][kBM * kXS8];
    __shared__ __attribute__((aligned(16))) float   s_xs[2u][kMxBlk][kBM];
    __shared__ uint32_t                              s_pair[kBM];
    [[maybe_unused]] __shared__ uint32_t             s_nz_w[2u][16u];

    const uint32_t tile = blockIdx.y;
    if (tile >= scal[1]) return;
    const uint32_t n0 = blockIdx.x * kW6BN;
    if (n0 >= N) return;
    const uint2     tl   = tiles[tile];
    const uint32_t  e    = tl.x;
    const uint32_t  m0   = tl.y;
    const uint32_t  rows = min(cnt[e] - m0, kBM);
    const bool      two  = rows > 16u;
    const uint32_t  tid  = threadIdx.x;
    const uint32_t* srt  = sorted + offs[e] + m0;
    if (tid < kBM) s_pair[tid] = srt[tid < rows ? tid : 0u];

    const uint32_t  wave = tid >> 5;
    const uint32_t  lane = tid & 31u;
    const uint32_t  l16  = lane & 15u;
    const uint32_t  h    = lane >> 4;
    const uint32_t  nw   = n0 + wave * 16u + l16;
    const uint64_t  wrow = uint64_t(e) * N + nw;
    const uint2*    wp   = reinterpret_cast<const uint2*>(w + wrow * (K / 2u)) + h;
    const uint32_t* sp   = reinterpret_cast<const uint32_t*>(s + wrow * (K / 32u));

    const uint32_t sr   = tid >> 4;
    const uint32_t sub  = tid & 15u;
    const uint32_t sj   = sub >> 2;
    const uint32_t so   = sr * kXS8 + 8u * sub;
    const uint8_t* arq  = (sr < rows) ? (inter_q + uint64_t(srt[sr]) * K + 8u * sub) : nullptr;
    const float*   ars  = (sr < rows && (sub & 3u) == 0u) ? (inter_s + uint64_t(srt[sr]) * (K >> 5) + sj) : nullptr;
    const uint32_t kb_n = K / kKB;

    {
        const uint2 q  = (arq != nullptr) ? *reinterpret_cast<const uint2*>(arq) : make_uint2(0u, 0u);
        const float sc = (ars != nullptr) ? ars[0] : 0.0f;
        *reinterpret_cast<uint2*>(&s_x[0][so]) = q;
        if ((sub & 3u) == 0u) s_xs[0][sj][sr] = sc;
        if constexpr (kSkipZero) {
            const uint32_t wm = nc_wave_nz_mask((sub & 3u) == 0u, sj, sc);
            if (lane == 0u) s_nz_w[0][wave] = wm;
        }
    }
    uint2 wc[kMxBlk];
#pragma unroll
    for (uint32_t j = 0u; j < kMxBlk; ++j) wc[j] = wp[2u * j];
    uint32_t scw = sp[0];
    nc_lds_barrier();

    const v8f32 z    = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32       acc0 = z, acc1 = z;
    for (uint32_t kb = 0u; kb < kb_n; ++kb) {
        const bool     more = (kb + 1u) < kb_n;
        const uint32_t kn   = more ? kb + 1u : kb;
        const uint2    qn   = (arq != nullptr) ? *reinterpret_cast<const uint2*>(arq + kn * kKB) : make_uint2(0u, 0u);
        const float    scn_a = (ars != nullptr) ? ars[kn * kMxBlk] : 0.0f;
        uint2          wn[kMxBlk];
#pragma unroll
        for (uint32_t j = 0u; j < kMxBlk; ++j) wn[j] = wp[2u * (kMxBlk * kn + j)];
        const uint32_t scn = sp[kn];

        uint32_t nz = 0xFu;
        if constexpr (kSkipZero) {
            nz = s_nz_w[kb & 1u][l16];
            nz |= __shfl_xor(nz, 1, 32);
            nz |= __shfl_xor(nz, 2, 32);
            nz |= __shfl_xor(nz, 4, 32);
            nz |= __shfl_xor(nz, 8, 32);
        }

        const uint8_t* sx  = s_x[kb & 1u];
        const float*   sxs = &s_xs[kb & 1u][0][0];
#pragma unroll
        for (uint32_t j = 0u; j < kMxBlk; ++j) {
            if constexpr (kSkipZero) {
                if (((nz & (1u << j)) == 0u) &&
                    (static_cast<uint32_t>(__ballot(((scw >> (8u * j)) & 0xFFu) == 0xFFu)) == 0u)) {
                    continue;
                }
            }
            const v2i32    b0 = nc_e2m1x8_e4m3(wc[j].x);
            const v2i32    b1 = nc_e2m1x8_e4m3(wc[j].y);
            const uint32_t ko = 32u * j + 16u * h;
            const float    sw = nc_ue8m0((scw >> (8u * j)) & 0xFFu);
            const float4*  xs = reinterpret_cast<const float4*>(sxs + j * kBM);
            const uint4    a0 = *reinterpret_cast<const uint4*>(&sx[l16 * kXS8 + ko]);
            v8f32          blk0 = wmma_fp8(nc_v2i32(a0.x, a0.y), b0, z);
            blk0                = wmma_fp8(nc_v2i32(a0.z, a0.w), b1, blk0);
            nc_rescale_add(acc0, blk0, sw, xs[2u * h], xs[2u * h + 1u]);
            if (two) {
                const uint4 a1   = *reinterpret_cast<const uint4*>(&sx[(16u + l16) * kXS8 + ko]);
                v8f32       blk1 = wmma_fp8(nc_v2i32(a1.x, a1.y), b0, z);
                blk1             = wmma_fp8(nc_v2i32(a1.z, a1.w), b1, blk1);
                nc_rescale_add(acc1, blk1, sw, xs[4u + 2u * h], xs[4u + 2u * h + 1u]);
            }
        }
        if (more) {
            const uint32_t st                      = (kb & 1u) ^ 1u;
            *reinterpret_cast<uint2*>(&s_x[st][so]) = qn;
            if ((sub & 3u) == 0u) s_xs[st][sj][sr] = scn_a;
            if constexpr (kSkipZero) {
                const uint32_t wm = nc_wave_nz_mask((sub & 3u) == 0u, sj, scn_a);
                if (lane == 0u) s_nz_w[st][wave] = wm;
            }
            nc_lds_barrier();
        }
#pragma unroll
        for (uint32_t j = 0u; j < kMxBlk; ++j) wc[j] = wn[j];
        scw = scn;
    }

#pragma unroll
    for (uint32_t v = 0u; v < 8u; ++v) {
        const uint32_t r0 = 8u * h + v, r1 = 16u + 8u * h + v;
        if (r0 < rows) out[uint64_t(s_pair[r0]) * N + nw] = acc0[v];
        if (r1 < rows) out[uint64_t(s_pair[r1]) * N + nw] = acc1[v];
    }
}

// W4 (8-wave, 128-col) E4M3-inter fallback for N % 256 != 0 (or MAGNETO_NC_MOE_FP8_W6=0).
__global__ __launch_bounds__(kThreads) void k_nc_moe_fp8_e4m3_s1(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ w, const uint8_t* __restrict__ s,
    const uint32_t* __restrict__ cnt, const uint32_t* __restrict__ offs, const uint32_t* __restrict__ sorted,
    const uint2* __restrict__ tiles, const uint32_t* __restrict__ scal, uint8_t* __restrict__ inter_q,
    float* __restrict__ inter_s, uint32_t topk, uint32_t K, uint32_t N, float clamp_scale) {
    __shared__ __attribute__((aligned(16))) uint8_t  s_x[2u][kBM * kXS8];
    __shared__ __attribute__((aligned(16))) uint32_t s_hmax[8u][kBM];
    __shared__ __attribute__((aligned(16))) float    s_xs[2u][kMxBlk][kBM];
    __shared__ uint32_t                              s_pair[kBM];

    const uint32_t tile = blockIdx.y;
    if (tile >= scal[1]) return;
    const uint32_t n0 = blockIdx.x * kBN;
    if (n0 >= N) return;
    const uint2     tl   = tiles[tile];
    const uint32_t  e    = tl.x;
    const uint32_t  m0   = tl.y;
    const uint32_t  rows = min(cnt[e] - m0, kBM);
    const bool      two  = rows > 16u;
    const uint32_t  tid  = threadIdx.x;
    const uint32_t* srt  = sorted + offs[e] + m0;
    if (tid < kBM) s_pair[tid] = srt[tid < rows ? tid : 0u];

    const uint32_t  wave = tid >> 5;
    const uint32_t  lane = tid & 31u;
    const uint32_t  l16  = lane & 15u;
    const uint32_t  h    = lane >> 4;
    const uint32_t  nw   = n0 + wave * 16u + l16;
    const uint64_t  wrow = uint64_t(e) * N + nw;
    const uint2*    wp   = reinterpret_cast<const uint2*>(w + wrow * (K / 2u)) + h;
    const uint32_t* sp   = reinterpret_cast<const uint32_t*>(s + wrow * (K / 32u));

    const uint32_t  sr   = tid >> 3;
    const uint32_t  sub  = tid & 7u;
    const uint32_t  sj   = sub >> 1;
    const uint32_t  so   = sr * kXS8 + 16u * sub;
    const uint16_t* ar   = (sr < rows) ? (x + uint64_t(srt[sr] / topk) * K + 16u * sub) : nullptr;
    const uint32_t  kb_n = K / kKB;

    {
        float f[16];
        nc_ld_act16<true>(ar, 0u, f);
        float       sc;
        const uint4 q = nc_quant16_fp8(f, sc);
        *reinterpret_cast<uint4*>(&s_x[0][so]) = q;
        if ((sub & 1u) == 0u) s_xs[0][sj][sr] = sc;
    }
    uint2 wc[kMxBlk];
#pragma unroll
    for (uint32_t j = 0u; j < kMxBlk; ++j) wc[j] = wp[2u * j];
    uint32_t scw = sp[0];
    nc_lds_barrier();

    const v8f32 z    = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32       acc0 = z, acc1 = z;
    for (uint32_t kb = 0u; kb < kb_n; ++kb) {
        const bool     more = (kb + 1u) < kb_n;
        const uint32_t kn   = more ? kb + 1u : kb;
        float          fn[16];
        nc_ld_act16<true>(ar, kn, fn);
        uint2 wn[kMxBlk];
#pragma unroll
        for (uint32_t j = 0u; j < kMxBlk; ++j) wn[j] = wp[2u * (kMxBlk * kn + j)];
        const uint32_t scn = sp[kn];

        const uint8_t* sx  = s_x[kb & 1u];
        const float*   sxs = &s_xs[kb & 1u][0][0];
#pragma unroll
        for (uint32_t j = 0u; j < kMxBlk; ++j) {
            const v2i32    b0 = nc_e2m1x8_e4m3(wc[j].x);
            const v2i32    b1 = nc_e2m1x8_e4m3(wc[j].y);
            const uint32_t ko = 32u * j + 16u * h;
            const float    sw = nc_ue8m0((scw >> (8u * j)) & 0xFFu);
            const float4*  xs = reinterpret_cast<const float4*>(sxs + j * kBM);
            const uint4    a0 = *reinterpret_cast<const uint4*>(&sx[l16 * kXS8 + ko]);
            v8f32          blk0 = wmma_fp8(nc_v2i32(a0.x, a0.y), b0, z);
            blk0                = wmma_fp8(nc_v2i32(a0.z, a0.w), b1, blk0);
            nc_rescale_add(acc0, blk0, sw, xs[2u * h], xs[2u * h + 1u]);
            if (two) {
                const uint4 a1   = *reinterpret_cast<const uint4*>(&sx[(16u + l16) * kXS8 + ko]);
                v8f32       blk1 = wmma_fp8(nc_v2i32(a1.x, a1.y), b0, z);
                blk1             = wmma_fp8(nc_v2i32(a1.z, a1.w), b1, blk1);
                nc_rescale_add(acc1, blk1, sw, xs[4u + 2u * h], xs[4u + 2u * h + 1u]);
            }
        }
        if (more) {
            const uint32_t st = (kb & 1u) ^ 1u;
            float          sc;
            const uint4    q = nc_quant16_fp8(fn, sc);
            *reinterpret_cast<uint4*>(&s_x[st][so]) = q;
            if ((sub & 1u) == 0u) s_xs[st][sj][sr] = sc;
            nc_lds_barrier();
        }
#pragma unroll
        for (uint32_t j = 0u; j < kMxBlk; ++j) wc[j] = wn[j];
        scw = scn;
    }

    float y0[8], y1[8];
#pragma unroll
    for (uint32_t v = 0u; v < 8u; ++v) {
        const float yv    = nc_clamped_relu2(acc0[v], clamp_scale);
        y0[v]             = yv;
        const uint32_t hm = nc_max16_u32(__builtin_bit_cast(uint32_t, yv) & 0x7FFFFFFFu, lane);
        if (l16 == 0u) s_hmax[wave][8u * h + v] = hm;
    }
    if (two) {
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) {
            const float yv    = nc_clamped_relu2(acc1[v], clamp_scale);
            y1[v]             = yv;
            const uint32_t hm = nc_max16_u32(__builtin_bit_cast(uint32_t, yv) & 0x7FFFFFFFu, lane);
            if (l16 == 0u) s_hmax[wave][16u + 8u * h + v] = hm;
        }
    }
    nc_lds_barrier();
    nc_store_e4m3_subtile(y0, s_hmax, s_pair, inter_q, inter_s, n0, N, wave, l16, h, 0u, rows);
    if (two) {
        nc_store_e4m3_subtile(y1, s_hmax, s_pair, inter_q, inter_s, n0, N, wave, l16, h, 16u, rows);
    }
}

template <bool kSkipZero>
__global__ __launch_bounds__(kThreads) void k_nc_moe_fp8_e4m3_s2(
    const uint8_t* __restrict__ inter_q, const float* __restrict__ inter_s, const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ s, const uint32_t* __restrict__ cnt, const uint32_t* __restrict__ offs,
    const uint32_t* __restrict__ sorted, const uint2* __restrict__ tiles, const uint32_t* __restrict__ scal,
    float* __restrict__ out, uint32_t K, uint32_t N) {
    __shared__ __attribute__((aligned(16))) uint8_t s_x[2u][kBM * kXS8];
    __shared__ __attribute__((aligned(16))) float   s_xs[2u][kMxBlk][kBM];
    __shared__ uint32_t                              s_pair[kBM];
    [[maybe_unused]] __shared__ uint32_t             s_nz_w[2u][8u];

    const uint32_t tile = blockIdx.y;
    if (tile >= scal[1]) return;
    const uint32_t n0 = blockIdx.x * kBN;
    if (n0 >= N) return;
    const uint2     tl   = tiles[tile];
    const uint32_t  e    = tl.x;
    const uint32_t  m0   = tl.y;
    const uint32_t  rows = min(cnt[e] - m0, kBM);
    const bool      two  = rows > 16u;
    const uint32_t  tid  = threadIdx.x;
    const uint32_t* srt  = sorted + offs[e] + m0;
    if (tid < kBM) s_pair[tid] = srt[tid < rows ? tid : 0u];

    const uint32_t  wave = tid >> 5;
    const uint32_t  lane = tid & 31u;
    const uint32_t  l16  = lane & 15u;
    const uint32_t  h    = lane >> 4;
    const uint32_t  nw   = n0 + wave * 16u + l16;
    const uint64_t  wrow = uint64_t(e) * N + nw;
    const uint2*    wp   = reinterpret_cast<const uint2*>(w + wrow * (K / 2u)) + h;
    const uint32_t* sp   = reinterpret_cast<const uint32_t*>(s + wrow * (K / 32u));

    const uint32_t sr   = tid >> 3;
    const uint32_t sub  = tid & 7u;
    const uint32_t sj   = sub >> 1;
    const uint32_t so   = sr * kXS8 + 16u * sub;
    const uint8_t* arq  = (sr < rows) ? (inter_q + uint64_t(srt[sr]) * K + 16u * sub) : nullptr;
    const float*   ars  = (sr < rows && (sub & 1u) == 0u) ? (inter_s + uint64_t(srt[sr]) * (K >> 5) + sj) : nullptr;
    const uint32_t kb_n = K / kKB;

    {
        const uint4 q  = (arq != nullptr) ? *reinterpret_cast<const uint4*>(arq) : make_uint4(0u, 0u, 0u, 0u);
        const float sc = (ars != nullptr) ? ars[0] : 0.0f;
        *reinterpret_cast<uint4*>(&s_x[0][so]) = q;
        if ((sub & 1u) == 0u) s_xs[0][sj][sr] = sc;
        if constexpr (kSkipZero) {
            const uint32_t wm = nc_wave_nz_mask((sub & 1u) == 0u, sj, sc);
            if (lane == 0u) s_nz_w[0][wave] = wm;
        }
    }
    uint2 wc[kMxBlk];
#pragma unroll
    for (uint32_t j = 0u; j < kMxBlk; ++j) wc[j] = wp[2u * j];
    uint32_t scw = sp[0];
    nc_lds_barrier();

    const v8f32 z    = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32       acc0 = z, acc1 = z;
    for (uint32_t kb = 0u; kb < kb_n; ++kb) {
        const bool     more  = (kb + 1u) < kb_n;
        const uint32_t kn    = more ? kb + 1u : kb;
        const uint4    qn    = (arq != nullptr) ? *reinterpret_cast<const uint4*>(arq + kn * kKB)
                                                : make_uint4(0u, 0u, 0u, 0u);
        const float    scn_a = (ars != nullptr) ? ars[kn * kMxBlk] : 0.0f;
        uint2          wn[kMxBlk];
#pragma unroll
        for (uint32_t j = 0u; j < kMxBlk; ++j) wn[j] = wp[2u * (kMxBlk * kn + j)];
        const uint32_t scn = sp[kn];

        uint32_t nz = 0xFu;
        if constexpr (kSkipZero) {
            nz = (l16 < 8u) ? s_nz_w[kb & 1u][l16] : 0u;
            nz |= __shfl_xor(nz, 1, 32);
            nz |= __shfl_xor(nz, 2, 32);
            nz |= __shfl_xor(nz, 4, 32);
            nz |= __shfl_xor(nz, 8, 32);
        }

        const uint8_t* sx  = s_x[kb & 1u];
        const float*   sxs = &s_xs[kb & 1u][0][0];
#pragma unroll
        for (uint32_t j = 0u; j < kMxBlk; ++j) {
            if constexpr (kSkipZero) {
                if (((nz & (1u << j)) == 0u) &&
                    (static_cast<uint32_t>(__ballot(((scw >> (8u * j)) & 0xFFu) == 0xFFu)) == 0u)) {
                    continue;
                }
            }
            const v2i32    b0 = nc_e2m1x8_e4m3(wc[j].x);
            const v2i32    b1 = nc_e2m1x8_e4m3(wc[j].y);
            const uint32_t ko = 32u * j + 16u * h;
            const float    sw = nc_ue8m0((scw >> (8u * j)) & 0xFFu);
            const float4*  xs = reinterpret_cast<const float4*>(sxs + j * kBM);
            const uint4    a0 = *reinterpret_cast<const uint4*>(&sx[l16 * kXS8 + ko]);
            v8f32          blk0 = wmma_fp8(nc_v2i32(a0.x, a0.y), b0, z);
            blk0                = wmma_fp8(nc_v2i32(a0.z, a0.w), b1, blk0);
            nc_rescale_add(acc0, blk0, sw, xs[2u * h], xs[2u * h + 1u]);
            if (two) {
                const uint4 a1   = *reinterpret_cast<const uint4*>(&sx[(16u + l16) * kXS8 + ko]);
                v8f32       blk1 = wmma_fp8(nc_v2i32(a1.x, a1.y), b0, z);
                blk1             = wmma_fp8(nc_v2i32(a1.z, a1.w), b1, blk1);
                nc_rescale_add(acc1, blk1, sw, xs[4u + 2u * h], xs[4u + 2u * h + 1u]);
            }
        }
        if (more) {
            const uint32_t st                      = (kb & 1u) ^ 1u;
            *reinterpret_cast<uint4*>(&s_x[st][so]) = qn;
            if ((sub & 1u) == 0u) s_xs[st][sj][sr] = scn_a;
            if constexpr (kSkipZero) {
                const uint32_t wm = nc_wave_nz_mask((sub & 1u) == 0u, sj, scn_a);
                if (lane == 0u) s_nz_w[st][wave] = wm;
            }
            nc_lds_barrier();
        }
#pragma unroll
        for (uint32_t j = 0u; j < kMxBlk; ++j) wc[j] = wn[j];
        scw = scn;
    }

#pragma unroll
    for (uint32_t v = 0u; v < 8u; ++v) {
        const uint32_t r0 = 8u * h + v, r1 = 16u + 8u * h + v;
        if (r0 < rows) out[uint64_t(s_pair[r0]) * N + nw] = acc0[v];
        if (r1 < rows) out[uint64_t(s_pair[r1]) * N + nw] = acc1[v];
    }
}

__device__ __forceinline__ uint32_t nc_wave_incl_scan(uint32_t v) {
    const uint32_t lane = threadIdx.x & 31u;
#pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1u) {
        const uint32_t o = nc_bperm(lane >= d ? lane - d : lane, v);
        if (lane >= d) v += o;
    }
    return v;
}

__global__ __launch_bounds__(kBkThreads) void k_nc_moe_fp8_bucket(const int32_t* __restrict__ ids, uint32_t P,
                                                                   uint32_t E, uint32_t* __restrict__ cnt,
                                                                   uint32_t* __restrict__ offs,
                                                                   uint32_t* __restrict__ scal,
                                                                   uint2* __restrict__ tiles,
                                                                   uint32_t* __restrict__ pair_pos,
                                                                   uint32_t* __restrict__ sorted) {
    __shared__ uint32_t s_cnt[kBkThreads];
    __shared__ uint32_t s_off[kBkThreads];
    __shared__ uint32_t s_wt[2][kBkWaves];
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid  = tid >> 5;

    s_cnt[tid] = 0u;
    nc_lds_barrier();
    for (uint32_t p = tid; p < P; p += kBkThreads) {
        const uint32_t e = static_cast<uint32_t>(ids[p]);  // negative ids wrap to >= E
        pair_pos[p]      = e < E ? atomicAdd(&s_cnt[e], 1u) : kNoIdx;
    }
    nc_lds_barrier();

    const uint32_t c  = tid < E ? s_cnt[tid] : 0u;
    const uint32_t tc = (c + kNcMoeTileM - 1u) / kNcMoeTileM;
    const uint32_t ic = nc_wave_incl_scan(c);
    const uint32_t it = nc_wave_incl_scan(tc);
    if (lane == 31u) {
        s_wt[0][wid] = ic;
        s_wt[1][wid] = it;
    }
    nc_lds_barrier();
    uint32_t bc = 0u, bt = 0u, tot_c = 0u, tot_t = 0u;
#pragma unroll
    for (uint32_t wv = 0u; wv < kBkWaves; ++wv) {
        if (wv < wid) {
            bc += s_wt[0][wv];
            bt += s_wt[1][wv];
        }
        tot_c += s_wt[0][wv];
        tot_t += s_wt[1][wv];
    }
    const uint32_t ex_c = bc + ic - c;
    const uint32_t ex_t = bt + it - tc;
    s_off[tid]          = ex_c;
    if (tid < E) {
        cnt[tid]  = c;
        offs[tid] = ex_c;
    }
    for (uint32_t j = 0u; j < tc; ++j) tiles[ex_t + j] = make_uint2(tid, j * kNcMoeTileM);
    if (tid == 0u) {
        offs[E] = tot_c;
        scal[0] = tot_c;
        scal[1] = tot_t;
        scal[2] = 0u;
        scal[3] = 0u;
    }
    nc_lds_barrier();

    for (uint32_t p = tid; p < P; p += kBkThreads) {
        const uint32_t pos = pair_pos[p];  // written above by this same thread
        if (pos != kNoIdx) sorted[s_off[static_cast<uint32_t>(ids[p])] + pos] = p;
    }
}

// ---- [R3] Multi-CTA deterministic bucketing (histogram -> prefix-sum/tile-emit -> scatter).
// Uses `blk_hist [B][E]` temporarily inside the dead `inter` / `inter_q` region (0 B extra workspace).
// Produces bit-identical `cnt`, `offs`, `scal`, `tiles` and a valid expert-grouped `sorted` permutation -> 0-bit
// identical Stage 1, Stage 2, and Reduce outputs. ----
constexpr uint32_t kBkMultiMinP = 1024u;
constexpr uint32_t kBkMaxBlocks = 64u;

__global__ __launch_bounds__(kBkThreads) void k_nc_moe_fp8_hist(const int32_t* __restrict__ ids, uint32_t P, uint32_t E,
                                                                 uint32_t chunk, uint32_t* __restrict__ pair_pos,
                                                                 uint32_t* __restrict__ blk_hist) {
    __shared__ uint32_t s_cnt[kBkThreads];
    const uint32_t tid = threadIdx.x;
    const uint32_t b   = blockIdx.x;
    s_cnt[tid]         = 0u;
    nc_lds_barrier();
    const uint64_t p0_64 = uint64_t(b) * chunk;
    const uint32_t p0    = p0_64 < P ? static_cast<uint32_t>(p0_64) : P;
    const uint32_t p1    = (p0_64 + chunk) < P ? static_cast<uint32_t>(p0_64 + chunk) : P;
    for (uint32_t p = p0 + tid; p < p1; p += kBkThreads) {
        const uint32_t e = static_cast<uint32_t>(ids[p]);
        pair_pos[p]      = e < E ? atomicAdd(&s_cnt[e], 1u) : kNoIdx;
    }
    nc_lds_barrier();
    if (tid < E) blk_hist[uint64_t(b) * E + tid] = s_cnt[tid];
}

__global__ __launch_bounds__(kBkThreads) void k_nc_moe_fp8_scan_tiles(uint32_t E, uint32_t B,
                                                                       uint32_t* __restrict__ blk_hist,
                                                                       uint32_t* __restrict__ cnt,
                                                                       uint32_t* __restrict__ offs,
                                                                       uint32_t* __restrict__ scal,
                                                                       uint2* __restrict__ tiles) {
    __shared__ uint32_t s_wt[2][kBkWaves];
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid  = tid >> 5;

    uint32_t c = 0u;
    if (tid < E) {
        for (uint32_t b = 0u; b < B; ++b) {
            const uint64_t idx = uint64_t(b) * E + tid;
            const uint32_t h   = blk_hist[idx];
            blk_hist[idx]      = c;
            c += h;
        }
    }
    const uint32_t tc = (c + kNcMoeTileM - 1u) / kNcMoeTileM;
    const uint32_t ic = nc_wave_incl_scan(c);
    const uint32_t it = nc_wave_incl_scan(tc);
    if (lane == 31u) {
        s_wt[0][wid] = ic;
        s_wt[1][wid] = it;
    }
    nc_lds_barrier();
    uint32_t bc = 0u, bt = 0u, tot_c = 0u, tot_t = 0u;
#pragma unroll
    for (uint32_t wv = 0u; wv < kBkWaves; ++wv) {
        if (wv < wid) {
            bc += s_wt[0][wv];
            bt += s_wt[1][wv];
        }
        tot_c += s_wt[0][wv];
        tot_t += s_wt[1][wv];
    }
    const uint32_t ex_c = bc + ic - c;
    const uint32_t ex_t = bt + it - tc;
    if (tid < E) {
        cnt[tid]  = c;
        offs[tid] = ex_c;
        for (uint32_t b = 0u; b < B; ++b) blk_hist[uint64_t(b) * E + tid] += ex_c;
    }
    for (uint32_t j = 0u; j < tc; ++j) tiles[ex_t + j] = make_uint2(tid, j * kNcMoeTileM);
    if (tid == 0u) {
        offs[E] = tot_c;
        scal[0] = tot_c;
        scal[1] = tot_t;
        scal[2] = 0u;
        scal[3] = 0u;
    }
}

__global__ __launch_bounds__(kBkThreads) void k_nc_moe_fp8_scatter(const int32_t* __restrict__ ids, uint32_t P,
                                                                    uint32_t E, uint32_t chunk,
                                                                    const uint32_t* __restrict__ pair_pos,
                                                                    const uint32_t* __restrict__ blk_hist,
                                                                    uint32_t* __restrict__ sorted) {
    __shared__ uint32_t s_base[kBkThreads];
    const uint32_t tid = threadIdx.x;
    const uint32_t b   = blockIdx.x;
    if (tid < E) s_base[tid] = blk_hist[uint64_t(b) * E + tid];
    nc_lds_barrier();
    const uint64_t p0_64 = uint64_t(b) * chunk;
    const uint32_t p0    = p0_64 < P ? static_cast<uint32_t>(p0_64) : P;
    const uint32_t p1    = (p0_64 + chunk) < P ? static_cast<uint32_t>(p0_64 + chunk) : P;
    for (uint32_t p = p0 + tid; p < p1; p += kBkThreads) {
        const uint32_t pos = pair_pos[p];
        if (pos != kNoIdx) sorted[s_base[static_cast<uint32_t>(ids[p])] + pos] = p;
    }
}

// BF16 RNE store (NaN -> quiet NaN by an integer test).
__device__ __forceinline__ uint16_t nc_f2bf16(float f) {
    const uint32_t u = __builtin_bit_cast(uint32_t, f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// out[t, j] = bf16(sum_k w[t, k] * part[t * topk + k, j]), k ascending over valid ids (thread per (t, j)).
__global__ __launch_bounds__(kRdThreads) void k_nc_moe_fp8_reduce(const float* __restrict__ part,
                                                                   const int32_t* __restrict__ ids,
                                                                   const float* __restrict__ wts,
                                                                   uint16_t* __restrict__ out, uint32_t T, uint32_t E,
                                                                   uint32_t topk, uint32_t k_in) {
    const uint64_t i = uint64_t(blockIdx.x) * kRdThreads + threadIdx.x;
    if (i >= uint64_t(T) * k_in) return;
    const uint32_t t   = static_cast<uint32_t>(i / k_in);
    const uint32_t j   = static_cast<uint32_t>(i - uint64_t(t) * k_in);
    float          acc = 0.0f;
    for (uint32_t k = 0u; k < topk; ++k) {
        const uint32_t p   = t * topk + k;
        const int32_t  eid = ids[p];
        if (eid < 0 || static_cast<uint32_t>(eid) >= E) continue;
        acc = fmaf(wts[p], part[uint64_t(p) * k_in + j], acc);
    }
    out[i] = nc_f2bf16(acc);
}

// [R3] Vectorized float4-load / uint2-store reduce (4 contiguous j columns per thread, k_in % 4 == 0, 0-bit identical).
__global__ __launch_bounds__(kRdThreads) void k_nc_moe_fp8_reduce_vec4(const float* __restrict__ part,
                                                                        const int32_t* __restrict__ ids,
                                                                        const float* __restrict__ wts,
                                                                        uint16_t* __restrict__ out, uint32_t T,
                                                                        uint32_t E, uint32_t topk, uint32_t k_in) {
    const uint32_t k4 = k_in >> 2;
    const uint64_t i  = uint64_t(blockIdx.x) * kRdThreads + threadIdx.x;
    if (i >= uint64_t(T) * k4) return;
    const uint32_t t  = static_cast<uint32_t>(i / k4);
    const uint32_t j4 = static_cast<uint32_t>(i - uint64_t(t) * k4);
    float          a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t k = 0u; k < topk; ++k) {
        const uint32_t p   = t * topk + k;
        const int32_t  eid = ids[p];
        if (eid < 0 || static_cast<uint32_t>(eid) >= E) continue;
        const float  w = wts[p];
        const float4 v = reinterpret_cast<const float4*>(part + uint64_t(p) * k_in)[j4];
        a0             = fmaf(w, v.x, a0);
        a1             = fmaf(w, v.y, a1);
        a2             = fmaf(w, v.z, a2);
        a3             = fmaf(w, v.w, a3);
    }
    const uint32_t lo = uint32_t(nc_f2bf16(a0)) | (uint32_t(nc_f2bf16(a1)) << 16);
    const uint32_t hi = uint32_t(nc_f2bf16(a2)) | (uint32_t(nc_f2bf16(a3)) << 16);
    reinterpret_cast<uint2*>(out + uint64_t(t) * k_in)[j4] = make_uint2(lo, hi);
}

Status nc_hip(hipError_t err, const char* op) {
    if (err == hipSuccess) return Status::Ok();
    const char* name = hipGetErrorName(err);
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::BackendError,
                       std::string(op) + " failed: " + (name ? name : "unknown"));
}

// gfx1201 2048-wave dispatch stall (ROCm/TheRock#8634): grow grid.y (surplus tiles early-exit on scal[1]) until the
// total wave count leaves the `2048 k +- 64` window.
uint32_t nc_avoid_2048_y(uint32_t gx, uint32_t gy, uint32_t threads = kThreads) {
    const uint64_t wpr = uint64_t(gx) * (threads / 32u);
    for (uint32_t attempt = 0u; attempt < 64u && gy < 65535u; ++attempt) {
        const uint64_t total = wpr * gy;
        if (total < 1984u) return gy;
        const uint64_t rem = total & 2047u;
        if (rem > 64u && rem < 1984u) return gy;
        ++gy;
    }
    return gy;
}

Status nc_bad(const char* fn, const char* msg) {
    return Status::Err(ErrorCode::InvalidArgument, std::string(fn) + ": " + msg);
}

bool nc_aligned(const DeviceView& v, uintptr_t a) { return (reinterpret_cast<uintptr_t>(v.dev_ptr) & (a - 1u)) == 0u; }

bool nc_holds(const DeviceView& v, uint64_t bytes) { return v.valid() && v.size >= bytes; }

constexpr uint64_t kMaxGridX = 0x7FFFFFFFull;
constexpr uint64_t kMaxGridY = 65535u;

std::atomic<int> g_nc_moe_fp8_w6_override{-1};
std::atomic<int> g_nc_w10_moe_e4m3_inter_override{-1};
std::atomic<int> g_nc_r3_moe_opt_override{-1};

Status nc_launch_moe_fp8_bucket(hipStream_t st, const int32_t* ids, uint32_t P, uint32_t E, uint32_t* cnt,
                                uint32_t* offs, uint32_t* scal, uint2* tiles, uint32_t* pair_pos, uint32_t* sorted,
                                uint32_t* blk_hist, uint64_t blk_hist_bytes, const char* op) {
    if (nc_r3_moe_opt_enabled() && P > kBkMultiMinP && blk_hist != nullptr) {
        uint32_t B = (P + kBkMultiMinP - 1u) / kBkMultiMinP;
        if (B > kBkMaxBlocks) B = kBkMaxBlocks;
        if (B > 1u && uint64_t(B) * E * 4u <= blk_hist_bytes) {
            const uint32_t chunk = (P + B - 1u) / B;
            hipLaunchKernelGGL(k_nc_moe_fp8_hist, dim3(B), dim3(kBkThreads), 0, st, ids, P, E, chunk, pair_pos,
                               blk_hist);
            Status s = nc_hip(hipGetLastError(), op);
            if (!s.ok()) return s;
            hipLaunchKernelGGL(k_nc_moe_fp8_scan_tiles, dim3(1), dim3(kBkThreads), 0, st, E, B, blk_hist, cnt, offs,
                               scal, tiles);
            s = nc_hip(hipGetLastError(), op);
            if (!s.ok()) return s;
            hipLaunchKernelGGL(k_nc_moe_fp8_scatter, dim3(B), dim3(kBkThreads), 0, st, ids, P, E, chunk, pair_pos,
                               blk_hist, sorted);
            return nc_hip(hipGetLastError(), op);
        }
    }
    hipLaunchKernelGGL(k_nc_moe_fp8_bucket, dim3(1), dim3(kBkThreads), 0, st, ids, P, E, cnt, offs, scal, tiles,
                       pair_pos, sorted);
    return nc_hip(hipGetLastError(), op);
}

Status nc_launch_moe_fp8_reduce(hipStream_t st, const float* part, const int32_t* ids, const float* wts, uint16_t* out,
                                bool out_aligned8, uint32_t T, uint32_t E, uint32_t topk, uint32_t k_in,
                                const char* op) {
    if (nc_r3_moe_opt_enabled() && out_aligned8 && (k_in & 3u) == 0u) {
        const uint64_t rd_blocks = (uint64_t(T) * (k_in >> 2) + kRdThreads - 1u) / kRdThreads;
        const uint32_t rgx       = nc_avoid_2048_y(1u, static_cast<uint32_t>(rd_blocks));
        hipLaunchKernelGGL(k_nc_moe_fp8_reduce_vec4, dim3(rgx), dim3(kRdThreads), 0, st, part, ids, wts, out, T, E,
                           topk, k_in);
        return nc_hip(hipGetLastError(), op);
    }
    const uint64_t rd_blocks = (uint64_t(T) * k_in + kRdThreads - 1u) / kRdThreads;
    const uint32_t rgx       = nc_avoid_2048_y(1u, static_cast<uint32_t>(rd_blocks));
    hipLaunchKernelGGL(k_nc_moe_fp8_reduce, dim3(rgx), dim3(kRdThreads), 0, st, part, ids, wts, out, T, E, topk, k_in);
    return nc_hip(hipGetLastError(), op);
}

// One FP8 grouped stage: the W6 kernel when enabled and N is a multiple of its block width, else W4.
template <bool kS1>
void nc_launch_moe_fp8_stage(const NcMoeGroupedArgs& a, const void* act, const uint8_t* w, const uint8_t* s, float* out,
                             uint32_t K, uint32_t N) {
    const hipStream_t st    = static_cast<hipStream_t>(a.stream);
    const auto*       tiles = static_cast<const uint2*>(a.tiles);
    if (nc_moe_fp8_w6_enabled() && N % kW6BN == 0u) {
        const uint32_t gx = N / kW6BN;
        const uint32_t gy = nc_avoid_2048_y(gx, a.max_tiles, kW6Threads);
        hipLaunchKernelGGL((k_nc_moe_fp8_w6<kS1>), dim3(gx, gy), dim3(kW6Threads), 0, st, act, w, s, a.cnt, a.offs,
                           a.sorted, tiles, a.scal, out, a.topk, K, N, a.clamp_scale);
    } else {
        const uint32_t gx = N / kBN;
        const uint32_t gy = nc_avoid_2048_y(gx, a.max_tiles);
        hipLaunchKernelGGL((k_nc_moe_fp8<kS1>), dim3(gx, gy), dim3(kThreads), 0, st, act, w, s, a.cnt, a.offs, a.sorted,
                           tiles, a.scal, out, a.topk, K, N, a.clamp_scale);
    }
}

} // namespace

Status nc_moe_grouped_fp8_wmma_run(const NcMoeGroupedArgs& a) {
    if (a.max_tiles == 0u) return Status::Ok();
    nc_launch_moe_fp8_stage<true>(a, static_cast<const void*>(a.x), a.w1, a.s1, a.inter, a.k_in, a.n_inter);
    const Status s = nc_hip(hipGetLastError(), "launch_mxfp4_moe_forward_grouped_fp8(stage1)");
    if (!s.ok()) return s;
    nc_launch_moe_fp8_stage<false>(a, static_cast<const void*>(a.inter), a.w2, a.s2, a.part, a.n_inter, a.k_in);
    return nc_hip(hipGetLastError(), "launch_mxfp4_moe_forward_grouped_fp8(stage2)");
}

Status nc_moe_grouped_fp8_e4m3_inter_wmma_run(const NcMoeGroupedArgs& a) {
    if (a.max_tiles == 0u) return Status::Ok();
    const hipStream_t st    = static_cast<hipStream_t>(a.stream);
    const auto*       tiles = static_cast<const uint2*>(a.tiles);
    if (nc_moe_fp8_w6_enabled() && a.n_inter % kW6BN == 0u) {
        const uint32_t gx = a.n_inter / kW6BN;
        const uint32_t gy = nc_avoid_2048_y(gx, a.max_tiles, kW6Threads);
        hipLaunchKernelGGL(k_nc_moe_fp8_w6_e4m3_s1, dim3(gx, gy), dim3(kW6Threads), 0, st, a.x, a.w1, a.s1, a.cnt,
                           a.offs, a.sorted, tiles, a.scal, a.inter_q, a.inter_s, a.topk, a.k_in, a.n_inter,
                           a.clamp_scale);
    } else {
        const uint32_t gx = a.n_inter / kBN;
        const uint32_t gy = nc_avoid_2048_y(gx, a.max_tiles);
        hipLaunchKernelGGL(k_nc_moe_fp8_e4m3_s1, dim3(gx, gy), dim3(kThreads), 0, st, a.x, a.w1, a.s1, a.cnt, a.offs,
                           a.sorted, tiles, a.scal, a.inter_q, a.inter_s, a.topk, a.k_in, a.n_inter, a.clamp_scale);
    }
    const Status s = nc_hip(hipGetLastError(), "launch_mxfp4_moe_forward_grouped_fp8_e4m3_inter(stage1)");
    if (!s.ok()) return s;
    const bool skip_zero = nc_r3_moe_opt_enabled();
    if (nc_moe_fp8_w6_enabled() && a.k_in % kW6BN == 0u) {
        const uint32_t gx = a.k_in / kW6BN;
        const uint32_t gy = nc_avoid_2048_y(gx, a.max_tiles, kW6Threads);
        if (skip_zero) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_moe_fp8_w6_e4m3_s2<true>), dim3(gx, gy), dim3(kW6Threads), 0, st,
                               a.inter_q, a.inter_s, a.w2, a.s2, a.cnt, a.offs, a.sorted, tiles, a.scal, a.part,
                               a.n_inter, a.k_in);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_moe_fp8_w6_e4m3_s2<false>), dim3(gx, gy), dim3(kW6Threads), 0, st,
                               a.inter_q, a.inter_s, a.w2, a.s2, a.cnt, a.offs, a.sorted, tiles, a.scal, a.part,
                               a.n_inter, a.k_in);
        }
    } else {
        const uint32_t gx = a.k_in / kBN;
        const uint32_t gy = nc_avoid_2048_y(gx, a.max_tiles);
        if (skip_zero) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_moe_fp8_e4m3_s2<true>), dim3(gx, gy), dim3(kThreads), 0, st,
                               a.inter_q, a.inter_s, a.w2, a.s2, a.cnt, a.offs, a.sorted, tiles, a.scal, a.part,
                               a.n_inter, a.k_in);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_moe_fp8_e4m3_s2<false>), dim3(gx, gy), dim3(kThreads), 0, st,
                               a.inter_q, a.inter_s, a.w2, a.s2, a.cnt, a.offs, a.sorted, tiles, a.scal, a.part,
                               a.n_inter, a.k_in);
        }
    }
    return nc_hip(hipGetLastError(), "launch_mxfp4_moe_forward_grouped_fp8_e4m3_inter(stage2)");
}

Status nc_moe_grouped_wmma_run(const NcMoeGroupedArgs& a) {
    const hipStream_t st = static_cast<hipStream_t>(a.stream);
    if (a.max_tiles == 0u) return Status::Ok();
    const auto* tiles = static_cast<const uint2*>(a.tiles);
    {
        const uint32_t gx = a.n_inter / kBN;
        const uint32_t gy = nc_avoid_2048_y(gx, a.max_tiles);
        hipLaunchKernelGGL(k_nc_moe_g1, dim3(gx, gy), dim3(kThreads), 0, st, a.x, a.w1, a.s1, a.cnt, a.offs, a.sorted,
                           tiles, a.scal, a.inter, a.topk, a.k_in, a.n_inter, a.clamp_scale);
        const Status s = nc_hip(hipGetLastError(), "launch_mxfp4_moe_forward_grouped(stage1)");
        if (!s.ok()) return s;
    }
    const uint32_t gx = a.k_in / kBN;
    const uint32_t gy = nc_avoid_2048_y(gx, a.max_tiles);
    hipLaunchKernelGGL(k_nc_moe_g2, dim3(gx, gy), dim3(kThreads), 0, st, static_cast<const float*>(a.inter), a.w2, a.s2,
                       a.cnt, a.offs, a.sorted, tiles, a.scal, a.part, a.k_in, a.n_inter);
    return nc_hip(hipGetLastError(), "launch_mxfp4_moe_forward_grouped(stage2)");
}

} // namespace magneto::nemochonk::detail

namespace magneto::nemochonk {

bool nc_moe_fp8_w6_enabled() noexcept {
    const int ov = detail::g_nc_moe_fp8_w6_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_NC_MOE_FP8_W6");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return on;
}

void nc_set_moe_fp8_w6_override_for_test(int mode) noexcept {
    detail::g_nc_moe_fp8_w6_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool nc_w10_moe_e4m3_inter_enabled() noexcept {
    const int ov = detail::g_nc_w10_moe_e4m3_inter_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_NO_NC_W10_MOE_E4M3_INTER");
        return !(e != nullptr && (std::string_view(e) == "1" || std::string_view(e) == "true" ||
                                  std::string_view(e) == "on"));
    }();
    return on;
}

void nc_set_w10_moe_e4m3_inter_override_for_test(int mode) noexcept {
    detail::g_nc_w10_moe_e4m3_inter_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool nc_r3_moe_opt_enabled() noexcept {
    const int ov = detail::g_nc_r3_moe_opt_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_NO_NC_R3_MOE_OPT");
        return !(e != nullptr && (std::string_view(e) == "1" || std::string_view(e) == "true" ||
                                  std::string_view(e) == "on"));
    }();
    return on;
}

void nc_set_r3_moe_opt_override_for_test(int mode) noexcept {
    detail::g_nc_r3_moe_opt_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

// FP8 grouped prefill MoE: same validation, workspace carve and launch sequence (bucket -> stage 1 -> stage 2 ->
// k-ascending reduce) as launch_mxfp4_moe_forward_grouped (nemochonk_dsa_moe.hip); only the two GEMM stages differ.
Status launch_mxfp4_moe_forward_grouped_fp8(HipStream& stream, DeviceView x_bf16, DeviceView w1_packed_u8,
                                            DeviceView w1_scale_u8, DeviceView w2_packed_u8, DeviceView w2_scale_u8,
                                            DeviceView topk_ids_i32, DeviceView topk_weights_f32,
                                            DeviceView workspace_u8, DeviceView out_bf16, uint32_t num_tokens,
                                            uint32_t num_experts, uint32_t topk, uint32_t k_in, uint32_t n_inter_local,
                                            float clamp_scale) {
    using namespace detail;
    constexpr const char* fn = "launch_mxfp4_moe_forward_grouped_fp8";
    if (num_tokens == 0u) return Status::Ok();
    if (topk == 0u) return nc_bad(fn, "topk must be > 0");
    if (!mxfp4_moe_grouped_supported(num_experts, k_in, n_inter_local)) {
        return Status::Err(ErrorCode::Unsupported,
                           std::string(fn) + ": needs 1 <= E <= 512 and k_in, n_inter_local multiples of 128 <= 4096");
    }
    // Integer test (fast-math TU): finite and > 0  <=>  0 < bits < 0x7F800000 (sign bit clear).
    if (const uint32_t cb = __builtin_bit_cast(uint32_t, clamp_scale); cb == 0u || cb >= 0x7F800000u) {
        return nc_bad(fn, "clamp_scale must be finite > 0");
    }
    const uint64_t T = num_tokens, P = T * topk;
    if (P > 0x7FFFFFFFull) return nc_bad(fn, "num_tokens * topk overflows");
    const uint64_t max_tiles = mxfp4_moe_grouped_max_tiles(P, num_experts);
    if (max_tiles > kMaxGridY) return nc_bad(fn, "too many tiles for grid.y (num_tokens * topk too large)");
    const uint64_t E = num_experts, K = k_in, N = n_inter_local;
    if (!nc_holds(x_bf16, T * K * 2u) || !nc_holds(w1_packed_u8, E * N * (K / 2u)) ||
        !nc_holds(w1_scale_u8, E * N * (K / 32u)) || !nc_holds(w2_packed_u8, E * K * (N / 2u)) ||
        !nc_holds(w2_scale_u8, E * K * (N / 32u)) || !nc_holds(topk_ids_i32, P * 4u) ||
        !nc_holds(topk_weights_f32, P * 4u) ||
        !nc_holds(workspace_u8, mxfp4_moe_grouped_workspace_bytes(num_tokens, topk, n_inter_local, k_in, num_experts)) ||
        !nc_holds(out_bf16, T * K * 2u)) {
        return nc_bad(fn, "views too small");
    }
    if (!nc_aligned(x_bf16, 16u) || !nc_aligned(w1_packed_u8, 16u) || !nc_aligned(w2_packed_u8, 16u) ||
        !nc_aligned(w1_scale_u8, 4u) || !nc_aligned(w2_scale_u8, 4u) || !nc_aligned(topk_ids_i32, 4u) ||
        !nc_aligned(topk_weights_f32, 4u) || !nc_aligned(workspace_u8, 256u) || !nc_aligned(out_bf16, 2u)) {
        return nc_bad(fn, "alignment (x / packed weights 16 B, scales / ids 4 B, workspace 256 B) required");
    }
    const uint64_t rd_blocks = (T * K + kRdThreads - 1u) / kRdThreads;
    if (rd_blocks > kMaxGridX - 4096u) return nc_bad(fn, "reduce grid too large");

    // Carve: inter | part | sorted | pair_pos | cnt | offs | scal | tiles (every region 256 B aligned), byte-identical to
    // the BF16 grouped launcher so one workspace serves both.
    uint8_t* base = static_cast<uint8_t*>(workspace_u8.dev_ptr);
    auto     take = [&](uint64_t bytes) {
        uint8_t* p = base;
        base += nc_moe_align256(bytes);
        return p;
    };
    float*    inter    = reinterpret_cast<float*>(take(P * N * 4u));
    float*    part     = reinterpret_cast<float*>(take(P * K * 4u));
    uint32_t* sorted   = reinterpret_cast<uint32_t*>(take(P * 4u));
    uint32_t* pair_pos = reinterpret_cast<uint32_t*>(take(P * 4u));
    uint32_t* cnt      = reinterpret_cast<uint32_t*>(take(E * 4u));
    uint32_t* offs     = reinterpret_cast<uint32_t*>(take((E + 1u) * 4u));
    uint32_t* scal     = reinterpret_cast<uint32_t*>(take(16u));
    uint2*    tiles    = reinterpret_cast<uint2*>(take(max_tiles * 8u));

    const hipStream_t st = static_cast<hipStream_t>(stream.native_handle());
    Status s = nc_launch_moe_fp8_bucket(st, static_cast<const int32_t*>(topk_ids_i32.dev_ptr), static_cast<uint32_t>(P),
                                        num_experts, cnt, offs, scal, tiles, pair_pos, sorted,
                                        reinterpret_cast<uint32_t*>(inter), P * N * 4u,
                                        "launch_mxfp4_moe_forward_grouped_fp8(bucket)");
    if (!s.ok()) return s;

    NcMoeGroupedArgs a;
    a.stream      = st;
    a.x           = static_cast<const uint16_t*>(x_bf16.dev_ptr);
    a.w1          = static_cast<const uint8_t*>(w1_packed_u8.dev_ptr);
    a.s1          = static_cast<const uint8_t*>(w1_scale_u8.dev_ptr);
    a.w2          = static_cast<const uint8_t*>(w2_packed_u8.dev_ptr);
    a.s2          = static_cast<const uint8_t*>(w2_scale_u8.dev_ptr);
    a.cnt         = cnt;
    a.offs        = offs;
    a.sorted      = sorted;
    a.tiles       = tiles;
    a.scal        = scal;
    a.inter       = inter;
    a.part        = part;
    a.topk        = topk;
    a.k_in        = k_in;
    a.n_inter     = n_inter_local;
    a.max_tiles   = static_cast<uint32_t>(max_tiles);
    a.clamp_scale = clamp_scale;
    s             = nc_moe_grouped_fp8_wmma_run(a);
    if (!s.ok()) return s;

    return nc_launch_moe_fp8_reduce(st, static_cast<const float*>(part),
                                    static_cast<const int32_t*>(topk_ids_i32.dev_ptr),
                                    static_cast<const float*>(topk_weights_f32.dev_ptr),
                                    static_cast<uint16_t*>(out_bf16.dev_ptr), nc_aligned(out_bf16, 8u), num_tokens,
                                    num_experts, topk, k_in, "launch_mxfp4_moe_forward_grouped_fp8(reduce)");
}

Status launch_mxfp4_moe_forward_grouped_fp8_e4m3_inter(HipStream& stream, DeviceView x_bf16, DeviceView w1_packed_u8,
                                                       DeviceView w1_scale_u8, DeviceView w2_packed_u8,
                                                       DeviceView w2_scale_u8, DeviceView topk_ids_i32,
                                                       DeviceView topk_weights_f32, DeviceView workspace_u8,
                                                       DeviceView out_bf16, uint32_t num_tokens, uint32_t num_experts,
                                                       uint32_t topk, uint32_t k_in, uint32_t n_inter_local,
                                                       float clamp_scale) {
    using namespace detail;
    constexpr const char* fn = "launch_mxfp4_moe_forward_grouped_fp8_e4m3_inter";
    if (num_tokens == 0u) return Status::Ok();
    if (topk == 0u) return nc_bad(fn, "topk must be > 0");
    if (!mxfp4_moe_grouped_supported(num_experts, k_in, n_inter_local)) {
        return Status::Err(ErrorCode::Unsupported,
                           std::string(fn) + ": needs 1 <= E <= 512 and k_in, n_inter_local multiples of 128 <= 4096");
    }
    if (const uint32_t cb = __builtin_bit_cast(uint32_t, clamp_scale); cb == 0u || cb >= 0x7F800000u) {
        return nc_bad(fn, "clamp_scale must be finite > 0");
    }
    const uint64_t T = num_tokens, P = T * topk;
    if (P > 0x7FFFFFFFull) return nc_bad(fn, "num_tokens * topk overflows");
    const uint64_t max_tiles = mxfp4_moe_grouped_max_tiles(P, num_experts);
    if (max_tiles > kMaxGridY) return nc_bad(fn, "too many tiles for grid.y (num_tokens * topk too large)");
    const uint64_t E = num_experts, K = k_in, N = n_inter_local;
    if (!nc_holds(x_bf16, T * K * 2u) || !nc_holds(w1_packed_u8, E * N * (K / 2u)) ||
        !nc_holds(w1_scale_u8, E * N * (K / 32u)) || !nc_holds(w2_packed_u8, E * K * (N / 2u)) ||
        !nc_holds(w2_scale_u8, E * K * (N / 32u)) || !nc_holds(topk_ids_i32, P * 4u) ||
        !nc_holds(topk_weights_f32, P * 4u) ||
        !nc_holds(workspace_u8,
                  mxfp4_moe_grouped_fp8_e4m3_workspace_bytes(num_tokens, topk, n_inter_local, k_in, num_experts)) ||
        !nc_holds(out_bf16, T * K * 2u)) {
        return nc_bad(fn, "views too small");
    }
    if (!nc_aligned(x_bf16, 16u) || !nc_aligned(w1_packed_u8, 16u) || !nc_aligned(w2_packed_u8, 16u) ||
        !nc_aligned(w1_scale_u8, 4u) || !nc_aligned(w2_scale_u8, 4u) || !nc_aligned(topk_ids_i32, 4u) ||
        !nc_aligned(topk_weights_f32, 4u) || !nc_aligned(workspace_u8, 256u) || !nc_aligned(out_bf16, 2u)) {
        return nc_bad(fn, "alignment (x / packed weights 16 B, scales / ids 4 B, workspace 256 B) required");
    }
    const uint64_t rd_blocks = (T * K + kRdThreads - 1u) / kRdThreads;
    if (rd_blocks > kMaxGridX - 4096u) return nc_bad(fn, "reduce grid too large");

    // Carve: inter_q U8 [P, N] | inter_s F32 [P, N / 32] | part F32 [P, K] | sorted | pair_pos | cnt | offs | scal | tiles
    uint8_t* base = static_cast<uint8_t*>(workspace_u8.dev_ptr);
    auto     take = [&](uint64_t bytes) {
        uint8_t* p = base;
        base += nc_moe_align256(bytes);
        return p;
    };
    uint8_t*  inter_q  = take(P * N);
    float*    inter_s  = reinterpret_cast<float*>(take(P * (N / 32u) * 4u));
    float*    part     = reinterpret_cast<float*>(take(P * K * 4u));
    uint32_t* sorted   = reinterpret_cast<uint32_t*>(take(P * 4u));
    uint32_t* pair_pos = reinterpret_cast<uint32_t*>(take(P * 4u));
    uint32_t* cnt      = reinterpret_cast<uint32_t*>(take(E * 4u));
    uint32_t* offs     = reinterpret_cast<uint32_t*>(take((E + 1u) * 4u));
    uint32_t* scal     = reinterpret_cast<uint32_t*>(take(16u));
    uint2*    tiles    = reinterpret_cast<uint2*>(take(max_tiles * 8u));

    const hipStream_t st = static_cast<hipStream_t>(stream.native_handle());
    Status s = nc_launch_moe_fp8_bucket(st, static_cast<const int32_t*>(topk_ids_i32.dev_ptr), static_cast<uint32_t>(P),
                                        num_experts, cnt, offs, scal, tiles, pair_pos, sorted,
                                        reinterpret_cast<uint32_t*>(inter_q), P * N,
                                        "launch_mxfp4_moe_forward_grouped_fp8_e4m3_inter(bucket)");
    if (!s.ok()) return s;

    NcMoeGroupedArgs a;
    a.stream      = st;
    a.x           = static_cast<const uint16_t*>(x_bf16.dev_ptr);
    a.w1          = static_cast<const uint8_t*>(w1_packed_u8.dev_ptr);
    a.s1          = static_cast<const uint8_t*>(w1_scale_u8.dev_ptr);
    a.w2          = static_cast<const uint8_t*>(w2_packed_u8.dev_ptr);
    a.s2          = static_cast<const uint8_t*>(w2_scale_u8.dev_ptr);
    a.cnt         = cnt;
    a.offs        = offs;
    a.sorted      = sorted;
    a.tiles       = tiles;
    a.scal        = scal;
    a.inter_q     = inter_q;
    a.inter_s     = inter_s;
    a.part        = part;
    a.topk        = topk;
    a.k_in        = k_in;
    a.n_inter     = n_inter_local;
    a.max_tiles   = static_cast<uint32_t>(max_tiles);
    a.clamp_scale = clamp_scale;
    s             = nc_moe_grouped_fp8_e4m3_inter_wmma_run(a);
    if (!s.ok()) return s;

    return nc_launch_moe_fp8_reduce(st, static_cast<const float*>(part),
                                    static_cast<const int32_t*>(topk_ids_i32.dev_ptr),
                                    static_cast<const float*>(topk_weights_f32.dev_ptr),
                                    static_cast<uint16_t*>(out_bf16.dev_ptr), nc_aligned(out_bf16, 8u), num_tokens,
                                    num_experts, topk, k_in, "launch_mxfp4_moe_forward_grouped_fp8_e4m3_inter(reduce)");
}

} // namespace magneto::nemochonk
