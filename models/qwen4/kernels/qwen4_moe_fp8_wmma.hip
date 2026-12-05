// models/qwen4/kernels/qwen4_moe_fp8_wmma.hip — Qwen4 routed-MoE Class F (prefill, fast-math TU: `*_wmma*.hip`).
//
// Grouped BF16 WMMA with in-register FP8 -> BF16 weight dequant (G1-Q fallback: activations stay exact BF16,
// zero activation-quantization loss) over the device-built tile list (expert e, sorted-pair slice [m0, m0 + 32)):
//   1. k_moe_gate_up_wmma: D[n][m] = W[e][n][:] . x[m][:]  (A = weights, B = activations), per 128-K block the
//      8 WMMA steps (`v_wmma_f32_16x16x16_bf16`) accumulate into a fresh FP32 accumulator, which is then scaled by
//      weight_scale_inv[n/128, kb] and added to the running FP32 sum. mid = bf16(silu(g) * u).
//   2. k_moe_down_wmma  : same mainloop over mid; unweighted FP32 partials part[pair, n] (combined in ascending k
//      by the IEEE-strict TU, zero float atomics).
// E4M3FN -> BF16 is exact (<= 4 mantissa bits vs 7), so only the BF16 rounding of x / mid remains.
//
// K permutation: WMMA sums over K, so any K ordering shared by A and B is exact. A lane (row l & 15, half
// h = l >> 4) loads 16 contiguous FP8 weights per 32-element K group (offset 32 j + 16 h) and the matching 16
// BF16 activations (two uint4), and feeds elements [0, 8) to the first K=16 step and [8, 16) to the second. No LDS
// is used (fragments are loaded straight from global/L1/L2), so there are no barriers. Accumulator layout:
// acc[v] of lane l = D[row 8 h + v][col l & 15], i.e. n = 8 h + v (weights = A) and activation row m = l & 15.

#include "qwen4_moe_internal.hpp"

#include "common.cuh"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>

namespace magneto::qwen4 {
namespace {

using kernels::f2bf_rne;

typedef float  v8f32 __attribute__((ext_vector_type(8)));
typedef float  v2f32 __attribute__((ext_vector_type(2)));
typedef __bf16 v8bf16 __attribute__((ext_vector_type(8)));

constexpr uint32_t kBM   = kQ4MoeTileM;  // 32 sorted-pair rows per tile (2 WMMA M-subtiles)
constexpr uint32_t kBN   = 128u;         // output columns per block (8 waves x 16)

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

__global__ __launch_bounds__(256) void k_moe_gate_up_wmma(
    const uint16_t* __restrict__ x, const uint32_t* __restrict__ cnt,
    const uint32_t* __restrict__ offs, const uint32_t* __restrict__ sorted, const uint2* __restrict__ tiles,
    const uint32_t* __restrict__ scal, const uint8_t* __restrict__ gw, const float* __restrict__ gs,
    const uint8_t* __restrict__ uw, const float* __restrict__ us, uint16_t* __restrict__ mid, uint32_t hidden,
    uint32_t inter, uint32_t topk) {
    const uint32_t tile = blockIdx.y;
    if (tile >= scal[1]) return;
    const uint32_t n0 = blockIdx.x * kBN;
    if (n0 >= inter) return;
    const uint2    tl   = tiles[tile];
    const uint32_t e    = tl.x;
    const uint32_t m0   = tl.y;
    const uint32_t rows = min(cnt[e] - m0, kBM);

    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t l16  = lane & 15u;
    const uint32_t h    = lane >> 4;
    const uint32_t kb_n = hidden / kQ4Fp8Block;
    const uint32_t nw0  = n0 + wave * 16u;  // < inter (inter % 128 == 0)

    const bool     ok0 = l16 < rows;
    const bool     ok1 = (16u + l16) < rows;
    const uint32_t p0  = sorted[offs[e] + m0 + (ok0 ? l16 : 0u)];
    const uint32_t p1  = sorted[offs[e] + m0 + (ok1 ? 16u + l16 : 0u)];
    const uint32_t t0  = p0 / topk;
    const uint32_t t1  = p1 / topk;
    const uint16_t* xp0 = x + uint64_t(t0) * hidden + h * 16u;
    const uint16_t* xp1 = x + uint64_t(t1) * hidden + h * 16u;

    const uint64_t wrow = (uint64_t(e) * inter + nw0 + l16) * hidden + h * 16u;
    const uint8_t* gp   = gw + wrow;
    const uint8_t* up   = uw + wrow;
    const uint64_t srow = (uint64_t(e) * (inter / kQ4Fp8Block) + (nw0 / kQ4Fp8Block)) * kb_n;
    const float*   gsr  = gs + srow;
    const float*   usr  = us + srow;

    const v8f32 z = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32 ag0 = z, ag1 = z, au0 = z, au1 = z;
    for (uint32_t kb = 0u; kb < kb_n; ++kb) {
        v8f32 bg0 = z, bg1 = z, bu0 = z, bu1 = z;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t ko = kb * kQ4Fp8Block + j * 32u;
            const uint4    wg = *reinterpret_cast<const uint4*>(gp + ko);
            const uint4    wu = *reinterpret_cast<const uint4*>(up + ko);
            // K elements [0, 8) of this lane's 16-wide group
            const v8bf16 x0a = u4_to_v8bf16(*reinterpret_cast<const uint4*>(xp0 + ko));
            const v8bf16 x1a = u4_to_v8bf16(*reinterpret_cast<const uint4*>(xp1 + ko));
            const v8bf16 wga = fp8_decode8_to_v8bf16(make_uint2(wg.x, wg.y));
            const v8bf16 wua = fp8_decode8_to_v8bf16(make_uint2(wu.x, wu.y));
            bg0 = wmma_bf16(wga, x0a, bg0);
            bg1 = wmma_bf16(wga, x1a, bg1);
            bu0 = wmma_bf16(wua, x0a, bu0);
            bu1 = wmma_bf16(wua, x1a, bu1);
            // K elements [8, 16)
            const v8bf16 x0b = u4_to_v8bf16(*reinterpret_cast<const uint4*>(xp0 + ko + 8u));
            const v8bf16 x1b = u4_to_v8bf16(*reinterpret_cast<const uint4*>(xp1 + ko + 8u));
            const v8bf16 wgb = fp8_decode8_to_v8bf16(make_uint2(wg.z, wg.w));
            const v8bf16 wub = fp8_decode8_to_v8bf16(make_uint2(wu.z, wu.w));
            bg0 = wmma_bf16(wgb, x0b, bg0);
            bg1 = wmma_bf16(wgb, x1b, bg1);
            bu0 = wmma_bf16(wub, x0b, bu0);
            bu1 = wmma_bf16(wub, x1b, bu1);
        }
        const float wsg = gsr[kb];
        const float wsu = usr[kb];
        ag0 += bg0 * wsg;
        ag1 += bg1 * wsg;
        au0 += bu0 * wsu;
        au1 += bu1 * wsu;
    }
    const uint32_t ncol = nw0 + h * 8u;
    if (ok0) store_mid8(mid + uint64_t(p0) * inter + ncol, ag0, au0);
    if (ok1) store_mid8(mid + uint64_t(p1) * inter + ncol, ag1, au1);
}

// ---------------------------------------------------------------------------------------------------------
// Down: grid (H / 128, max_tiles); wave w -> n subtile [n0 + 16 w, +16); K = I (BF16 mid of the pair rows).
// ---------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void store_part8(float* dst, v8f32 a) {
    *reinterpret_cast<float4*>(dst)     = make_float4(a[0], a[1], a[2], a[3]);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(a[4], a[5], a[6], a[7]);
}

__global__ __launch_bounds__(256) void k_moe_down_wmma(
    const uint16_t* __restrict__ mid, const uint32_t* __restrict__ cnt,
    const uint32_t* __restrict__ offs, const uint32_t* __restrict__ sorted, const uint2* __restrict__ tiles,
    const uint32_t* __restrict__ scal, const uint8_t* __restrict__ dw, const float* __restrict__ ds,
    float* __restrict__ part, uint32_t hidden, uint32_t inter) {
    const uint32_t tile = blockIdx.y;
    if (tile >= scal[1]) return;
    const uint32_t n0 = blockIdx.x * kBN;
    if (n0 >= hidden) return;
    const uint2    tl   = tiles[tile];
    const uint32_t e    = tl.x;
    const uint32_t m0   = tl.y;
    const uint32_t rows = min(cnt[e] - m0, kBM);

    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t l16  = lane & 15u;
    const uint32_t h    = lane >> 4;
    const uint32_t ib_n = inter / kQ4Fp8Block;
    const uint32_t nw0  = n0 + wave * 16u;

    const bool     ok0 = l16 < rows;
    const bool     ok1 = (16u + l16) < rows;
    const uint32_t p0  = sorted[offs[e] + m0 + (ok0 ? l16 : 0u)];
    const uint32_t p1  = sorted[offs[e] + m0 + (ok1 ? 16u + l16 : 0u)];
    const uint16_t* xp0 = mid + uint64_t(p0) * inter + h * 16u;
    const uint16_t* xp1 = mid + uint64_t(p1) * inter + h * 16u;

    const uint8_t* wp  = dw + (uint64_t(e) * hidden + nw0 + l16) * inter + h * 16u;
    const float*   wsr = ds + (uint64_t(e) * (hidden / kQ4Fp8Block) + (nw0 / kQ4Fp8Block)) * ib_n;

    const v8f32 z = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32 a0 = z, a1 = z;
    for (uint32_t ib = 0u; ib < ib_n; ++ib) {
        v8f32 b0 = z, b1 = z;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t ko = ib * kQ4Fp8Block + j * 32u;
            const uint4    w4 = *reinterpret_cast<const uint4*>(wp + ko);
            const v8bf16 x0a = u4_to_v8bf16(*reinterpret_cast<const uint4*>(xp0 + ko));
            const v8bf16 x1a = u4_to_v8bf16(*reinterpret_cast<const uint4*>(xp1 + ko));
            const v8bf16 wa  = fp8_decode8_to_v8bf16(make_uint2(w4.x, w4.y));
            b0 = wmma_bf16(wa, x0a, b0);
            b1 = wmma_bf16(wa, x1a, b1);
            const v8bf16 x0b = u4_to_v8bf16(*reinterpret_cast<const uint4*>(xp0 + ko + 8u));
            const v8bf16 x1b = u4_to_v8bf16(*reinterpret_cast<const uint4*>(xp1 + ko + 8u));
            const v8bf16 wb  = fp8_decode8_to_v8bf16(make_uint2(w4.z, w4.w));
            b0 = wmma_bf16(wb, x0b, b0);
            b1 = wmma_bf16(wb, x1b, b1);
        }
        const float ws = wsr[ib];
        a0 += b0 * ws;
        a1 += b1 * ws;
    }
    const uint32_t ncol = nw0 + h * 8u;
    if (ok0) store_part8(part + uint64_t(p0) * hidden + ncol, a0);
    if (ok1) store_part8(part + uint64_t(p1) * hidden + ncol, a1);
}

Status hip_err(hipError_t err, const char* op) {
    if (err == hipSuccess) return Status::Ok();
    const char* name = hipGetErrorName(err);
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::HipError,
                       std::string(op) + " failed: " + (name ? name : "unknown"));
}

} // namespace

namespace detail {

Status moe_class_f_run(const MoeClassFArgs& a) {
    const auto st = static_cast<hipStream_t>(a.stream);
    const uint64_t pairs = uint64_t(a.tokens) * a.topk;
    if (pairs == 0u) return Status::Ok();
    constexpr uint32_t kWpb = 8u;  // waves per block (256 threads)
    const uint32_t H = a.hidden, I = a.inter;
    const uint32_t max_tiles = moe_max_tiles(pairs, a.num_experts);

    // 1. gate / up WMMA
    {
        const uint32_t gx = I / kBN;
        const uint32_t gy = moe_grid_avoid_stall(gx, max_tiles, kWpb);
        hipLaunchKernelGGL(k_moe_gate_up_wmma, dim3(gx, gy), dim3(256), 0, st, a.x, a.cnt, a.offs, a.sorted,
                           static_cast<const uint2*>(a.tiles), a.scal, a.gate_w, a.gate_s, a.up_w, a.up_s, a.mid, H, I,
                           a.topk);
    }
    // 2. down WMMA
    {
        const uint32_t gx = H / kBN;
        const uint32_t gy = moe_grid_avoid_stall(gx, max_tiles, kWpb);
        hipLaunchKernelGGL(k_moe_down_wmma, dim3(gx, gy), dim3(256), 0, st, static_cast<const uint16_t*>(a.mid), a.cnt,
                           a.offs, a.sorted, static_cast<const uint2*>(a.tiles), a.scal, a.down_w, a.down_s, a.part, H, I);
    }
    return hip_err(hipGetLastError(), "moe_class_f_run");
}

} // namespace detail
} // namespace magneto::qwen4
