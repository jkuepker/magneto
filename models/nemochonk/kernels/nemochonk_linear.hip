// models/nemochonk/kernels/nemochonk_linear.hip -- NemoChonk trunk linear ops (IEEE-strict TU: NOT `*_wmma*`, so
// cmake/HipR9700.cmake compiles it with `-fno-fast-math -ffp-contract=off`; every FMA below is an explicit fmaf).
//
// Contract: nemochonk_linear.hpp. gfx1201 wave32 discipline: __launch_bounds__ on every kernel, LDS-only barriers
// (nc_lds_barrier, never __syncthreads()), no float atomics, register arrays only indexed with compile-time indices
// after full unrolling (PRIV = 0), segment descriptors selected with an unrolled constant-index scan (no dynamic
// indexing of the by-value kernel argument).

#include "nemochonk_linear.hpp"
#include "nemochonk_p2p.hpp"  // W4 GEMV knob declarations (nc_gemv_w4_*)

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>

namespace magneto::nemochonk {
namespace {

constexpr uint32_t kWave = 32u;
constexpr uint32_t kNone = 0xFFFFFFFFu;

// =====================================================================================================================
// Device helpers
// =====================================================================================================================
__device__ __forceinline__ void nc_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ uint32_t nc_lane() { return threadIdx.x & (kWave - 1u); }

__device__ __forceinline__ uint32_t nc_bperm(uint32_t src_lane, uint32_t v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>(src_lane << 2), static_cast<int>(v)));
#else
    (void)src_lane;
    return v;
#endif
}

__device__ __forceinline__ uint32_t nc_xor_u(uint32_t v, uint32_t m) { return nc_bperm(nc_lane() ^ m, v); }

__device__ __forceinline__ float nc_xor_f(float v, uint32_t m) {
    return __builtin_bit_cast(float, nc_xor_u(__builtin_bit_cast(uint32_t, v), m));
}

[[maybe_unused]] __device__ __forceinline__ float nc_wave_sum(float v) {
#pragma unroll
    for (uint32_t m = 16u; m >= 1u; m >>= 1u) v += nc_xor_f(v, m);
    return v;
}

__device__ __forceinline__ float nc_bf16_lo(uint32_t u) { return __builtin_bit_cast(float, u << 16); }
__device__ __forceinline__ float nc_bf16_hi(uint32_t u) { return __builtin_bit_cast(float, u & 0xFFFF0000u); }

__device__ __forceinline__ uint32_t nc_f2bf16(float f) {
    const uint32_t u = __builtin_bit_cast(uint32_t, f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (u >> 16) | 0x0040u;  // quiet NaN
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;                      // RNE
}

__device__ __forceinline__ uint32_t nc_pack_bf16x2(float lo, float hi) { return nc_f2bf16(lo) | (nc_f2bf16(hi) << 16); }

// 8 BF16 (uint4) -> 8 F32.
__device__ __forceinline__ void nc_bf16x8(const uint4& u, float (&f)[8]) {
    f[0] = nc_bf16_lo(u.x);
    f[1] = nc_bf16_hi(u.x);
    f[2] = nc_bf16_lo(u.y);
    f[3] = nc_bf16_hi(u.y);
    f[4] = nc_bf16_lo(u.z);
    f[5] = nc_bf16_hi(u.z);
    f[6] = nc_bf16_lo(u.w);
    f[7] = nc_bf16_hi(u.w);
}

// 4 OCP E4M3FN bytes (one uint32) -> 4 exact F32 (gfx12 v_cvt_pk_f32_fp8; exact software decode elsewhere).
[[maybe_unused]] __device__ __forceinline__ float nc_fp8_sw(uint32_t b) {
    const uint32_t s = (b & 0x80u) << 24, e = (b >> 3) & 0xFu, m = b & 7u;
    if (e == 0xFu && m == 7u) return __builtin_bit_cast(float, 0x7FC00000u);
    if (e == 0u) {
        const float v = static_cast<float>(m) * (1.0f / 512.0f);
        return s != 0u ? -v : v;
    }
    return __builtin_bit_cast(float, s | ((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ void nc_fp8x4(uint32_t w, float& a, float& b, float& c, float& d) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    typedef float v2f __attribute__((ext_vector_type(2)));
    const v2f lo = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(w), false);
    const v2f hi = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(w), true);
    a = lo[0], b = lo[1], c = hi[0], d = hi[1];
#else
    a = nc_fp8_sw(w & 0xFFu), b = nc_fp8_sw((w >> 8) & 0xFFu), c = nc_fp8_sw((w >> 16) & 0xFFu), d = nc_fp8_sw(w >> 24);
#endif
}

// 4 F32 (already scaled into +-448) -> 4 OCP E4M3FN bytes, RNE, saturating clamp.
__device__ __forceinline__ uint32_t nc_pack_fp8x4(float a, float b, float c, float d) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    const float ca = fminf(fmaxf(a, -448.0f), 448.0f);
    const float cb = fminf(fmaxf(b, -448.0f), 448.0f);
    const float cc = fminf(fmaxf(c, -448.0f), 448.0f);
    const float cd = fminf(fmaxf(d, -448.0f), 448.0f);
    int pk = __builtin_amdgcn_cvt_pk_fp8_f32(ca, cb, 0, false);
    pk     = __builtin_amdgcn_cvt_pk_fp8_f32(cc, cd, pk, true);
    return static_cast<uint32_t>(pk);
#else
    (void)a, (void)b, (void)c, (void)d;
    return 0u;  // host pass only (gfx1201 is the only device target)
#endif
}

// =====================================================================================================================
// 1. Per-row FP8 quantization (one 256-thread block per row) and FP8 -> BF16 dequant (grid-stride, 16 / thread).
// =====================================================================================================================
constexpr uint32_t kQThreads = 256u;

__global__ __launch_bounds__(kQThreads) void k_nc_fp8_quant_rows(const uint4* __restrict__ w, uint4* __restrict__ q,
                                                                  float* __restrict__ scale, uint32_t cols) {
    __shared__ float s_max[kQThreads / kWave];
    const uint32_t row  = blockIdx.x;
    const uint32_t c16  = cols / 16u;
    const uint4*   wr   = w + uint64_t(row) * (cols / 8u);
    float          amax = 0.0f;
    for (uint32_t i = threadIdx.x; i < cols / 8u; i += kQThreads) {
        float f[8];
        nc_bf16x8(wr[i], f);
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) amax = fmaxf(amax, fabsf(f[j]));
    }
#pragma unroll
    for (uint32_t m = 16u; m >= 1u; m >>= 1u) amax = fmaxf(amax, nc_xor_f(amax, m));
    if (nc_lane() == 0u) s_max[threadIdx.x >> 5] = amax;
    nc_lds_barrier();
    amax = s_max[0];
#pragma unroll
    for (uint32_t i = 1u; i < kQThreads / kWave; ++i) amax = fmaxf(amax, s_max[i]);
    const bool  ok  = amax > 0.0f && amax <= 3.4028234663852886e38f;
    const float inv = ok ? 448.0f / amax : 0.0f;
    if (threadIdx.x == 0u) scale[row] = ok ? amax / 448.0f : 0.0f;
    uint4* qr = q + uint64_t(row) * c16;
    for (uint32_t i = threadIdx.x; i < c16; i += kQThreads) {
        float a[8], b[8];
        nc_bf16x8(wr[2u * i], a);
        nc_bf16x8(wr[2u * i + 1u], b);
        uint4 o;
        o.x   = nc_pack_fp8x4(a[0] * inv, a[1] * inv, a[2] * inv, a[3] * inv);
        o.y   = nc_pack_fp8x4(a[4] * inv, a[5] * inv, a[6] * inv, a[7] * inv);
        o.z   = nc_pack_fp8x4(b[0] * inv, b[1] * inv, b[2] * inv, b[3] * inv);
        o.w   = nc_pack_fp8x4(b[4] * inv, b[5] * inv, b[6] * inv, b[7] * inv);
        qr[i] = o;
    }
}

__global__ __launch_bounds__(kQThreads) void k_nc_fp8_dequant(const uint4* __restrict__ q, const float* __restrict__ scale,
                                                               uint4* __restrict__ out, uint64_t chunks, uint32_t c16) {
    const uint64_t step = uint64_t(gridDim.x) * kQThreads;
    for (uint64_t g = uint64_t(blockIdx.x) * kQThreads + threadIdx.x; g < chunks; g += step) {
        const uint64_t row = g / c16;
        const float    s   = scale[row];
        const uint4    u   = q[g];
        float          f[16];
        nc_fp8x4(u.x, f[0], f[1], f[2], f[3]);
        nc_fp8x4(u.y, f[4], f[5], f[6], f[7]);
        nc_fp8x4(u.z, f[8], f[9], f[10], f[11]);
        nc_fp8x4(u.w, f[12], f[13], f[14], f[15]);
        uint4 a, b;
        a.x            = nc_pack_bf16x2(f[0] * s, f[1] * s);
        a.y            = nc_pack_bf16x2(f[2] * s, f[3] * s);
        a.z            = nc_pack_bf16x2(f[4] * s, f[5] * s);
        a.w            = nc_pack_bf16x2(f[6] * s, f[7] * s);
        b.x            = nc_pack_bf16x2(f[8] * s, f[9] * s);
        b.y            = nc_pack_bf16x2(f[10] * s, f[11] * s);
        b.z            = nc_pack_bf16x2(f[12] * s, f[13] * s);
        b.w            = nc_pack_bf16x2(f[14] * s, f[15] * s);
        out[2u * g]      = a;
        out[2u * g + 1u] = b;
    }
}

// =====================================================================================================================
// 2. Grouped decode GEMV. Block = 8 waves of ONE segment. A row is owned by a group of L = seg.lpr lanes (L in
//    {8, 16, 32}, a function of the segment's K only); a wave holds 32 / L groups x kRW rows each. Lane g of a group
//    accumulates the 16-element chunks c = g, g + L, ... of its rows (weights decoded to F32 once per chunk, reused for
//    every activation row m): acc[r][m] = fmaf chain; then a fixed xor butterfly over the L lanes; the group's lane
//    (r * kM + m) % L stores (* scale[row] for FP8).
//    kLds (kM >= 4): x [kM, KC] is staged per K chunk into dynamic LDS as BF16 (KC = min(K, 16384 / kM), a multiple of
//    512 when K > KC, so the lane -> chunk mapping over the WHOLE row is unchanged). !kLds (kM <= 2): x is read straight
//    from global memory (L0 / L2 resident, shared by every block): no staging, no barrier, weight loads start at once.
// =====================================================================================================================
constexpr uint32_t kGvThreads = 256u;
constexpr uint32_t kGvWaves   = kGvThreads / kWave;
constexpr uint32_t kGvLdsElems = 16384u;  // BF16 elements of LDS x staging (32 KiB) at kM = 16

struct NcGemvDevSeg {
    const void*     w;
    const float*    scale;
    void*           out;
    const uint16_t* x;
    uint32_t        K;
    uint32_t        n;
    uint32_t        ldc;
    uint32_t        fp8;
    uint32_t        out_f32;
    uint32_t        lpr;        // lanes per row (8 / 16 / 32)
    uint32_t        blk_begin;
    uint32_t        rpb;        // rows per block = 8 * (32 / lpr) * kRW
};

struct NcGemvDevParams {
    uint32_t     M;
    uint32_t     nseg;
    uint32_t     total_blocks;
    uint32_t     pad;
    NcGemvDevSeg seg[kNcGemvMaxSegs];
};

// Lanes per output row from K alone (keeps rows_exact independent of M, grouping and tiling).
inline uint32_t nc_gemv_lpr(uint32_t K) { return K >= 1536u ? 32u : (K >= 512u ? 16u : 8u); }

template <uint32_t kM, uint32_t kRW, bool kFp8, bool kLds>
__device__ __forceinline__ void nc_gemv_body(const NcGemvDevParams& prm, const NcGemvDevSeg& sg, uint4* s_x,
                                             uint32_t row0, uint32_t g, float (&acc)[kRW][kM]) {
    const uint32_t K = sg.K, L = sg.lpr;
    const uint32_t KC  = kLds ? (K < kGvLdsElems / kM ? K : kGvLdsElems / kM) : K;
    const uint32_t kc8 = KC / 8u;
    for (uint32_t kc0 = 0u; kc0 < K; kc0 += KC) {
        const uint32_t len = K - kc0 < KC ? K - kc0 : KC;  // multiple of 16
        if constexpr (kLds) {
            const uint32_t l8 = len / 8u;
            if (kc0 != 0u) nc_lds_barrier();  // every wave finished the previous chunk
            for (uint32_t i = threadIdx.x; i < kM * l8; i += kGvThreads) {
                const uint32_t m = i / l8, c = i - m * l8;
                uint4          v = make_uint4(0u, 0u, 0u, 0u);
                if (m < prm.M) v = *reinterpret_cast<const uint4*>(sg.x + uint64_t(m) * K + kc0 + 8u * c);
                s_x[m * kc8 + c] = v;
            }
            nc_lds_barrier();
        }
#pragma unroll 2
        for (uint32_t c16 = g; c16 < len / 16u; c16 += L) {
            const uint32_t k = kc0 + 16u * c16;
            float          wf[kRW][16];
#pragma unroll
            for (uint32_t r = 0u; r < kRW; ++r) {
                const uint32_t row = row0 + r;
                if (row < sg.n) {
                    if constexpr (kFp8) {
                        const uint4 u = *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(sg.w) +
                                                                        uint64_t(row) * K + k);
                        nc_fp8x4(u.x, wf[r][0], wf[r][1], wf[r][2], wf[r][3]);
                        nc_fp8x4(u.y, wf[r][4], wf[r][5], wf[r][6], wf[r][7]);
                        nc_fp8x4(u.z, wf[r][8], wf[r][9], wf[r][10], wf[r][11]);
                        nc_fp8x4(u.w, wf[r][12], wf[r][13], wf[r][14], wf[r][15]);
                    } else {
                        const uint4* p = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(sg.w) +
                                                                        uint64_t(row) * K + k);
                        float a[8], b[8];
                        nc_bf16x8(p[0], a);
                        nc_bf16x8(p[1], b);
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            wf[r][j]      = a[j];
                            wf[r][8u + j] = b[j];
                        }
                    }
                } else {
#pragma unroll
                    for (uint32_t j = 0u; j < 16u; ++j) wf[r][j] = 0.0f;
                }
            }
#pragma unroll
            for (uint32_t m = 0u; m < kM; ++m) {
                float xa[8], xb[8];
                if constexpr (kLds) {
                    nc_bf16x8(s_x[m * kc8 + 2u * c16], xa);
                    nc_bf16x8(s_x[m * kc8 + 2u * c16 + 1u], xb);
                } else {
                    // rows m >= M read row 0 (valid memory; their accumulators are never stored)
                    const uint4* xp =
                        reinterpret_cast<const uint4*>(sg.x + uint64_t(m < prm.M ? m : 0u) * K + k);
                    nc_bf16x8(xp[0], xa);
                    nc_bf16x8(xp[1], xb);
                }
#pragma unroll
                for (uint32_t r = 0u; r < kRW; ++r) {
                    float s = acc[r][m];
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) s = fmaf(wf[r][j], xa[j], s);
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) s = fmaf(wf[r][8u + j], xb[j], s);
                    acc[r][m] = s;
                }
            }
        }
    }
}

template <uint32_t kM, uint32_t kRW, bool kLds>
__global__ __launch_bounds__(kGvThreads) void k_nc_gemv(const NcGemvDevParams prm) {
    extern __shared__ uint4 s_gv[];
    const uint32_t b = blockIdx.x;
    if (b >= prm.total_blocks) return;  // padded grid (2048-wave stall avoidance); block-uniform, before any barrier
    NcGemvDevSeg sg = prm.seg[0];
#pragma unroll
    for (uint32_t i = 1u; i < kNcGemvMaxSegs; ++i) {
        if (i < prm.nseg && prm.seg[i].blk_begin <= b) sg = prm.seg[i];
    }
    const uint32_t wid  = threadIdx.x >> 5;
    const uint32_t lane = nc_lane();
    const uint32_t L    = sg.lpr;
    const uint32_t q    = lane / L;            // group (row set) inside the wave
    const uint32_t g    = lane - q * L;        // lane inside the group
    const uint32_t rpw  = (kWave / L) * kRW;   // rows per wave
    const uint32_t row0 = (b - sg.blk_begin) * sg.rpb + wid * rpw + q * kRW;

    float acc[kRW][kM];
#pragma unroll
    for (uint32_t r = 0u; r < kRW; ++r) {
#pragma unroll
        for (uint32_t m = 0u; m < kM; ++m) acc[r][m] = 0.0f;
    }
    if (sg.fp8 != 0u) {
        nc_gemv_body<kM, kRW, true, kLds>(prm, sg, s_gv, row0, g, acc);
    } else {
        nc_gemv_body<kM, kRW, false, kLds>(prm, sg, s_gv, row0, g, acc);
    }

    const uint32_t ldc = sg.ldc;
#pragma unroll
    for (uint32_t r = 0u; r < kRW; ++r) {
        const uint32_t row = row0 + r;
#pragma unroll
        for (uint32_t m = 0u; m < kM; ++m) {
            float v = acc[r][m];
            for (uint32_t msk = L >> 1; msk >= 1u; msk >>= 1u) v += nc_xor_f(v, msk);  // wave-uniform L
            if (g == ((r * kM + m) & (L - 1u)) && row < sg.n && m < prm.M) {
                const float y = sg.fp8 != 0u ? v * sg.scale[row] : v;
                const uint64_t o = uint64_t(m) * ldc + row;
                if (sg.out_f32 != 0u) {
                    static_cast<float*>(sg.out)[o] = y;
                } else {
                    static_cast<uint16_t*>(sg.out)[o] = static_cast<uint16_t>(nc_f2bf16(y));
                }
            }
        }
    }
}

// =====================================================================================================================
// 2'. [W4] Grouped decode GEMV, MAGNETO_NC_GEMV_W4 (default on; "0" = the legacy kernel above). Same block / lane-group
//     / row geometry, same LDS staging, same butterfly + store, and for every accumulator acc[r][m] the SAME fmaf chain
//     (chunks c16 = g, g + L, ... ascending over the whole row, elements 0..15 ascending inside a chunk) -> 0-bit-diff vs
//     the legacy kernel for every M, kRW and segment mix. What changes is the register footprint / latency hiding:
//       - row bounds hoisted: per-row base pointers are computed ONCE (rows >= n are clamped to row n - 1: in-bounds loads
//         whose accumulators are never stored), so the c16 loop carries no `row < n` branch;
//       - streamed decode: the 16-element chunk is consumed one 4-element WORD at a time (FP8: one uint32 -> nc_fp8x4 ->
//         4 F32; BF16: two uint32 -> 4 F32) feeding 4 fmaf per (row, m); only raw uint4 weights + 4 decoded F32 per row
//         are live instead of the legacy wf[kRW][16] F32 tile (and x is consumed 4 elements at a time);
//       - software pipeline: the NEXT chunk's uint4 weights (c16 + L, same K window) are loaded into registers before the
//         current chunk is consumed (double buffer by value copy: constant indices only -> PRIV = 0);
//       - kFp8Only flavour (every segment FP8): the BF16 body is not compiled into the kernel, so the kernel's VGPR count
//         is the FP8 body's (occupancy); it also hosts the kRW = 8 lm_head variant (M = 1).
// =====================================================================================================================
template <uint32_t kM, uint32_t kRW, bool kFp8, bool kLds>
__device__ __forceinline__ void nc_gemv_w4_body(const NcGemvDevParams& prm, const NcGemvDevSeg& sg, uint4* s_x,
                                                uint32_t row0, uint32_t g, float (&acc)[kRW][kM]) {
    constexpr uint32_t kU4 = kFp8 ? 1u : 2u;  // uint4 per 16-element chunk
    const uint32_t     K   = sg.K, L = sg.lpr;
    const uint32_t     KC  = kLds ? (K < kGvLdsElems / kM ? K : kGvLdsElems / kM) : K;
    const uint32_t     kc8 = KC / 8u;

    // Hoisted row bounds: one base pointer per owned row (clamped rows read valid memory, never stored).
    const uint4* wp[kRW];
#pragma unroll
    for (uint32_t r = 0u; r < kRW; ++r) {
        const uint32_t row = (row0 + r < sg.n) ? row0 + r : sg.n - 1u;
        wp[r] = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(sg.w) + uint64_t(row) * K * (kFp8 ? 1u : 2u));
    }

    for (uint32_t kc0 = 0u; kc0 < K; kc0 += KC) {
        const uint32_t len = K - kc0 < KC ? K - kc0 : KC;  // multiple of 16
        if constexpr (kLds) {
            const uint32_t l8 = len / 8u;
            if (kc0 != 0u) nc_lds_barrier();  // every wave finished the previous chunk
            for (uint32_t i = threadIdx.x; i < kM * l8; i += kGvThreads) {
                const uint32_t m = i / l8, c = i - m * l8;
                uint4          v = make_uint4(0u, 0u, 0u, 0u);
                if (m < prm.M) v = *reinterpret_cast<const uint4*>(sg.x + uint64_t(m) * K + kc0 + 8u * c);
                s_x[m * kc8 + c] = v;
            }
            nc_lds_barrier();
        }
        const uint32_t cb = kc0 / 16u;           // first 16-element chunk of the window (row-global index)
        const uint32_t ce = cb + len / 16u;      // one past the last
        uint32_t       c  = cb + g;
        if (c >= ce) continue;                   // lane has no chunk in this window (the next window's barrier is reached)

        uint4 cur[kRW][kU4];
#pragma unroll
        for (uint32_t r = 0u; r < kRW; ++r) {
#pragma unroll
            for (uint32_t u = 0u; u < kU4; ++u) cur[r][u] = wp[r][uint64_t(c) * kU4 + u];
        }
        for (; c < ce; c += L) {
            // ---- prefetch the next chunk of this window (same rows), issued before the current chunk's math ----
            uint4 nxt[kRW][kU4];
            const bool more = c + L < ce;
#pragma unroll
            for (uint32_t r = 0u; r < kRW; ++r) {
#pragma unroll
                for (uint32_t u = 0u; u < kU4; ++u) nxt[r][u] = cur[r][u];
            }
            if (more) {
#pragma unroll
                for (uint32_t r = 0u; r < kRW; ++r) {
#pragma unroll
                    for (uint32_t u = 0u; u < kU4; ++u) nxt[r][u] = wp[r][uint64_t(c + L) * kU4 + u];
                }
            }

            // ---- activations of chunk c: !kLds keeps the packed BF16 rows in registers (kM <= 2) ----
            [[maybe_unused]] uint4 xg[kLds ? 1u : kM][2];
            if constexpr (!kLds) {
#pragma unroll
                for (uint32_t m = 0u; m < kM; ++m) {
                    // rows m >= M read row 0 (valid memory; their accumulators are never stored)
                    const uint4* xp = reinterpret_cast<const uint4*>(sg.x + uint64_t(m < prm.M ? m : 0u) * K + 16u * c);
                    xg[m][0] = xp[0];
                    xg[m][1] = xp[1];
                }
            }
            [[maybe_unused]] const uint2* xl =
                reinterpret_cast<const uint2*>(s_x) + uint64_t(c - cb) * 4u;  // kLds: 4 x 8 B words per chunk and row

            // ---- streamed consume: word q = elements 4q .. 4q + 3 (q ascending, element ascending == j = 0..15) ----
#pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                float w[kRW][4];
#pragma unroll
                for (uint32_t r = 0u; r < kRW; ++r) {
                    if constexpr (kFp8) {
                        const uint4    u  = cur[r][0];
                        const uint32_t wq = q == 0u ? u.x : q == 1u ? u.y : q == 2u ? u.z : u.w;
                        nc_fp8x4(wq, w[r][0], w[r][1], w[r][2], w[r][3]);
                    } else {
                        const uint4    u  = cur[r][q >> 1];
                        const uint32_t a  = (q & 1u) == 0u ? u.x : u.z;
                        const uint32_t b  = (q & 1u) == 0u ? u.y : u.w;
                        w[r][0] = nc_bf16_lo(a);
                        w[r][1] = nc_bf16_hi(a);
                        w[r][2] = nc_bf16_lo(b);
                        w[r][3] = nc_bf16_hi(b);
                    }
                }
#pragma unroll
                for (uint32_t m = 0u; m < kM; ++m) {
                    uint32_t xa, xb;
                    if constexpr (kLds) {
                        const uint2 v = xl[uint64_t(m) * (2u * kc8) + q];
                        xa = v.x;
                        xb = v.y;
                    } else {
                        const uint4 v = xg[m][q >> 1];
                        xa = (q & 1u) == 0u ? v.x : v.z;
                        xb = (q & 1u) == 0u ? v.y : v.w;
                    }
                    const float x0 = nc_bf16_lo(xa), x1 = nc_bf16_hi(xa), x2 = nc_bf16_lo(xb), x3 = nc_bf16_hi(xb);
#pragma unroll
                    for (uint32_t r = 0u; r < kRW; ++r) {
                        float s = acc[r][m];
                        s = fmaf(w[r][0], x0, s);
                        s = fmaf(w[r][1], x1, s);
                        s = fmaf(w[r][2], x2, s);
                        s = fmaf(w[r][3], x3, s);
                        acc[r][m] = s;
                    }
                }
            }

#pragma unroll
            for (uint32_t r = 0u; r < kRW; ++r) {
#pragma unroll
                for (uint32_t u = 0u; u < kU4; ++u) cur[r][u] = nxt[r][u];
            }
        }
    }
}

constexpr uint32_t kGvFmtMixed  = 0u;  // runtime FP8 / BF16 per segment (both bodies compiled)
constexpr uint32_t kGvFmtFp8    = 1u;  // every segment FP8 (FP8 body only)

template <uint32_t kM, uint32_t kRW, bool kLds, uint32_t kFmt>
__global__ __launch_bounds__(kGvThreads) void k_nc_gemv_w4(const NcGemvDevParams prm) {
    extern __shared__ uint4 s_gv[];
    const uint32_t b = blockIdx.x;
    if (b >= prm.total_blocks) return;  // padded grid (2048-wave stall avoidance); block-uniform, before any barrier
    NcGemvDevSeg sg = prm.seg[0];
#pragma unroll
    for (uint32_t i = 1u; i < kNcGemvMaxSegs; ++i) {
        if (i < prm.nseg && prm.seg[i].blk_begin <= b) sg = prm.seg[i];
    }
    const uint32_t wid  = threadIdx.x >> 5;
    const uint32_t lane = nc_lane();
    const uint32_t L    = sg.lpr;
    const uint32_t q    = lane / L;
    const uint32_t g    = lane - q * L;
    const uint32_t rpw  = (kWave / L) * kRW;
    const uint32_t row0 = (b - sg.blk_begin) * sg.rpb + wid * rpw + q * kRW;

    float acc[kRW][kM];
#pragma unroll
    for (uint32_t r = 0u; r < kRW; ++r) {
#pragma unroll
        for (uint32_t m = 0u; m < kM; ++m) acc[r][m] = 0.0f;
    }
    if constexpr (kFmt == kGvFmtFp8) {
        nc_gemv_w4_body<kM, kRW, true, kLds>(prm, sg, s_gv, row0, g, acc);
    } else {
        if (sg.fp8 != 0u) {
            nc_gemv_w4_body<kM, kRW, true, kLds>(prm, sg, s_gv, row0, g, acc);
        } else {
            nc_gemv_w4_body<kM, kRW, false, kLds>(prm, sg, s_gv, row0, g, acc);
        }
    }

    // Epilogue: the legacy butterfly + store verbatim.
    const uint32_t ldc = sg.ldc;
#pragma unroll
    for (uint32_t r = 0u; r < kRW; ++r) {
        const uint32_t row = row0 + r;
#pragma unroll
        for (uint32_t m = 0u; m < kM; ++m) {
            float v = acc[r][m];
            for (uint32_t msk = L >> 1; msk >= 1u; msk >>= 1u) v += nc_xor_f(v, msk);  // wave-uniform L
            if (g == ((r * kM + m) & (L - 1u)) && row < sg.n && m < prm.M) {
                const float    y = sg.fp8 != 0u ? v * sg.scale[row] : v;
                const uint64_t o = uint64_t(m) * ldc + row;
                if (sg.out_f32 != 0u) {
                    static_cast<float*>(sg.out)[o] = y;
                } else {
                    static_cast<uint16_t*>(sg.out)[o] = static_cast<uint16_t>(nc_f2bf16(y));
                }
            }
        }
    }
}

// =====================================================================================================================
// 2b. Residual adds: out = bf16(a + (b + c)) element-wise (grid-stride; 8 / thread when vectorized).
// =====================================================================================================================
__device__ __forceinline__ float nc_add3(float a, float b, float c, bool has_c) { return has_c ? a + (b + c) : a + b; }

template <bool kVec>
__global__ __launch_bounds__(256) void k_nc_add_bf16(const uint16_t* a, const uint16_t* __restrict__ b,
                                                     const uint16_t* __restrict__ c, uint16_t* out, uint64_t n) {
    const bool     has_c = c != nullptr;
    const uint64_t step  = uint64_t(gridDim.x) * 256u;
    if constexpr (kVec) {
        for (uint64_t i = uint64_t(blockIdx.x) * 256u + threadIdx.x; i < n / 8u; i += step) {
            float fa[8], fb[8], fc[8];
            nc_bf16x8(reinterpret_cast<const uint4*>(a)[i], fa);
            nc_bf16x8(reinterpret_cast<const uint4*>(b)[i], fb);
            if (has_c) {
                nc_bf16x8(reinterpret_cast<const uint4*>(c)[i], fc);
            } else {
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) fc[j] = 0.0f;
            }
            uint4 o;
            o.x = nc_pack_bf16x2(nc_add3(fa[0], fb[0], fc[0], has_c), nc_add3(fa[1], fb[1], fc[1], has_c));
            o.y = nc_pack_bf16x2(nc_add3(fa[2], fb[2], fc[2], has_c), nc_add3(fa[3], fb[3], fc[3], has_c));
            o.z = nc_pack_bf16x2(nc_add3(fa[4], fb[4], fc[4], has_c), nc_add3(fa[5], fb[5], fc[5], has_c));
            o.w = nc_pack_bf16x2(nc_add3(fa[6], fb[6], fc[6], has_c), nc_add3(fa[7], fb[7], fc[7], has_c));
            reinterpret_cast<uint4*>(out)[i] = o;
        }
    } else {
        for (uint64_t i = uint64_t(blockIdx.x) * 256u + threadIdx.x; i < n; i += step) {
            const float fa = __builtin_bit_cast(float, uint32_t(a[i]) << 16);
            const float fb = __builtin_bit_cast(float, uint32_t(b[i]) << 16);
            const float fc = has_c ? __builtin_bit_cast(float, uint32_t(c[i]) << 16) : 0.0f;
            out[i]         = static_cast<uint16_t>(nc_f2bf16(nc_add3(fa, fb, fc, has_c)));
        }
    }
}

// =====================================================================================================================
// 3. Device argmax: one 512-thread block per row. Order: value desc (NaN -> -inf), index asc.
// =====================================================================================================================
constexpr uint32_t kAmThreads = 512u;
constexpr uint32_t kAmWaves   = kAmThreads / kWave;

__device__ __forceinline__ bool nc_am_better(float v, uint32_t i, float bv, uint32_t bi) {
    if (i == kNone) return false;
    if (bi == kNone) return true;
    return v > bv || (v == bv && i < bi);
}

__device__ __forceinline__ void nc_am_take(float v, uint32_t i, float& bv, uint32_t& bi) {
    const float c = (v != v) ? -__builtin_inff() : v;
    if (nc_am_better(c, i, bv, bi)) {
        bv = c;
        bi = i;
    }
}

__global__ __launch_bounds__(kAmThreads) void k_nc_argmax(const float* __restrict__ lg, uint32_t cols, uint32_t ld,
                                                          uint32_t vec4, int32_t* __restrict__ ids,
                                                          float* __restrict__ vals) {
    __shared__ float    s_v[kAmWaves];
    __shared__ uint32_t s_i[kAmWaves];
    const uint32_t row = blockIdx.x;
    const float*   p   = lg + uint64_t(row) * ld;
    float          bv  = -__builtin_inff();
    uint32_t       bi  = kNone;
    if (vec4 != 0u) {
        const float4* p4 = reinterpret_cast<const float4*>(p);
        for (uint32_t q = threadIdx.x; q < cols / 4u; q += kAmThreads) {
            const float4 v = p4[q];
            nc_am_take(v.x, 4u * q, bv, bi);
            nc_am_take(v.y, 4u * q + 1u, bv, bi);
            nc_am_take(v.z, 4u * q + 2u, bv, bi);
            nc_am_take(v.w, 4u * q + 3u, bv, bi);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < cols; i += kAmThreads) nc_am_take(p[i], i, bv, bi);
    }
#pragma unroll
    for (uint32_t m = 16u; m >= 1u; m >>= 1u) {
        const float    ov = nc_xor_f(bv, m);
        const uint32_t oi = nc_xor_u(bi, m);
        if (nc_am_better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    const uint32_t wid = threadIdx.x >> 5, lane = nc_lane();
    if (lane == 0u) {
        s_v[wid] = bv;
        s_i[wid] = bi;
    }
    nc_lds_barrier();
    if (wid == 0u) {
        bv = lane < kAmWaves ? s_v[lane] : -__builtin_inff();
        bi = lane < kAmWaves ? s_i[lane] : kNone;
#pragma unroll
        for (uint32_t m = 16u; m >= 1u; m >>= 1u) {
            const float    ov = nc_xor_f(bv, m);
            const uint32_t oi = nc_xor_u(bi, m);
            if (nc_am_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            ids[row]  = bi == kNone ? 0 : static_cast<int32_t>(bi);
            vals[row] = bv;
        }
    }
}

// =====================================================================================================================
// Host helpers
// =====================================================================================================================
Status nc_hip(hipError_t err, const char* op) {
    if (err == hipSuccess) return Status::Ok();
    const char* name = hipGetErrorName(err);
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::BackendError,
                       std::string(op) + " failed: " + (name ? name : "unknown"));
}

Status nc_bad(const char* fn, const char* msg) {
    return Status::Err(ErrorCode::InvalidArgument, std::string(fn) + ": " + msg);
}

bool nc_aligned(const DeviceView& v, uintptr_t a) { return (reinterpret_cast<uintptr_t>(v.dev_ptr) & (a - 1u)) == 0u; }
bool nc_holds(const DeviceView& v, uint64_t bytes) { return v.valid() && v.size >= bytes; }
hipStream_t nc_stream(HipStream& stream) { return static_cast<hipStream_t>(stream.native_handle()); }

// gfx1201 2048-wave dispatch stall (ROCm/TheRock#8634): bump a 1-D grid out of `2048 k +- 64` total waves (surplus
// blocks early-exit).
uint32_t nc_avoid_2048(uint32_t gx, uint32_t waves_per_block) {
    if (gx == 0u || waves_per_block == 0u) return gx;
    for (uint32_t attempt = 0u; attempt < 16u; ++attempt) {
        const uint64_t total = uint64_t(gx) * waves_per_block;
        if (total < 1984u) return gx;
        const uint64_t rem = total & 2047u;
        if (rem > 64u && rem < 1984u) return gx;
        const uint64_t need = rem <= 64u ? (65u - rem) : (2048u - rem + 65u);
        gx += static_cast<uint32_t>((need + waves_per_block - 1u) / waves_per_block);
    }
    return gx;
}

constexpr uint64_t kMaxGridX = 0x7FFFFFFFull;

template <uint32_t kM, uint32_t kRW>
Status nc_launch_gemv_t(hipStream_t st, uint32_t gx, uint32_t max_k, const NcGemvDevParams& prm) {
    constexpr bool kLds = kM >= 4u;
    const size_t   lds  = kLds ? size_t(kM) * std::min<uint32_t>(max_k, kGvLdsElems / kM) * 2u : 0u;
    hipLaunchKernelGGL((k_nc_gemv<kM, kRW, kLds>), dim3(gx), dim3(kGvThreads), lds, st, prm);
    return nc_hip(hipGetLastError(), "launch_nc_gemv");
}

template <uint32_t kM>
Status nc_launch_gemv_m(uint32_t rw, hipStream_t st, uint32_t gx, uint32_t max_k, const NcGemvDevParams& prm) {
    if constexpr (kM <= 4u) {
        if (rw == 4u) return nc_launch_gemv_t<kM, 4u>(st, gx, max_k, prm);
    }
    if (rw >= 2u) return nc_launch_gemv_t<kM, 2u>(st, gx, max_k, prm);
    return nc_launch_gemv_t<kM, 1u>(st, gx, max_k, prm);
}

// ---- [W4] knobs + dispatch -------------------------------------------------------------------------------------------
std::atomic<int> g_nc_gemv_w4_override{-1};     // -1 = env / default (on), 0 = legacy, 1 = W4
std::atomic<int> g_nc_gemv_w4_rw_override{-1};  // -1 = env, 0 = heuristic, 1 | 2 | 4 | 8 = that kRW

bool nc_gemv_w4_env() noexcept {
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_NC_GEMV_W4");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return on;
}

uint32_t nc_gemv_w4_rw_env() noexcept {
    static const uint32_t rw = []() -> uint32_t {
        const char* e = std::getenv("MAGNETO_NC_GEMV_W4_RW");
        if (e == nullptr) return 0u;
        const std::string_view v(e);
        return v == "1" ? 1u : v == "2" ? 2u : v == "4" ? 4u : v == "8" ? 8u : 0u;
    }();
    return rw;
}

// Largest kRW instantiated for one (kM, flavour): kM = 1: 4 (8 FP8-only), kM = 2 / 4: 4, kM = 8 / 16: 2.
uint32_t nc_gemv_w4_rw_cap(uint32_t kM, bool all_fp8) noexcept {
    if (kM == 1u) return all_fp8 ? 8u : 4u;
    return kM <= 4u ? 4u : 2u;
}

// Rounds down to a supported power of two <= cap.
uint32_t nc_gemv_w4_rw_fit(uint32_t rw, uint32_t cap) noexcept {
    rw = std::min(rw, cap);
    return rw >= 8u ? 8u : rw >= 4u ? 4u : rw >= 2u ? 2u : 1u;
}

template <uint32_t kM, uint32_t kRW, uint32_t kFmt>
Status nc_launch_gemv_w4_t(hipStream_t st, uint32_t gx, uint32_t max_k, const NcGemvDevParams& prm) {
    constexpr bool kLds = kM >= 4u;
    const size_t   lds  = kLds ? size_t(kM) * std::min<uint32_t>(max_k, kGvLdsElems / kM) * 2u : 0u;
    hipLaunchKernelGGL((k_nc_gemv_w4<kM, kRW, kLds, kFmt>), dim3(gx), dim3(kGvThreads), lds, st, prm);
    return nc_hip(hipGetLastError(), "launch_nc_gemv(w4)");
}

template <uint32_t kM, uint32_t kFmt>
Status nc_launch_gemv_w4_f(uint32_t rw, hipStream_t st, uint32_t gx, uint32_t max_k, const NcGemvDevParams& prm) {
    if constexpr (kM == 1u && kFmt == kGvFmtFp8) {
        if (rw == 8u) return nc_launch_gemv_w4_t<kM, 8u, kFmt>(st, gx, max_k, prm);
    }
    if constexpr (kM <= 4u) {
        if (rw >= 4u) return nc_launch_gemv_w4_t<kM, 4u, kFmt>(st, gx, max_k, prm);
    }
    if (rw >= 2u) return nc_launch_gemv_w4_t<kM, 2u, kFmt>(st, gx, max_k, prm);
    return nc_launch_gemv_w4_t<kM, 1u, kFmt>(st, gx, max_k, prm);
}

template <uint32_t kM>
Status nc_launch_gemv_w4_m(uint32_t rw, bool all_fp8, hipStream_t st, uint32_t gx, uint32_t max_k,
                           const NcGemvDevParams& prm) {
    if (all_fp8) return nc_launch_gemv_w4_f<kM, kGvFmtFp8>(rw, st, gx, max_k, prm);
    return nc_launch_gemv_w4_f<kM, kGvFmtMixed>(rw, st, gx, max_k, prm);
}

} // namespace

// ---- [W4] public knobs (declared in nemochonk_p2p.hpp) ---------------------------------------------------------------
bool nc_gemv_w4_enabled() noexcept {
    const int ov = g_nc_gemv_w4_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return nc_gemv_w4_env();
}

void nc_set_gemv_w4_override_for_test(int mode) noexcept {
    g_nc_gemv_w4_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

void nc_set_gemv_w4_rw_override_for_test(int rw) noexcept {
    g_nc_gemv_w4_rw_override.store(rw < 0 ? -1 : rw, std::memory_order_relaxed);
}

// UNTUNED heuristic (sweep MAGNETO_NC_GEMV_W4_RW on tatooine): the legacy row-count tiers, plus kRW = 8 for an all-FP8
// M = 1 launch with >= 65536 rows (the TP = 1 / TP = 2 lm_head vocab shard), where the streamed decode leaves the VGPR
// room for 8 rows x (cur + next) uint4 per lane and 8 x 16 B weight loads in flight per lane. kRW never changes bits.
uint32_t nc_gemv_w4_rows_per_lane(uint32_t M, uint64_t total_rows, bool all_fp8) noexcept {
    const uint32_t kM  = M <= 1u ? 1u : M <= 2u ? 2u : M <= 4u ? 4u : M <= 8u ? 8u : 16u;
    const uint32_t cap = nc_gemv_w4_rw_cap(kM, all_fp8);
    const int      ov  = g_nc_gemv_w4_rw_override.load(std::memory_order_relaxed);
    const uint32_t knob = ov >= 0 ? static_cast<uint32_t>(ov) : nc_gemv_w4_rw_env();
    if (knob != 0u) return nc_gemv_w4_rw_fit(knob, cap);
    uint32_t rw = total_rows >= 16384u ? 4u : (total_rows >= 2048u ? 2u : 1u);
    if (kM == 1u && all_fp8 && total_rows >= 65536u) rw = 8u;
    return nc_gemv_w4_rw_fit(rw, cap);
}

// =====================================================================================================================
// Public launchers
// =====================================================================================================================
Status launch_nc_fp8_quantize_rows(HipStream& stream, DeviceView w_bf16, DeviceView q_fp8, DeviceView scale_f32,
                                   uint32_t rows, uint32_t cols) {
    constexpr const char* fn = "launch_nc_fp8_quantize_rows";
    if (rows == 0u || cols == 0u) return Status::Ok();
    if (cols % 16u != 0u) return nc_bad(fn, "cols must be a multiple of 16");
    if (rows > kMaxGridX) return nc_bad(fn, "rows too large");
    const uint64_t n = uint64_t(rows) * cols;
    if (!nc_holds(w_bf16, n * 2u) || !nc_holds(q_fp8, n) || !nc_holds(scale_f32, uint64_t(rows) * 4u)) {
        return nc_bad(fn, "views too small");
    }
    if (!nc_aligned(w_bf16, 16u) || !nc_aligned(q_fp8, 16u) || !nc_aligned(scale_f32, 4u)) {
        return nc_bad(fn, "alignment (w / q 16 B, scale 4 B) required");
    }
    hipLaunchKernelGGL(k_nc_fp8_quant_rows, dim3(rows), dim3(kQThreads), 0, nc_stream(stream),
                       static_cast<const uint4*>(w_bf16.dev_ptr), static_cast<uint4*>(q_fp8.dev_ptr),
                       static_cast<float*>(scale_f32.dev_ptr), cols);
    return nc_hip(hipGetLastError(), fn);
}

Status launch_nc_fp8_dequant_bf16(HipStream& stream, DeviceView q_fp8, DeviceView scale_f32, DeviceView out_bf16,
                                  uint32_t rows, uint32_t cols) {
    constexpr const char* fn = "launch_nc_fp8_dequant_bf16";
    if (rows == 0u || cols == 0u) return Status::Ok();
    if (cols % 16u != 0u) return nc_bad(fn, "cols must be a multiple of 16");
    const uint64_t n = uint64_t(rows) * cols;
    if (!nc_holds(q_fp8, n) || !nc_holds(scale_f32, uint64_t(rows) * 4u) || !nc_holds(out_bf16, n * 2u)) {
        return nc_bad(fn, "views too small");
    }
    if (!nc_aligned(q_fp8, 16u) || !nc_aligned(out_bf16, 16u) || !nc_aligned(scale_f32, 4u)) {
        return nc_bad(fn, "alignment (q / out 16 B, scale 4 B) required");
    }
    const uint64_t chunks = n / 16u;
    const uint64_t blocks = std::min<uint64_t>((chunks + kQThreads - 1u) / kQThreads, 16384u);
    const uint32_t gx     = nc_avoid_2048(static_cast<uint32_t>(blocks), kQThreads / kWave);
    hipLaunchKernelGGL(k_nc_fp8_dequant, dim3(gx), dim3(kQThreads), 0, nc_stream(stream),
                       static_cast<const uint4*>(q_fp8.dev_ptr), static_cast<const float*>(scale_f32.dev_ptr),
                       static_cast<uint4*>(out_bf16.dev_ptr), chunks, cols / 16u);
    return nc_hip(hipGetLastError(), fn);
}

Status launch_nc_gemv(HipStream& stream, DeviceView x_bf16, uint32_t M, uint32_t K, const NcGemvSeg* segs,
                      uint32_t nseg) {
    constexpr const char* fn = "launch_nc_gemv";
    if (M == 0u || nseg == 0u) return Status::Ok();
    if (M > kNcGemvMaxRows) return nc_bad(fn, "M must be <= 16");
    if (segs == nullptr || nseg > kNcGemvMaxSegs) return nc_bad(fn, "1 <= nseg <= 10 segments required");
    const uint32_t kM = M <= 1u ? 1u : M <= 2u ? 2u : M <= 4u ? 4u : M <= 8u ? 8u : 16u;

    uint64_t total_rows = 0;
    bool     all_fp8    = true;
    for (uint32_t s = 0; s < nseg; ++s) {
        total_rows += segs[s].n;
        all_fp8 = all_fp8 && segs[s].fp8;
    }
    // Route M <= 8 to k_nc_gemv_w4 (+8.4% M=1, +3.5% M=4) and M == 16 to legacy k_nc_gemv (+3.8% c=4 mtp);
    // both kernels are 0-bit-diff (rows_exact preserved), and the test override keeps M=1..16 covered.
    const bool w4 = nc_gemv_w4_enabled() &&
                    (kM <= 8u || g_nc_gemv_w4_override.load(std::memory_order_relaxed) == 1);
    uint32_t   rw = total_rows >= 16384u ? 4u : (total_rows >= 2048u ? 2u : 1u);
    if (kM > 4u && rw > 2u) rw = 2u;
    if (w4) rw = nc_gemv_w4_rows_per_lane(M, total_rows, all_fp8);

    NcGemvDevParams prm{};
    prm.M    = M;
    prm.nseg = nseg;
    uint64_t blocks = 0;
    uint32_t max_k  = 0;
    for (uint32_t s = 0; s < nseg; ++s) {
        const NcGemvSeg&  g   = segs[s];
        const DeviceView& xv  = g.x.valid() ? g.x : x_bf16;
        const uint32_t    Ks  = g.k != 0u ? g.k : K;
        const uint32_t    ldc = g.ldc == 0u ? g.n : g.ldc;
        const uint64_t    eb  = g.out_f32 ? 4u : 2u;
        if (Ks == 0u || Ks % 16u != 0u) return nc_bad(fn, "K must be a non-zero multiple of 16");
        if (!nc_holds(xv, uint64_t(M) * Ks * 2u) || !nc_aligned(xv, 16u)) return nc_bad(fn, "x too small / unaligned");
        if (g.n == 0u) return nc_bad(fn, "segment with n == 0");
        if (ldc < g.n) return nc_bad(fn, "ldc must be >= n");
        if (!nc_holds(g.w, uint64_t(g.n) * Ks * (g.fp8 ? 1u : 2u)) || !nc_aligned(g.w, 16u)) {
            return nc_bad(fn, "segment weights too small / not 16 B aligned");
        }
        if (g.fp8 && (!nc_holds(g.scale, uint64_t(g.n) * 4u) || !nc_aligned(g.scale, 4u))) {
            return nc_bad(fn, "segment FP8 scale too small / unaligned");
        }
        if (!nc_holds(g.out, (uint64_t(M - 1u) * ldc + g.n) * eb) || !nc_aligned(g.out, eb)) {
            return nc_bad(fn, "segment output too small / unaligned");
        }
        NcGemvDevSeg& d = prm.seg[s];
        d.w             = g.w.dev_ptr;
        d.scale         = g.fp8 ? static_cast<const float*>(g.scale.dev_ptr) : nullptr;
        d.out           = g.out.dev_ptr;
        d.x             = static_cast<const uint16_t*>(xv.dev_ptr);
        d.K             = Ks;
        d.n             = g.n;
        d.ldc           = ldc;
        d.fp8           = g.fp8 ? 1u : 0u;
        d.out_f32       = g.out_f32 ? 1u : 0u;
        d.lpr           = nc_gemv_lpr(Ks);
        d.rpb           = kGvWaves * (kWave / d.lpr) * rw;
        d.blk_begin     = static_cast<uint32_t>(blocks);
        blocks += (uint64_t(g.n) + d.rpb - 1u) / d.rpb;
        max_k = std::max(max_k, Ks);
    }
    if (blocks > kMaxGridX - 4096u) return nc_bad(fn, "grid too large");
    prm.total_blocks  = static_cast<uint32_t>(blocks);
    const uint32_t gx = nc_avoid_2048(prm.total_blocks, kGvWaves);
    const hipStream_t st = nc_stream(stream);
    if (w4) {
        switch (kM) {
            case 1u: return nc_launch_gemv_w4_m<1u>(rw, all_fp8, st, gx, max_k, prm);
            case 2u: return nc_launch_gemv_w4_m<2u>(rw, all_fp8, st, gx, max_k, prm);
            case 4u: return nc_launch_gemv_w4_m<4u>(rw, all_fp8, st, gx, max_k, prm);
            case 8u: return nc_launch_gemv_w4_m<8u>(rw, all_fp8, st, gx, max_k, prm);
            default: return nc_launch_gemv_w4_m<16u>(rw, all_fp8, st, gx, max_k, prm);
        }
    }
    switch (kM) {
        case 1u: return nc_launch_gemv_m<1u>(rw, st, gx, max_k, prm);
        case 2u: return nc_launch_gemv_m<2u>(rw, st, gx, max_k, prm);
        case 4u: return nc_launch_gemv_m<4u>(rw, st, gx, max_k, prm);
        case 8u: return nc_launch_gemv_m<8u>(rw, st, gx, max_k, prm);
        default: return nc_launch_gemv_m<16u>(rw, st, gx, max_k, prm);
    }
}

Status launch_nc_add_bf16(HipStream& stream, DeviceView a_bf16, DeviceView b_bf16, DeviceView c_bf16,
                          DeviceView out_bf16, uint64_t n) {
    constexpr const char* fn = "launch_nc_add_bf16";
    if (n == 0u) return Status::Ok();
    const bool has_c = c_bf16.valid();
    if (!nc_holds(a_bf16, n * 2u) || !nc_holds(b_bf16, n * 2u) || !nc_holds(out_bf16, n * 2u) ||
        (has_c && !nc_holds(c_bf16, n * 2u))) {
        return nc_bad(fn, "views too small");
    }
    const bool vec = n % 8u == 0u && nc_aligned(a_bf16, 16u) && nc_aligned(b_bf16, 16u) && nc_aligned(out_bf16, 16u) &&
                     (!has_c || nc_aligned(c_bf16, 16u));
    const uint64_t work   = vec ? n / 8u : n;
    const uint64_t blocks = std::min<uint64_t>((work + 255u) / 256u, 8192u);
    const uint32_t gx     = nc_avoid_2048(static_cast<uint32_t>(blocks), 256u / kWave);
    const auto*    a      = static_cast<const uint16_t*>(a_bf16.dev_ptr);
    const auto*    b      = static_cast<const uint16_t*>(b_bf16.dev_ptr);
    const auto*    c      = has_c ? static_cast<const uint16_t*>(c_bf16.dev_ptr) : nullptr;
    auto*          o      = static_cast<uint16_t*>(out_bf16.dev_ptr);
    if (vec) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_add_bf16<true>), dim3(gx), dim3(256), 0, nc_stream(stream), a, b, c, o, n);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_add_bf16<false>), dim3(gx), dim3(256), 0, nc_stream(stream), a, b, c, o, n);
    }
    return nc_hip(hipGetLastError(), fn);
}

Status launch_nc_argmax_f32(HipStream& stream, DeviceView logits_f32, uint32_t rows, uint32_t cols, uint32_t ld,
                            DeviceView out_ids_i32, DeviceView out_vals_f32) {
    constexpr const char* fn = "launch_nc_argmax_f32";
    if (rows == 0u) return Status::Ok();
    if (cols == 0u || ld < cols) return nc_bad(fn, "need 0 < cols <= ld");
    if (rows > kMaxGridX) return nc_bad(fn, "rows too large");
    if (!nc_holds(logits_f32, (uint64_t(rows - 1u) * ld + cols) * 4u) || !nc_holds(out_ids_i32, uint64_t(rows) * 4u) ||
        !nc_holds(out_vals_f32, uint64_t(rows) * 4u)) {
        return nc_bad(fn, "views too small");
    }
    if (!nc_aligned(logits_f32, 4u) || !nc_aligned(out_ids_i32, 4u) || !nc_aligned(out_vals_f32, 4u)) {
        return nc_bad(fn, "4 B alignment required");
    }
    const bool vec4 = cols % 4u == 0u && ld % 4u == 0u && nc_aligned(logits_f32, 16u);
    hipLaunchKernelGGL(k_nc_argmax, dim3(rows), dim3(kAmThreads), 0, nc_stream(stream),
                       static_cast<const float*>(logits_f32.dev_ptr), cols, ld, vec4 ? 1u : 0u,
                       static_cast<int32_t*>(out_ids_i32.dev_ptr), static_cast<float*>(out_vals_f32.dev_ptr));
    return nc_hip(hipGetLastError(), fn);
}

} // namespace magneto::nemochonk
