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
    uint32_t        M;
    uint32_t        nseg;
    uint32_t        total_blocks;
    uint32_t        pad;
    const uint32_t* d_active_m;
    NcGemvDevSeg    seg[kNcGemvMaxSegs];
};

// Lanes per output row from K alone (keeps rows_exact independent of M, grouping and tiling).
inline __host__ __device__ uint32_t nc_gemv_lpr(uint32_t K) { return K >= 1536u ? 32u : (K >= 512u ? 16u : 8u); }

template <uint32_t kM, uint32_t kRW, bool kFp8, bool kLds>
__device__ __forceinline__ void nc_gemv_body(const NcGemvDevSeg& sg, uint32_t act_m, uint4* s_x, uint32_t row0,
                                             uint32_t g, float (&acc)[kRW][kM]) {
    const uint32_t K = sg.K, L = sg.lpr;
    const uint32_t KC  = kLds ? (K < kGvLdsElems / kM ? K : kGvLdsElems / kM) : K;
    const uint32_t kc8 = KC / 8u;
    for (uint32_t kc0 = 0u; kc0 < K; kc0 += KC) {
        const uint32_t len = K - kc0 < KC ? K - kc0 : KC;  // multiple of 16
        if constexpr (kLds) {
            const uint32_t l8 = len / 8u;
            if (kc0 != 0u) nc_lds_barrier();  // every wave finished the previous chunk
            for (uint32_t i = threadIdx.x; i < act_m * l8; i += kGvThreads) {
                const uint32_t m = i / l8, c = i - m * l8;
                s_x[m * kc8 + c] = *reinterpret_cast<const uint4*>(sg.x + uint64_t(m) * K + kc0 + 8u * c);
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
                if (m >= act_m) continue;
                float xa[8], xb[8];
                if constexpr (kLds) {
                    nc_bf16x8(s_x[m * kc8 + 2u * c16], xa);
                    nc_bf16x8(s_x[m * kc8 + 2u * c16 + 1u], xb);
                } else {
                    const uint4* xp = reinterpret_cast<const uint4*>(sg.x + uint64_t(m) * K + k);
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
    uint32_t act_m = prm.M;
    if (prm.d_active_m != nullptr) {
        const uint32_t dm = *prm.d_active_m;
        if (dm < act_m) act_m = dm;
    }
    if (act_m == 0u) return;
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
        nc_gemv_body<kM, kRW, true, kLds>(sg, act_m, s_gv, row0, g, acc);
    } else {
        nc_gemv_body<kM, kRW, false, kLds>(sg, act_m, s_gv, row0, g, acc);
    }

    const uint32_t ldc = sg.ldc;
#pragma unroll
    for (uint32_t r = 0u; r < kRW; ++r) {
        const uint32_t row = row0 + r;
#pragma unroll
        for (uint32_t m = 0u; m < kM; ++m) {
            if (m < act_m) {
                float v = acc[r][m];
                for (uint32_t msk = L >> 1; msk >= 1u; msk >>= 1u) v += nc_xor_f(v, msk);  // wave-uniform L
                if (g == ((r * kM + m) & (L - 1u)) && row < sg.n) {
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
__device__ __forceinline__ void nc_gemv_w4_body(const NcGemvDevSeg& sg, uint32_t act_m, uint4* s_x, uint32_t row0,
                                                uint32_t g, float (&acc)[kRW][kM]) {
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
            for (uint32_t i = threadIdx.x; i < act_m * l8; i += kGvThreads) {
                const uint32_t m = i / l8, c = i - m * l8;
                s_x[m * kc8 + c] = *reinterpret_cast<const uint4*>(sg.x + uint64_t(m) * K + kc0 + 8u * c);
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
                    const uint4* xp = reinterpret_cast<const uint4*>(sg.x + uint64_t(m < act_m ? m : 0u) * K + 16u * c);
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
                    if (m >= act_m) continue;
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

// Epilogue: the legacy butterfly + store verbatim.
template <uint32_t kM, uint32_t kRW>
__device__ __forceinline__ void nc_gemv_w4_store(const NcGemvDevSeg& sg, uint32_t act_m, uint32_t row0, uint32_t g,
                                                 float (&acc)[kRW][kM]) {
    const uint32_t L   = sg.lpr;
    const uint32_t ldc = sg.ldc;
#pragma unroll
    for (uint32_t r = 0u; r < kRW; ++r) {
        const uint32_t row = row0 + r;
#pragma unroll
        for (uint32_t m = 0u; m < kM; ++m) {
            if (m < act_m) {
                float v = acc[r][m];
                for (uint32_t msk = L >> 1; msk >= 1u; msk >>= 1u) v += nc_xor_f(v, msk);  // wave-uniform L
                if (g == ((r * kM + m) & (L - 1u)) && row < sg.n) {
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
}

// kM1Fast (only launched with a device row count, see launch_nc_gemv): when that count is 1, run the M = 1 body, i.e. no
// LDS staging, no barriers and no per-row tests. Same chunk -> lane map and fmaf order, so the row is bit-identical. A
// separate instantiation keeps the kernels of every other launch unchanged.
template <uint32_t kM, uint32_t kRW, bool kLds, uint32_t kFmt, bool kM1Fast = false>
__global__ __launch_bounds__(kGvThreads) void k_nc_gemv_w4(const NcGemvDevParams prm) {
    extern __shared__ uint4 s_gv[];
    const uint32_t b = blockIdx.x;
    if (b >= prm.total_blocks) return;  // padded grid (2048-wave stall avoidance); block-uniform, before any barrier
    uint32_t act_m = prm.M;
    if (prm.d_active_m != nullptr) {
        const uint32_t dm = *prm.d_active_m;
        if (dm < act_m) act_m = dm;
    }
    if (act_m == 0u) return;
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

    if constexpr (kM1Fast) {
        if (act_m == 1u) {   // block-uniform
            float acc1[kRW][1];
#pragma unroll
            for (uint32_t r = 0u; r < kRW; ++r) acc1[r][0] = 0.0f;
            if constexpr (kFmt == kGvFmtFp8) {
                nc_gemv_w4_body<1u, kRW, true, false>(sg, 1u, s_gv, row0, g, acc1);
            } else if (sg.fp8 != 0u) {
                nc_gemv_w4_body<1u, kRW, true, false>(sg, 1u, s_gv, row0, g, acc1);
            } else {
                nc_gemv_w4_body<1u, kRW, false, false>(sg, 1u, s_gv, row0, g, acc1);
            }
            nc_gemv_w4_store<1u, kRW>(sg, 1u, row0, g, acc1);
            return;
        }
    }

    float acc[kRW][kM];
#pragma unroll
    for (uint32_t r = 0u; r < kRW; ++r) {
#pragma unroll
        for (uint32_t m = 0u; m < kM; ++m) acc[r][m] = 0.0f;
    }
    if constexpr (kFmt == kGvFmtFp8) {
        nc_gemv_w4_body<kM, kRW, true, kLds>(sg, act_m, s_gv, row0, g, acc);
    } else {
        if (sg.fp8 != 0u) {
            nc_gemv_w4_body<kM, kRW, true, kLds>(sg, act_m, s_gv, row0, g, acc);
        } else {
            nc_gemv_w4_body<kM, kRW, false, kLds>(sg, act_m, s_gv, row0, g, acc);
        }
    }

    nc_gemv_w4_store<kM, kRW>(sg, act_m, row0, g, acc);
}

// =====================================================================================================================
// 2a. [W9] Fused clamped_relu2 + 0-bit activation-sparse decode GEMV (kLds = true for all M = 1..16).
//     Exact BF16 clamped_relu2 (same expression & RNE rounding as nemochonk_dsa_moe.hip::k_nc_clamped_relu2) is fused
//     into s_gv LDS staging while building a double-buffered per-16-chunk non-zero bitmask s_nz[2][32] across active
//     rows. Lanes skip wp[r][c] HBM weight loads for chunks whose staged activations are all exact +0.0f across active
//     rows (and skip per-word FMAs when a row's 4-element word is exact +0.0f). Strictly 0-bit identical to
//     launch_clamped_relu2_bf16 + launch_nc_gemv for all finite weights. PRIV = 0, VSP = 0, SSP = 0.
// =====================================================================================================================
__device__ __forceinline__ float nc_clamped_relu2_f32(float v, float c) {
    const float y = fmaxf(0.0f, c * tanhf(v / c));
    return y * y;
}

__device__ __forceinline__ uint4 nc_clamped_relu2_u4(uint4 raw, float c) {
    uint4 o;
    o.x = nc_pack_bf16x2(nc_clamped_relu2_f32(nc_bf16_lo(raw.x), c), nc_clamped_relu2_f32(nc_bf16_hi(raw.x), c));
    o.y = nc_pack_bf16x2(nc_clamped_relu2_f32(nc_bf16_lo(raw.y), c), nc_clamped_relu2_f32(nc_bf16_hi(raw.y), c));
    o.z = nc_pack_bf16x2(nc_clamped_relu2_f32(nc_bf16_lo(raw.z), c), nc_clamped_relu2_f32(nc_bf16_hi(raw.z), c));
    o.w = nc_pack_bf16x2(nc_clamped_relu2_f32(nc_bf16_lo(raw.w), c), nc_clamped_relu2_f32(nc_bf16_hi(raw.w), c));
    return o;
}

template <uint32_t kM, uint32_t kRW, bool kFp8>
__global__ __launch_bounds__(kGvThreads) void k_nc_gemv_w4_relu2_sparse(
    const uint16_t* __restrict__ x_raw, const void* __restrict__ w_ptr, const float* __restrict__ scale,
    uint16_t* __restrict__ out, uint32_t M, uint32_t K, uint32_t N, uint32_t lpr, uint32_t rpb, uint32_t total_blocks,
    float clamp) {
    extern __shared__ uint4 s_gv[];
    __shared__ uint32_t     s_nz[2][32];  // 256 B; covers up to kGvLdsElems / 16 = 1024 16-element chunks / window
    const uint32_t          b = blockIdx.x;
    if (b >= total_blocks) return;  // block-uniform padding (2048-wave stall avoidance), before any barrier

    if (threadIdx.x < 32u) s_nz[0][threadIdx.x] = 0u;
    nc_lds_barrier();

    constexpr uint32_t kU4 = kFp8 ? 1u : 2u;
    const uint32_t     wid  = threadIdx.x >> 5;
    const uint32_t     lane = nc_lane();
    const uint32_t     q    = lane / lpr;
    const uint32_t     g    = lane - q * lpr;
    const uint32_t     rpw  = (kWave / lpr) * kRW;
    const uint32_t     row0 = b * rpb + wid * rpw + q * kRW;

    const uint4* wp[kRW];
#pragma unroll
    for (uint32_t r = 0u; r < kRW; ++r) {
        const uint32_t row = (row0 + r < N) ? row0 + r : N - 1u;
        wp[r] = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w_ptr) + uint64_t(row) * K * (kFp8 ? 1u : 2u));
    }

    float acc[kRW][kM];
#pragma unroll
    for (uint32_t r = 0u; r < kRW; ++r) {
#pragma unroll
        for (uint32_t m = 0u; m < kM; ++m) acc[r][m] = 0.0f;
    }

    const uint32_t KC  = K < kGvLdsElems / kM ? K : kGvLdsElems / kM;
    const uint32_t kc8 = KC / 8u;
    for (uint32_t kc0 = 0u, par = 0u; kc0 < K; kc0 += KC, par ^= 1u) {
        const uint32_t len = K - kc0 < KC ? K - kc0 : KC;
        const uint32_t l8  = len / 8u;
        const uint32_t l16 = len / 16u;
        if (kc0 != 0u) nc_lds_barrier();
        if (kc0 + KC < K && threadIdx.x < 32u) s_nz[par ^ 1u][threadIdx.x] = 0u;
        for (uint32_t i = threadIdx.x; i < M * l8; i += kGvThreads) {
            const uint32_t m   = i / l8;
            const uint32_t c8  = i - m * l8;
            const uint4    raw = *reinterpret_cast<const uint4*>(x_raw + uint64_t(m) * K + kc0 + 8u * c8);
            const uint4    act = nc_clamped_relu2_u4(raw, clamp);
            s_gv[m * kc8 + c8] = act;
            if ((act.x | act.y | act.z | act.w) != 0u) {
                const uint32_t c16 = c8 >> 1;
                atomicOr(&s_nz[par][c16 >> 5], 1u << (c16 & 31u));
            }
        }
        nc_lds_barrier();

        const uint32_t cb = kc0 / 16u;
        uint32_t       cl = g;
        while (cl < l16 && (((s_nz[par][cl >> 5] >> (cl & 31u)) & 1u) == 0u)) cl += lpr;
        if (cl < l16) {
            uint4          cur[kRW][kU4];
            const uint32_t c0 = cb + cl;
#pragma unroll
            for (uint32_t r = 0u; r < kRW; ++r) {
#pragma unroll
                for (uint32_t u = 0u; u < kU4; ++u) cur[r][u] = wp[r][uint64_t(c0) * kU4 + u];
            }
            for (;;) {
                uint32_t cl_nxt = cl + lpr;
                while (cl_nxt < l16 && (((s_nz[par][cl_nxt >> 5] >> (cl_nxt & 31u)) & 1u) == 0u)) cl_nxt += lpr;
                uint4 nxt[kRW][kU4];
#pragma unroll
                for (uint32_t r = 0u; r < kRW; ++r) {
#pragma unroll
                    for (uint32_t u = 0u; u < kU4; ++u) nxt[r][u] = cur[r][u];
                }
                if (cl_nxt < l16) {
                    const uint32_t cn = cb + cl_nxt;
#pragma unroll
                    for (uint32_t r = 0u; r < kRW; ++r) {
#pragma unroll
                        for (uint32_t u = 0u; u < kU4; ++u) nxt[r][u] = wp[r][uint64_t(cn) * kU4 + u];
                    }
                }

                const uint2* xl = reinterpret_cast<const uint2*>(s_gv) + uint64_t(cl) * 4u;
#pragma unroll
                for (uint32_t q4 = 0u; q4 < 4u; ++q4) {
                    float w[kRW][4];
#pragma unroll
                    for (uint32_t r = 0u; r < kRW; ++r) {
                        if constexpr (kFp8) {
                            const uint4    u  = cur[r][0];
                            const uint32_t wq = q4 == 0u ? u.x : q4 == 1u ? u.y : q4 == 2u ? u.z : u.w;
                            nc_fp8x4(wq, w[r][0], w[r][1], w[r][2], w[r][3]);
                        } else {
                            const uint4    u  = cur[r][q4 >> 1];
                            const uint32_t a  = (q4 & 1u) == 0u ? u.x : u.z;
                            const uint32_t b2 = (q4 & 1u) == 0u ? u.y : u.w;
                            w[r][0] = nc_bf16_lo(a);
                            w[r][1] = nc_bf16_hi(a);
                            w[r][2] = nc_bf16_lo(b2);
                            w[r][3] = nc_bf16_hi(b2);
                        }
                    }
#pragma unroll
                    for (uint32_t m = 0u; m < kM; ++m) {
                        if (m >= M) continue;
                        const uint2 v = xl[uint64_t(m) * (2u * kc8) + q4];
                        if ((v.x | v.y) == 0u) continue;
                        const float x0 = nc_bf16_lo(v.x), x1 = nc_bf16_hi(v.x);
                        const float x2 = nc_bf16_lo(v.y), x3 = nc_bf16_hi(v.y);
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

                if (cl_nxt >= l16) break;
                cl = cl_nxt;
#pragma unroll
                for (uint32_t r = 0u; r < kRW; ++r) {
#pragma unroll
                    for (uint32_t u = 0u; u < kU4; ++u) cur[r][u] = nxt[r][u];
                }
            }
        }
    }

#pragma unroll
    for (uint32_t r = 0u; r < kRW; ++r) {
        const uint32_t row = row0 + r;
#pragma unroll
        for (uint32_t m = 0u; m < kM; ++m) {
            if (m < M) {
                float v = acc[r][m];
                for (uint32_t msk = lpr >> 1; msk >= 1u; msk >>= 1u) v += nc_xor_f(v, msk);
                if (g == ((r * kM + m) & (lpr - 1u)) && row < N) {
                    const float y = kFp8 ? v * scale[row] : v;
                    out[uint64_t(m) * N + row] = static_cast<uint16_t>(nc_f2bf16(y));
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
                                                          float* __restrict__ vals,
                                                          const uint32_t* __restrict__ d_active_rows) {
    __shared__ float    s_v[kAmWaves];
    __shared__ uint32_t s_i[kAmWaves];
    const uint32_t row = blockIdx.x;
    if (d_active_rows != nullptr && row >= *d_active_rows) {
        if (threadIdx.x == 0u) {
            ids[row]  = 0;
            vals[row] = -__builtin_inff();
        }
        return;
    }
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
// 3b. [W6 Research] Speculative Prefix Early-Rejection lm_head seed & draft evaluation (1 block x 256 threads).
//     Computes exact row dots (bit-identical to k_nc_gemv / k_nc_gemv_w4) for `seed_ids[0..num_seeds-1]` plus
//     `draft_ids[0..K_drafts-1]` (`K_drafts = R - 1 <= 3`) over `x_bf16[0..K_drafts-1, 0..K-1]` staged in LDS.
//     Strict register discipline: named scalars only (`PRIV = 0, VSP = 0, SSP = 0`), LDS-only barriers.
// =====================================================================================================================
constexpr uint32_t kErThreads = 256u;
constexpr uint32_t kErWaves   = kErThreads / kWave;  // 8

template <bool kFp8>
__global__ __launch_bounds__(kErThreads) void k_nc_lmhead_early_reject_seed(
    const uint16_t* __restrict__ x_bf16, uint32_t K_drafts, uint32_t K, const void* __restrict__ w_lm,
    const float* __restrict__ w_scale, uint32_t vocab_begin, uint32_t V_local, const int32_t* __restrict__ draft_ids,
    const int32_t* __restrict__ seed_ids, uint32_t num_seeds, uint4* __restrict__ out_summary,
    uint32_t* __restrict__ out_active_rows) {
    const uint32_t ninf = __builtin_bit_cast(uint32_t, -__builtin_inff());
    if (K_drafts == 0u) {
        if (out_summary != nullptr && threadIdx.x < 4u) out_summary[threadIdx.x] = make_uint4(kNone, ninf, kNone, ninf);
        if (out_active_rows != nullptr && threadIdx.x == 0u) *out_active_rows = 1u;
        return;
    }

    extern __shared__ uint4 s_er_x[];
    __shared__ uint4        s_er_red[kErWaves][3];

    const uint32_t k8    = K / 8u;
    const uint32_t tot8  = K_drafts * k8;
    const uint4*   x_src = reinterpret_cast<const uint4*>(x_bf16);
    for (uint32_t i = threadIdx.x; i < tot8; i += kErThreads) s_er_x[i] = x_src[i];
    nc_lds_barrier();

    const uint32_t wid  = threadIdx.x >> 5;
    const uint32_t lane = nc_lane();
    const uint32_t L    = nc_gemv_lpr(K);
    const uint32_t c16n = K / 16u;
    const uint32_t tot  = num_seeds + K_drafts;

    float    bv0 = -__builtin_inff(), bv1 = -__builtin_inff(), bv2 = -__builtin_inff();
    uint32_t bi0 = kNone,             bi1 = kNone,             bi2 = kNone;
    float    dv0 = -__builtin_inff(), dv1 = -__builtin_inff(), dv2 = -__builtin_inff();
    uint32_t di0 = kNone,             di1 = kNone,             di2 = kNone;

    for (uint32_t idx = wid; idx < tot; idx += kErWaves) {
        const int32_t raw_id = (idx < num_seeds) ? seed_ids[idx] : draft_ids[idx - num_seeds];
        if (raw_id < 0) continue;
        const uint32_t gid = static_cast<uint32_t>(raw_id);
        if (gid < vocab_begin || gid >= vocab_begin + V_local) continue;
        const uint32_t lrow = gid - vocab_begin;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
        if (lane < L) {
            for (uint32_t c16 = lane; c16 < c16n; c16 += L) {
                float wf[16];
                if constexpr (kFp8) {
                    const uint4 u = *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w_lm) +
                                                                    uint64_t(lrow) * K + 16u * c16);
                    nc_fp8x4(u.x, wf[0], wf[1], wf[2], wf[3]);
                    nc_fp8x4(u.y, wf[4], wf[5], wf[6], wf[7]);
                    nc_fp8x4(u.z, wf[8], wf[9], wf[10], wf[11]);
                    nc_fp8x4(u.w, wf[12], wf[13], wf[14], wf[15]);
                } else {
                    const uint4* p = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(w_lm) +
                                                                    uint64_t(lrow) * K + 16u * c16);
                    float a[8], b[8];
                    nc_bf16x8(p[0], a);
                    nc_bf16x8(p[1], b);
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        wf[j]      = a[j];
                        wf[8u + j] = b[j];
                    }
                }
                {
                    float xa[8], xb[8];
                    nc_bf16x8(s_er_x[2u * c16], xa);
                    nc_bf16x8(s_er_x[2u * c16 + 1u], xb);
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) acc0 = fmaf(wf[j], xa[j], acc0);
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) acc0 = fmaf(wf[8u + j], xb[j], acc0);
                }
                if (K_drafts >= 2u) {
                    float xa[8], xb[8];
                    nc_bf16x8(s_er_x[k8 + 2u * c16], xa);
                    nc_bf16x8(s_er_x[k8 + 2u * c16 + 1u], xb);
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) acc1 = fmaf(wf[j], xa[j], acc1);
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) acc1 = fmaf(wf[8u + j], xb[j], acc1);
                }
                if (K_drafts >= 3u) {
                    float xa[8], xb[8];
                    nc_bf16x8(s_er_x[2u * k8 + 2u * c16], xa);
                    nc_bf16x8(s_er_x[2u * k8 + 2u * c16 + 1u], xb);
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) acc2 = fmaf(wf[j], xa[j], acc2);
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) acc2 = fmaf(wf[8u + j], xb[j], acc2);
                }
            }
        }
        for (uint32_t msk = L >> 1; msk >= 1u; msk >>= 1u) {
            acc0 += nc_xor_f(acc0, msk);
            if (K_drafts >= 2u) acc1 += nc_xor_f(acc1, msk);
            if (K_drafts >= 3u) acc2 += nc_xor_f(acc2, msk);
        }
        if (lane == 0u) {
            float y0 = acc0, y1 = acc1, y2 = acc2;
            if constexpr (kFp8) {
                const float sc = w_scale[lrow];
                y0 *= sc;
                y1 *= sc;
                y2 *= sc;
            } else {
                (void)w_scale;
            }
            nc_am_take(y0, gid, bv0, bi0);
            if (K_drafts >= 2u) nc_am_take(y1, gid, bv1, bi1);
            if (K_drafts >= 3u) nc_am_take(y2, gid, bv2, bi2);
            if (idx >= num_seeds) {
                const uint32_t dm = idx - num_seeds;
                if (dm == 0u) {
                    dv0 = (y0 != y0) ? -__builtin_inff() : y0;
                    di0 = gid;
                } else if (dm == 1u) {
                    dv1 = (y1 != y1) ? -__builtin_inff() : y1;
                    di1 = gid;
                } else if (dm == 2u) {
                    dv2 = (y2 != y2) ? -__builtin_inff() : y2;
                    di2 = gid;
                }
            }
        }
    }

    if (lane == 0u) {
        s_er_red[wid][0] = make_uint4(bi0, __builtin_bit_cast(uint32_t, bv0), di0, __builtin_bit_cast(uint32_t, dv0));
        s_er_red[wid][1] = make_uint4(bi1, __builtin_bit_cast(uint32_t, bv1), di1, __builtin_bit_cast(uint32_t, dv1));
        s_er_red[wid][2] = make_uint4(bi2, __builtin_bit_cast(uint32_t, bv2), di2, __builtin_bit_cast(uint32_t, dv2));
    }
    nc_lds_barrier();

    if (wid == 0u) {
        float    mbv = -__builtin_inff();
        uint32_t mbi = kNone;
        float    mdv = -__builtin_inff();
        uint32_t mdi = kNone;
        if (lane < K_drafts) {
#pragma unroll
            for (uint32_t w = 0u; w < kErWaves; ++w) {
                const uint4    u  = s_er_red[w][lane];
                const uint32_t wi = u.x;
                const float    wv = __builtin_bit_cast(float, u.y);
                if (wi != kNone && nc_am_better(wv, wi, mbv, mbi)) {
                    mbv = wv;
                    mbi = wi;
                }
                if (u.z != kNone) {
                    mdi = u.z;
                    mdv = __builtin_bit_cast(float, u.w);
                }
            }
        }
        if (out_summary != nullptr && lane < 4u) {
            out_summary[lane] = (lane < K_drafts)
                                    ? make_uint4(mbi, __builtin_bit_cast(uint32_t, mbv), mdi,
                                                 __builtin_bit_cast(uint32_t, mdv))
                                    : make_uint4(kNone, ninf, kNone, ninf);
        }
        if (out_active_rows != nullptr) {
            const bool rej = (lane < K_drafts) &&
                             (mdi == kNone || (mbi != kNone && mbi != mdi && nc_am_better(mbv, mbi, mdv, mdi)));
            const uint32_t rmask   = static_cast<uint32_t>(__ballot(rej ? 1 : 0));
            const uint32_t m_first = (rmask != 0u) ? static_cast<uint32_t>(__builtin_ctz(rmask)) : K_drafts;
            if (lane == 0u) *out_active_rows = m_first + 1u;
        }
    }
}

// =====================================================================================================================
// 4. [W5] Rigorous FP8 HeadScreen (contract + table / scratch layout: nemochonk_linear.hpp).
//
//    build : per row, least-squares (lo, step) 2-bit fit of q = f32(w_q), residual measured in FP64, rounded up.
//    A     : xinfo (||x||, sum x) -> scan (ub [m, v], per-block best lower bound) -> seed (lb[m] = that bound or the
//            EXACT logit of its row, whichever is larger) -> filter (rows with !(ub < lb), per block) -> compact
//            (<= 64 candidates, else overflow[m]).
//    B     : rescore: one wave per candidate, nc_gemv_w4_body + the GEMV epilogue (0-bit-diff by construction).
//    C     : full exact scan of the rows with overflow[m] (block-uniform early exit otherwise), then one argmax block
//            per row over either the full logits or the rescored candidates, ordered exactly like k_nc_argmax.
//    Every scratch region is rewritten by every step (capture / replay safe); no atomics.
//
//    ROUNDING: the exact logit is fl(fl_chain(q . x) * s) with a chain of < 200 FP32 operations, so it differs from
//    s (q . x) by < 2^-16 |s| ||q|| ||x||; s_hat = s (lo sum(x) + step (code . x)) is off by < 2^-16 |s| sqrt(K) ||x||
//    (|lo| + 3 |step|). kHsKappa = 2^-14 covers both (4x), kHsAbs covers subnormals.
// =====================================================================================================================
constexpr uint32_t kHsThreads     = 256u;
constexpr uint32_t kHsWaves       = kHsThreads / kWave;
constexpr uint32_t kHsFitIters    = 6u;
constexpr uint32_t kHsRowsPerWave = 4u;
constexpr float    kHsKappa       = 1.0f / 16384.0f;
constexpr float    kHsAbs         = 1.0e-30f;
constexpr float    kHsNormUp      = 1.0f + 1.0f / 1024.0f;

__device__ __forceinline__ double nc_hs_wave_sum_d(double v) {
#pragma unroll
    for (uint32_t m = 16u; m >= 1u; m >>= 1u) {
        const uint64_t u  = __builtin_bit_cast(uint64_t, v);
        const uint32_t lo = nc_xor_u(static_cast<uint32_t>(u), m);
        const uint32_t hi = nc_xor_u(static_cast<uint32_t>(u >> 32), m);
        v += __builtin_bit_cast(double, (static_cast<uint64_t>(hi) << 32) | lo);
    }
    return v;
}

// F32 upper bound of a non-negative FP64 value (+inf when it does not fit).
__device__ __forceinline__ float nc_hs_up(double v) { return static_cast<float>(v * (1.0 + 1.0e-6)); }

__device__ __forceinline__ void nc_hs_fp8x16(const uint4& u, float (&f)[16]) {
    nc_fp8x4(u.x, f[0], f[1], f[2], f[3]);
    nc_fp8x4(u.y, f[4], f[5], f[6], f[7]);
    nc_fp8x4(u.z, f[8], f[9], f[10], f[11]);
    nc_fp8x4(u.w, f[12], f[13], f[14], f[15]);
}

__device__ __forceinline__ float nc_hs_code(float q, float lo, float inv) {
    return fminf(fmaxf(rintf((q - lo) * inv), 0.0f), 3.0f);  // NaN -> 0
}

// One wave per row.
__global__ __launch_bounds__(kHsThreads) void k_nc_hs_build(const uint8_t* __restrict__ w,
                                                            const float* __restrict__ scale,
                                                            uint32_t* __restrict__ codes, float4* __restrict__ meta,
                                                            float* __restrict__ eps_out, uint32_t V, uint32_t K) {
    const uint32_t row = blockIdx.x * kHsWaves + (threadIdx.x >> 5);
    if (row >= V) return;  // wave-uniform; no barrier in this kernel
    const uint32_t lane = nc_lane();
    const uint32_t c16  = K / 16u;
    const uint4*   wr   = reinterpret_cast<const uint4*>(w + uint64_t(row) * K);
    const float    n    = static_cast<float>(K);

    float sq = 0.0f, sqq = 0.0f;
    for (uint32_t c = lane; c < c16; c += kWave) {
        float f[16];
        nc_hs_fp8x16(wr[c], f);
#pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            sq += f[j];
            sqq = fmaf(f[j], f[j], sqq);
        }
    }
    sq  = nc_wave_sum(sq);
    sqq = nc_wave_sum(sqq);
    const float mean = sq / n;
    // start at the MSE-optimal uniform 4-level quantizer of a Gaussian (step ~ 1 sigma), then Lloyd / LS refinement
    float step = sqrtf(fmaxf(sqq / n - mean * mean, 0.0f)) * 0.995f;
    float lo   = mean - 1.5f * step;
    for (uint32_t it = 0u; it < kHsFitIters; ++it) {
        const float inv = step > 0.0f ? 1.0f / step : 0.0f;
        float       c1 = 0.0f, c2 = 0.0f, cq = 0.0f;
        for (uint32_t c = lane; c < c16; c += kWave) {
            float f[16];
            nc_hs_fp8x16(wr[c], f);
#pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                const float code = nc_hs_code(f[j], lo, inv);
                c1 += code;
                c2 = fmaf(code, code, c2);
                cq = fmaf(code, f[j], cq);
            }
        }
        c1 = nc_wave_sum(c1);
        c2 = nc_wave_sum(c2);
        cq = nc_wave_sum(cq);
        const float den = n * c2 - c1 * c1;
        if (den > 0.0f) {
            step = (n * cq - c1 * sq) / den;
            lo   = (sq - step * c1) / n;
        }
    }

    // Final pass: pack the codes and measure the residual of EXACTLY the stored (lo, step, code) in FP64.
    const float inv = step > 0.0f ? 1.0f / step : 0.0f;
    double      sse = 0.0, nq = 0.0;
    for (uint32_t c = lane; c < c16; c += kWave) {
        float f[16];
        nc_hs_fp8x16(wr[c], f);
        uint32_t word = 0u;
#pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            const float    code = nc_hs_code(f[j], lo, inv);
            const double   qd   = static_cast<double>(f[j]);
            const double   d    = qd - (static_cast<double>(lo) + static_cast<double>(step) * static_cast<double>(code));
            sse += d * d;
            nq += qd * qd;
            word |= static_cast<uint32_t>(code) << (8u * (j & 3u) + 2u * (j >> 2));
        }
        codes[uint64_t(row) * c16 + c] = word;
    }
    sse = nc_hs_wave_sum_d(sse);
    nq  = nc_hs_wave_sum_d(nq);
    if (lane == 0u) {
        const float s  = scale[row];
        const bool  ok = __builtin_isfinite(sse) && __builtin_isfinite(s) && __builtin_isfinite(lo) &&
                        __builtin_isfinite(step);
        if (ok) {
            const double as  = fabs(static_cast<double>(s));
            const double res = sqrt(sse);
            const double mag = fabs(static_cast<double>(lo)) + 3.0 * fabs(static_cast<double>(step));
            const double b   = as * (res + static_cast<double>(kHsKappa) *
                                               (sqrt(nq) + sqrt(static_cast<double>(K)) * mag));
            meta[row]    = make_float4(lo, step, nc_hs_up(b), s);
            eps_out[row] = nc_hs_up(as * res);
        } else {
            meta[row]    = make_float4(0.0f, 0.0f, __builtin_inff(), 0.0f);
            eps_out[row] = __builtin_inff();
        }
    }
}

// ---- Stage A -------------------------------------------------------------------------------------------------------
// xinfo[m] = {||x[m]|| rounded up, sum x[m], ok, 0}; ok = 0 for NaN / inf / tiny / huge rows (-> full scan).
__global__ __launch_bounds__(32) void k_nc_hs_xinfo(const uint16_t* __restrict__ x, float4* __restrict__ xinfo,
                                                    uint32_t K) {
    const uint32_t  m = blockIdx.x, lane = nc_lane();
    const uint16_t* xr = x + uint64_t(m) * K;
    float           s = 0.0f, ss = 0.0f;
    for (uint32_t k = lane; k < K; k += kWave) {
        const float v = __builtin_bit_cast(float, static_cast<uint32_t>(xr[k]) << 16);
        s += v;
        ss = fmaf(v, v, ss);
    }
    s  = nc_wave_sum(s);
    ss = nc_wave_sum(ss);
    const bool ok = ss >= 1.0e-24f && ss <= 1.0e30f;
    if (lane == 0u) {
        xinfo[m] = make_float4(ok ? sqrtf(ss) * kHsNormUp : 0.0f, ok ? s : 0.0f, ok ? 1.0f : 0.0f, 0.0f);
    }
}

__device__ __forceinline__ void nc_am_wave_reduce(float& bv, uint32_t& bi) {
#pragma unroll
    for (uint32_t m = 16u; m >= 1u; m >>= 1u) {
        const float    ov = nc_xor_f(bv, m);
        const uint32_t oi = nc_xor_u(bi, m);
        if (nc_am_better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
}

// Contiguous row range per block, 4 rows per wave. seed [gridDim.x][4] = {best approximate lower bound, row id bits}.
template <uint32_t kM>
__global__ __launch_bounds__(kHsThreads) void k_nc_hs_scan(const uint16_t* __restrict__ x,
                                                           const uint32_t* __restrict__ codes,
                                                           const float4* __restrict__ meta,
                                                           const float4* __restrict__ xinfo, float* __restrict__ ub,
                                                           uint2* __restrict__ seed, uint32_t V, uint32_t K,
                                                           uint32_t M, uint32_t blk) {
    extern __shared__ uint4 s_hx[];  // x [kM][K / 8]
    __shared__ float    s_bv[kHsWaves][kM];
    __shared__ uint32_t s_bi[kHsWaves][kM];
    const uint32_t      k8 = K / 8u, c16 = K / 16u;
    for (uint32_t i = threadIdx.x; i < kM * k8; i += kHsThreads) {
        const uint32_t m = i / k8, c = i - m * k8;
        uint4          v = make_uint4(0u, 0u, 0u, 0u);
        if (m < M) v = *reinterpret_cast<const uint4*>(x + uint64_t(m) * K + 8u * c);
        s_hx[i] = v;
    }
    nc_lds_barrier();

    const uint32_t wid = threadIdx.x >> 5, lane = nc_lane();
    float          xn[kM], sx[kM], bv[kM];
    uint32_t       bi[kM];
#pragma unroll
    for (uint32_t m = 0u; m < kM; ++m) {
        const float4 xf = xinfo[m < M ? m : 0u];
        xn[m]           = xf.x;
        sx[m]           = xf.y;
        bv[m]           = -__builtin_inff();
        bi[m]           = kNone;
    }

    const uint32_t start = blockIdx.x * blk < V ? blockIdx.x * blk : V;
    const uint32_t end   = V - start < blk ? V : start + blk;
    for (uint32_t row0 = start + wid * kHsRowsPerWave; row0 < end; row0 += kHsWaves * kHsRowsPerWave) {
        float acc[kHsRowsPerWave][kM];
#pragma unroll
        for (uint32_t r = 0u; r < kHsRowsPerWave; ++r) {
#pragma unroll
            for (uint32_t m = 0u; m < kM; ++m) acc[r][m] = 0.0f;
        }
        for (uint32_t c = lane; c < c16; c += kWave) {
            uint32_t cw[kHsRowsPerWave];
#pragma unroll
            for (uint32_t r = 0u; r < kHsRowsPerWave; ++r) {
                const uint32_t row = row0 + r < end ? row0 + r : end - 1u;
                cw[r]              = codes[uint64_t(row) * c16 + c];
            }
#pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {  // elements 4 q .. 4 q + 3
                float cf[kHsRowsPerWave][4];
#pragma unroll
                for (uint32_t r = 0u; r < kHsRowsPerWave; ++r) {
                    const uint32_t u = (cw[r] >> (2u * q)) & 0x03030303u;
                    cf[r][0]         = static_cast<float>(u & 0xFFu);
                    cf[r][1]         = static_cast<float>((u >> 8) & 0xFFu);
                    cf[r][2]         = static_cast<float>((u >> 16) & 0xFFu);
                    cf[r][3]         = static_cast<float>(u >> 24);
                }
#pragma unroll
                for (uint32_t m = 0u; m < kM; ++m) {
                    const uint2 xv = reinterpret_cast<const uint2*>(s_hx + m * k8)[4u * c + q];
                    const float x0 = nc_bf16_lo(xv.x), x1 = nc_bf16_hi(xv.x);
                    const float x2 = nc_bf16_lo(xv.y), x3 = nc_bf16_hi(xv.y);
#pragma unroll
                    for (uint32_t r = 0u; r < kHsRowsPerWave; ++r) {
                        float s = acc[r][m];
                        s = fmaf(cf[r][0], x0, s);
                        s = fmaf(cf[r][1], x1, s);
                        s = fmaf(cf[r][2], x2, s);
                        s = fmaf(cf[r][3], x3, s);
                        acc[r][m] = s;
                    }
                }
            }
        }
#pragma unroll
        for (uint32_t r = 0u; r < kHsRowsPerWave; ++r) {
#pragma unroll
            for (uint32_t m = 0u; m < kM; ++m) {
                const float    dot = nc_wave_sum(acc[r][m]);
                const uint32_t row = row0 + r;
                if (lane == r * kM + m && row < end && m < M) {
                    const float4 mt  = meta[row];
                    float        u   = __builtin_inff();
                    float        low = -__builtin_inff();
                    if (mt.z < __builtin_inff()) {
                        const float sh = mt.w * fmaf(mt.y, dot, mt.x * sx[m]);
                        const float t  = mt.z * xn[m] + kHsAbs;
                        u              = sh + t;
                        low            = sh - t;
                    }
                    ub[uint64_t(m) * V + row] = u;
                    nc_am_take(low, row, bv[m], bi[m]);
                }
            }
        }
    }

#pragma unroll
    for (uint32_t m = 0u; m < kM; ++m) {
        nc_am_wave_reduce(bv[m], bi[m]);
        if (lane == 0u) {
            s_bv[wid][m] = bv[m];
            s_bi[wid][m] = bi[m];
        }
    }
    nc_lds_barrier();
    if (wid == 0u) {
#pragma unroll
        for (uint32_t m = 0u; m < kM; ++m) {
            float    v = lane < kHsWaves ? s_bv[lane][m] : -__builtin_inff();
            uint32_t i = lane < kHsWaves ? s_bi[lane][m] : kNone;
            nc_am_wave_reduce(v, i);
            if (lane == 0u) seed[blockIdx.x * kNcHsMaxRows + m] = make_uint2(__builtin_bit_cast(uint32_t, v), i);
        }
    }
}

// EXACT logit of one row for activation row xr: the body of k_nc_gemv_w4 (kM = 1, kRW = 1) and its epilogue
// (butterfly over the lane group, then * scale). Wave-uniform, no barrier.
__device__ __forceinline__ float nc_hs_exact_row(const uint8_t* w_row, const uint16_t* xr, float scale, uint32_t K,
                                                 uint32_t lpr) {
    NcGemvDevSeg sg{};
    sg.w   = w_row;
    sg.x   = xr;
    sg.K   = K;
    sg.n   = 1u;
    sg.lpr = lpr;
    sg.fp8 = 1u;
    float acc[1][1];
    acc[0][0] = 0.0f;
    nc_gemv_w4_body<1u, 1u, true, false>(sg, 1u, nullptr, 0u, nc_lane() & (lpr - 1u), acc);
    float v = acc[0][0];
    for (uint32_t msk = lpr >> 1; msk >= 1u; msk >>= 1u) v += nc_xor_f(v, msk);
    return v * scale;
}

// One block per row m: combine the per-block bounds; lb[m] = max(best approximate bound, exact logit of its row).
__global__ __launch_bounds__(kHsThreads) void k_nc_hs_seed(const uint8_t* __restrict__ w,
                                                           const float* __restrict__ scale,
                                                           const uint16_t* __restrict__ x,
                                                           const uint2* __restrict__ seed, float* __restrict__ lb,
                                                           uint32_t nscan, uint32_t K, uint32_t lpr) {
    __shared__ float    s_v[kHsWaves];
    __shared__ uint32_t s_i[kHsWaves];
    __shared__ float    s_best_v;
    __shared__ uint32_t s_best_i;
    const uint32_t      m = blockIdx.x, wid = threadIdx.x >> 5, lane = nc_lane();
    float               bv = -__builtin_inff();
    uint32_t            bi = kNone;
    for (uint32_t i = threadIdx.x; i < nscan; i += kHsThreads) {
        const uint2 p = seed[i * kNcHsMaxRows + m];
        nc_am_take(__builtin_bit_cast(float, p.x), p.y, bv, bi);
    }
    nc_am_wave_reduce(bv, bi);
    if (lane == 0u) {
        s_v[wid] = bv;
        s_i[wid] = bi;
    }
    nc_lds_barrier();
    if (wid == 0u) {
        float    v = lane < kHsWaves ? s_v[lane] : -__builtin_inff();
        uint32_t i = lane < kHsWaves ? s_i[lane] : kNone;
        nc_am_wave_reduce(v, i);
        if (lane == 0u) {
            s_best_v = v;
            s_best_i = i;
        }
    }
    nc_lds_barrier();
    if (wid != 0u) return;
    const float    approx = s_best_v;
    const uint32_t id     = s_best_i == kNone ? 0u : s_best_i;
    const float    y      = nc_hs_exact_row(w + uint64_t(id) * K, x + uint64_t(m) * K, scale[id], K, lpr);
    if (lane == 0u) lb[m] = y > approx ? y : approx;  // NaN y is ignored
}

__global__ __launch_bounds__(kHsThreads) void k_nc_hs_filter(const float* __restrict__ ub,
                                                             const float* __restrict__ lb,
                                                             uint32_t* __restrict__ bcount,
                                                             int32_t* __restrict__ blist, uint32_t V, uint32_t M,
                                                             uint32_t blk) {
    __shared__ uint32_t s_cnt[kHsWaves];
    const uint32_t      g = blockIdx.x, wid = threadIdx.x >> 5, lane = nc_lane();
    const uint32_t      start = g * blk < V ? g * blk : V;
    const uint32_t      end   = V - start < blk ? V : start + blk;
    const uint32_t      sub   = (end - start + kHsThreads - 1u) / kHsThreads;
    const uint32_t      n0    = start + threadIdx.x * sub < end ? start + threadIdx.x * sub : end;
    const uint32_t      n1    = end - n0 < sub ? end : n0 + sub;
    for (uint32_t m = 0u; m < M; ++m) {
        const float  l    = lb[m];
        const float* u    = ub + uint64_t(m) * V;
        uint32_t     mine = 0u;
        for (uint32_t v = n0; v < n1; ++v) mine += !(u[v] < l) ? 1u : 0u;  // ties and NaN stay candidates
        uint32_t pre = 0u, tot = mine;
#pragma unroll
        for (uint32_t h = 1u; h < kWave; h <<= 1u) {  // exclusive prefix + wave total
            const uint32_t o = nc_xor_u(tot, h);
            if ((lane & h) != 0u) pre += o;
            tot += o;
        }
        if (lane == 0u) s_cnt[wid] = tot;
        nc_lds_barrier();
        uint32_t base = 0u, all = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < kHsWaves; ++w) {
            const uint32_t c = s_cnt[w];
            if (w < wid) base += c;
            all += c;
        }
        const uint32_t slot = g * kNcHsMaxRows + m;
        uint32_t       pos  = base + pre;
        if (mine != 0u && pos < kNcHsCandCap) {
            for (uint32_t v = n0; v < n1 && pos < kNcHsCandCap; ++v) {
                if (!(u[v] < l)) blist[uint64_t(slot) * kNcHsCandCap + pos++] = static_cast<int32_t>(v);
            }
        }
        if (threadIdx.x == 0u) bcount[slot] = all;
        nc_lds_barrier();  // s_cnt is reused by the next m
    }
}

// force != 0 (screen disabled): every row goes to the full scan and nothing from Stage A is read.
__global__ __launch_bounds__(32) void k_nc_hs_compact(const uint32_t* __restrict__ bcount,
                                                      const int32_t* __restrict__ blist,
                                                      const float4* __restrict__ xinfo, int32_t* __restrict__ cand,
                                                      uint32_t* __restrict__ count, uint32_t* __restrict__ overflow,
                                                      uint32_t force) {
    if (nc_lane() != 0u) return;
    const uint32_t m     = blockIdx.x;
    uint32_t       total = 0u, out = 0u;
    if (force == 0u) {
        for (uint32_t g = 0u; g < kNcHsFilterBlocks; ++g) {
            const uint32_t slot = g * kNcHsMaxRows + m;
            const uint32_t c    = bcount[slot];
            const uint32_t take = c < kNcHsCandCap - out ? c : kNcHsCandCap - out;
            for (uint32_t i = 0u; i < take; ++i) {
                cand[m * kNcHsCandCap + out++] = blist[uint64_t(slot) * kNcHsCandCap + i];
            }
            total += c;
        }
    }
    while (out < kNcHsCandCap) cand[m * kNcHsCandCap + out++] = -1;
    count[m]    = total;
    overflow[m] = (force != 0u || xinfo[m].z == 0.0f || total > kNcHsCandCap) ? 1u : 0u;
}

// ---- Stage B: one wave per (candidate slot, m). -------------------------------------------------------------------
__global__ __launch_bounds__(32) void k_nc_hs_rescore(const uint8_t* __restrict__ w, const float* __restrict__ scale,
                                                      const uint16_t* __restrict__ x, const int32_t* __restrict__ cand,
                                                      const uint32_t* __restrict__ overflow,
                                                      float* __restrict__ cand_val, uint32_t K, uint32_t lpr) {
    const uint32_t j = blockIdx.x, m = blockIdx.y;
    if (overflow[m] != 0u) return;
    const int32_t id = cand[m * kNcHsCandCap + j];
    if (id < 0) return;
    const float y = nc_hs_exact_row(w + uint64_t(static_cast<uint32_t>(id)) * K, x + uint64_t(m) * K, scale[id], K, lpr);
    if (nc_lane() == 0u) cand_val[m * kNcHsCandCap + j] = y;
}

// ---- Stage C: k_nc_gemv_w4 (one FP8 segment, F32 out) behind a block-uniform early exit. ----------------------------
template <uint32_t kM, uint32_t kRW>
__global__ __launch_bounds__(kGvThreads) void k_nc_hs_full(const uint8_t* __restrict__ w,
                                                           const float* __restrict__ scale,
                                                           const uint16_t* __restrict__ x,
                                                           const uint32_t* __restrict__ overflow,
                                                           float* __restrict__ logits, uint32_t V, uint32_t K,
                                                           uint32_t M, uint32_t lpr) {
    constexpr bool kLds = kM >= 4u;
    extern __shared__ uint4 s_gv[];
    uint32_t any = 0u;
#pragma unroll
    for (uint32_t m = 0u; m < kM; ++m) {
        if (m < M) any |= overflow[m];
    }
    if (any == 0u) return;  // block-uniform (written by an earlier kernel), before any barrier

    NcGemvDevSeg sg{};
    sg.w   = w;
    sg.x   = x;
    sg.K   = K;
    sg.n   = V;
    sg.lpr = lpr;
    sg.fp8 = 1u;
    const uint32_t wid  = threadIdx.x >> 5;
    const uint32_t lane = nc_lane();
    const uint32_t q    = lane / lpr;
    const uint32_t g    = lane - q * lpr;
    const uint32_t rpw  = (kWave / lpr) * kRW;
    const uint32_t row0 = blockIdx.x * kGvWaves * rpw + wid * rpw + q * kRW;

    float acc[kRW][kM];
#pragma unroll
    for (uint32_t r = 0u; r < kRW; ++r) {
#pragma unroll
        for (uint32_t m = 0u; m < kM; ++m) acc[r][m] = 0.0f;
    }
    nc_gemv_w4_body<kM, kRW, true, kLds>(sg, M, s_gv, row0, g, acc);

#pragma unroll
    for (uint32_t r = 0u; r < kRW; ++r) {
        const uint32_t row = row0 + r;
#pragma unroll
        for (uint32_t m = 0u; m < kM; ++m) {
            float v = acc[r][m];
            for (uint32_t msk = lpr >> 1; msk >= 1u; msk >>= 1u) v += nc_xor_f(v, msk);
            if (g == ((r * kM + m) & (lpr - 1u)) && row < V && m < M) logits[uint64_t(m) * V + row] = v * scale[row];
        }
    }
}

// One 512-thread block per row m; candidate order is irrelevant (value desc with NaN -> -inf, then id asc).
__global__ __launch_bounds__(kAmThreads) void k_nc_hs_argmax(const float* __restrict__ logits,
                                                             const int32_t* __restrict__ cand,
                                                             const float* __restrict__ cand_val,
                                                             const uint32_t* __restrict__ overflow,
                                                             int32_t* __restrict__ ids, float* __restrict__ vals,
                                                             uint32_t V) {
    __shared__ float    s_v[kAmWaves];
    __shared__ uint32_t s_i[kAmWaves];
    const uint32_t      m  = blockIdx.x;
    float               bv = -__builtin_inff();
    uint32_t            bi = kNone;
    if (overflow[m] != 0u) {
        const float* p = logits + uint64_t(m) * V;
        for (uint32_t i = threadIdx.x; i < V; i += kAmThreads) nc_am_take(p[i], i, bv, bi);
    } else if (threadIdx.x < kNcHsCandCap) {
        const int32_t id = cand[m * kNcHsCandCap + threadIdx.x];
        if (id >= 0) nc_am_take(cand_val[m * kNcHsCandCap + threadIdx.x], static_cast<uint32_t>(id), bv, bi);
    }
    nc_am_wave_reduce(bv, bi);
    const uint32_t wid = threadIdx.x >> 5, lane = nc_lane();
    if (lane == 0u) {
        s_v[wid] = bv;
        s_i[wid] = bi;
    }
    nc_lds_barrier();
    if (wid == 0u) {
        bv = lane < kAmWaves ? s_v[lane] : -__builtin_inff();
        bi = lane < kAmWaves ? s_i[lane] : kNone;
        nc_am_wave_reduce(bv, bi);
        if (lane == 0u) {
            ids[m]  = bi == kNone ? 0 : static_cast<int32_t>(bi);
            vals[m] = bv;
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
    if constexpr (kM == 2u || kM == 4u) {   // MTP verify widths
        if (prm.d_active_m != nullptr) {
            hipLaunchKernelGGL((k_nc_gemv_w4<kM, kRW, kLds, kFmt, true>), dim3(gx), dim3(kGvThreads), lds, st, prm);
            return nc_hip(hipGetLastError(), "launch_nc_gemv(w4, active rows)");
        }
    }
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

template <uint32_t kM, uint32_t kRW, bool kFp8>
Status nc_launch_gemv_relu2_t(hipStream_t st, uint32_t gx, const uint16_t* x_raw, const void* w, const float* scale,
                              uint16_t* out, uint32_t M, uint32_t K, uint32_t N, uint32_t lpr, uint32_t rpb,
                              uint32_t total_blocks, float clamp) {
    const size_t lds = size_t(kM) * std::min<uint32_t>(K, kGvLdsElems / kM) * 2u;
    hipLaunchKernelGGL((k_nc_gemv_w4_relu2_sparse<kM, kRW, kFp8>), dim3(gx), dim3(kGvThreads), lds, st, x_raw, w, scale,
                       out, M, K, N, lpr, rpb, total_blocks, clamp);
    return nc_hip(hipGetLastError(), "launch_nc_gemv_relu2_sparse");
}

template <uint32_t kM, bool kFp8>
Status nc_launch_gemv_relu2_f(uint32_t rw, hipStream_t st, uint32_t gx, const uint16_t* x_raw, const void* w,
                              const float* scale, uint16_t* out, uint32_t M, uint32_t K, uint32_t N, uint32_t lpr,
                              uint32_t rpb, uint32_t total_blocks, float clamp) {
    if constexpr (kM < 16u || kFp8) {
        if (rw >= 2u) {
            return nc_launch_gemv_relu2_t<kM, 2u, kFp8>(st, gx, x_raw, w, scale, out, M, K, N, lpr, rpb, total_blocks,
                                                        clamp);
        }
    }
    return nc_launch_gemv_relu2_t<kM, 1u, kFp8>(st, gx, x_raw, w, scale, out, M, K, N, lpr, rpb, total_blocks, clamp);
}

template <uint32_t kM>
Status nc_launch_gemv_relu2_m(uint32_t rw, bool fp8, hipStream_t st, uint32_t gx, const uint16_t* x_raw, const void* w,
                              const float* scale, uint16_t* out, uint32_t M, uint32_t K, uint32_t N, uint32_t lpr,
                              uint32_t rpb, uint32_t total_blocks, float clamp) {
    if (fp8) {
        return nc_launch_gemv_relu2_f<kM, true>(rw, st, gx, x_raw, w, scale, out, M, K, N, lpr, rpb, total_blocks,
                                                clamp);
    }
    return nc_launch_gemv_relu2_f<kM, false>(rw, st, gx, x_raw, w, scale, out, M, K, N, lpr, rpb, total_blocks, clamp);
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
                      uint32_t nseg, DeviceView active_rows_u32) {
    constexpr const char* fn = "launch_nc_gemv";
    if (M == 0u || nseg == 0u) return Status::Ok();
    if (M > kNcGemvMaxRows) return nc_bad(fn, "M must be <= 16");
    if (segs == nullptr || nseg > kNcGemvMaxSegs) return nc_bad(fn, "1 <= nseg <= 10 segments required");
    if (active_rows_u32.valid() && (!nc_holds(active_rows_u32, 4u) || !nc_aligned(active_rows_u32, 4u))) {
        return nc_bad(fn, "active_rows_u32 must be >= 4 B and 4 B aligned");
    }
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
    prm.M          = M;
    prm.nseg       = nseg;
    prm.d_active_m = active_rows_u32.valid() ? static_cast<const uint32_t*>(active_rows_u32.dev_ptr) : nullptr;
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

Status launch_nc_gemv_relu2_sparse(HipStream& stream, DeviceView x_raw_bf16, uint32_t M, uint32_t K, DeviceView w,
                                   DeviceView scale_f32, DeviceView out_bf16, uint32_t N, bool fp8, float clamp) {
    constexpr const char* fn = "launch_nc_gemv_relu2_sparse";
    if (M == 0u || N == 0u) return Status::Ok();
    if (M > kNcGemvMaxRows) return nc_bad(fn, "M must be <= 16");
    if (K == 0u || K % 16u != 0u) return nc_bad(fn, "K must be a non-zero multiple of 16");
    if (!(clamp > 0.0f) || !(clamp == clamp && clamp - clamp == 0.0f)) return nc_bad(fn, "clamp must be finite and > 0");
    if (!nc_holds(x_raw_bf16, uint64_t(M) * K * 2u) || !nc_aligned(x_raw_bf16, 16u)) {
        return nc_bad(fn, "x_raw_bf16 too small / not 16 B aligned");
    }
    if (!nc_holds(w, uint64_t(N) * K * (fp8 ? 1u : 2u)) || !nc_aligned(w, 16u)) {
        return nc_bad(fn, "w too small / not 16 B aligned");
    }
    if (fp8 && (!nc_holds(scale_f32, uint64_t(N) * 4u) || !nc_aligned(scale_f32, 4u))) {
        return nc_bad(fn, "scale_f32 too small / not 4 B aligned");
    }
    if (!nc_holds(out_bf16, uint64_t(M) * N * 2u) || !nc_aligned(out_bf16, 2u)) {
        return nc_bad(fn, "out_bf16 too small / not 2 B aligned");
    }
    const uint32_t kM  = M <= 1u ? 1u : M <= 2u ? 2u : M <= 4u ? 4u : M <= 8u ? 8u : 16u;
    uint32_t       rw  = N >= 2048u ? 2u : 1u;
    if (kM == 16u && !fp8) rw = 1u;
    const uint32_t lpr = nc_gemv_lpr(K);
    const uint32_t rpb = kGvWaves * (kWave / lpr) * rw;
    const uint64_t blks = (uint64_t(N) + rpb - 1u) / rpb;
    if (blks > kMaxGridX - 4096u) return nc_bad(fn, "grid too large");
    const uint32_t    total_blocks = static_cast<uint32_t>(blks);
    const uint32_t    gx           = nc_avoid_2048(total_blocks, kGvWaves);
    const hipStream_t st           = nc_stream(stream);
    const auto*       xp           = static_cast<const uint16_t*>(x_raw_bf16.dev_ptr);
    const auto*       sp           = fp8 ? static_cast<const float*>(scale_f32.dev_ptr) : nullptr;
    auto*             op           = static_cast<uint16_t*>(out_bf16.dev_ptr);
    switch (kM) {
        case 1u: return nc_launch_gemv_relu2_m<1u>(rw, fp8, st, gx, xp, w.dev_ptr, sp, op, M, K, N, lpr, rpb, total_blocks, clamp);
        case 2u: return nc_launch_gemv_relu2_m<2u>(rw, fp8, st, gx, xp, w.dev_ptr, sp, op, M, K, N, lpr, rpb, total_blocks, clamp);
        case 4u: return nc_launch_gemv_relu2_m<4u>(rw, fp8, st, gx, xp, w.dev_ptr, sp, op, M, K, N, lpr, rpb, total_blocks, clamp);
        case 8u: return nc_launch_gemv_relu2_m<8u>(rw, fp8, st, gx, xp, w.dev_ptr, sp, op, M, K, N, lpr, rpb, total_blocks, clamp);
        default: return nc_launch_gemv_relu2_m<16u>(rw, fp8, st, gx, xp, w.dev_ptr, sp, op, M, K, N, lpr, rpb, total_blocks, clamp);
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
                            DeviceView out_ids_i32, DeviceView out_vals_f32, DeviceView active_rows_u32) {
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
    if (active_rows_u32.valid() && (!nc_holds(active_rows_u32, 4u) || !nc_aligned(active_rows_u32, 4u))) {
        return nc_bad(fn, "active_rows_u32 must be >= 4 B and 4 B aligned");
    }
    const bool      vec4  = cols % 4u == 0u && ld % 4u == 0u && nc_aligned(logits_f32, 16u);
    const uint32_t* d_act = active_rows_u32.valid() ? static_cast<const uint32_t*>(active_rows_u32.dev_ptr) : nullptr;
    hipLaunchKernelGGL(k_nc_argmax, dim3(rows), dim3(kAmThreads), 0, nc_stream(stream),
                       static_cast<const float*>(logits_f32.dev_ptr), cols, ld, vec4 ? 1u : 0u,
                       static_cast<int32_t*>(out_ids_i32.dev_ptr), static_cast<float*>(out_vals_f32.dev_ptr), d_act);
    return nc_hip(hipGetLastError(), fn);
}

// =====================================================================================================================
// [W6 Research] Speculative Prefix Early-Rejection lm_head host side
// =====================================================================================================================
namespace {

std::atomic<int> g_nc_early_reject_lm_override{-1};  // -1 = env / default (off; opt-in after tatooine #21390 A/B), 0 = off, 1 = on

bool nc_early_reject_lm_env() noexcept {
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_NC_EARLY_REJECT_LM");
        return e != nullptr && (std::string_view(e) == "1" || std::string_view(e) == "true" ||
                                std::string_view(e) == "on" || std::string_view(e) == "TRUE" ||
                                std::string_view(e) == "ON");
    }();
    return on;
}

} // namespace

bool nc_early_reject_lm_enabled() noexcept {
    const int ov = g_nc_early_reject_lm_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return nc_early_reject_lm_env();
}

void nc_set_early_reject_lm_override_for_test(int mode) noexcept {
    g_nc_early_reject_lm_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

Status launch_nc_lmhead_early_reject_seed(HipStream& stream, DeviceView x_bf16, uint32_t R, uint32_t K,
                                          DeviceView w_lm, DeviceView w_scale_f32, uint32_t vocab_begin,
                                          uint32_t V_local, DeviceView draft_ids_i32, DeviceView seed_ids_i32,
                                          uint32_t num_seeds, DeviceView out_summary_u4,
                                          DeviceView out_active_rows_u32) {
    constexpr const char* fn = "launch_nc_lmhead_early_reject_seed";
    if (R == 0u) return Status::Ok();
    if (R > kNcEarlyRejectMaxRows) return nc_bad(fn, "R must be in [1, 4]");
    if (K == 0u || K % 16u != 0u || K > kNcEarlyRejectMaxK) return nc_bad(fn, "need 0 < K <= 4096, K % 16 == 0");
    if (V_local == 0u || uint64_t(vocab_begin) + V_local > 0x7FFFFFFFull) return nc_bad(fn, "bad vocab shard bounds");
    if (num_seeds > kNcEarlyRejectMaxSeeds) return nc_bad(fn, "num_seeds must be <= 64");
    if (!out_summary_u4.valid() && !out_active_rows_u32.valid()) {
        return nc_bad(fn, "at least one of out_summary_u4 or out_active_rows_u32 must be valid");
    }
    const bool     fp8 = w_scale_f32.valid();
    const uint64_t wb  = uint64_t(V_local) * K * (fp8 ? 1u : 2u);
    if (!nc_holds(x_bf16, uint64_t(R) * K * 2u) || !nc_aligned(x_bf16, 16u)) {
        return nc_bad(fn, "x_bf16 too small / not 16 B aligned");
    }
    if (!nc_holds(w_lm, wb) || !nc_aligned(w_lm, 16u)) return nc_bad(fn, "w_lm too small / not 16 B aligned");
    if (fp8 && (!nc_holds(w_scale_f32, uint64_t(V_local) * 4u) || !nc_aligned(w_scale_f32, 4u))) {
        return nc_bad(fn, "w_scale_f32 too small / not 4 B aligned");
    }
    const uint32_t K_drafts = R - 1u;
    if (K_drafts > 0u && (!nc_holds(draft_ids_i32, uint64_t(K_drafts) * 4u) || !nc_aligned(draft_ids_i32, 4u))) {
        return nc_bad(fn, "draft_ids_i32 too small / not 4 B aligned");
    }
    if (num_seeds > 0u && (!nc_holds(seed_ids_i32, uint64_t(num_seeds) * 4u) || !nc_aligned(seed_ids_i32, 4u))) {
        return nc_bad(fn, "seed_ids_i32 too small / not 4 B aligned");
    }
    if (out_summary_u4.valid() && (!nc_holds(out_summary_u4, kNcEarlyRejectSummaryBytes) ||
                                   !nc_aligned(out_summary_u4, 16u))) {
        return nc_bad(fn, "out_summary_u4 must be >= 64 B and 16 B aligned");
    }
    if (out_active_rows_u32.valid() && (!nc_holds(out_active_rows_u32, 4u) || !nc_aligned(out_active_rows_u32, 4u))) {
        return nc_bad(fn, "out_active_rows_u32 must be >= 4 B and 4 B aligned");
    }

    const size_t   lds   = size_t(K_drafts) * K * 2u;
    const auto*    x     = static_cast<const uint16_t*>(x_bf16.dev_ptr);
    const void*    w     = w_lm.dev_ptr;
    const auto*    scale = fp8 ? static_cast<const float*>(w_scale_f32.dev_ptr) : nullptr;
    const auto*    d_ids = K_drafts > 0u ? static_cast<const int32_t*>(draft_ids_i32.dev_ptr) : nullptr;
    const auto*    s_ids = num_seeds > 0u ? static_cast<const int32_t*>(seed_ids_i32.dev_ptr) : nullptr;
    auto*          summ  = out_summary_u4.valid() ? static_cast<uint4*>(out_summary_u4.dev_ptr) : nullptr;
    auto*          act   = out_active_rows_u32.valid() ? static_cast<uint32_t*>(out_active_rows_u32.dev_ptr) : nullptr;
    if (fp8) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_lmhead_early_reject_seed<true>), dim3(1), dim3(kErThreads), lds,
                           nc_stream(stream), x, K_drafts, K, w, scale, vocab_begin, V_local, d_ids, s_ids, num_seeds,
                           summ, act);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_lmhead_early_reject_seed<false>), dim3(1), dim3(kErThreads), lds,
                           nc_stream(stream), x, K_drafts, K, w, scale, vocab_begin, V_local, d_ids, s_ids, num_seeds,
                           summ, act);
    }
    return nc_hip(hipGetLastError(), fn);
}

// =====================================================================================================================
// [W5] HeadScreen host side
// =====================================================================================================================
namespace {

std::atomic<int> g_nc_hs_w5_override{-1};  // -1 = env / default (off, opt-in "1"), 0 = off, 1 = on

bool nc_hs_w5_env() noexcept {
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_NC_HEAD_SCREEN_W5");
        return e != nullptr && std::string_view(e) == "1";
    }();
    return on;
}

Status nc_hs_check_shape(const char* fn, uint32_t V, uint32_t K) {
    if (K == 0u || K % 16u != 0u || K > kNcHsMaxK) return nc_bad(fn, "need 0 < K <= 4096, K % 16 == 0");
    if (V > 0x7FFFFFFFu) return nc_bad(fn, "V too large");
    return Status::Ok();
}

template <uint32_t kM>
Status nc_hs_launch_full(uint32_t rw, hipStream_t st, uint32_t V, uint32_t K, uint32_t M, const uint8_t* w,
                         const float* scale, const uint16_t* x, const uint32_t* overflow, float* logits) {
    const uint32_t lpr    = nc_gemv_lpr(K);
    const uint32_t rpb    = kGvWaves * (kWave / lpr) * rw;
    const uint32_t gx     = nc_avoid_2048(static_cast<uint32_t>((uint64_t(V) + rpb - 1u) / rpb), kGvWaves);
    const size_t   lds    = kM >= 4u ? size_t(kM) * std::min<uint32_t>(K, kGvLdsElems / kM) * 2u : 0u;
    if constexpr (kM == 1u) {
        if (rw == 8u) {
            hipLaunchKernelGGL((k_nc_hs_full<kM, 8u>), dim3(gx), dim3(kGvThreads), lds, st, w, scale, x, overflow,
                               logits, V, K, M, lpr);
            return nc_hip(hipGetLastError(), "launch_nc_fp8_head_screen_argmax(full)");
        }
    }
    if (rw >= 4u) {
        hipLaunchKernelGGL((k_nc_hs_full<kM, 4u>), dim3(gx), dim3(kGvThreads), lds, st, w, scale, x, overflow, logits,
                           V, K, M, lpr);
    } else if (rw == 2u) {
        hipLaunchKernelGGL((k_nc_hs_full<kM, 2u>), dim3(gx), dim3(kGvThreads), lds, st, w, scale, x, overflow, logits,
                           V, K, M, lpr);
    } else {
        hipLaunchKernelGGL((k_nc_hs_full<kM, 1u>), dim3(gx), dim3(kGvThreads), lds, st, w, scale, x, overflow, logits,
                           V, K, M, lpr);
    }
    return nc_hip(hipGetLastError(), "launch_nc_fp8_head_screen_argmax(full)");
}

template <uint32_t kM>
Status nc_hs_launch_scan(hipStream_t st, uint32_t gx, const uint16_t* x, const uint32_t* codes, const float4* meta,
                         const float4* xinfo, float* ub, uint2* seed, uint32_t V, uint32_t K, uint32_t M) {
    const uint32_t blk = static_cast<uint32_t>((uint64_t(V) + gx - 1u) / gx);
    hipLaunchKernelGGL(k_nc_hs_scan<kM>, dim3(gx), dim3(kHsThreads), size_t(kM) * K * 2u, st, x, codes, meta, xinfo,
                       ub, seed, V, K, M, blk);
    return nc_hip(hipGetLastError(), "launch_nc_fp8_head_screen_argmax(scan)");
}

} // namespace

bool nc_head_screen_w5_enabled() noexcept {
    const int ov = g_nc_hs_w5_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return nc_hs_w5_env();
}

void nc_set_head_screen_w5_override_for_test(int mode) noexcept {
    g_nc_hs_w5_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

Status launch_nc_fp8_hs_build(HipStream& stream, DeviceView w_q, DeviceView w_scale, uint32_t V, uint32_t K,
                              DeviceView table) {
    constexpr const char* fn = "launch_nc_fp8_hs_build";
    if (V == 0u) return Status::Ok();
    if (Status s = nc_hs_check_shape(fn, V, K); !s.ok()) return s;
    const NcFp8HsTableLayout t = nc_fp8_hs_table_layout(V, K);
    if (!nc_holds(w_q, uint64_t(V) * K) || !nc_holds(w_scale, uint64_t(V) * 4u) || !nc_holds(table, t.bytes)) {
        return nc_bad(fn, "views too small");
    }
    if (!nc_aligned(w_q, 16u) || !nc_aligned(w_scale, 4u) || !nc_aligned(table, 16u)) {
        return nc_bad(fn, "alignment (w_q / table 16 B, scale 4 B) required");
    }
    auto*          base = static_cast<uint8_t*>(table.dev_ptr);
    const uint32_t gx   = nc_avoid_2048(static_cast<uint32_t>((uint64_t(V) + kHsWaves - 1u) / kHsWaves), kHsWaves);
    hipLaunchKernelGGL(k_nc_hs_build, dim3(gx), dim3(kHsThreads), 0, nc_stream(stream),
                       static_cast<const uint8_t*>(w_q.dev_ptr), static_cast<const float*>(w_scale.dev_ptr),
                       reinterpret_cast<uint32_t*>(base + t.codes), reinterpret_cast<float4*>(base + t.meta),
                       reinterpret_cast<float*>(base + t.eps), V, K);
    return nc_hip(hipGetLastError(), fn);
}

Status launch_nc_fp8_head_screen_argmax(HipStream& stream, DeviceView x_bf16, uint32_t M, uint32_t K, DeviceView w_q,
                                        DeviceView w_scale, uint32_t V, DeviceView table, DeviceView scratch,
                                        DeviceView out_ids_i32, DeviceView out_vals_f32) {
    constexpr const char* fn = "launch_nc_fp8_head_screen_argmax";
    if (M == 0u) return Status::Ok();
    if (M > kNcHsMaxRows) return nc_bad(fn, "M must be <= 4");
    if (V == 0u) return nc_bad(fn, "V must be > 0");
    if (Status s = nc_hs_check_shape(fn, V, K); !s.ok()) return s;
    const bool                   screen = nc_head_screen_w5_enabled();
    const NcFp8HsScratchLayout   l      = nc_fp8_hs_scratch_layout(M, V);
    const NcFp8HsTableLayout     t      = nc_fp8_hs_table_layout(V, K);
    if (!nc_holds(x_bf16, uint64_t(M) * K * 2u) || !nc_holds(w_q, uint64_t(V) * K) ||
        !nc_holds(w_scale, uint64_t(V) * 4u) || !nc_holds(scratch, l.bytes) || !nc_holds(out_ids_i32, uint64_t(M) * 4u) ||
        !nc_holds(out_vals_f32, uint64_t(M) * 4u) || (screen && !nc_holds(table, t.bytes))) {
        return nc_bad(fn, "views too small");
    }
    if (!nc_aligned(x_bf16, 16u) || !nc_aligned(w_q, 16u) || !nc_aligned(w_scale, 4u) || !nc_aligned(scratch, 16u) ||
        !nc_aligned(out_ids_i32, 4u) || !nc_aligned(out_vals_f32, 4u) || (screen && !nc_aligned(table, 16u))) {
        return nc_bad(fn, "alignment (x / w_q / table / scratch 16 B, scale / outputs 4 B) required");
    }

    const hipStream_t st    = nc_stream(stream);
    const auto*       x     = static_cast<const uint16_t*>(x_bf16.dev_ptr);
    const auto*       w     = static_cast<const uint8_t*>(w_q.dev_ptr);
    const auto*       scale = static_cast<const float*>(w_scale.dev_ptr);
    auto*             sb    = static_cast<uint8_t*>(scratch.dev_ptr);
    auto*             ovf   = reinterpret_cast<uint32_t*>(sb + l.overflow);
    auto*             count = reinterpret_cast<uint32_t*>(sb + l.count);
    auto*             lb    = reinterpret_cast<float*>(sb + l.lb);
    auto*             xinfo = reinterpret_cast<float4*>(sb + l.xinfo);
    auto*             seed  = reinterpret_cast<uint2*>(sb + l.seed);
    auto*             cand  = reinterpret_cast<int32_t*>(sb + l.cand);
    auto*             cval  = reinterpret_cast<float*>(sb + l.cand_val);
    auto*             bcnt  = reinterpret_cast<uint32_t*>(sb + l.bcount);
    auto*             blist = reinterpret_cast<int32_t*>(sb + l.blist);
    auto*             ub    = reinterpret_cast<float*>(sb + l.ub);
    auto*             lg    = reinterpret_cast<float*>(sb + l.logits);
    const uint32_t    kM    = M <= 1u ? 1u : M <= 2u ? 2u : 4u;
    const uint32_t    lpr   = nc_gemv_lpr(K);

    if (screen) {
        const auto*    tb    = static_cast<const uint8_t*>(table.dev_ptr);
        const auto*    codes = reinterpret_cast<const uint32_t*>(tb + t.codes);
        const auto*    meta  = reinterpret_cast<const float4*>(tb + t.meta);
        const uint32_t gs    = nc_avoid_2048(
            std::min<uint32_t>(static_cast<uint32_t>((uint64_t(V) + 31u) / 32u), kNcHsScanBlocks), kHsWaves);

        hipLaunchKernelGGL(k_nc_hs_xinfo, dim3(M), dim3(32), 0, st, x, xinfo, K);
        if (Status s = nc_hip(hipGetLastError(), fn); !s.ok()) return s;
        Status s = kM == 1u   ? nc_hs_launch_scan<1u>(st, gs, x, codes, meta, xinfo, ub, seed, V, K, M)
                   : kM == 2u ? nc_hs_launch_scan<2u>(st, gs, x, codes, meta, xinfo, ub, seed, V, K, M)
                              : nc_hs_launch_scan<4u>(st, gs, x, codes, meta, xinfo, ub, seed, V, K, M);
        if (!s.ok()) return s;
        hipLaunchKernelGGL(k_nc_hs_seed, dim3(M), dim3(kHsThreads), 0, st, w, scale, x, seed, lb, gs, K, lpr);
        if (s = nc_hip(hipGetLastError(), fn); !s.ok()) return s;
        const uint32_t blk = static_cast<uint32_t>((uint64_t(V) + kNcHsFilterBlocks - 1u) / kNcHsFilterBlocks);
        hipLaunchKernelGGL(k_nc_hs_filter, dim3(kNcHsFilterBlocks), dim3(kHsThreads), 0, st, ub, lb, bcnt, blist, V, M,
                           blk);
        if (s = nc_hip(hipGetLastError(), fn); !s.ok()) return s;
    }
    hipLaunchKernelGGL(k_nc_hs_compact, dim3(M), dim3(32), 0, st, bcnt, blist, xinfo, cand, count, ovf,
                       screen ? 0u : 1u);
    if (Status s = nc_hip(hipGetLastError(), fn); !s.ok()) return s;
    if (screen) {
        hipLaunchKernelGGL(k_nc_hs_rescore, dim3(kNcHsCandCap, M), dim3(32), 0, st, w, scale, x, cand, ovf, cval, K,
                           lpr);
        if (Status s = nc_hip(hipGetLastError(), fn); !s.ok()) return s;
    }
    const uint32_t rw = nc_gemv_w4_rows_per_lane(M, V, true);
    Status         s  = kM == 1u   ? nc_hs_launch_full<1u>(rw, st, V, K, M, w, scale, x, ovf, lg)
                        : kM == 2u ? nc_hs_launch_full<2u>(rw, st, V, K, M, w, scale, x, ovf, lg)
                                   : nc_hs_launch_full<4u>(rw, st, V, K, M, w, scale, x, ovf, lg);
    if (!s.ok()) return s;
    hipLaunchKernelGGL(k_nc_hs_argmax, dim3(M), dim3(kAmThreads), 0, st, lg, cand, cval, ovf,
                       static_cast<int32_t*>(out_ids_i32.dev_ptr), static_cast<float*>(out_vals_f32.dev_ptr), V);
    return nc_hip(hipGetLastError(), fn);
}

} // namespace magneto::nemochonk
