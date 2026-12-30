// models/nemochonk/kernels/nemochonk_p2p.hip -- NemoChonk TP = 2 P2P collectives (contract: nemochonk_p2p.hpp).
//
// IEEE-strict TU (NOT `*_wmma*`: cmake/HipR9700.cmake compiles it with `-fno-fast-math -ffp-contract=off`). gfx1201 wave32
// discipline: __launch_bounds__ on every kernel, LDS-only workgroup barriers (`s_wait_dscnt 0; s_barrier`, no global_inv);
// the only cache invalidates are the per-wave SYSTEM acquires of the communication protocol (inherent to a consumer of
// peer posted writes, exactly like core/kernels/p2p_allreduce.hip). Register arrays are indexed by unrolled constants
// only (PRIV = 0). Only plain stores / RELEASE atomic stores go to peer memory (no PCIe read-modify-write).
//
// The device helpers below are verbatim copies of the core ones (core keeps them in an anonymous namespace): the
// protocol (release -> signal -> relaxed poll -> acquire), the RNE cast (`f32_to_bf16_bits_rne`) and the wide-residual
// math (`k_nc_wide_fused` of nemochonk_wide_gdp.hip) must be bit-for-bit the same expressions.

#include "nemochonk_p2p.hpp"

#include "common.cuh"
#include "nemochonk_linear.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <string>

namespace magneto::nemochonk {
namespace {

using k_p2p::kP2P1wgFlagsOffsetU64;
using k_p2p::kP2P1wgMaxIndices;
using k_p2p::kP2P1wgRecvBytes;
using k_p2p::kP2P1wgSlotBytes;
using k_p2p::kP2P1wgTokenBytes;
using k_p2p::kP2PBulkFlagsOffsetU64;
using k_p2p::kP2PBulkPipeFlagsOffsetU64;
using k_p2p::kP2PChunks;
using k_p2p::kP2PCtrlBulkOffset;
using k_p2p::kP2PCtrlBulkPipeOffset;
using k_p2p::kP2PCtrlBytes;
using k_p2p::kP2PCtrlSeq1wgOffset;
using k_p2p::kP2PCtrlSeqBytes;
using k_p2p::kP2PErrSpinTimeout;
using k_p2p::kP2PFlagsBytes;
using k_p2p::kP2PFlagStrideU64;
using k_p2p::kP2PMaxBlocks;
using k_p2p::P2PAllReduceState;

using kernels::bf_hi;
using kernels::bf_lo;
using kernels::bf_pack2;
using kernels::wave32_sum;

constexpr uint32_t kWideThreads  = 256u;
constexpr uint32_t kWideChunks   = 2u;  // uint4 chunks per thread: i = tid + 256 j (== k_nc_wide_fused)
constexpr uint32_t kBulkThreads  = 256u;
constexpr uint32_t kBulkBlocks   = 240u;  // 1920 waves: outside every 2048 k +- 64 stall band (== core bulk grids)
constexpr uint32_t kArgmaxMaxThr = 512u;  // num_blocks == 1 states launch one 512-thread block (core rule)
static_assert(kNcP2PWideMaxHidden == kWideThreads * 8u * kWideChunks, "wide fused: 2 uint4 chunks / thread");
static_assert(kNcP2PMixMoeMaxLat == kWideThreads * 8u, "mixmoe fused: 1 uint4 / thread for moe_y");
static_assert(uint64_t(kNcP2PWideMaxHidden) * 2u <= kP2P1wgTokenBytes, "wide fused: a BF16 token fits one 1wg region");
static_assert(kNcP2PWideMaxTokens <= kP2P1wgMaxIndices, "wide fused: one 1wg index per token");
static_assert(kNcP2PArgmaxMaxRows <= 256u, "argmax: rows must fit one 256-thread block");
static_assert((kBulkBlocks * (kBulkThreads / 32u) + 64u) % 2048u >= 128u, "bulk grid outside the 2048-wave stall bands");

// =====================================================================================================================
// Device helpers (protocol: verbatim core/kernels/p2p_allreduce.hip)
// =====================================================================================================================
__device__ __forceinline__ void nc_release_system_then_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");  // system scope: s_wait_storecnt 0 + global_wb SYS
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#endif
}

__device__ __forceinline__ void nc_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#endif
}

__device__ __forceinline__ void nc_acquire_system() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");  // system scope
#else
    __threadfence_system();
#endif
}

// Relaxed SYSTEM polls of a LOCAL flag until >= epoch (no acquire). false (+ kP2PErrSpinTimeout) after spin_limit polls.
__device__ __forceinline__ bool nc_spin_flag(uint64_t* flag, uint64_t epoch, uint64_t spin_limit, uint32_t sleep,
                                             uint32_t* err) {
    uint64_t spins = 0;
    while (__hip_atomic_load(flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < epoch) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
        if (sleep != 0u) __builtin_amdgcn_s_sleep(1);
#else
        (void)sleep;
#endif
        ++spins;
        if (spin_limit != 0u && spins >= spin_limit) {
            if ((threadIdx.x & 31u) == 0u) {
                __hip_atomic_fetch_or(err, kP2PErrSpinTimeout, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
            return false;
        }
    }
    return true;
}

__device__ __forceinline__ bool nc_wait_flag(uint64_t* flag, uint64_t epoch, uint64_t spin_limit, uint32_t sleep,
                                             uint32_t* err) {
    if (!nc_spin_flag(flag, epoch, spin_limit, sleep, err)) return false;
    nc_acquire_system();
    return true;
}

// Forces the (per-thread) load of the epoch word to complete BEFORE the release barrier: thread 0 overwrites seq[] after
// that barrier, so a wave that pushes nothing (whose epoch is otherwise only consumed after the barrier) must not have its
// load still in flight. An asm input operand needs the value in a register -> the compiler emits the load wait here.
__device__ __forceinline__ void nc_pin_epoch(uint64_t e) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t lo = static_cast<uint32_t>(e);
    asm volatile("" ::"v"(lo));
#else
    (void)e;
#endif
}

// After thread 0 observed flag >= epoch and published it through an LDS-only barrier: wave 0 only fences, waves 1..7
// observe the monotone flag (first poll hits) and fence for their own CU (core p2p_acquire_observed_flag).
__device__ __forceinline__ void nc_acquire_observed_flag(uint64_t* flag, uint64_t epoch, uint32_t wave) {
    if (wave != 0u) {
        while (__hip_atomic_load(flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < epoch) {
        }
    }
    nc_acquire_system();
}

// Core f32_to_bf16_bits_rne verbatim (RNE; NaN -> quiet NaN, sign kept).
__device__ __forceinline__ uint32_t nc_ar_f2bf(float f) {
    const uint32_t u    = __float_as_uint(f);
    const uint32_t qnan = (u >> 16) | 0x0040u;
    const uint32_t rne  = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    return (((u & 0x7FFFFFFFu) > 0x7F800000u) ? qnan : rne) & 0xFFFFu;
}

// One BF16 pair word of the fixed-order reduce: bf16(f32(x_rank0) + f32(x_rank1)) per half (== k_p2p_allreduce_2rank
// <BF16, BF16>: x0 = r0 ? local : peer, x1 = r0 ? peer : local, s = x0 + x1, RNE).
__device__ __forceinline__ uint32_t nc_ar_add2(bool r0, uint32_t lw, uint32_t pw) {
    const float l0 = __uint_as_float(lw << 16), l1 = __uint_as_float(lw & 0xFFFF0000u);
    const float p0 = __uint_as_float(pw << 16), p1 = __uint_as_float(pw & 0xFFFF0000u);
    const float s0 = (r0 ? l0 : p0) + (r0 ? p0 : l0);
    const float s1 = (r0 ? l1 : p1) + (r0 ? p1 : l1);
    return nc_ar_f2bf(s0) | (nc_ar_f2bf(s1) << 16);
}

__device__ __forceinline__ uint4 nc_ar_add8(bool r0, uint4 l, uint4 p) {
    return make_uint4(nc_ar_add2(r0, l.x, p.x), nc_ar_add2(r0, l.y, p.y), nc_ar_add2(r0, l.z, p.z),
                      nc_ar_add2(r0, l.w, p.w));
}

// ---- wide-residual math: nemochonk_wide_gdp.hip verbatim ------------------------------------------------------------
__device__ __forceinline__ float nc_sigmoid_f32(float v) { return 1.0f / (1.0f + expf(-v)); }

__device__ __forceinline__ float nc_block256_sum(float v, float* red) {
    v = wave32_sum(v);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid  = threadIdx.x >> 5;
    if (lane == 0u) red[wid] = v;
    nc_lds_barrier();
    float s = red[0];
#pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) s += red[i];
    nc_lds_barrier();
    return s;
}

__device__ __forceinline__ float nc_wide_write1(float x, float u, float r, float w) {
    const float a = x * r;
    const float b = u * w;
    return a + b;
}

__device__ __forceinline__ float2 nc_wide_upd2(uint32_t uw, uint32_t ew, bool has_extra) {
    float lo = bf_lo(uw);
    float hi = bf_hi(uw);
    if (has_extra) {
        lo = lo + bf_lo(ew);
        hi = hi + bf_hi(ew);
    }
    return make_float2(lo, hi);
}

__device__ __forceinline__ uint32_t nc_wide_write2(uint32_t sw, float2 u, float r, float w) {
    return bf_pack2(nc_wide_write1(bf_lo(sw), u.x, r, w), nc_wide_write1(bf_hi(sw), u.y, r, w));
}

__device__ __forceinline__ void nc_unpack8(const uint4& u, float (&x)[8]) {
    x[0] = bf_lo(u.x), x[1] = bf_hi(u.x), x[2] = bf_lo(u.y), x[3] = bf_hi(u.y);
    x[4] = bf_lo(u.z), x[5] = bf_hi(u.z), x[6] = bf_lo(u.w), x[7] = bf_hi(u.w);
}

// Element-wise BF16 add of 8 packed BF16s (== k_nc_add_bf16<true> with c == nullptr, 0-bit identical).
__device__ __forceinline__ uint32_t nc_bf16_add2(uint32_t a, uint32_t b) {
    return bf_pack2(bf_lo(a) + bf_lo(b), bf_hi(a) + bf_hi(b));
}

__device__ __forceinline__ uint4 nc_bf16_add8(uint4 a, uint4 b) {
    return make_uint4(nc_bf16_add2(a.x, b.x), nc_bf16_add2(a.y, b.y), nc_bf16_add2(a.z, b.z), nc_bf16_add2(a.w, b.w));
}

// Exact k_nc_rmsnorm<true> (D > 256) / k_nc_rmsnorm<false> (D <= 256) from an LDS-staged BF16 row.
__device__ __forceinline__ void nc_p2p_rmsnorm_from_lds(const uint16_t* s_x, const uint16_t* w, uint16_t* y,
                                                        uint32_t D, float eps, float* red) {
    const uint32_t tid = threadIdx.x;
    if (D > 256u) {
        float ss = 0.0f;
        for (uint32_t d = tid; d < D; d += 256u) {
            const float v = kernels::bf2f(s_x[d]);
            ss            = fmaf(v, v, ss);
        }
        ss            = nc_block256_sum(ss, red);
        const float r = 1.0f / sqrtf(ss / float(D) + eps);
        for (uint32_t d = tid; d < D; d += 256u) {
            const float v = kernels::bf2f(s_x[d]);
            y[d]          = kernels::f2bf_rne((v * r) * kernels::bf2f(w[d]));
        }
    } else if ((tid >> 5) == 0u) {
        const uint32_t lane = tid & 31u;
        float          ss   = 0.0f;
        for (uint32_t d = lane; d < D; d += 32u) {
            const float v = kernels::bf2f(s_x[d]);
            ss            = fmaf(v, v, ss);
        }
        ss            = wave32_sum(ss);
        const float r = 1.0f / sqrtf(ss / float(D) + eps);
        for (uint32_t d = lane; d < D; d += 32u) {
            const float v = kernels::bf2f(s_x[d]);
            y[d]          = kernels::f2bf_rne((v * r) * kernels::bf2f(w[d]));
        }
    }
}

// =====================================================================================================================
// (a) Fused 1wg P2P AllReduce + wide residual write + 0..2 read_rmsnorm. Grid: T blocks x 256 threads; block t is 1wg
//     channel index t (data region t, flag t, seq1wg[t]: the core fixed map, its own one-block parity protocol):
//   1. push      : y_local[t, :] (BF16, D * 2 <= 8 KiB) -> peer 1wg region t of parity p (uint4 posted writes, i = tid +
//                  256 j); the streams / extra rows (local-only, never written by the peer) are prefetched into registers.
//   2. release   : per-wave SYSTEM release + LDS-only barrier (also publishes the logits staged in LDS).
//   3. signal    : thread 0: peer flag[p][t] = epoch (RELEASE, SYSTEM), seq1wg[t] = epoch; 4. thread 0 alone polls the
//                  local flag, publishes ok / timeout in LDS; LDS barrier; timeout -> uniform return (no store, before any
//                  block256_sum barrier); else every wave acquires for itself.
//   5. reduce    : y = bf16(x_rank0 + x_rank1) per element (fixed rank order); stored in place into `update`.
//   6. wide      : k_nc_wide_fused<true, kNR> step for step with u = y (registers) and the prefetched stream words.
// =====================================================================================================================
struct NcWideP2PParams {
    uint8_t*        peer_recv;    // peer.recv + 2 * slot_bytes (1wg channel base)
    const uint8_t*  local_recv;   // own recv + 2 * slot_bytes
    uint64_t*       peer_flags;   // peer flags bank 1
    uint64_t*       local_flags;  // own flags bank 1 (written by the peer)
    uint64_t*       seq;          // own seq1wg line
    uint32_t*       err;          // own error word
    uint64_t        spin_limit;
    uint32_t        spin_sleep;
    uint32_t        rank;
    uint16_t*       streams;      // [T, S, D]
    uint16_t*       upd;          // [T, D] local partial in, reduced y out
    const uint16_t* extra;        // nullable [T, D]
    const float*    wl;           // write_logit [S]
    const float*    rl;           // retention_logit [S]
    float           max_forget;
    const float*    rd0;
    const uint16_t* nw0;
    uint16_t*       out0;
    const float*    rd1;          // nullptr when chained
    const uint16_t* nw1;
    uint16_t*       out1;
    uint32_t        T;
    uint32_t        D;
    float           eps;
    uint32_t        chain1;
};

template <uint32_t kNR, uint32_t kS>
__global__ __launch_bounds__(kWideThreads) void k_nc_p2p_wide_fused(NcWideP2PParams p) {
    static_assert(kS >= 1u && kS <= 8u, "wide fused: 1..8 streams");
    __shared__ float    s_r[kS];
    __shared__ float    s_w[kS];
    __shared__ float    s_a[2][kS];
    __shared__ float    red[8];
    __shared__ uint32_t s_ok;
    const uint32_t t = blockIdx.x;
    if (t >= p.T) return;  // block-uniform, before any barrier (grid == T anyway)
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint64_t epoch  = p.seq[t] + 1u;  // every wave reads seq1wg[t] before the release barrier
    const uint64_t parity = epoch & 1u;
    const uint32_t n8     = p.D >> 3;
    const uint64_t ub     = uint64_t(t) * p.D;

    // ---- 0. logits -> LDS (published by the release barrier) ----
    if (tid < kS) {
        s_r[tid] = 1.0f - p.max_forget * nc_sigmoid_f32(-p.rl[tid]);
        s_w[tid] = 2.0f * nc_sigmoid_f32(p.wl[tid]);
        if constexpr (kNR >= 1u) s_a[0][tid] = nc_sigmoid_f32(p.rd0[tid]);
        if constexpr (kNR >= 2u) s_a[1][tid] = p.chain1 != 0u ? 0.0f : nc_sigmoid_f32(p.rd1[tid]);
    }

    // ---- 1. push y_local[t, :] -> peer 1wg region t of parity p; prefetch the local-only rows ----
    const uint4* const lup = reinterpret_cast<const uint4*>(p.upd + ub);
    uint4* const       dst =
        reinterpret_cast<uint4*>(p.peer_recv + parity * kP2P1wgSlotBytes + uint64_t(t) * kP2P1wgTokenBytes);
    const bool has_extra = p.extra != nullptr;  // block-uniform
    uint16_t* const row  = p.streams + uint64_t(t) * kS * p.D;
    uint4 lx[kWideChunks];
    uint4 ev[kWideChunks];
    uint4 sv[kWideChunks][kS];
#pragma unroll
    for (uint32_t j = 0u; j < kWideChunks; ++j) {
        const uint32_t i = tid + kWideThreads * j;
        lx[j]            = make_uint4(0u, 0u, 0u, 0u);
        ev[j]            = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (uint32_t s = 0u; s < kS; ++s) sv[j][s] = make_uint4(0u, 0u, 0u, 0u);
        if (i < n8) {
            lx[j]  = lup[i];
            dst[i] = lx[j];
            if (has_extra) ev[j] = reinterpret_cast<const uint4*>(p.extra + ub)[i];
#pragma unroll
            for (uint32_t s = 0u; s < kS; ++s) sv[j][s] = reinterpret_cast<const uint4*>(row + uint64_t(s) * p.D)[i];
        }
    }

    // ---- 2. release (system scope) + LDS-only barrier ----
    nc_pin_epoch(epoch);
    nc_release_system_then_lds_barrier();

    // ---- 3. signal + advance seq1wg[t]; 4. thread 0 is the only poller ----
    uint64_t* const lflag = p.local_flags + (parity * kP2P1wgMaxIndices + t) * kP2PFlagStrideU64;
    if (tid == 0u) {
        uint64_t* const pflag = p.peer_flags + (parity * kP2P1wgMaxIndices + t) * kP2PFlagStrideU64;
        __hip_atomic_store(pflag, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        p.seq[t] = epoch;
        s_ok     = nc_spin_flag(lflag, epoch, p.spin_limit, p.spin_sleep, p.err) ? 1u : 0u;
    }
    nc_lds_barrier();
    if (s_ok == 0u) return;  // block-uniform: timed out (error word set), streams / update / outputs untouched
    nc_acquire_observed_flag(lflag, epoch, wave);

    // ---- 5. y = bf16(x_rank0 + x_rank1), stored in place into update ----
    const bool         r0    = p.rank == 0u;
    const uint4* const recvl =
        reinterpret_cast<const uint4*>(p.local_recv + parity * kP2P1wgSlotBytes + uint64_t(t) * kP2P1wgTokenBytes);
    uint4 yv[kWideChunks];
#pragma unroll
    for (uint32_t j = 0u; j < kWideChunks; ++j) {
        const uint32_t i = tid + kWideThreads * j;
        yv[j]            = make_uint4(0u, 0u, 0u, 0u);
        if (i < n8) {
            yv[j]                                        = nc_ar_add8(r0, lx[j], recvl[i]);
            reinterpret_cast<uint4*>(p.upd + ub)[i] = yv[j];
        }
    }

    // ---- 6. wide write + reads (k_nc_wide_fused<true, kNR> with upd = y) ----
    constexpr uint32_t kR = kNR > 0u ? kNR : 1u;
    float              mix[kR][kWideChunks][8];
#pragma unroll
    for (uint32_t r = 0u; r < kR; ++r) {
#pragma unroll
        for (uint32_t j = 0u; j < kWideChunks; ++j) {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) mix[r][j][e] = 0.0f;
        }
    }
#pragma unroll
    for (uint32_t j = 0u; j < kWideChunks; ++j) {
        const uint32_t i = tid + kWideThreads * j;
        if (i >= n8) continue;
        const uint4  uv = yv[j];
        const uint4  xv = ev[j];
        const float2 u0 = nc_wide_upd2(uv.x, xv.x, has_extra);
        const float2 u1 = nc_wide_upd2(uv.y, xv.y, has_extra);
        const float2 u2 = nc_wide_upd2(uv.z, xv.z, has_extra);
        const float2 u3 = nc_wide_upd2(uv.w, xv.w, has_extra);
#pragma unroll
        for (uint32_t s = 0u; s < kS; ++s) {
            const float r = s_r[s];
            const float w = s_w[s];
            const uint4 nv = make_uint4(nc_wide_write2(sv[j][s].x, u0, r, w), nc_wide_write2(sv[j][s].y, u1, r, w),
                                        nc_wide_write2(sv[j][s].z, u2, r, w), nc_wide_write2(sv[j][s].w, u3, r, w));
            reinterpret_cast<uint4*>(row + uint64_t(s) * p.D)[i] = nv;
            if constexpr (kNR > 0u) {
                float x[8];
                nc_unpack8(nv, x);
#pragma unroll
                for (uint32_t r2 = 0u; r2 < kNR; ++r2) {
                    const float a = s_a[r2][s];
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) mix[r2][j][e] = fmaf(a, x[e], mix[r2][j][e]);
                }
            }
        }
    }
    if constexpr (kNR > 0u) {
#pragma unroll
        for (uint32_t r = 0u; r < kNR; ++r) {
            float ss = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < kWideChunks; ++j) {
                if (tid + kWideThreads * j < n8) {
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) ss = fmaf(mix[r][j][e], mix[r][j][e], ss);
                }
            }
            ss                    = nc_block256_sum(ss, red);
            const float     rn    = 1.0f / sqrtf(ss / float(p.D) + p.eps);
            const uint16_t* nw    = r == 0u ? p.nw0 : p.nw1;
            uint16_t*       o     = (r == 0u ? p.out0 : p.out1) + ub;
#pragma unroll
            for (uint32_t j = 0u; j < kWideChunks; ++j) {
                const uint32_t i = tid + kWideThreads * j;
                if (i >= n8) continue;
                float w[8];
                nc_unpack8(reinterpret_cast<const uint4*>(nw)[i], w);
                float y[8];
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) y[e] = (mix[r][j][e] * rn) * w[e];
                const uint4 ov =
                    make_uint4(bf_pack2(y[0], y[1]), bf_pack2(y[2], y[3]), bf_pack2(y[4], y[5]), bf_pack2(y[6], y[7]));
                reinterpret_cast<uint4*>(o)[i] = ov;
                if constexpr (kNR >= 2u) {
                    if (r == 0u && p.chain1 != 0u) nc_unpack8(ov, mix[1][j]);  // chained read: input = read 0 as stored
                }
            }
        }
    }
}

// =====================================================================================================================
// (a2) [W9] Fused 1wg P2P AllReduce of [mix_out (D) | moe_y (lat)] + wide residual write + 0..2 read_rmsnorm +
//      exact moe_y RMSNorm -> moe_yn. Eliminates 3 serialized launches on all 28 Shortcut-MoE trunk blocks.
//      1wg region layout for token t: [0, n8_D) = mix_out[t], [n8_D, n8_D + n8_lat) = moe_y[t] (total <= 8 KiB).
// =====================================================================================================================
struct NcMixMoeWideP2PParams {
    uint8_t*        peer_recv;
    const uint8_t*  local_recv;
    uint64_t*       peer_flags;
    uint64_t*       local_flags;
    uint64_t*       seq;
    uint32_t*       err;
    uint64_t        spin_limit;
    uint32_t        spin_sleep;
    uint32_t        rank;
    uint16_t*       streams;      // [T, S, D]
    uint16_t*       upd;          // [T, D] mix_out partial in, reduced out
    const float*    wl;           // write_logit [S]
    const float*    rl;           // retention_logit [S]
    float           max_forget;
    const float*    rd0;
    const uint16_t* nw0;
    uint16_t*       out0;
    const float*    rd1;
    const uint16_t* nw1;
    uint16_t*       out1;
    uint16_t*       moe_y;        // [T, lat] partial in, reduced out
    const uint16_t* moe_nw;       // [lat]
    uint16_t*       moe_yn;       // [T, lat]
    uint32_t        T;
    uint32_t        D;
    uint32_t        lat;
    float           eps;
    uint32_t        chain1;
};

template <uint32_t kNR, uint32_t kS>
__global__ __launch_bounds__(kWideThreads) void k_nc_p2p_mixmoe_wide_norm_fused(NcMixMoeWideP2PParams p) {
    static_assert(kS >= 1u && kS <= 8u, "mixmoe wide fused: 1..8 streams");
    __shared__ float    s_r[kS];
    __shared__ float    s_w[kS];
    __shared__ float    s_a[2][kS];
    __shared__ float    red[8];
    __shared__ uint32_t s_ok;
    alignas(16) __shared__ uint4 s_moe_y[kWideThreads];  // 4 KiB (holds up to 2048 BF16)

    const uint32_t t = blockIdx.x;
    if (t >= p.T) return;
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint64_t epoch  = p.seq[t] + 1u;
    const uint64_t parity = epoch & 1u;
    const uint32_t n8     = p.D >> 3;
    const uint32_t n8_lat = p.lat >> 3;
    const uint64_t ub     = uint64_t(t) * p.D;
    const uint64_t ub_lat = uint64_t(t) * p.lat;

    // ---- 0. logits -> LDS ----
    if (tid < kS) {
        s_r[tid] = 1.0f - p.max_forget * nc_sigmoid_f32(-p.rl[tid]);
        s_w[tid] = 2.0f * nc_sigmoid_f32(p.wl[tid]);
        if constexpr (kNR >= 1u) s_a[0][tid] = nc_sigmoid_f32(p.rd0[tid]);
        if constexpr (kNR >= 2u) s_a[1][tid] = p.chain1 != 0u ? 0.0f : nc_sigmoid_f32(p.rd1[tid]);
    }

    // ---- 1. push [mix_out | moe_y] -> peer 1wg region t of parity p; prefetch streams during PCIe flight ----
    const uint4* const lup = reinterpret_cast<const uint4*>(p.upd + ub);
    uint4* const       dst =
        reinterpret_cast<uint4*>(p.peer_recv + parity * kP2P1wgSlotBytes + uint64_t(t) * kP2P1wgTokenBytes);
    uint16_t* const row = p.streams + uint64_t(t) * kS * p.D;
    uint4           lx[kWideChunks];
    uint4           sv[kWideChunks][kS];
#pragma unroll
    for (uint32_t j = 0u; j < kWideChunks; ++j) {
        const uint32_t i = tid + kWideThreads * j;
        lx[j]            = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (uint32_t s = 0u; s < kS; ++s) sv[j][s] = make_uint4(0u, 0u, 0u, 0u);
        if (i < n8) {
            lx[j]  = lup[i];
            dst[i] = lx[j];
#pragma unroll
            for (uint32_t s = 0u; s < kS; ++s) sv[j][s] = reinterpret_cast<const uint4*>(row + uint64_t(s) * p.D)[i];
        }
    }
    uint4 lmy = make_uint4(0u, 0u, 0u, 0u);
    if (tid < n8_lat) {
        lmy          = reinterpret_cast<const uint4*>(p.moe_y + ub_lat)[tid];
        dst[n8 + tid] = lmy;
    }

    // ---- 2. release + LDS-only barrier ----
    nc_pin_epoch(epoch);
    nc_release_system_then_lds_barrier();

    // ---- 3. signal + advance seq1wg[t]; 4. thread 0 polls local flag ----
    uint64_t* const lflag = p.local_flags + (parity * kP2P1wgMaxIndices + t) * kP2PFlagStrideU64;
    if (tid == 0u) {
        uint64_t* const pflag = p.peer_flags + (parity * kP2P1wgMaxIndices + t) * kP2PFlagStrideU64;
        __hip_atomic_store(pflag, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        p.seq[t] = epoch;
        s_ok     = nc_spin_flag(lflag, epoch, p.spin_limit, p.spin_sleep, p.err) ? 1u : 0u;
    }
    nc_lds_barrier();
    if (s_ok == 0u) return;
    nc_acquire_observed_flag(lflag, epoch, wave);

    const bool         r0    = p.rank == 0u;
    const uint4* const recvl =
        reinterpret_cast<const uint4*>(p.local_recv + parity * kP2P1wgSlotBytes + uint64_t(t) * kP2P1wgTokenBytes);

    // ---- 5a. reduce moe_y -> in-place + LDS -> exact k_nc_rmsnorm(moe_y) -> moe_yn ----
    if (tid < n8_lat) {
        const uint4 myv                                        = nc_ar_add8(r0, lmy, recvl[n8 + tid]);
        reinterpret_cast<uint4*>(p.moe_y + ub_lat)[tid]        = myv;
        s_moe_y[tid]                                           = myv;
    }
    nc_lds_barrier();
    nc_p2p_rmsnorm_from_lds(reinterpret_cast<const uint16_t*>(s_moe_y), p.moe_nw, p.moe_yn + ub_lat, p.lat, p.eps, red);

    // ---- 5b. reduce mix_out + wide write + 0..2 read_rmsnorm (exact k_nc_p2p_wide_fused) ----
    uint4 yv[kWideChunks];
#pragma unroll
    for (uint32_t j = 0u; j < kWideChunks; ++j) {
        const uint32_t i = tid + kWideThreads * j;
        yv[j]            = make_uint4(0u, 0u, 0u, 0u);
        if (i < n8) {
            yv[j]                                   = nc_ar_add8(r0, lx[j], recvl[i]);
            reinterpret_cast<uint4*>(p.upd + ub)[i] = yv[j];
        }
    }

    constexpr uint32_t kR = kNR > 0u ? kNR : 1u;
    float              mix[kR][kWideChunks][8];
#pragma unroll
    for (uint32_t r = 0u; r < kR; ++r) {
#pragma unroll
        for (uint32_t j = 0u; j < kWideChunks; ++j) {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) mix[r][j][e] = 0.0f;
        }
    }
#pragma unroll
    for (uint32_t j = 0u; j < kWideChunks; ++j) {
        const uint32_t i = tid + kWideThreads * j;
        if (i >= n8) continue;
        const uint4  uv = yv[j];
        const float2 u0 = make_float2(bf_lo(uv.x), bf_hi(uv.x));
        const float2 u1 = make_float2(bf_lo(uv.y), bf_hi(uv.y));
        const float2 u2 = make_float2(bf_lo(uv.z), bf_hi(uv.z));
        const float2 u3 = make_float2(bf_lo(uv.w), bf_hi(uv.w));
#pragma unroll
        for (uint32_t s = 0u; s < kS; ++s) {
            const float r = s_r[s];
            const float w = s_w[s];
            const uint4 nv = make_uint4(nc_wide_write2(sv[j][s].x, u0, r, w), nc_wide_write2(sv[j][s].y, u1, r, w),
                                        nc_wide_write2(sv[j][s].z, u2, r, w), nc_wide_write2(sv[j][s].w, u3, r, w));
            reinterpret_cast<uint4*>(row + uint64_t(s) * p.D)[i] = nv;
            if constexpr (kNR > 0u) {
                float x[8];
                nc_unpack8(nv, x);
#pragma unroll
                for (uint32_t r2 = 0u; r2 < kNR; ++r2) {
                    const float a = s_a[r2][s];
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) mix[r2][j][e] = fmaf(a, x[e], mix[r2][j][e]);
                }
            }
        }
    }
    if constexpr (kNR > 0u) {
#pragma unroll
        for (uint32_t r = 0u; r < kNR; ++r) {
            float ss = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < kWideChunks; ++j) {
                if (tid + kWideThreads * j < n8) {
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) ss = fmaf(mix[r][j][e], mix[r][j][e], ss);
                }
            }
            ss                    = nc_block256_sum(ss, red);
            const float     rn    = 1.0f / sqrtf(ss / float(p.D) + p.eps);
            const uint16_t* nw    = r == 0u ? p.nw0 : p.nw1;
            uint16_t*       o     = (r == 0u ? p.out0 : p.out1) + ub;
#pragma unroll
            for (uint32_t j = 0u; j < kWideChunks; ++j) {
                const uint32_t i = tid + kWideThreads * j;
                if (i >= n8) continue;
                float w[8];
                nc_unpack8(reinterpret_cast<const uint4*>(nw)[i], w);
                float y[8];
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) y[e] = (mix[r][j][e] * rn) * w[e];
                const uint4 ov =
                    make_uint4(bf_pack2(y[0], y[1]), bf_pack2(y[2], y[3]), bf_pack2(y[4], y[5]), bf_pack2(y[6], y[7]));
                reinterpret_cast<uint4*>(o)[i] = ov;
                if constexpr (kNR >= 2u) {
                    if (r == 0u && p.chain1 != 0u) nc_unpack8(ov, mix[1][j]);
                }
            }
        }
    }
}

// =====================================================================================================================
// (a3) [W9] Fused 1wg P2P AllReduce of [mix_out (D) | moe_y (lat)] + MTP single-stream add (x0 + mix_out -> h1) +
//      exact rmsnorm(h1 -> xf) + exact rmsnorm(moe_y -> moe_yn).
// =====================================================================================================================
struct NcMixMoeMtpP2PParams {
    uint8_t*        peer_recv;
    const uint8_t*  local_recv;
    uint64_t*       peer_flags;
    uint64_t*       local_flags;
    uint64_t*       seq;
    uint32_t*       err;
    uint64_t        spin_limit;
    uint32_t        spin_sleep;
    uint32_t        rank;
    const uint16_t* mtp_x0;       // [T, D]
    uint16_t*       mix_out;      // [T, D] partial in, reduced out
    uint16_t*       mtp_h1;       // [T, D]
    const uint16_t* ffn_nw;       // [D]
    uint16_t*       xf;           // [T, D]
    uint16_t*       moe_y;        // [T, lat] partial in, reduced out
    const uint16_t* moe_nw;       // [lat]
    uint16_t*       moe_yn;       // [T, lat]
    uint32_t        T;
    uint32_t        D;
    uint32_t        lat;
    float           eps;
};

__global__ __launch_bounds__(kWideThreads) void k_nc_p2p_mixmoe_mtp_norm_fused(NcMixMoeMtpP2PParams p) {
    alignas(16) __shared__ uint4 s_buf[kWideThreads * kWideChunks];  // 8 KiB: [0..n8-1] = h1, [n8..n8+n8_lat-1] = moe_y
    __shared__ float             red[8];
    __shared__ uint32_t          s_ok;

    const uint32_t t = blockIdx.x;
    if (t >= p.T) return;
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint64_t epoch  = p.seq[t] + 1u;
    const uint64_t parity = epoch & 1u;
    const uint32_t n8     = p.D >> 3;
    const uint32_t n8_lat = p.lat >> 3;
    const uint64_t ub     = uint64_t(t) * p.D;
    const uint64_t ub_lat = uint64_t(t) * p.lat;

    // ---- 1. push [mix_out | moe_y] -> peer 1wg region t of parity p; prefetch mtp_x0 ----
    const uint4* const lmix = reinterpret_cast<const uint4*>(p.mix_out + ub);
    const uint4* const lx0  = reinterpret_cast<const uint4*>(p.mtp_x0 + ub);
    uint4* const       dst =
        reinterpret_cast<uint4*>(p.peer_recv + parity * kP2P1wgSlotBytes + uint64_t(t) * kP2P1wgTokenBytes);
    uint4 lx[kWideChunks];
    uint4 x0v[kWideChunks];
#pragma unroll
    for (uint32_t j = 0u; j < kWideChunks; ++j) {
        const uint32_t i = tid + kWideThreads * j;
        lx[j]            = make_uint4(0u, 0u, 0u, 0u);
        x0v[j]           = make_uint4(0u, 0u, 0u, 0u);
        if (i < n8) {
            lx[j]  = lmix[i];
            dst[i] = lx[j];
            x0v[j] = lx0[i];
        }
    }
    uint4 lmy = make_uint4(0u, 0u, 0u, 0u);
    if (tid < n8_lat) {
        lmy           = reinterpret_cast<const uint4*>(p.moe_y + ub_lat)[tid];
        dst[n8 + tid] = lmy;
    }

    // ---- 2-4. release, signal, poll, acquire ----
    nc_pin_epoch(epoch);
    nc_release_system_then_lds_barrier();
    uint64_t* const lflag = p.local_flags + (parity * kP2P1wgMaxIndices + t) * kP2PFlagStrideU64;
    if (tid == 0u) {
        uint64_t* const pflag = p.peer_flags + (parity * kP2P1wgMaxIndices + t) * kP2PFlagStrideU64;
        __hip_atomic_store(pflag, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        p.seq[t] = epoch;
        s_ok     = nc_spin_flag(lflag, epoch, p.spin_limit, p.spin_sleep, p.err) ? 1u : 0u;
    }
    nc_lds_barrier();
    if (s_ok == 0u) return;
    nc_acquire_observed_flag(lflag, epoch, wave);

    const bool         r0    = p.rank == 0u;
    const uint4* const recvl =
        reinterpret_cast<const uint4*>(p.local_recv + parity * kP2P1wgSlotBytes + uint64_t(t) * kP2P1wgTokenBytes);

    // ---- 5. reduce moe_y & mix_out, compute h1 = x0 + mix_out, stage both in s_buf ----
    if (tid < n8_lat) {
        const uint4 myv                                 = nc_ar_add8(r0, lmy, recvl[n8 + tid]);
        reinterpret_cast<uint4*>(p.moe_y + ub_lat)[tid] = myv;
        s_buf[n8 + tid]                                 = myv;
    }
#pragma unroll
    for (uint32_t j = 0u; j < kWideChunks; ++j) {
        const uint32_t i = tid + kWideThreads * j;
        if (i < n8) {
            const uint4 yv                              = nc_ar_add8(r0, lx[j], recvl[i]);
            reinterpret_cast<uint4*>(p.mix_out + ub)[i] = yv;
            const uint4 h1                              = nc_bf16_add8(x0v[j], yv);
            reinterpret_cast<uint4*>(p.mtp_h1 + ub)[i]  = h1;
            s_buf[i]                                    = h1;
        }
    }
    nc_lds_barrier();

    // ---- 6. exact RMSNorms from LDS (moe_yn and xf) ----
    nc_p2p_rmsnorm_from_lds(reinterpret_cast<const uint16_t*>(s_buf + n8), p.moe_nw, p.moe_yn + ub_lat, p.lat, p.eps,
                            red);
    nc_p2p_rmsnorm_from_lds(reinterpret_cast<const uint16_t*>(s_buf), p.ffn_nw, p.xf + ub, p.D, p.eps, red);
}

// =====================================================================================================================
// (b) Bulk-channel flag kernels (one thread; core k_p2p_bulk_ctl / k_p2p_wht6_ctl word for word) + local reduce.
//   n = bulk counter + 1 = this channel's call number. Flag words (64 B each): bulk bank [0] = data, [1] = ack.
//   kGate   : wait peer ack >= n - 1 (it finished reading our previous payload) AND every peer pipe ack (own pipe bank
//             words kP2PChunks .. 2 kP2PChunks - 1) >= our pipe counter (cross-mode guard vs mode-4 calls).
//   kPost   : (copy stream, after the copy) peer data = n. No wait.
//   kWait   : (launch stream) wait local data >= n, then ONE SYSTEM acquire.
//   kPostWait: in-stream form (no pipe): post, then wait (core k_p2p_bulk_ctl<1>).
//   kAck    : (after the reduce) peer ack = n; counter = n.
// =====================================================================================================================
struct NcBulkCtlParams {
    uint64_t*       peer_flags;      // peer bulk bank
    uint64_t*       local_flags;     // own bulk bank (written by the peer)
    uint64_t*       seq;             // own bulk counter (ctrl line word 0)
    uint32_t*       err;
    uint64_t        spin_limit;
    uint32_t        spin_sleep;
    uint64_t*       pipe_ack_flags;  // own pipe bank ACK words (written by the peer)
    const uint64_t* pipe_seq;        // own pipe call counter
};

constexpr uint32_t kCtlGate     = 0u;
constexpr uint32_t kCtlPostWait = 1u;
constexpr uint32_t kCtlAck      = 2u;

template <uint32_t kPhase>
__global__ __launch_bounds__(32) void k_nc_bulk_ctl(NcBulkCtlParams p) {
    if (threadIdx.x != 0u) return;
    if constexpr (kPhase == kCtlGate) {
        const uint64_t n = p.seq[0] + 1u;
        (void)nc_spin_flag(p.local_flags + kP2PFlagStrideU64, n - 1u, p.spin_limit, p.spin_sleep, p.err);
        const uint64_t pn = __hip_atomic_load(const_cast<uint64_t*>(p.pipe_seq), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#pragma unroll
        for (uint32_t c = 0u; c < kP2PChunks; ++c) {
            (void)nc_spin_flag(p.pipe_ack_flags + uint64_t(c) * kP2PFlagStrideU64, pn, p.spin_limit, p.spin_sleep, p.err);
        }
    } else if constexpr (kPhase == kCtlPostWait) {
        const uint64_t n = p.seq[0] + 1u;
        __hip_atomic_store(p.peer_flags, n, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        (void)nc_wait_flag(p.local_flags, n, p.spin_limit, p.spin_sleep, p.err);
    } else {
        static_assert(kPhase == kCtlAck, "bulk ctl phase");
        const uint64_t n = p.seq[0] + 1u;
        __hip_atomic_store(p.peer_flags + kP2PFlagStrideU64, n, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(p.seq, n, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
}

// out[v] = bf16(x_rank0 + x_rank1) over uint4 vectors; local = `in`, peer = the bulk recv region. Skips when an earlier
// flag kernel timed out (error word); every wave issues its own SYSTEM acquire before the first fine-grained read.
__global__ __launch_bounds__(kBulkThreads) void k_nc_bulk_bf16_reduce(const uint4* in, const uint4* recv, uint4* out,
                                                                      uint64_t n_vec, uint32_t* err, uint32_t rank) {
    if (__hip_atomic_load(err, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) return;  // uniform, no barrier below
    nc_acquire_system();
    const bool     r0     = rank == 0u;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t v = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; v < n_vec; v += stride) {
        const uint4 l = in[v];
        const uint4 q = recv[v];
        out[v]        = nc_ar_add8(r0, l, q);
    }
}

// =====================================================================================================================
// (c) Main-channel 2-rank argmax exchange. Grid = num_blocks (fixed per state, every block handshakes -> seq[b] and the
//     data parity advance in lockstep with launch_p2p_allreduce); block 0 owns rows [0, num_rows) (num_rows <= 64).
//     Per block b: epoch = seq[b] + 1, parity p; block 0 threads r < rows push uint2 {id, val bits} to peer.recv[p][r];
//     release + LDS barrier; thread 0 signals peer flag[p][b], seq[b] = epoch; every wave waits (relaxed polls + own
//     SYSTEM acquire); block 0 combines (rank-0 pair, rank-1 pair) in FIXED rank order: NaN -> -inf, larger value wins,
//     ties -> lower global id (gid1 = id1 + vocab_local) -> identical out on both ranks.
// =====================================================================================================================
struct NcArgmaxParams {
    const int32_t* ids;
    const float*   vals;
    int32_t*       out;
    uint8_t*       peer_recv;    // peer.recv (main channel base)
    const uint8_t* local_recv;
    uint64_t*      peer_flags;   // bank 0
    uint64_t*      local_flags;
    uint64_t*      seq;          // seq[kP2PMaxBlocks]
    uint32_t*      err;
    uint64_t       slot_bytes;
    uint64_t       spin_limit;
    uint32_t       spin_sleep;
    uint32_t       rank;
    uint32_t       rows;
    uint32_t       vocab_local;
};

__global__ __launch_bounds__(kArgmaxMaxThr) void k_nc_p2p_argmax(NcArgmaxParams p) {
    const uint32_t b      = blockIdx.x;
    const uint32_t tid    = threadIdx.x;
    const uint64_t epoch  = p.seq[b] + 1u;  // uniform; read by every wave before the barrier
    const uint64_t parity = epoch & 1u;
    const bool     mine   = b == 0u && tid < p.rows;

    // ---- 1. push (block 0) ----
    uint2 lv = make_uint2(0u, 0u);
    if (mine) {
        lv = make_uint2(static_cast<uint32_t>(p.ids[tid]), __float_as_uint(p.vals[tid]));
        reinterpret_cast<uint2*>(p.peer_recv + parity * p.slot_bytes)[tid] = lv;
    }
    // ---- 2. release + LDS-only barrier ----
    nc_pin_epoch(epoch);
    nc_release_system_then_lds_barrier();
    // ---- 3. signal + advance seq[b] ----
    if (tid == 0u) {
        uint64_t* const flag = p.peer_flags + (parity * kP2PMaxBlocks + b) * kP2PFlagStrideU64;
        __hip_atomic_store(flag, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        p.seq[b] = epoch;
    }
    // ---- 4. wait (every wave acquires for itself); no barrier below ----
    uint64_t* const lflag = p.local_flags + (parity * kP2PMaxBlocks + b) * kP2PFlagStrideU64;
    if (!nc_wait_flag(lflag, epoch, p.spin_limit, p.spin_sleep, p.err)) return;
    if (!mine) return;

    // ---- 5. fixed-rank-order combine ----
    const uint2 pv = reinterpret_cast<const uint2*>(p.local_recv + parity * p.slot_bytes)[tid];
    const bool  r0 = p.rank == 0u;
    const uint2 a  = r0 ? lv : pv;  // rank 0's (id, val)
    const uint2 c  = r0 ? pv : lv;  // rank 1's
    float       v0 = __uint_as_float(a.y);
    float       v1 = __uint_as_float(c.y);
    v0             = (v0 != v0) ? -__builtin_inff() : v0;
    v1             = (v1 != v1) ? -__builtin_inff() : v1;
    const int64_t g0 = static_cast<int64_t>(static_cast<int32_t>(a.x));
    const int64_t g1 = static_cast<int64_t>(static_cast<int32_t>(c.x)) + static_cast<int64_t>(p.vocab_local);
    const bool    w1 = v1 > v0 || (v1 == v0 && g1 < g0);
    p.out[tid]       = static_cast<int32_t>(w1 ? g1 : g0);
}

// =====================================================================================================================
// (d) Main-channel 2-rank Early-Reject lm_head summary exchange (64 B = 4 x uint4).
//     Grid = ar.num_blocks (every block handshakes -> seq[b] and parity stay in lockstep with all main-channel ops).
//     Block 0 threads 0..3 push local_summary[0..3] (`{best_seed_gid, bits(best_seed_val), draft_gid, bits(draft_val)}`)
//     to peer.recv[parity][0..3], wait for peer, combine rank-0 and rank-1 summaries in fixed rank order across all
//     lanes of wave 0, and write `*out_active_rows = m_first_reject + 1` (`1 <= active_rows <= R`) identically on both
//     GPUs. Zero hipEvent nodes -> 100% paired-HipGraph capturable.
// =====================================================================================================================
struct NcEarlyRejectP2PParams {
    const uint4*   local_summary;
    uint32_t*      out_active_rows;
    uint8_t*       peer_recv;    // peer.recv (main channel base)
    const uint8_t* local_recv;
    uint64_t*      peer_flags;   // bank 0
    uint64_t*      local_flags;
    uint64_t*      seq;          // seq[kP2PMaxBlocks]
    uint32_t*      err;
    uint64_t       slot_bytes;
    uint64_t       spin_limit;
    uint32_t       spin_sleep;
    uint32_t       rank;
    uint32_t       rows;         // R in [1, 4]
};

__global__ __launch_bounds__(kArgmaxMaxThr) void k_nc_p2p_early_reject(NcEarlyRejectP2PParams p) {
    const uint32_t b      = blockIdx.x;
    const uint32_t tid    = threadIdx.x;
    const uint64_t epoch  = p.seq[b] + 1u;  // uniform; read by every wave before the barrier
    const uint64_t parity = epoch & 1u;
    const bool     push   = b == 0u && tid < 4u;

    // ---- 1. push 64 B summary (block 0, threads 0..3) ----
    uint4 lv = make_uint4(0xFFFFFFFFu, 0xFF800000u, 0xFFFFFFFFu, 0xFF800000u);
    if (push) {
        lv = p.local_summary[tid];
        reinterpret_cast<uint4*>(p.peer_recv + parity * p.slot_bytes)[tid] = lv;
    }
    // ---- 2. release + LDS-only barrier ----
    nc_pin_epoch(epoch);
    nc_release_system_then_lds_barrier();
    // ---- 3. signal + advance seq[b] ----
    if (tid == 0u) {
        uint64_t* const flag = p.peer_flags + (parity * kP2PMaxBlocks + b) * kP2PFlagStrideU64;
        __hip_atomic_store(flag, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        p.seq[b] = epoch;
    }
    // ---- 4. wait (every wave acquires for itself); safe fallback to R on timeout ----
    uint64_t* const lflag = p.local_flags + (parity * kP2PMaxBlocks + b) * kP2PFlagStrideU64;
    if (!nc_wait_flag(lflag, epoch, p.spin_limit, p.spin_sleep, p.err)) {
        if (b == 0u && tid == 0u) *p.out_active_rows = p.rows;
        return;
    }
    if (b != 0u || (tid >> 5) != 0u) return;  // wave 0 of block 0 combines uniformly

    const uint32_t K_drafts = p.rows > 1u ? (p.rows - 1u) : 0u;
    if (K_drafts == 0u) {
        if (tid == 0u) *p.out_active_rows = 1u;
        return;
    }

    bool rej = false;
    if (tid < K_drafts) {
        const uint4 pv = reinterpret_cast<const uint4*>(p.local_recv + parity * p.slot_bytes)[tid];
        const bool  r0 = p.rank == 0u;
        const uint4 s0 = r0 ? lv : pv;  // rank 0 summary
        const uint4 s1 = r0 ? pv : lv;  // rank 1 summary

        uint32_t gbi = s0.x;
        float    gbv = __uint_as_float(s0.y);
        gbv          = (gbv != gbv) ? -__builtin_inff() : gbv;
        const uint32_t bi1 = s1.x;
        float          bv1 = __uint_as_float(s1.y);
        bv1                = (bv1 != bv1) ? -__builtin_inff() : bv1;
        if (bi1 != 0xFFFFFFFFu && (gbi == 0xFFFFFFFFu || bv1 > gbv || (bv1 == gbv && bi1 < gbi))) {
            gbi = bi1;
            gbv = bv1;
        }

        uint32_t gdi = 0xFFFFFFFFu;
        float    gdv = -__builtin_inff();
        if (s0.z != 0xFFFFFFFFu) {
            gdi = s0.z;
            gdv = __uint_as_float(s0.w);
            gdv = (gdv != gdv) ? -__builtin_inff() : gdv;
        } else if (s1.z != 0xFFFFFFFFu) {
            gdi = s1.z;
            gdv = __uint_as_float(s1.w);
            gdv = (gdv != gdv) ? -__builtin_inff() : gdv;
        }

        const bool better = (gbi != 0xFFFFFFFFu && gbi != gdi) && (gbv > gdv || (gbv == gdv && gbi < gdi));
        rej               = (gdi == 0xFFFFFFFFu) || better;
    }
    const uint32_t rmask   = static_cast<uint32_t>(__ballot(rej ? 1 : 0));
    const uint32_t m_first = (rmask != 0u) ? static_cast<uint32_t>(__builtin_ctz(rmask)) : K_drafts;
    if (tid == 0u) *p.out_active_rows = m_first + 1u;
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

bool nc_a16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; }
bool nc_a4(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 3u) == 0u; }
bool nc_fits(const DeviceView& v, uint64_t bytes) { return v.dev_ptr != nullptr && v.size >= bytes; }
bool nc_finite(float x) { return x == x && x - x == 0.0f; }
// Do the accessed byte ranges [a, a + an) and [b, b + bn) intersect?
bool nc_overlap(const void* a, uint64_t an, const void* b, uint64_t bn) {
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a), b0 = reinterpret_cast<uintptr_t>(b);
    return an != 0u && bn != 0u && a0 < b0 + bn && b0 < a0 + an;
}
hipStream_t nc_native(HipStream& s) { return static_cast<hipStream_t>(s.native_handle()); }

// Switches the calling thread's current device for the duration of a launch (restores on exit), as core does.
class NcScopedDevice {
public:
    explicit NcScopedDevice(int32_t target) noexcept {
        if (target < 0) return;
        int cur = -1;
        if (hipGetDevice(&cur) == hipSuccess && cur != target && hipSetDevice(target) == hipSuccess) {
            prev_     = cur;
            switched_ = true;
        }
    }
    ~NcScopedDevice() noexcept {
        if (switched_) (void)hipSetDevice(prev_);
    }
    NcScopedDevice(const NcScopedDevice&)            = delete;
    NcScopedDevice& operator=(const NcScopedDevice&) = delete;

private:
    int  prev_     = -1;
    bool switched_ = false;
};

Status nc_check_state(const char* fn, HipStream& stream, const P2PAllReduceState& ar) {
    if (!ar.connected()) return nc_bad(fn, "P2P state is not created + connected");
    if (ar.rank != 0 && ar.rank != 1) return nc_bad(fn, "P2P state rank must be 0 or 1");
    if (stream.device_id() >= 0 && stream.device_id() != ar.device_id) return nc_bad(fn, "stream is on the wrong device");
    return Status::Ok();
}

// Core has_1wg_channel (identical on both ranks: equal slot_bytes, equal creation code).
bool nc_has_1wg_channel(const P2PAllReduceState& s) noexcept {
    const uint64_t need = 2u * s.slot_bytes + kP2P1wgRecvBytes;
    return s.connected() && s.recv.size() >= need && s.peer_recv.size >= need && s.flags.size() >= kP2PFlagsBytes &&
           s.peer_flags.size >= kP2PFlagsBytes && s.ctrl.size() >= kP2PCtrlBytes;
}

// Core has_bulk_channel (bulk_connected is set by connect only when BOTH ranks allocated the bulk buffers).
bool nc_has_bulk_channel(const P2PAllReduceState& s) noexcept {
    const uint64_t need = 3u * s.slot_bytes + kP2P1wgRecvBytes;
    return s.connected() && s.bulk_connected && s.bulk_capable() && s.peer_recv.size >= need &&
           s.flags.size() >= kP2PFlagsBytes && s.peer_flags.size >= kP2PFlagsBytes && s.ctrl.size() >= kP2PCtrlBytes;
}

// Under HipGraph capture (or a failing query: assume the worst) the bulk route is never taken (core rule).
bool nc_capturing(HipStream& stream) noexcept {
    if (stream.is_capturing()) return true;
    hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(nc_native(stream), &cs) != hipSuccess) {
        (void)hipGetLastError();
        return true;
    }
    return cs != hipStreamCaptureStatusNone;
}

uint32_t* nc_err_word(const P2PAllReduceState& s) {
    return reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(s.ctrl.dev_ptr()) + kP2PCtrlSeqBytes);
}

NcBulkCtlParams nc_bulk_ctl_params(const P2PAllReduceState& s) {
    auto* const     ctrl = static_cast<uint8_t*>(s.ctrl.dev_ptr());
    NcBulkCtlParams cp{};
    cp.peer_flags     = static_cast<uint64_t*>(s.peer_flags.dev_ptr) + kP2PBulkFlagsOffsetU64;
    cp.local_flags    = static_cast<uint64_t*>(s.flags.dev_ptr()) + kP2PBulkFlagsOffsetU64;
    cp.seq            = reinterpret_cast<uint64_t*>(ctrl + kP2PCtrlBulkOffset);
    cp.err            = nc_err_word(s);
    cp.spin_limit     = s.spin_limit;
    cp.spin_sleep     = k_p2p::p2p_spin_sleep();
    cp.pipe_ack_flags = static_cast<uint64_t*>(s.flags.dev_ptr()) + kP2PBulkPipeFlagsOffsetU64 +
                        uint64_t(kP2PChunks) * kP2PFlagStrideU64;
    cp.pipe_seq       = reinterpret_cast<const uint64_t*>(ctrl + kP2PCtrlBulkPipeOffset);
    return cp;
}

// Wide-residual argument validation shared by the fused and the 2-launch route (the launch_wide_residual_fused rules
// on the vectorized path; checked BEFORE anything is enqueued so a rank-local argument bug never desynchronizes).
Status nc_validate_wide(const char* fn, DeviceView streams, const NcWideWrite& w, const NcWideRead* reads,
                        uint32_t num_reads, uint32_t T, uint32_t S, uint32_t D, float eps) {
    if (num_reads > kNcWideMaxReads || (num_reads > 0u && reads == nullptr)) return nc_bad(fn, "0..2 reads");
    if (num_reads > 0u && reads[0].chain_prev) return nc_bad(fn, "only the second read can be chained");
    if (S == 0u || S > 8u) return nc_bad(fn, "num_streams must be in [1, 8]");
    if (D == 0u) return nc_bad(fn, "hidden_size == 0");
    if (num_reads > 0u && (!(eps > 0.0f) || !nc_finite(eps))) return nc_bad(fn, "eps must be finite and > 0");
    if (!nc_finite(w.max_forget) || w.max_forget < 0.0f || w.max_forget > 1.0f) {
        return nc_bad(fn, "max_forget must be in [0, 1]");
    }
    const uint64_t row = uint64_t(T) * D * 2u;
    if (!nc_fits(streams, row * S)) return nc_bad(fn, "streams too small");
    if (!nc_fits(w.update, row)) return nc_bad(fn, "update too small");
    const bool has_extra = w.extra.dev_ptr != nullptr;
    if (has_extra && !nc_fits(w.extra, row)) return nc_bad(fn, "extra too small");
    if (!nc_fits(w.write_logit, uint64_t(S) * 4u) || !nc_fits(w.retention_logit, uint64_t(S) * 4u)) {
        return nc_bad(fn, "write / retention logits too small");
    }
    if (nc_overlap(streams.dev_ptr, row * S, w.update.dev_ptr, row) ||
        (has_extra && nc_overlap(streams.dev_ptr, row * S, w.extra.dev_ptr, row))) {
        return nc_bad(fn, "update / extra overlap streams");
    }
    if (has_extra && nc_overlap(w.update.dev_ptr, row, w.extra.dev_ptr, row)) return nc_bad(fn, "extra overlaps update");
    const bool chain1 = num_reads == 2u && reads[1].chain_prev;
    for (uint32_t i = 0; i < num_reads; ++i) {
        if (!(i == 1u && chain1) && !nc_fits(reads[i].read_logit, uint64_t(S) * 4u)) return nc_bad(fn, "read_logit too small");
        if (!nc_fits(reads[i].norm_w, uint64_t(D) * 2u)) return nc_bad(fn, "norm_w too small");
        if (!nc_fits(reads[i].out, row)) return nc_bad(fn, "out too small");
        if (nc_overlap(streams.dev_ptr, row * S, reads[i].out.dev_ptr, row)) return nc_bad(fn, "out overlaps streams");
        if (nc_overlap(w.update.dev_ptr, row, reads[i].out.dev_ptr, row) ||
            (has_extra && nc_overlap(w.extra.dev_ptr, row, reads[i].out.dev_ptr, row))) {
            return nc_bad(fn, "out overlaps update / extra");
        }
    }
    if (chain1 && nc_overlap(reads[0].out.dev_ptr, row, reads[1].out.dev_ptr, row)) return nc_bad(fn, "chained outputs overlap");
    return Status::Ok();
}

template <uint32_t kNR>
void nc_launch_wide(hipStream_t st, uint32_t T, const NcWideP2PParams& prm) {
    hipLaunchKernelGGL((k_nc_p2p_wide_fused<kNR, kNcP2PWideStreams>), dim3(T), dim3(kWideThreads), 0, st, prm);
}

template <uint32_t kNR>
void nc_launch_mixmoe_wide(hipStream_t st, uint32_t T, const NcMixMoeWideP2PParams& prm) {
    hipLaunchKernelGGL((k_nc_p2p_mixmoe_wide_norm_fused<kNR, kNcP2PWideStreams>), dim3(T), dim3(kWideThreads), 0, st, prm);
}

} // namespace

// =====================================================================================================================
// (a) wide fused
// =====================================================================================================================
bool nc_p2p_wide_fused_supported(const k_p2p::P2PAllReduceState& ar, uint32_t num_tokens, uint32_t num_streams,
                                 uint32_t hidden_size, uint32_t num_reads) noexcept {
    return num_tokens >= 1u && num_tokens <= kNcP2PWideMaxTokens && num_streams == kNcP2PWideStreams &&
           hidden_size >= 8u && hidden_size % 8u == 0u && hidden_size <= kNcP2PWideMaxHidden &&
           num_reads <= kNcWideMaxReads && nc_has_1wg_channel(ar);
}

Status launch_nc_p2p_allreduce_wide_fused(HipStream& stream, k_p2p::P2PAllReduceState& ar, DeviceView streams_bf16,
                                          const NcWideWrite& write, const NcWideRead* reads, uint32_t num_reads,
                                          uint32_t num_tokens, uint32_t num_streams, uint32_t hidden_size, float eps) {
    constexpr const char* fn = "launch_nc_p2p_allreduce_wide_fused";
    if (num_tokens == 0u) return Status::Ok();  // symmetric no-op (no epoch advance)
    if (Status s = nc_check_state(fn, stream, ar); !s.ok()) return s;
    if (Status s = nc_validate_wide(fn, streams_bf16, write, reads, num_reads, num_tokens, num_streams, hidden_size, eps);
        !s.ok()) {
        return s;
    }
    // Bind the state's device for EVERY launch of this call (fused kernel, or the 2-launch fallback whose
    // launch_wide_residual_fused does not switch devices itself), restored on return (core ScopedDevice pattern).
    NcScopedDevice guard(ar.device_id);
    const uint64_t ne = uint64_t(num_tokens) * hidden_size;

    if (!nc_p2p_wide_fused_supported(ar, num_tokens, num_streams, hidden_size, num_reads)) {
        // 2-launch reference route (main channel): in-place BF16 AllReduce of update, then the wide residual pass.
        if (ne * 2u > ar.slot_bytes) return nc_bad(fn, "T * hidden * 2 exceeds the state's slot_bytes");
        if (!nc_a16(write.update.dev_ptr)) return nc_bad(fn, "update must be 16 B aligned");
        k_p2p::P2PAllReduceArgs a;
        a.input     = write.update;
        a.output    = write.update;
        a.num_elems = ne;
        a.in_dtype  = k_p2p::P2PDType::BF16;
        a.out_dtype = k_p2p::P2PDType::BF16;
        if (Status s = k_p2p::launch_p2p_allreduce(stream, ar, a); !s.ok()) return s;
        return launch_wide_residual_fused(stream, streams_bf16, &write, reads, num_reads, num_tokens, num_streams,
                                          hidden_size, eps);
    }

    // Fused route: every pointer 16 B aligned (rank-local precondition -> error, never a route change).
    bool al = nc_a16(streams_bf16.dev_ptr) && nc_a16(write.update.dev_ptr) &&
              (write.extra.dev_ptr == nullptr || nc_a16(write.extra.dev_ptr)) && nc_a4(write.write_logit.dev_ptr) &&
              nc_a4(write.retention_logit.dev_ptr);
    for (uint32_t i = 0; i < num_reads; ++i) {
        al = al && nc_a16(reads[i].norm_w.dev_ptr) && nc_a16(reads[i].out.dev_ptr) &&
             ((i == 1u && reads[1].chain_prev) || nc_a4(reads[i].read_logit.dev_ptr));
    }
    if (!al) return nc_bad(fn, "fused route needs 16 B aligned streams / update / extra / norm_w / out (4 B logits)");

    const bool      chain1 = num_reads == 2u && reads[1].chain_prev;
    const uint64_t  ch     = 2u * ar.slot_bytes;  // 1wg channel base inside recv
    auto* const     ctrl   = static_cast<uint8_t*>(ar.ctrl.dev_ptr());
    NcWideP2PParams prm{};
    prm.peer_recv   = static_cast<uint8_t*>(ar.peer_recv.dev_ptr) + ch;
    prm.local_recv  = static_cast<const uint8_t*>(ar.recv.dev_ptr()) + ch;
    prm.peer_flags  = static_cast<uint64_t*>(ar.peer_flags.dev_ptr) + kP2P1wgFlagsOffsetU64;
    prm.local_flags = static_cast<uint64_t*>(ar.flags.dev_ptr()) + kP2P1wgFlagsOffsetU64;
    prm.seq         = reinterpret_cast<uint64_t*>(ctrl + kP2PCtrlSeq1wgOffset);
    prm.err         = nc_err_word(ar);
    prm.spin_limit  = ar.spin_limit;
    prm.spin_sleep  = k_p2p::p2p_spin_sleep();
    prm.rank        = static_cast<uint32_t>(ar.rank);
    prm.streams     = static_cast<uint16_t*>(streams_bf16.dev_ptr);
    prm.upd         = static_cast<uint16_t*>(write.update.dev_ptr);
    prm.extra       = static_cast<const uint16_t*>(write.extra.dev_ptr);
    prm.wl          = static_cast<const float*>(write.write_logit.dev_ptr);
    prm.rl          = static_cast<const float*>(write.retention_logit.dev_ptr);
    prm.max_forget  = write.max_forget;
    prm.rd0         = num_reads > 0u ? static_cast<const float*>(reads[0].read_logit.dev_ptr) : nullptr;
    prm.nw0         = num_reads > 0u ? static_cast<const uint16_t*>(reads[0].norm_w.dev_ptr) : nullptr;
    prm.out0        = num_reads > 0u ? static_cast<uint16_t*>(reads[0].out.dev_ptr) : nullptr;
    prm.rd1         = num_reads > 1u && !chain1 ? static_cast<const float*>(reads[1].read_logit.dev_ptr) : nullptr;
    prm.nw1         = num_reads > 1u ? static_cast<const uint16_t*>(reads[1].norm_w.dev_ptr) : nullptr;
    prm.out1        = num_reads > 1u ? static_cast<uint16_t*>(reads[1].out.dev_ptr) : nullptr;
    prm.T           = num_tokens;
    prm.D           = hidden_size;
    prm.eps         = eps;
    prm.chain1      = chain1 ? 1u : 0u;

    const hipStream_t st = nc_native(stream);
    if (num_reads == 0u) {
        nc_launch_wide<0u>(st, num_tokens, prm);
    } else if (num_reads == 1u) {
        nc_launch_wide<1u>(st, num_tokens, prm);
    } else {
        nc_launch_wide<2u>(st, num_tokens, prm);
    }
    return nc_hip(hipGetLastError(), fn);
}

// =====================================================================================================================
// (a2) [W9] mixmoe wide + norm fused
// =====================================================================================================================
bool nc_p2p_mixmoe_wide_norm_supported(const k_p2p::P2PAllReduceState& ar, uint32_t num_tokens, uint32_t num_streams,
                                       uint32_t hidden_size, uint32_t latent_dim, uint32_t num_reads) noexcept {
    return num_tokens >= 1u && num_tokens <= kNcP2PWideMaxTokens && num_streams == kNcP2PWideStreams &&
           hidden_size >= 8u && hidden_size % 8u == 0u && latent_dim >= 8u && latent_dim % 8u == 0u &&
           latent_dim <= kNcP2PMixMoeMaxLat && hidden_size + latent_dim <= kNcP2PWideMaxHidden &&
           num_reads <= kNcWideMaxReads && nc_has_1wg_channel(ar);
}

Status launch_nc_p2p_mixmoe_wide_norm_fused(HipStream& stream, k_p2p::P2PAllReduceState& ar, DeviceView streams_bf16,
                                            const NcWideWrite& write, const NcWideRead* reads, uint32_t num_reads,
                                            DeviceView moe_y_bf16, DeviceView moe_norm_w_bf16, DeviceView moe_yn_bf16,
                                            uint32_t num_tokens, uint32_t num_streams, uint32_t hidden_size,
                                            uint32_t latent_dim, float eps) {
    constexpr const char* fn = "launch_nc_p2p_mixmoe_wide_norm_fused";
    if (num_tokens == 0u) return Status::Ok();
    if (Status s = nc_check_state(fn, stream, ar); !s.ok()) return s;
    if (write.extra.dev_ptr != nullptr) return nc_bad(fn, "write.extra must be empty");
    if (latent_dim == 0u) return nc_bad(fn, "latent_dim == 0");
    if (!(eps > 0.0f) || !nc_finite(eps)) return nc_bad(fn, "eps must be finite and > 0");
    if (Status s = nc_validate_wide(fn, streams_bf16, write, reads, num_reads, num_tokens, num_streams, hidden_size, eps);
        !s.ok()) {
        return s;
    }
    const uint64_t lat_bytes = uint64_t(num_tokens) * latent_dim * 2u;
    const uint64_t row_bytes = uint64_t(num_tokens) * hidden_size * 2u;
    if (!nc_fits(moe_y_bf16, lat_bytes) || !nc_fits(moe_norm_w_bf16, uint64_t(latent_dim) * 2u) ||
        !nc_fits(moe_yn_bf16, lat_bytes)) {
        return nc_bad(fn, "moe_y / moe_norm_w / moe_yn too small");
    }
    if (nc_overlap(moe_y_bf16.dev_ptr, lat_bytes, write.update.dev_ptr, row_bytes) ||
        nc_overlap(moe_y_bf16.dev_ptr, lat_bytes, streams_bf16.dev_ptr, row_bytes * num_streams) ||
        nc_overlap(moe_yn_bf16.dev_ptr, lat_bytes, moe_y_bf16.dev_ptr, lat_bytes) ||
        nc_overlap(moe_yn_bf16.dev_ptr, lat_bytes, write.update.dev_ptr, row_bytes) ||
        nc_overlap(moe_yn_bf16.dev_ptr, lat_bytes, streams_bf16.dev_ptr, row_bytes * num_streams)) {
        return nc_bad(fn, "moe_y / moe_yn overlap update / streams");
    }
    for (uint32_t i = 0; i < num_reads; ++i) {
        if (nc_overlap(reads[i].out.dev_ptr, row_bytes, moe_y_bf16.dev_ptr, lat_bytes) ||
            nc_overlap(reads[i].out.dev_ptr, row_bytes, moe_yn_bf16.dev_ptr, lat_bytes)) {
            return nc_bad(fn, "read out overlaps moe_y / moe_yn");
        }
    }

    NcScopedDevice guard(ar.device_id);
    if (!nc_p2p_mixmoe_wide_norm_supported(ar, num_tokens, num_streams, hidden_size, latent_dim, num_reads)) {
        const uint64_t ne_d = uint64_t(num_tokens) * hidden_size;
        const uint64_t ne_l = uint64_t(num_tokens) * latent_dim;
        if (ne_d * 2u > ar.slot_bytes || ne_l * 2u > ar.slot_bytes) return nc_bad(fn, "payload exceeds slot_bytes");
        if (!nc_a16(write.update.dev_ptr) || !nc_a16(moe_y_bf16.dev_ptr)) return nc_bad(fn, "16 B alignment required");
        k_p2p::P2PAllReduceArgs a;
        a.input     = write.update;
        a.output    = write.update;
        a.num_elems = ne_d;
        a.in_dtype  = k_p2p::P2PDType::BF16;
        a.out_dtype = k_p2p::P2PDType::BF16;
        if (Status s = k_p2p::launch_p2p_allreduce(stream, ar, a); !s.ok()) return s;
        a.input     = moe_y_bf16;
        a.output    = moe_y_bf16;
        a.num_elems = ne_l;
        if (Status s = k_p2p::launch_p2p_allreduce(stream, ar, a); !s.ok()) return s;
        if (Status s = launch_wide_residual_fused(stream, streams_bf16, &write, reads, num_reads, num_tokens, num_streams,
                                                  hidden_size, eps);
            !s.ok()) {
            return s;
        }
        return launch_rmsnorm_bf16(stream, moe_y_bf16, moe_norm_w_bf16, moe_yn_bf16, num_tokens, latent_dim, eps);
    }

    bool al = nc_a16(streams_bf16.dev_ptr) && nc_a16(write.update.dev_ptr) && nc_a16(moe_y_bf16.dev_ptr) &&
              nc_a4(write.write_logit.dev_ptr) && nc_a4(write.retention_logit.dev_ptr);
    for (uint32_t i = 0; i < num_reads; ++i) {
        al = al && nc_a16(reads[i].norm_w.dev_ptr) && nc_a16(reads[i].out.dev_ptr) &&
             ((i == 1u && reads[1].chain_prev) || nc_a4(reads[i].read_logit.dev_ptr));
    }
    if (!al) return nc_bad(fn, "fused route needs 16 B aligned streams / update / moe_y / norm_w / out (4 B logits)");

    const bool            chain1 = num_reads == 2u && reads[1].chain_prev;
    const uint64_t        ch     = 2u * ar.slot_bytes;
    auto* const           ctrl   = static_cast<uint8_t*>(ar.ctrl.dev_ptr());
    NcMixMoeWideP2PParams prm{};
    prm.peer_recv   = static_cast<uint8_t*>(ar.peer_recv.dev_ptr) + ch;
    prm.local_recv  = static_cast<const uint8_t*>(ar.recv.dev_ptr()) + ch;
    prm.peer_flags  = static_cast<uint64_t*>(ar.peer_flags.dev_ptr) + kP2P1wgFlagsOffsetU64;
    prm.local_flags = static_cast<uint64_t*>(ar.flags.dev_ptr()) + kP2P1wgFlagsOffsetU64;
    prm.seq         = reinterpret_cast<uint64_t*>(ctrl + kP2PCtrlSeq1wgOffset);
    prm.err         = nc_err_word(ar);
    prm.spin_limit  = ar.spin_limit;
    prm.spin_sleep  = k_p2p::p2p_spin_sleep();
    prm.rank        = static_cast<uint32_t>(ar.rank);
    prm.streams     = static_cast<uint16_t*>(streams_bf16.dev_ptr);
    prm.upd         = static_cast<uint16_t*>(write.update.dev_ptr);
    prm.wl          = static_cast<const float*>(write.write_logit.dev_ptr);
    prm.rl          = static_cast<const float*>(write.retention_logit.dev_ptr);
    prm.max_forget  = write.max_forget;
    prm.rd0         = num_reads > 0u ? static_cast<const float*>(reads[0].read_logit.dev_ptr) : nullptr;
    prm.nw0         = num_reads > 0u ? static_cast<const uint16_t*>(reads[0].norm_w.dev_ptr) : nullptr;
    prm.out0        = num_reads > 0u ? static_cast<uint16_t*>(reads[0].out.dev_ptr) : nullptr;
    prm.rd1         = num_reads > 1u && !chain1 ? static_cast<const float*>(reads[1].read_logit.dev_ptr) : nullptr;
    prm.nw1         = num_reads > 1u ? static_cast<const uint16_t*>(reads[1].norm_w.dev_ptr) : nullptr;
    prm.out1        = num_reads > 1u ? static_cast<uint16_t*>(reads[1].out.dev_ptr) : nullptr;
    prm.moe_y       = static_cast<uint16_t*>(moe_y_bf16.dev_ptr);
    prm.moe_nw      = static_cast<const uint16_t*>(moe_norm_w_bf16.dev_ptr);
    prm.moe_yn      = static_cast<uint16_t*>(moe_yn_bf16.dev_ptr);
    prm.T           = num_tokens;
    prm.D           = hidden_size;
    prm.lat         = latent_dim;
    prm.eps         = eps;
    prm.chain1      = chain1 ? 1u : 0u;

    const hipStream_t st = nc_native(stream);
    if (num_reads == 0u) {
        nc_launch_mixmoe_wide<0u>(st, num_tokens, prm);
    } else if (num_reads == 1u) {
        nc_launch_mixmoe_wide<1u>(st, num_tokens, prm);
    } else {
        nc_launch_mixmoe_wide<2u>(st, num_tokens, prm);
    }
    return nc_hip(hipGetLastError(), fn);
}

// =====================================================================================================================
// (a3) [W9] mixmoe MTP single-stream add + norms fused
// =====================================================================================================================
bool nc_p2p_mixmoe_mtp_norm_supported(const k_p2p::P2PAllReduceState& ar, uint32_t num_tokens, uint32_t hidden_size,
                                      uint32_t latent_dim) noexcept {
    return num_tokens >= 1u && num_tokens <= kNcP2PWideMaxTokens && hidden_size >= 8u && hidden_size % 8u == 0u &&
           latent_dim >= 8u && latent_dim % 8u == 0u && latent_dim <= kNcP2PMixMoeMaxLat &&
           hidden_size + latent_dim <= kNcP2PWideMaxHidden && nc_has_1wg_channel(ar);
}

Status launch_nc_p2p_mixmoe_mtp_norm_fused(HipStream& stream, k_p2p::P2PAllReduceState& ar, DeviceView mtp_x0_bf16,
                                           DeviceView mix_out_bf16, DeviceView mtp_h1_bf16, DeviceView ffn_norm_w_bf16,
                                           DeviceView xf_bf16, DeviceView moe_y_bf16, DeviceView moe_norm_w_bf16,
                                           DeviceView moe_yn_bf16, uint32_t num_tokens, uint32_t hidden_size,
                                           uint32_t latent_dim, float eps) {
    constexpr const char* fn = "launch_nc_p2p_mixmoe_mtp_norm_fused";
    if (num_tokens == 0u) return Status::Ok();
    if (Status s = nc_check_state(fn, stream, ar); !s.ok()) return s;
    if (hidden_size == 0u || latent_dim == 0u) return nc_bad(fn, "hidden_size / latent_dim == 0");
    if (!(eps > 0.0f) || !nc_finite(eps)) return nc_bad(fn, "eps must be finite and > 0");
    const uint64_t d_bytes = uint64_t(num_tokens) * hidden_size * 2u;
    const uint64_t l_bytes = uint64_t(num_tokens) * latent_dim * 2u;
    if (!nc_fits(mtp_x0_bf16, d_bytes) || !nc_fits(mix_out_bf16, d_bytes) || !nc_fits(mtp_h1_bf16, d_bytes) ||
        !nc_fits(ffn_norm_w_bf16, uint64_t(hidden_size) * 2u) || !nc_fits(xf_bf16, d_bytes) ||
        !nc_fits(moe_y_bf16, l_bytes) || !nc_fits(moe_norm_w_bf16, uint64_t(latent_dim) * 2u) ||
        !nc_fits(moe_yn_bf16, l_bytes)) {
        return nc_bad(fn, "views too small");
    }

    NcScopedDevice guard(ar.device_id);
    if (!nc_p2p_mixmoe_mtp_norm_supported(ar, num_tokens, hidden_size, latent_dim)) {
        const uint64_t ne_d = uint64_t(num_tokens) * hidden_size;
        const uint64_t ne_l = uint64_t(num_tokens) * latent_dim;
        if (ne_d * 2u > ar.slot_bytes || ne_l * 2u > ar.slot_bytes) return nc_bad(fn, "payload exceeds slot_bytes");
        if (!nc_a16(mix_out_bf16.dev_ptr) || !nc_a16(moe_y_bf16.dev_ptr)) return nc_bad(fn, "16 B alignment required");
        k_p2p::P2PAllReduceArgs a;
        a.input     = mix_out_bf16;
        a.output    = mix_out_bf16;
        a.num_elems = ne_d;
        a.in_dtype  = k_p2p::P2PDType::BF16;
        a.out_dtype = k_p2p::P2PDType::BF16;
        if (Status s = k_p2p::launch_p2p_allreduce(stream, ar, a); !s.ok()) return s;
        a.input     = moe_y_bf16;
        a.output    = moe_y_bf16;
        a.num_elems = ne_l;
        if (Status s = k_p2p::launch_p2p_allreduce(stream, ar, a); !s.ok()) return s;
        if (Status s = launch_nc_add_bf16(stream, mtp_x0_bf16, mix_out_bf16, DeviceView{}, mtp_h1_bf16, ne_d); !s.ok()) {
            return s;
        }
        if (Status s = launch_rmsnorm_bf16(stream, mtp_h1_bf16, ffn_norm_w_bf16, xf_bf16, num_tokens, hidden_size, eps);
            !s.ok()) {
            return s;
        }
        return launch_rmsnorm_bf16(stream, moe_y_bf16, moe_norm_w_bf16, moe_yn_bf16, num_tokens, latent_dim, eps);
    }

    if (!nc_a16(mtp_x0_bf16.dev_ptr) || !nc_a16(mix_out_bf16.dev_ptr) || !nc_a16(mtp_h1_bf16.dev_ptr) ||
        !nc_a16(moe_y_bf16.dev_ptr)) {
        return nc_bad(fn, "fused route needs 16 B aligned mtp_x0 / mix_out / mtp_h1 / moe_y");
    }

    const uint64_t       ch   = 2u * ar.slot_bytes;
    auto* const          ctrl = static_cast<uint8_t*>(ar.ctrl.dev_ptr());
    NcMixMoeMtpP2PParams prm{};
    prm.peer_recv   = static_cast<uint8_t*>(ar.peer_recv.dev_ptr) + ch;
    prm.local_recv  = static_cast<const uint8_t*>(ar.recv.dev_ptr()) + ch;
    prm.peer_flags  = static_cast<uint64_t*>(ar.peer_flags.dev_ptr) + kP2P1wgFlagsOffsetU64;
    prm.local_flags = static_cast<uint64_t*>(ar.flags.dev_ptr()) + kP2P1wgFlagsOffsetU64;
    prm.seq         = reinterpret_cast<uint64_t*>(ctrl + kP2PCtrlSeq1wgOffset);
    prm.err         = nc_err_word(ar);
    prm.spin_limit  = ar.spin_limit;
    prm.spin_sleep  = k_p2p::p2p_spin_sleep();
    prm.rank        = static_cast<uint32_t>(ar.rank);
    prm.mtp_x0      = static_cast<const uint16_t*>(mtp_x0_bf16.dev_ptr);
    prm.mix_out     = static_cast<uint16_t*>(mix_out_bf16.dev_ptr);
    prm.mtp_h1      = static_cast<uint16_t*>(mtp_h1_bf16.dev_ptr);
    prm.ffn_nw      = static_cast<const uint16_t*>(ffn_norm_w_bf16.dev_ptr);
    prm.xf          = static_cast<uint16_t*>(xf_bf16.dev_ptr);
    prm.moe_y       = static_cast<uint16_t*>(moe_y_bf16.dev_ptr);
    prm.moe_nw      = static_cast<const uint16_t*>(moe_norm_w_bf16.dev_ptr);
    prm.moe_yn      = static_cast<uint16_t*>(moe_yn_bf16.dev_ptr);
    prm.T           = num_tokens;
    prm.D           = hidden_size;
    prm.lat         = latent_dim;
    prm.eps         = eps;

    hipLaunchKernelGGL(k_nc_p2p_mixmoe_mtp_norm_fused, dim3(num_tokens), dim3(kWideThreads), 0, nc_native(stream), prm);
    return nc_hip(hipGetLastError(), fn);
}

// =====================================================================================================================
// (b) bulk BF16
// =====================================================================================================================
bool nc_p2p_bulk_bf16_supported(HipStream& stream, const k_p2p::P2PAllReduceState& ar, uint32_t num_tokens,
                                uint32_t hidden) noexcept {
    if (num_tokens < kNcP2PBulkMinTokens || hidden == 0u || hidden % 8u != 0u) return false;
    if (uint64_t(num_tokens) * hidden * 2u > ar.slot_bytes) return false;
    if (!nc_has_bulk_channel(ar)) return false;
    if (stream.device_id() >= 0 && stream.device_id() != ar.device_id) return false;
    return !nc_capturing(stream);
}

Status launch_nc_p2p_allreduce_bulk_bf16(HipStream& stream, k_p2p::P2PAllReduceState& ar, DeviceView in_bf16,
                                         DeviceView out_bf16, uint32_t num_tokens, uint32_t hidden) {
    constexpr const char* fn = "launch_nc_p2p_allreduce_bulk_bf16";
    const uint64_t        ne = uint64_t(num_tokens) * hidden;
    if (ne == 0u) return Status::Ok();  // symmetric no-op
    if (Status s = nc_check_state(fn, stream, ar); !s.ok()) return s;
    if (ar.copy_stream != nullptr && ar.copy_stream->native_handle() == stream.native_handle()) {
        return nc_bad(fn, "the launch stream must not be the state's copy stream");
    }
    const uint64_t bytes = ne * 2u;
    if (!nc_fits(in_bf16, bytes) || !nc_fits(out_bf16, bytes)) return nc_bad(fn, "in / out too small");
    if (!nc_a16(in_bf16.dev_ptr) || !nc_a16(out_bf16.dev_ptr)) return nc_bad(fn, "in / out must be 16 B aligned");
    if (nc_overlap(in_bf16.dev_ptr, bytes, out_bf16.dev_ptr, bytes) && in_bf16.dev_ptr != out_bf16.dev_ptr) {
        return nc_bad(fn, "out may alias in only exactly");
    }
    if (bytes > ar.slot_bytes) return nc_bad(fn, "T * hidden * 2 exceeds the state's slot_bytes");

    // Bind the state's device for every launch / copy / event op of this call (both routes), restored on return.
    NcScopedDevice guard(ar.device_id);
    if (!nc_p2p_bulk_bf16_supported(stream, ar, num_tokens, hidden)) {
        k_p2p::P2PAllReduceArgs a;
        a.input     = in_bf16;
        a.output    = out_bf16;
        a.num_elems = ne;
        a.in_dtype  = k_p2p::P2PDType::BF16;
        a.out_dtype = k_p2p::P2PDType::BF16;
        return k_p2p::launch_p2p_allreduce(stream, ar, a);
    }

    const hipStream_t     hs       = nc_native(stream);
    const uint64_t        bulk_off = 2u * ar.slot_bytes + kP2P1wgRecvBytes;
    NcBulkCtlParams       cp       = nc_bulk_ctl_params(ar);
    const DeviceView      src      = in_bf16.slice(0, bytes);
    const DeviceView      dst      = ar.peer_recv.slice(bulk_off, bytes);

    // 1. gate: the peer finished reading our previous bulk payload (+ its mode-4 quarters) before the copy overwrites it.
    hipLaunchKernelGGL((k_nc_bulk_ctl<kCtlGate>), dim3(1), dim3(32), 0, hs, cp);
    if (Status s = nc_hip(hipGetLastError(), "launch_nc_p2p_allreduce_bulk_bf16(gate)"); !s.ok()) return s;

    // 2. in-stream SDMA peer copy (stream-ordered behind the gate), then post + wait (core k_p2p_bulk_ctl<1>).
    // Never split kCtlPost onto copy_stream while kCtlWait spins on stream: zero compute overlaps it and
    // concurrent compute-queue scheduling can deadlock when spin_limit == 0.
    if (Status s = stream.copy_peer_async(src, ar.device_id, dst, ar.peer_device_id, bytes); !s.ok()) return s;
    hipLaunchKernelGGL((k_nc_bulk_ctl<kCtlPostWait>), dim3(1), dim3(32), 0, hs, cp);
    if (Status s = nc_hip(hipGetLastError(), "launch_nc_p2p_allreduce_bulk_bf16(post + wait)"); !s.ok()) return s;

    // 4. local reduce (fixed rank order) from `in` and our bulk region.
    const auto* recv = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(ar.recv.dev_ptr()) + bulk_off);
    hipLaunchKernelGGL(k_nc_bulk_bf16_reduce, dim3(kBulkBlocks), dim3(kBulkThreads), 0, hs,
                       static_cast<const uint4*>(in_bf16.dev_ptr), recv, static_cast<uint4*>(out_bf16.dev_ptr), ne / 8u,
                       cp.err, static_cast<uint32_t>(ar.rank));
    if (Status s = nc_hip(hipGetLastError(), "launch_nc_p2p_allreduce_bulk_bf16(reduce)"); !s.ok()) return s;
    // 5. ack: our bulk region is free again; counter advance.
    hipLaunchKernelGGL((k_nc_bulk_ctl<kCtlAck>), dim3(1), dim3(32), 0, hs, cp);
    return nc_hip(hipGetLastError(), "launch_nc_p2p_allreduce_bulk_bf16(ack)");
}

// =====================================================================================================================
// (c) argmax exchange
// =====================================================================================================================
Status launch_nc_p2p_argmax_2rank(HipStream& stream, k_p2p::P2PAllReduceState& ar, DeviceView local_ids_i32,
                                  DeviceView local_vals_f32, DeviceView out_global_ids_i32, uint32_t num_rows,
                                  uint32_t vocab_local) {
    constexpr const char* fn = "launch_nc_p2p_argmax_2rank";
    if (num_rows == 0u) return Status::Ok();  // symmetric no-op
    if (Status s = nc_check_state(fn, stream, ar); !s.ok()) return s;
    if (ar.num_blocks == 0u || ar.num_blocks > kP2PMaxBlocks) return nc_bad(fn, "state num_blocks out of range");
    if (num_rows > kNcP2PArgmaxMaxRows) return nc_bad(fn, "num_rows must be <= 64");
    if (uint64_t(num_rows) * 8u > ar.slot_bytes) return nc_bad(fn, "num_rows * 8 B exceeds the state's slot_bytes");
    if (vocab_local == 0u || vocab_local > 0x3FFFFFFFu) return nc_bad(fn, "vocab_local must be in [1, INT32_MAX / 2]");
    const uint64_t b4 = uint64_t(num_rows) * 4u;
    if (!nc_fits(local_ids_i32, b4) || !nc_fits(local_vals_f32, b4) || !nc_fits(out_global_ids_i32, b4)) {
        return nc_bad(fn, "views too small");
    }
    if (!nc_a4(local_ids_i32.dev_ptr) || !nc_a4(local_vals_f32.dev_ptr) || !nc_a4(out_global_ids_i32.dev_ptr)) {
        return nc_bad(fn, "4 B alignment required");
    }
    if ((nc_overlap(local_ids_i32.dev_ptr, b4, out_global_ids_i32.dev_ptr, b4) &&
         local_ids_i32.dev_ptr != out_global_ids_i32.dev_ptr) ||
        nc_overlap(local_vals_f32.dev_ptr, b4, out_global_ids_i32.dev_ptr, b4)) {
        return nc_bad(fn, "out may alias local_ids only exactly (and never local_vals)");
    }

    NcArgmaxParams prm{};
    prm.ids         = static_cast<const int32_t*>(local_ids_i32.dev_ptr);
    prm.vals        = static_cast<const float*>(local_vals_f32.dev_ptr);
    prm.out         = static_cast<int32_t*>(out_global_ids_i32.dev_ptr);
    prm.peer_recv   = static_cast<uint8_t*>(ar.peer_recv.dev_ptr);
    prm.local_recv  = static_cast<const uint8_t*>(ar.recv.dev_ptr());
    prm.peer_flags  = static_cast<uint64_t*>(ar.peer_flags.dev_ptr);
    prm.local_flags = static_cast<uint64_t*>(ar.flags.dev_ptr());
    prm.seq         = static_cast<uint64_t*>(ar.ctrl.dev_ptr());
    prm.err         = nc_err_word(ar);
    prm.slot_bytes  = ar.slot_bytes;
    prm.spin_limit  = ar.spin_limit;
    prm.spin_sleep  = k_p2p::p2p_spin_sleep();
    prm.rank        = static_cast<uint32_t>(ar.rank);
    prm.rows        = num_rows;
    prm.vocab_local = vocab_local;

    // Main-channel block size is a function of the state only (core rule): 1 block -> 512 threads, else 256.
    const uint32_t threads = ar.num_blocks == 1u ? kArgmaxMaxThr : 256u;
    NcScopedDevice guard(ar.device_id);  // core ScopedDevice pattern: launch with the state's device current
    hipLaunchKernelGGL(k_nc_p2p_argmax, dim3(ar.num_blocks), dim3(threads), 0, nc_native(stream), prm);
    return nc_hip(hipGetLastError(), fn);
}

// =====================================================================================================================
// (d) Early-Reject lm_head summary exchange
// =====================================================================================================================
Status launch_nc_p2p_early_reject_2rank(HipStream& stream, k_p2p::P2PAllReduceState& ar, DeviceView local_summary_u4,
                                        DeviceView out_active_rows_u32, uint32_t R) {
    constexpr const char* fn = "launch_nc_p2p_early_reject_2rank";
    if (R == 0u) return Status::Ok();  // symmetric no-op
    if (Status s = nc_check_state(fn, stream, ar); !s.ok()) return s;
    if (ar.num_blocks == 0u || ar.num_blocks > kP2PMaxBlocks) return nc_bad(fn, "state num_blocks out of range");
    if (R > kNcP2PEarlyRejectMaxRows) return nc_bad(fn, "R must be in [1, 4]");
    if (ar.slot_bytes < 64u) return nc_bad(fn, "64 B summary exceeds the state's slot_bytes");
    if (!nc_fits(local_summary_u4, 64u) || !nc_fits(out_active_rows_u32, 4u)) {
        return nc_bad(fn, "views too small (need 64 B summary, 4 B out_active_rows)");
    }
    if (!nc_a16(local_summary_u4.dev_ptr) || !nc_a4(out_active_rows_u32.dev_ptr)) {
        return nc_bad(fn, "alignment (local_summary 16 B, out_active_rows 4 B) required");
    }
    if (nc_overlap(local_summary_u4.dev_ptr, 64u, out_active_rows_u32.dev_ptr, 4u)) {
        return nc_bad(fn, "out_active_rows must not overlap local_summary");
    }

    NcEarlyRejectP2PParams prm{};
    prm.local_summary   = static_cast<const uint4*>(local_summary_u4.dev_ptr);
    prm.out_active_rows = static_cast<uint32_t*>(out_active_rows_u32.dev_ptr);
    prm.peer_recv       = static_cast<uint8_t*>(ar.peer_recv.dev_ptr);
    prm.local_recv      = static_cast<const uint8_t*>(ar.recv.dev_ptr());
    prm.peer_flags      = static_cast<uint64_t*>(ar.peer_flags.dev_ptr);
    prm.local_flags     = static_cast<uint64_t*>(ar.flags.dev_ptr());
    prm.seq             = static_cast<uint64_t*>(ar.ctrl.dev_ptr());
    prm.err             = nc_err_word(ar);
    prm.slot_bytes      = ar.slot_bytes;
    prm.spin_limit      = ar.spin_limit;
    prm.spin_sleep      = k_p2p::p2p_spin_sleep();
    prm.rank            = static_cast<uint32_t>(ar.rank);
    prm.rows            = R;

    const uint32_t threads = ar.num_blocks == 1u ? kArgmaxMaxThr : 256u;
    NcScopedDevice guard(ar.device_id);
    hipLaunchKernelGGL(k_nc_p2p_early_reject, dim3(ar.num_blocks), dim3(threads), 0, nc_native(stream), prm);
    return nc_hip(hipGetLastError(), fn);
}

} // namespace magneto::nemochonk
