// core/kernels/fitq2_p32_decode.hip — IEEE-Strict `gfx1201` (RDNA 4, wave32) Phase 32 FITQ 2.0 Decode & P2P Fusion
//
// Compiled IEEE-strict (`-O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror`) by `cmake/HipR9700.cmake`
// (filename does NOT match `(attn_prefill|_wmma|wmma_)`).
//
// Hard `gfx1201` invariants:
//   - ZERO register spills (`PRIV=0, VSP=0, SSP=0`) across 100% of kernels (zero runtime-indexed local arrays!).
//   - LDS-only barriers (`lds_barrier()`, `g_inv=0`, NEVER `__syncthreads()`).
//   - Self-resetting agent-scope arrival counters (`kFitqSplitkCounterOffset`, L2-coherent loads, `g_inv=0`) on
//     1-launch Split-K `w13` (Lever B) and last-WG RMSNorm in fused `dense + P2P` (Lever C2).
//   - Exact `p2p_allreduce.hip` `1wg`-channel posted-write slot-flag protocol (`__HIP_MEMORY_SCOPE_SYSTEM`, zero
//     cross-device `hipEvent`s, zero PCIe RMW atomics, HipGraph capture/replay invariant, mathematically deadlock-free).
//   - 0-bit-diff `rows_exact` across `T = 1, 2, 4, 8` AND 0-bit-diff vs `fitq2_p31_moe` / `fitq2_p31_dense` +
//     `launch_p2p_allreduce_hc_write_norm` on all hot Qwen4 TP=2 shapes!

#include "fitq2_p32_decode.hpp"

#include "fitq2_device.cuh"
#include "fitq2_p31_dense.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>

namespace magneto::kernels {

using namespace fitq2_dev;

namespace {

// ============================================================================
// 0. Host Gates, Overrides, Counters & Common Helpers
// ============================================================================

std::atomic<int> g_p32_w2_dedup_ov{-1};
std::atomic<int> g_p32_w13_t1_ov{-1};
std::atomic<int> g_p32_w13_t1_max_t_ov{-1};
std::atomic<int> g_p32_w2_p2p_ov{-1};
std::atomic<int> g_p32_dense_p2p_ov{-1};

std::atomic<uint64_t> g_cnt_w13_t1{0u};
std::atomic<uint64_t> g_cnt_w13_t1_sh{0u};
std::atomic<uint64_t> g_cnt_w2_dedup_p1{0u};
std::atomic<uint64_t> g_cnt_w2_dedup_p1_sh{0u};
std::atomic<uint64_t> g_cnt_w2_dedup_p2{0u};
std::atomic<uint64_t> g_cnt_w2_p2p_norm{0u};
std::atomic<uint64_t> g_cnt_w2_p2p_hcw{0u};
std::atomic<uint64_t> g_cnt_dense_p2p_norm{0u};

inline constexpr uint32_t kHotMoeCodeMask = 0x1F80u; // bits 7..12 = fq2p5..fq5

__host__ __device__ __forceinline__ uint32_t p32_u32_min(uint32_t a, uint32_t b) noexcept {
    return (a < b) ? a : b;
}

inline bool p32_is_pow2_1_to_128(uint32_t v) noexcept {
    return v >= 1u && v <= 128u && (v & (v - 1u)) == 0u;
}

inline bool p32_valid_fitq2_weight(FitqStorageKind k, Fitq2CodeType c) noexcept {
    if (k == FitqStorageKind::Plain8) return true;
    return k == FitqStorageKind::Packed && static_cast<uint8_t>(c) < kFitq2NumCodeTypes;
}

inline uint64_t p32_align256(uint64_t v) noexcept {
    return (v + 255ULL) & ~255ULL;
}

inline bool p32_aligned(const void* p, uintptr_t a) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & (a - 1u)) == 0u;
}

inline bool p32_overlaps(const void* a, uint64_t an, const void* b, uint64_t bn) noexcept {
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    return an != 0u && bn != 0u && a0 < b0 + bn && b0 < a0 + an;
}

inline bool p32_has_1wg_channel(const k_p2p::P2PAllReduceState& s) noexcept {
    if (!s.connected()) return false;
    const uint64_t need = 2ULL * s.slot_bytes + k_p2p::kP2P1wgRecvBytes;
    return s.recv.size() >= need && s.peer_recv.size >= need &&
           s.flags.size() >= k_p2p::kP2PFlagsBytes && s.peer_flags.size >= k_p2p::kP2PFlagsBytes &&
           s.ctrl.size() >= k_p2p::kP2PCtrlBytes;
}

class P32ScopedDevice {
public:
    explicit P32ScopedDevice(int32_t target) noexcept {
        if (target < 0) return;
        int cur = -1;
        if (hipGetDevice(&cur) == hipSuccess && cur != target && hipSetDevice(target) == hipSuccess) {
            prev_     = cur;
            switched_ = true;
        }
    }
    ~P32ScopedDevice() noexcept {
        if (switched_) (void)hipSetDevice(prev_);
    }
    P32ScopedDevice(const P32ScopedDevice&)            = delete;
    P32ScopedDevice& operator=(const P32ScopedDevice&) = delete;

private:
    int  prev_     = -1;
    bool switched_ = false;
};

// ============================================================================
// 1. Device Memory Ordering, Atomic Loads & P2P Helpers (Exact `p2p_allreduce.hip` Twin)
// ============================================================================

typedef uint32_t p32_v4u32 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint4 p32_ld_u4(const void* p) {
    return *reinterpret_cast<const uint4*>(p);
}

__device__ __forceinline__ uint4 p32_ld_u4_nt(const void* p) {
    const p32_v4u32 v = __builtin_nontemporal_load(reinterpret_cast<const p32_v4u32*>(p));
    return make_uint4(v.x, v.y, v.z, v.w);
}

__device__ __forceinline__ int32_t p32_sudot16(uint4 a8, uint4 w8, int32_t acc) {
    acc = fitq_sudot4(a8.x, w8.x, acc);
    acc = fitq_sudot4(a8.y, w8.y, acc);
    acc = fitq_sudot4(a8.z, w8.z, acc);
    acc = fitq_sudot4(a8.w, w8.w, acc);
    return acc;
}

__device__ __forceinline__ void p32_agent_release_fence() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#else
    __threadfence();
#endif
}

__device__ __forceinline__ float p32_atomic_load_f32_agent(const float* ptr) {
    return __uint_as_float(__hip_atomic_load(
        const_cast<uint32_t*>(reinterpret_cast<const uint32_t*>(ptr)),
        __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
}

__device__ __forceinline__ uint32_t p32_atomic_load_u32_agent(const uint32_t* ptr) {
    return __hip_atomic_load(const_cast<uint32_t*>(ptr), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ uint4 p32_atomic_load_u4_agent(const uint4* ptr) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(ptr);
    return make_uint4(p32_atomic_load_u32_agent(p + 0u),
                      p32_atomic_load_u32_agent(p + 1u),
                      p32_atomic_load_u32_agent(p + 2u),
                      p32_atomic_load_u32_agent(p + 3u));
}

__device__ __forceinline__ void p32_release_system_then_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ void p32_acquire_system() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
#else
    __threadfence_system();
#endif
}

__device__ __forceinline__ bool p32_spin_flag(uint64_t* flag,
                                              uint64_t epoch,
                                              uint64_t spin_limit,
                                              uint32_t sleep,
                                              uint32_t* err) {
    uint64_t spins = 0u;
    while (__hip_atomic_load(flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < epoch) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
        if (sleep != 0u) __builtin_amdgcn_s_sleep(1);
#else
        (void)sleep;
#endif
        ++spins;
        if (spin_limit != 0u && spins >= spin_limit) {
            if ((threadIdx.x & 31u) == 0u) {
                __hip_atomic_fetch_or(err, k_p2p::kP2PErrSpinTimeout, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
            return false;
        }
    }
    return true;
}

__device__ __forceinline__ void p32_acquire_observed_flag(uint64_t* flag, uint64_t epoch, uint32_t wave) {
    if (wave != 0u) {
        while (__hip_atomic_load(flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < epoch) {
        }
    }
    p32_acquire_system();
}

__device__ __forceinline__ float p32_bf16_to_f32(uint32_t h) {
    return __uint_as_float((h & 0xFFFFu) << 16);
}

__device__ __forceinline__ uint32_t p32_f32_to_bf16_rne(float f) {
    const uint32_t u    = __float_as_uint(f);
    const uint32_t qnan = (u >> 16) | 0x0040u;
    const uint32_t rne  = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    return (((u & 0x7FFFFFFFu) > 0x7F800000u) ? qnan : rne) & 0xFFFFu;
}

__device__ __forceinline__ uint2 p32_hc_update_bf16x4(uint2 hu, float w, float y0, float y1, float y2, float y3) {
    const uint32_t p0 = p32_f32_to_bf16_rne(p32_bf16_to_f32(hu.x) + w * y0) |
                        (p32_f32_to_bf16_rne(p32_bf16_to_f32(hu.x >> 16) + w * y1) << 16);
    const uint32_t p1 = p32_f32_to_bf16_rne(p32_bf16_to_f32(hu.y) + w * y2) |
                        (p32_f32_to_bf16_rne(p32_bf16_to_f32(hu.y >> 16) + w * y3) << 16);
    return make_uint2(p0, p1);
}

__device__ __forceinline__ uint4 p32_hc_update_bf16x8(uint4 hu, float w, float y0, float y1, float y2, float y3,
                                                      float y4, float y5, float y6, float y7) {
    const uint2 lo = p32_hc_update_bf16x4(make_uint2(hu.x, hu.y), w, y0, y1, y2, y3);
    const uint2 hi = p32_hc_update_bf16x4(make_uint2(hu.z, hu.w), w, y4, y5, y6, y7);
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ uint4 p32_pack_f32x8_to_bf16(uint4 u0, uint4 u1) {
    return make_uint4(
        p32_f32_to_bf16_rne(__uint_as_float(u0.x)) | (p32_f32_to_bf16_rne(__uint_as_float(u0.y)) << 16),
        p32_f32_to_bf16_rne(__uint_as_float(u0.z)) | (p32_f32_to_bf16_rne(__uint_as_float(u0.w)) << 16),
        p32_f32_to_bf16_rne(__uint_as_float(u1.x)) | (p32_f32_to_bf16_rne(__uint_as_float(u1.y)) << 16),
        p32_f32_to_bf16_rne(__uint_as_float(u1.z)) | (p32_f32_to_bf16_rne(__uint_as_float(u1.w)) << 16));
}

__device__ __forceinline__ void p32_hn8(uint4 hv, uint4 nw, float inv_r, float4& x0, float4& x1) {
    x0 = make_float4((p32_bf16_to_f32(hv.x) * inv_r) * (1.0f + p32_bf16_to_f32(nw.x)),
                     (p32_bf16_to_f32(hv.x >> 16) * inv_r) * (1.0f + p32_bf16_to_f32(nw.x >> 16)),
                     (p32_bf16_to_f32(hv.y) * inv_r) * (1.0f + p32_bf16_to_f32(nw.y)),
                     (p32_bf16_to_f32(hv.y >> 16) * inv_r) * (1.0f + p32_bf16_to_f32(nw.y >> 16)));
    x1 = make_float4((p32_bf16_to_f32(hv.z) * inv_r) * (1.0f + p32_bf16_to_f32(nw.z)),
                     (p32_bf16_to_f32(hv.z >> 16) * inv_r) * (1.0f + p32_bf16_to_f32(nw.z >> 16)),
                     (p32_bf16_to_f32(hv.w) * inv_r) * (1.0f + p32_bf16_to_f32(nw.w)),
                     (p32_bf16_to_f32(hv.w >> 16) * inv_r) * (1.0f + p32_bf16_to_f32(nw.w >> 16)));
}

__device__ __forceinline__ void p32_pin_u4(uint4& v) {
    uint32_t a = v.x, b = v.y, c = v.z, d = v.w;
    asm volatile("" : "+v"(a), "+v"(b), "+v"(c), "+v"(d));
    v = make_uint4(a, b, c, d);
}

__device__ __forceinline__ float p32_wave32_sum(float v) {
    v += __shfl_xor(v, 1, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 16, 32);
    return v;
}

__device__ __forceinline__ void p32_l2_warm(const uint8_t* warm0, uint64_t warm0_lines,
                                            const uint8_t* warm1, uint64_t warm1_lines,
                                            uint32_t wb, uint32_t tid, uint32_t threads_per_wg) {
    const uint64_t nall = warm0_lines + warm1_lines;
    const uint64_t step = uint64_t(k_p2p::kP2PL2WarmBlocks) * threads_per_wg;
    uint32_t       acc  = 0u;
    for (uint64_t li = uint64_t(wb) * threads_per_wg + tid; li < nall; li += step) {
        const uint8_t* a = (li < warm0_lines) ? (warm0 + li * 128u) : (warm1 + (li - warm0_lines) * 128u);
        acc ^= *reinterpret_cast<const uint32_t*>(a);
    }
    asm volatile("" : "+v"(acc));
}

// ============================================================================
// 2. Compact Runtime Decoder (All 15 FITQ 2.0 Codes, 1-SGPR Metadata) & WHT-128
// ============================================================================

struct P32RtCodeMeta {
    uint32_t p;

    __device__ __forceinline__ static constexpr P32RtCodeMeta pack(uint32_t family, uint32_t v, uint32_t l_bits,
                                                                   uint32_t sc_bits, uint32_t f_bits, uint32_t sc_mul,
                                                                   uint32_t delta, uint32_t wc, uint32_t wf) {
        const uint32_t v_enc = (v == 16u) ? 2u : ((v == 8u) ? 1u : 0u);
        const uint32_t l24   = (l_bits == 24u) ? 1u : 0u;
        return {(family & 7u) | (v_enc << 3) | (l24 << 5) | ((sc_bits & 15u) << 6) | ((f_bits & 7u) << 10) |
                ((sc_mul & 7u) << 13) | ((delta & 15u) << 16) | ((wc & 31u) << 20) | ((wf & 63u) << 25)};
    }
    __device__ __forceinline__ uint32_t family()  const { return p & 7u; }
    __device__ __forceinline__ uint32_t v()       const { return 4u << ((p >> 3) & 3u); }
    __device__ __forceinline__ uint32_t l_bits()  const { return ((p >> 5) & 1u) ? 24u : 32u; }
    __device__ __forceinline__ uint32_t sc_bits() const { return (p >> 6) & 15u; }
    __device__ __forceinline__ uint32_t f_bits()  const { return (p >> 10) & 7u; }
    __device__ __forceinline__ uint32_t sc_mul()  const { return (p >> 13) & 7u; }
    __device__ __forceinline__ uint32_t delta()   const { return (p >> 16) & 15u; }
    __device__ __forceinline__ uint32_t wc()      const { return (p >> 20) & 31u; }
    __device__ __forceinline__ uint32_t wf()      const { return (p >> 25) & 63u; }
    __device__ __forceinline__ uint32_t w()       const { return wc() + wf(); }
};

__device__ __forceinline__ P32RtCodeMeta p32_rt_meta(uint32_t ct) {
    switch (ct) {
        case 0u:  return P32RtCodeMeta::pack(0u, 16u, 32u,  8u, 0u, 1u, 0u,  4u,  0u);
        case 1u:  return P32RtCodeMeta::pack(1u, 16u, 32u, 12u, 0u, 1u, 0u,  6u,  0u);
        case 2u:  return P32RtCodeMeta::pack(2u,  8u, 32u,  8u, 0u, 1u, 0u,  8u,  0u);
        case 3u:  return P32RtCodeMeta::pack(3u,  8u, 32u, 10u, 0u, 1u, 0u, 10u,  0u);
        case 4u:  return P32RtCodeMeta::pack(3u,  8u, 32u, 12u, 0u, 1u, 0u, 12u,  0u);
        case 5u:  return P32RtCodeMeta::pack(3u,  4u, 32u,  7u, 0u, 1u, 0u, 14u,  0u);
        case 6u:  return P32RtCodeMeta::pack(4u,  4u, 32u,  8u, 0u, 1u, 0u, 16u,  0u);
        case 7u:  return P32RtCodeMeta::pack(4u,  4u, 32u, 10u, 0u, 1u, 0u, 20u,  0u);
        case 8u:  return P32RtCodeMeta::pack(3u,  4u, 32u,  8u, 1u, 1u, 8u, 16u,  8u);
        case 9u:  return P32RtCodeMeta::pack(3u,  4u, 24u,  6u, 2u, 1u, 4u, 12u, 16u);
        case 10u: return P32RtCodeMeta::pack(4u,  4u, 32u,  8u, 2u, 1u, 4u, 16u, 16u);
        case 11u: return P32RtCodeMeta::pack(4u,  4u, 32u, 10u, 2u, 1u, 4u, 20u, 16u);
        case 12u: return P32RtCodeMeta::pack(4u,  4u, 32u,  8u, 3u, 4u, 7u, 16u, 24u);
        case 13u: return P32RtCodeMeta::pack(4u,  4u, 24u,  6u, 4u, 3u, 4u, 12u, 32u);
        default:  return P32RtCodeMeta::pack(5u,  4u, 32u,  8u, 4u, 3u, 4u, 16u, 32u);
    }
}

struct P32RtLaneMap {
    uint8_t j0_0, j1_0, off0;
    uint8_t j0_1, j1_1, off1;
    uint8_t n, k_half;
};

__device__ __forceinline__ P32RtLaneMap p32_rt_make_lane_map(const P32RtCodeMeta& mt, uint32_t lane) {
    const uint32_t wc     = mt.wc();
    const uint32_t sc_b   = mt.sc_bits();
    const uint32_t l_b    = mt.l_bits();
    const uint32_t B_c    = wc << 5;
    const uint32_t n      = lane & 15u;
    const uint32_t k_half = lane >> 4;
    P32RtLaneMap   m{};
    m.n      = static_cast<uint8_t>(n);
    m.k_half = static_cast<uint8_t>(k_half);

    if (mt.v() == 16u) {
        const uint32_t t0   = n;
        const uint32_t s0_0 = ((t0 + 1u) * sc_b + B_c - l_b) % B_c;
        const uint32_t j0_0 = s0_0 >> 5;
        const uint32_t j1_0 = (j0_0 + 1u < wc) ? (j0_0 + 1u) : 0u;
        m.j0_0 = static_cast<uint8_t>(j0_0);
        m.j1_0 = static_cast<uint8_t>(j1_0);
        m.off0 = static_cast<uint8_t>(s0_0 & 31u);
        m.j0_1 = static_cast<uint8_t>(t0 & 3u);
    } else if (mt.v() == 8u) {
        const uint32_t t0   = (n << 1) | k_half;
        const uint32_t s0_0 = ((t0 + 1u) * sc_b + B_c - l_b) % B_c;
        const uint32_t j0_0 = s0_0 >> 5;
        const uint32_t j1_0 = (j0_0 + 1u < wc) ? (j0_0 + 1u) : 0u;
        m.j0_0 = static_cast<uint8_t>(j0_0);
        m.j1_0 = static_cast<uint8_t>(j1_0);
        m.off0 = static_cast<uint8_t>(s0_0 & 31u);
        m.j0_1 = static_cast<uint8_t>(t0 & 3u);
    } else {
        const uint32_t t0   = (n << 2) | (k_half << 1);
        const uint32_t t1   = t0 + 1u;
        const uint32_t s0_0 = ((t0 + 1u) * sc_b + B_c - l_b) % B_c;
        const uint32_t j0_0 = s0_0 >> 5;
        const uint32_t j1_0 = (j0_0 + 1u < wc) ? (j0_0 + 1u) : 0u;
        const uint32_t s0_1 = ((t1 + 1u) * sc_b + B_c - l_b) % B_c;
        const uint32_t j0_1 = s0_1 >> 5;
        const uint32_t j1_1 = (j0_1 + 1u < wc) ? (j0_1 + 1u) : 0u;
        m.j0_0 = static_cast<uint8_t>(j0_0);
        m.j1_0 = static_cast<uint8_t>(j1_0);
        m.off0 = static_cast<uint8_t>(s0_0 & 31u);
        m.j0_1 = static_cast<uint8_t>(j0_1);
        m.j1_1 = static_cast<uint8_t>(j1_1);
        m.off1 = static_cast<uint8_t>(s0_1 & 31u);
    }
    return m;
}

template <bool kNT>
__device__ __forceinline__ uint2 p32_rt_fetch_tile(const uint32_t* __restrict__ tile_ptr,
                                                   const P32RtCodeMeta& mt,
                                                   uint32_t lane) {
    uint32_t       wc   = 0u;
    uint32_t       wf   = 0u;
    const uint32_t mt_c = mt.wc();
    const uint32_t mt_f = mt.wf();
    if (lane < mt_c) {
        wc = kNT ? __builtin_nontemporal_load(tile_ptr + lane) : tile_ptr[lane];
    }
    if (mt_f > 0u && lane < mt_f) {
        wf = kNT ? __builtin_nontemporal_load(tile_ptr + mt_c + lane) : tile_ptr[mt_c + lane];
    }
    return make_uint2(wc, wf);
}

__device__ __forceinline__ uint2 p32_rt_unpack_tile(uint2 regs,
                                                    const P32RtCodeMeta& mt,
                                                    const P32RtLaneMap& m) {
    const uint32_t wc_reg = regs.x;
    const uint32_t v      = mt.v();
    const uint32_t fam    = mt.family();
    if (v == 16u) {
        const uint32_t w0  = __shfl(wc_reg, static_cast<int>(m.j0_0));
        const uint32_t w1  = __shfl(wc_reg, static_cast<int>(m.j1_0));
        const uint32_t st  = fitq_align_msb_window(w0, w1, m.off0);
        const uint32_t A   = st * fq2_k0(static_cast<uint32_t>(m.j0_1));
        const uint32_t S   = (fam == 1u) ? (A - ((A >> 1) & 0x55555555u)) : A;
        const uint32_t sh0 = static_cast<uint32_t>(m.k_half) << 2;
        return make_uint2((S >> sh0) & 0x03030303u, (S >> (sh0 + 2u)) & 0x03030303u);
    }
    if (v == 8u) {
        const uint32_t w0 = __shfl(wc_reg, static_cast<int>(m.j0_0));
        const uint32_t w1 = __shfl(wc_reg, static_cast<int>(m.j1_0));
        const uint32_t st = fitq_align_msb_window(w0, w1, m.off0);
        const uint32_t ph = static_cast<uint32_t>(m.j0_1);
        const uint32_t A  = st * fq2_k0(ph);
        if (fam == 2u) return make_uint2(A & 0x0F0F0F0Fu, (A >> 4) & 0x0F0F0F0Fu);
        const uint32_t B = st * fq2_k1(ph);
        return make_uint2(fq2_q2_from_word(A), fq2_q2_from_word(B));
    }

    const uint32_t w0_0 = __shfl(wc_reg, static_cast<int>(m.j0_0));
    const uint32_t w1_0 = __shfl(wc_reg, static_cast<int>(m.j1_0));
    uint32_t x0 = fitq_align_msb_window(w0_0, w1_0, m.off0);
    if (mt.l_bits() == 24u) x0 >>= 8;

    const uint32_t w0_1 = __shfl(wc_reg, static_cast<int>(m.j0_1));
    const uint32_t w1_1 = __shfl(wc_reg, static_cast<int>(m.j1_1));
    uint32_t x1 = fitq_align_msb_window(w0_1, w1_1, m.off1);
    if (mt.l_bits() == 24u) x1 >>= 8;

    const uint32_t ph0 = static_cast<uint32_t>(m.k_half) << 1;
    const uint32_t ph1 = ph0 + 1u;
    uint32_t cv0 = 0u, cv1 = 0u;
    if (fam == 3u) {
        cv0 = fq2_q2_from_word(x0 * fq2_k0(ph0));
        cv1 = fq2_q2_from_word(x1 * fq2_k0(ph1));
    } else if (fam == 4u) {
        cv0 = fq2_q3_dev(x0, ph0);
        cv1 = fq2_q3_dev(x1, ph1);
    } else {
        cv0 = fq2_q4_dev(x0, ph0);
        cv1 = fq2_q4_dev(x1, ph1);
    }

    const uint32_t fb = mt.f_bits();
    if (fb == 0u) return make_uint2(cv0, cv1);

    const uint32_t wf_reg = regs.y;
    const uint32_t n      = static_cast<uint32_t>(m.n);
    const uint32_t k_half = static_cast<uint32_t>(m.k_half);
    uint32_t fv0 = 0u, fv1 = 0u;
    if (fb == 1u) {
        const uint32_t u  = __shfl(wf_reg, static_cast<int>(n >> 1));
        const uint32_t sh = ((n & 1u) << 2) | (k_half << 1);
        fv0 = (u >> sh) & 0x01010101u;
        fv1 = (u >> (sh + 1u)) & 0x01010101u;
    } else if (fb == 2u) {
        const uint32_t u = __shfl(wf_reg, static_cast<int>(n));
        if (k_half == 0u) {
            fv0 = u & 0x03030303u;
            fv1 = (u >> 2) & 0x03030303u;
        } else {
            fv0 = (u >> 4) & 0x03030303u;
            fv1 = (u >> 6) & 0x03030303u;
        }
    } else if (fb == 3u) {
        const uint32_t g        = n >> 1;
        const uint32_t u0       = __shfl(wf_reg, static_cast<int>(3u * g + 0u));
        const uint32_t u1       = __shfl(wf_reg, static_cast<int>(3u * g + 1u));
        const uint32_t u2       = __shfl(wf_reg, static_cast<int>(3u * g + 2u));
        const uint32_t pair_sel = ((n & 1u) << 1) | k_half;
        if (pair_sel == 0u) {
            fv0 = u0 & 0x07070707u;
            fv1 = (u0 >> 3) & 0x07070707u;
        } else if (pair_sel == 1u) {
            fv0 = u1 & 0x07070707u;
            fv1 = (u1 >> 3) & 0x07070707u;
        } else if (pair_sel == 2u) {
            fv0 = u2 & 0x07070707u;
            fv1 = (u2 >> 3) & 0x07070707u;
        } else {
            fv0 = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            fv1 = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
        }
    } else {
        const uint32_t u = __shfl(wf_reg, static_cast<int>((n << 1) + k_half));
        fv0 = u & 0x0F0F0F0Fu;
        fv1 = (u >> 4) & 0x0F0F0F0Fu;
    }
    return make_uint2(mt.sc_mul() * cv0 + mt.delta() * fv0,
                      mt.sc_mul() * cv1 + mt.delta() * fv1);
}

__device__ __forceinline__ void p32_hadamard_regs_strict(float& a0, float& a1, float& a2, float& a3,
                                                         uint32_t lane, uint32_t block) {
    if (block <= 1u) return;
    if (block >= 2u) {
        const float t0 = a0 + a1, t1 = a0 - a1;
        const float t2 = a2 + a3, t3 = a2 - a3;
        a0 = t0; a1 = t1; a2 = t2; a3 = t3;
    }
    if (block >= 4u) {
        const float t0 = a0 + a2, t2 = a0 - a2;
        const float t1 = a1 + a3, t3 = a1 - a3;
        a0 = t0; a1 = t1; a2 = t2; a3 = t3;
    }
    #pragma unroll
    for (uint32_t mask = 1u; mask <= 16u; mask <<= 1) {
        if (block >= (mask << 3)) {
            const bool  hi = (lane & mask) != 0u;
            const float b0 = __shfl_xor(a0, static_cast<int>(mask));
            const float b1 = __shfl_xor(a1, static_cast<int>(mask));
            const float b2 = __shfl_xor(a2, static_cast<int>(mask));
            const float b3 = __shfl_xor(a3, static_cast<int>(mask));
            a0 = hi ? (b0 - a0) : (a0 + b0);
            a1 = hi ? (b1 - a1) : (a1 + b1);
            a2 = hi ? (b2 - a2) : (a2 + b2);
            a3 = hi ? (b3 - a3) : (a3 + b3);
        }
    }
    const float inv_s = 1.0f / sqrtf(static_cast<float>(block));
    a0 *= inv_s;
    a1 *= inv_s;
    a2 *= inv_s;
    a3 *= inv_s;
}

__device__ __forceinline__ void p32_rot128_quant_b128_wave(uint16_t b0,
                                                           uint16_t b1,
                                                           uint16_t b2,
                                                           uint16_t b3,
                                                           const uint32_t* __restrict__ sign_in,
                                                           uint32_t nb,
                                                           uint32_t lane,
                                                           int8_t* __restrict__ a8_dst,
                                                           float* __restrict__ sc_dst,
                                                           float* __restrict__ wsuma_part_dst) {
    float v0 = bf2f(b0), v1 = bf2f(b1), v2 = bf2f(b2), v3 = bf2f(b3);
    const uint32_t sw = sign_in[nb * 4u + (lane >> 3)] >> ((lane & 7u) << 2);
    if (sw & 1u) v0 = -v0;
    if (sw & 2u) v1 = -v1;
    if (sw & 4u) v2 = -v2;
    if (sw & 8u) v3 = -v3;

    {
        const float t0 = v0 + v1, t1 = v0 - v1;
        const float t2 = v2 + v3, t3 = v2 - v3;
        v0 = t0; v1 = t1; v2 = t2; v3 = t3;
    }
    {
        const float t0 = v0 + v2, t2 = v0 - v2;
        const float t1 = v1 + v3, t3 = v1 - v3;
        v0 = t0; v1 = t1; v2 = t2; v3 = t3;
    }
    #pragma unroll
    for (uint32_t mask = 1u; mask <= 16u; mask <<= 1) {
        const bool  hi = (lane & mask) != 0u;
        const float r0 = __shfl_xor(v0, static_cast<int>(mask));
        const float r1 = __shfl_xor(v1, static_cast<int>(mask));
        const float r2 = __shfl_xor(v2, static_cast<int>(mask));
        const float r3 = __shfl_xor(v3, static_cast<int>(mask));
        v0 = hi ? (r0 - v0) : (v0 + r0);
        v1 = hi ? (r1 - v1) : (v1 + r1);
        v2 = hi ? (r2 - v2) : (v2 + r2);
        v3 = hi ? (r3 - v3) : (v3 + r3);
    }
    const float inv_s128 = 1.0f / sqrtf(128.0f);
    v0 *= inv_s128;
    v1 *= inv_s128;
    v2 *= inv_s128;
    v3 *= inv_s128;

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, 1e-8f);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, off));
    }

    const float s_inv = 127.0f / amax;
    const float sc    = amax / 127.0f;

    int32_t q0 = static_cast<int32_t>(rintf(v0 * s_inv));
    int32_t q1 = static_cast<int32_t>(rintf(v1 * s_inv));
    int32_t q2 = static_cast<int32_t>(rintf(v2 * s_inv));
    int32_t q3 = static_cast<int32_t>(rintf(v3 * s_inv));
    if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
    if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
    if (q2 > 127) q2 = 127; else if (q2 < -127) q2 = -127;
    if (q3 > 127) q3 = 127; else if (q3 < -127) q3 = -127;

    reinterpret_cast<uint32_t*>(a8_dst)[lane] = pack4_i8(q0, q1, q2, q3);

    int32_t lsum = q0 + q1 + q2 + q3;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_xor(lsum, off);
    }
    if (lane == 0u) {
        *sc_dst         = sc;
        *wsuma_part_dst = sc * static_cast<float>(lsum);
    }
}

// ============================================================================
// 3. Shared Expert Device Parameter PODs & Dot-Product Primitives
// ============================================================================

struct P32SharedGuDev {
    const uint16_t* x_bf16;
    const uint16_t* gate_inp;
    const void*     gate_payload;
    const float*    gate_srow_f32;
    const uint32_t* gate_osigns;
    float           gate_unit;
    const void*     up_payload;
    const float*    up_srow_f32;
    const uint32_t* up_osigns;
    float           up_unit;
    uint16_t*       mid_bf16;
    float*          sg_f32;
    uint32_t        meta; // [0]=gp8, [1..4]=gct, [5..12]=grot, [13]=up8, [14..17]=uct, [18..25]=urot, [26..29]=Is>>7
};

struct P32SharedDownDev {
    const uint16_t* mid_bf16;
    const float*    sg_f32;
    const void*     down_payload;
    const float*    down_srow_f32;
    const uint32_t* down_sign_in;
    const uint32_t* down_osigns;
    float           down_unit;
    uint32_t        meta; // [0]=dp8, [1..4]=dct, [5..12]=drot, [13..16]=Is>>7
};

// --- 3a. Routed `w13` 1-row SIMT over `[b_beg, b_end)` (2-deep NT prefetch) ---
template <int CT>
__device__ __forceinline__ void p32_w13_simt_dot_ct(const int8_t* __restrict__ s_a_base,
                                                    const float* __restrict__ s_sc,
                                                    const uint32_t* __restrict__ exp_base,
                                                    uint32_t ti_g,
                                                    uint32_t ti_u,
                                                    uint32_t nt_n,
                                                    uint32_t b_beg,
                                                    uint32_t b_end,
                                                    uint32_t a_k_base,
                                                    uint32_t lane,
                                                    uint32_t k_half,
                                                    float& fp32_g,
                                                    float& fp32_u) {
    if (b_beg >= b_end) return;
    const auto     lmap   = make_fitq2_tile_lane_map<CT>(lane);
    const uint32_t tj_beg = b_beg * 8u;
    const uint32_t tj_end = b_end * 8u;
    constexpr uint64_t kW = Fitq2Traits<CT>::kW;
    const uint64_t t_step = static_cast<uint64_t>(nt_n) * kW;
    const uint32_t* pg0   = exp_base + static_cast<uint64_t>(ti_g) * kW;
    const uint32_t* pu0   = exp_base + static_cast<uint64_t>(ti_u) * kW;

    uint2 rg0 = fetch_tile2_16x16_regs_nt<CT>(pg0 + static_cast<uint64_t>(tj_beg) * t_step, lane);
    uint2 ru0 = fetch_tile2_16x16_regs_nt<CT>(pu0 + static_cast<uint64_t>(tj_beg) * t_step, lane);
    uint2 rg1 = (tj_beg + 1u < tj_end)
              ? fetch_tile2_16x16_regs_nt<CT>(pg0 + static_cast<uint64_t>(tj_beg + 1u) * t_step, lane)
              : make_uint2(0u, 0u);
    uint2 ru1 = (tj_beg + 1u < tj_end)
              ? fetch_tile2_16x16_regs_nt<CT>(pu0 + static_cast<uint64_t>(tj_beg + 1u) * t_step, lane)
              : make_uint2(0u, 0u);

    #pragma unroll 1
    for (uint32_t b = b_beg; b < b_end; ++b) {
        int32_t acc_g = 0;
        int32_t acc_u = 0;
        const uint32_t tj0 = b * 8u;

        #pragma unroll 1
        for (uint32_t t = 0u; t < 8u; ++t) {
            const uint32_t tj  = tj0 + t;
            const uint32_t tjf = tj + 2u;
            uint2 rg_f = make_uint2(0u, 0u);
            uint2 ru_f = make_uint2(0u, 0u);
            if (tjf < tj_end) {
                const uint64_t off_f = static_cast<uint64_t>(tjf) * t_step;
                rg_f = fetch_tile2_16x16_regs_nt<CT>(pg0 + off_f, lane);
                ru_f = fetch_tile2_16x16_regs_nt<CT>(pu0 + off_f, lane);
            }
            const uint2 qg = unpack_tile2_16x16_regs<CT>(rg0, lmap);
            const uint2 qu = unpack_tile2_16x16_regs<CT>(ru0, lmap);
            rg0 = rg1; ru0 = ru1;
            rg1 = rg_f; ru1 = ru_f;

            const uint32_t col_off = (tj << 4) + (k_half << 3) - a_k_base;
            const uint2    a8      = *reinterpret_cast<const uint2*>(s_a_base + col_off);
            acc_g = fitq_sudot4(a8.x, qg.x, acc_g);
            acc_g = fitq_sudot4(a8.y, qg.y, acc_g);
            acc_u = fitq_sudot4(a8.x, qu.x, acc_u);
            acc_u = fitq_sudot4(a8.y, qu.y, acc_u);
        }

        const int32_t tot_g = acc_g + __shfl_xor(acc_g, 16);
        const int32_t tot_u = acc_u + __shfl_xor(acc_u, 16);
        const float   sc    = s_sc[b];
        fp32_g += sc * static_cast<float>(tot_g);
        fp32_u += sc * static_cast<float>(tot_u);
    }
}

__device__ __forceinline__ void p32_w13_simt_dot_rt(uint32_t ct,
                                                    const int8_t* __restrict__ s_a_base,
                                                    const float* __restrict__ s_sc,
                                                    const uint32_t* __restrict__ exp_base,
                                                    uint32_t ti_g,
                                                    uint32_t ti_u,
                                                    uint32_t nt_n,
                                                    uint32_t b_beg,
                                                    uint32_t b_end,
                                                    uint32_t a_k_base,
                                                    uint32_t lane,
                                                    uint32_t k_half,
                                                    float& fp32_g,
                                                    float& fp32_u) {
    if (b_beg >= b_end) return;
    const P32RtCodeMeta mt     = p32_rt_meta(ct);
    const P32RtLaneMap  lmap   = p32_rt_make_lane_map(mt, lane);
    const uint32_t      tj_beg = b_beg * 8u;
    const uint32_t      tj_end = b_end * 8u;
    const uint32_t      kW     = mt.w();
    const uint32_t      t_step = nt_n * kW;
    const uint32_t      u_off  = (ti_u - ti_g) * kW;
    const uint32_t*     pg0    = exp_base + static_cast<uint64_t>(ti_g) * kW;

    uint2 rg0 = p32_rt_fetch_tile<true>(pg0 + tj_beg * t_step, mt, lane);
    uint2 ru0 = p32_rt_fetch_tile<true>(pg0 + tj_beg * t_step + u_off, mt, lane);

    #pragma unroll 1
    for (uint32_t b = b_beg; b < b_end; ++b) {
        int32_t acc_g = 0;
        int32_t acc_u = 0;
        const uint32_t tj0 = b * 8u;
        #pragma unroll 1
        for (uint32_t t = 0u; t < 8u; ++t) {
            const uint32_t tj = tj0 + t;
            uint2 rg_n = make_uint2(0u, 0u);
            uint2 ru_n = make_uint2(0u, 0u);
            if (tj + 1u < tj_end) {
                const uint32_t off_n = (tj + 1u) * t_step;
                rg_n = p32_rt_fetch_tile<true>(pg0 + off_n, mt, lane);
                ru_n = p32_rt_fetch_tile<true>(pg0 + off_n + u_off, mt, lane);
            }
            const uint2 qg = p32_rt_unpack_tile(rg0, mt, lmap);
            const uint2 qu = p32_rt_unpack_tile(ru0, mt, lmap);
            rg0 = rg_n;
            ru0 = ru_n;

            const uint32_t col_off = (tj << 4) + (k_half << 3) - a_k_base;
            const uint2    a8      = *reinterpret_cast<const uint2*>(s_a_base + col_off);
            acc_g = fitq_sudot4(a8.x, qg.x, acc_g);
            acc_g = fitq_sudot4(a8.y, qg.y, acc_g);
            acc_u = fitq_sudot4(a8.x, qu.x, acc_u);
            acc_u = fitq_sudot4(a8.y, qu.y, acc_u);
        }
        const int32_t tot_g = acc_g + __shfl_xor(acc_g, 16);
        const int32_t tot_u = acc_u + __shfl_xor(acc_u, 16);
        const float   sc    = s_sc[b];
        fp32_g += sc * static_cast<float>(tot_g);
        fp32_u += sc * static_cast<float>(tot_u);
    }
}

template <bool kHotOnly>
__device__ __forceinline__ void p32_w13_simt_dot_dispatch(uint32_t ct,
                                                          const int8_t* __restrict__ s_a_base,
                                                          const float* __restrict__ s_sc,
                                                          const uint32_t* __restrict__ exp_base,
                                                          uint32_t ti_g,
                                                          uint32_t ti_u,
                                                          uint32_t nt_n,
                                                          uint32_t b_beg,
                                                          uint32_t b_end,
                                                          uint32_t a_k_base,
                                                          uint32_t lane,
                                                          uint32_t k_half,
                                                          float& fp32_g,
                                                          float& fp32_u) {
    if constexpr (!kHotOnly) {
        p32_w13_simt_dot_rt(ct, s_a_base, s_sc, exp_base, ti_g, ti_u, nt_n, b_beg, b_end, a_k_base, lane, k_half, fp32_g, fp32_u);
        return;
    }
    switch (ct) {
        case 7u:  p32_w13_simt_dot_ct<7>(s_a_base, s_sc, exp_base, ti_g, ti_u, nt_n, b_beg, b_end, a_k_base, lane, k_half, fp32_g, fp32_u); break;
        case 8u:  p32_w13_simt_dot_ct<8>(s_a_base, s_sc, exp_base, ti_g, ti_u, nt_n, b_beg, b_end, a_k_base, lane, k_half, fp32_g, fp32_u); break;
        case 9u:  p32_w13_simt_dot_ct<9>(s_a_base, s_sc, exp_base, ti_g, ti_u, nt_n, b_beg, b_end, a_k_base, lane, k_half, fp32_g, fp32_u); break;
        case 10u: p32_w13_simt_dot_ct<10>(s_a_base, s_sc, exp_base, ti_g, ti_u, nt_n, b_beg, b_end, a_k_base, lane, k_half, fp32_g, fp32_u); break;
        case 11u: p32_w13_simt_dot_ct<11>(s_a_base, s_sc, exp_base, ti_g, ti_u, nt_n, b_beg, b_end, a_k_base, lane, k_half, fp32_g, fp32_u); break;
        case 12u: p32_w13_simt_dot_ct<12>(s_a_base, s_sc, exp_base, ti_g, ti_u, nt_n, b_beg, b_end, a_k_base, lane, k_half, fp32_g, fp32_u); break;
        default: break;
    }
}

// --- 3b. Single-Matrix 1-Row SIMT Dot (2-deep NT prefetch) ---
template <int CT, bool kNT>
__device__ __forceinline__ float p32_single_dot_ct(const int8_t* __restrict__ s_a_base,
                                                   const float* __restrict__ s_sc,
                                                   const uint32_t* __restrict__ w_base,
                                                   uint32_t ti,
                                                   uint32_t nt_n,
                                                   uint32_t b_beg,
                                                   uint32_t b_end,
                                                   uint32_t a_k_base,
                                                   uint32_t lane,
                                                   uint32_t k_half) {
    if (b_beg >= b_end) return 0.0f;
    const auto     lmap   = make_fitq2_tile_lane_map<CT>(lane);
    const uint32_t tj_beg = b_beg * 8u;
    const uint32_t tj_end = b_end * 8u;
    constexpr uint64_t kW = Fitq2Traits<CT>::kW;
    const uint64_t t_step = static_cast<uint64_t>(nt_n) * kW;
    const uint32_t* pw0   = w_base + static_cast<uint64_t>(ti) * kW;

    auto fetch = [&](uint32_t tj) -> uint2 {
        const uint32_t* p = pw0 + static_cast<uint64_t>(tj) * t_step;
        if constexpr (kNT) return fetch_tile2_16x16_regs_nt<CT>(p, lane);
        else               return fetch_tile2_16x16_regs<CT>(p, lane);
    };

    uint2 rw0 = fetch(tj_beg);
    uint2 rw1 = (tj_beg + 1u < tj_end) ? fetch(tj_beg + 1u) : make_uint2(0u, 0u);
    float fp32_acc = 0.0f;

    #pragma unroll 1
    for (uint32_t b = b_beg; b < b_end; ++b) {
        int32_t acc = 0;
        const uint32_t tj0 = b * 8u;
        #pragma unroll 1
        for (uint32_t t = 0u; t < 8u; ++t) {
            const uint32_t tj  = tj0 + t;
            const uint32_t tjf = tj + 2u;
            uint2 rw_f = (tjf < tj_end) ? fetch(tjf) : make_uint2(0u, 0u);
            const uint2 q8 = unpack_tile2_16x16_regs<CT>(rw0, lmap);
            rw0 = rw1;
            rw1 = rw_f;
            const uint32_t col_off = (tj << 4) + (k_half << 3) - a_k_base;
            const uint2    a8      = *reinterpret_cast<const uint2*>(s_a_base + col_off);
            acc = fitq_sudot4(a8.x, q8.x, acc);
            acc = fitq_sudot4(a8.y, q8.y, acc);
        }
        const int32_t tot = acc + __shfl_xor(acc, 16);
        fp32_acc += s_sc[b] * static_cast<float>(tot);
    }
    return fp32_acc;
}

template <bool kNT>
__device__ __forceinline__ float p32_single_dot_rt(uint32_t ct,
                                                   const int8_t* __restrict__ s_a_base,
                                                   const float* __restrict__ s_sc,
                                                   const uint32_t* __restrict__ w_base,
                                                   uint32_t ti,
                                                   uint32_t nt_n,
                                                   uint32_t b_beg,
                                                   uint32_t b_end,
                                                   uint32_t a_k_base,
                                                   uint32_t lane,
                                                   uint32_t k_half) {
    if (b_beg >= b_end) return 0.0f;
    const P32RtCodeMeta mt     = p32_rt_meta(ct);
    const P32RtLaneMap  lmap   = p32_rt_make_lane_map(mt, lane);
    const uint32_t      tj_beg = b_beg * 8u;
    const uint32_t      tj_end = b_end * 8u;
    const uint64_t      kW     = mt.w();
    const uint64_t      t_step = static_cast<uint64_t>(nt_n) * kW;
    const uint32_t*     pw0    = w_base + static_cast<uint64_t>(ti) * kW;

    uint2 rw0 = p32_rt_fetch_tile<kNT>(pw0 + static_cast<uint64_t>(tj_beg) * t_step, mt, lane);
    float fp32_acc = 0.0f;

    #pragma unroll 1
    for (uint32_t b = b_beg; b < b_end; ++b) {
        int32_t acc = 0;
        const uint32_t tj0 = b * 8u;
        #pragma unroll 1
        for (uint32_t t = 0u; t < 8u; ++t) {
            const uint32_t tj   = tj0 + t;
            const uint2    rw_n = (tj + 1u < tj_end)
                                ? p32_rt_fetch_tile<kNT>(pw0 + static_cast<uint64_t>(tj + 1u) * t_step, mt, lane)
                                : make_uint2(0u, 0u);
            const uint2    q8   = p32_rt_unpack_tile(rw0, mt, lmap);
            rw0 = rw_n;
            const uint32_t col_off = (tj << 4) + (k_half << 3) - a_k_base;
            const uint2    a8      = *reinterpret_cast<const uint2*>(s_a_base + col_off);
            acc = fitq_sudot4(a8.x, q8.x, acc);
            acc = fitq_sudot4(a8.y, q8.y, acc);
        }
        const int32_t tot = acc + __shfl_xor(acc, 16);
        fp32_acc += s_sc[b] * static_cast<float>(tot);
    }
    return fp32_acc;
}

__device__ __forceinline__ float p32_single_dot_plain8(const int8_t* __restrict__ s_a_base,
                                                       const float* __restrict__ s_sc,
                                                       const uint8_t* __restrict__ w_u8,
                                                       uint32_t N,
                                                       uint32_t K,
                                                       uint32_t row_w,
                                                       uint32_t b_beg,
                                                       uint32_t b_end,
                                                       uint32_t a_k_base,
                                                       uint32_t lane,
                                                       uint32_t k_half) {
    float fp32_acc = 0.0f;
    #pragma unroll 1
    for (uint32_t b = b_beg; b < b_end; ++b) {
        int32_t acc = 0;
        const uint32_t tj0 = b * 8u;
        #pragma unroll 1
        for (uint32_t t = 0u; t < 8u; ++t) {
            const uint32_t tj      = tj0 + t;
            const uint2    q8      = load_plain8_tile_16x16_wave32(w_u8, N, K, row_w, tj << 4, lane);
            const uint32_t col_off = (tj << 4) + (k_half << 3) - a_k_base;
            const uint2    a8      = *reinterpret_cast<const uint2*>(s_a_base + col_off);
            acc = fitq_sudot4(a8.x, q8.x, acc);
            acc = fitq_sudot4(a8.y, q8.y, acc);
        }
        const int32_t tot = acc + __shfl_xor(acc, 16);
        fp32_acc += s_sc[b] * static_cast<float>(tot);
    }
    return fp32_acc;
}

template <bool kHotOnly>
__device__ __forceinline__ float p32_w2_dot_1row_dispatch(uint32_t ct,
                                                          const int8_t* __restrict__ s_a_base,
                                                          const float* __restrict__ s_sc,
                                                          const uint32_t* __restrict__ w_base,
                                                          uint32_t ti,
                                                          uint32_t nt_n,
                                                          uint32_t b_beg,
                                                          uint32_t b_end,
                                                          uint32_t lane,
                                                          uint32_t k_half) {
    switch (ct) {
        case 7u:  return p32_single_dot_ct<7, true>(s_a_base, s_sc, w_base, ti, nt_n, b_beg, b_end, 0u, lane, k_half);
        case 8u:  return p32_single_dot_ct<8, true>(s_a_base, s_sc, w_base, ti, nt_n, b_beg, b_end, 0u, lane, k_half);
        case 9u:  return p32_single_dot_ct<9, true>(s_a_base, s_sc, w_base, ti, nt_n, b_beg, b_end, 0u, lane, k_half);
        case 10u: return p32_single_dot_ct<10, true>(s_a_base, s_sc, w_base, ti, nt_n, b_beg, b_end, 0u, lane, k_half);
        case 11u: return p32_single_dot_ct<11, true>(s_a_base, s_sc, w_base, ti, nt_n, b_beg, b_end, 0u, lane, k_half);
        case 12u: return p32_single_dot_ct<12, true>(s_a_base, s_sc, w_base, ti, nt_n, b_beg, b_end, 0u, lane, k_half);
        default:
            if constexpr (!kHotOnly) {
                return p32_single_dot_rt<true>(ct, s_a_base, s_sc, w_base, ti, nt_n, b_beg, b_end, 0u, lane, k_half);
            }
            return 0.0f;
    }
}

__device__ __forceinline__ float p32_shared_dot_1row(uint32_t is_p8,
                                                     uint32_t ct,
                                                     const int8_t* __restrict__ s_a_base,
                                                     const float* __restrict__ s_sc,
                                                     const void* __restrict__ w_payload,
                                                     uint32_t N,
                                                     uint32_t K,
                                                     uint32_t row_w,
                                                     uint32_t b_beg,
                                                     uint32_t b_end,
                                                     uint32_t a_k_base,
                                                     uint32_t lane,
                                                     uint32_t k_half) {
    if (is_p8 != 0u) {
        return p32_single_dot_plain8(s_a_base, s_sc, static_cast<const uint8_t*>(w_payload),
                                     N, K, row_w, b_beg, b_end, a_k_base, lane, k_half);
    }
    const uint32_t* w32  = static_cast<const uint32_t*>(w_payload);
    const uint32_t  ti   = row_w >> 4;
    const uint32_t  nt_n = N >> 4;
    if (ct == 14u) return p32_single_dot_ct<14, true>(s_a_base, s_sc, w32, ti, nt_n, b_beg, b_end, a_k_base, lane, k_half);
    if (ct == 12u) return p32_single_dot_ct<12, true>(s_a_base, s_sc, w32, ti, nt_n, b_beg, b_end, a_k_base, lane, k_half);
    return p32_single_dot_rt<true>(ct, s_a_base, s_sc, w32, ti, nt_n, b_beg, b_end, a_k_base, lane, k_half);
}

// --- 3c. Single-Matrix Multi-Row (`2..8` rows) WMMA Dot reading LDS `a_lds[8][kAStride]` (2-deep NT weights!) ---
template <int CT, bool kPlain8, bool kRuntime, uint32_t kAStride>
__device__ __forceinline__ void p32_single_dot_wmma_lds_impl(uint32_t ct,
                                                             const int8_t (&s_a)[8][kAStride],
                                                             const float (&s_sc)[8][4],
                                                             const void* __restrict__ w_payload,
                                                             uint32_t rows,
                                                             uint32_t N,
                                                             uint32_t K,
                                                             uint32_t num_blks,
                                                             uint32_t row_w,
                                                             uint32_t lane,
                                                             uint32_t l_idx,
                                                             uint32_t k_half,
                                                             float& r0, float& r1, float& r2, float& r3,
                                                             float& r4, float& r5, float& r6, float& r7) {
    const uint32_t  nt_n   = N >> 4;
    const uint32_t  ti     = row_w >> 4;
    const uint32_t* w32    = static_cast<const uint32_t*>(w_payload);
    const uint8_t*  w8     = static_cast<const uint8_t*>(w_payload);
    const uint32_t  nt_k   = num_blks * 8u;

    [[maybe_unused]] P32RtCodeMeta        rt_mt{};
    [[maybe_unused]] P32RtLaneMap         rt_lm{};
    [[maybe_unused]] Fitq2TileLaneMap<CT> ct_lm{};
    [[maybe_unused]] uint32_t             kW     = 0u;
    [[maybe_unused]] uint32_t             t_step = 0u;
    [[maybe_unused]] const uint32_t*      pw0    = nullptr;
    if constexpr (!kPlain8) {
        (void)w8;
        if constexpr (kRuntime) {
            rt_mt = p32_rt_meta(ct);
            rt_lm = p32_rt_make_lane_map(rt_mt, lane);
            kW    = rt_mt.w();
        } else {
            (void)ct;
            ct_lm = make_fitq2_tile_lane_map<CT>(lane);
            kW    = Fitq2Traits<CT>::kW;
        }
        t_step = nt_n * kW;
        pw0    = w32 + static_cast<uint64_t>(ti) * kW;
    } else {
        (void)ct; (void)nt_n; (void)ti; (void)w32;
    }

    [[maybe_unused]] auto fetch_w = [&](uint32_t tj) -> uint2 {
        const uint32_t* p = pw0 + static_cast<uint64_t>(tj) * t_step;
        if constexpr (kRuntime) return p32_rt_fetch_tile<true>(p, rt_mt, lane);
        else                    return fetch_tile2_16x16_regs_nt<CT>(p, lane);
    };
    [[maybe_unused]] auto unpack_w = [&](uint2 regs) -> uint2 {
        if constexpr (kRuntime) return p32_rt_unpack_tile(regs, rt_mt, rt_lm);
        else                    return unpack_tile2_16x16_regs<CT>(regs, ct_lm);
    };

    const int8_t* a_lane_row = (l_idx < rows) ? (&s_a[l_idx][0] + (k_half << 3)) : nullptr;

    [[maybe_unused]] uint2 rw0 = make_uint2(0u, 0u);
    [[maybe_unused]] uint2 rw1 = make_uint2(0u, 0u);
    if constexpr (!kPlain8) {
        rw0 = fetch_w(0u);
        if (1u < nt_k) rw1 = fetch_w(1u);
    }

    #pragma unroll 1
    for (uint32_t b = 0u; b < num_blks; ++b) {
        v8i32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
        const uint32_t tj0 = b * 8u;
        #pragma unroll 1
        for (uint32_t t = 0u; t < 8u; ++t) {
            const uint32_t tj = tj0 + t;
            uint2 q8;
            if constexpr (kPlain8) {
                q8 = load_plain8_tile_16x16_wave32(w8, N, K, row_w, tj << 4, lane);
            } else {
                const uint32_t tjf  = tj + 2u;
                const uint2    rw_f = (tjf < nt_k) ? fetch_w(tjf) : make_uint2(0u, 0u);
                q8  = unpack_w(rw0);
                rw0 = rw1;
                rw1 = rw_f;
            }
            const uint2 a_frag = (a_lane_row != nullptr)
                ? *reinterpret_cast<const uint2*>(a_lane_row + (tj << 4))
                : make_uint2(0u, 0u);
            acc = fitq_wmma_i32_iu8(a_frag, q8, acc);
        }
        if (k_half == 0u) {
            r0 += s_sc[0][b] * static_cast<float>(acc[0]);
            if (rows > 1u) r1 += s_sc[1][b] * static_cast<float>(acc[1]);
            if (rows > 2u) r2 += s_sc[2][b] * static_cast<float>(acc[2]);
            if (rows > 3u) r3 += s_sc[3][b] * static_cast<float>(acc[3]);
            if (rows > 4u) r4 += s_sc[4][b] * static_cast<float>(acc[4]);
            if (rows > 5u) r5 += s_sc[5][b] * static_cast<float>(acc[5]);
            if (rows > 6u) r6 += s_sc[6][b] * static_cast<float>(acc[6]);
            if (rows > 7u) r7 += s_sc[7][b] * static_cast<float>(acc[7]);
        }
    }
}

template <bool kHotOnly>
__device__ __forceinline__ void p32_w2_wmma_rows8_dispatch(uint32_t ct,
                                                           const int8_t (&s_a)[8][256],
                                                           const float (&s_sc)[8][4],
                                                           const uint32_t* __restrict__ w_base,
                                                           uint32_t rows,
                                                           uint32_t H,
                                                           uint32_t row_w,
                                                           uint32_t lane,
                                                           uint32_t l_idx,
                                                           uint32_t k_half,
                                                           float& r0, float& r1, float& r2, float& r3,
                                                           float& r4, float& r5, float& r6, float& r7) {
    if constexpr (!kHotOnly) {
        p32_single_dot_wmma_lds_impl<10, false, true, 256u>(ct, s_a, s_sc, w_base, rows, H, 256u, 2u, row_w,
                                                            lane, l_idx, k_half, r0, r1, r2, r3, r4, r5, r6, r7);
        return;
    }
    switch (ct) {
        case 7u:  p32_single_dot_wmma_lds_impl<7,  false, false, 256u>(ct, s_a, s_sc, w_base, rows, H, 256u, 2u, row_w, lane, l_idx, k_half, r0, r1, r2, r3, r4, r5, r6, r7); break;
        case 8u:  p32_single_dot_wmma_lds_impl<8,  false, false, 256u>(ct, s_a, s_sc, w_base, rows, H, 256u, 2u, row_w, lane, l_idx, k_half, r0, r1, r2, r3, r4, r5, r6, r7); break;
        case 9u:  p32_single_dot_wmma_lds_impl<9,  false, false, 256u>(ct, s_a, s_sc, w_base, rows, H, 256u, 2u, row_w, lane, l_idx, k_half, r0, r1, r2, r3, r4, r5, r6, r7); break;
        case 10u: p32_single_dot_wmma_lds_impl<10, false, false, 256u>(ct, s_a, s_sc, w_base, rows, H, 256u, 2u, row_w, lane, l_idx, k_half, r0, r1, r2, r3, r4, r5, r6, r7); break;
        case 11u: p32_single_dot_wmma_lds_impl<11, false, false, 256u>(ct, s_a, s_sc, w_base, rows, H, 256u, 2u, row_w, lane, l_idx, k_half, r0, r1, r2, r3, r4, r5, r6, r7); break;
        case 12u: p32_single_dot_wmma_lds_impl<12, false, false, 256u>(ct, s_a, s_sc, w_base, rows, H, 256u, 2u, row_w, lane, l_idx, k_half, r0, r1, r2, r3, r4, r5, r6, r7); break;
        default: break;
    }
}

__device__ __forceinline__ void p32_shared_down_wmma_lds(uint32_t is_p8,
                                                         uint32_t ct,
                                                         const int8_t (&s_a)[8][512],
                                                         const float (&s_sc)[8][4],
                                                         const void* __restrict__ w_payload,
                                                         uint32_t T,
                                                         uint32_t H,
                                                         uint32_t Is,
                                                         uint32_t nb_is,
                                                         uint32_t row_w,
                                                         uint32_t lane,
                                                         uint32_t l_idx,
                                                         uint32_t k_half,
                                                         float& r0, float& r1, float& r2, float& r3,
                                                         float& r4, float& r5, float& r6, float& r7) {
    if (is_p8 != 0u) {
        p32_single_dot_wmma_lds_impl<14, true, false, 512u>(ct, s_a, s_sc, w_payload, T, H, Is, nb_is, row_w,
                                                            lane, l_idx, k_half, r0, r1, r2, r3, r4, r5, r6, r7);
    } else if (ct == 14u) {
        p32_single_dot_wmma_lds_impl<14, false, false, 512u>(ct, s_a, s_sc, w_payload, T, H, Is, nb_is, row_w,
                                                             lane, l_idx, k_half, r0, r1, r2, r3, r4, r5, r6, r7);
    } else if (ct == 12u) {
        p32_single_dot_wmma_lds_impl<12, false, false, 512u>(ct, s_a, s_sc, w_payload, T, H, Is, nb_is, row_w,
                                                             lane, l_idx, k_half, r0, r1, r2, r3, r4, r5, r6, r7);
    } else {
        p32_single_dot_wmma_lds_impl<14, false, true, 512u>(ct, s_a, s_sc, w_payload, T, H, Is, nb_is, row_w,
                                                            lane, l_idx, k_half, r0, r1, r2, r3, r4, r5, r6, r7);
    }
}

// ============================================================================
// 4. LEVER B: 1-Launch 64-CU `T <= 2` `w13 + SwiGLU + WHT-128 + A8 Quant`
//    (+ Co-Dispatched FITQ2 `shared_gu + sg`), Self-Resetting Counters, `g_inv = 0`
// ============================================================================
// Workspace layout inside `counter_ws` (`>= 2 MiB`, `w.fitq_splitk`):
//   [0,       256 KiB): `rt_part[P * 2][4][256]` (1 KiB per (pair, nb, split): 128 gate + 128 up)
//   [256 KiB, 288 KiB): `sh_part[T][nb_is][2][4][128]` (512 B per (t, nb, is_up, split))
//   [288 KiB, 289 KiB): `wsuma_part[P][2]` (8 B per pair)
//   [1536 KiB, ...   ): `counters`: `[0 .. 2*P)` routed_nb_cnt, `[2*P .. 3*P)` routed_pair_cnt,
//                       `[3*P .. 3*P + nb_is)` shared_nb_cnt (ALL zero-initialized, ALL self-reset to 0!)

inline constexpr uint64_t kP32W13RtPartOff    = 0ULL;
inline constexpr uint64_t kP32W13ShPartOff    = 256ULL << 10;
inline constexpr uint64_t kP32W13WsumaPartOff = 288ULL << 10;

struct W13T1Lds {
    union {
        alignas(16) int8_t a[1024]; // up to 8 block-128 blocks = 1024 B (H <= 4096)
        struct {
            float g[128]; // 512 B
            float u[128]; // 512 B
        } gu;
    } buf;
    float    sc[32];  // 128 B
    uint32_t is_last; // 4 B
};
static_assert(sizeof(W13T1Lds) <= 2048u, "W13T1Lds must stay <= 2 KiB");

struct P32W13T1Args {
    const int8_t*          a_i8;
    const float*           scale_blk_f32;
    const float*           wsuma_f32;
    const int32_t*         expert_ids;
    const float*           expert_wts;
    const uint32_t*        w13_slab;
    const Fitq2ExpertDesc* descs;
    const float*           w13_srow_f32;
    const uint32_t*        w13_osigns_u32;
    const uint32_t*        w2_sign_in_u32;
    uint16_t*              mid_bf16_tmp;
    int8_t*                mid_a8_out;
    float*                 mid_scale_blk_out;
    float*                 mid_wsuma_out;
    uint8_t*               counter_ws;
    uint32_t               cfg; // [0..3]=T, [4..8]=topk, [9..14]=H>>7, [15..22]=rot_out, [23..25]=act
    float                  gate_cap;
    float                  up_cap;
    P32SharedGuDev         sh_dev;
};

template <bool kHasShared, bool kHotOnly>
__global__ __launch_bounds__(256, 2)
void k_fitq2_p32_moe_w13_t1_1launch(P32W13T1Args a) {
    constexpr uint32_t kI  = 256u;
    constexpr uint32_t kN2 = 512u;
    const uint32_t T           = a.cfg & 15u;
    const uint32_t topk        = (a.cfg >> 4) & 31u;
    const uint32_t num_blks    = (a.cfg >> 9) & 63u;
    const uint32_t H           = num_blks << 7;
    const uint32_t P           = T * topk;
    const uint32_t routed_blks = P * 8u;
    const uint32_t bx          = blockIdx.x;
    const uint32_t tid         = threadIdx.x;
    const uint32_t wave        = tid >> 5;
    const uint32_t lane        = tid & 31u;
    const uint32_t l_idx       = lane & 15u;
    const uint32_t k_half      = lane >> 4;
    const uint32_t chunk       = (num_blks + 3u) >> 2;

    __shared__ W13T1Lds sl;

    // ---- Branch 1: Co-Dispatched FITQ 2.0 Shared Expert (`gate + up + silu` AND `sg`) ----
    if constexpr (kHasShared) {
        if (bx >= routed_blks) {
            const uint32_t sh_blk  = bx - routed_blks;
            const uint32_t meta    = a.sh_dev.meta;
            const uint32_t nb_is   = (meta >> 26) & 15u;
            const uint32_t sh_Is   = nb_is << 7;
            const uint32_t sh_half = nb_is * 4u;
            const uint32_t sh_blks = sh_half * 2u;

            if (sh_blk == sh_blks) {
                for (uint32_t t = wave; t < T; t += 8u) {
                    const uint16_t* xr = a.sh_dev.x_bf16 + static_cast<uint64_t>(t) * H;
                    float acc = 0.0f;
                    for (uint32_t c = lane * 8u; c < H; c += 256u) {
                        const uint4 wv = *reinterpret_cast<const uint4*>(a.sh_dev.gate_inp + c);
                        const uint4 xv = *reinterpret_cast<const uint4*>(xr + c);
                        acc += bf_dot8(wv, xv);
                    }
                    acc = wave32_sum(acc);
                    if (lane == 0u) a.sh_dev.sg_f32[t] = 1.0f / (1.0f + expf(-acc));
                }
                return;
            }
            if (sh_blk >= sh_blks) return; // stall-padding early exit

            const bool     is_up   = (sh_blk >= sh_half);
            const uint32_t sub_blk = is_up ? (sh_blk - sh_half) : sh_blk;
            const uint32_t split   = sub_blk & 3u;
            const uint32_t nb      = sub_blk >> 2;
            const uint32_t b_beg   = split * chunk;
            const uint32_t b_end   = p32_u32_min(num_blks, b_beg + chunk);
            const uint32_t k_beg   = b_beg * 128u;
            const uint32_t row0    = nb * 128u;
            const uint32_t row_w   = row0 + wave * 16u;
            const uint32_t loc     = wave * 16u + l_idx;
            const uint32_t n16     = (b_end > b_beg) ? ((b_end - b_beg) * 8u) : 0u;
            const uint32_t is_p8   = is_up ? ((meta >> 13) & 1u) : (meta & 1u);
            const uint32_t s_ct    = is_up ? ((meta >> 14) & 15u) : ((meta >> 1) & 15u);
            const void*    w_pay   = is_up ? a.sh_dev.up_payload : a.sh_dev.gate_payload;
            float* const   sh_part = reinterpret_cast<float*>(a.counter_ws + kP32W13ShPartOff);
            const uint32_t gu_sel  = is_up ? 1u : 0u;

            #pragma unroll 1
            for (uint32_t t = 0u; t < T; ++t) {
                if (tid < n16) {
                    reinterpret_cast<uint4*>(sl.buf.a)[tid] =
                        *reinterpret_cast<const uint4*>(a.a_i8 + static_cast<uint64_t>(t) * H + k_beg + (tid << 4));
                }
                if (tid < num_blks) {
                    sl.sc[tid] = a.scale_blk_f32[static_cast<uint64_t>(t) * num_blks + tid];
                }
                lds_barrier();

                const float fv = p32_shared_dot_1row(is_p8, s_ct, sl.buf.a, sl.sc, w_pay,
                                                     sh_Is, H, row_w, b_beg, b_end, k_beg, lane, k_half);
                if (k_half == 0u) {
                    const uint64_t off = ((((static_cast<uint64_t>(t) * nb_is + nb) * 2u + gu_sel) * 4u) + split) * 128u;
                    sh_part[off + loc] = fv;
                }
                if (t + 1u < T) lds_barrier();
            }

            p32_agent_release_fence();
            lds_barrier();
            if (tid == 0u) {
                uint32_t* const cnt  = reinterpret_cast<uint32_t*>(a.counter_ws + kFitqSplitkCounterOffset) + 3u * P + nb;
                const uint32_t  prev = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                const bool      last = (prev == 7u); // 4 gate splits + 4 up splits = 8 WGs
                if (last) __hip_atomic_store(cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                sl.is_last = last ? 1u : 0u;
            }
            lds_barrier();
            if (sl.is_last == 0u) return;

            const uint32_t g_p8   = meta & 1u;
            const uint32_t g_ct   = (meta >> 1) & 15u;
            const uint32_t g_rot  = (meta >> 5) & 255u;
            const uint32_t u_p8   = (meta >> 13) & 1u;
            const uint32_t u_ct   = (meta >> 14) & 15u;
            const uint32_t u_rot  = (meta >> 18) & 255u;
            const float    gc     = (g_p8 != 0u) ? 128.0f : fq2_centre_for_ct(g_ct);
            const float    uc     = (u_p8 != 0u) ? 128.0f : fq2_centre_for_ct(u_ct);
            const float    gu     = (g_p8 != 0u) ? 1.0f : a.sh_dev.gate_unit;
            const float    uu     = (u_p8 != 0u) ? 1.0f : a.sh_dev.up_unit;

            #pragma unroll 1
            for (uint32_t t = 0u; t < T; ++t) {
                if (tid < 128u) {
                    const uint64_t gb = (((static_cast<uint64_t>(t) * nb_is + nb) * 2u + 0u) * 4u) * 128u + tid;
                    const uint64_t ub = (((static_cast<uint64_t>(t) * nb_is + nb) * 2u + 1u) * 4u) * 128u + tid;
                    float sg = 0.0f, su = 0.0f;
                    #pragma unroll
                    for (uint32_t sp = 0u; sp < 4u; ++sp) {
                        sg += p32_atomic_load_f32_agent(sh_part + gb + sp * 128u);
                        su += p32_atomic_load_f32_agent(sh_part + ub + sp * 128u);
                    }
                    const float ws = a.wsuma_f32[t];
                    sl.buf.gu.g[tid] = (a.sh_dev.gate_srow_f32[row0 + tid] * gu) * (sg - gc * ws);
                    sl.buf.gu.u[tid] = (a.sh_dev.up_srow_f32[row0 + tid] * uu) * (su - uc * ws);
                }
                lds_barrier();

                if (wave == 0u)      wave32_hadamard_lds_128_strict(sl.buf.gu.g, lane, g_rot);
                else if (wave == 1u) wave32_hadamard_lds_128_strict(sl.buf.gu.u, lane, u_rot);
                lds_barrier();

                if (wave == 0u) {
                    const uint32_t col4 = lane * 4u;
                    const float4   g4   = *reinterpret_cast<const float4*>(sl.buf.gu.g + col4);
                    const float4   u4   = *reinterpret_cast<const float4*>(sl.buf.gu.u + col4);
                    float g0 = g4.x, g1 = g4.y, g2 = g4.z, g3 = g4.w;
                    float u0 = u4.x, u1 = u4.y, u2 = u4.z, u3 = u4.w;
                    if (g_rot > 1u && a.sh_dev.gate_osigns != nullptr) {
                        g0 *= fitq_sign_at(a.sh_dev.gate_osigns, row0 + col4 + 0u);
                        g1 *= fitq_sign_at(a.sh_dev.gate_osigns, row0 + col4 + 1u);
                        g2 *= fitq_sign_at(a.sh_dev.gate_osigns, row0 + col4 + 2u);
                        g3 *= fitq_sign_at(a.sh_dev.gate_osigns, row0 + col4 + 3u);
                    }
                    if (u_rot > 1u && a.sh_dev.up_osigns != nullptr) {
                        u0 *= fitq_sign_at(a.sh_dev.up_osigns, row0 + col4 + 0u);
                        u1 *= fitq_sign_at(a.sh_dev.up_osigns, row0 + col4 + 1u);
                        u2 *= fitq_sign_at(a.sh_dev.up_osigns, row0 + col4 + 2u);
                        u3 *= fitq_sign_at(a.sh_dev.up_osigns, row0 + col4 + 3u);
                    }
                    const uint32_t b0 = f2bf_rne((g0 / (1.0f + expf(-g0))) * u0);
                    const uint32_t b1 = f2bf_rne((g1 / (1.0f + expf(-g1))) * u1);
                    const uint32_t b2 = f2bf_rne((g2 / (1.0f + expf(-g2))) * u2);
                    const uint32_t b3 = f2bf_rne((g3 / (1.0f + expf(-g3))) * u3);
                    uint16_t* dst = a.sh_dev.mid_bf16 + static_cast<uint64_t>(t) * sh_Is + row0 + col4;
                    *reinterpret_cast<uint2*>(dst) = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
                }
                if (t + 1u < T) lds_barrier();
            }
            return;
        }
    } else {
        if (bx >= routed_blks) return;
    }

    // ---- Branch 2: Routed Expert 1-Launch Split-K (`P * 8` WGs = 64 WGs @ T=1, 128 @ T=2) ----
    const uint32_t split = bx & 3u;
    const uint32_t rem   = bx >> 2;
    const uint32_t nb    = rem & 1u;
    const uint32_t pair  = rem >> 1;

    const int32_t my_e = a.expert_ids[pair];
    if (my_e < 0) return;
    const uint32_t        e    = static_cast<uint32_t>(my_e);
    const Fitq2ExpertDesc desc = a.descs[e];
    const uint32_t        ct   = desc.code_type;
    if (ct >= kFitq2NumCodeTypes) return;

    const uint32_t r     = (topk == 8u) ? (pair >> 3) : (pair / topk);
    const uint32_t b_beg = split * chunk;
    const uint32_t b_end = p32_u32_min(num_blks, b_beg + chunk);
    const uint32_t k_beg = b_beg * 128u;
    const uint32_t n16   = (b_end > b_beg) ? ((b_end - b_beg) * 8u) : 0u;

    if (tid < n16) {
        reinterpret_cast<uint4*>(sl.buf.a)[tid] =
            *reinterpret_cast<const uint4*>(a.a_i8 + static_cast<uint64_t>(r) * H + k_beg + (tid << 4));
    }
    if (tid < num_blks) {
        sl.sc[tid] = a.scale_blk_f32[static_cast<uint64_t>(r) * num_blks + tid];
    }
    lds_barrier();

    const uint32_t row0  = nb * 128u;
    const uint32_t row_w = row0 + wave * 16u;
    const uint32_t loc   = wave * 16u + l_idx;
    const uint32_t ti_g  = row_w >> 4;
    const uint32_t ti_u  = (kI + row_w) >> 4;
    float          fp_g  = 0.0f;
    float          fp_u  = 0.0f;
    p32_w13_simt_dot_dispatch<kHotOnly>(ct, sl.buf.a, sl.sc, a.w13_slab + desc.payload_offset_u32,
                                        ti_g, ti_u, kN2 >> 4, b_beg, b_end, k_beg, lane, k_half, fp_g, fp_u);

    float* const   rt_part  = reinterpret_cast<float*>(a.counter_ws + kP32W13RtPartOff);
    const uint32_t grp_id   = pair * 2u + nb;
    const uint64_t grp_base = static_cast<uint64_t>(grp_id) * 4u * 256u;
    if (k_half == 0u) {
        const uint64_t off = grp_base + static_cast<uint64_t>(split) * 256u;
        rt_part[off + loc]        = fp_g;
        rt_part[off + 128u + loc] = fp_u;
    }

    uint32_t* const counters = reinterpret_cast<uint32_t*>(a.counter_ws + kFitqSplitkCounterOffset);
    p32_agent_release_fence();
    lds_barrier();
    if (tid == 0u) {
        uint32_t* const cnt  = counters + grp_id;
        const uint32_t  prev = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const bool      last = (prev == 3u);
        if (last) __hip_atomic_store(cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        sl.is_last = last ? 1u : 0u;
    }
    lds_barrier();
    if (sl.is_last == 0u) return;

    // Last split of `(pair, nb)`: canonical 4-split sum -> WHT-128 -> SwiGLU -> WHT-128 + A8 quant!
    const uint32_t rot_out = (a.cfg >> 15) & 255u;
    const uint32_t act     = (a.cfg >> 23) & 7u;
    const float*   sr_e    = a.w13_srow_f32 + static_cast<uint64_t>(e) * kN2;
    const float    centre  = fq2_centre_for_ct(ct);
    const float    ws      = a.wsuma_f32[r];
    if (tid < 128u) {
        float sum_g = 0.0f;
        float sum_u = 0.0f;
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint64_t off = grp_base + static_cast<uint64_t>(s) * 256u;
            sum_g += p32_atomic_load_f32_agent(rt_part + off + tid);
            sum_u += p32_atomic_load_f32_agent(rt_part + off + 128u + tid);
        }
        sl.buf.gu.g[tid] = (sr_e[row0 + tid] * desc.unit) * (sum_g - centre * ws);
        sl.buf.gu.u[tid] = (sr_e[kI + row0 + tid] * desc.unit) * (sum_u - centre * ws);
    }
    lds_barrier();

    if (wave == 0u)      wave32_hadamard_lds_128_strict(sl.buf.gu.g, lane, rot_out);
    else if (wave == 1u) wave32_hadamard_lds_128_strict(sl.buf.gu.u, lane, rot_out);
    lds_barrier();

    if (wave == 0u) {
        const float     wt   = a.expert_wts[pair];
        const uint32_t  col4 = lane * 4u;
        const uint32_t* os_e = (rot_out > 1u && a.w13_osigns_u32 != nullptr)
                             ? (a.w13_osigns_u32 + static_cast<uint64_t>(e) * (kN2 >> 5))
                             : nullptr;
        const uint32_t* sin_e = a.w2_sign_in_u32 + static_cast<uint64_t>(e) * (kI >> 5);
        const float4    g4    = *reinterpret_cast<const float4*>(sl.buf.gu.g + col4);
        const float4    u4    = *reinterpret_cast<const float4*>(sl.buf.gu.u + col4);
        float g0 = g4.x, g1 = g4.y, g2 = g4.z, g3 = g4.w;
        float u0 = u4.x, u1 = u4.y, u2 = u4.z, u3 = u4.w;
        if (os_e != nullptr) {
            g0 *= fitq_sign_at(os_e, row0 + col4 + 0u);
            g1 *= fitq_sign_at(os_e, row0 + col4 + 1u);
            g2 *= fitq_sign_at(os_e, row0 + col4 + 2u);
            g3 *= fitq_sign_at(os_e, row0 + col4 + 3u);
            u0 *= fitq_sign_at(os_e, kI + row0 + col4 + 0u);
            u1 *= fitq_sign_at(os_e, kI + row0 + col4 + 1u);
            u2 *= fitq_sign_at(os_e, kI + row0 + col4 + 2u);
            u3 *= fitq_sign_at(os_e, kI + row0 + col4 + 3u);
        }
        const uint16_t b0 = fitq_moe_act_bf16(g0, u0, wt, a.gate_cap, a.up_cap, act);
        const uint16_t b1 = fitq_moe_act_bf16(g1, u1, wt, a.gate_cap, a.up_cap, act);
        const uint16_t b2 = fitq_moe_act_bf16(g2, u2, wt, a.gate_cap, a.up_cap, act);
        const uint16_t b3 = fitq_moe_act_bf16(g3, u3, wt, a.gate_cap, a.up_cap, act);

        if (a.mid_bf16_tmp != nullptr) {
            uint16_t* md = a.mid_bf16_tmp + static_cast<uint64_t>(pair) * kI + row0 + col4;
            *reinterpret_cast<uint2*>(md) = make_uint2(
                static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16),
                static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16));
        }
        float* const ws_part = reinterpret_cast<float*>(a.counter_ws + kP32W13WsumaPartOff) + pair * 2u;
        p32_rot128_quant_b128_wave(b0, b1, b2, b3, sin_e, nb, lane,
                                   a.mid_a8_out + static_cast<uint64_t>(pair) * kI + row0,
                                   a.mid_scale_blk_out + static_cast<uint64_t>(pair) * 2u + nb,
                                   ws_part + nb);

        // Second half of `pair` combines `wsuma_part[0] + wsuma_part[1]` in exact canonical order!
        if (lane == 0u) {
            p32_agent_release_fence();
            uint32_t* const pcnt = counters + 2u * P + pair;
            const uint32_t  prev = __hip_atomic_fetch_add(pcnt, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            if (prev == 1u) {
                __hip_atomic_store(pcnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                const float w0 = p32_atomic_load_f32_agent(ws_part + 0u);
                const float w1 = p32_atomic_load_f32_agent(ws_part + 1u);
                a.mid_wsuma_out[pair] = w0 + w1;
            }
        }
    }
}

// ============================================================================
// 5. LEVER A: Expert-Deduplicated `w2` (`T in [1..8]`) + 1-Read WMMA `shared_down`
//    (ZERO atomics, 0-bit-diff vs `fitq2_p31_moe`, feeds directly into Lever C1!)
// ============================================================================

struct W2DedupLds {
    union {
        alignas(16) int8_t rt_a[8][256]; // 2,048 B: routed `mid_a8[slots[0..rows-1]]`
        alignas(16) int8_t sh_a[8][512]; // 4,096 B: shared `mid_bf16[0..T-1]` quantized
    } buf;
    float    y[8][128];      // 4,096 B: 8 rows x 128 cols
    float    sc[8][4];       // 128 B
    float    ws[8];          // 32 B
    float    sh_ws_part[8][4]; // 128 B
    uint32_t slots[8];       // 32 B
};
static_assert(sizeof(W2DedupLds) <= 9u * 1024u, "W2DedupLds must fit <= 9 KiB");

template <bool kHasShared, bool kHotOnly>
__global__ __launch_bounds__(256, 2)
void k_fitq2_p32_moe_w2_dedup_p1(const int8_t* __restrict__ mid_a8,
                                 const float* __restrict__ mid_scale_blk_f32,
                                 const float* __restrict__ mid_wsuma_f32,
                                 const int32_t* __restrict__ expert_ids,
                                 const uint32_t* __restrict__ w2_slab,
                                 const Fitq2ExpertDesc* __restrict__ descs,
                                 const float* __restrict__ w2_srow_f32,
                                 const uint32_t* __restrict__ w2_osigns_u32,
                                 uint16_t* __restrict__ y_pair_bf16,
                                 float* __restrict__ sh_down_f32,
                                 uint32_t T,
                                 uint32_t topk,
                                 uint32_t H,
                                 uint32_t rot_out,
                                 P32SharedDownDev sh_dev) {
    constexpr uint32_t kI = 256u;
    const uint32_t nb_h        = H >> 7;
    const uint32_t P           = T * topk;
    const uint32_t routed_blks = nb_h * P;
    const uint32_t bx          = blockIdx.x;
    const uint32_t tid         = threadIdx.x;
    const uint32_t wave        = tid >> 5;
    const uint32_t lane        = tid & 31u;
    const uint32_t l_idx       = lane & 15u;
    const uint32_t k_half      = lane >> 4;
    const uint32_t nt_n        = H >> 4;

    __shared__ W2DedupLds sl;

    // ---- Branch 1: Co-Dispatched Shared Down (`nb_h` WGs, reads `shared_down` ONCE for all T tokens!) ----
    if constexpr (kHasShared) {
        if (bx >= routed_blks) {
            const uint32_t nb = bx - routed_blks;
            if (nb >= nb_h) return;
            const uint32_t meta  = sh_dev.meta;
            const uint32_t is_p8 = meta & 1u;
            const uint32_t d_ct  = (meta >> 1) & 15u;
            const uint32_t d_rot = (meta >> 5) & 255u;
            const uint32_t nb_is = (meta >> 13) & 15u;
            const uint32_t sh_Is = nb_is << 7;
            const uint32_t row0  = nb * 128u;
            const uint32_t row_w = row0 + wave * 16u;
            const uint32_t loc   = wave * 16u + l_idx;

            // Parallel quantize of `sh_dev.mid_bf16[0..T-1]` across all 8 waves
            const uint32_t total_q = T * nb_is;
            for (uint32_t q = wave; q < total_q; q += 8u) {
                const uint32_t t = q / nb_is;
                const uint32_t b = q - t * nb_is;
                const uint16_t* mp = sh_dev.mid_bf16 + static_cast<uint64_t>(t) * sh_Is + b * 128u + lane * 4u;
                const uint2     v  = *reinterpret_cast<const uint2*>(mp);
                p32_rot128_quant_b128_wave(static_cast<uint16_t>(v.x & 0xFFFFu),
                                           static_cast<uint16_t>(v.x >> 16),
                                           static_cast<uint16_t>(v.y & 0xFFFFu),
                                           static_cast<uint16_t>(v.y >> 16),
                                           sh_dev.down_sign_in, b, lane,
                                           &sl.buf.sh_a[t][b * 128u], &sl.sc[t][b], &sl.sh_ws_part[t][b]);
            }
            lds_barrier();

            const float centre = (is_p8 != 0u) ? 128.0f : fq2_centre_for_ct(d_ct);
            const float unit   = (is_p8 != 0u) ? 1.0f : sh_dev.down_unit;
            const float sr_u   = sh_dev.down_srow_f32[row0 + loc] * unit;

            if (T == 1u) {
                const float acc = p32_shared_dot_1row(is_p8, d_ct, sl.buf.sh_a[0], sl.sc[0], sh_dev.down_payload,
                                                      H, sh_Is, row_w, 0u, nb_is, 0u, lane, k_half);
                if (k_half == 0u) {
                    float sh_ws = 0.0f;
                    for (uint32_t b = 0u; b < nb_is; ++b) sh_ws += sl.sh_ws_part[0][b];
                    sl.y[0][loc] = sr_u * (acc - centre * sh_ws);
                }
            } else {
                float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
                float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
                p32_shared_down_wmma_lds(is_p8, d_ct, sl.buf.sh_a, sl.sc, sh_dev.down_payload,
                                         T, H, sh_Is, nb_is, row_w, lane, l_idx, k_half,
                                         r0, r1, r2, r3, r4, r5, r6, r7);
                if (k_half == 0u) {
                    float ws_arr[8];
                    #pragma unroll
                    for (uint32_t t = 0u; t < 8u; ++t) {
                        float w = 0.0f;
                        if (t < T) {
                            for (uint32_t b = 0u; b < nb_is; ++b) w += sl.sh_ws_part[t][b];
                        }
                        ws_arr[t] = w;
                    }
                    sl.y[0][loc] = sr_u * (r0 - centre * ws_arr[0]);
                    if (T > 1u) sl.y[1][loc] = sr_u * (r1 - centre * ws_arr[1]);
                    if (T > 2u) sl.y[2][loc] = sr_u * (r2 - centre * ws_arr[2]);
                    if (T > 3u) sl.y[3][loc] = sr_u * (r3 - centre * ws_arr[3]);
                    if (T > 4u) sl.y[4][loc] = sr_u * (r4 - centre * ws_arr[4]);
                    if (T > 5u) sl.y[5][loc] = sr_u * (r5 - centre * ws_arr[5]);
                    if (T > 6u) sl.y[6][loc] = sr_u * (r6 - centre * ws_arr[6]);
                    if (T > 7u) sl.y[7][loc] = sr_u * (r7 - centre * ws_arr[7]);
                }
            }
            lds_barrier();

            if (wave < T) {
                const uint32_t t = wave;
                wave32_hadamard_lds_128_strict(sl.y[t], lane, d_rot);
                const uint32_t col4 = lane * 4u;
                const float4   v4   = *reinterpret_cast<const float4*>(sl.y[t] + col4);
                float v0 = v4.x, v1 = v4.y, v2 = v4.z, v3 = v4.w;
                if (d_rot > 1u && sh_dev.down_osigns != nullptr) {
                    v0 *= fitq_sign_at(sh_dev.down_osigns, row0 + col4 + 0u);
                    v1 *= fitq_sign_at(sh_dev.down_osigns, row0 + col4 + 1u);
                    v2 *= fitq_sign_at(sh_dev.down_osigns, row0 + col4 + 2u);
                    v3 *= fitq_sign_at(sh_dev.down_osigns, row0 + col4 + 3u);
                }
                float* dst = sh_down_f32 + static_cast<uint64_t>(t) * H + row0 + col4;
                *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
            }
            return;
        }
    } else {
        (void)sh_down_f32;
        (void)sh_dev;
        if (bx >= routed_blks) return;
    }

    // ---- Branch 2: Routed Expert `w2` with Zero-Barrier Wave32 `__ballot` Deduplication ----
    const uint32_t pair = bx / nb_h;
    const uint32_t nb   = bx - pair * nb_h;
    const uint32_t row0 = nb * 128u;

    const int32_t my_e = expert_ids[pair];
    if (my_e < 0) return;
    const uint32_t        e    = static_cast<uint32_t>(my_e);
    const Fitq2ExpertDesc desc = descs[e];
    const uint32_t        ct   = desc.code_type;
    if (ct >= kFitq2NumCodeTypes) return;

    uint64_t rem_mask = 0ULL;
    if (P <= 64u) {
        const uint32_t eq_lo = static_cast<uint32_t>(__ballot((lane < P && expert_ids[lane] == my_e) ? 1 : 0));
        const uint32_t eq_hi = static_cast<uint32_t>(__ballot(((lane + 32u) < P && expert_ids[lane + 32u] == my_e) ? 1 : 0));
        const uint64_t mask  = static_cast<uint64_t>(eq_lo) | (static_cast<uint64_t>(eq_hi) << 32);
        const uint32_t first = static_cast<uint32_t>(__builtin_ctzll(mask));
        if (first != pair) return; // block-uniform early exit: first occurrence owns all colliding rows of `my_e`!
        rem_mask = mask;
    } else {
        rem_mask = 1ULL;
    }

    const uint32_t  row_w     = row0 + wave * 16u;
    const uint32_t  ti        = nb * 8u + wave;
    const uint32_t  loc       = wave * 16u + l_idx;
    const uint32_t  os_stride = (H + 31u) >> 5;
    const uint32_t* w2_base   = w2_slab + desc.payload_offset_u32;
    const float     centre    = fq2_centre_for_ct(ct);
    const float     sr_u      = w2_srow_f32[static_cast<uint64_t>(e) * H + row0 + loc] * desc.unit;
    const uint32_t* os_e      = (rot_out > 1u && w2_osigns_u32 != nullptr)
                              ? (w2_osigns_u32 + static_cast<uint64_t>(e) * os_stride)
                              : nullptr;

    while (rem_mask != 0ULL) {
        uint32_t rows = 0u;
        if (P <= 64u) {
            uint64_t tmp = rem_mask;
            while (tmp != 0ULL && rows < 8u) {
                const uint32_t sl_idx = static_cast<uint32_t>(__builtin_ctzll(tmp));
                tmp &= (tmp - 1ULL);
                if (tid == 0u) {
                    sl.slots[rows] = sl_idx;
                    sl.ws[rows]    = mid_wsuma_f32[sl_idx];
                    sl.sc[rows][0] = mid_scale_blk_f32[static_cast<uint64_t>(sl_idx) * 2u + 0u];
                    sl.sc[rows][1] = mid_scale_blk_f32[static_cast<uint64_t>(sl_idx) * 2u + 1u];
                }
                ++rows;
            }
            rem_mask = tmp;
        } else {
            rows = 1u;
            if (tid == 0u) {
                sl.slots[0] = pair;
                sl.ws[0]    = mid_wsuma_f32[pair];
                sl.sc[0][0] = mid_scale_blk_f32[static_cast<uint64_t>(pair) * 2u + 0u];
                sl.sc[0][1] = mid_scale_blk_f32[static_cast<uint64_t>(pair) * 2u + 1u];
            }
            rem_mask = 0ULL;
        }
        lds_barrier();

        // Stage `rows` rows of `mid_a8` into LDS (`rows * 16 <= 128` uint4 loads).
        const uint32_t nv = rows * 16u;
        if (tid < nv) {
            const uint32_t j      = tid >> 4;
            const uint32_t c16    = (tid & 15u) << 4;
            const uint32_t sl_idx = sl.slots[j];
            *reinterpret_cast<uint4*>(&sl.buf.rt_a[j][c16]) =
                *reinterpret_cast<const uint4*>(mid_a8 + static_cast<uint64_t>(sl_idx) * kI + c16);
        }
        lds_barrier();

        if (rows == 1u) {
            const float acc = p32_w2_dot_1row_dispatch<kHotOnly>(ct, sl.buf.rt_a[0], sl.sc[0], w2_base,
                                                                 ti, nt_n, 0u, 2u, lane, k_half);
            if (k_half == 0u) sl.y[0][loc] = sr_u * (acc - centre * sl.ws[0]);
        } else {
            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
            float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
            p32_w2_wmma_rows8_dispatch<kHotOnly>(ct, sl.buf.rt_a, sl.sc, w2_base, rows, H, row_w,
                                                 lane, l_idx, k_half, r0, r1, r2, r3, r4, r5, r6, r7);
            if (k_half == 0u) {
                sl.y[0][loc] = sr_u * (r0 - centre * sl.ws[0]);
                sl.y[1][loc] = sr_u * (r1 - centre * sl.ws[1]);
                if (rows > 2u) sl.y[2][loc] = sr_u * (r2 - centre * sl.ws[2]);
                if (rows > 3u) sl.y[3][loc] = sr_u * (r3 - centre * sl.ws[3]);
                if (rows > 4u) sl.y[4][loc] = sr_u * (r4 - centre * sl.ws[4]);
                if (rows > 5u) sl.y[5][loc] = sr_u * (r5 - centre * sl.ws[5]);
                if (rows > 6u) sl.y[6][loc] = sr_u * (r6 - centre * sl.ws[6]);
                if (rows > 7u) sl.y[7][loc] = sr_u * (r7 - centre * sl.ws[7]);
            }
        }
        lds_barrier();

        // Parallel WHT-128 + out_signs + BF16 RNE across all `rows <= 8` waves!
        if (wave < rows) {
            const uint32_t j      = wave;
            const uint32_t sl_idx = sl.slots[j];
            wave32_hadamard_lds_128_strict(sl.y[j], lane, rot_out);
            const uint32_t col4 = lane * 4u;
            const float4   v4   = *reinterpret_cast<const float4*>(sl.y[j] + col4);
            float v0 = v4.x, v1 = v4.y, v2 = v4.z, v3 = v4.w;
            if (os_e != nullptr) {
                v0 *= fitq_sign_at(os_e, row0 + col4 + 0u);
                v1 *= fitq_sign_at(os_e, row0 + col4 + 1u);
                v2 *= fitq_sign_at(os_e, row0 + col4 + 2u);
                v3 *= fitq_sign_at(os_e, row0 + col4 + 3u);
            }
            const uint32_t b0 = f2bf_rne(v0);
            const uint32_t b1 = f2bf_rne(v1);
            const uint32_t b2 = f2bf_rne(v2);
            const uint32_t b3 = f2bf_rne(v3);
            uint16_t* dst = y_pair_bf16 + static_cast<uint64_t>(sl_idx) * H + row0 + col4;
            *reinterpret_cast<uint2*>(dst) = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
        }
        if (rem_mask != 0ULL) lds_barrier();
    }
}

// Vectorized 4-wide canonical L2-hot combine (`k = 0..topk-1`, `+ sg * shared_down` LAST).
template <bool kHasShared>
__global__ __launch_bounds__(256, 4)
void k_fitq2_p32_moe_w2_p2_sum_vec4(const uint16_t* __restrict__ y_pair_bf16,
                                    const float* __restrict__ sh_down_f32,
                                    const float* __restrict__ sg_f32,
                                    void* __restrict__ y_out,
                                    uint32_t out_is_f32,
                                    uint32_t T,
                                    uint32_t topk,
                                    uint32_t H) {
    const uint32_t c4 = (blockIdx.x * 256u + threadIdx.x) * 4u;
    const uint32_t t  = blockIdx.y;
    if (t >= T || c4 >= H) return;

    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    const uint64_t p0 = static_cast<uint64_t>(t) * topk;
    for (uint32_t k = 0u; k < topk; ++k) {
        const uint2 u = *reinterpret_cast<const uint2*>(y_pair_bf16 + (p0 + k) * H + c4);
        r0 += bf2f(static_cast<uint16_t>(u.x & 0xFFFFu));
        r1 += bf2f(static_cast<uint16_t>(u.x >> 16));
        r2 += bf2f(static_cast<uint16_t>(u.y & 0xFFFFu));
        r3 += bf2f(static_cast<uint16_t>(u.y >> 16));
    }
    const uint64_t o = static_cast<uint64_t>(t) * H + c4;
    if constexpr (kHasShared) {
        const float  sg = sg_f32[t];
        const float4 s4 = *reinterpret_cast<const float4*>(sh_down_f32 + o);
        r0 = r0 + sg * s4.x;
        r1 = r1 + sg * s4.y;
        r2 = r2 + sg * s4.z;
        r3 = r3 + sg * s4.w;
    } else {
        (void)sh_down_f32;
        (void)sg_f32;
    }
    if (out_is_f32 != 0u) {
        *reinterpret_cast<float4*>(static_cast<float*>(y_out) + o) = make_float4(r0, r1, r2, r3);
    } else {
        const uint32_t b0 = f2bf_rne(r0), b1 = f2bf_rne(r1);
        const uint32_t b2 = f2bf_rne(r2), b3 = f2bf_rne(r3);
        *reinterpret_cast<uint2*>(static_cast<uint16_t*>(y_out) + o) =
            make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
    }
}

// ============================================================================
// 6. LEVER C1: Fused `w2_p2_sum` + `P2P AllReduce + hc_write (+ zero-centered RMSNorm)`
//    on the `1wg` channel (`H == 2048, hc == 4, T in [1..8]`, 0-bit-diff!)
// ============================================================================

struct P32W2P2PNormParams {
    const uint16_t* y_pair_bf16;
    const float*    sh_down_f32;
    const float*    sg_f32;
    uint16_t*       h;
    const float*    inj;
    const uint16_t* norm_w;
    float*          hn;
    uint32_t*       done;
    uint8_t*        peer_recv;
    const uint8_t*  local_recv;
    uint64_t*       peer_flags;
    uint64_t*       local_flags;
    uint64_t*       seq;
    uint32_t*       err;
    uint64_t        slot_bytes;
    uint64_t        spin_limit;
    uint32_t        spin_sleep;
    float           eps;
    uint32_t        rank;
    uint32_t        num_tokens;
    uint32_t        topk;
    const uint8_t*  warm0;
    uint64_t        warm0_lines;
    const uint8_t*  warm1;
    uint64_t        warm1_lines;
};

template <bool kHasShared, bool kRoundBf16, bool kWireBf16, uint32_t kWgPerTok>
__global__ __launch_bounds__(256, 2)
void k_fitq2_p32_w2_p2p_hc_write_norm(P32W2P2PNormParams p) {
    static_assert(kWgPerTok == 1u || kWgPerTok == 2u, "w2_p2p_hc_write_norm: G = 1 or 2");
    constexpr uint32_t kSpw   = 4u / kWgPerTok; // 4 or 2 streams per WG
    constexpr uint32_t kWaves = 8u;
    __shared__ uint4    s_h[kSpw * 256u]; // 16 KiB (G=1) or 8 KiB (G=2)
    __shared__ float    s_rms[kSpw * kWaves];
    __shared__ uint32_t s_ok;

    if (blockIdx.x >= p.num_tokens * kWgPerTok) {
        p32_l2_warm(p.warm0, p.warm0_lines, p.warm1, p.warm1_lines,
                    blockIdx.x - p.num_tokens * kWgPerTok, threadIdx.x, 256u);
        return;
    }

    const uint32_t idx    = blockIdx.x;
    const uint32_t t      = idx / kWgPerTok;
    const uint32_t s0     = (idx % kWgPerTok) * kSpw;
    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t wave   = tid >> 5;
    const uint64_t epoch  = p.seq[idx] + 1u;
    const uint64_t parity = epoch & 1u;

    // 0. Optional done[] zeroing (first, before any possible spin timeout)
    if (p.done != nullptr && idx == 0u && tid < 64u) p.done[tid] = 0u;

    // 1. Canonical L2-hot `w2_p2_sum` in registers (`k = 0..topk-1`, `+ sg * sh_down` LAST)
    float rt[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint64_t p0 = static_cast<uint64_t>(t) * p.topk;
    for (uint32_t k = 0u; k < p.topk; ++k) {
        const uint4 u = *reinterpret_cast<const uint4*>(p.y_pair_bf16 + (p0 + k) * 2048u + tid * 8u);
        rt[0] += p32_bf16_to_f32(u.x);
        rt[1] += p32_bf16_to_f32(u.x >> 16);
        rt[2] += p32_bf16_to_f32(u.y);
        rt[3] += p32_bf16_to_f32(u.y >> 16);
        rt[4] += p32_bf16_to_f32(u.z);
        rt[5] += p32_bf16_to_f32(u.z >> 16);
        rt[6] += p32_bf16_to_f32(u.w);
        rt[7] += p32_bf16_to_f32(u.w >> 16);
    }
    if constexpr (kHasShared) {
        const float   sg = p.sg_f32[t];
        const float*  sp = p.sh_down_f32 + static_cast<uint64_t>(t) * 2048u + tid * 8u;
        const float4  s0v = *reinterpret_cast<const float4*>(sp);
        const float4  s1v = *reinterpret_cast<const float4*>(sp + 4u);
        rt[0] = rt[0] + sg * s0v.x;
        rt[1] = rt[1] + sg * s0v.y;
        rt[2] = rt[2] + sg * s0v.z;
        rt[3] = rt[3] + sg * s0v.w;
        rt[4] = rt[4] + sg * s1v.x;
        rt[5] = rt[5] + sg * s1v.y;
        rt[6] = rt[6] + sg * s1v.z;
        rt[7] = rt[7] + sg * s1v.w;
    }

    // 1b. Push local partial directly from registers -> peer 1wg recv[parity][idx]
    const uint4 l0 = make_uint4(__float_as_uint(rt[0]), __float_as_uint(rt[1]),
                                __float_as_uint(rt[2]), __float_as_uint(rt[3]));
    const uint4 l1 = make_uint4(__float_as_uint(rt[4]), __float_as_uint(rt[5]),
                                __float_as_uint(rt[6]), __float_as_uint(rt[7]));
    uint4* const dst = reinterpret_cast<uint4*>(p.peer_recv + parity * p.slot_bytes +
                                                static_cast<uint64_t>(idx) * k_p2p::kP2P1wgTokenBytes);
    [[maybe_unused]] uint4 lx = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (kWireBf16) {
        lx       = p32_pack_f32x8_to_bf16(l0, l1);
        dst[tid] = lx;
    } else {
        dst[2u * tid]      = l0;
        dst[2u * tid + 1u] = l1;
    }

    // 2. SYSTEM release + LDS-only barrier
    p32_release_system_then_lds_barrier();

    // 2b. Waves 1..7 prefetch h & norm_w while thread 0 signals + polls peer flag
    uint4* const       hrow = reinterpret_cast<uint4*>(p.h + static_cast<uint64_t>(t) * 8192u) +
                              static_cast<uint64_t>(s0) * 256u + tid;
    const uint4* const nwp  = reinterpret_cast<const uint4*>(p.norm_w) + static_cast<uint64_t>(s0) * 256u + tid;
    const bool         pre  = (wave != 0u);
    uint4 hpre[kSpw];
    uint4 nwpre[kSpw];
    #pragma unroll
    for (uint32_t s = 0u; s < kSpw; ++s) {
        hpre[s]  = make_uint4(0u, 0u, 0u, 0u);
        nwpre[s] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (pre) {
        #pragma unroll
        for (uint32_t s = 0u; s < kSpw; ++s) {
            hpre[s]  = hrow[s * 256u];
            nwpre[s] = nwp[s * 256u];
        }
        #pragma unroll
        for (uint32_t s = 0u; s < kSpw; ++s) {
            p32_pin_u4(hpre[s]);
            p32_pin_u4(nwpre[s]);
        }
    }

    // 3 & 4. Signal peer + advance seq1wg[idx] + thread 0 polls local flag
    uint64_t* const lflag = p.local_flags + (parity * k_p2p::kP2P1wgMaxIndices + idx) * k_p2p::kP2PFlagStrideU64;
    if (tid == 0u) {
        uint64_t* const pflag = p.peer_flags + (parity * k_p2p::kP2P1wgMaxIndices + idx) * k_p2p::kP2PFlagStrideU64;
        __hip_atomic_store(pflag, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        p.seq[idx] = epoch;
        s_ok = p32_spin_flag(lflag, epoch, p.spin_limit, p.spin_sleep, p.err) ? 1u : 0u;
    }
    lds_barrier();
    if (s_ok == 0u) return;
    p32_acquire_observed_flag(lflag, epoch, wave);

    // 5. Fixed-order FP32 reduction (`x_rank0 + x_rank1` [+ 1x BF16 RNE])
    const bool   r0    = (p.rank == 0u);
    const uint4* recvl = reinterpret_cast<const uint4*>(p.local_recv + parity * p.slot_bytes +
                                                        static_cast<uint64_t>(idx) * k_p2p::kP2P1wgTokenBytes);
    float y[8];
    if constexpr (kWireBf16) {
        const uint4 up   = recvl[tid];
        const uint32_t lw[4] = {lx.x, lx.y, lx.z, lx.w};
        const uint32_t pw[4] = {up.x, up.y, up.z, up.w};
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float la = p32_bf16_to_f32(lw[j]);
            const float lb = p32_bf16_to_f32(lw[j] >> 16);
            const float pa = p32_bf16_to_f32(pw[j]);
            const float pb = p32_bf16_to_f32(pw[j] >> 16);
            float va = (r0 ? la : pa) + (r0 ? pa : la);
            float vb = (r0 ? lb : pb) + (r0 ? pb : lb);
            if constexpr (kRoundBf16) {
                va = p32_bf16_to_f32(p32_f32_to_bf16_rne(va));
                vb = p32_bf16_to_f32(p32_f32_to_bf16_rne(vb));
            }
            y[2u * j + 0u] = va;
            y[2u * j + 1u] = vb;
        }
    } else {
        const uint4 p0u = recvl[2u * tid];
        const uint4 p1u = recvl[2u * tid + 1u];
        const float pf[8] = {
            __uint_as_float(p0u.x), __uint_as_float(p0u.y), __uint_as_float(p0u.z), __uint_as_float(p0u.w),
            __uint_as_float(p1u.x), __uint_as_float(p1u.y), __uint_as_float(p1u.z), __uint_as_float(p1u.w),
        };
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            float v = (r0 ? rt[j] : pf[j]) + (r0 ? pf[j] : rt[j]);
            if constexpr (kRoundBf16) v = p32_bf16_to_f32(p32_f32_to_bf16_rne(v));
            y[j] = v;
        }
    }

    // 6. h' = bf16(h + inj[t, s] * y) -> h, LDS
    float g[kSpw];
    if constexpr (kSpw == 4u) {
        const float4 g4 = *reinterpret_cast<const float4*>(p.inj + static_cast<uint64_t>(t) * 4u);
        g[0] = g4.x; g[1] = g4.y; g[2] = g4.z; g[3] = g4.w;
    } else {
        const float2 g2 = *reinterpret_cast<const float2*>(p.inj + static_cast<uint64_t>(t) * 4u + s0);
        g[0] = g2.x; g[1] = g2.y;
    }
    if (!pre) {
        #pragma unroll
        for (uint32_t s = 0u; s < kSpw; ++s) hpre[s] = hrow[s * 256u];
    }
    #pragma unroll
    for (uint32_t s = 0u; s < kSpw; ++s) {
        hpre[s] = p32_hc_update_bf16x8(hpre[s], g[s], y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
    }
    #pragma unroll
    for (uint32_t s = 0u; s < kSpw; ++s) {
        hrow[s * 256u]      = hpre[s];
        s_h[s * 256u + tid] = hpre[s];
    }
    lds_barrier();

    // 7. Exact `k_rmsnorm<256>` sum-of-squares order per stream
    const uint16_t* const hs = reinterpret_cast<const uint16_t*>(&s_h[0]);
    float ss[kSpw];
    #pragma unroll
    for (uint32_t s = 0u; s < kSpw; ++s) {
        float a = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const float v = p32_bf16_to_f32(hs[s * 2048u + k * 256u + tid]);
            a             = fmaf(v, v, a);
        }
        ss[s] = p32_wave32_sum(a);
    }
    if (lane == 0u) {
        #pragma unroll
        for (uint32_t s = 0u; s < kSpw; ++s) s_rms[s * kWaves + wave] = ss[s];
    }
    lds_barrier();

    // 8. hn = (h' * inv_rms_s) * (1 + norm_w[s]) -> F32
    if (!pre) {
        #pragma unroll
        for (uint32_t s = 0u; s < kSpw; ++s) nwpre[s] = nwp[s * 256u];
    }
    float* const hnrw = p.hn + static_cast<uint64_t>(t) * 8192u + static_cast<uint64_t>(s0) * 2048u + tid * 8u;
    #pragma unroll
    for (uint32_t s = 0u; s < kSpw; ++s) {
        float sum = s_rms[s * kWaves];
        #pragma unroll
        for (uint32_t w = 1u; w < kWaves; ++w) sum += s_rms[s * kWaves + w];
        const float inv_r = 1.0f / sqrtf(sum / 2048.0f + p.eps);
        float4 x0, x1;
        p32_hn8(hpre[s], nwpre[s], inv_r, x0, x1);
        float* const xp                     = hnrw + s * 2048u;
        *reinterpret_cast<float4*>(xp)      = x0;
        *reinterpret_cast<float4*>(xp + 4u) = x1;
    }
}

// Final-layer (no next RMSNorm) twin on the `1wg` channel (`G = 1`, `grid = T`).
template <bool kHasShared, bool kRoundBf16, bool kWireBf16>
__global__ __launch_bounds__(256, 2)
void k_fitq2_p32_w2_p2p_hc_write(P32W2P2PNormParams p) {
    __shared__ uint32_t s_ok;

    const uint32_t t      = blockIdx.x;
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint64_t epoch  = p.seq[t] + 1u;
    const uint64_t parity = epoch & 1u;

    float rt[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint64_t p0 = static_cast<uint64_t>(t) * p.topk;
    for (uint32_t k = 0u; k < p.topk; ++k) {
        const uint4 u = *reinterpret_cast<const uint4*>(p.y_pair_bf16 + (p0 + k) * 2048u + tid * 8u);
        rt[0] += p32_bf16_to_f32(u.x);
        rt[1] += p32_bf16_to_f32(u.x >> 16);
        rt[2] += p32_bf16_to_f32(u.y);
        rt[3] += p32_bf16_to_f32(u.y >> 16);
        rt[4] += p32_bf16_to_f32(u.z);
        rt[5] += p32_bf16_to_f32(u.z >> 16);
        rt[6] += p32_bf16_to_f32(u.w);
        rt[7] += p32_bf16_to_f32(u.w >> 16);
    }
    if constexpr (kHasShared) {
        const float  sg  = p.sg_f32[t];
        const float* sp  = p.sh_down_f32 + static_cast<uint64_t>(t) * 2048u + tid * 8u;
        const float4 s0v = *reinterpret_cast<const float4*>(sp);
        const float4 s1v = *reinterpret_cast<const float4*>(sp + 4u);
        rt[0] = rt[0] + sg * s0v.x;
        rt[1] = rt[1] + sg * s0v.y;
        rt[2] = rt[2] + sg * s0v.z;
        rt[3] = rt[3] + sg * s0v.w;
        rt[4] = rt[4] + sg * s1v.x;
        rt[5] = rt[5] + sg * s1v.y;
        rt[6] = rt[6] + sg * s1v.z;
        rt[7] = rt[7] + sg * s1v.w;
    }

    const uint4 l0 = make_uint4(__float_as_uint(rt[0]), __float_as_uint(rt[1]),
                                __float_as_uint(rt[2]), __float_as_uint(rt[3]));
    const uint4 l1 = make_uint4(__float_as_uint(rt[4]), __float_as_uint(rt[5]),
                                __float_as_uint(rt[6]), __float_as_uint(rt[7]));
    uint4* const dst = reinterpret_cast<uint4*>(p.peer_recv + parity * p.slot_bytes +
                                                static_cast<uint64_t>(t) * k_p2p::kP2P1wgTokenBytes);
    [[maybe_unused]] uint4 lx = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (kWireBf16) {
        lx       = p32_pack_f32x8_to_bf16(l0, l1);
        dst[tid] = lx;
    } else {
        dst[2u * tid]      = l0;
        dst[2u * tid + 1u] = l1;
    }

    p32_release_system_then_lds_barrier();

    uint64_t* const lflag = p.local_flags + (parity * k_p2p::kP2P1wgMaxIndices + t) * k_p2p::kP2PFlagStrideU64;
    if (tid == 0u) {
        uint64_t* const pflag = p.peer_flags + (parity * k_p2p::kP2P1wgMaxIndices + t) * k_p2p::kP2PFlagStrideU64;
        __hip_atomic_store(pflag, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        p.seq[t] = epoch;
        s_ok = p32_spin_flag(lflag, epoch, p.spin_limit, p.spin_sleep, p.err) ? 1u : 0u;
    }
    lds_barrier();
    if (s_ok == 0u) return;
    p32_acquire_observed_flag(lflag, epoch, wave);

    const bool   r0    = (p.rank == 0u);
    const uint4* recvl = reinterpret_cast<const uint4*>(p.local_recv + parity * p.slot_bytes +
                                                        static_cast<uint64_t>(t) * k_p2p::kP2P1wgTokenBytes);
    float y[8];
    if constexpr (kWireBf16) {
        const uint4    up    = recvl[tid];
        const uint32_t lw[4] = {lx.x, lx.y, lx.z, lx.w};
        const uint32_t pw[4] = {up.x, up.y, up.z, up.w};
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float la = p32_bf16_to_f32(lw[j]);
            const float lb = p32_bf16_to_f32(lw[j] >> 16);
            const float pa = p32_bf16_to_f32(pw[j]);
            const float pb = p32_bf16_to_f32(pw[j] >> 16);
            float va = (r0 ? la : pa) + (r0 ? pa : la);
            float vb = (r0 ? lb : pb) + (r0 ? pb : lb);
            if constexpr (kRoundBf16) {
                va = p32_bf16_to_f32(p32_f32_to_bf16_rne(va));
                vb = p32_bf16_to_f32(p32_f32_to_bf16_rne(vb));
            }
            y[2u * j + 0u] = va;
            y[2u * j + 1u] = vb;
        }
    } else {
        const uint4 p0u = recvl[2u * tid];
        const uint4 p1u = recvl[2u * tid + 1u];
        const float pf[8] = {
            __uint_as_float(p0u.x), __uint_as_float(p0u.y), __uint_as_float(p0u.z), __uint_as_float(p0u.w),
            __uint_as_float(p1u.x), __uint_as_float(p1u.y), __uint_as_float(p1u.z), __uint_as_float(p1u.w),
        };
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            float v = (r0 ? rt[j] : pf[j]) + (r0 ? pf[j] : rt[j]);
            if constexpr (kRoundBf16) v = p32_bf16_to_f32(p32_f32_to_bf16_rne(v));
            y[j] = v;
        }
    }

    const float4 g4   = *reinterpret_cast<const float4*>(p.inj + static_cast<uint64_t>(t) * 4u);
    uint4* const hrow = reinterpret_cast<uint4*>(p.h + static_cast<uint64_t>(t) * 8192u) + tid;
    hrow[0u]   = p32_hc_update_bf16x8(hrow[0u],   g4.x, y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
    hrow[256u] = p32_hc_update_bf16x8(hrow[256u], g4.y, y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
    hrow[512u] = p32_hc_update_bf16x8(hrow[512u], g4.z, y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
    hrow[768u] = p32_hc_update_bf16x8(hrow[768u], g4.w, y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
}

// ============================================================================
// 7. LEVER C2: Fused FITQ 2.0 Dense Decode (`gdn_out` / `gqa_o_proj`, `N == 2048`)
//    + `P2P AllReduce + hc_write + zero-centered RMSNorm` in ONE 16-WG Launch!
// ============================================================================
// - Grid: `16` WGs (+ optional `kP2PL2WarmBlocks = 64` trailing warm-up blocks), Block: `512` threads
//   (`kNW = 4, kKW = 4, kTPW = 2, BN = 128` -> exact `fitq2_p31_dense` compute geometry!).
// - Deadlock safety: 16 WGs <= 64 CUs on R9700 (4x headroom); WG `nb` (`0..15`) owns independent `1wg` channel
//   index `nb` (`seq1wg[nb]`, `flags bank 1 [parity][nb]`, `recv 1wg [parity][nb]`, 8 KiB capacity >= 4 KiB
//   for T <= 8 F32 wire!). WG `nb` NEVER waits on any sibling WG!
// - Arrival counter at `counter_ws + kFitqSplitkCounterOffset` packs `[count:16 | timeout:16]`: every WG
//   (including timed-out WGs!) increments it, and the 16th WG resets it to 0 unconditionally and (if zero timeouts)
//   computes exact `k_rmsnorm<256>` -> `hn` in 1-wave-per-stream register order!

struct P32DenseP2PParams {
    const int8_t*   a_i8;
    const float*    scale_blk_f32;
    const float*    wsuma_f32;
    const void*     w_payload;
    const float*    s_row_f32;
    const uint32_t* out_signs_u32;
    uint16_t*       h;
    const float*    inj;
    const uint16_t* norm_w;
    float*          hn;
    uint32_t*       done;
    uint8_t*        peer_recv;
    const uint8_t*  local_recv;
    uint64_t*       peer_flags;
    uint64_t*       local_flags;
    uint64_t*       seq;
    uint32_t*       err;
    uint32_t*       norm_counter;
    uint64_t        slot_bytes;
    uint64_t        spin_limit;
    uint32_t        spin_sleep;
    float           unit;
    float           eps;
    uint32_t        rank;
    uint32_t        M;
    uint32_t        K;
    uint32_t        rot_out;
    uint32_t        b_a8;
    uint32_t        ct;
    uint32_t        flags; // bit 0 = round_bf16, bit 1 = wire_bf16
    const uint8_t*  warm0;
    uint64_t        warm0_lines;
    const uint8_t*  warm1;
    uint64_t        warm1_lines;
};

template <bool IS_PLAIN8>
struct P32DenseABStage;

template <>
struct P32DenseABStage<false> {
    uint2 a[2];
    uint2 b[2][2];
};

template <>
struct P32DenseABStage<true> {
    uint4 a[2];
    uint4 b[2][2];
};

template <bool IS_PLAIN8>
struct P32DenseBStage;

template <>
struct P32DenseBStage<false> {
    uint2 b[2][2];
};

template <>
struct P32DenseBStage<true> {
    uint4 b[2][2];
};

template <int CT, bool IS_PLAIN8, bool kRuntime, int kMode>
__global__ __launch_bounds__(512, 1)
void k_fitq2_p32_dense_p2p_dec(P32DenseP2PParams p) {
    constexpr uint32_t kNW      = 4u;
    constexpr uint32_t kKW      = 4u;
    constexpr uint32_t kTPW     = 2u;
    constexpr uint32_t BN       = 128u;
    constexpr uint32_t kStride  = BN + 4u; // 132
    constexpr uint32_t kMaxRows = (kMode == 0) ? 1u : ((kMode == 1) ? 4u : 8u);
    constexpr uint32_t kYRows   = (kMode == 0) ? 1u : 8u;
    constexpr uint32_t kN       = 2048u;

    struct DenseP2PLds {
        alignas(16) float red[kKW * kMaxRows * kStride];
        alignas(16) float yloc[kYRows][128];
        uint32_t          ok;
        uint32_t          last_run_norm;
    };
    __shared__ DenseP2PLds sh;

    if (blockIdx.x >= 16u) {
        p32_l2_warm(p.warm0, p.warm0_lines, p.warm1, p.warm1_lines,
                    blockIdx.x - 16u, threadIdx.x, 512u);
        return;
    }

    const uint32_t nb       = blockIdx.x; // 0..15 (128-col output tile AND 1wg channel index!)
    const uint32_t n0       = nb * BN;
    const uint32_t tid      = threadIdx.x;
    const uint32_t wave     = tid >> 5;   // 0..15
    const uint32_t lane     = tid & 31u;
    const uint32_t l_idx    = lane & 15u;
    const uint32_t k_half   = lane >> 4;
    const uint32_t ng       = wave % kNW;
    const uint32_t kw       = wave / kNW;
    const uint32_t tc_beg   = n0 + ng * (16u * kTPW);
    const uint32_t M        = (kMode == 0) ? 1u : p.M;
    const uint32_t K        = p.K;
    const uint32_t b_a8     = p.b_a8;
    const uint32_t num_blks = K / b_a8;
    const uint32_t tiles_per_blk  = b_a8 >> 4;
    const uint32_t stages_per_blk = IS_PLAIN8 ? (b_a8 >> 6) : (tiles_per_blk >> 1);
    const bool     round_bf16     = (p.flags & 1u) != 0u;
    const bool     wire_bf16      = (p.flags & 2u) != 0u;

    const uint64_t epoch  = p.seq[nb] + 1u;
    const uint64_t parity = epoch & 1u;

    // 0. Zero optional done_buf first (before any spin timeout)
    if (p.done != nullptr && nb == 0u && tid < 64u) p.done[tid] = 0u;

    // ---- Phase 1: Dense Decode Compute (Exact `fitq2_p31_dense` Order) + Direct P2P Push ----
    [[maybe_unused]] P32RtCodeMeta        rt_mt{};
    [[maybe_unused]] P32RtLaneMap         rt_lm{};
    [[maybe_unused]] Fitq2TileLaneMap<CT> ct_lm{};
    [[maybe_unused]] uint32_t             kW          = 0u;
    [[maybe_unused]] uint64_t             tile_stride = 0u;
    [[maybe_unused]] const uint32_t*      streams     = static_cast<const uint32_t*>(p.w_payload);
    [[maybe_unused]] const uint8_t*       p8_u8       = static_cast<const uint8_t*>(p.w_payload);
    if constexpr (!IS_PLAIN8) {
        if constexpr (kRuntime) {
            rt_mt = p32_rt_meta(p.ct);
            rt_lm = p32_rt_make_lane_map(rt_mt, lane);
            kW    = rt_mt.w();
        } else {
            ct_lm = make_fitq2_tile_lane_map<CT>(lane);
            kW    = Fitq2Traits<CT>::kW;
        }
        tile_stride = static_cast<uint64_t>(kN >> 4) * kW;
    }

    uint64_t woff[kTPW];
    #pragma unroll
    for (uint32_t t = 0u; t < kTPW; ++t) {
        const uint32_t tc0 = tc_beg + 16u * t;
        if constexpr (IS_PLAIN8) {
            woff[t] = static_cast<uint64_t>(tc0 + l_idx) * K + (k_half << 5);
        } else {
            woff[t] = static_cast<uint64_t>(tc0 >> 4) * kW;
        }
    }

    [[maybe_unused]] auto fetch_w_tile = [&](const uint32_t* ptr) -> uint2 {
        if constexpr (kRuntime) return p32_rt_fetch_tile<true>(ptr, rt_mt, lane);
        else                    return fetch_tile2_16x16_regs_nt<CT>(ptr, lane);
    };
    [[maybe_unused]] auto unpack_w_tile = [&](uint2 regs) -> uint2 {
        if constexpr (kRuntime) return p32_rt_unpack_tile(regs, rt_mt, rt_lm);
        else                    return unpack_tile2_16x16_regs<CT>(regs, ct_lm);
    };

    const float kCentre  = IS_PLAIN8 ? 128.0f : (kRuntime ? fq2_centre_for_ct(p.ct) : Fitq2Traits<CT>::kCentre);
    const float eff_unit = IS_PLAIN8 ? 1.0f : p.unit;
    uint8_t* const peer_nb_base = p.peer_recv + parity * p.slot_bytes +
                                  static_cast<uint64_t>(nb) * k_p2p::kP2P1wgTokenBytes;

    // Shared epilogue: reduces `r_cnt` rows from `sh.red`, runs strict WHT + out_signs, saves to `sh.yloc`,
    // AND pushes directly to `peer_nb_base` (coalesced posted writes)!
    auto epilogue_and_push = [&](uint32_t m_base, uint32_t r_cnt) {
        if (wave < r_cnt) {
            const uint32_t r_loc = wave;
            const uint32_t m_idx = m_base + r_loc;
            const uint32_t c_loc = lane * 4u;
            const uint32_t g0    = n0 + c_loc;

            float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (uint32_t s = 0u; s < kKW; ++s) {
                const float4 t4 = *reinterpret_cast<const float4*>(
                    &sh.red[(s * kMaxRows + r_loc) * kStride + c_loc]);
                sum[0] += t4.x;
                sum[1] += t4.y;
                sum[2] += t4.z;
                sum[3] += t4.w;
            }
            const float4 s4   = *reinterpret_cast<const float4*>(p.s_row_f32 + g0);
            const float  bias = kCentre * p.wsuma_f32[m_idx];
            float a0 = (s4.x * eff_unit) * (sum[0] - bias);
            float a1 = (s4.y * eff_unit) * (sum[1] - bias);
            float a2 = (s4.z * eff_unit) * (sum[2] - bias);
            float a3 = (s4.w * eff_unit) * (sum[3] - bias);

            p32_hadamard_regs_strict(a0, a1, a2, a3, lane, p.rot_out);
            if (p.rot_out > 1u && p.out_signs_u32 != nullptr) {
                a0 *= fitq_sign_at(p.out_signs_u32, g0 + 0u);
                a1 *= fitq_sign_at(p.out_signs_u32, g0 + 1u);
                a2 *= fitq_sign_at(p.out_signs_u32, g0 + 2u);
                a3 *= fitq_sign_at(p.out_signs_u32, g0 + 3u);
            }

            if (wire_bf16) {
                const uint32_t b0 = p32_f32_to_bf16_rne(a0);
                const uint32_t b1 = p32_f32_to_bf16_rne(a1);
                const uint32_t b2 = p32_f32_to_bf16_rne(a2);
                const uint32_t b3 = p32_f32_to_bf16_rne(a3);
                uint2* dst2 = reinterpret_cast<uint2*>(peer_nb_base + static_cast<uint64_t>(m_idx) * 256u);
                dst2[lane]  = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
                *reinterpret_cast<float4*>(&sh.yloc[m_idx][c_loc]) =
                    make_float4(p32_bf16_to_f32(b0), p32_bf16_to_f32(b1),
                                p32_bf16_to_f32(b2), p32_bf16_to_f32(b3));
            } else {
                const float4 fv = make_float4(a0, a1, a2, a3);
                float4* dst4    = reinterpret_cast<float4*>(peer_nb_base + static_cast<uint64_t>(m_idx) * 512u);
                dst4[lane]      = fv;
                *reinterpret_cast<float4*>(&sh.yloc[m_idx][c_loc]) = fv;
            }
        }
    };

    if constexpr (kMode == 0) {
        using Stage = P32DenseABStage<IS_PLAIN8>;
        auto load_stage = [&](uint32_t b, uint32_t st) -> Stage {
            Stage s{};
            if constexpr (IS_PLAIN8) {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                s.a[0] = z; s.a[1] = z;
                #pragma unroll
                for (uint32_t t = 0u; t < kTPW; ++t) { s.b[t][0] = z; s.b[t][1] = z; }
                if (b < num_blks) {
                    const uint64_t k_off = static_cast<uint64_t>(b) * b_a8 + (static_cast<uint64_t>(st) << 6);
                    const int8_t*  ap    = p.a_i8 + k_off + (k_half << 5);
                    s.a[0] = p32_ld_u4(ap);
                    s.a[1] = p32_ld_u4(ap + 16u);
                    #pragma unroll
                    for (uint32_t t = 0u; t < kTPW; ++t) {
                        const uint8_t* wp = p8_u8 + woff[t] + k_off;
                        s.b[t][0] = p32_ld_u4_nt(wp);
                        s.b[t][1] = p32_ld_u4_nt(wp + 16u);
                    }
                }
            } else {
                const uint2 z = make_uint2(0u, 0u);
                s.a[0] = z; s.a[1] = z;
                #pragma unroll
                for (uint32_t t = 0u; t < kTPW; ++t) { s.b[t][0] = z; s.b[t][1] = z; }
                if (b < num_blks) {
                    const uint32_t tj0 = b * tiles_per_blk + (st << 1);
                    const int8_t*  ap  = p.a_i8 + (static_cast<uint64_t>(tj0) << 4) + (k_half << 3);
                    s.a[0] = *reinterpret_cast<const uint2*>(ap);
                    s.a[1] = *reinterpret_cast<const uint2*>(ap + 16u);
                    #pragma unroll
                    for (uint32_t t = 0u; t < kTPW; ++t) {
                        const uint32_t* base = streams + woff[t];
                        s.b[t][0] = fetch_w_tile(base + static_cast<uint64_t>(tj0) * tile_stride);
                        s.b[t][1] = fetch_w_tile(base + static_cast<uint64_t>(tj0 + 1u) * tile_stride);
                    }
                }
            }
            return s;
        };

        float acc_f32[kTPW] = {0.0f, 0.0f};
        if (kw < num_blks) {
            Stage cur = load_stage(kw, 0u);
            #pragma unroll 1
            for (uint32_t b = kw; b < num_blks; b += kKW) {
                int32_t acc_i32[kTPW] = {0, 0};
                #pragma unroll 1
                for (uint32_t st = 0u; st < stages_per_blk; ++st) {
                    const bool     same_blk = (st + 1u < stages_per_blk);
                    const uint32_t next_b   = same_blk ? b : (b + kKW);
                    const uint32_t next_st  = same_blk ? (st + 1u) : 0u;
                    const Stage    nxt      = load_stage(next_b, next_st);
                    if constexpr (IS_PLAIN8) {
                        #pragma unroll
                        for (uint32_t t = 0u; t < kTPW; ++t) {
                            acc_i32[t] = p32_sudot16(cur.a[0], cur.b[t][0], acc_i32[t]);
                            acc_i32[t] = p32_sudot16(cur.a[1], cur.b[t][1], acc_i32[t]);
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t k = 0u; k < 2u; ++k) {
                            #pragma unroll
                            for (uint32_t t = 0u; t < kTPW; ++t) {
                                const uint2 q8 = unpack_w_tile(cur.b[t][k]);
                                acc_i32[t] = fitq_sudot4(cur.a[k].x, q8.x, acc_i32[t]);
                                acc_i32[t] = fitq_sudot4(cur.a[k].y, q8.y, acc_i32[t]);
                            }
                        }
                    }
                    cur = nxt;
                }
                const float sc = p.scale_blk_f32[b];
                #pragma unroll
                for (uint32_t t = 0u; t < kTPW; ++t) {
                    const int32_t tot = acc_i32[t] + __shfl_xor(acc_i32[t], 16);
                    acc_f32[t] += sc * static_cast<float>(tot);
                }
            }
        }
        if (k_half == 0u) {
            float* slice = &sh.red[kw * kStride + ng * 32u + l_idx];
            slice[0u]  = acc_f32[0];
            slice[16u] = acc_f32[1];
        }
        lds_barrier();
        epilogue_and_push(0u, 1u);
    } else if constexpr (kMode == 1) {
        using BStage = P32DenseBStage<IS_PLAIN8>;
        auto load_b = [&](uint32_t b, uint32_t st) -> BStage {
            BStage s{};
            if constexpr (IS_PLAIN8) {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll
                for (uint32_t t = 0u; t < kTPW; ++t) { s.b[t][0] = z; s.b[t][1] = z; }
                if (b < num_blks) {
                    const uint64_t k_off = static_cast<uint64_t>(b) * b_a8 + (static_cast<uint64_t>(st) << 6);
                    #pragma unroll
                    for (uint32_t t = 0u; t < kTPW; ++t) {
                        const uint8_t* wp = p8_u8 + woff[t] + k_off;
                        s.b[t][0] = p32_ld_u4_nt(wp);
                        s.b[t][1] = p32_ld_u4_nt(wp + 16u);
                    }
                }
            } else {
                const uint2 z = make_uint2(0u, 0u);
                #pragma unroll
                for (uint32_t t = 0u; t < kTPW; ++t) { s.b[t][0] = z; s.b[t][1] = z; }
                if (b < num_blks) {
                    const uint32_t tj0 = b * tiles_per_blk + (st << 1);
                    #pragma unroll
                    for (uint32_t t = 0u; t < kTPW; ++t) {
                        const uint32_t* base = streams + woff[t];
                        s.b[t][0] = fetch_w_tile(base + static_cast<uint64_t>(tj0) * tile_stride);
                        s.b[t][1] = fetch_w_tile(base + static_cast<uint64_t>(tj0 + 1u) * tile_stride);
                    }
                }
            }
            return s;
        };

        #pragma unroll 1
        for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
            const uint32_t mr = p32_u32_min(4u, M - m0);
            float acc_f32[kTPW][4];
            #pragma unroll
            for (uint32_t t = 0u; t < kTPW; ++t) {
                #pragma unroll
                for (uint32_t dm = 0u; dm < 4u; ++dm) acc_f32[t][dm] = 0.0f;
            }
            if (kw < num_blks) {
                BStage cur = load_b(kw, 0u);
                #pragma unroll 1
                for (uint32_t b = kw; b < num_blks; b += kKW) {
                    int32_t acc_i32[kTPW][4];
                    #pragma unroll
                    for (uint32_t t = 0u; t < kTPW; ++t) {
                        #pragma unroll
                        for (uint32_t dm = 0u; dm < 4u; ++dm) acc_i32[t][dm] = 0;
                    }
                    #pragma unroll 1
                    for (uint32_t st = 0u; st < stages_per_blk; ++st) {
                        const bool     same_blk = (st + 1u < stages_per_blk);
                        const uint32_t next_b   = same_blk ? b : (b + kKW);
                        const uint32_t next_st  = same_blk ? (st + 1u) : 0u;
                        const BStage   nxt      = load_b(next_b, next_st);
                        if constexpr (IS_PLAIN8) {
                            const uint64_t k_off = static_cast<uint64_t>(b) * b_a8 + (static_cast<uint64_t>(st) << 6) +
                                                   (k_half << 5);
                            #pragma unroll
                            for (uint32_t dm = 0u; dm < 4u; ++dm) {
                                if (dm < mr) {
                                    const int8_t* ap = p.a_i8 + static_cast<uint64_t>(m0 + dm) * K + k_off;
                                    const uint4   a0 = p32_ld_u4(ap);
                                    const uint4   a1 = p32_ld_u4(ap + 16u);
                                    #pragma unroll
                                    for (uint32_t t = 0u; t < kTPW; ++t) {
                                        acc_i32[t][dm] = p32_sudot16(a0, cur.b[t][0], acc_i32[t][dm]);
                                        acc_i32[t][dm] = p32_sudot16(a1, cur.b[t][1], acc_i32[t][dm]);
                                    }
                                }
                            }
                        } else {
                            const uint32_t tj0 = b * tiles_per_blk + (st << 1);
                            auto run_k = [&](uint32_t k, uint2 bt0, uint2 bt1) {
                                const uint64_t col_off = (static_cast<uint64_t>(tj0 + k) << 4) + (k_half << 3);
                                const uint2 am0 = (0u < mr) ? *reinterpret_cast<const uint2*>(p.a_i8 + static_cast<uint64_t>(m0 + 0u) * K + col_off) : make_uint2(0u, 0u);
                                const uint2 am1 = (1u < mr) ? *reinterpret_cast<const uint2*>(p.a_i8 + static_cast<uint64_t>(m0 + 1u) * K + col_off) : make_uint2(0u, 0u);
                                const uint2 am2 = (2u < mr) ? *reinterpret_cast<const uint2*>(p.a_i8 + static_cast<uint64_t>(m0 + 2u) * K + col_off) : make_uint2(0u, 0u);
                                const uint2 am3 = (3u < mr) ? *reinterpret_cast<const uint2*>(p.a_i8 + static_cast<uint64_t>(m0 + 3u) * K + col_off) : make_uint2(0u, 0u);
                                {
                                    const uint2 q8 = unpack_w_tile(bt0);
                                    if (0u < mr) { acc_i32[0][0] = fitq_sudot4(am0.x, q8.x, acc_i32[0][0]); acc_i32[0][0] = fitq_sudot4(am0.y, q8.y, acc_i32[0][0]); }
                                    if (1u < mr) { acc_i32[0][1] = fitq_sudot4(am1.x, q8.x, acc_i32[0][1]); acc_i32[0][1] = fitq_sudot4(am1.y, q8.y, acc_i32[0][1]); }
                                    if (2u < mr) { acc_i32[0][2] = fitq_sudot4(am2.x, q8.x, acc_i32[0][2]); acc_i32[0][2] = fitq_sudot4(am2.y, q8.y, acc_i32[0][2]); }
                                    if (3u < mr) { acc_i32[0][3] = fitq_sudot4(am3.x, q8.x, acc_i32[0][3]); acc_i32[0][3] = fitq_sudot4(am3.y, q8.y, acc_i32[0][3]); }
                                }
                                {
                                    const uint2 q8 = unpack_w_tile(bt1);
                                    if (0u < mr) { acc_i32[1][0] = fitq_sudot4(am0.x, q8.x, acc_i32[1][0]); acc_i32[1][0] = fitq_sudot4(am0.y, q8.y, acc_i32[1][0]); }
                                    if (1u < mr) { acc_i32[1][1] = fitq_sudot4(am1.x, q8.x, acc_i32[1][1]); acc_i32[1][1] = fitq_sudot4(am1.y, q8.y, acc_i32[1][1]); }
                                    if (2u < mr) { acc_i32[1][2] = fitq_sudot4(am2.x, q8.x, acc_i32[1][2]); acc_i32[1][2] = fitq_sudot4(am2.y, q8.y, acc_i32[1][2]); }
                                    if (3u < mr) { acc_i32[1][3] = fitq_sudot4(am3.x, q8.x, acc_i32[1][3]); acc_i32[1][3] = fitq_sudot4(am3.y, q8.y, acc_i32[1][3]); }
                                }
                            };
                            if constexpr (kRuntime) {
                                #pragma unroll 1
                                for (uint32_t k = 0u; k < 2u; ++k) {
                                    run_k(k, (k == 0u) ? cur.b[0][0] : cur.b[0][1],
                                             (k == 0u) ? cur.b[1][0] : cur.b[1][1]);
                                }
                            } else {
                                run_k(0u, cur.b[0][0], cur.b[1][0]);
                                run_k(1u, cur.b[0][1], cur.b[1][1]);
                            }
                        }
                        cur = nxt;
                    }
                    #pragma unroll
                    for (uint32_t dm = 0u; dm < 4u; ++dm) {
                        if (dm < mr) {
                            const float sc = p.scale_blk_f32[static_cast<uint64_t>(m0 + dm) * num_blks + b];
                            #pragma unroll
                            for (uint32_t t = 0u; t < kTPW; ++t) {
                                const int32_t tot = acc_i32[t][dm] + __shfl_xor(acc_i32[t][dm], 16);
                                acc_f32[t][dm] += sc * static_cast<float>(tot);
                            }
                        }
                    }
                }
            }
            if (k_half == 0u) {
                float* slice = &sh.red[kw * 4u * kStride + ng * 32u + l_idx];
                #pragma unroll
                for (uint32_t dm = 0u; dm < 4u; ++dm) {
                    if (dm < mr) {
                        slice[dm * kStride + 0u]  = acc_f32[0][dm];
                        slice[dm * kStride + 16u] = acc_f32[1][dm];
                    }
                }
            }
            lds_barrier();
            epilogue_and_push(m0, mr);
            if (m0 + 4u < M) lds_barrier();
        }
    } else {
        // kMode == 2: INT8 WMMA (`M <= 8`, 1 pass, 0-bit-diff with SIMT!)
        const bool    a_ok      = l_idx < M;
        const int8_t* a_row_ptr = p.a_i8 + static_cast<uint64_t>(a_ok ? l_idx : 0u) * K +
                                  (IS_PLAIN8 ? (k_half << 5) : (k_half << 3));
        using Stage = P32DenseABStage<IS_PLAIN8>;
        auto load_stage = [&](uint32_t b, uint32_t st) -> Stage {
            Stage s{};
            if constexpr (IS_PLAIN8) {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                s.a[0] = z; s.a[1] = z;
                #pragma unroll
                for (uint32_t t = 0u; t < kTPW; ++t) { s.b[t][0] = z; s.b[t][1] = z; }
                if (b < num_blks) {
                    const uint64_t k_off = static_cast<uint64_t>(b) * b_a8 + (static_cast<uint64_t>(st) << 6);
                    if (a_ok) {
                        s.a[0] = p32_ld_u4(a_row_ptr + k_off);
                        s.a[1] = p32_ld_u4(a_row_ptr + k_off + 16u);
                    }
                    #pragma unroll
                    for (uint32_t t = 0u; t < kTPW; ++t) {
                        const uint8_t* wp = p8_u8 + woff[t] + k_off;
                        s.b[t][0] = p32_ld_u4_nt(wp);
                        s.b[t][1] = p32_ld_u4_nt(wp + 16u);
                    }
                }
            } else {
                const uint2 z = make_uint2(0u, 0u);
                s.a[0] = z; s.a[1] = z;
                #pragma unroll
                for (uint32_t t = 0u; t < kTPW; ++t) { s.b[t][0] = z; s.b[t][1] = z; }
                if (b < num_blks) {
                    const uint32_t tj0 = b * tiles_per_blk + (st << 1);
                    if (a_ok) {
                        const uint64_t off = static_cast<uint64_t>(tj0) << 4;
                        s.a[0] = *reinterpret_cast<const uint2*>(a_row_ptr + off);
                        s.a[1] = *reinterpret_cast<const uint2*>(a_row_ptr + off + 16u);
                    }
                    #pragma unroll
                    for (uint32_t t = 0u; t < kTPW; ++t) {
                        const uint32_t* base = streams + woff[t];
                        s.b[t][0] = fetch_w_tile(base + static_cast<uint64_t>(tj0) * tile_stride);
                        s.b[t][1] = fetch_w_tile(base + static_cast<uint64_t>(tj0 + 1u) * tile_stride);
                    }
                }
            }
            return s;
        };

        float acc_f32[kTPW][8];
        #pragma unroll
        for (uint32_t t = 0u; t < kTPW; ++t) {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) acc_f32[t][j] = 0.0f;
        }
        if (kw < num_blks) {
            Stage cur = load_stage(kw, 0u);
            #pragma unroll 1
            for (uint32_t b = kw; b < num_blks; b += kKW) {
                v8i32 acc_blk[kTPW];
                #pragma unroll
                for (uint32_t t = 0u; t < kTPW; ++t) acc_blk[t] = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll 1
                for (uint32_t st = 0u; st < stages_per_blk; ++st) {
                    const bool     same_blk = (st + 1u < stages_per_blk);
                    const uint32_t next_b   = same_blk ? b : (b + kKW);
                    const uint32_t next_st  = same_blk ? (st + 1u) : 0u;
                    const Stage    nxt      = load_stage(next_b, next_st);
                    if constexpr (IS_PLAIN8) {
                        #pragma unroll
                        for (uint32_t ks = 0u; ks < 4u; ++ks) {
                            const uint4 aq = cur.a[ks >> 1];
                            const uint2 af = (ks & 1u) ? make_uint2(aq.z, aq.w) : make_uint2(aq.x, aq.y);
                            #pragma unroll
                            for (uint32_t t = 0u; t < kTPW; ++t) {
                                const uint4 bq = cur.b[t][ks >> 1];
                                const uint2 bf = (ks & 1u) ? make_uint2(bq.z, bq.w) : make_uint2(bq.x, bq.y);
                                acc_blk[t] = fitq_wmma_i32_iu8(af, bf, acc_blk[t]);
                            }
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t k = 0u; k < 2u; ++k) {
                            #pragma unroll
                            for (uint32_t t = 0u; t < kTPW; ++t) {
                                const uint2 bf = unpack_w_tile(cur.b[t][k]);
                                acc_blk[t] = fitq_wmma_i32_iu8(cur.a[k], bf, acc_blk[t]);
                            }
                        }
                    }
                    cur = nxt;
                }
                if (k_half == 0u) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        if (j < M) {
                            const float sc = p.scale_blk_f32[static_cast<uint64_t>(j) * num_blks + b];
                            acc_f32[0][j] += sc * static_cast<float>(acc_blk[0][j]);
                            acc_f32[1][j] += sc * static_cast<float>(acc_blk[1][j]);
                        }
                    }
                }
            }
        }
        if (k_half == 0u) {
            float* slice = &sh.red[kw * 8u * kStride + ng * 32u + l_idx];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (j < M) {
                    slice[j * kStride + 0u]  = acc_f32[0][j];
                    slice[j * kStride + 16u] = acc_f32[1][j];
                }
            }
        }
        lds_barrier();
        epilogue_and_push(0u, M);
    }

    // ---- Phase 2: P2P Release + Signal + Wait (1wg channel index `nb` in `0..15`) ----
    p32_release_system_then_lds_barrier();

    uint64_t* const lflag = p.local_flags + (parity * k_p2p::kP2P1wgMaxIndices + nb) * k_p2p::kP2PFlagStrideU64;
    if (tid == 0u) {
        uint64_t* const pflag = p.peer_flags + (parity * k_p2p::kP2P1wgMaxIndices + nb) * k_p2p::kP2PFlagStrideU64;
        __hip_atomic_store(pflag, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        p.seq[nb] = epoch;
        sh.ok = p32_spin_flag(lflag, epoch, p.spin_limit, p.spin_sleep, p.err) ? 1u : 0u;
    }
    lds_barrier();

    // ---- Phase 3: Per-WG Reduce + `hc_write` for Columns `[nb*128 .. nb*128+127]` ----
    if (sh.ok != 0u) {
        p32_acquire_observed_flag(lflag, epoch, wave);
        const bool           r0            = (p.rank == 0u);
        const uint8_t* const local_nb_base = p.local_recv + parity * p.slot_bytes +
                                             static_cast<uint64_t>(nb) * k_p2p::kP2P1wgTokenBytes;
        const uint32_t       c_loc         = lane * 4u;
        const uint32_t       total_units   = M * 4u;
        for (uint32_t unit = wave; unit < total_units; unit += 16u) {
            const uint32_t t = unit >> 2;
            const uint32_t s = unit & 3u;
            const float4   yl4 = *reinterpret_cast<const float4*>(&sh.yloc[t][c_loc]);
            float yp0, yp1, yp2, yp3;
            if (wire_bf16) {
                const uint2 u2 = reinterpret_cast<const uint2*>(local_nb_base + static_cast<uint64_t>(t) * 256u)[lane];
                yp0 = p32_bf16_to_f32(u2.x);
                yp1 = p32_bf16_to_f32(u2.x >> 16);
                yp2 = p32_bf16_to_f32(u2.y);
                yp3 = p32_bf16_to_f32(u2.y >> 16);
            } else {
                const float4 f4 = reinterpret_cast<const float4*>(local_nb_base + static_cast<uint64_t>(t) * 512u)[lane];
                yp0 = f4.x; yp1 = f4.y; yp2 = f4.z; yp3 = f4.w;
            }
            float y0 = (r0 ? yl4.x : yp0) + (r0 ? yp0 : yl4.x);
            float y1 = (r0 ? yl4.y : yp1) + (r0 ? yp1 : yl4.y);
            float y2 = (r0 ? yl4.z : yp2) + (r0 ? yp2 : yl4.z);
            float y3 = (r0 ? yl4.w : yp3) + (r0 ? yp3 : yl4.w);
            if (round_bf16) {
                y0 = p32_bf16_to_f32(p32_f32_to_bf16_rne(y0));
                y1 = p32_bf16_to_f32(p32_f32_to_bf16_rne(y1));
                y2 = p32_bf16_to_f32(p32_f32_to_bf16_rne(y2));
                y3 = p32_bf16_to_f32(p32_f32_to_bf16_rne(y3));
            }
            const float  g    = p.inj[static_cast<uint64_t>(t) * 4u + s];
            uint2* const hptr = reinterpret_cast<uint2*>(
                p.h + (static_cast<uint64_t>(t) * 4u + s) * 2048u + n0 + c_loc);
            *hptr = p32_hc_update_bf16x4(*hptr, g, y0, y1, y2, y3);
        }
        p32_agent_release_fence();
        lds_barrier();
    }

    // ---- Phase 4: Self-Resetting Arrival Counter -> Last WG Runs Exact `k_rmsnorm<256>` -> `hn` ----
    // Packs `[count:16 | timeout:16]` so even timed-out WGs advance & reset the counter cleanly!
    if (tid == 0u) {
        const uint32_t delta   = (sh.ok != 0u) ? 1u : 0x00010001u;
        const uint32_t prev    = __hip_atomic_fetch_add(p.norm_counter, delta, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const bool     is_last = ((prev & 0xFFFFu) == 15u);
        if (is_last) {
            __hip_atomic_store(p.norm_counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        const uint32_t timeouts = (prev >> 16) + ((sh.ok == 0u) ? 1u : 0u);
        sh.last_run_norm        = (is_last && timeouts == 0u) ? 1u : 0u;
    }
    lds_barrier();
    if (sh.last_run_norm == 0u) return;

    // 1-wave-per-`(t, s)` exact `k_rmsnorm<256>` (identical to `k_p2p_allreduce_hc_write_norm`, L2-coherent loads!)
    const uint32_t total_units = M * 4u;
    for (uint32_t unit = wave; unit < total_units; unit += 16u) {
        const uint32_t     t    = unit >> 2;
        const uint32_t     s    = unit & 3u;
        const uint64_t     row  = static_cast<uint64_t>(t) * 4u + s;
        const uint4* const hrow = reinterpret_cast<const uint4*>(p.h + row * 2048u);

        uint4 hv[8];
        float ss[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint4 hnew = p32_atomic_load_u4_agent(hrow + 32u * k + lane);
            hv[k] = hnew;
            const float e0 = p32_bf16_to_f32(hnew.x),       e1 = p32_bf16_to_f32(hnew.x >> 16);
            const float e2 = p32_bf16_to_f32(hnew.y),       e3 = p32_bf16_to_f32(hnew.y >> 16);
            const float e4 = p32_bf16_to_f32(hnew.z),       e5 = p32_bf16_to_f32(hnew.z >> 16);
            const float e6 = p32_bf16_to_f32(hnew.w),       e7 = p32_bf16_to_f32(hnew.w >> 16);
            ss[0] = fmaf(e0, e0, ss[0]);
            ss[1] = fmaf(e1, e1, ss[1]);
            ss[2] = fmaf(e2, e2, ss[2]);
            ss[3] = fmaf(e3, e3, ss[3]);
            ss[4] = fmaf(e4, e4, ss[4]);
            ss[5] = fmaf(e5, e5, ss[5]);
            ss[6] = fmaf(e6, e6, ss[6]);
            ss[7] = fmaf(e7, e7, ss[7]);
        }

        const float a0 = ss[0] + ss[1];
        const float a1 = ss[2] + ss[3];
        const float a2 = ss[4] + ss[5];
        const float a3 = ss[6] + ss[7];
        float c = (a0 + a1) + (a2 + a3);
        c += __shfl_xor(c, 1, 32);
        c += __shfl_xor(c, 2, 32);
        float sum = __shfl(c, 0, 32);
        sum += __shfl(c, 4, 32);
        sum += __shfl(c, 8, 32);
        sum += __shfl(c, 12, 32);
        sum += __shfl(c, 16, 32);
        sum += __shfl(c, 20, 32);
        sum += __shfl(c, 24, 32);
        sum += __shfl(c, 28, 32);
        const float inv_r = 1.0f / sqrtf(sum / 2048.0f + p.eps);

        const uint4*  nwp = reinterpret_cast<const uint4*>(p.norm_w + static_cast<uint64_t>(s) * 2048u);
        float4* const hnp = reinterpret_cast<float4*>(p.hn + row * 2048u);
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            float4 x0, x1;
            p32_hn8(hv[k], nwp[32u * k + lane], inv_r, x0, x1);
            hnp[2u * (32u * k + lane)]      = x0;
            hnp[2u * (32u * k + lane) + 1u] = x1;
        }
    }
}

// ============================================================================
// 8. Host Validation & Shared Helpers
// ============================================================================

inline bool p32_shared_gu_ok(const Fitq2SharedMlpArgs* sh) noexcept {
    if (sh == nullptr) return true;
    if (sh->Is != 256u && sh->Is != 512u) return false;
    if (!p32_valid_fitq2_weight(sh->gate_kind, sh->gate_code)) return false;
    if (!p32_valid_fitq2_weight(sh->up_kind, sh->up_code)) return false;
    if (!p32_is_pow2_1_to_128(sh->gate_rot_out) || !p32_is_pow2_1_to_128(sh->up_rot_out)) return false;
    if (sh->gate_rot_out > 1u && sh->gate_osigns == nullptr) return false;
    if (sh->up_rot_out > 1u && sh->up_osigns == nullptr) return false;
    if (sh->x_bf16 == nullptr || sh->gate_inp_bf16 == nullptr ||
        sh->gate_payload == nullptr || sh->gate_srow_f32 == nullptr ||
        sh->up_payload == nullptr || sh->up_srow_f32 == nullptr ||
        sh->mid_bf16 == nullptr || sh->sg_f32 == nullptr) {
        return false;
    }
    if (!p32_aligned(sh->x_bf16, 16u) || !p32_aligned(sh->gate_inp_bf16, 16u) || !p32_aligned(sh->mid_bf16, 8u)) {
        return false;
    }
    return true;
}

inline bool p32_shared_down_ok(const Fitq2SharedMlpArgs* sh) noexcept {
    if (sh == nullptr) return true;
    if (sh->Is != 256u && sh->Is != 512u) return false;
    if (!p32_valid_fitq2_weight(sh->down_kind, sh->down_code)) return false;
    if (sh->down_rot_in != 128u || sh->down_sign_in == nullptr) return false;
    if (!p32_is_pow2_1_to_128(sh->down_rot_out)) return false;
    if (sh->down_rot_out > 1u && sh->down_osigns == nullptr) return false;
    if (sh->mid_bf16 == nullptr || sh->sg_f32 == nullptr ||
        sh->down_payload == nullptr || sh->down_srow_f32 == nullptr) {
        return false;
    }
    if (!p32_aligned(sh->mid_bf16, 8u)) return false;
    return true;
}

inline uint32_t p32_setup_l2_warm(const k_p2p::P2PHcWriteNormArgs& a,
                                  const uint8_t*& w0, uint64_t& w0_lines,
                                  const uint8_t*& w1, uint64_t& w1_lines) noexcept {
    w0 = nullptr; w0_lines = 0u;
    w1 = nullptr; w1_lines = 0u;
    if (!k_p2p::p2p_dec_mhc_p2p_p23_enabled()) return 0u;
    auto lines = [](const void* ptr, uint64_t bytes, const uint8_t*& base) -> uint64_t {
        base = nullptr;
        if (ptr == nullptr || bytes < 128u) return 0u;
        const uintptr_t b0  = reinterpret_cast<uintptr_t>(ptr);
        const uintptr_t beg = (b0 + 127u) & ~uintptr_t(127u);
        const uintptr_t end = b0 + bytes;
        if (end <= beg) return 0u;
        base = reinterpret_cast<const uint8_t*>(beg);
        return static_cast<uint64_t>(end - beg) / 128u;
    };
    w0_lines = lines(a.l2_warm0, a.l2_warm0_bytes, w0);
    w1_lines = lines(a.l2_warm1, a.l2_warm1_bytes, w1);
    return (w0_lines + w1_lines != 0u) ? k_p2p::kP2PL2WarmBlocks : 0u;
}

inline bool p32_validate_norm_args(const k_p2p::P2PAllReduceState& s,
                                   const k_p2p::P2PHcWriteNormArgs& a) noexcept {
    if (!p32_has_1wg_channel(s)) return false;
    if (a.num_tokens == 0u || a.num_tokens > 8u) return false;
    if (a.hidden != k_p2p::kP2PNormHidden || a.hc != k_p2p::kP2PNormHc) return false;
    const uint64_t T         = a.num_tokens;
    const uint64_t ne        = T * k_p2p::kP2PNormHidden;
    const uint64_t h_bytes   = ne * k_p2p::kP2PNormHc * 2u;
    const uint64_t inj_bytes = T * k_p2p::kP2PNormHc * 4u;
    const uint64_t nw_bytes  = static_cast<uint64_t>(k_p2p::kP2PNormHc) * k_p2p::kP2PNormHidden * 2u;
    const uint64_t hn_bytes  = ne * k_p2p::kP2PNormHc * 4u;
    if (!a.h.valid() || a.h.size < h_bytes) return false;
    if (!a.inj.valid() || a.inj.size < inj_bytes) return false;
    if (!a.norm_w.valid() || a.norm_w.size < nw_bytes) return false;
    if (!a.hn.valid() || a.hn.size < hn_bytes) return false;
    if (!p32_aligned(a.h.dev_ptr, 16u) || !p32_aligned(a.inj.dev_ptr, 16u) ||
        !p32_aligned(a.norm_w.dev_ptr, 16u) || !p32_aligned(a.hn.dev_ptr, 16u)) {
        return false;
    }
    if (p32_overlaps(a.h.dev_ptr, h_bytes, a.hn.dev_ptr, hn_bytes) ||
        p32_overlaps(a.h.dev_ptr, h_bytes, a.inj.dev_ptr, inj_bytes) ||
        p32_overlaps(a.h.dev_ptr, h_bytes, a.norm_w.dev_ptr, nw_bytes) ||
        p32_overlaps(a.hn.dev_ptr, hn_bytes, a.inj.dev_ptr, inj_bytes) ||
        p32_overlaps(a.hn.dev_ptr, hn_bytes, a.norm_w.dev_ptr, nw_bytes)) {
        return false;
    }
    if (a.done_buf != nullptr) {
        if (!p32_aligned(a.done_buf, 4u)) return false;
        if (p32_overlaps(a.done_buf, k_p2p::kP2PDoneBytes, a.h.dev_ptr, h_bytes) ||
            p32_overlaps(a.done_buf, k_p2p::kP2PDoneBytes, a.hn.dev_ptr, hn_bytes) ||
            p32_overlaps(a.done_buf, k_p2p::kP2PDoneBytes, a.inj.dev_ptr, inj_bytes) ||
            p32_overlaps(a.done_buf, k_p2p::kP2PDoneBytes, a.norm_w.dev_ptr, nw_bytes)) {
            return false;
        }
    }
    return true;
}

template <int CT, bool IS_PLAIN8, bool kRuntime>
void launch_dense_p2p_typed(hipStream_t s, uint32_t gx, const P32DenseP2PParams& prm, int mode) {
    if (mode == 0) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_p32_dense_p2p_dec<CT, IS_PLAIN8, kRuntime, 0>),
                           dim3(gx), dim3(512), 0, s, prm);
    } else if (mode == 1) {
        if constexpr (kRuntime) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_p32_dense_p2p_dec<CT, IS_PLAIN8, kRuntime, 2>),
                               dim3(gx), dim3(512), 0, s, prm);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_p32_dense_p2p_dec<CT, IS_PLAIN8, kRuntime, 1>),
                               dim3(gx), dim3(512), 0, s, prm);
        }
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_p32_dense_p2p_dec<CT, IS_PLAIN8, kRuntime, 2>),
                           dim3(gx), dim3(512), 0, s, prm);
    }
}

} // namespace

// ============================================================================
// 9. Public Host Gates, Counters, Layout & Launchers
// ============================================================================

bool fitq2_p32_w2_dedup_enabled() noexcept {
    const int ov = g_p32_w2_dedup_ov.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() {
        const char* v = std::getenv("MAGNETO_FITQ2_P32_W2_DEDUP");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    return env_on;
}

uint32_t fitq2_p32_w2_dedup_min_t() noexcept {
    static const uint32_t env_val = []() -> uint32_t {
        const char* v = std::getenv("MAGNETO_FITQ2_P32_W2_DEDUP_MIN_T");
        if (v == nullptr || v[0] == '\0') return 5u;
        char* end = nullptr;
        const unsigned long x = std::strtoul(v, &end, 10);
        if (end == v) return 5u;
        return static_cast<uint32_t>(std::clamp<unsigned long>(x, 1ul, 8ul));
    }();
    return env_val;
}

bool fitq2_p32_w13_t1_enabled() noexcept {
    const int ov = g_p32_w13_t1_ov.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() {
        const char* v = std::getenv("MAGNETO_FITQ2_P32_W13_T1");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    return env_on;
}

uint32_t fitq2_p32_w13_t1_max_t() noexcept {
    const int ov = g_p32_w13_t1_max_t_ov.load(std::memory_order_relaxed);
    if (ov >= 0) return static_cast<uint32_t>(std::clamp(ov, 1, 2));
    static const uint32_t env_val = []() -> uint32_t {
        const char* v = std::getenv("MAGNETO_FITQ2_P32_W13_T1_MAX_T");
        if (v == nullptr || v[0] == '\0') return 2u;
        char* end = nullptr;
        const unsigned long x = std::strtoul(v, &end, 10);
        if (end == v) return 2u;
        return static_cast<uint32_t>(std::clamp<unsigned long>(x, 1ul, 2ul));
    }();
    return env_val;
}

bool fitq2_p32_w2_p2p_enabled() noexcept {
    const int ov = g_p32_w2_p2p_ov.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() {
        const char* v = std::getenv("MAGNETO_FITQ2_P32_W2_P2P");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    return env_on;
}

bool fitq2_p32_dense_p2p_enabled() noexcept {
    const int ov = g_p32_dense_p2p_ov.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() {
        const char* v = std::getenv("MAGNETO_FITQ2_P32_DENSE_P2P");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return env_on;
}

void fitq2_p32_set_w2_dedup_override_for_test(int mode) noexcept {
    g_p32_w2_dedup_ov.store((mode < 0) ? -1 : ((mode > 0) ? 1 : 0), std::memory_order_relaxed);
}

void fitq2_p32_set_w13_t1_override_for_test(int mode) noexcept {
    g_p32_w13_t1_ov.store((mode < 0) ? -1 : ((mode > 0) ? 1 : 0), std::memory_order_relaxed);
}

void fitq2_p32_set_w13_t1_max_t_override_for_test(int max_t) noexcept {
    g_p32_w13_t1_max_t_ov.store((max_t < 0) ? -1 : std::clamp(max_t, 1, 2), std::memory_order_relaxed);
}

void fitq2_p32_set_w2_p2p_override_for_test(int mode) noexcept {
    g_p32_w2_p2p_ov.store((mode < 0) ? -1 : ((mode > 0) ? 1 : 0), std::memory_order_relaxed);
}

void fitq2_p32_set_dense_p2p_override_for_test(int mode) noexcept {
    g_p32_dense_p2p_ov.store((mode < 0) ? -1 : ((mode > 0) ? 1 : 0), std::memory_order_relaxed);
}

Fitq2P32DecodeCounters fitq2_p32_decode_counters() noexcept {
    return {
        g_cnt_w13_t1.load(std::memory_order_relaxed),
        g_cnt_w13_t1_sh.load(std::memory_order_relaxed),
        g_cnt_w2_dedup_p1.load(std::memory_order_relaxed),
        g_cnt_w2_dedup_p1_sh.load(std::memory_order_relaxed),
        g_cnt_w2_dedup_p2.load(std::memory_order_relaxed),
        g_cnt_w2_p2p_norm.load(std::memory_order_relaxed),
        g_cnt_w2_p2p_hcw.load(std::memory_order_relaxed),
        g_cnt_dense_p2p_norm.load(std::memory_order_relaxed),
    };
}

void fitq2_p32_decode_reset_counters_for_test() noexcept {
    g_cnt_w13_t1.store(0u, std::memory_order_relaxed);
    g_cnt_w13_t1_sh.store(0u, std::memory_order_relaxed);
    g_cnt_w2_dedup_p1.store(0u, std::memory_order_relaxed);
    g_cnt_w2_dedup_p1_sh.store(0u, std::memory_order_relaxed);
    g_cnt_w2_dedup_p2.store(0u, std::memory_order_relaxed);
    g_cnt_w2_p2p_norm.store(0u, std::memory_order_relaxed);
    g_cnt_w2_p2p_hcw.store(0u, std::memory_order_relaxed);
    g_cnt_dense_p2p_norm.store(0u, std::memory_order_relaxed);
}

Fitq2P32W2ScratchLayout fitq2_p32_w2_scratch_layout(uint32_t T,
                                                    uint32_t topk,
                                                    uint32_t H,
                                                    bool has_shared) noexcept {
    Fitq2P32W2ScratchLayout lo{};
    const uint64_t P = static_cast<uint64_t>(T) * topk;
    lo.y_pair_bytes   = p32_align256(P * H * sizeof(uint16_t));
    lo.sh_down_offset = lo.y_pair_bytes;
    lo.sh_down_bytes  = has_shared ? p32_align256(static_cast<uint64_t>(T) * H * sizeof(float)) : 0ULL;
    lo.total_bytes    = lo.y_pair_bytes + lo.sh_down_bytes;
    return lo;
}

// ---- Lever B: 1-Launch `w13` (`T <= 2`) ----

bool fitq2_p32_moe_w13_t1_1launch_eligible(const Fitq2MoeParams& p,
                                           uint32_t w2_rot_in,
                                           const Fitq2SharedMlpArgs* shared) noexcept {
    if (!fitq2_p32_w13_t1_enabled()) return false;
    if (p.num_rows == 0u || p.num_rows > fitq2_p32_w13_t1_max_t()) return false;
    if (p.topk == 0u || p.topk > 16u) return false;
    if (p.num_experts == 0u || p.num_experts > 65535u) return false;
    if (p.hidden_size < 128u || (p.hidden_size & 127u) != 0u || p.hidden_size > 4096u) return false;
    if (p.inter_size != 256u) return false;
    if (w2_rot_in != 128u) return false;
    if (fitq2_eff_a8_block(p.hidden_size, p.a8_block_size) != 128u) return false;
    if (fitq2_eff_a8_block(p.inter_size, p.a8_block_size) != 128u) return false;
    if (!p32_is_pow2_1_to_128(p.rot_out)) return false;
    if (!p32_shared_gu_ok(shared)) return false;
    return true;
}

bool launch_fitq2_p32_moe_w13_t1_1launch(void* stream,
                                         const void* a_i8,
                                         const void* scale_blk_f32,
                                         const void* weighted_suma_f32,
                                         const void* expert_ids_i32,
                                         const void* expert_wts_f32,
                                         const void* w13_streams,
                                         const Fitq2ExpertDesc* w13_desc,
                                         const void* w13_srow_f32,
                                         const void* w13_osigns_u32,
                                         const void* w2_sign_in_u32,
                                         uint32_t w2_rot_in,
                                         void* mid_bf16_tmp,
                                         void* mid_a8_out,
                                         void* mid_scale_blk_out,
                                         void* mid_wsuma_out,
                                         const Fitq2MoeParams& p,
                                         void* counter_ws,
                                         uint64_t counter_ws_bytes,
                                         const Fitq2SharedMlpArgs* shared) {
    if (!fitq2_p32_moe_w13_t1_1launch_eligible(p, w2_rot_in, shared)) return false;
    if (a_i8 == nullptr || scale_blk_f32 == nullptr || weighted_suma_f32 == nullptr ||
        expert_ids_i32 == nullptr || expert_wts_f32 == nullptr || w13_streams == nullptr ||
        w13_desc == nullptr || w13_srow_f32 == nullptr || w2_sign_in_u32 == nullptr ||
        mid_a8_out == nullptr || mid_scale_blk_out == nullptr || mid_wsuma_out == nullptr ||
        counter_ws == nullptr) {
        return false;
    }
    if (p.rot_out > 1u && w13_osigns_u32 == nullptr) return false;
    if (!p32_aligned(a_i8, 16u) || !p32_aligned(counter_ws, 16u) ||
        (mid_bf16_tmp != nullptr && !p32_aligned(mid_bf16_tmp, 8u))) {
        return false;
    }

    const uint32_t T        = p.num_rows;
    const uint32_t P        = T * p.topk;
    const bool     has_sh   = (shared != nullptr);
    const uint32_t nb_is    = has_sh ? (shared->Is >> 7) : 0u;
    const uint64_t cnt_need = kFitqSplitkCounterOffset + static_cast<uint64_t>(3u * P + nb_is) * sizeof(uint32_t);
    if (counter_ws_bytes < cnt_need) return false;

    auto           s        = static_cast<hipStream_t>(stream);
    const uint32_t mask     = (p.code_mask & 0x7FFFu) ? (p.code_mask & 0x7FFFu) : 0x7FFFu;
    const bool     hot_only = (mask & ~kHotMoeCodeMask) == 0u;

    P32SharedGuDev sh_dev{};
    if (has_sh) {
        sh_dev.x_bf16        = static_cast<const uint16_t*>(shared->x_bf16);
        sh_dev.gate_inp      = static_cast<const uint16_t*>(shared->gate_inp_bf16);
        sh_dev.gate_payload  = shared->gate_payload;
        sh_dev.gate_srow_f32 = static_cast<const float*>(shared->gate_srow_f32);
        sh_dev.gate_osigns   = static_cast<const uint32_t*>(shared->gate_osigns);
        sh_dev.gate_unit     = shared->gate_unit;
        sh_dev.up_payload    = shared->up_payload;
        sh_dev.up_srow_f32   = static_cast<const float*>(shared->up_srow_f32);
        sh_dev.up_osigns     = static_cast<const uint32_t*>(shared->up_osigns);
        sh_dev.up_unit       = shared->up_unit;
        sh_dev.mid_bf16      = static_cast<uint16_t*>(shared->mid_bf16);
        sh_dev.sg_f32        = static_cast<float*>(shared->sg_f32);
        const uint32_t gp8   = (shared->gate_kind == FitqStorageKind::Plain8) ? 1u : 0u;
        const uint32_t up8   = (shared->up_kind == FitqStorageKind::Plain8) ? 1u : 0u;
        sh_dev.meta          = (gp8 & 1u) | ((static_cast<uint32_t>(shared->gate_code) & 15u) << 1) |
                               ((shared->gate_rot_out & 255u) << 5) | ((up8 & 1u) << 13) |
                               ((static_cast<uint32_t>(shared->up_code) & 15u) << 14) |
                               ((shared->up_rot_out & 255u) << 18) | ((nb_is & 15u) << 26);
    }

    const uint32_t sh_wgs = has_sh ? (nb_is * 8u + 1u) : 0u;
    const uint32_t gx     = avoid_2048_wave_stall(P * 8u + sh_wgs, 1u, 256u);
    const uint32_t cfg    = (T & 15u) | ((p.topk & 31u) << 4) | (((p.hidden_size >> 7) & 63u) << 9) |
                            ((p.rot_out & 255u) << 15) | ((static_cast<uint32_t>(p.activation) & 7u) << 23);

    P32W13T1Args kargs{};
    kargs.a_i8              = static_cast<const int8_t*>(a_i8);
    kargs.scale_blk_f32     = static_cast<const float*>(scale_blk_f32);
    kargs.wsuma_f32         = static_cast<const float*>(weighted_suma_f32);
    kargs.expert_ids        = static_cast<const int32_t*>(expert_ids_i32);
    kargs.expert_wts        = static_cast<const float*>(expert_wts_f32);
    kargs.w13_slab          = static_cast<const uint32_t*>(w13_streams);
    kargs.descs             = w13_desc;
    kargs.w13_srow_f32      = static_cast<const float*>(w13_srow_f32);
    kargs.w13_osigns_u32    = static_cast<const uint32_t*>(w13_osigns_u32);
    kargs.w2_sign_in_u32    = static_cast<const uint32_t*>(w2_sign_in_u32);
    kargs.mid_bf16_tmp      = static_cast<uint16_t*>(mid_bf16_tmp);
    kargs.mid_a8_out        = static_cast<int8_t*>(mid_a8_out);
    kargs.mid_scale_blk_out = static_cast<float*>(mid_scale_blk_out);
    kargs.mid_wsuma_out     = static_cast<float*>(mid_wsuma_out);
    kargs.counter_ws        = static_cast<uint8_t*>(counter_ws);
    kargs.cfg               = cfg;
    kargs.gate_cap          = p.gate_cap;
    kargs.up_cap            = p.up_cap;
    kargs.sh_dev            = sh_dev;

    auto launch_it = [&]<bool kSh, bool kHot>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_p32_moe_w13_t1_1launch<kSh, kHot>),
                           dim3(gx), dim3(256), 0, s, kargs);
    };

    if (has_sh) {
        if (hot_only) launch_it.template operator()<true, true>();
        else          launch_it.template operator()<true, false>();
        g_cnt_w13_t1_sh.fetch_add(1u, std::memory_order_relaxed);
    } else {
        if (hot_only) launch_it.template operator()<false, true>();
        else          launch_it.template operator()<false, false>();
    }
    g_cnt_w13_t1.fetch_add(1u, std::memory_order_relaxed);
    return true;
}

// ---- Lever A: Expert-Deduplicated `w2` (`T in [1..8]`) ----

bool fitq2_p32_moe_w2_dedup_dec_eligible(const Fitq2MoeParams& p,
                                         const Fitq2SharedMlpArgs* shared) noexcept {
    if (!fitq2_p32_w2_dedup_enabled()) return false;
    if (p.num_rows == 0u || p.num_rows > 8u) return false;
    if (p.topk == 0u || p.topk > 16u) return false;
    if (p.num_experts == 0u || p.num_experts > 65535u) return false;
    if (p.hidden_size < 128u || (p.hidden_size & 127u) != 0u || p.hidden_size > 8192u) return false;
    if (p.inter_size != 256u) return false;
    if (fitq2_eff_a8_block(p.inter_size, p.a8_block_size) != 128u) return false;
    if (!p32_is_pow2_1_to_128(p.rot_out)) return false;
    if (!p32_shared_down_ok(shared)) return false;
    return true;
}

bool launch_fitq2_p32_moe_w2_dedup_dec(void* stream,
                                       const void* mid_a8,
                                       const void* mid_scale_blk_f32,
                                       const void* mid_wsuma_f32,
                                       const void* expert_ids_i32,
                                       const void* w2_streams,
                                       const Fitq2ExpertDesc* w2_desc,
                                       const void* w2_srow_f32,
                                       const void* w2_osigns_u32,
                                       void* y_out,
                                       bool out_is_f32,
                                       const Fitq2MoeParams& p,
                                       void* scratch_ws,
                                       uint64_t scratch_ws_bytes,
                                       const Fitq2SharedMlpArgs* shared,
                                       bool skip_p2_sum) {
    if (!fitq2_p32_moe_w2_dedup_dec_eligible(p, shared)) return false;
    if (mid_a8 == nullptr || mid_scale_blk_f32 == nullptr || mid_wsuma_f32 == nullptr ||
        expert_ids_i32 == nullptr || w2_streams == nullptr || w2_desc == nullptr ||
        w2_srow_f32 == nullptr || scratch_ws == nullptr) {
        return false;
    }
    if (!skip_p2_sum && y_out == nullptr) return false;
    if (p.rot_out > 1u && w2_osigns_u32 == nullptr) return false;
    if (!p32_aligned(mid_a8, 16u) || !p32_aligned(scratch_ws, 16u)) return false;
    if (!skip_p2_sum && !p32_aligned(y_out, out_is_f32 ? 16u : 8u)) return false;

    const uint32_t T      = p.num_rows;
    const uint32_t P      = T * p.topk;
    const uint32_t H      = p.hidden_size;
    const uint32_t nb_h   = H >> 7;
    const bool     has_sh = (shared != nullptr);
    const Fitq2P32W2ScratchLayout lo = fitq2_p32_w2_scratch_layout(T, p.topk, H, has_sh);
    if (scratch_ws_bytes < lo.total_bytes) return false;

    auto           s        = static_cast<hipStream_t>(stream);
    const uint32_t mask     = (p.code_mask & 0x7FFFu) ? (p.code_mask & 0x7FFFu) : 0x7FFFu;
    const bool     hot_only = (mask & ~kHotMoeCodeMask) == 0u;

    P32SharedDownDev sh_dev{};
    if (has_sh) {
        sh_dev.mid_bf16      = static_cast<const uint16_t*>(shared->mid_bf16);
        sh_dev.sg_f32        = static_cast<const float*>(shared->sg_f32);
        sh_dev.down_payload  = shared->down_payload;
        sh_dev.down_srow_f32 = static_cast<const float*>(shared->down_srow_f32);
        sh_dev.down_sign_in  = static_cast<const uint32_t*>(shared->down_sign_in);
        sh_dev.down_osigns   = static_cast<const uint32_t*>(shared->down_osigns);
        sh_dev.down_unit     = shared->down_unit;
        const uint32_t dp8   = (shared->down_kind == FitqStorageKind::Plain8) ? 1u : 0u;
        const uint32_t nb_is = shared->Is >> 7;
        sh_dev.meta          = (dp8 & 1u) | ((static_cast<uint32_t>(shared->down_code) & 15u) << 1) |
                               ((shared->down_rot_out & 255u) << 5) | ((nb_is & 15u) << 13);
    }

    auto*          y_pair = static_cast<uint16_t*>(scratch_ws);
    auto*          sh_dn  = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch_ws) + lo.sh_down_offset);
    const uint32_t gx1    = avoid_2048_wave_stall(nb_h * P + (has_sh ? nb_h : 0u), 1u, 256u);

    auto launch_p1 = [&]<bool kSh, bool kHot>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_p32_moe_w2_dedup_p1<kSh, kHot>),
                           dim3(gx1), dim3(256), 0, s,
                           static_cast<const int8_t*>(mid_a8),
                           static_cast<const float*>(mid_scale_blk_f32),
                           static_cast<const float*>(mid_wsuma_f32),
                           static_cast<const int32_t*>(expert_ids_i32),
                           static_cast<const uint32_t*>(w2_streams),
                           w2_desc,
                           static_cast<const float*>(w2_srow_f32),
                           static_cast<const uint32_t*>(w2_osigns_u32),
                           y_pair, sh_dn, T, p.topk, H, p.rot_out, sh_dev);
    };
    if (has_sh) {
        if (hot_only) launch_p1.template operator()<true, true>();
        else          launch_p1.template operator()<true, false>();
        g_cnt_w2_dedup_p1_sh.fetch_add(1u, std::memory_order_relaxed);
    } else {
        if (hot_only) launch_p1.template operator()<false, true>();
        else          launch_p1.template operator()<false, false>();
    }
    g_cnt_w2_dedup_p1.fetch_add(1u, std::memory_order_relaxed);

    if (!skip_p2_sum) {
        const uint32_t gx2 = ((H >> 2) + 255u) >> 8;
        if (has_sh) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_p32_moe_w2_p2_sum_vec4<true>),
                               dim3(gx2, T), dim3(256), 0, s,
                               y_pair, sh_dn, sh_dev.sg_f32, y_out, out_is_f32 ? 1u : 0u, T, p.topk, H);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_p32_moe_w2_p2_sum_vec4<false>),
                               dim3(gx2, T), dim3(256), 0, s,
                               y_pair, nullptr, nullptr, y_out, out_is_f32 ? 1u : 0u, T, p.topk, H);
        }
        g_cnt_w2_dedup_p2.fetch_add(1u, std::memory_order_relaxed);
    }
    return true;
}

// ---- Lever C1: Fused `w2_p2_sum` + `P2P AllReduce + hc_write (+ RMSNorm)` ----

bool fitq2_p32_w2_p2p_hc_write_norm_eligible(const k_p2p::P2PAllReduceState& p2p_state,
                                             uint32_t T,
                                             uint32_t H,
                                             uint32_t hc,
                                             uint32_t topk) noexcept {
    if (!fitq2_p32_w2_p2p_enabled()) return false;
    if (!p32_has_1wg_channel(p2p_state)) return false;
    if (T == 0u || T > 8u) return false;
    if (H != k_p2p::kP2PNormHidden || hc != k_p2p::kP2PNormHc) return false;
    if (topk == 0u || topk > 16u) return false;
    return true;
}

bool launch_fitq2_p32_w2_p2p_hc_write_norm(void* stream,
                                           const k_p2p::P2PAllReduceState& p2p_state,
                                           const k_p2p::P2PHcWriteNormArgs& p2p_args,
                                           const Fitq2P32W2P2PInput& w2_in) {
    if (!fitq2_p32_w2_p2p_hc_write_norm_eligible(p2p_state, p2p_args.num_tokens, p2p_args.hidden, p2p_args.hc, w2_in.topk)) {
        return false;
    }
    if (!p32_validate_norm_args(p2p_state, p2p_args)) return false;
    if (w2_in.y_pair_bf16 == nullptr || !p32_aligned(w2_in.y_pair_bf16, 16u)) return false;
    const bool has_sh = (w2_in.sh_down_f32 != nullptr);
    if (has_sh && (w2_in.sg_f32 == nullptr || !p32_aligned(w2_in.sh_down_f32, 16u))) return false;

    const uint32_t T = p2p_args.num_tokens;
    const uint32_t G = (T <= k_p2p::kP2P1wg2MaxTokens) ? 2u : 1u;

    P32W2P2PNormParams prm{};
    prm.y_pair_bf16 = static_cast<const uint16_t*>(w2_in.y_pair_bf16);
    prm.sh_down_f32 = static_cast<const float*>(w2_in.sh_down_f32);
    prm.sg_f32      = static_cast<const float*>(w2_in.sg_f32);
    prm.h           = static_cast<uint16_t*>(p2p_args.h.dev_ptr);
    prm.inj         = static_cast<const float*>(p2p_args.inj.dev_ptr);
    prm.norm_w      = static_cast<const uint16_t*>(p2p_args.norm_w.dev_ptr);
    prm.hn          = static_cast<float*>(p2p_args.hn.dev_ptr);
    prm.done        = static_cast<uint32_t*>(p2p_args.done_buf);
    prm.peer_recv   = static_cast<uint8_t*>(p2p_state.peer_recv.dev_ptr) + 2ULL * p2p_state.slot_bytes;
    prm.local_recv  = static_cast<const uint8_t*>(p2p_state.recv.dev_ptr()) + 2ULL * p2p_state.slot_bytes;
    prm.peer_flags  = static_cast<uint64_t*>(p2p_state.peer_flags.dev_ptr) + k_p2p::kP2P1wgFlagsOffsetU64;
    prm.local_flags = static_cast<uint64_t*>(p2p_state.flags.dev_ptr()) + k_p2p::kP2P1wgFlagsOffsetU64;
    prm.seq         = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(p2p_state.ctrl.dev_ptr()) +
                                                  k_p2p::kP2PCtrlSeq1wgOffset);
    prm.err         = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(p2p_state.ctrl.dev_ptr()) +
                                                  k_p2p::kP2PCtrlSeqBytes);
    prm.slot_bytes  = k_p2p::kP2P1wgSlotBytes;
    prm.spin_limit  = p2p_state.spin_limit;
    prm.spin_sleep  = k_p2p::p2p_spin_sleep();
    prm.eps         = p2p_args.eps;
    prm.rank        = static_cast<uint32_t>(p2p_state.rank);
    prm.num_tokens  = T;
    prm.topk        = w2_in.topk;

    const uint32_t warm_blocks = p32_setup_l2_warm(p2p_args, prm.warm0, prm.warm0_lines, prm.warm1, prm.warm1_lines);
    const uint32_t gx          = T * G + warm_blocks;
    auto           s           = static_cast<hipStream_t>(stream);

    P32ScopedDevice dev_guard(p2p_state.device_id);
    auto dispatch_g = [&]<bool kSh, bool kRnd, bool kWire>() {
        if (G == 2u) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_p32_w2_p2p_hc_write_norm<kSh, kRnd, kWire, 2u>),
                               dim3(gx), dim3(256), 0, s, prm);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_p32_w2_p2p_hc_write_norm<kSh, kRnd, kWire, 1u>),
                               dim3(gx), dim3(256), 0, s, prm);
        }
    };
    auto dispatch_rw = [&]<bool kSh>() {
        if (p2p_args.round_bf16) {
            if (p2p_args.wire_bf16) dispatch_g.template operator()<kSh, true, true>();
            else                    dispatch_g.template operator()<kSh, true, false>();
        } else {
            if (p2p_args.wire_bf16) dispatch_g.template operator()<kSh, false, true>();
            else                    dispatch_g.template operator()<kSh, false, false>();
        }
    };
    if (has_sh) dispatch_rw.template operator()<true>();
    else        dispatch_rw.template operator()<false>();

    g_cnt_w2_p2p_norm.fetch_add(1u, std::memory_order_relaxed);
    return true;
}

bool launch_fitq2_p32_w2_p2p_hc_write(void* stream,
                                      const k_p2p::P2PAllReduceState& p2p_state,
                                      const k_p2p::P2PAllReduceHcWriteArgs& p2p_args,
                                      const Fitq2P32W2P2PInput& w2_in) {
    if (!fitq2_p32_w2_p2p_hc_write_norm_eligible(p2p_state, p2p_args.num_tokens, p2p_args.hidden, p2p_args.hc, w2_in.topk)) {
        return false;
    }
    const uint64_t T         = p2p_args.num_tokens;
    const uint64_t h_bytes   = T * k_p2p::kP2PNormHc * k_p2p::kP2PNormHidden * 2u;
    const uint64_t inj_bytes = T * k_p2p::kP2PNormHc * 4u;
    if (!p2p_args.h.valid() || p2p_args.h.size < h_bytes) return false;
    if (!p2p_args.inj.valid() || p2p_args.inj.size < inj_bytes) return false;
    if (!p32_aligned(p2p_args.h.dev_ptr, 16u) || !p32_aligned(p2p_args.inj.dev_ptr, 16u)) return false;
    if (p32_overlaps(p2p_args.h.dev_ptr, h_bytes, p2p_args.inj.dev_ptr, inj_bytes)) return false;
    if (w2_in.y_pair_bf16 == nullptr || !p32_aligned(w2_in.y_pair_bf16, 16u)) return false;
    const bool has_sh = (w2_in.sh_down_f32 != nullptr);
    if (has_sh && (w2_in.sg_f32 == nullptr || !p32_aligned(w2_in.sh_down_f32, 16u))) return false;

    P32W2P2PNormParams prm{};
    prm.y_pair_bf16 = static_cast<const uint16_t*>(w2_in.y_pair_bf16);
    prm.sh_down_f32 = static_cast<const float*>(w2_in.sh_down_f32);
    prm.sg_f32      = static_cast<const float*>(w2_in.sg_f32);
    prm.h           = static_cast<uint16_t*>(p2p_args.h.dev_ptr);
    prm.inj         = static_cast<const float*>(p2p_args.inj.dev_ptr);
    prm.peer_recv   = static_cast<uint8_t*>(p2p_state.peer_recv.dev_ptr) + 2ULL * p2p_state.slot_bytes;
    prm.local_recv  = static_cast<const uint8_t*>(p2p_state.recv.dev_ptr()) + 2ULL * p2p_state.slot_bytes;
    prm.peer_flags  = static_cast<uint64_t*>(p2p_state.peer_flags.dev_ptr) + k_p2p::kP2P1wgFlagsOffsetU64;
    prm.local_flags = static_cast<uint64_t*>(p2p_state.flags.dev_ptr()) + k_p2p::kP2P1wgFlagsOffsetU64;
    prm.seq         = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(p2p_state.ctrl.dev_ptr()) +
                                                  k_p2p::kP2PCtrlSeq1wgOffset);
    prm.err         = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(p2p_state.ctrl.dev_ptr()) +
                                                  k_p2p::kP2PCtrlSeqBytes);
    prm.slot_bytes  = k_p2p::kP2P1wgSlotBytes;
    prm.spin_limit  = p2p_state.spin_limit;
    prm.spin_sleep  = k_p2p::p2p_spin_sleep();
    prm.rank        = static_cast<uint32_t>(p2p_state.rank);
    prm.num_tokens  = p2p_args.num_tokens;
    prm.topk        = w2_in.topk;

    auto s = static_cast<hipStream_t>(stream);
    P32ScopedDevice dev_guard(p2p_state.device_id);
    auto dispatch_rw = [&]<bool kSh>() {
        if (p2p_args.round_bf16) {
            if (p2p_args.wire_bf16) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_p32_w2_p2p_hc_write<kSh, true, true>),
                                   dim3(p2p_args.num_tokens), dim3(256), 0, s, prm);
            } else {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_p32_w2_p2p_hc_write<kSh, true, false>),
                                   dim3(p2p_args.num_tokens), dim3(256), 0, s, prm);
            }
        } else {
            if (p2p_args.wire_bf16) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_p32_w2_p2p_hc_write<kSh, false, true>),
                                   dim3(p2p_args.num_tokens), dim3(256), 0, s, prm);
            } else {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_p32_w2_p2p_hc_write<kSh, false, false>),
                                   dim3(p2p_args.num_tokens), dim3(256), 0, s, prm);
            }
        }
    };
    if (has_sh) dispatch_rw.template operator()<true>();
    else        dispatch_rw.template operator()<false>();

    g_cnt_w2_p2p_hcw.fetch_add(1u, std::memory_order_relaxed);
    return true;
}

// ---- Lever C2: Fused Dense Decode (`N == 2048`) + `P2P AllReduce + hc_write + RMSNorm` ----

bool fitq2_p32_dense_p2p_dec_eligible(const Fitq2DenseParams& dense_p,
                                      const k_p2p::P2PAllReduceState& p2p_state,
                                      uint32_t hc) noexcept {
    if (!fitq2_p32_dense_p2p_enabled()) return false;
    if (!p32_has_1wg_channel(p2p_state)) return false;
    if (hc != k_p2p::kP2PNormHc) return false;
    if (dense_p.N != k_p2p::kP2PNormHidden) return false;
    if (dense_p.M == 0u || dense_p.M > 8u) return false;
    if (dense_p.K < 64u || (dense_p.K & 63u) != 0u) return false;
    if (!p32_valid_fitq2_weight(dense_p.kind, dense_p.code)) return false;
    if (!p32_is_pow2_1_to_128(dense_p.rot_out)) return false;
    const uint32_t b_a8 = fitq2_eff_a8_block(dense_p.K, dense_p.a8_block_size);
    if (b_a8 < 64u || (b_a8 & 63u) != 0u || (dense_p.K % b_a8) != 0u) return false;
    if (dense_p.y_out2 != nullptr || dense_p.split_n != 0u || dense_p.out_stride != 0u) return false;
    return true;
}

bool launch_fitq2_p32_dense_p2p_dec(void* stream,
                                    const void* a_i8,
                                    const void* scale_blk_f32,
                                    const void* wsuma_f32,
                                    const void* w_payload,
                                    const void* s_row_f32,
                                    const void* out_signs_u32,
                                    const Fitq2DenseParams& dense_p,
                                    const k_p2p::P2PAllReduceState& p2p_state,
                                    const k_p2p::P2PHcWriteNormArgs& p2p_args,
                                    void* counter_ws,
                                    uint64_t counter_ws_bytes) {
    if (!fitq2_p32_dense_p2p_dec_eligible(dense_p, p2p_state, p2p_args.hc)) return false;
    if (p2p_args.num_tokens != dense_p.M) return false;
    if (!p32_validate_norm_args(p2p_state, p2p_args)) return false;
    if (a_i8 == nullptr || scale_blk_f32 == nullptr || wsuma_f32 == nullptr ||
        w_payload == nullptr || s_row_f32 == nullptr || counter_ws == nullptr) {
        return false;
    }
    if (dense_p.rot_out > 1u && out_signs_u32 == nullptr) return false;
    if (counter_ws_bytes < kFitqSplitkCounterOffset + sizeof(uint32_t)) return false;
    const uintptr_t a_align = (dense_p.kind == FitqStorageKind::Plain8) ? 16u : 8u;
    const uintptr_t w_align = (dense_p.kind == FitqStorageKind::Plain8) ? 16u : 4u;
    if (!p32_aligned(a_i8, a_align) || !p32_aligned(w_payload, w_align) ||
        !p32_aligned(s_row_f32, 16u) || !p32_aligned(counter_ws, 4u)) {
        return false;
    }

    const uint32_t b_a8     = fitq2_eff_a8_block(dense_p.K, dense_p.a8_block_size);
    const uint32_t wmma_min = fitq2_p31_dense_dec_wmma_min_m();
    const int      mode     = (dense_p.M >= wmma_min) ? 2 : ((dense_p.M == 1u) ? 0 : 1);

    P32DenseP2PParams prm{};
    prm.a_i8          = static_cast<const int8_t*>(a_i8);
    prm.scale_blk_f32 = static_cast<const float*>(scale_blk_f32);
    prm.wsuma_f32     = static_cast<const float*>(wsuma_f32);
    prm.w_payload     = w_payload;
    prm.s_row_f32     = static_cast<const float*>(s_row_f32);
    prm.out_signs_u32 = static_cast<const uint32_t*>(out_signs_u32);
    prm.h             = static_cast<uint16_t*>(p2p_args.h.dev_ptr);
    prm.inj           = static_cast<const float*>(p2p_args.inj.dev_ptr);
    prm.norm_w        = static_cast<const uint16_t*>(p2p_args.norm_w.dev_ptr);
    prm.hn            = static_cast<float*>(p2p_args.hn.dev_ptr);
    prm.done          = static_cast<uint32_t*>(p2p_args.done_buf);
    prm.peer_recv     = static_cast<uint8_t*>(p2p_state.peer_recv.dev_ptr) + 2ULL * p2p_state.slot_bytes;
    prm.local_recv    = static_cast<const uint8_t*>(p2p_state.recv.dev_ptr()) + 2ULL * p2p_state.slot_bytes;
    prm.peer_flags    = static_cast<uint64_t*>(p2p_state.peer_flags.dev_ptr) + k_p2p::kP2P1wgFlagsOffsetU64;
    prm.local_flags   = static_cast<uint64_t*>(p2p_state.flags.dev_ptr()) + k_p2p::kP2P1wgFlagsOffsetU64;
    prm.seq           = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(p2p_state.ctrl.dev_ptr()) +
                                                    k_p2p::kP2PCtrlSeq1wgOffset);
    prm.err           = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(p2p_state.ctrl.dev_ptr()) +
                                                    k_p2p::kP2PCtrlSeqBytes);
    prm.norm_counter  = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(counter_ws) + kFitqSplitkCounterOffset);
    prm.slot_bytes    = k_p2p::kP2P1wgSlotBytes;
    prm.spin_limit    = p2p_state.spin_limit;
    prm.spin_sleep    = k_p2p::p2p_spin_sleep();
    prm.unit          = (dense_p.kind == FitqStorageKind::Plain8) ? 1.0f : dense_p.unit;
    prm.eps           = p2p_args.eps;
    prm.rank          = static_cast<uint32_t>(p2p_state.rank);
    prm.M             = dense_p.M;
    prm.K             = dense_p.K;
    prm.rot_out       = dense_p.rot_out;
    prm.b_a8          = b_a8;
    prm.ct            = static_cast<uint32_t>(dense_p.code);
    prm.flags         = (p2p_args.round_bf16 ? 1u : 0u) | (p2p_args.wire_bf16 ? 2u : 0u);

    const uint32_t warm_blocks = p32_setup_l2_warm(p2p_args, prm.warm0, prm.warm0_lines, prm.warm1, prm.warm1_lines);
    const uint32_t gx          = 16u + warm_blocks;
    auto           s           = static_cast<hipStream_t>(stream);

    P32ScopedDevice dev_guard(p2p_state.device_id);
    if (dense_p.kind == FitqStorageKind::Plain8) {
        launch_dense_p2p_typed<0, true, false>(s, gx, prm, mode);
    } else {
        switch (prm.ct) {
            case 10u: launch_dense_p2p_typed<10, false, false>(s, gx, prm, mode); break;
            case 11u: launch_dense_p2p_typed<11, false, false>(s, gx, prm, mode); break;
            case 12u: launch_dense_p2p_typed<12, false, false>(s, gx, prm, mode); break;
            case 13u: launch_dense_p2p_typed<13, false, false>(s, gx, prm, mode); break;
            case 14u: launch_dense_p2p_typed<14, false, false>(s, gx, prm, mode); break;
            default:  launch_dense_p2p_typed<10, false, true>(s, gx, prm, mode);  break;
        }
    }

    g_cnt_dense_p2p_norm.fetch_add(1u, std::memory_order_relaxed);
    return true;
}

} // namespace magneto::kernels
